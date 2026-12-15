"""R38-R6 B01: continued fine-tuning of the R5 best model with an error-driven curriculum.

Two arms share everything but how training rows are sampled over the stage:

  A1  uniform     every stage row about equally often
  A2  curriculum  pools with a fixed mix inside each direction:
                  persistent errors 0.35, teacher corrections 0.25,
                  normal translation 0.25, retention 0.15

Both start from the same verified R5 checkpoint and inherit its optimizer state. The
learning rate is the R5 peak times 0.3 under a new cosine schedule; the fixed probe and a
verified checkpoint come every 64 updates. The caller supplies the stage rows (reference
rows or teacher-token rows), the frozen model and a guard; this module confers no data or
promotion authority and never replays a run.

A third arm, `repeat`, is a rung of the R38-R5 ladder: the R5 recipe again over the R5
sample list, with the R5 learning-rate schedule and a verified checkpoint every 32 updates.
Rung 3 starts from the 128-step R5 checkpoint; a later rung starts from the verified
checkpoint of an earlier one, which carries the rung's own configuration.
"""
import copy
import hashlib
import io
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import torch

from real_driver import (_adapter_identity, _gpu_memory, _verify_final_reload,
                         _weight_norm, write)
from response_ce import response_ce

import b01_driver

ARMS = ('uniform', 'curriculum', 'repeat')
POOLS = ('persistent_errors', 'teacher_corrections', 'normal_translation', 'retention')
ORIGINS = ('ALT_REFERENCE', 'K128_TEACHER_TOKENS')
MIX = {'persistent_errors': 0.35, 'teacher_corrections': 0.25,
       'normal_translation': 0.25, 'retention': 0.15}
STAGE = {'initial_optimizer_steps': 128, 'learning_rate_multiplier': 0.3,
         'checkpoint_interval': 64, 'gradient_accumulation': b01_driver.ACCUM,
         'warmup_steps': b01_driver.WARMUP, 'seed': b01_driver.SEED, 'max_row_repeats': 8}
# A rung of the R38-R5 ladder: the R5 schedule again (peak learning rate, six warmup
# updates, a new cosine), checkpoints every 32 updates. Rung 3 starts from the 128-step
# checkpoint and ends at 256; rung 4 starts from the 256-step checkpoint, runs 256 updates
# (eight passes of the sample list) under one cosine and ends at 512.
RUNG = dict(STAGE, learning_rate_multiplier=1.0, checkpoint_interval=32, max_row_repeats=8)
RUNG_LONG = dict(RUNG, initial_optimizer_steps=256, checkpoint_interval=64)
RUNG_STARTS = {128: RUNG, 256: RUNG_LONG}   # the rungs of the ladder by their start step
RUNG_PASSED_BEFORE = 4   # passes of the R5 sample list that steps 1-128 consumed
DIRECTIONS = b01_driver.DIRECTIONS
MAX_GRAD_NORM = b01_driver.MAX_GRAD_NORM


def validate_stage_rows(panel, arm):
    if set(panel) != {'train', 'probe', 'generation'} or arm not in ARMS:
        raise ValueError('fixed roles and a known arm required')
    records, groups = set(), set()
    per_direction = {direction: Counter() for direction in DIRECTIONS}
    for row in panel['train']:
        ids, start = row.get('ids'), row.get('start')
        if (not isinstance(ids, list) or type(start) is not int or not 1 <= start < len(ids)
                or len(ids) > 512 or any(type(t) is not int or t < 0 for t in ids)):
            raise ValueError('row geometry')
        if (row.get('direction') not in DIRECTIONS or not row.get('group')
                or (arm != 'repeat' and (row.get('pool') not in POOLS
                                         or row.get('origin') not in ORIGINS))):
            raise ValueError('row identity, pool or origin')
        # The R5 sample list is a multiset (rows plus seeded repeats), taken as it is.
        if arm != 'repeat' and row.get('token_record_sha256') in records:
            raise ValueError('duplicate training token record')
        records.add(row['token_record_sha256'])
        groups.add(row['group'])
        per_direction[row['direction']][row.get('pool', 'repeat')] += 1
    for direction in DIRECTIONS:
        if sum(per_direction[direction].values()) < 2 * b01_driver.ACCUM:
            raise ValueError('too few training rows in ' + direction)
        if arm == 'curriculum' and any(per_direction[direction][pool] == 0 for pool in POOLS):
            raise ValueError('every pool needs training rows in ' + direction)
    evaluation_groups = {row['group'] for role in ('probe', 'generation') for row in panel[role]}
    if groups & evaluation_groups:
        raise ValueError('train/evaluation family isolation')


def pool_draws(weights, capacity, total, rng):
    """Draw totals per pool that follow `weights` and sum to `total`. A pool never draws
    more than its rows can carry under the repeat cap; its overflow flows to the others."""
    totals = dict.fromkeys(weights, 0)
    remaining = total
    while remaining > 0:
        active = [pool for pool, count in totals.items() if count < capacity[pool]]
        if not active:
            raise ValueError('the repeat cap leaves too few rows for the stage size')
        weight_sum = sum(weights[pool] for pool in active)
        quotas = {pool: remaining * weights[pool] / weight_sum for pool in active}
        for pool in active:
            added = min(int(quotas[pool]), capacity[pool] - totals[pool])
            totals[pool] += added
            remaining -= added
        # What the floors left over goes to the largest fractional parts.
        for pool in sorted(active, key=lambda q: (-(quotas[q] - int(quotas[q])), rng.random())):
            if remaining <= 0:
                break
            if totals[pool] < capacity[pool]:
                totals[pool] += 1
                remaining -= 1
    return totals


def spread(rows, count, rng):
    """`count` draws of `rows` as evenly as possible; which rows take the odd draw is seeded."""
    base, extra = divmod(count, len(rows))
    chosen = set(id(row) for row in rng.sample(rows, extra))
    return [row for row in rows for _ in range(base + (id(row) in chosen))]


def stage_schedule(train_rows, arm, *, steps=STAGE['initial_optimizer_steps'],
                   accum=b01_driver.ACCUM, seed=STAGE['seed'], cap=STAGE['max_row_repeats']):
    """The micro-samples of one stage: `steps` updates of `accum` samples, half per direction.
    The mix (or, for the uniform arm, the pool sizes) fixes each pool's share of a
    direction; every row of a pool is drawn about equally often."""
    if arm not in ARMS or steps * accum % 2 or cap < 1:
        raise ValueError('stage schedule parameters')
    rng = random.Random(seed)
    queues = {}
    for direction in DIRECTIONS:
        rows = [row for row in train_rows if row['direction'] == direction]
        members = {pool: [row for row in rows if row['pool'] == pool] for pool in POOLS}
        if arm == 'curriculum':
            if any(not members[pool] for pool in POOLS):
                raise ValueError('every pool needs training rows in ' + direction)
            weights = dict(MIX)
        else:
            weights = {pool: len(members[pool]) for pool in POOLS}
        draws = pool_draws(weights, {pool: len(members[pool]) * cap for pool in POOLS},
                           steps * accum // 2, rng)
        queue = []
        for pool in POOLS:
            if members[pool]:  # the uniform arm may find no row of a pool in a direction
                queue.extend(spread(members[pool], draws[pool], rng))
        rng.shuffle(queue)
        queues[direction] = queue
    schedule = []
    for step in range(steps):
        micro = [queues[direction][2 * step + index]
                 for direction in DIRECTIONS for index in range(accum // 2)]
        rng.shuffle(micro)
        schedule.extend(micro)
    return schedule


def repeat_schedule(train_rows, *, steps=RUNG['initial_optimizer_steps'],
                   accum=b01_driver.ACCUM, first=RUNG_PASSED_BEFORE, seed=RUNG['seed']):
    """Whole passes over the fixed sample list of the R5 recipe, each a seeded reshuffle
    exactly as `b01_driver.train_schedule` does it: pass number `n` is drawn with seed
    42 + n. Steps 1-128 consumed passes 0-3, so rung 3 runs passes 4-7."""
    passes, rest = divmod(steps * accum, len(train_rows))
    if rest or passes < 1:
        raise ValueError('the rung must cover whole passes over the sample list')
    schedule = []
    for number in range(first, first + passes):
        schedule += random.Random(seed + number).sample(train_rows, len(train_rows))
    return schedule


def schedule_summary(schedule):
    counts = Counter(row['token_record_sha256'] for row in schedule)
    return {'micro_samples': len(schedule),
            'max_row_repeats': max(counts.values()),
            'pools': dict(Counter('%s:%s' % (row['direction'], row.get('pool', 'repeat'))
                                 for row in schedule)),
            'origins': dict(Counter(row.get('origin', 'ALT_REFERENCE') for row in schedule))}


def stage_learning_rate(update, base_lr, steps, warmup, multiplier):
    """Update 1..steps of the stage: a new warmup and cosine from the reduced peak."""
    if update <= warmup:
        return base_lr * multiplier * update / warmup
    progress = (update - 1 - warmup) / (steps - warmup)
    return base_lr * multiplier * 0.5 * (1 + math.cos(math.pi * progress))


def rung_config(start_step):
    """The configuration of the rung of the R5 ladder that starts from R5 step `start_step`."""
    if start_step not in RUNG_STARTS:
        raise ValueError('no rung of the ladder starts from step %d' % start_step)
    return RUNG_STARTS[start_step]


def stage_label(arm, start_step):
    """Rungs of the R5 ladder by number: rung 3 starts at 128 steps, rung 4 at 256."""
    if arm == 'repeat':
        return 'R38_R5_B01_RUNG_%d' % (3 if start_step == 128 else 4)
    return 'R38_R6_B01_CONTINUED'


def stable_identity(identity):
    """Process-independent part of the frozen model identity (as in b01_driver.resume_state):
    the weight checksum, the tensor names, their order and the version counters. Object ids
    and data pointers differ from one process to the next; any other shape compares as it is."""
    entries = identity[1] if isinstance(identity, (tuple, list)) and len(identity) == 2 else None
    if (isinstance(identity, (tuple, list)) and isinstance(identity[0], str)
            and isinstance(entries, (tuple, list)) and entries
            and all(isinstance(e, (tuple, list)) and len(e) == 4 and type(e[3]) is int
                    for e in entries)):
        return identity[0], tuple((e[0], e[3]) for e in entries)
    return identity


def load_start(adapter, checkpoint, *, expected_sha256, expected_step, stage1_config_sha256,
               stage1_dataset_sha256, source_commit, model_identity, lr, weight_decay,
               stage_arm=None, stage_config_sha256=None, start_source_commit=None,
               start_stage_arm=None):
    """The verified checkpoint a rung or a stage starts from, or, with `stage_arm`, the
    checkpoint of an earlier segment of that arm: adapter, optimizer with its moments and
    step counts, and RNG state. Nothing loads unless the hash and every identity match.

    A start was written by the commit its training receipt names (`start_source_commit`),
    which is not the commit of this run. It is an R5 checkpoint (no arm, the R5 training
    configuration), or, with `start_stage_arm`, the checkpoint of a rung of the ladder that
    carries that arm and the rung configuration; a segment checkpoint was written by this
    run's commit.
    """
    raw = Path(checkpoint).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise RuntimeError('stage start hash drift')
    saved = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    from_stage = stage_arm is not None
    written_by = source_commit if from_stage else (start_source_commit or source_commit)
    if (saved.get('step') != expected_step or type(expected_step) is not int
            or saved.get('arm') != 'B01' or saved.get('source_commit') != written_by
            or saved.get('dataset_manifest_sha256') != stage1_dataset_sha256
            or stable_identity(saved.get('model_identity')) != stable_identity(model_identity)
            or (not from_stage and (saved.get('stage_arm') != start_stage_arm
                                    or saved.get('training_config_sha256') != stage1_config_sha256))
            or (from_stage and (saved.get('stage_arm') != stage_arm
                                or saved.get('training_config_sha256') != stage_config_sha256
                                or saved.get('stage1_training_config_sha256')
                                != stage1_config_sha256))):
        raise RuntimeError('stage %s identity mismatch' % ('segment' if from_stage else 'start'))
    fresh = copy.deepcopy(adapter)
    fresh.load_state_dict(saved['adapter'], strict=True)
    if _adapter_identity(fresh) != saved.get('adapter_identity'):
        raise RuntimeError('stage start adapter identity mismatch')
    optimizer = torch.optim.AdamW(fresh.parameters(), lr=lr, weight_decay=weight_decay)
    optimizer.load_state_dict(saved['optimizer'])
    parameters = [p for group in optimizer.param_groups for p in group['params']]
    states = list(optimizer.state_dict()['state'].values())
    if len(states) != len(parameters) or any(
            not bool(torch.isfinite(value).all())
            for state in states for value in state.values() if isinstance(value, torch.Tensor)):
        raise RuntimeError('stage start optimizer state incomplete or nonfinite')
    if not isinstance(saved.get('cpu_rng'), torch.Tensor):
        raise RuntimeError('stage start missing cpu_rng')
    torch.set_rng_state(saved['cpu_rng'])
    if torch.cuda.is_available():
        if not isinstance(saved.get('cuda_rng'), torch.Tensor):
            raise RuntimeError('stage start missing cuda_rng')
        torch.cuda.set_rng_state(saved['cuda_rng'])
    return fresh, optimizer, saved


def run_stage(out, panel, adapter, hidden, logits, *, arm, start, guard, frozen_identity,
              expected_frozen, eos, device='cpu', lr=0.0001, weight_decay=0.01, source_commit,
              dataset_manifest_sha256, stage_config, stop_after=None, resume=None):
    """`stage_config` updates of arm `arm` from the R5 checkpoint described by `start`
    ({'path', 'sha256', 'step', 'training_config_sha256', 'dataset_manifest_sha256'}), never
    replayed.

    The shared GPU lease is shorter than the stage, so an arm runs as segments.
    `stop_after` ends this run at a verified checkpoint before the last update; `resume`
    ({'path', 'sha256', 'step', 'arm'}) continues the arm from such a checkpoint of an
    earlier segment. The schedule and the learning rate depend on the update index only,
    so the segments compose into the uninterrupted stage."""
    validate_stage_rows(panel, arm)
    steps, accum = stage_config['initial_optimizer_steps'], stage_config['gradient_accumulation']
    every = stage_config['checkpoint_interval']
    if (steps % every or accum != b01_driver.ACCUM or not source_commit
            or len(dataset_manifest_sha256) != 64):
        raise ValueError('stage config')
    stop_after = steps if stop_after is None else stop_after
    if type(stop_after) is not int or stop_after % every or not every <= stop_after <= steps:
        raise ValueError('stop after must be a checkpoint update of the stage')
    if resume is not None and (stop_after != steps or type(resume.get('step')) is not int
                               or resume['step'] % every
                               or not every <= resume['step'] - start['step'] < steps
                               or resume.get('arm') != arm):
        raise ValueError('a resumed segment runs from a checkpoint update to the end of the stage')
    last_update = stop_after
    dev = torch.device(device)
    if dev.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('CUDA unavailable')
        if dev.index is None:
            dev = torch.device('cuda', torch.cuda.current_device())
    if type(eos) is not int or eos < 0:
        raise ValueError('EOS')

    def bound(module):
        # Rebind after every explicit swap of the adapter object (start load, reload).
        current = dict(module.named_parameters())
        if not current or any(not p.requires_grad or p.device != dev for p in current.values()):
            raise ValueError('adapter parameters/device')
        return current

    def check():
        guard()
        if frozen_identity() != expected_frozen:
            raise RuntimeError('frozen identity drift')

    config_digest = b01_driver.digest(stage_config)
    if arm == 'repeat' and start['step'] * accum % len(panel['train']):
        raise ValueError('the start of a rung sits at a whole pass of the sample list')
    label = stage_label(arm, start['step'])
    # A rung goes on with the passes of the sample list where its start checkpoint left them.
    schedule = (repeat_schedule(panel['train'], steps=steps, seed=stage_config['seed'],
                                first=start['step'] * accum // len(panel['train']))
                if arm == 'repeat' else
                stage_schedule(panel['train'], arm, steps=steps, seed=stage_config['seed'],
                               cap=stage_config['max_row_repeats']))
    out = Path(out)
    out.mkdir(mode=0o700, exist_ok=False)
    base_dir, arm_dir = out / 'BASE', out / 'B01'
    base_dir.mkdir(mode=0o700)
    arm_dir.mkdir(mode=0o700)
    run_started = time.monotonic()
    write(out / 'attempt.json', {
        'status': 'RESERVED_NO_REPLAY', 'scope': 'B01_DEVELOPMENT_ONLY',
        'stage': label,
        'arm': arm, 'source_commit': source_commit, 'dataset_manifest_sha256': dataset_manifest_sha256,
        'stage_config': stage_config, 'stage_config_sha256': config_digest,
        'model_identity': expected_frozen, 'promotion_eligible': False,
        'start': dict(start, path=str(start['path'])), 'schedule': schedule_summary(schedule),
        'segment': {'first_update': (resume['step'] - start['step'] + 1) if resume else 1,
                    'last_update': last_update, 'stop_after': stop_after},
        'resumed_from': dict(resume, path=str(resume['path'])) if resume else None})
    phase, train_seconds = 'LOAD_START', 0.0
    totals, base_step, checkpoints, step_records = {}, 0, [], []
    try:
        check()
        if resume is None:
            adapter, optimizer, saved = load_start(
                adapter, start['path'], expected_sha256=start['sha256'], expected_step=start['step'],
                stage1_config_sha256=start['training_config_sha256'],
                stage1_dataset_sha256=start['dataset_manifest_sha256'], source_commit=source_commit,
                model_identity=frozen_identity(), lr=lr, weight_decay=weight_decay,
                start_source_commit=start.get('source_commit'), start_stage_arm=start.get('stage_arm'))
        else:
            adapter, optimizer, saved = load_start(
                adapter, resume['path'], expected_sha256=resume['sha256'],
                expected_step=resume['step'], stage1_config_sha256=start['training_config_sha256'],
                stage1_dataset_sha256=dataset_manifest_sha256, source_commit=source_commit,
                model_identity=frozen_identity(), lr=lr, weight_decay=weight_decay,
                stage_arm=arm, stage_config_sha256=config_digest)
        # A segment goes on where its checkpoint stopped; a start trains from its first update.
        base_step = start['step']
        first_update = saved.get('stage_updates', 0) + 1 if resume is not None else 1
        params = bound(adapter)
        phase = 'BEFORE_PROBE'
        # The loaded state must reproduce the checkpoint's own probe before any update.
        before = b01_driver.probe_rows(panel['probe'], adapter, hidden, logits, check, dev)
        write(arm_dir / 'probe-before.json', before)
        expected, actual = saved['validation_result']['after'], b01_driver.summarize_probe(before)
        if ((actual['rows'], actual['tokens']) != (expected['rows'], expected['tokens'])
                or any(abs(actual['directions'][d]['weighted_nll']
                           - expected['directions'][d]['weighted_nll']) > 1e-6 for d in DIRECTIONS)):
            raise RuntimeError('stage start does not reproduce the checkpoint probe')
        totals, train_seconds = dict(saved['totals']), float(saved['train_seconds'])
        phase = 'TRAIN'
        for update in range(first_update, last_update + 1):
            micro = schedule[(update - 1) * accum:update * accum]
            current_lr = stage_learning_rate(update, lr, steps, stage_config['warmup_steps'],
                                             stage_config['learning_rate_multiplier'])
            for group in optimizer.param_groups:
                group['lr'] = current_lr
            optimizer.zero_grad(set_to_none=True)
            previous = {name: p.detach().clone() for name, p in params.items()}
            micro_losses = []
            started = time.monotonic()
            for row in micro:
                check()
                ids = torch.tensor(row['ids'], device=dev, dtype=torch.long)
                loss = response_ce(hidden(adapter, ids, True), ids, row['start'], logits,
                                   chunk=8, training=True)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError('nonfinite training loss')
                (loss / accum).backward()
                micro_losses.append(float(loss.detach()))
            check()
            grad_norms = {}
            for name, parameter in params.items():
                if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
                    raise RuntimeError('missing/nonfinite gradient')
                grad_norms[name] = float(parameter.grad.detach().float().norm())
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), MAX_GRAD_NORM))
            if not math.isfinite(gradient_norm) or max(grad_norms.values()) <= 0:
                raise RuntimeError('ineffective gradient')
            optimizer.step()
            change_norms = {name: float((p.detach().float() - previous[name].float()).norm())
                            for name, p in params.items()}
            change_norm = math.sqrt(sum(value * value for value in change_norms.values()))
            if not math.isfinite(change_norm) or change_norm <= 0:
                raise RuntimeError('adapter did not change')
            if not any(change_norms[name] > 0 for name in change_norms if name.endswith('up.weight')):
                raise RuntimeError('no effective output projection update')
            if not all(bool(torch.isfinite(p).all()) for p in params.values()):
                raise RuntimeError('nonfinite adapter')
            optimizer.zero_grad(set_to_none=True)
            check()
            elapsed = time.monotonic() - started
            train_seconds += elapsed
            tokens = sum(len(row['ids']) - row['start'] for row in micro)
            totals['optimizer_steps'] += 1
            totals['micro_steps'] += accum
            totals['supervised_tokens'] += tokens
            memory = _gpu_memory(dev)
            step = base_step + update
            record = {
                'step': step, 'stage_update': update, 'global_step': step, 'micro_steps': accum,
                'learning_rate': current_lr, 'weight_decay': weight_decay,
                'train_loss': sum(micro_losses) / accum, 'micro_losses': micro_losses,
                'ce_loss': sum(micro_losses) / accum,
                'retention_loss': 0.0, 'kd_loss': 0.0, 'semantic_loss': 0.0,
                'gradient_norm': gradient_norm,
                'gradient_norm_post_clip': min(gradient_norm, MAX_GRAD_NORM),
                'gradient_norms': grad_norms,
                'adapter_weight_norm': _weight_norm(params.values()),
                'adapter_change_norm': change_norm,
                'adapter_change_norms': change_norms,
                'train_tokens': tokens,
                'training_tokens_per_second': tokens / elapsed,
                'optimizer_step_seconds': elapsed,
                'direction_tokens': {direction: sum(len(row['ids']) - row['start'] for row in micro
                                                   if row['direction'] == direction) for direction in DIRECTIONS},
                'micro_samples': [{'token_record_sha256': row['token_record_sha256'],
                                   'direction': row['direction'], 'pool': row.get('pool', 'repeat'),
                                   'origin': row.get('origin', 'ALT_REFERENCE'),
                                   'tokens': len(row['ids']) - row['start']} for row in micro],
                'gpu': memory, 'elapsed_seconds': elapsed,
                'gpu_memory_allocated': memory['allocated_bytes'],
                'gpu_memory_reserved': memory['reserved_bytes'],
                'model_identity': frozen_identity(), 'frozen_unchanged': True,
            }
            write(arm_dir / ('%03d.result.json' % step), record)
            step_records.append(record)
            if update % every and update != last_update:
                continue
            phase = 'CHECKPOINT'
            after = b01_driver.probe_rows(panel['probe'], adapter, hidden, logits, check, dev)
            write(arm_dir / ('probe-%03d.json' % step), after)
            # The R5 start carries its own base probe; a segment checkpoint carries that
            # probe onward under the stage's key.
            carried = saved['validation_result']
            validation = {'r5_base': carried['r5_base'] if 'r5_base' in carried else carried['base'],
                          'before': b01_driver.summarize_probe(before),
                          'after': b01_driver.summarize_probe(after)}
            checkpoint = arm_dir / ('%03d.pt' % step)
            adapter_identity = _adapter_identity(adapter)
            payload = {
                'arm': 'B01', 'stage_arm': arm, 'step': step, 'global_step': step,
                'optimizer_steps': step, 'stage_updates': update,
                'adapter': {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()},
                'optimizer': optimizer.state_dict(), 'cpu_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                'model_identity': frozen_identity(), 'adapter_identity': adapter_identity,
                'source_commit': source_commit, 'dataset_manifest_sha256': dataset_manifest_sha256,
                'training_config_sha256': config_digest,
                'stage1_training_config_sha256': saved['training_config_sha256'],
                'validation_result': validation,
                'totals': dict(totals), 'train_seconds': train_seconds,
                'started_from_step': base_step,
            }
            with checkpoint.open('xb') as handle:
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            adapter, optimizer, reload_record = _verify_final_reload(
                adapter, optimizer, checkpoint, step=step, arm='B01',
                lr=optimizer.param_groups[0]['lr'],
                weight_decay=weight_decay, model_identity=frozen_identity(),
                expected_frozen=expected_frozen, adapter_identity=adapter_identity,
                source_commit=source_commit, dataset_manifest_sha256=dataset_manifest_sha256,
                training_config_sha256=config_digest, checkpoint_sha256=checkpoint_sha)
            write(arm_dir / ('reload-%03d.json' % step), reload_record)
            params = bound(adapter)
            checkpoints.append({'step': step, 'path': checkpoint.name, 'sha256': checkpoint_sha,
                                'adapter_identity': adapter_identity, 'reload_verified': True,
                                'probe': validation['after']})
            phase = 'TRAIN'
        if (totals['optimizer_steps'] != base_step + last_update
                or totals['micro_steps'] != (base_step + last_update) * accum):
            raise RuntimeError('stage totals mismatch')
        complete = last_update == steps
        segment = {'first_update': first_update, 'last_update': last_update,
                   'stop_after': stop_after, 'complete_stage': complete}
        write(arm_dir / 'probe-after.json', after)
        write(arm_dir / 'reload.json', reload_record)
        write(arm_dir / 'checkpoints.json', {
            'recovery': 'EXPLICIT_CHECKPOINT_RELOAD_VERIFIED_NO_AUTOMATIC_RESUME',
            'checkpoints': checkpoints, 'segment': segment,
            'started_from': dict(start, path=str(start['path'])), 'validation_result': validation})
        result = {
            'status': 'DEVELOPMENT_TRAINING_TERMINAL' if complete
            else 'DEVELOPMENT_TRAINING_SEGMENT_END', 'promotion_eligible': False,
            'stage': label, 'arm': arm, 'segment': segment,
            'resumed_from': dict(resume, path=str(resume['path'])) if resume else None,
            'totals': totals, 'train_seconds': train_seconds,
            'wall_seconds': time.monotonic() - run_started,
            'source_commit': source_commit, 'dataset_manifest_sha256': dataset_manifest_sha256,
            'stage_config': stage_config, 'stage_config_sha256': config_digest,
            'model_identity': expected_frozen, 'checkpoint_sha256': checkpoints[-1]['sha256'],
            'checkpoints': checkpoints, 'start_step': base_step, 'probe': validation,
            'steps': step_records, 'final_reload': reload_record,
            'schedule': schedule_summary(schedule),
        }
        write(out / 'terminal.json', result)
        return result
    except Exception as exc:
        write(out / 'terminal.json', {
            'status': 'FAILED_NO_REPLAY', 'phase': phase,
            'error_type': type(exc).__name__, 'error': str(exc), 'totals': totals,
            'promotion_eligible': False,
        })
        raise
