"""R38-R6 B02: selective multi-teacher distillation, the training loop.

The loop is that of the B01 stage (stage2_driver.run_stage: a verified start that must
reproduce its own probe, AdamW with a warmup and a cosine at the reduced peak, a verified
checkpoint every `checkpoint_interval` updates, an explicit reload) with one difference, the
supervision of a micro-sample. A micro-sample is one forward pass over a row with one or two
loss terms:

  translation    the response cross-entropy on the row's target tokens
  distillation   the output distillation of response_kd.py against the teacher's distribution

The schedule is a list of updates; an update is a list of samples, a sample a pair
(row, terms) where `terms` is a list of (name, coefficient) whose coefficients sum to one:
every sample counts as one micro-sample whatever it carries, so arms with different
supervision share one budget. The caller supplies the rows, the schedule, the frozen model
and a guard; this module confers no data or promotion authority and never replays a run.
"""
import hashlib
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / 'b01', HERE.parents[1] / 'r38_r5' / 'b01', HERE.parents[1] / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch

from real_driver import (_adapter_identity, _gpu_memory, _verify_final_reload,
                         _weight_norm, write)
from response_ce import response_ce

import b01_driver
import stage2_driver
from response_kd import response_kd

TERMS = ('translation', 'distillation')
DIRECTIONS = b01_driver.DIRECTIONS
MAX_GRAD_NORM = b01_driver.MAX_GRAD_NORM
LABEL = 'R38_R6_B02_DISTILLATION'


def schedule_summary(schedule):
    """Counts of the samples of a schedule: by row, by term set and by pool."""
    samples = [sample for update in schedule for sample in update]
    counts = Counter(row['token_record_sha256'] for row, _ in samples)
    return {
        'updates': len(schedule), 'samples': len(samples),
        'max_row_repeats': max(counts.values()) if counts else 0,
        'term_sets': dict(sorted(Counter('+'.join(sorted(name for name, _ in terms))
                                         for _, terms in samples).items())),
        'term_weight': {name: sum(weight for _, terms in samples for term, weight in terms if term == name)
                        for name in TERMS},
        'pools': dict(sorted(Counter('%s:%s' % (row['direction'], row['pool'])
                                     for row, _ in samples).items()))}


def validate_schedule(schedule, panel, config):
    """`initial_optimizer_steps` updates of `gradient_accumulation` samples over the training
    rows, half per direction; every distillation term sits on a row that carries the teacher's
    distribution."""
    steps, accum = config['initial_optimizer_steps'], config['gradient_accumulation']
    if len(schedule) != steps or accum != b01_driver.ACCUM:
        raise ValueError('the schedule must hold the updates of the stage')
    known = {row['token_record_sha256']: row for row in panel['train']}
    for update in schedule:
        if len(update) != accum:
            raise ValueError('every update holds the same number of samples')
        directions = dict.fromkeys(DIRECTIONS, 0)
        for row, terms in update:
            if known.get(row['token_record_sha256']) is not row or not terms:
                raise ValueError('a sample is not a training row, or has no term')
            if (any(name not in TERMS or not 0.0 < weight <= 1.0 for name, weight in terms)
                    or len({name for name, _ in terms}) != len(terms)
                    or abs(sum(weight for _, weight in terms) - 1.0) > 1e-9):
                raise ValueError('sample terms or coefficients')
            if any(name == 'distillation' for name, _ in terms):
                candidates, probabilities = row.get('teacher_ids'), row.get('teacher_probs')
                length = len(row['ids']) - row['start']
                if (not candidates or not probabilities
                        or len(candidates) != length or len(probabilities) != length
                        or any(len(ids) != len(probs) or not ids
                               for ids, probs in zip(candidates, probabilities))):
                    raise ValueError('a distillation term without the teacher distribution of the row')
            directions[row['direction']] += 1
        if any(directions[d] != accum // 2 for d in DIRECTIONS):
            raise ValueError('every update holds half of its samples per direction')


def tensors_of(row, device):
    """The tensors of a row's tokens and, when it carries one, of the teacher's distribution."""
    out = {'ids': torch.tensor(row['ids'], device=device, dtype=torch.long)}
    if 'teacher_ids' in row:
        out['teacher_ids'] = torch.tensor(row['teacher_ids'], device=device, dtype=torch.long)
        out['teacher_probs'] = torch.tensor(row['teacher_probs'], device=device, dtype=torch.float32)
    return out


def sample_loss(row, tensors, terms, hidden_state, logits, *, temperature):
    """The weighted loss of one sample, and its terms as detached numbers."""
    total, parts = None, {}
    for name, weight in terms:
        if name == 'translation':
            term = response_ce(hidden_state, tensors['ids'], row['start'], logits, chunk=8, training=True)
        else:
            term = response_kd(hidden_state, tensors['ids'], row['start'], tensors['teacher_ids'],
                               tensors['teacher_probs'], logits, temperature=temperature, chunk=8,
                               training=True)
        if not bool(torch.isfinite(term)):
            raise RuntimeError('nonfinite %s loss' % name)
        total = weight * term if total is None else total + weight * term
        parts[name] = float(term.detach()) * weight
    return total, parts


def run_distillation(out, panel, adapter, hidden, logits, *, arm, schedule, start, guard,
                     frozen_identity, expected_frozen, eos, device='cpu', lr=0.0001,
                     weight_decay=0.01, source_commit, dataset_manifest_sha256, config,
                     stop_after=None, resume=None, temperature=1.0):
    """`config['initial_optimizer_steps']` updates of arm `arm` from the checkpoint `start`
    describes ({'path', 'sha256', 'step', 'training_config_sha256', 'dataset_manifest_sha256',
    and for the checkpoint of a stage arm 'source_commit' and 'stage_arm'}), never replayed.

    `stop_after` ends this run at a verified checkpoint before the last update; `resume`
    ({'path', 'sha256', 'step', 'arm'}) continues the arm from such a checkpoint of an earlier
    segment. The schedule and the learning rate depend on the update index only, so the
    segments compose into the uninterrupted run."""
    stage2_driver.validate_stage_rows(panel, 'uniform')
    validate_schedule(schedule, panel, config)
    steps, accum = config['initial_optimizer_steps'], config['gradient_accumulation']
    every = config['checkpoint_interval']
    if steps % every or not source_commit or len(dataset_manifest_sha256) != 64:
        raise ValueError('distillation config')
    if type(temperature) not in (int, float) or not 0.0 < temperature <= 10.0:
        raise ValueError('temperature')
    stop_after = steps if stop_after is None else stop_after
    if type(stop_after) is not int or stop_after % every or not every <= stop_after <= steps:
        raise ValueError('stop after must be a checkpoint update')
    if resume is not None and (stop_after != steps or type(resume.get('step')) is not int
                               or resume['step'] % every
                               or not every <= resume['step'] - start['step'] < steps
                               or resume.get('arm') != arm):
        raise ValueError('a resumed segment runs from a checkpoint update to the end')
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

    digest = b01_driver.digest(config)
    out = Path(out)
    out.mkdir(mode=0o700, exist_ok=False)
    base_dir, arm_dir = out / 'BASE', out / 'B01'
    base_dir.mkdir(mode=0o700)
    arm_dir.mkdir(mode=0o700)
    run_started = time.monotonic()
    write(out / 'attempt.json', {
        'status': 'RESERVED_NO_REPLAY', 'scope': 'B02_DEVELOPMENT_ONLY', 'stage': LABEL, 'arm': arm,
        'source_commit': source_commit, 'dataset_manifest_sha256': dataset_manifest_sha256,
        'config': config, 'config_sha256': digest, 'temperature': float(temperature),
        'model_identity': expected_frozen, 'promotion_eligible': False,
        'start': dict(start, path=str(start['path'])), 'schedule': schedule_summary(schedule),
        'segment': {'first_update': (resume['step'] - start['step'] + 1) if resume else 1,
                    'last_update': last_update, 'stop_after': stop_after},
        'resumed_from': dict(resume, path=str(resume['path'])) if resume else None})
    # The tensors of a row are built once and reused by every sample that holds the row.
    tensors = {id(row): tensors_of(row, dev)
               for update in schedule for row, _ in update}
    phase, train_seconds = 'LOAD_START', 0.0
    totals, base_step, checkpoints, step_records = {}, 0, [], []
    try:
        check()
        if resume is None:
            adapter, optimizer, saved = stage2_driver.load_start(
                adapter, start['path'], expected_sha256=start['sha256'], expected_step=start['step'],
                stage1_config_sha256=start['training_config_sha256'],
                stage1_dataset_sha256=start['dataset_manifest_sha256'], source_commit=source_commit,
                model_identity=frozen_identity(), lr=lr, weight_decay=weight_decay,
                start_source_commit=start.get('source_commit'), start_stage_arm=start.get('stage_arm'))
        else:
            adapter, optimizer, saved = stage2_driver.load_start(
                adapter, resume['path'], expected_sha256=resume['sha256'],
                expected_step=resume['step'], stage1_config_sha256=start['training_config_sha256'],
                stage1_dataset_sha256=dataset_manifest_sha256, source_commit=source_commit,
                model_identity=frozen_identity(), lr=lr, weight_decay=weight_decay,
                stage_arm=arm, stage_config_sha256=digest)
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
            raise RuntimeError('the start does not reproduce the checkpoint probe')
        totals, train_seconds = dict(saved['totals']), float(saved['train_seconds'])
        phase = 'TRAIN'
        for update in range(first_update, last_update + 1):
            samples = schedule[update - 1]
            current_lr = stage2_driver.stage_learning_rate(
                update, lr, steps, config['warmup_steps'], config['learning_rate_multiplier'])
            for group in optimizer.param_groups:
                group['lr'] = current_lr
            optimizer.zero_grad(set_to_none=True)
            previous = {name: p.detach().clone() for name, p in params.items()}
            sample_losses, term_losses, started = [], {}, time.monotonic()
            for row, terms in samples:
                check()
                loss, parts = sample_loss(row, tensors[id(row)], terms,
                                          hidden(adapter, tensors[id(row)]['ids'], True), logits,
                                          temperature=temperature)
                (loss / accum).backward()
                sample_losses.append(float(loss.detach()))
                for name, value in parts.items():
                    term_losses.setdefault(name, []).append(value)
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
            tokens = sum(len(row['ids']) - row['start'] for row, _ in samples)
            totals['optimizer_steps'] += 1
            totals['micro_steps'] += accum
            totals['supervised_tokens'] += tokens
            memory = _gpu_memory(dev)
            step = base_step + update
            record = {
                'step': step, 'stage_update': update, 'global_step': step, 'micro_steps': accum,
                'learning_rate': current_lr, 'weight_decay': weight_decay,
                'train_loss': sum(sample_losses) / accum, 'micro_losses': sample_losses,
                'ce_loss': sum(term_losses.get('translation', [])) / accum,
                'kd_loss': sum(term_losses.get('distillation', [])) / accum,
                'retention_loss': 0.0, 'semantic_loss': 0.0,
                'gradient_norm': gradient_norm,
                'gradient_norm_post_clip': min(gradient_norm, MAX_GRAD_NORM),
                'gradient_norms': grad_norms,
                'adapter_weight_norm': _weight_norm(params.values()),
                'adapter_change_norm': change_norm,
                'adapter_change_norms': change_norms,
                'train_tokens': tokens,
                'training_tokens_per_second': tokens / elapsed,
                'optimizer_step_seconds': elapsed,
                'direction_tokens': {direction: sum(len(row['ids']) - row['start'] for row, _ in samples
                                                   if row['direction'] == direction) for direction in DIRECTIONS},
                'micro_samples': [{'token_record_sha256': row['token_record_sha256'],
                                   'direction': row['direction'], 'pool': row['pool'],
                                   'origin': row['origin'], 'terms': [name for name, _ in terms],
                                   'tokens': len(row['ids']) - row['start']} for row, terms in samples],
                'gpu': memory, 'elapsed_seconds': elapsed,
                'gpu_memory_allocated': memory['allocated_bytes'],
                'gpu_memory_reserved': memory['reserved_bytes'],
                'model_identity': frozen_identity(), 'frozen_unchanged': True}
            write(arm_dir / ('%03d.result.json' % step), record)
            step_records.append(record)
            if update % every and update != last_update:
                continue
            phase = 'CHECKPOINT'
            after = b01_driver.probe_rows(panel['probe'], adapter, hidden, logits, check, dev)
            write(arm_dir / ('probe-%03d.json' % step), after)
            # The R5 start carries its own base probe; a later checkpoint carries that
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
                'training_config_sha256': digest,
                'stage1_training_config_sha256': saved['training_config_sha256'],
                'validation_result': validation,
                'totals': dict(totals), 'train_seconds': train_seconds,
                'started_from_step': base_step}
            with checkpoint.open('xb') as handle:
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            adapter, optimizer, reload_record = _verify_final_reload(
                adapter, optimizer, checkpoint, step=step, arm='B01',
                lr=optimizer.param_groups[0]['lr'], weight_decay=weight_decay,
                model_identity=frozen_identity(), expected_frozen=expected_frozen,
                adapter_identity=adapter_identity, source_commit=source_commit,
                dataset_manifest_sha256=dataset_manifest_sha256, training_config_sha256=digest,
                checkpoint_sha256=checkpoint_sha)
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
            'status': 'DEVELOPMENT_TRAINING_TERMINAL' if complete else 'DEVELOPMENT_TRAINING_SEGMENT_END',
            'promotion_eligible': False, 'stage': LABEL, 'arm': arm, 'segment': segment,
            'resumed_from': dict(resume, path=str(resume['path'])) if resume else None,
            'totals': totals, 'train_seconds': train_seconds,
            'wall_seconds': time.monotonic() - run_started,
            'source_commit': source_commit, 'dataset_manifest_sha256': dataset_manifest_sha256,
            'config': config, 'stage_config_sha256': digest, 'temperature': float(temperature),
            'model_identity': expected_frozen, 'checkpoint_sha256': checkpoints[-1]['sha256'],
            'checkpoints': checkpoints, 'start_step': base_step, 'probe': validation,
            'steps': step_records, 'final_reload': reload_record,
            'schedule': schedule_summary(schedule)}
        write(out / 'terminal.json', result)
        return result
    except Exception as exc:
        write(out / 'terminal.json', {
            'status': 'FAILED_NO_REPLAY', 'phase': phase,
            'error_type': type(exc).__name__, 'error': str(exc), 'totals': totals,
            'promotion_eligible': False})
        raise
