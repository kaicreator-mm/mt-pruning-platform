"""R38-R5 B01: bounded multi-layer Adapter training plus paired generation.

Training and generation are decoupled so each can run under its own bounded
lease. The caller supplies admitted rows, the frozen model and a guard; this
module confers no data or promotion authority and never replays a run.

The baseline budget is 128 optimizer steps with a checkpoint and a fixed probe
every 32 steps. A run may start explicitly from a verified checkpoint of the
same configuration; there is no automatic resume.
"""
import copy
import hashlib
import io
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from real_driver import (_adapter_identity, _gpu_memory, _verify_final_reload,
                         _weight_norm, default_generation_cap, write)
from response_ce import response_ce

DIRECTIONS = ('my-zh', 'zh-my')
TRAIN_MICRO = 128
PROBE_ROWS = 32
GENERATION_ROWS = 16
STEPS = 128
ACCUM = 4
WARMUP = 6
CHECKPOINT_EVERY = 32
SEED = 42
MAX_GRAD_NORM = 1.0


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def digest_ids(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(',', ':')).encode()).hexdigest()


def validate_rows(rows):
    if set(rows) != {'train', 'probe', 'generation'}:
        raise ValueError('fixed roles required')
    if [len(rows[k]) for k in ('train', 'probe', 'generation')] != [TRAIN_MICRO, PROBE_ROWS, GENERATION_ROWS]:
        raise ValueError('fixed panel size')
    train_groups, eval_groups, eval_tokens = set(), set(), set()
    for role in ('train', 'probe', 'generation'):
        directions = dict.fromkeys(DIRECTIONS, 0)
        for row in rows[role]:
            ids, start = row.get('ids'), row.get('start')
            group, token = row.get('group'), row.get('token_record_sha256')
            # Generation rows carry the prompt only (start == len(ids)); supervised rows
            # must expose at least one target token after the boundary.
            boundary = (1 <= start <= len(ids)) if role == 'generation' else (1 <= start < len(ids))
            if (not isinstance(ids, list) or type(start) is not int
                    or not boundary or len(ids) > 512
                    or any(type(t) is not int or t < 0 for t in ids)):
                raise ValueError('row geometry')
            if not group or not token or row.get('direction') not in directions:
                raise ValueError('row identity')
            directions[row['direction']] += 1
            cap = row.get('generation_cap')
            if cap is not None and (type(cap) is not int or not 1 <= cap <= 192):
                raise ValueError('generation cap')
            if role == 'train':
                train_groups.add(group)
            else:
                # Probe and generation may share evaluation families; records are unique.
                if token in eval_tokens:
                    raise ValueError('duplicate evaluation token record')
                eval_tokens.add(token)
                eval_groups.add(group)
            if role == 'generation' and not isinstance(row.get('reference'), str):
                raise ValueError('generation reference text required')
        if len(set(directions.values())) != 1:
            raise ValueError('direction balance: ' + role)
    if train_groups & eval_groups:
        raise ValueError('train/evaluation family isolation')


def learning_rate(step, base_lr):
    if step <= WARMUP:
        return base_lr * step / WARMUP
    progress = (step - 1 - WARMUP) / (STEPS - WARMUP)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


def train_schedule(train_rows):
    """Whole epochs over the fixed sample multiset: epoch 0 keeps the panel order (the
    32-step rung order); later epochs are seeded reshuffles of the same rows."""
    epochs, rest = divmod(STEPS * ACCUM, len(train_rows))
    if rest or epochs < 2:
        raise ValueError('training schedule must cover whole epochs')
    schedule = list(train_rows)
    for epoch in range(1, epochs):
        schedule += random.Random(SEED + epoch).sample(train_rows, len(train_rows))
    return schedule


def checkpoint_path(arm_dir, step):
    return Path(arm_dir) / ('%03d.pt' % step)


def resume_state(adapter, checkpoint, *, expected_sha256, source_commit,
                 dataset_manifest_sha256, training_config_sha256, model_identity,
                 lr, weight_decay):
    """Explicit continuation: rebuild adapter, optimizer and RNG from a verified checkpoint.

    Nothing is resumed unless the file hash and every identity field match the run that
    is about to start. The returned objects replace the freshly initialized ones.
    """
    def stable(identity):
        """Process-independent part of the frozen identity.

        The identity pairs a checksum of the frozen weights with per-tensor storage entries
        (name, object id, data pointer, in-place version). Object ids and pointers differ
        from one process to the next, so a checkpoint written by another process can never
        match on them; the checksum, the names, their order and the version counters do.
        Any other shape is compared as it is.
        """
        entries = identity[1] if isinstance(identity, (tuple, list)) and len(identity) == 2 else None
        if (isinstance(identity, (tuple, list)) and isinstance(identity[0], str)
                and isinstance(entries, (tuple, list)) and entries
                and all(isinstance(e, (tuple, list)) and len(e) == 4 and type(e[3]) is int
                        for e in entries)):
            return identity[0], tuple((e[0], e[3]) for e in entries)
        return identity

    raw = Path(checkpoint).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise RuntimeError('resume checkpoint hash drift')
    saved = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    step = saved.get('step')
    if (type(step) is not int or step % CHECKPOINT_EVERY or not 0 <= step < STEPS
            or saved.get('arm') != 'B01'
            or saved.get('source_commit') != source_commit
            or saved.get('dataset_manifest_sha256') != dataset_manifest_sha256
            or saved.get('training_config_sha256') != training_config_sha256
            or stable(saved.get('model_identity')) != stable(model_identity)):
        raise RuntimeError('resume checkpoint identity mismatch')
    fresh = copy.deepcopy(adapter)
    fresh.load_state_dict(saved['adapter'], strict=True)
    if _adapter_identity(fresh) != saved.get('adapter_identity'):
        raise RuntimeError('resume adapter identity mismatch')
    optimizer = torch.optim.AdamW(fresh.parameters(), lr=lr, weight_decay=weight_decay)
    optimizer.load_state_dict(saved['optimizer'])
    parameters = [p for group in optimizer.param_groups for p in group['params']]
    states = list(optimizer.state_dict()['state'].values())
    if len(states) != len(parameters) or any(
            not bool(torch.isfinite(value).all())
            for state in states for value in state.values() if isinstance(value, torch.Tensor)):
        raise RuntimeError('resume optimizer state incomplete or nonfinite')
    if not isinstance(saved.get('cpu_rng'), torch.Tensor):
        raise RuntimeError('resume checkpoint missing cpu_rng')
    torch.set_rng_state(saved['cpu_rng'])
    if torch.cuda.is_available():
        if not isinstance(saved.get('cuda_rng'), torch.Tensor):
            raise RuntimeError('resume checkpoint missing cuda_rng')
        torch.cuda.set_rng_state(saved['cuda_rng'])
    return fresh, optimizer, saved


def probe_rows(rows, adapter, hidden, logits, check, device):
    """Teacher-forced response NLL on the same fixed rows before and after training."""
    output = []
    with torch.no_grad():
        for row in rows:
            check()
            ids = torch.tensor(row['ids'], device=device, dtype=torch.long)
            loss = response_ce(hidden(adapter, ids, False), ids, row['start'], logits)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('nonfinite probe')
            output.append({'token_record_sha256': row['token_record_sha256'],
                           'direction': row['direction'], 'group': row['group'],
                           'tokens': len(row['ids']) - row['start'], 'nll': float(loss)})
    return output


def summarize_probe(rows):
    total = sum(row['tokens'] for row in rows)
    by_direction = {}
    for direction in DIRECTIONS:
        subset = [row for row in rows if row['direction'] == direction]
        tokens = sum(row['tokens'] for row in subset)
        by_direction[direction] = {
            'rows': len(subset), 'tokens': tokens,
            'weighted_nll': sum(row['nll'] * row['tokens'] for row in subset) / tokens,
        }
    return {'rows': len(rows), 'tokens': total,
            'mean_nll': sum(row['nll'] for row in rows) / len(rows),
            'weighted_nll': sum(row['nll'] * row['tokens'] for row in rows) / total,
            'directions': by_direction}


def generate_panel(rows, adapter, hidden, logits, score, *, check, frozen_identity,
                   eos, device, target, name, cache=None):
    """Greedy generation over a fixed panel; writes one result per row.

    Without `cache` every token recomputes the full prefix. With `cache` the caller
    supplies a decoder exposing prefill(prompt_ids, adapter) and step(token); both must
    return the next-token logits. The decoding rule (greedy, cap, EOS) is identical.
    """
    target = Path(target)
    target.mkdir(mode=0o700, exist_ok=False)
    dev = torch.device(device)
    decoder = 'kv_cache' if cache is not None else 'full_prefix'
    records = []
    for index, row in enumerate(rows):
        check()
        cap = row.get('generation_cap')
        if cap is None:
            cap = default_generation_cap(row)
        prefix, new, margins = list(row['ids'][:row['start']]), [], []
        write(target / f'gen-{index:02d}.attempt.json', {
            'arm': name, 'token_record_sha256': row['token_record_sha256'],
            'direction': row['direction'], 'cap': cap, 'decoder': decoder,
            'model_identity': frozen_identity(),
            'adapter_identity': _adapter_identity(adapter) if adapter is not None else None,
        })
        started = time.monotonic()
        with torch.no_grad():
            for _ in range(cap):
                check()
                if cache is None:
                    ids = torch.tensor(prefix + new, device=dev, dtype=torch.long)
                    z = logits(hidden(adapter, ids, False)[:, -1:])
                else:
                    z = cache.step(new[-1]) if new else cache.prefill(prefix, adapter)
                if not bool(torch.isfinite(z).all()):
                    raise RuntimeError('nonfinite generation logits')
                # Gap between the two leading logits: a small gap marks a tie, where any
                # numerically equivalent decoder may pick the other token.
                leading = z.detach().float().topk(2, dim=-1).values[0, 0]
                margins.append(float(leading[0] - leading[1]))
                new.append(int(z.argmax(-1).item()))
                if new[-1] == eos:
                    break
        scored = score(row, list(new))
        if not isinstance(scored, dict):
            raise ValueError('score must return a dict')
        record = dict(scored)
        memory = _gpu_memory(dev)
        record.update({
            'arm': name, 'direction': row['direction'], 'group': row['group'],
            'token_record_sha256': row['token_record_sha256'],
            'prompt_tokens': row['start'],
            'reference_tokens': row.get('reference_tokens'),
            'cap': cap, 'generated_tokens': len(new),
            'generated_ids_sha256': digest_ids(new),
            # Token ids and per-step margins stay with the raw text on V100 and Drive.
            'generated_ids': list(new), 'top2_margins': margins,
            'min_top2_margin': min(margins) if margins else None,
            'eos': new[-1] == eos, 'capped': len(new) == cap and new[-1] != eos,
            'elapsed_seconds': time.monotonic() - started,
            'generation_tokens_per_second': len(new) / (time.monotonic() - started),
            'decoder': decoder,
            'decoder_stats': cache.stats() if cache is not None else None,
            'gpu': memory,
        })
        write(target / f'gen-{index:02d}.result.json', record)
        records.append(record)
    return records


def run(out, rows, adapter, hidden, logits, *, guard, frozen_identity, expected_frozen,
        eos, device='cpu', lr=0.0001, weight_decay=0.01, source_commit,
        dataset_manifest_sha256, training_config, resume=None):
    """AdamW updates to the 128-step budget with a fixed probe and checkpoint every 32 steps.

    `resume` is None for a fresh run or {'path', 'sha256'} of a verified checkpoint of the
    same configuration; training then continues from the step after that checkpoint.
    """
    validate_rows(rows)
    schedule = train_schedule(rows['train'])
    if not source_commit or len(dataset_manifest_sha256) != 64:
        raise ValueError('source/data identity required')
    optimizer_config = training_config.get('optimizer', {})
    if (optimizer_config.get('learning_rate') != lr or optimizer_config.get('weight_decay') != weight_decay
            or optimizer_config.get('gradient_accumulation') != ACCUM
            or optimizer_config.get('max_optimizer_steps') != STEPS):
        raise ValueError('training config mismatch')
    dev = torch.device(device)
    if dev.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('CUDA unavailable')
        if dev.index is None:
            dev = torch.device('cuda', torch.cuda.current_device())
    if type(eos) is not int or eos < 0:
        raise ValueError('EOS')
    def bound(module):
        # Rebind after every explicit swap of the adapter object (resume, checkpoint reload).
        current = dict(module.named_parameters())
        if not current or any(not p.requires_grad or p.device != dev for p in current.values()):
            raise ValueError('adapter parameters/device')
        return current

    params = bound(adapter)
    if any(torch.count_nonzero(p).item() for name, p in params.items() if name.endswith('up.weight')):
        raise ValueError('all up projections must be zero initialized')

    def check():
        guard()
        if frozen_identity() != expected_frozen:
            raise RuntimeError('frozen identity drift')

    out = Path(out)
    out.mkdir(mode=0o700, exist_ok=False)
    base_dir, arm_dir = out / 'BASE', out / 'B01'
    base_dir.mkdir(mode=0o700)
    arm_dir.mkdir(mode=0o700)
    totals = {'optimizer_steps': 0, 'micro_steps': 0, 'supervised_tokens': 0}
    config_digest = digest(training_config)
    run_started = time.monotonic()
    write(out / 'attempt.json', {
        'status': 'RESERVED_NO_REPLAY', 'scope': 'B01_DEVELOPMENT_ONLY',
        'source_commit': source_commit, 'dataset_manifest_sha256': dataset_manifest_sha256,
        'training_config': training_config, 'training_config_sha256': config_digest,
        'model_identity': expected_frozen, 'promotion_eligible': False,
        'steps': STEPS, 'micro_batch': 1, 'gradient_accumulation': ACCUM,
        'warmup_steps': WARMUP, 'checkpoint_every': CHECKPOINT_EVERY,
        'resume': None if resume is None else {'path': str(resume['path']), 'sha256': resume['sha256']},
    })
    phase = 'BASE_PROBE'
    train_seconds, start_step, optimizer, saved = 0.0, 0, None, None
    try:
        check()
        base_probe = probe_rows(rows['probe'], None, hidden, logits, check, dev)
        write(base_dir / 'probe.json', base_probe)
        if resume is not None:
            phase = 'RESUME'
            adapter, optimizer, saved = resume_state(
                adapter, resume['path'], expected_sha256=resume['sha256'],
                source_commit=source_commit, dataset_manifest_sha256=dataset_manifest_sha256,
                training_config_sha256=config_digest, model_identity=frozen_identity(),
                lr=lr, weight_decay=weight_decay)
            start_step = saved['step']
            params = bound(adapter)
        phase = 'BEFORE_PROBE'
        before = probe_rows(rows['probe'], adapter, hidden, logits, check, dev)
        write(arm_dir / 'probe-before.json', before)
        if resume is None:
            if any(abs(a['nll'] - b['nll']) > 1e-6 for a, b in zip(base_probe, before)):
                raise RuntimeError('zero-init candidate must match BASE')
            optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            # The resumed state must reproduce the checkpoint's own probe before any update.
            expected, actual = saved['validation_result']['after'], summarize_probe(before)
            if ((actual['rows'], actual['tokens']) != (expected['rows'], expected['tokens'])
                    or any(abs(actual['directions'][d]['weighted_nll']
                               - expected['directions'][d]['weighted_nll']) > 1e-6 for d in DIRECTIONS)):
                raise RuntimeError('resumed state does not reproduce the checkpoint probe')
            totals, train_seconds = dict(saved['totals']), float(saved['train_seconds'])
        step_records = []
        checkpoints = []
        phase = 'TRAIN'
        for step in range(start_step + 1, STEPS + 1):
            micro = schedule[(step - 1) * ACCUM:step * ACCUM]
            current_lr = learning_rate(step, lr)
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
                (loss / ACCUM).backward()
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
            totals['micro_steps'] += ACCUM
            totals['supervised_tokens'] += tokens
            memory = _gpu_memory(dev)
            record = {
                'step': step, 'global_step': step, 'micro_steps': ACCUM,
                'learning_rate': current_lr, 'weight_decay': weight_decay,
                'train_loss': sum(micro_losses) / ACCUM, 'micro_losses': micro_losses,
                'ce_loss': sum(micro_losses) / ACCUM,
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
                                   'direction': row['direction'],
                                   'tokens': len(row['ids']) - row['start']} for row in micro],
                'gpu': memory, 'elapsed_seconds': elapsed,
                'gpu_memory_allocated': memory['allocated_bytes'],
                'gpu_memory_reserved': memory['reserved_bytes'],
                'model_identity': frozen_identity(), 'frozen_unchanged': True,
            }
            write(arm_dir / ('%03d.result.json' % step), record)
            step_records.append(record)
            if step % CHECKPOINT_EVERY and step != STEPS:
                continue
            phase = 'CHECKPOINT'
            after = probe_rows(rows['probe'], adapter, hidden, logits, check, dev)
            write(arm_dir / ('probe-%03d.json' % step), after)
            validation = {'base': summarize_probe(base_probe), 'before': summarize_probe(before),
                          'after': summarize_probe(after)}
            checkpoint = checkpoint_path(arm_dir, step)
            adapter_identity = _adapter_identity(adapter)
            payload = {
                'arm': 'B01', 'step': step, 'global_step': step, 'optimizer_steps': step,
                'adapter': {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()},
                'optimizer': optimizer.state_dict(), 'cpu_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                'model_identity': frozen_identity(), 'adapter_identity': adapter_identity,
                'source_commit': source_commit, 'dataset_manifest_sha256': dataset_manifest_sha256,
                'training_config_sha256': config_digest, 'validation_result': validation,
                'totals': dict(totals), 'train_seconds': train_seconds,
                'resumed_from_step': start_step,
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
        if totals['optimizer_steps'] != STEPS or totals['micro_steps'] != STEPS * ACCUM:
            raise RuntimeError('B01 totals mismatch')
        write(arm_dir / 'probe-after.json', after)
        write(arm_dir / 'reload.json', reload_record)
        write(arm_dir / 'checkpoints.json', {
            'recovery': 'EXPLICIT_CHECKPOINT_RELOAD_VERIFIED_NO_AUTOMATIC_RESUME',
            'checkpoints': checkpoints,
            'resumed_from': None if resume is None else dict(resume, path=str(resume['path']), step=start_step),
            'validation_result': validation,
        })
        result = {
            'status': 'DEVELOPMENT_TRAINING_TERMINAL', 'promotion_eligible': False,
            'totals': totals, 'train_seconds': train_seconds,
            'wall_seconds': time.monotonic() - run_started,
            'source_commit': source_commit, 'dataset_manifest_sha256': dataset_manifest_sha256,
            'training_config': training_config, 'training_config_sha256': config_digest,
            'model_identity': expected_frozen, 'checkpoint_sha256': checkpoints[-1]['sha256'],
            'checkpoints': checkpoints, 'start_step': start_step,
            'probe': validation, 'steps': step_records, 'final_reload': reload_record,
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
