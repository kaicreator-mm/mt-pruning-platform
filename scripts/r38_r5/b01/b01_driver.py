"""R38-R5 B01: bounded 32-step multi-layer Adapter training plus paired generation.

Training and generation are decoupled so each can run under its own bounded
lease. The caller supplies admitted rows, the frozen model and a guard; this
module confers no data or promotion authority and never replays a run.
"""
import hashlib
import json
import math
import os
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
STEPS = 32
ACCUM = 4
WARMUP = 2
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
                   eos, device, target, name):
    """Greedy full-prefix generation over a fixed panel; writes one result per row."""
    target = Path(target)
    target.mkdir(mode=0o700, exist_ok=False)
    dev = torch.device(device)
    records = []
    for index, row in enumerate(rows):
        check()
        cap = row.get('generation_cap')
        if cap is None:
            cap = default_generation_cap(row)
        prefix, new = list(row['ids'][:row['start']]), []
        write(target / f'gen-{index:02d}.attempt.json', {
            'arm': name, 'token_record_sha256': row['token_record_sha256'],
            'direction': row['direction'], 'cap': cap,
            'model_identity': frozen_identity(),
            'adapter_identity': _adapter_identity(adapter) if adapter is not None else None,
        })
        started = time.monotonic()
        with torch.no_grad():
            for _ in range(cap):
                check()
                ids = torch.tensor(prefix + new, device=dev, dtype=torch.long)
                z = logits(hidden(adapter, ids, False)[:, -1:])
                if not bool(torch.isfinite(z).all()):
                    raise RuntimeError('nonfinite generation logits')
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
            'eos': new[-1] == eos, 'capped': len(new) == cap and new[-1] != eos,
            'elapsed_seconds': time.monotonic() - started,
            'generation_tokens_per_second': len(new) / (time.monotonic() - started),
            'gpu': memory,
        })
        write(target / f'gen-{index:02d}.result.json', record)
        records.append(record)
    return records


def run(out, rows, adapter, hidden, logits, *, guard, frozen_identity, expected_frozen,
        eos, device='cpu', lr=0.0001, weight_decay=0.01, source_commit,
        dataset_manifest_sha256, training_config):
    """32 AdamW updates (micro batch 1, accumulation 4) with fixed before/after probes."""
    validate_rows(rows)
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
    params = dict(adapter.named_parameters())
    if not params or any(not p.requires_grad or p.device != dev for p in params.values()):
        raise ValueError('adapter parameters/device')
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
    })
    phase = 'BASE_PROBE'
    train_seconds = 0.0
    try:
        check()
        base_probe = probe_rows(rows['probe'], None, hidden, logits, check, dev)
        write(base_dir / 'probe.json', base_probe)
        phase = 'BEFORE_PROBE'
        before = probe_rows(rows['probe'], adapter, hidden, logits, check, dev)
        write(arm_dir / 'probe-before.json', before)
        if any(abs(a['nll'] - b['nll']) > 1e-6 for a, b in zip(base_probe, before)):
            raise RuntimeError('zero-init candidate must match BASE')
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)
        step_records = []
        phase = 'TRAIN'
        for step in range(1, STEPS + 1):
            micro = rows['train'][(step - 1) * ACCUM:step * ACCUM]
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
            write(arm_dir / f'{step:02d}.result.json', record)
            step_records.append(record)
        phase = 'AFTER_PROBE'
        after = probe_rows(rows['probe'], adapter, hidden, logits, check, dev)
        write(arm_dir / 'probe-after.json', after)
        validation = {'base': summarize_probe(base_probe), 'before': summarize_probe(before),
                      'after': summarize_probe(after)}
        checkpoint = arm_dir / '32.pt'
        adapter_identity = _adapter_identity(adapter)
        payload = {
            'arm': 'B01', 'step': STEPS, 'global_step': STEPS, 'optimizer_steps': STEPS,
            'adapter': {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()},
            'optimizer': optimizer.state_dict(), 'cpu_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            'model_identity': frozen_identity(), 'adapter_identity': adapter_identity,
            'source_commit': source_commit, 'dataset_manifest_sha256': dataset_manifest_sha256,
            'training_config_sha256': config_digest, 'validation_result': validation,
        }
        with checkpoint.open('xb') as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        final_lr = optimizer.param_groups[0]['lr']
        adapter, optimizer, reload_record = _verify_final_reload(
            adapter, optimizer, checkpoint, step=STEPS, arm='B01', lr=final_lr,
            weight_decay=weight_decay, model_identity=frozen_identity(),
            expected_frozen=expected_frozen, adapter_identity=adapter_identity,
            source_commit=source_commit, dataset_manifest_sha256=dataset_manifest_sha256,
            training_config_sha256=config_digest, checkpoint_sha256=checkpoint_sha)
        write(arm_dir / 'reload.json', reload_record)
        write(arm_dir / 'checkpoints.json', {
            'recovery': 'EXPLICIT_FINAL_RELOAD_VERIFIED_NO_AUTOMATIC_RESUME',
            'checkpoints': [{'step': STEPS, 'path': checkpoint.name, 'sha256': checkpoint_sha,
                             'adapter_identity': adapter_identity, 'reload_verified': True}],
            'validation_result': validation,
        })
        if totals['optimizer_steps'] != STEPS or totals['micro_steps'] != TRAIN_MICRO:
            raise RuntimeError('B01 totals mismatch')
        result = {
            'status': 'DEVELOPMENT_TRAINING_TERMINAL', 'promotion_eligible': False,
            'totals': totals, 'train_seconds': train_seconds,
            'wall_seconds': time.monotonic() - run_started,
            'source_commit': source_commit, 'dataset_manifest_sha256': dataset_manifest_sha256,
            'training_config': training_config, 'training_config_sha256': config_digest,
            'model_identity': expected_frozen, 'checkpoint_sha256': checkpoint_sha,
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
