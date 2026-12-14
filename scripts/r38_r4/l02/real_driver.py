"""Real-data L02 four-arm bounded driver; caller supplies admitted rows, model and guard.

Does not load data, acquire leases, decode text, attribute quality, or confer
runtime/data/promotion authority. Checkpoints are saved for explicit recovery
and the final checkpoint is reloaded into a fresh adapter/optimizer before
post-training probe and generation; there is no automatic resume.
"""
import copy
import hashlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from response_ce import response_ce

ARMS = ('BASE', 'BARE_REPEAT', 'NONREPEAT_ADAPTER', 'REPEAT_ADAPTER')
TRAINABLE = ARMS[2:]
DIRECTIONS = ('my-zh', 'zh-my')
STEPS_PER_ARM = 12
CHECKPOINT_EVERY = 4
MICRO_BATCH = 1
GRAD_ACCUM = 1
MAX_GRAD_NORM = 1.0
MAX_GENERATION_CAP = 192
# Logical pristine physical-block visits per sequence forward (matched_arms.schedule);
# repeated arms revisit the selected layer once. Logical visits are not FLOPs.
LOGICAL_VISITS = {'BASE': 48, 'BARE_REPEAT': 49, 'NONREPEAT_ADAPTER': 48, 'REPEAT_ADAPTER': 49}
VISITS_NOTE = 'logical physical-block visits per sequence forward pass; not equal FLOPs'
RECOVERY_POLICY = 'SAVED_NOT_AUTOMATIC'


def write(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def digest_ids(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(',', ':')).encode()).hexdigest()


def _canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest_obj(obj):
    return hashlib.sha256(_canonical_json(obj).encode('utf-8')).hexdigest()


def _adapter_identity(adapter):
    h = hashlib.sha256()
    for name, tensor in sorted(adapter.state_dict().items()):
        t = tensor.detach().to('cpu').contiguous().reshape(-1).view(torch.uint8)
        h.update(_canonical_json([name, str(tensor.dtype), list(tensor.shape)]).encode('utf-8'))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _weight_norm(params):
    return float(torch.sqrt(sum((p.detach().float() ** 2).sum() for p in params)))


def _gpu_memory(device):
    if device.type == 'cuda' and torch.cuda.is_available():
        alloc = int(torch.cuda.memory_allocated(device))
        reserv = int(torch.cuda.memory_reserved(device))
        return {
            'allocated_bytes': alloc,
            'reserved_bytes': reserv,
            'allocated_mib': alloc / (1 << 20),
            'reserved_mib': reserv / (1 << 20),
            'max_allocated_bytes': int(torch.cuda.max_memory_allocated(device)),
            'max_reserved_bytes': int(torch.cuda.max_memory_reserved(device)),
        }
    return {
        'allocated_bytes': 0,
        'reserved_bytes': 0,
        'allocated_mib': 0.0,
        'reserved_mib': 0.0,
        'max_allocated_bytes': 0,
        'max_reserved_bytes': 0,
    }


def default_generation_cap(row):
    """Bounded screen default: min(192, max(64, response_len + 48))."""
    return min(MAX_GENERATION_CAP, max(64, len(row['ids']) - row['start'] + 48))


def row_generation_cap(row):
    cap = row.get('generation_cap')
    if cap is None:
        return default_generation_cap(row)
    if type(cap) is not int or not 1 <= cap <= MAX_GENERATION_CAP:
        raise ValueError('row generation_cap must be an int in 1..192')
    return cap


def _validate_panel(rows):
    if not isinstance(rows, dict) or set(rows) != {'train', 'probe', 'generation'}:
        raise ValueError('fixed panel roles required')
    if [len(rows[k]) for k in ('train', 'probe', 'generation')] != [12, 4, 2]:
        raise ValueError('fixed panel size')
    seen, groups = set(), set()
    for role in ('train', 'probe', 'generation'):
        count = dict.fromkeys(DIRECTIONS, 0)
        for r in rows[role]:
            if not isinstance(r, dict):
                raise ValueError('row must be a dict')
            ids, start = r.get('ids'), r.get('start')
            key, group, direction = r.get('token_record_sha256'), r.get('group'), r.get('direction')
            if (not isinstance(ids, list) or type(start) is not int
                    or not 1 <= start < len(ids) <= 512
                    or any(type(t) is not int or t < 0 for t in ids)):
                raise ValueError('panel row geometry')
            if not isinstance(key, str) or not key or not isinstance(group, str) or not group:
                raise ValueError('panel row identity')
            if key in seen or group in groups:
                raise ValueError('duplicate panel token or group')
            if direction not in count:
                raise ValueError('panel direction')
            row_generation_cap(r)
            seen.add(key)
            groups.add(group)
            count[direction] += 1
        if len(set(count.values())) != 1:
            raise ValueError('direction balance')


def _validate_run_args(source_commit, dataset_manifest_sha256, training_config, lr, weight_decay):
    if not isinstance(source_commit, str) or not source_commit.strip():
        raise ValueError('source_commit required')
    if (not isinstance(dataset_manifest_sha256, str) or len(dataset_manifest_sha256) != 64
            or any(c not in '0123456789abcdefABCDEF' for c in dataset_manifest_sha256)):
        raise ValueError('dataset_manifest_sha256 must be 64 hex chars')
    if not isinstance(training_config, dict):
        raise ValueError('training_config dict required')
    _digest_obj(training_config)  # also rejects NaN/Inf and non-JSON values
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError('positive finite lr required')
    if type(weight_decay) not in (int, float) or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError('nonnegative finite weight_decay required')
    expected = {
        'lr': lr,
        'weight_decay': weight_decay,
        'steps_per_arm': STEPS_PER_ARM,
        'checkpoint_every': CHECKPOINT_EVERY,
        'micro_batch': MICRO_BATCH,
        'grad_accum': GRAD_ACCUM,
        'max_grad_norm': MAX_GRAD_NORM,
    }
    for key, want in expected.items():
        if key in training_config and training_config[key] != want:
            raise ValueError('training_config mismatch: %s' % key)
    opt_cfg = training_config.get('optimizer')
    if isinstance(opt_cfg, dict):
        for key, want in (('learning_rate', lr), ('weight_decay', weight_decay),
                          ('micro_batch_size', MICRO_BATCH), ('gradient_accumulation', GRAD_ACCUM),
                          ('gradient_clip_norm', MAX_GRAD_NORM)):
            if key in opt_cfg and opt_cfg[key] != want:
                raise ValueError('training_config optimizer mismatch: %s' % key)
    for key, want in (('updates_per_trainable_arm', STEPS_PER_ARM),
                      ('checkpoint_interval_updates', CHECKPOINT_EVERY)):
        if key in training_config and training_config[key] != want:
            raise ValueError('training_config mismatch: %s' % key)


def _verify_final_reload(adapter, optimizer, checkpoint_path, *, step, arm, lr, weight_decay,
                         model_identity, expected_frozen, adapter_identity, source_commit,
                         dataset_manifest_sha256, training_config_sha256, checkpoint_sha256):
    raw = checkpoint_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != checkpoint_sha256:
        raise RuntimeError('checkpoint hash drift before reload')
    ck = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    if (ck.get('step') != step or ck.get('arm') != arm
            or ck.get('model_identity') != model_identity or model_identity != expected_frozen
            or ck.get('adapter_identity') != adapter_identity
            or ck.get('source_commit') != source_commit
            or ck.get('dataset_manifest_sha256') != dataset_manifest_sha256
            or ck.get('training_config_sha256') != training_config_sha256):
        raise RuntimeError('checkpoint metadata mismatch on reload')
    if not isinstance(ck.get('cpu_rng'), torch.Tensor):
        raise RuntimeError('checkpoint missing cpu_rng')
    fresh = copy.deepcopy(adapter)
    with torch.no_grad():
        for p in fresh.parameters():
            p.fill_(0.375)
    fresh.zero_grad(set_to_none=True)
    if all(torch.equal(fresh.state_dict()[k].detach().cpu(), ck['adapter'][k]) for k in ck['adapter']):
        with torch.no_grad():
            for p in fresh.parameters():
                p.fill_(-0.625)
        fresh.zero_grad(set_to_none=True)
    fresh.load_state_dict(ck['adapter'], strict=True)
    trained = adapter.state_dict()
    if set(fresh.state_dict()) != set(trained):
        raise RuntimeError('reloaded adapter keys mismatch')
    for name, param in fresh.named_parameters():
        old = dict(adapter.named_parameters())[name]
        if param.data_ptr() == old.data_ptr() or param is old:
            raise RuntimeError('reloaded adapter shares storage with trained adapter')
        if not param.requires_grad or not torch.equal(param.detach(), trained[name].detach()):
            raise RuntimeError('reloaded adapter tensor mismatch')
    if _adapter_identity(fresh) != adapter_identity:
        raise RuntimeError('reloaded adapter identity mismatch')
    fresh_opt = torch.optim.AdamW(fresh.parameters(), lr=lr, weight_decay=weight_decay)
    fresh_opt.load_state_dict(ck['optimizer'])
    _verify_optimizer_state(fresh_opt, optimizer)
    torch.set_rng_state(ck['cpu_rng'])
    cuda_restored = False
    if torch.cuda.is_available():
        if not isinstance(ck.get('cuda_rng'), torch.Tensor):
            raise RuntimeError('checkpoint missing cuda_rng')
        torch.cuda.set_rng_state(ck['cuda_rng'])
        cuda_restored = True
    return fresh, fresh_opt, {
        'status': 'VERIFIED',
        'arm': arm,
        'step': step,
        'checkpoint_path': checkpoint_path.name,
        'checkpoint_sha256': checkpoint_sha256,
        'adapter_class': '%s.%s' % (type(adapter).__module__, type(adapter).__qualname__),
        'adapter_identity': adapter_identity,
        'model_identity': model_identity,
        'tensors_verified': sorted(trained),
        'optimizer_state_verified': True,
        'fresh_storage': True,
        'cpu_rng_restored': True,
        'cuda_rng_restored': cuda_restored,
        'recovery': 'EXPLICIT_FINAL_RELOAD_VERIFIED_NO_AUTOMATIC_RESUME',
        'used_for_probe_after_and_generation': True,
    }


def _verify_optimizer_state(actual, expected):
    a, b = actual.state_dict(), expected.state_dict()
    if len(a['param_groups']) != len(b['param_groups']):
        raise RuntimeError('reloaded optimizer param group count mismatch')
    for ga, gb in zip(a['param_groups'], b['param_groups']):
        for key in ('lr', 'weight_decay', 'betas', 'eps', 'amsgrad'):
            if ga.get(key) != gb.get(key):
                raise RuntimeError('reloaded optimizer group mismatch: %s' % key)
        if len(ga['params']) != len(gb['params']):
            raise RuntimeError('reloaded optimizer param count mismatch')
    if a['state'].keys() != b['state'].keys():
        raise RuntimeError('reloaded optimizer state keys mismatch')
    for idx, sa in a['state'].items():
        sb = b['state'][idx]
        if sa.keys() != sb.keys():
            raise RuntimeError('reloaded optimizer state fields mismatch')
        for field, va in sa.items():
            vb = sb[field]
            if isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor):
                if not torch.equal(va.detach().cpu(), vb.detach().cpu()):
                    raise RuntimeError('reloaded optimizer tensor mismatch: %s' % field)
            elif va != vb:
                raise RuntimeError('reloaded optimizer value mismatch: %s' % field)


def _optimizer_step(adapter, optimizer, hidden_fn, logits_fn, ids, start, *,
                    check, lr, weight_decay, chunk):
    """One micro_batch=1 / grad_accum=1 AdamW update with global grad clip 1.0."""
    params = dict(adapter.named_parameters())
    if set(params) != {'down.weight', 'up.weight'} or not all(p.requires_grad for p in params.values()):
        raise ValueError('standalone adapter required')
    opt_params = [p for group in optimizer.param_groups for p in group['params']]
    if len(opt_params) != len(params) or {id(p) for p in opt_params} != {id(p) for p in params.values()}:
        raise ValueError('optimizer parameter mismatch')
    if any(g['lr'] != lr or g['weight_decay'] != weight_decay for g in optimizer.param_groups):
        raise ValueError('optimizer hyperparameter mismatch')
    pre = {name: p.detach().clone() for name, p in params.items()}
    pre_weight_norm = _weight_norm(pre.values())
    pre_identity = _adapter_identity(adapter)
    check()
    optimizer.zero_grad(set_to_none=True)
    loss = response_ce(hidden_fn(ids, True), ids, start, logits_fn, chunk=chunk, training=True)
    loss.backward()
    check()
    grad_norms = {}
    for name, p in params.items():
        if p.grad is None or not bool(torch.isfinite(p.grad).all()):
            raise ValueError('missing or nonfinite adapter gradient')
        grad_norms[name] = float(p.grad.detach().float().norm())
    if not all(math.isfinite(v) for v in grad_norms.values()) or max(grad_norms.values()) <= 0:
        raise ValueError('ineffective gradient')
    grad_norm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), MAX_GRAD_NORM))
    if not math.isfinite(grad_norm):
        raise ValueError('nonfinite gradient norm')
    optimizer.step()
    if not all(bool(torch.isfinite(p).all()) for p in params.values()):
        raise RuntimeError('nonfinite adapter after step; stop segment')
    change_norms = {name: float((p.detach().float() - pre[name].float()).norm()) for name, p in params.items()}
    change_norm = math.sqrt(sum(v * v for v in change_norms.values()))
    # Zero-init up.weight has zero down-weight gradient on step 1, but up.weight
    # must move on every effective positive-lr step; a no-op step is a failure.
    if not math.isfinite(change_norm) or change_norm <= 0 or change_norms['up.weight'] <= 0:
        raise RuntimeError('adapter parameters did not change under positive learning rate')
    post_weight_norm = _weight_norm(params.values())
    post_identity = _adapter_identity(adapter)
    optimizer.zero_grad(set_to_none=True)
    check()
    loss_val = float(loss.detach())
    return {
        'train_loss': loss_val,
        'ce_loss': loss_val,
        'retention_loss': 0.0,
        'semantic_loss': 0.0,
        'kd_loss': 0.0,
        'gradient_norm': grad_norm,
        'gradient_norm_post_clip': min(grad_norm, MAX_GRAD_NORM),
        'gradient_norms': grad_norms,
        'max_grad_norm': MAX_GRAD_NORM,
        'pre_adapter_weight_norm': pre_weight_norm,
        'adapter_weight_norm': post_weight_norm,
        'pre_adapter_identity': pre_identity,
        'adapter_identity': post_identity,
        'adapter_changed': True,
        'adapter_change_norm': change_norm,
        'adapter_change_norms': change_norms,
        'params_finite': True,
        'train_tokens': ids.numel() - start,
    }


def run(out, rows, adapters, hidden, logits, score, *, guard, frozen_identity,
        expected_frozen, eos, device='cpu', lr=0.0001, weight_decay=0.01,
        source_commit, dataset_manifest_sha256, training_config):
    """12 AdamW updates per adapter arm, 4 probes before/after, 2 generations per arm.

    hidden(arm, adapter, ids, training) and score(row, new_ids) -> dict are
    caller-owned. Output is a fresh exclusive local evidence directory; any
    failure retains totals/error_type in terminal.json and never replays.
    """
    _validate_panel(rows)
    _validate_run_args(source_commit, dataset_manifest_sha256, training_config, lr, weight_decay)
    dev = torch.device(device)
    if dev.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('cuda device unavailable')
        if dev.index is None:
            dev = torch.device('cuda', torch.cuda.current_device())
    if type(eos) is not int or eos < 0:
        raise ValueError('invalid eos')
    if not callable(score):
        raise ValueError('score callback required')
    if set(adapters) != set(TRAINABLE):
        raise ValueError('matched adapters')
    a, b = (adapters[k] for k in TRAINABLE)
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    if (pa.keys() != pb.keys() or set(pa) != {'down.weight', 'up.weight'}
            or any(not torch.equal(pa[k], pb[k]) or pa[k].data_ptr() == pb[k].data_ptr() for k in pa)
            or torch.count_nonzero(pa['up.weight']).item()):
        raise ValueError('matched zero initialization or shared storage')
    for ad in (a, b):
        if any(p.device != dev or not p.requires_grad for p in ad.parameters()):
            raise ValueError('adapter device or requires_grad mismatch')

    def check():
        guard()
        if frozen_identity() != expected_frozen:
            raise RuntimeError('frozen identity drift')

    def ids_for(r):
        return torch.tensor(r['ids'], device=dev, dtype=torch.long)

    def probe(arm, ad):
        result = []
        with torch.no_grad():
            for r in rows['probe']:
                check()
                ids = ids_for(r)
                loss = response_ce(hidden(arm, ad, ids, False), ids, r['start'], logits)
                if not bool(torch.isfinite(loss)):
                    raise ValueError('nonfinite probe loss')
                result.append({
                    'token_record_sha256': r['token_record_sha256'],
                    'direction': r['direction'],
                    'group': r['group'],
                    'nll': float(loss),
                    'tokens': len(r['ids']) - r['start'],
                })
        return result

    def mean_nll(probe_rows):
        return sum(r['nll'] for r in probe_rows) / len(probe_rows)

    def generate(arm, ad, sub):
        records = []
        for i, r in enumerate(rows['generation']):
            check()
            totals['generation_attempts'] += 1
            cap = row_generation_cap(r)
            new, prefix = [], list(r['ids'][:r['start']])
            write(sub / f'gen-{i:02d}.attempt.json', {
                'arm': arm,
                'token_record_sha256': r['token_record_sha256'],
                'direction': r['direction'],
                'prompt_tokens': r['start'],
                'reference_tokens': len(r['ids']) - r['start'],
                'cap': cap,
                'model_identity': frozen_identity(),
                'adapter_identity': _adapter_identity(ad) if ad is not None else None,
            })
            started = time.monotonic()
            with torch.no_grad():
                for _ in range(cap):
                    check()
                    ids = torch.tensor(prefix + new, device=dev, dtype=torch.long)
                    z = logits(hidden(arm, ad, ids, False)[:, -1:])
                    if not bool(torch.isfinite(z).all()):
                        raise RuntimeError('nonfinite generation logits')
                    new.append(int(z.argmax(-1).item()))
                    if new[-1] == eos:
                        break
            elapsed = time.monotonic() - started
            scored = score(r, list(new))
            if not isinstance(scored, dict):
                raise ValueError('score must return a dict')
            for field in ('token_record_sha256', 'direction'):
                if field in scored and scored[field] != r[field]:
                    raise ValueError('score row identity mismatch')
            rec = {
                **scored,
                'arm': arm,
                'direction': r['direction'],
                'group': r['group'],
                'token_record_sha256': r['token_record_sha256'],
                'prompt_tokens': r['start'],
                'reference_tokens': len(r['ids']) - r['start'],
                'cap': cap,
                'generated_tokens': len(new),
                'generated_ids_sha256': digest_ids(new),
                'eos': bool(new[-1] == eos),
                'capped': bool(len(new) == cap and new[-1] != eos),
                'elapsed_seconds': elapsed,
            }
            write(sub / f'gen-{i:02d}.result.json', rec)
            totals['scored_generations'] += 1
            records.append(rec)
        return records

    chunk = training_config.get('ce_chunk', 8)
    if type(chunk) is not int or not 1 <= chunk <= 32:
        raise ValueError('training_config ce_chunk must be in 1..32')
    config_sha = _digest_obj(training_config)
    check()
    out = Path(out)
    out.mkdir(mode=0o700, exist_ok=False)
    totals = {'update_attempts': 0, 'confirmed_updates': 0,
              'generation_attempts': 0, 'scored_generations': 0}
    summary, all_checkpoints = {}, []
    base_before = None
    bare_repeat_before = None
    run_started = time.monotonic()
    write(out / 'attempt.json', {
        'status': 'RESERVED_NO_REPLAY',
        'scope': 'REAL_DATA_DEVELOPMENT_BOUNDED_SCREEN',
        'arms': list(ARMS),
        'trainable_arms': list(TRAINABLE),
        'steps_per_arm': STEPS_PER_ARM,
        'micro_batch': MICRO_BATCH,
        'grad_accum': GRAD_ACCUM,
        'max_grad_norm': MAX_GRAD_NORM,
        'checkpoint_every': CHECKPOINT_EVERY,
        'lr': lr,
        'weight_decay': weight_decay,
        'eos': eos,
        'source_commit': source_commit,
        'dataset_manifest_sha256': dataset_manifest_sha256,
        'training_config': training_config,
        'training_config_sha256': config_sha,
        'model_identity': expected_frozen,
        'recovery': RECOVERY_POLICY,
        'attribution': 'CALLER_RESPONSIBILITY',
        'promotion_eligible': False,
    })
    current_arm = None
    try:
        for arm in ARMS:
            current_arm = arm
            arm_started = time.monotonic()
            sub = out / arm
            sub.mkdir(mode=0o700)
            ad = adapters.get(arm)
            before = probe(arm, ad)
            write(sub / 'probe-before.json', before)
            if arm == 'BASE':
                base_before = before
            elif arm == 'BARE_REPEAT':
                bare_repeat_before = before
            elif arm == 'NONREPEAT_ADAPTER' and any(
                    abs(x['nll'] - y['nll']) > 1e-6 for x, y in zip(base_before, before)):
                raise RuntimeError('nonrepeat zero-init must match BASE')
            elif arm == 'REPEAT_ADAPTER' and any(
                    abs(x['nll'] - y['nll']) > 1e-6 for x, y in zip(bare_repeat_before, before)):
                raise RuntimeError('repeat zero-init must match BARE_REPEAT')
            arm_checkpoints = []
            step_records = []
            reload_rec = None
            if ad is not None:
                opt = torch.optim.AdamW(ad.parameters(), lr=lr, weight_decay=weight_decay)
                for i, r in enumerate(rows['train'], 1):
                    check()
                    totals['update_attempts'] += 1
                    pre_mem = _gpu_memory(dev)
                    write(sub / f'{i:02d}.attempt.json', {
                        'phase': 'PRE_UPDATE',
                        'arm': arm,
                        'step': i,
                        'arm_step': i,
                        'global_step': totals['update_attempts'],
                        'micro_steps': MICRO_BATCH,
                        'grad_accum': GRAD_ACCUM,
                        'learning_rate': lr,
                        'weight_decay': weight_decay,
                        'token_record_sha256': r['token_record_sha256'],
                        'direction': r['direction'],
                        'group': r['group'],
                        'train_tokens': len(r['ids']) - r['start'],
                        'sequence_tokens': len(r['ids']),
                        'adapter_weight_norm': _weight_norm(ad.parameters()),
                        'adapter_identity': _adapter_identity(ad),
                        'model_identity': frozen_identity(),
                        'expected_frozen': expected_frozen,
                        'frozen_unchanged': True,
                        'gpu': pre_mem,
                        'source_commit': source_commit,
                        'dataset_manifest_sha256': dataset_manifest_sha256,
                        'training_config_sha256': config_sha,
                    })
                    started = time.monotonic()
                    rec = _optimizer_step(
                        ad, opt, lambda ids, training: hidden(arm, ad, ids, training),
                        logits, ids_for(r), r['start'], check=check, lr=lr,
                        weight_decay=weight_decay, chunk=chunk)
                    elapsed = time.monotonic() - started
                    totals['confirmed_updates'] += 1
                    ckpt_sha, ckpt_rel = None, None
                    if i % CHECKPOINT_EVERY == 0:
                        cp = sub / f'{i:02d}.pt'
                        payload = {
                            'arm': arm,
                            'step': i,
                            'arm_step': i,
                            'global_step': totals['update_attempts'],
                            'adapter': {k: v.detach().to('cpu').clone() for k, v in ad.state_dict().items()},
                            'optimizer': opt.state_dict(),
                            'cpu_rng': torch.get_rng_state(),
                            'cuda_rng': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                            'validation_result': {'status': 'PENDING_FINAL_PROBE', 'arm_step': i},
                            'model_identity': frozen_identity(),
                            'adapter_identity': rec['adapter_identity'],
                            'source_commit': source_commit,
                            'dataset_manifest_sha256': dataset_manifest_sha256,
                            'training_config_sha256': config_sha,
                        }
                        with cp.open('xb') as f:
                            torch.save(payload, f)
                            f.flush()
                            os.fsync(f.fileno())
                        ckpt_sha = hashlib.sha256(cp.read_bytes()).hexdigest()
                        ckpt_rel = f'{arm}/{cp.name}'
                        entry = {
                            'step': i,
                            'path': ckpt_rel,
                            'arm_path': cp.name,
                            'sha256': ckpt_sha,
                            'adapter_identity': rec['adapter_identity'],
                            'reload_verified': False,
                        }
                        arm_checkpoints.append(entry)
                        all_checkpoints.append(dict(entry))
                    rec.update({
                        'phase': 'POST_UPDATE',
                        'status': 'COMPLETE',
                        'arm': arm,
                        'step': i,
                        'arm_step': i,
                        'global_step': totals['update_attempts'],
                        'micro_steps': MICRO_BATCH,
                        'grad_accum': GRAD_ACCUM,
                        'learning_rate': lr,
                        'weight_decay': weight_decay,
                        'token_record_sha256': r['token_record_sha256'],
                        'direction': r['direction'],
                        'group': r['group'],
                        'sequence_tokens': len(r['ids']),
                        'gpu': _gpu_memory(dev),
                        'elapsed_seconds': elapsed,
                        'model_identity': frozen_identity(),
                        'expected_frozen': expected_frozen,
                        'frozen_unchanged': True,
                        'source_commit': source_commit,
                        'dataset_manifest_sha256': dataset_manifest_sha256,
                        'training_config_sha256': config_sha,
                        'checkpoint_sha256': ckpt_sha,
                        'checkpoint_path': ckpt_rel,
                    })
                    rec['gpu_memory_allocated'] = rec['gpu']['allocated_bytes']
                    rec['gpu_memory_reserved'] = rec['gpu']['reserved_bytes']
                    write(sub / f'{i:02d}.result.json', rec)
                    step_records.append(rec)
                    if i == STEPS_PER_ARM:
                        ad, opt, reload_rec = _verify_final_reload(
                            ad, opt, cp, step=i, arm=arm, lr=lr, weight_decay=weight_decay,
                            model_identity=rec['model_identity'], expected_frozen=expected_frozen,
                            adapter_identity=rec['adapter_identity'], source_commit=source_commit,
                            dataset_manifest_sha256=dataset_manifest_sha256,
                            training_config_sha256=config_sha, checkpoint_sha256=ckpt_sha)
                        arm_checkpoints[-1]['reload_verified'] = True
                        all_checkpoints[-1]['reload_verified'] = True
                        reload_rec['checkpoint_path'] = ckpt_rel
                        write(sub / 'reload.json', reload_rec)
                write(sub / 'checkpoints.json', {
                    'arm': arm,
                    'recovery': RECOVERY_POLICY,
                    'checkpoints': [{k: v for k, v in e.items() if k != 'arm_path'} for e in arm_checkpoints],
                    'final_reload': reload_rec,
                })
            after = probe(arm, ad)
            write(sub / 'probe-after.json', after)
            if ad is None and any(abs(x['nll'] - y['nll']) > 1e-6 for x, y in zip(before, after)):
                raise RuntimeError('frozen reference arm probe drift')
            gen = generate(arm, ad, sub)
            wall = time.monotonic() - arm_started
            summary[arm] = {
                'status': 'COMPLETE',
                'wall_seconds': wall,
                'optimizer_updates': STEPS_PER_ARM if ad is not None else 0,
                'logical_physical_block_visits': LOGICAL_VISITS[arm],
                'visits_note': VISITS_NOTE,
                'probe_before': before,
                'probe_after': after,
                'probe_before_mean_nll': mean_nll(before),
                'probe_after_mean_nll': mean_nll(after),
                'probe_before_tokens': sum(r['tokens'] for r in before),
                'probe_after_tokens': sum(r['tokens'] for r in after),
                'steps': step_records,
                'generation': gen,
                'checkpoints': [{k: v for k, v in e.items() if k != 'arm_path'} for e in arm_checkpoints],
                'final_reload': reload_rec,
            }
            write(sub / 'terminal.json', {
                'status': 'COMPLETE',
                'wall_seconds': wall,
                'optimizer_updates': summary[arm]['optimizer_updates'],
                'logical_physical_block_visits': LOGICAL_VISITS[arm],
            })
        check()
        if [totals['update_attempts'], totals['confirmed_updates'],
                totals['generation_attempts'], totals['scored_generations']] != [24, 24, 8, 8]:
            raise RuntimeError('bounded screen totals mismatch')
        result = {
            'status': 'DEVELOPMENT_TERMINAL',
            'promotion_eligible': False,
            'totals': totals,
            'wall_seconds': time.monotonic() - run_started,
            'source_commit': source_commit,
            'dataset_manifest_sha256': dataset_manifest_sha256,
            'training_config': training_config,
            'training_config_sha256': config_sha,
            'lr': lr,
            'weight_decay': weight_decay,
            'model_identity': expected_frozen,
            'recovery': RECOVERY_POLICY,
            'attribution': 'CALLER_RESPONSIBILITY',
            'visits_note': VISITS_NOTE,
            'checkpoints': all_checkpoints,
            'arms': summary,
        }
        write(out / 'terminal.json', result)
        return result
    except Exception as exc:
        if current_arm is not None and (out / current_arm).is_dir() and not (out / current_arm / 'terminal.json').exists():
            write(out / current_arm / 'terminal.json', {
                'status': 'FAILED_RETAINED',
                'error_type': type(exc).__name__,
                'error': str(exc),
                'totals': dict(totals),
                'promotion_eligible': False,
            })
        write(out / 'terminal.json', {
            'status': 'FAILED_NO_REPLAY',
            'totals': dict(totals),
            'error_type': type(exc).__name__,
            'error': str(exc),
            'promotion_eligible': False,
        })
        raise
