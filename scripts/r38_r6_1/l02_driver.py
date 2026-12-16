"""R38-R6.1 L02 actual direct/recurrent state-delta training on the frozen target model."""
import math
import os
import time

import torch
import torch.nn.functional as F

import l02_adapter
import l02_rows
import memory_worker
import real_driver
import stage2_driver
import stage2_worker
import b01_worker


def response_loss(model, row, adapter, state_adapter, recurrent, decode, experts):
    ids = list(row['ids'])
    logits = l02_adapter.state_delta_logits(
        model, ids, adapter, b01_worker.LAYERS, l02_rows.WINDOW, decode, state_adapter=state_adapter,
        recurrent=recurrent, experts=experts, last_only=False, training=True).float()
    targets = torch.tensor(ids[row['start']:], device=logits.device, dtype=torch.long)
    selected = logits[:, row['start'] - 1:-1]
    if selected.shape[1] != targets.numel():
        raise RuntimeError('response alignment mismatch')
    return F.cross_entropy(selected.reshape(-1, selected.shape[-1]), targets)


def save_checkpoint(path, adapter, optimizer, update, arm, start, r5_manifest, source_commit,
                    model_identity, probe):
    identity = real_driver._adapter_identity(adapter)
    payload = {'step': update, 'arm': arm, 'adapter': adapter.state_dict(),
               'optimizer': optimizer.state_dict(), 'adapter_identity': identity,
               'rank': l02_rows.RANK, 'bound': l02_rows.BOUND, 'direction': l02_rows.DIRECTION,
               'window': l02_rows.WINDOW['name'], 'start_checkpoint_sha256': start['sha256'],
               'r5_training_manifest_sha256': r5_manifest, 'config_sha256': l02_rows.config_sha256(),
               'model_identity': model_identity, 'source_commit': source_commit,
               'dataset_manifest_sha256': r5_manifest,
               'training_config_sha256': l02_rows.config_sha256(),
               'cpu_rng': torch.get_rng_state(),
               'cuda_rng': torch.cuda.get_rng_state() if torch.cuda.is_available() else None}
    with path.open('xb') as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    digest = stage2_worker.l02_worker.sha256_file(path)
    before = probe(adapter)
    fresh, _, reload = real_driver._verify_final_reload(
        adapter, optimizer, path, step=update, arm=arm, lr=l02_rows.LEARNING_RATE,
        weight_decay=0.0, model_identity=model_identity, expected_frozen=model_identity,
        adapter_identity=identity, source_commit=source_commit,
        dataset_manifest_sha256=r5_manifest, training_config_sha256=l02_rows.config_sha256(),
        checkpoint_sha256=digest)
    after = probe(fresh)
    if abs(after - before) > 1e-6:
        raise RuntimeError('checkpoint probe does not reproduce')
    return {'step': update, 'path': path.name, 'sha256': digest,
            'adapter_identity': identity, 'probe_loss': after, 'reload': reload,
            'reload_verified': True}


def train_arm(arm, model, adapter, initial, batches, out, start, r5_manifest, check, source_commit):
    if arm not in l02_rows.ARMS:
        raise ValueError('unknown L02 arm')
    if any(key != 'up.weight' and key != 'down.weight' for key in initial) or \
            bool(initial['up.weight'].count_nonzero()):
        raise RuntimeError('L02 must start with zero output projection')
    device = model.emb.device
    model_identity = stage2_driver.stable_identity(model['frozen_identity']())
    state_adapter = l02_adapter.StateDeltaAdapter(model.norm.weight.numel(), l02_rows.RANK,
                                                  l02_rows.BOUND).to(device)
    state_adapter.load_state_dict(initial)
    optimizer = torch.optim.AdamW(state_adapter.parameters(), lr=0.0, weight_decay=0.0)
    decode, experts = memory_worker.model_extras()

    def probe(module):
        with torch.no_grad():
            return float(torch.stack([response_loss(model, row, adapter, module, arm == 'recurrent',
                                                   decode, experts) for row in batches[0]]).mean())

    out.mkdir(parents=True, exist_ok=False)
    totals = {'optimizer_steps': 0, 'micro_steps': 0, 'supervised_tokens': 0}
    checkpoints, records = [], []
    train_seconds = 0.0
    for update, batch in enumerate(batches, 1):
        started = time.monotonic()
        check()
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group['lr'] = l02_rows.learning_rate(update)
        losses = [response_loss(model, row, adapter, state_adapter, arm == 'recurrent',
                                decode, experts) for row in batch]
        loss = torch.stack(losses).mean()
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('nonfinite L02 loss')
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(state_adapter.parameters(), 1.0))
        if not math.isfinite(gradient_norm) or gradient_norm <= 0:
            raise RuntimeError('ineffective L02 gradient')
        previous = {name: parameter.detach().clone() for name, parameter in state_adapter.named_parameters()}
        optimizer.step()
        change = math.sqrt(sum(float((parameter.detach() - previous[name]).norm())
                               for name, parameter in state_adapter.named_parameters()))
        up_change = float((state_adapter.up.weight.detach() - previous['up.weight']).norm())
        if not math.isfinite(change) or change <= 0 or up_change <= 0:
            raise RuntimeError('L02 adapter did not change its output projection')
        if not all(bool(torch.isfinite(parameter).all()) for parameter in state_adapter.parameters()):
            raise RuntimeError('nonfinite L02 adapter')
        elapsed = time.monotonic() - started
        train_seconds += elapsed
        tokens = sum(len(row['ids']) - row['start'] for row in batch)
        totals['optimizer_steps'] += 1
        totals['micro_steps'] += len(batch)
        totals['supervised_tokens'] += tokens
        record = {'step': update, 'arm': arm, 'train_loss': float(loss.detach()),
                  'micro_losses': [float(value.detach()) for value in losses],
                  'learning_rate': optimizer.param_groups[0]['lr'], 'gradient_norm': gradient_norm,
                  'adapter_change_norm': change, 'up_change_norm': up_change, 'train_tokens': tokens,
                  'optimizer_step_seconds': elapsed,
                  'gpu_memory_reserved': torch.cuda.memory_reserved(),
                  'window': l02_rows.WINDOW['name'], 'direction': l02_rows.DIRECTION,
                  'block_visits': 48 if arm == 'direct' else 81}
        records.append(record)
        stage2_worker.write_new(out / ('%03d.result.json' % update), record)
        if update in l02_rows.CHECKPOINTS:
            checkpoints.append(save_checkpoint(out / ('%03d.pt' % update), state_adapter, optimizer,
                                               update, arm, start, r5_manifest, source_commit,
                                               model_identity, probe))
    return {'arm': arm, 'totals': totals, 'checkpoints': checkpoints,
            'train_seconds': train_seconds, 'loss_first': records[0]['train_loss'],
            'loss_last': records[-1]['train_loss'],
            'parameter_count': state_adapter.parameter_count,
            'adapter_identity': real_driver._adapter_identity(state_adapter),
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                       'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20}}
