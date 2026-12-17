"""R38-R7 B02: one optimizer update, checkpoints and their verification (GPU, torch).

An update accumulates the response-token cross entropy of ACCUM rows, each row weighted
equally, clips the global gradient norm and takes one AdamW step. A checkpoint is written
once, then loaded into fresh storage and compared tensor by tensor before it is trusted.
"""
import hashlib
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import b02_schedule as schedule


def build(arm, selection, device):
    """A fresh adapter of one arm on `device` from the registered seed."""
    import torch
    torch.manual_seed(schedule.SEED)
    if arm == 'F2':
        import b01_worker
        return b01_worker.new_adapter(device)          # the same architecture as B01@128
    from expert_adapters import ExpertAdapter
    spec = schedule.ARMS[arm]
    experts = {int(layer): ids for layer, ids in selection.items()} if arm == 'F4' else None
    return ExpertAdapter(schedule.WIDTH, schedule.LAYERS, spec['kind'], spec['rank'], spec['alpha'],
                         experts).to(device)


def trainable(adapter):
    return [p for p in adapter.parameters() if p.requires_grad]


def optimizer(adapter):
    import torch
    return torch.optim.AdamW(trainable(adapter), lr=schedule.LR, weight_decay=schedule.WEIGHT_DECAY)


def identity(adapter):
    """sha256 over the sorted state tensors."""
    digest = hashlib.sha256()
    for name, tensor in sorted(adapter.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def site_norms(adapter):
    """Squared gradient norm of every site's parameters."""
    return {key: sum(float(p.grad.detach().float().pow(2).sum()) for p in module.parameters()
                     if p.grad is not None)
            for key, module in getattr(adapter, 'sites', {}).items()}


def update(adapter, rows, hidden, logits, opt, step, check, device='cuda'):
    """One optimizer update over `rows`; returns what actually happened. A site receives a
    row when that row's backward changes the squared norm of the site's gradient."""
    import torch
    from response_ce import response_ce
    opt.zero_grad(set_to_none=True)
    losses, hashes, received = [], [], {}
    previous = site_norms(adapter)
    for row in rows:
        check()
        ids = torch.tensor(row['ids'], device=device, dtype=torch.long)
        loss = response_ce(hidden(adapter, ids, True), ids, row['start'], logits, chunk=8,
                           training=True) / len(rows)
        loss.backward()
        current = site_norms(adapter)
        for key, norm in current.items():
            if norm != previous[key]:
                entry = received.setdefault(key, {'rows': 0, 'tokens': 0})
                entry['rows'] += 1
                entry['tokens'] += len(row['response_ids'])
        previous = current
        losses.append(float(loss) * len(rows))
        hashes.append(row['token_record_sha256'])
    norm = float(torch.nn.utils.clip_grad_norm_(trainable(adapter), schedule.CLIP))
    rate = schedule.learning_rate(step)
    for group in opt.param_groups:
        group['lr'] = rate
    opt.step()
    return {'step': step, 'rows': hashes, 'row_losses': losses, 'loss': sum(losses) / len(losses),
            'learning_rate': rate, 'gradient_norm_before_clip': norm,
            'site_gradient_norms': {key: norm ** 0.5 for key, norm in previous.items()},
            'sites_received': received,
            'supervised_tokens': {d: sum(len(r['response_ids']) for r in rows if r['direction'] == d)
                                  for d in sorted({r['direction'] for r in rows})}}


def save(path, adapter, opt, step, meta):
    """Write one checkpoint (exclusive create, fsync); returns its sha256."""
    import torch
    path = Path(path)
    payload = {'adapter': adapter.state_dict(), 'optimizer': opt.state_dict(), 'step': step,
               'identity': identity(adapter), **meta}
    with path.open('xb') as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_reload(path, arm, selection, device, expected_step, builder=build):
    """Load a checkpoint into fresh storage and compare every tensor; any difference is an
    error. Returns the fresh adapter, its optimizer and the checkpoint metadata."""
    import torch
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['step'] != expected_step:
        raise RuntimeError('checkpoint step mismatch')
    adapter = builder(arm, selection, device)
    adapter.load_state_dict(state['adapter'], strict=True)
    opt = optimizer(adapter)
    opt.load_state_dict(state['optimizer'])
    saved = state['adapter']
    if not all(torch.equal(value.detach().cpu(), saved[name]) for name, value in adapter.state_dict().items()):
        raise RuntimeError('the reloaded adapter differs from the saved one')
    if identity(adapter) != state['identity']:
        raise RuntimeError('the reloaded adapter has another identity')
    pointers = {p.data_ptr() for p in trainable(adapter)}
    if len(pointers) != len(trainable(adapter)):
        raise RuntimeError('adapter parameters share storage')
    return adapter, opt, {k: state[k] for k in ('step', 'identity')}, state


def zero_output(adapter):
    """True while every residual output is exactly zero (the up matrices are zero)."""
    import torch
    return all(torch.count_nonzero(p) == 0 for name, p in adapter.named_parameters() if '.up.' in name)
