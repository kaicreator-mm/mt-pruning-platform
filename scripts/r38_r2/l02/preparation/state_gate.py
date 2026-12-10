"""CPU-prepared single-axis state/gate controls and direction gradient audit.
No checkpoint I/O, GPU dispatch, or experiment admission.
"""
import torch
from torch import nn


class StateGateExtension(nn.Module):
    def __init__(self, axis):
        super().__init__()
        if axis not in ('state', 'gate'):
            raise ValueError('single axis required')
        self.axis = axis
        self.adjustment = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self, adapter, h, u, visit, *, enabled=True):
        if not enabled:
            return u, None
        # Keep the original L01 transition and gate at initialization.
        transition = .125
        if self.axis == 'state':
            transition = transition + .125 * torch.tanh(self.adjustment)
        z = (h.float() + transition * (u.float() - h.float()) + adapter.delta(u, h)).to(h.dtype)
        v = visit(z, 1)
        contribution = v.float() - u.float()
        gate = adapter.gate(u)
        if self.axis == 'gate':
            # Move the preactivation, preserving the original gate range.
            gate = .5 * torch.tanh(adapter.norm(u) @ adapter.g + adapter.b + self.adjustment).unsqueeze(-1)
        return (u.float() + gate * contribution).to(u.dtype), contribution


def direction_gradients(named_parameters, losses):
    """Diagnostic only: one scalar mean loss per direction, separate graphs.

    Call before optimizer mutation; no .grad writes or optimizer step. Exact
    parameter identity/order is supplied by the caller. Unused parameters
    and nonfinite gradients fail closed; zero gradients are reported honestly.
    """
    pairs = tuple(named_parameters)
    if not pairs or len({name for name, _ in pairs}) != len(pairs) or len({id(p) for _, p in pairs}) != len(pairs):
        raise ValueError('parameter identity')
    if set(losses) != {'zh-my', 'my-zh'}:
        raise ValueError('both directions required')
    params = tuple(p for _, p in pairs)
    if any(not p.requires_grad for p in params):
        raise ValueError('trainable parameters required')
    vectors = {}
    for direction in ('zh-my', 'my-zh'):
        loss = losses[direction]
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError('finite scalar loss required')
        gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=False)
        if any(not torch.isfinite(g).all() for g in gs):
            raise ValueError('nonfinite gradient')
        vectors[direction] = [g.detach().double().cpu() for g in gs]
    a, b = (vectors[d] for d in ('zh-my', 'my-zh'))
    def summarize(x, y):
        nx = float(torch.linalg.vector_norm(x))
        ny = float(torch.linalg.vector_norm(y))
        dot = float((x * y).sum())
        return {'zh_my_norm': nx, 'my_zh_norm': ny, 'dot': dot,
                'cosine': dot / (nx * ny) if nx and ny else None}
    return {'parameters': {name: summarize(x, y) for (name, _), x, y in zip(pairs, a, b)},
            'aggregate': summarize(torch.cat([x.flatten() for x in a]), torch.cat([y.flatten() for y in b])),
            'status': 'DIAGNOSTIC_ONLY_NO_OPTIMIZER_STEP'}
