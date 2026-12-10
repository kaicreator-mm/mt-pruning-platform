"""Synthetic CPU preparation: optional shared-window visits after L01 fusion.
Not an admitted architecture, native KV implementation, or real-model experiment.
"""
import torch
from torch import nn


class DepthExtension(nn.Module):
    def __init__(self, total_visits):
        super().__init__()
        if total_visits not in (2, 3, 4):
            raise ValueError('visit count')
        self.total_visits = total_visits
        self.extra_gate = nn.Parameter(torch.zeros(total_visits - 2, dtype=torch.float32))

    def forward(self, adapter, h, u, visit, *, enabled=True, extra_enabled=True):
        """Preserve original two-visit branch; later visits reuse its adapter.

        Caller owns block identity and causal prefix. New scalar gates start at
        zero; training executes real visits to expose gate gradients. Disabling
        the extension skips those visits explicitly, without dummy computation.
        """
        if not enabled:
            return u, ()
        state, _ = adapter.branch(h, u, visit, 'sequential_shared_block', True)
        visits = [1]
        if extra_enabled:
            for j, gate in enumerate(self.extra_gate, start=2):
                z = (h.float() + .125 * (state.float() - h.float()) + adapter.delta(state, h)).to(h.dtype)
                v = visit(z, j)
                state = (state.float() + .5 * torch.tanh(gate) * (v.float() - state.float())).to(state.dtype)
                visits.append(j)
        return state, tuple(visits)
