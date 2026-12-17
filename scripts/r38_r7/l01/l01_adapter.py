"""R38-R7 L01: the h1-preserving gated residual loop and its matched direct control.

The evidence window W15_16 is the pair of blocks 15 and 16. The ordinary path reads h0 (the
input of block 15) and produces h1 (the output of block 16). The residual loop (arm L4)
visits the window once more, which gives h2, and adds

    h_out = h1 + Gate(h1) * Bound(Adapter(Norm(h2 - h1)))

so that the ordinary state is kept and only a gated correction is added. The matched direct
adapter (arm L3) has the same modules, the same start and the same training, but no second
visit: it reads the change the ordinary pass made through block 15,

    h_out = h1 + Gate(h1) * Bound(Adapter(Norm(h1 - h0))).

The bare loop (arm L1) is h_out = h2 with nothing trained; L0 is the base forward.

Three guarantees hold by construction and are checked on the real model before training:
with the loop disabled the path is the base forward; with a zero adapter output h_out is h1;
the gate starts nearly closed (bias -4), so without evidence the correction stays off. The
correction is bounded per coordinate, Bound(x) = b * tanh(x / b), with b a registered share
of the mean per-position RMS of h1 measured on the planned training rows.

Torch is required at import; the torch-free controller imports this module only inside
the GPU worker. The window is admitted for my-zh only (R6.1 L01); zh-my is not inherited.
"""
import contextlib

import torch
import torch.nn as nn

WINDOW = (15, 16)                  # W15_16: the first and the last block of the window
ADAPTER_RANK, GATE_RANK, GATE_BIAS = 8, 8, -4.0
WIDTH = 2048
BOUND_SHARE = 0.25                 # the residual bound as a share of the mean state RMS
BASE, BARE, STATES = None, 'bare', 'states'


class GatedLoop(nn.Module):
    """Rank-8 zero-initialized adapter and a low-rank gate that starts nearly closed.

    `arm` 'L4' reads the change of the repeated computation (h2 - h1); 'L3' reads the change
    of the ordinary pass through the window (h1 - h0) and needs no h2.
    """

    def __init__(self, width=WIDTH, rank=ADAPTER_RANK, gate_rank=GATE_RANK, gate_bias=GATE_BIAS,
                 bound=None, arm='L4'):
        super().__init__()
        if arm not in ('L3', 'L4'):
            raise ValueError('a gated loop is arm L3 or L4')
        if bound is not None and bound <= 0:
            raise ValueError('the residual bound is positive')
        self.arm, self.bound = arm, None if bound is None else float(bound)
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)
        self.gate_down = nn.Linear(width, gate_rank, bias=False)
        self.gate_up = nn.Linear(gate_rank, width, bias=True)
        # Small random gate weights: the gate still opens at sigmoid(bias) but receives
        # gradients as soon as the adapter output leaves zero.
        nn.init.normal_(self.gate_down.weight, std=0.02)
        nn.init.normal_(self.gate_up.weight, std=0.02)
        nn.init.constant_(self.gate_up.bias, gate_bias)

    def forward(self, h1, h0, h2=None):
        delta = h2 - h1 if self.arm == 'L4' else h1 - h0
        delta = delta.float()
        delta = delta / delta.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
        correction = self.up(self.down(delta))
        if self.bound is not None:
            correction = self.bound * torch.tanh(correction / self.bound)
        return h1 + (self.gate(h1) * correction).to(h1.dtype)

    def gate(self, h1):
        return torch.sigmoid(self.gate_up(self.gate_down(h1.float())))

    def trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def make_loop_hidden(model, *, decode, kv, width=WIDTH, window=WINDOW):
    """hidden(mode, ids, training): the full-prefix forward with the optional loop, closed by
    the output norm as the plain path does. `mode` is None (the base), BARE (h2 without a
    module), a GatedLoop, or STATES, which returns the states h0, h1 and h2 of the window
    instead of the block output."""
    import fast_moe
    from torch.utils.checkpoint import checkpoint
    start, end = window
    if not 0 <= start < end < len(model.blocks):
        raise ValueError('window geometry')

    def block(index, value):
        return kv.prefill_block(model.blocks[index], value, None,
                                experts=lambda mlp, v: fast_moe.grouped_moe(mlp, v, decode))[0]

    def run(index, value, training):
        return checkpoint(block, index, value, use_reentrant=False) if training else block(index, value)

    def window_pass(value, training):
        return run(end, run(start, value, training), training)

    def hidden(mode, ids, training):
        if mode is not None and mode is not BARE and mode is not STATES and not isinstance(mode, GatedLoop):
            raise ValueError('loop mode expected')
        context = contextlib.nullcontext() if training else torch.no_grad()
        with context:
            packed = model.emb[ids.reshape(-1)].contiguous()
            x = decode(packed, model.emb_kind).reshape(1, -1, width)
            for index in range(start):
                x = run(index, x, training)
            h0 = x
            h1 = window_pass(x, training)          # the ordinary pass through blocks 15 and 16
            x = h1
            if mode is BARE:
                x = window_pass(h1, training)
            elif mode is STATES:
                return h0, h1, window_pass(h1, training)
            elif mode is not None:
                # the loop reads the repeated pass; the direct adapter reads the ordinary one only
                x = mode(h1, h0, window_pass(h1, training) if mode.arm == 'L4' else None)
            for index in range(end + 1, len(model.blocks)):
                x = run(index, x, training)
            # the output norm closes the forward as in the plain path; the states above are the
            # residual stream the loop corrects and are returned before it
            return model.norm(x)
    return hidden
