"""R38-R8 L01: three gated corrections at the window W15_16 and their gates.

The ordinary path reads h0 (the input of block 15) and produces h1 (the output of block 16). A
correction keeps the ordinary state and adds a gated, bounded function of one change:

    h_out = h1 + gate * Bound(Adapter(Norm(delta)))

`direct` reads the change the ordinary pass made through the window, delta = h1 - h0; it costs
nothing extra. `shared` makes one extra visit to the shared expert of each block of the window,
s(x) = x + shared16(x + shared15(x)), and reads delta = s(h1) - h1: a loop through the shared
path only. `L5` is the registered control of equal computation that is not a loop: the same two
shared visits read the input of the window instead of its output, delta = s(h0) - h0.

The adapter is rank 8 with a zero output projection, so a fresh module returns h1 exactly. The
gate is either the fixed value 0.1 or a rank-8 low-rank gate with bias -2 that is trained. The
correction is bounded per coordinate, Bound(x) = b * tanh(x / b), with b a registered share of
the mean per-position RMS of h1 on the training rows.

Torch is required at import; the controller never imports this module.
"""
import contextlib
import math

import torch
import torch.nn as nn

WINDOW = (15, 16)
RANK, GATE_RANK, GATE_BIAS, FIXED_GATE = 8, 8, -2.0, 0.1
WIDTH = 2048
BOUND_SHARE = 0.25
ARMS = ('direct', 'shared', 'L5')
GATES = ('fixed', 'trainable')
BASE, STATES = None, 'states'
RULES = {
    'direct': 'h1 - h0: the change of the ordinary pass through blocks 15 and 16; no extra computation',
    'shared': 's(h1) - h1 with s(x) = x + shared16(n2(x + shared15(n2(x)))): one extra visit to the shared '
              'expert of each block of the window on the residual state, a loop through the shared path only',
    'L5': 's(h0) - h0: the same two shared visits reading the input of the window; the control of equal '
          'computation that is not a loop'}


def rms(x):
    return x.float().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()


class Correction(nn.Module):
    def __init__(self, arm, gate='trainable', bound=None, width=WIDTH, rank=RANK, gate_rank=GATE_RANK,
                 gate_bias=GATE_BIAS):
        super().__init__()
        if arm not in ARMS or gate not in GATES:
            raise ValueError('arm %s and gate %s are not registered' % (arm, gate))
        if bound is not None and not (bound > 0):
            raise ValueError('the residual bound is positive')
        self.arm, self.gate, self.bound = arm, gate, None if bound is None else float(bound)
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)
        if gate == 'trainable':
            self.gate_down = nn.Linear(width, gate_rank, bias=False)
            self.gate_up = nn.Linear(gate_rank, width, bias=True)
            nn.init.normal_(self.gate_down.weight, std=0.02)
            nn.init.normal_(self.gate_up.weight, std=0.02)
            nn.init.constant_(self.gate_up.bias, gate_bias)

    def delta_of(self, h0, h1, s0=None, s1=None):
        if self.arm == 'direct':
            return h1 - h0
        needed = s1 if self.arm == 'shared' else s0
        if needed is None:
            raise ValueError('the %s correction needs its shared visit' % self.arm)
        return needed - (h1 if self.arm == 'shared' else h0)

    def gate_value(self, h1):
        if self.gate == 'fixed':
            return torch.full_like(h1.float(), FIXED_GATE)
        return torch.sigmoid(self.gate_up(self.gate_down(h1.float())))

    def forward(self, h1, h0, s0=None, s1=None):
        delta = self.delta_of(h0, h1, s0, s1).float()
        delta = torch.nan_to_num(delta / rms(delta), nan=0.0, posinf=0.0, neginf=0.0)
        correction = self.up(self.down(delta))
        if self.bound is not None:
            correction = self.bound * torch.tanh(correction / self.bound)
        return h1 + (self.gate_value(h1) * correction).to(h1.dtype)

    def groups(self):
        """The parameter groups of the gradient checks: the adapter and the gate."""
        groups = {'adapter': [self.down.weight, self.up.weight]}
        if self.gate == 'trainable':
            groups['gate'] = [self.gate_down.weight, self.gate_up.weight, self.gate_up.bias]
        return groups


def make_hidden(model, *, decode, kv, width=WIDTH, window=WINDOW):
    """hidden(mode, ids, training): the full-prefix forward closed by the output norm. `mode`
    is None (the base), STATES (a dict with h0, h1 and the two shared visits) or a Correction."""
    import fast_moe
    from torch.utils.checkpoint import checkpoint
    start, end = window
    if not 0 <= start < end < len(model.blocks):
        raise ValueError('window geometry')

    def plain(index, value):
        return kv.prefill_block(model.blocks[index], value, None,
                                experts=lambda mlp, v: fast_moe.grouped_moe(mlp, v, decode))[0]

    def run(index, value, training):
        return checkpoint(plain, index, value, use_reentrant=False) if training else plain(index, value)

    def window_pass(value, training):
        return run(end, run(start, value, training), training)

    def shared_pass(value):
        """One visit to the shared expert of each block of the window, on the residual state: the
        expert reads the state through the norm the block gives its MoE, as in the block itself."""
        for index in window:
            block = model.blocks[index]
            value = value + block.mlp.shared(block.n2(value)).to(value.dtype)
        return value

    def hidden(mode, ids, training):
        if mode is not None and mode is not STATES and not isinstance(mode, Correction):
            raise ValueError('base, states or a correction expected')
        context = contextlib.nullcontext() if training else torch.no_grad()
        with context:
            packed = model.emb[ids.reshape(-1)].contiguous()
            x = decode(packed, model.emb_kind).reshape(1, -1, width)
            for index in range(start):
                x = run(index, x, training)
            h0 = x
            h1 = window_pass(x, training)
            if mode is STATES:
                return {'h0': h0, 'h1': h1, 's0': shared_pass(h0), 's1': shared_pass(h1)}
            if mode is None:
                x = h1
            else:
                s0 = shared_pass(h0) if mode.arm == 'L5' else None
                s1 = shared_pass(h1) if mode.arm == 'shared' else None
                x = mode(h1, h0, s0, s1)
            for index in range(end + 1, len(model.blocks)):
                x = run(index, x, training)
            return model.norm(x)
    return hidden


def parameter_count(arm, gate, width=WIDTH, rank=RANK, gate_rank=GATE_RANK):
    """The trainable parameters: the adapter, and the gate when it is trained."""
    return 2 * width * rank + (2 * width * gate_rank + width if gate == 'trainable' else 0)


def learning_rate(step, updates, warmup, base):
    """Warmup over the first updates, then cosine to zero at the last update."""
    if step <= warmup:
        return base * step / warmup
    progress = (step - warmup) / max(1, updates - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * progress))
