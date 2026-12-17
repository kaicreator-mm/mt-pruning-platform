"""R38-R7 L01: the h1-preserving gated residual loop.

At the end of the evidence window W15_16 (blocks 15 and 16), after the ordinary path has
produced h1, the window is visited once more and produces h2. The loop adds

    h_out = h1 + Gate(h1) * Adapter(Norm(h2 - h1))

so that the ordinary state is kept and only a gated correction is added. Three guarantees
hold by construction and are checked on the real model before training: with the loop
disabled the path is the base forward; with a zero adapter output h_out is h1; the gate
starts nearly closed (bias -4), so without evidence the correction stays off.

Torch is required at import; the torch-free controller imports this module only inside
the GPU worker. The window is admitted for my-zh only (R6.1 L01); zh-my is not inherited.
"""
import contextlib

import torch
import torch.nn as nn

WINDOW = (15, 16)                  # W15_16: the start and end blocks of the first visit
ADAPTER_RANK, GATE_RANK, GATE_BIAS = 32, 8, -4.0
WIDTH = 2048


class GatedLoop(nn.Module):
    """Rank-32 zero-initialized adapter and a low-rank gate that starts nearly closed."""

    def __init__(self, width=WIDTH, rank=ADAPTER_RANK, gate_rank=GATE_RANK, gate_bias=GATE_BIAS):
        super().__init__()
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

    def forward(self, h1, h2):
        delta = (h2.float() - h1.float())
        delta = delta / delta.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
        gate = torch.sigmoid(self.gate_up(self.gate_down(h1.float())))
        return h1 + (gate * self.up(self.down(delta))).to(h1.dtype)

    def trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def make_loop_hidden(model, *, decode, kv, width=WIDTH, window=WINDOW):
    """hidden(loop, ids, training): the full-prefix forward with the optional loop."""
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

    def hidden(loop, ids, training):
        context = contextlib.nullcontext() if training else torch.no_grad()
        with context:
            packed = model.emb[ids.reshape(-1)].contiguous()
            x = decode(packed, model.emb_kind).reshape(1, -1, width)
            for index in range(start + 1):
                x = run(index, x, training)
            h1 = x
            if loop is not None:
                h2 = h1
                for index in range(start, end + 1):
                    h2 = run(index, h2, training)
                x = loop(h1, h2)
            for index in range(end + 1, len(model.blocks)):
                x = run(index, x, training)
            return x
    return hidden
