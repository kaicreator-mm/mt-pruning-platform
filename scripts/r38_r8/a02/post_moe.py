"""R38-R8: the post-MoE low-rank compensation and its full-prefix path. Torch is required.

At a selected layer the block adds U(V x) to the output of its MoE, where x is the normalized
state the MoE reads (the X of the R7 capture) and the MoE output is the routed sum and the
shared expert of the frozen K64. D01 fits a closed form of this map, D04 trains it, and the A02
probe measures the response-CE gradient of the same parameters. `up` is zero-initialized, so a
fresh module leaves the forward bitwise unchanged: adding an exact zero to a float16 tensor
returns the same bits. The base model stays frozen; every block is checkpointed in training as
the R7 expert-adapter path does.
"""
import contextlib

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class PostMoELowRank(nn.Module):
    """Per layer a down projection (width -> rank) and a zero up projection (rank -> width)."""

    def __init__(self, width, layers, rank, *, scale=1.0, zero_up=True, seed=42):
        super().__init__()
        layers = tuple(layers)
        if not layers or len(set(layers)) != len(layers) or not 0 < rank <= width:
            raise ValueError('distinct layers and a rank between 1 and the width are required')
        torch.manual_seed(seed)
        self.width, self.layers_selected, self.rank = int(width), layers, int(rank)
        self.scale = float(scale)
        self.down = nn.ModuleDict({str(layer): nn.Linear(width, rank, bias=False) for layer in layers})
        self.up = nn.ModuleDict({str(layer): nn.Linear(rank, width, bias=False) for layer in layers})
        if zero_up:
            for projection in self.up.values():
                nn.init.zeros_(projection.weight)

    def forward(self, layer, moe_input, moe_output):
        key = str(layer)
        if key not in self.down:
            raise ValueError('the compensation has no site at layer %d' % layer)
        delta = self.up[key](self.down[key](moe_input.float()))
        return moe_output + (self.scale * delta).to(moe_output.dtype)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())


def run_blocks(blocks, x, adapter, *, training, decode, kv, grouped):
    """The blocks in order on the full-prefix path; at the sites of `adapter` the compensation
    follows the MoE. Every block is checkpointed while training."""
    if any(p.requires_grad for block in blocks for p in block.parameters()):
        raise ValueError('base must remain frozen')

    def site(index):
        def experts(mlp, value):
            out = grouped(mlp, value, decode)
            if adapter is not None and index in adapter.layers_selected:
                return adapter(index, value, out)
            return out
        return experts

    for index, block in enumerate(blocks):
        forward = lambda value, block=block, fn=site(index): kv.prefill_block(block, value, None, experts=fn)[0]  # noqa: E731
        x = checkpoint(forward, x, use_reentrant=False) if training else forward(x)
    return x


def make_hidden(model, *, decode, kv, width, grouped):
    """hidden(adapter, ids, training): the full-prefix forward with a post-MoE compensation,
    closed by the output norm as the plain path is."""
    def hidden(adapter, ids, training):
        context = contextlib.nullcontext() if training else torch.no_grad()
        with context:
            packed = model.emb[ids.reshape(-1)].contiguous()
            x = decode(packed, model.emb_kind).reshape(1, -1, width)
            return model.norm(run_blocks(tuple(model.blocks), x, adapter, training=training,
                                         decode=decode, kv=kv, grouped=grouped))
    return hidden


def flattened_gradient(adapter):
    """The gradient of every trainable parameter as one float32 vector, in parameter order."""
    parameters = adapter.trainable_parameters()
    if any(p.grad is None for p in parameters):
        raise RuntimeError('a trainable parameter received no gradient')
    return torch.cat([p.grad.reshape(-1).float() for p in parameters])
