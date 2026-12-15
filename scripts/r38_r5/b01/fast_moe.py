"""Grouped expert dequantization for the pinned i61 MoE forward (R38-R5 B00).

Arithmetic, per-expert product shapes and accumulation order are those of the pinned
MoE.forward. The only change is that each expert bank is dequantized once for all
experts active in a call instead of once per expert; dequantization is row-wise, so the
weights are bit-identical and outputs and input gradients match the pinned path. The
toy tests check that bitwise; the GPU check records it for the real model before use.
"""
import torch
import torch.nn.functional as F

TOP_K, ROUTING_SCALE = 8, 2.826  # pinned i61 MoE routing constants


def grouped_moe(mlp, x, decode, *, top_k=TOP_K, scale=ROUTING_SCALE):
    """The pinned MoE forward with one dequantization per operation for all active experts.

    Dequantized banks stay in the autograd graph of the caller's matmuls only; with
    per-block activation checkpointing they live for one block at a time.
    """
    shape = x.shape
    v = x.reshape(-1, mlp.router.shape[1])
    p = F.linear(v.float(), mlp.router).sigmoid()
    ids = (p + mlp.bias).topk(top_k, dim=-1, sorted=False).indices
    weights = p.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * scale
    order = ids.unique().tolist()
    banks = []
    for name in ('gate', 'up', 'down'):
        bank = getattr(mlp, name)
        rows = bank.packed[order]  # (active experts, output rows, packed bytes)
        banks.append(decode(rows.reshape(-1, rows.shape[-1]), bank.kind, v.dtype).reshape(
            len(order), rows.shape[1], -1))
    gates, ups, downs = banks
    z = torch.zeros_like(v)
    for slot, expert in enumerate(order):
        row, position = torch.where(ids == expert)
        u = v[row]
        y = F.linear(F.silu(F.linear(u, gates[slot])) * F.linear(u, ups[slot]), downs[slot])
        z.index_add_(0, row, (y * weights[row, position, None]).to(v.dtype))
    return (z + mlp.shared(v)).reshape(shape)


def run_blocks(blocks, x, adapter, layers, rot, *, training, decode, block_forward):
    """Frozen blocks in order; selected layers visit the adapter and routed blocks dequantize
    their expert banks once per call.

    `block_forward(block, x, hook, experts=experts)` is the block math
    (kv_generate.prefill_block, whose fourth positional parameter is the RoPE theta).
    """
    from torch.utils.checkpoint import checkpoint
    layers = tuple(layers)
    selected = set(layers)
    if len(selected) != len(layers) or tuple(adapter.layers_selected) != layers:
        raise ValueError('adapter/model layer mismatch')
    if any(p.requires_grad for block in blocks for p in block.parameters()):
        raise ValueError('base must remain frozen')

    def experts(mlp, value):
        return grouped_moe(mlp, value, decode)

    def output(result):
        # kv_generate.prefill_block also returns the rotated keys and values for the cache.
        return result[0] if isinstance(result, tuple) else result

    for index, block in enumerate(blocks):
        if index in selected:
            def forward(value, block=block, index=index):
                return output(block_forward(block, value, lambda projected: adapter(index, projected),
                                            experts=experts))
        else:
            def forward(value, block=block):
                return output(block_forward(block, value, None, experts=experts))
        x = checkpoint(forward, x, use_reentrant=False) if training else forward(x)
    return x
