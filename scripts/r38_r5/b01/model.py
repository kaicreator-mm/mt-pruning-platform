"""Frozen full-prefix K64 forward with independently selected attention Adapters."""
import torch
from torch.utils.checkpoint import checkpoint

from full_prefix_output import adapted_block


def run_blocks(blocks, x, adapter, layers, rot, *, training):
    layers = tuple(layers)
    if len(blocks) != 48 or len({id(block) for block in blocks}) != 48:
        raise ValueError('48 distinct physical blocks required')
    if len(layers) != 4 or len(set(layers)) != 4:
        raise ValueError('four adapter layers required')
    if tuple(adapter.layers_selected) != layers:
        raise ValueError('adapter/model layer mismatch')
    if type(training) is not bool:
        raise ValueError('training policy')
    for block in blocks:
        projection = getattr(block, 'o', None)
        if hasattr(projection, 'adapter') and hasattr(projection, 'projection'):
            raise ValueError('pre-wrapped attention output forbidden')
        if any(p.requires_grad for p in block.parameters()):
            raise ValueError('base must remain frozen')
    selected = set(layers)
    for index, block in enumerate(blocks):
        if index in selected:
            def forward(value, block=block, index=index):
                return adapted_block(block, value,
                                     lambda projected: adapter(index, projected), rot)
        else:
            forward = block
        x = checkpoint(forward, x, use_reentrant=False) if training else forward(x)
    return x
