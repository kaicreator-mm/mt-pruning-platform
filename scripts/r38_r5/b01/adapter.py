"""Multi-layer rank-r attention-output residual Adapter for R38-R5 B01."""
import torch
from torch import nn

from output_adapter import OutputAdapter


class MultiLayerOutputAdapter(nn.Module):
    def __init__(self, width, layers, rank=8, alpha=16):
        super().__init__()
        layers = tuple(layers)
        if (len(layers) != 4 or len(set(layers)) != 4
                or any(type(i) is not int or not 0 <= i < 48 for i in layers)):
            raise ValueError('exactly four distinct physical layers required')
        if type(rank) is not int or not 0 < rank <= width or alpha <= 0:
            raise ValueError('invalid rank or alpha')
        self.width = width
        self.layers_selected = layers
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = self.alpha / rank
        self.adapters = nn.ModuleDict({str(i): OutputAdapter(width, rank) for i in layers})

    def forward(self, layer, attention_output):
        if type(layer) is not int or layer not in self.layers_selected:
            raise ValueError('adapter layer is not selected')
        adapter = self.adapters[str(layer)]
        delta = adapter.up(adapter.down(attention_output.to(adapter.down.weight.dtype)))
        return attention_output + (self.scale * delta).to(attention_output.dtype)

    def trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
