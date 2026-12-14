import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
for rel in ('scripts/r38_r4/l02', 'scripts/r38_r5/b01'):
    sys.path.insert(0, str(ROOT / rel))

import torch
from torch import nn

from adapter import MultiLayerOutputAdapter
from model import run_blocks


class AdapterTests(unittest.TestCase):
    def test_zero_init_parameter_count_and_residual(self):
        adapter = MultiLayerOutputAdapter(16, (5, 11, 23, 37), rank=8, alpha=16)
        self.assertEqual(adapter.trainable_parameters(), 4 * 2 * 16 * 8)
        x = torch.randn(2, 3, 16)
        for layer in adapter.layers_selected:
            self.assertTrue(torch.equal(adapter(layer, x), x))
        with self.assertRaises(ValueError):
            adapter(6, x)

    def test_all_four_layers_receive_finite_gradient(self):
        adapter = MultiLayerOutputAdapter(16, (5, 11, 23, 37), rank=8, alpha=16)
        for module in adapter.adapters.values():
            nn.init.normal_(module.up.weight, std=0.01)
        x = torch.randn(1, 2, 16)
        sum(adapter(layer, x).square().mean() for layer in adapter.layers_selected).backward()
        for module in adapter.adapters.values():
            for parameter in module.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(bool(torch.isfinite(parameter.grad).all()))

    def test_invalid_geometry(self):
        for layers in ((), (1, 2, 3), (1, 1, 2, 3), (0, 1, 2, 48)):
            with self.assertRaises(ValueError):
                MultiLayerOutputAdapter(16, layers)


class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.o = nn.Linear(4, 4, bias=False)
        self.o.weight.requires_grad_(False)

    def forward(self, value):
        return value + self.o(value)


class ModelTests(unittest.TestCase):
    def test_four_selected_visits_and_checkpoint_gradient(self):
        blocks = [ToyBlock() for _ in range(48)]
        adapter = MultiLayerOutputAdapter(4, (3, 15, 31, 47), rank=2, alpha=4)
        for module in adapter.adapters.values():
            nn.init.normal_(module.up.weight, std=0.01)
        calls = []

        def fake(block, value, adapt, _rot):
            calls.append(blocks.index(block))
            projected = block.o(value)
            return value + adapt(projected)

        x = torch.randn(1, 2, 4)
        with mock.patch('model.adapted_block', side_effect=fake):
            y = run_blocks(blocks, x, adapter, adapter.layers_selected, None, training=True)
            self.assertEqual(calls, [3, 15, 31, 47])
            y.square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in adapter.parameters()))
        self.assertTrue(all(not p.requires_grad for block in blocks for p in block.parameters()))


if __name__ == '__main__':
    unittest.main()
