"""The bounded full-prefix Loop generation path on 48 toy blocks (torch, CPU)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r6_1', 'scripts/r38_r5/b01', 'scripts/r38_r4/l02', 'tests/r38_r5/b01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import torch
from torch import nn

import loop_diagnosis
import loop_generation
import test_kv_generate as toy


class LoopGeneration(unittest.TestCase):
    def test_normal_path_is_exact_and_recurrent_path_is_bounded(self):
        torch.manual_seed(7)
        model = toy.Model()
        model.blocks = nn.ModuleList(toy.Block() for _ in range(48))
        layers = (3, 8, 15, 31)
        adapter = toy.MultiLayerOutputAdapter(toy.WIDTH, layers, rank=2, alpha=4)
        with torch.no_grad():
            for name, parameter in adapter.named_parameters():
                if name.endswith('up.weight'):
                    parameter.copy_(torch.randn_like(parameter) * 0.02)
        prompt = [1, 5, 2, 9, 4, 7]
        for window in loop_diagnosis.WINDOWS:
            for candidate in (None, adapter):
                normal = loop_generation.greedy(model, prompt, candidate, layers, window,
                                                toy.decode_toy, toy.EOS, 8, recurrent=False,
                                                theta=toy.THETA)
                expected = toy.full_greedy(model, prompt, candidate, layers, 8)
                self.assertEqual(normal['generated_ids'], expected)
                self.assertEqual(len(normal['top2_margins']), len(expected))
                recurrent = loop_generation.greedy(model, prompt, candidate, layers, window,
                                                   toy.decode_toy, toy.EOS, 8, recurrent=True,
                                                   theta=toy.THETA)
                self.assertLessEqual(len(recurrent['generated_ids']), 8)
                self.assertEqual(len(recurrent['top2_margins']), len(recurrent['generated_ids']))
                self.assertEqual(recurrent['capped'],
                                 len(recurrent['generated_ids']) == 8 and recurrent['generated_ids'][-1] != toy.EOS)


if __name__ == '__main__':
    unittest.main()
