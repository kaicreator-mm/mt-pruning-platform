"""L01 position metrics and the 48-block execution path on toy tensors (torch, CPU)."""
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
import loop_worker
import test_kv_generate as toy


class PositionMetrics(unittest.TestCase):
    def test_margin_recovery_harm_and_state_delta(self):
        # prompt length 2, two response positions. h2=h1+0.5 on every channel.
        h0 = torch.zeros(1, 4, 2)
        h1 = torch.ones(1, 4, 2)
        h2 = h1 + 0.5
        normal = torch.tensor([[[0., 0.], [1., 2.], [1., 2.], [0., 0.]]])
        recurrent = torch.tensor([[[0., 0.], [3., 1.], [3., 0.], [0., 0.]]])
        targets = torch.tensor([0, 1])
        metrics = loop_diagnosis.position_metrics(h0, h1, h2, normal, recurrent, targets, 2)
        summary = loop_diagnosis.summarize_row(metrics)
        self.assertEqual(summary['positions'], 2)
        self.assertEqual((summary['margin_recoveries'], summary['margin_harms']), (1, 1))
        self.assertEqual(summary['argmax_changed_positions'], 2)
        self.assertGreater(summary['relative_delta_mean'], 0.0)
        self.assertEqual(summary['teacher_state_alignment'], 'NOT_MEASURED_NO_TEACHER_HIDDEN_STATE_CACHE')
        self.assertTrue(all(value.numel() == 2 for key, value in metrics.items()
                            if key not in ('h0_rms', 'h1_rms', 'h2_rms')))


class ExecutionPath(unittest.TestCase):
    def test_two_windows_with_and_without_adapter_on_48_toy_blocks(self):
        torch.manual_seed(7)
        model = toy.Model()
        model.blocks = nn.ModuleList(toy.Block() for _ in range(48))
        layers = (3, 8, 15, 31)
        adapter = toy.MultiLayerOutputAdapter(toy.WIDTH, layers, rank=2, alpha=4)
        with torch.no_grad():
            for name, parameter in adapter.named_parameters():
                if name.endswith('up.weight'):
                    parameter.copy_(torch.randn_like(parameter) * 0.02)
        row = {'ids': [1, 5, 2, 9, 4], 'response_ids': [6, 7, toy.EOS], 'start': 5}
        for window in loop_diagnosis.WINDOWS:
            for candidate in (None, adapter):
                summary, raw = loop_worker.diagnose_row(
                    model, row, candidate, window, toy.decode_toy, theta=toy.THETA)
                self.assertEqual(summary['positions'], 3)
                self.assertEqual(summary['total'], loop_diagnosis.block_visits(window)['total'])
                self.assertEqual(raw['h0'].shape, (1, 3, toy.WIDTH))
                self.assertEqual(raw['h1'].shape, (1, 3, toy.WIDTH))
                self.assertEqual(raw['h2'].shape, (1, 3, toy.WIDTH))
                self.assertTrue(all(torch.isfinite(value).all() for key, value in raw.items()
                                    if key in ('h0', 'h1', 'h2')))
        # The optional normal-logit output used by the off-equivalence check has full shape.
        summary, raw, logits = loop_worker.diagnose_row(
            model, row, adapter, loop_diagnosis.WINDOWS[0], toy.decode_toy, return_logits=True,
            theta=toy.THETA)
        self.assertEqual(tuple(logits.shape), (1, len(row['ids']) + len(row['response_ids']), toy.VOCAB))


if __name__ == '__main__':
    unittest.main()
