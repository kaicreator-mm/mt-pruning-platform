"""Torch unit checks for the bounded L02 adapter and its direct/recurrent state arithmetic."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/r38_r6_1'))
sys.path.insert(0, str(ROOT / 'scripts/r38_r5/b01'))

import torch

import l02_adapter


class AdapterTests(unittest.TestCase):
    def test_zero_initialization_bounds_and_gradient(self):
        adapter = l02_adapter.StateDeltaAdapter(8, rank=2, bound=0.1)
        delta = torch.randn(3, 8)
        self.assertEqual(adapter.parameter_count, 32)
        self.assertTrue(torch.equal(adapter(delta), torch.zeros_like(delta)))
        adapter(delta).sum().backward()
        self.assertGreater(float(adapter.up.weight.grad.abs().sum()), 0.0)
        self.assertEqual(float(adapter.down.weight.grad.abs().sum()), 0.0)
        adapter.zero_grad(set_to_none=True)
        with torch.no_grad():
            adapter.up.weight.normal_(0, 0.02)
        output = adapter(delta)
        self.assertLessEqual(float(output.abs().max()), 0.1)
        output.square().mean().backward()
        self.assertGreater(float(adapter.up.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(adapter.down.weight.grad.abs().sum()), 0.0)


class PathTests(unittest.TestCase):
    def test_direct_and_recurrent_use_their_own_state_deltas(self):
        model = SimpleNamespace(
            emb=torch.tensor([[1.0]]), emb_kind='toy', blocks=[lambda x: x + 1 for _ in range(3)],
            norm=lambda x: x, logits=lambda x: x)
        window = {'start': 0, 'end': 1}
        decode = lambda packed, kind: packed
        prefill = lambda block, x, hook, theta, experts=None: (block(x), None, None)
        with mock.patch.object(l02_adapter.kv_generate, 'prefill_block', side_effect=prefill):
            direct = l02_adapter.state_delta_logits(model, [0], None, (), window, decode, recurrent=False)
            recurrent = l02_adapter.state_delta_logits(model, [0], None, (), window, decode, recurrent=True)
            self.assertEqual(float(direct[0, 0, 0]), 4.0)  # two window blocks plus one remainder
            self.assertEqual(float(recurrent[0, 0, 0]), 6.0)  # two additional window visits
            full = l02_adapter.state_delta_logits(model, [0, 0], None, (), window, decode,
                                                  recurrent=False, last_only=False)
            self.assertEqual(tuple(full.shape), (1, 2, 1))
            deltas = []

            class Recording(torch.nn.Module):
                def forward(self, delta):
                    deltas.append(float(delta[0, 0]))
                    return torch.zeros_like(delta)

            l02_adapter.state_delta_logits(model, [0], None, (), window, decode,
                                           state_adapter=Recording(), recurrent=False)
            l02_adapter.state_delta_logits(model, [0], None, (), window, decode,
                                           state_adapter=Recording(), recurrent=True)
            self.assertEqual(deltas, [2.0, 2.0])

    def test_training_path_applies_the_frozen_hook_on_every_visit_and_backprops(self):
        model = SimpleNamespace(
            emb=torch.tensor([[1.0]], requires_grad=True), emb_kind='toy',
            blocks=[lambda x: x + 1 for _ in range(3)], norm=lambda x: x, logits=lambda x: x)
        window = {'start': 0, 'end': 1}
        decode = lambda packed, kind: packed

        def prefill(block, x, hook, theta, experts=None, post=None, index=None):
            value = hook(x) if hook is not None else x
            return block(value), None, None

        calls = []

        def adapter(index, projected):
            calls.append(index)
            return projected

        with mock.patch.object(l02_adapter.kv_generate, 'prefill_block', side_effect=prefill):
            output = l02_adapter.state_delta_logits(model, [0], adapter, (0, 1), window, decode,
                                                    recurrent=True, training=True)
            output.sum().backward()
        self.assertEqual(calls, [0, 1, 0, 1])
        self.assertIsNotNone(model.emb.grad)


if __name__ == '__main__':
    unittest.main()
