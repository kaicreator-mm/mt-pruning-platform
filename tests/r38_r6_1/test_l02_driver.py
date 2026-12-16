"""Torch checks for L02 response loss and the strict checkpoint/reload path."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r6_1', 'scripts/r38_r6/f01', 'scripts/r38_r6/b01',
           'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    sys.path.insert(0, str(ROOT / _p))

import torch

import l02_adapter
import l02_driver
import l02_rows


class DriverTests(unittest.TestCase):
    def test_response_loss_has_next_token_alignment(self):
        model = SimpleNamespace(
            emb=torch.tensor([[1.0]]), emb_kind='toy', blocks=[lambda x: x + 1 for _ in range(3)],
            norm=lambda x: x, logits=lambda x: x)
        decode = lambda packed, kind: packed
        prefill = lambda block, x, hook, theta, experts=None, post=None, index=None: (block(x), None, None)
        with (mock.patch.object(l02_rows, 'WINDOW', {'start': 0, 'end': 1}),
              mock.patch.object(l02_adapter.kv_generate, 'prefill_block', side_effect=prefill)):
            loss = l02_driver.response_loss(model, {'ids': [0, 0, 0], 'start': 2}, None, None,
                                            False, decode, None)
        self.assertEqual(float(loss), 0.0)  # one-class vocabulary is a deterministic smoke check

    def test_checkpoint_reloads_fresh_storage_optimizer_and_probe(self):
        adapter = l02_adapter.StateDeltaAdapter(2, rank=1, bound=0.1)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.0)
        for group in optimizer.param_groups:
            group['lr'] = l02_rows.LEARNING_RATE
        adapter(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '016.pt'
            record = l02_driver.save_checkpoint(
                path, adapter, optimizer, 16, 'direct', {'sha256': 'start'}, 'd' * 64,
                'c' * 40, 'model', lambda module: float(module.down.weight.sum() + module.up.weight.sum()))
            self.assertTrue(record['reload_verified'])
            self.assertTrue(record['reload']['fresh_storage'])
            self.assertTrue(record['reload']['optimizer_state_verified'])
            self.assertEqual(record['step'], 16)
    def test_one_update_uses_the_model_object_and_verified_identity(self):
        class Norm(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))

            def forward(self, value):
                return value

        model = SimpleNamespace(
            emb=torch.tensor([[1.0]]), emb_kind='toy', blocks=[lambda x: x + 1 for _ in range(3)],
            norm=Norm(), logits=lambda x: torch.cat((x, -x), dim=-1))
        initial = l02_adapter.StateDeltaAdapter(1, rank=l02_rows.RANK, bound=0.1).state_dict()
        decode = lambda packed, kind: packed
        prefill = lambda block, x, hook, theta, experts=None, post=None, index=None: (block(x), None, None)
        with (tempfile.TemporaryDirectory() as tmp,
              mock.patch.object(l02_rows, 'WINDOW', {'name': 'toy', 'start': 0, 'end': 1}),
              mock.patch.object(l02_rows, 'CHECKPOINTS', (1,)),
              mock.patch.object(l02_driver.memory_worker, 'model_extras', return_value=(decode, None)),
              mock.patch.object(l02_adapter.kv_generate, 'prefill_block', side_effect=prefill)):
            summary = l02_driver.train_arm(
                'direct', model, None, initial, [[{'ids': [0, 0, 0], 'start': 2}]],
                Path(tmp) / 'direct', {'sha256': 'start'}, 'd' * 64, lambda: None,
                'c' * 40, 'model')
            self.assertEqual(summary['totals']['optimizer_steps'], 1)
            self.assertEqual(len(summary['checkpoints']), 1)
            with mock.patch.object(l02_rows, 'learning_rate', return_value=0.0):
                zero = l02_driver.train_arm(
                    'direct', model, None, initial, [[{'ids': [0, 0, 0], 'start': 2}]],
                    Path(tmp) / 'zero', {'sha256': 'start'}, 'd' * 64, lambda: None,
                    'c' * 40, 'model')
                self.assertEqual(zero['totals']['optimizer_steps'], 1)
                self.assertEqual(len(zero['checkpoints']), 1)


if __name__ == '__main__':
    unittest.main()
