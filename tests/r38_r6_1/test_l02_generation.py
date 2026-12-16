"""Torch test for the L02 full-prefix generation result schema."""
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r6_1', 'scripts/r38_r6/f01', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01'):
    sys.path.insert(0, str(ROOT / _p))

import torch

import b01_worker
import importlib.util
import l02_adapter

spec = importlib.util.spec_from_file_location('r61_l02_worker', ROOT / 'scripts/r38_r6_1/l02_worker.py')
l02_worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l02_worker)


class GenerationTests(unittest.TestCase):
    def test_generation_result_has_required_metrics_and_identity(self):
        row = {'ids': [0], 'generation_cap': 2, 'group': 'g', 'direction': 'my-zh',
               'token_record_sha256': 't'}
        second = torch.full((1, 1, b01_worker.EOS + 1), -1.0)
        second[0, 0, b01_worker.EOS] = 1.0
        logits = [torch.tensor([[[0.0, 1.0]]]), second]
        score = lambda row, new: {'chrfpp': 1.0, 'digit_multiset_diff': False,
                                 'hypothesis': 'x', 'hypothesis_sha256': 'h', 'reference_sha256': 'r'}
        with mock.patch.object(l02_adapter, 'state_delta_logits', side_effect=logits):
            result = l02_worker.greedy_row(object(), row, None, None, False, None, None, score,
                                          lambda: None)
        self.assertEqual(result['generated_tokens'], 2)
        self.assertTrue(result['eos'], result)
        self.assertFalse(result['capped'])
        self.assertEqual((result['token_record_sha256'], result['group'], result['direction']),
                         ('t', 'g', 'my-zh'))
        self.assertEqual(result['block_visits'], 48)
        self.assertEqual(result['prompt_tokens'], 1)


if __name__ == '__main__':
    unittest.main()
