"""R39-DENSE-R1 F01: the SFT of the 1.8B (scripts/r39_specialization/f01_sft/). The training run is exercised
on a tiny model on the CPU where torch is installed."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization', HERE.parents[1] / 'scripts' / 'r39_specialization' / 'f01_sft',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline', HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p02_smoke'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_plan  # noqa: E402
import f01_train  # noqa: E402

try:
    import torch
except ImportError:
    torch = None


def synthetic_rows():
    rows = []
    number = 0
    for role, count in (('fit', 40), ('cal', 12), ('dev_probe', 8)):
        for direction in common.DIRECTIONS:
            for n in range(count):
                number += 1
                length = 12 + (number * 7) % 19
                ids = [1] + [3 + (number * 13 + j) % 290 for j in range(length)]
                rows.append({'id': '%s-%s-%d' % (role, direction, n), 'track': 'FT', 'role': role, 'direction': direction,
                             'input_ids': ids, 'labels': [-100] * 6 + ids[6:], 'length': length})
    return rows


class WithoutTorch(unittest.TestCase):
    def test_the_steps_hold_both_directions_in_equal_numbers(self):
        recipe = dict(f01_train.RECIPE, epochs=2, rows_per_direction_per_step=4, max_sequence=64)
        steps = f01_train.steps_of(synthetic_rows(), recipe)
        self.assertEqual(len(steps), 20)                               # min(40, 40) // 4 a step, two epochs
        for step in steps:
            self.assertEqual(sum(r['direction'] == 'zh-my' for r in step), 4)
            self.assertEqual(sum(r['direction'] == 'my-zh' for r in step), 4)
            self.assertTrue(all(r['role'] == 'fit' for r in step))
        zh = [step[:4] for step in steps]
        self.assertTrue(all([r['length'] for r in chunk] == sorted(r['length'] for r in chunk) for chunk in zh))
        self.assertEqual(f01_train.steps_of(synthetic_rows(), recipe), steps)          # the same seed, the same steps

    def test_the_learning_rate_warms_up_then_decays_to_a_tenth(self):
        self.assertAlmostEqual(f01_train.lr_at(0, 100, 10, 1e-4), 1e-5)
        self.assertAlmostEqual(f01_train.lr_at(9, 100, 10, 1e-4), 1e-4)
        self.assertAlmostEqual(f01_train.lr_at(99, 100, 10, 1e-4), 1e-5)
        self.assertGreater(f01_train.lr_at(50, 100, 10, 1e-4), 1e-5)
        self.assertLess(f01_train.lr_at(50, 100, 10, 1e-4), 1e-4)

    def test_the_gate_is_the_one_the_plan_states(self):
        text = json.dumps(f01_plan.GATE)
        for phrase in ('not negative', 'at most one', 'no row becomes major', 'at least one net repair'):
            self.assertIn(phrase, text)
        self.assertEqual(sorted(f01_train.MODULES), ['attention', 'attention-ffn'])
        self.assertIn('down_proj', f01_train.MODULES['attention-ffn'])


@unittest.skipUnless(torch is not None, 'torch is not installed here')
class WithTorch(unittest.TestCase):
    def test_the_training_run_on_a_tiny_model_on_the_cpu(self):
        try:
            from transformers import AutoModelForCausalLM, HunYuanDenseV1Config
        except ImportError:
            self.skipTest('this transformers has no HunYuanDenseV1Config at the top level')
        config = HunYuanDenseV1Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
                                      bos_token_id=1, eos_token_id=2, pad_token_id=0)

        def loader():
            torch.manual_seed(0)
            return AutoModelForCausalLM.from_config(config)

        rows, facts = synthetic_rows(), {'rows.jsonl': 'a', 'tokens.jsonl': 'b'}
        recipe = dict(f01_train.RECIPE, epochs=2, rows_per_direction_per_step=4, cal_every=4, lr=1e-2, max_sequence=64)
        steps = len(f01_train.steps_of(rows, recipe))
        registered = {'name': 'test', 'recipe': recipe, 'data': {'inputs': facts},
                      'steps': {'total': steps, 'warmup': 1, 'checkpoints': list(range(4, steps + 1, 4))}}
        original_rows, original_results = f01_train.sft_rows, common.RESULTS
        f01_train.sft_rows = lambda root: (rows, facts)
        with tempfile.TemporaryDirectory() as tmp:
            common.RESULTS = Path(tmp)
            common.write_new(common.RESULTS / 'F01' / 'plan-test.json', registered)
            try:
                value = f01_train.train('attention', Path(tmp) / 'run', registered, loader=loader, pad=0, device='cpu')
            finally:
                f01_train.sft_rows, common.RESULTS = original_rows, original_results
        self.assertEqual(value['status'], 'TRAINED')
        self.assertTrue(all(value['checks'].values()), value['checks'])
        self.assertEqual((value['actual_training_updates'], value['modules_wrapped'], value['trainable_parameters'] > 0), (steps, 8, True))
        self.assertEqual(len(value['cal_readings']), 1 + len(registered['steps']['checkpoints']))
        self.assertEqual(value['selected']['step'], min(value['cal_readings'][1:], key=lambda r: r['cal_cross_entropy'])['step'])
        self.assertEqual(value['off']['same_argmax'], value['off']['positions'])
        self.assertEqual(value['reload']['max_abs'], 0.0)


if __name__ == '__main__':
    unittest.main()
