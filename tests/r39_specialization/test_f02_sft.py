"""R39-DENSE-R1 F02: the SFT of the 7B (scripts/r39_specialization/f02_sft/), the plan and the receipt; the training
code is that of F01 and is exercised in test_f01_sft.py."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE, HERE.parents[1] / 'scripts' / 'r39_specialization',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'f01_sft',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'f02_sft',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p02_smoke'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_node  # noqa: E402
import f01_plan  # noqa: E402
import f01_train  # noqa: E402
import f02_node  # noqa: E402
import f02_plan  # noqa: E402
import test_f01_sft  # noqa: E402

NODE = 'F02'


class Plan(unittest.TestCase):
    def plan(self, **changes):
        options = {k: changes.pop(k) for k in ('changes', 'after') if k in changes}
        rows = test_f01_sft.synthetic_rows()
        rows += [dict(rows[0], id='long-%d' % n, direction=d, length=1500) for n, d in enumerate(common.DIRECTIONS)]
        original = f01_train.sft_rows
        f01_train.sft_rows = lambda root, model=None: (rows, {'rows.jsonl': 'a', 'tokens-%s.jsonl' % model: 'b'})
        try:
            value = f01_plan.build('attention', 'test', 'tokens', **options, **changes)
        finally:
            f01_train.sft_rows = original
        return value

    def test_the_plan_of_the_7b_names_its_model_its_base_and_its_own_readings(self):
        base = {'records': {'location': '/x', 'sha256': 'b' * 64}, 'budget': {'sha256': 'c' * 64}}
        value = self.plan(node=NODE, base_receipt=base)
        self.assertEqual((value['node'], value['model'], value['runtime_arm']), ('F02', 'hy-mt3-7b', 'hf7-nf4'))
        self.assertEqual(value['data']['inputs'], {'rows.jsonl': 'a', 'tokens-hy-mt3-7b.jsonl': 'b'})
        self.assertEqual((value['recipe']['microbatch_rows'], value['recipe']['precision']), (1, 'NF4 base with float16 compute, float32 adapters'))
        self.assertEqual(value['base']['baseline_records_sha256'], 'b' * 64)
        self.assertEqual(sorted(set(value['gate']) - set(f01_plan.GATE)), ['naturalness', 'severe_errors', 'truncation'])
        self.assertEqual(value['data']['fit_rows_over_max_sequence'], {'zh-my': 1, 'my-zh': 1})
        self.assertEqual(value['data']['rows_over_max_sequence'], 2)
        self.assertEqual(value['scope'], 'R39_DENSE_R1_F02_SFT_PLAN_REGISTERED_BEFORE_TRAINING')
        with tempfile.TemporaryDirectory() as tmp:
            original = common.RESULTS
            common.RESULTS = Path(tmp)
            try:
                digest = f01_plan.write(value, NODE)
            finally:
                common.RESULTS = original
            self.assertEqual(common.sha256_file(Path(tmp) / 'F02' / 'plan-test.json'), digest)

    def test_a_changed_recipe_needs_its_reason_and_changes_the_steps(self):
        base = {'records': {'location': '/x', 'sha256': 'b' * 64}, 'budget': {'sha256': 'c' * 64}}
        mild = self.plan(base_receipt=base, weighting='direction', changes={'epochs': '1', 'lr': '5e-5'}, after='the semantic step failed')
        self.assertEqual((mild['recipe']['epochs'], mild['recipe']['lr']), (1, 5e-5))
        self.assertEqual((mild['steps']['per_epoch'] * 1, mild['steps']['warmup']), (mild['steps']['total'], max(1, int(0.05 * mild['steps']['total']))))
        self.assertEqual(mild['registered_after'], 'the semantic step failed')
        with self.assertRaises(ValueError):
            f01_plan.changes(['epochs=1'], None)
        with self.assertRaises(ValueError):
            f01_plan.changes(['optimizer=SGD'], 'a reason')
        self.assertEqual(f01_plan.changes(['epochs=1', 'lr=5e-5'], 'a reason'), {'epochs': '1', 'lr': '5e-5'})
        self.assertEqual((f01_plan.number('12'), f01_plan.number('5e-5')), (12, 5e-5))

    def test_the_plan_of_the_1_8b_is_what_it_was(self):
        base = {'records': {'location': '/x', 'sha256': 'b' * 64}, 'budget': {'sha256': 'c' * 64}}
        value = self.plan(base_receipt=base)
        self.assertEqual((value['node'], value['model'], value['recipe']['microbatch_rows']), ('F01', 'hy-mt3-1.8b', 4))
        self.assertNotIn('truncation', value['gate'])
        alike = self.plan(base_receipt=base, weighting='direction')
        self.assertEqual((alike['recipe']['loss_weighting'], alike['recipe']['microbatch_rows']), ('direction', 4))
        self.assertIn('two directions', alike['selection'])
        with self.assertRaises(ValueError):
            self.plan(base_receipt=base, weighting='answers')
        with self.assertRaises(KeyError):
            self.plan(base_receipt=base, node='F03')


class Receipt(unittest.TestCase):
    @test_f01_sft.mock.patch.object(f01_node, 'evidence', test_f01_sft.fixture_evidence)
    def test_the_receipt_of_f02_is_written_for_the_7b(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, original = Path(tmp), common.RESULTS
            common.RESULTS = root / 'results'
            try:
                common.write_new(common.RESULTS / 'F02' / 'plan-test.json', {'gate': {}, 'selection': 'cal', 'registered_after': None})
                helper = test_f01_sft.Receipt('test_the_receipt_names_the_first_candidate_that_passed')
                run, train = helper.candidate(root, 'only', {'screen_64': False, 'full_dev192': False})
                value, _ = f01_node.run([run], [train], (), 'receipt.json', NODE, f02_node.CAPACITY,
                                        ['plan-test.json: a run that ended on memory'], f02_node.CODE)
                self.assertTrue((common.RESULTS / 'F02' / 'receipt.json').is_file())      # under its own node
                self.assertFalse((common.RESULTS / 'F01' / 'receipt.json').exists())
            finally:
                common.RESULTS = original
        self.assertEqual((value['node'], value['status'], value['title'] != ''), ('F02', 'COMPLETE_NEGATIVE', True))
        self.assertEqual((value['usable_start']['model'], value['usable7'], value['new_candidate']), ('Hy-MT3-7B', True, False))
        self.assertIn('the original Hy-MT3-7B', value['usable_start']['meaning'])
        self.assertEqual(value['runs_without_a_candidate'], ['plan-test.json: a run that ended on memory'])
        self.assertEqual(set(value['code_sha256']), {'f01_sft/f01_plan.py', 'f01_sft/f01_train.py', 'f01_sft/f01_gate.py',
                                                     'f01_sft/f01_read.py', 'f01_sft/f01_node.py', 'f02_sft/f02_plan.py',
                                                     'f02_sft/f02_train.py', 'f02_sft/f02_node.py'})
        reading = value['readings'][0]
        self.assertIsNone(reading['severe_errors'])
        self.assertIsNone(reading['naturalness'])


if __name__ == '__main__':
    unittest.main()
