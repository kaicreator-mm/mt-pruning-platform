"""R39-DENSE-R1 L02: the parameters of an arm, the rule of the node, the lines of two readers and the kinds of the
errors (scripts/r39_specialization/l02_loop/). Torch-free; everything is written into a temporary tree."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'l02_loop',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'f01_sft'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import l02_common  # noqa: E402
import l02_node  # noqa: E402
import l02_plan  # noqa: E402
import l02_read  # noqa: E402
from tests.r39_specialization.test_k02_distill import receipt  # noqa: E402

REAL = common.RESULTS


class Arms(unittest.TestCase):
    def test_the_parameters_of_an_arm_are_counted_from_the_dimensions(self):
        self.assertEqual(l02_common.trainable_count(l02_common.LORA, 2048, 32, l02_common.RECIPE), 8388608)    # 4 projections, 32 layers
        self.assertEqual(l02_common.trainable_count(l02_common.STRUCTURE, 2048, 32, l02_common.RECIPE), 8388608)  # L01 counted as many
        self.assertEqual(set(l02_common.CE_ARMS) | set(l02_common.DISTILL_ARMS), set(l02_common.ARMS))
        self.assertEqual([list(p) for p in l02_common.ATTEMPTS], [['loop', 'equal_compute_nonloop'],
                                                                 ['loop_distill', 'equal_compute_nonloop_distill']])
        self.assertEqual(l02_common.GATE, __import__('f01_plan').GATE)            # word for word


class Rule(unittest.TestCase):
    def test_the_relation_errors_of_a_pair(self):
        kinds = [{'base': 'relation', 'candidate': '-'}, {'base': '-', 'candidate': 'relation'},
                 {'base': 'relation', 'candidate': 'relation'}, {'base': 'number', 'candidate': '-'}]
        errors = l02_node.relation(kinds)
        self.assertEqual((errors['repaired'], errors['broken'], errors['net']), (1, 1, 0))
        self.assertEqual((errors['base_rows_with_a_relation_error'], errors['candidate_rows_with_a_relation_error']), (2, 2))
        self.assertEqual(errors['by_arm']['base'], {'-': 1, 'relation': 2, 'number': 1, 'entity': 0, 'omission': 0, 'other': 0})
        self.assertIsNone(l02_node.relation(None))

    def test_the_status_of_an_attempt(self):
        gate, weak = receipt('PASS'), {'complete': True, 'holds': True}
        self.assertEqual(l02_node.decided(gate, weak, {'net': 1}), ('PASS', True))
        self.assertEqual(l02_node.decided(gate, weak, {'net': 0}), ('COMPLETE_NEGATIVE', False))
        self.assertEqual(l02_node.decided(gate, dict(weak, holds=False), {'net': 3}), ('COMPLETE_NEGATIVE', False))
        self.assertEqual(l02_node.decided(gate, dict(weak, complete=False), None), ('BLOCKED', False))
        self.assertEqual(l02_node.decided(gate, weak, None), ('BLOCKED', False))
        self.assertEqual(l02_node.decided(receipt('COMPLETE_NEGATIVE'), weak, {'net': 1}), ('COMPLETE_NEGATIVE', False))
        self.assertEqual(l02_node.decided(receipt('BLOCKED'), weak, {'net': 1}), ('BLOCKED', False))


class Lines(unittest.TestCase):
    def test_two_readers_become_one_set_of_lines(self):
        first = ['abc123def456 c c', '0123456789ab c M', 'aaaaaaaaaaaa m m n a', '# a comment']
        second = ['abc123def456 c c', '0123456789ab c m', 'aaaaaaaaaaaa m m n a']
        with self.assertRaisesRegex(RuntimeError, 'not adjudicated'):
            l02_read.merge(first, second)
        lines, changed = l02_read.merge(first, second, ['0123456789ab c M # the adjudicator'])
        self.assertEqual(lines, first[:3])
        self.assertEqual(changed, ['0123456789ab'])
        with self.assertRaisesRegex(RuntimeError, 'same rows'):
            l02_read.merge(first, second[:-1])
        with self.assertRaisesRegex(RuntimeError, 'twice'):
            l02_read.merge(first + ['abc123def456 c c'], second)
        with self.assertRaisesRegex(RuntimeError, 'outside the sheet'):
            l02_read.merge(first, second, ['zzzzzzzzzzzz c c'])

    def test_the_kinds_go_back_under_the_arms_as_the_reader_saw_them(self):
        panel = [{'b': {'key': '0' * 64, 'direction': 'zh-my', 'screen': True}, 'c': {}},        # an even first sign: the base is FIRST
                 {'b': {'key': 'b' * 64, 'direction': 'zh-my', 'screen': True}, 'c': {}}]        # an odd one: the candidate is FIRST
        with patch.object(l02_read.f01_read, 'panel', return_value=panel):
            rows = l02_read.bind_kinds(['000000000000 relation -', 'bbbbbbbbbbbb - number'], 'base', 'candidate', blind=True)
        self.assertEqual([(r['base'], r['candidate']) for r in rows], [('relation', '-'), ('number', '-')])
        with patch.object(l02_read.f01_read, 'panel', return_value=panel):
            self.assertEqual([(r['base'], r['candidate']) for r in l02_read.bind_kinds(['bbbbbbbbbbbb - number'], 'b', 'c')], [('-', 'number')])
            with self.assertRaisesRegex(RuntimeError, 'two kinds'):
                l02_read.bind_kinds(['000000000000 relation'], 'b', 'c')
            with self.assertRaisesRegex(RuntimeError, 'two kinds'):
                l02_read.bind_kinds(['000000000000 relation tropical'], 'b', 'c')


class Plan(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        common.RESULTS = self.root / 'results'
        common.write_new(common.RESULTS / 'L01' / 'plan-x.json', {'hidden_size': 32, 'layers': 6})
        common.write_new(common.RESULTS / 'P01' / 'hf18-fp16.worker_receipt.json',
                         {'records': {'location': '/v100/p01', 'sha256': 'b' * 64}, 'budget': {'sha256': 'c' * 64}})
        self.l01 = {'node': 'L01', 'status': 'PASS', 'plan': {'file': '/v100/results/L01/plan-x.json'},
                    'window': {'chosen': {'start': 2, 'size': 2, 'layers': [2, 3], 'score': 0.5}}}
        self.k01 = {'node': 'K01', 'status': 'PASS', 'training_admitted': True}
        rows = [{'id': '%s-%d' % (d, n), 'direction': d, 'role': 'fit', 'length': 20 + n} for d in common.DIRECTIONS for n in range(20)]
        self.facts = {'rows.jsonl': 'r' * 64, 'tokens-hy-mt3-1.8b.jsonl': 't' * 64, 'loop_review_sha256': 'l' * 64,
                      'cal_rows': dict.fromkeys(common.DIRECTIONS, 3), 'fit_rows': dict.fromkeys(common.DIRECTIONS, 20),
                      'distill': {'sets': [{'file': '/v100/set.json', 'sha256': 's' * 64}],
                                  'rows': dict.fromkeys(common.DIRECTIONS, 17), 'rows_excluded_over_max_sequence': ['zh-my-3'],
                                  'token_sha256': 'k' * 64}}
        self.rows = {'ce': rows, 'distill': rows[:34]}

    def tearDown(self):
        common.RESULTS = REAL
        self.tmp.cleanup()

    def plan(self, sets=(), **kwargs):
        current = lambda node, results=None: {'L01': (self.l01, Path('L01/receipt.json'), 'e' * 64),
                                              'K01': (self.k01, Path('K01/receipt-x.json'), 'f' * 64)}[node]
        with patch.object(common, 'current_receipt', current), \
                patch.object(l02_plan.l02_rows, 'build', lambda data_root, sets=(): (self.rows, [], self.facts)):
            return l02_plan.build(kwargs.pop('name'), 'data', sets, **kwargs)

    def test_the_ce_plan_holds_the_four_arms_and_the_window_of_l01(self):
        value = self.plan(name='ce')
        self.assertEqual(sorted(value['arms']), sorted(l02_common.CE_ARMS))
        self.assertEqual((value['structure']['window']['start'], value['structure']['window']['size']), (2, 2))
        self.assertEqual(value['structure']['trainable_parameters'], {
            'off': 6 * 4 * 2 * 32 * 16, 'direct': 2048, 'equal_compute_nonloop': 2048, 'loop': 2048})
        self.assertEqual((value['steps']['ce']['per_epoch'], value['steps']['ce']['total']), (2, 20))
        self.assertEqual(value['attempts'], [['loop', 'equal_compute_nonloop']])
        self.assertNotIn('teacher', value)
        self.assertEqual(value['gate']['screen_64'], l02_common.GATE['screen_64'])
        self.assertIn('relation_errors', value['gate'])

    def test_with_teacher_sets_come_the_distillation_arms(self):
        value = self.plan([Path('/v100/set.json')], name='distill')
        self.assertEqual(sorted(value['arms']), sorted(l02_common.ARMS))
        self.assertEqual((value['steps']['distill']['per_epoch'], value['steps']['distill']['total']), (2, 20))
        self.assertEqual(value['attempts'], [list(p) for p in l02_common.ATTEMPTS])
        self.assertEqual(value['teacher']['rows'], dict.fromkeys(common.DIRECTIONS, 17))
        self.k01['status'] = 'BLOCKED'
        with self.assertRaisesRegex(RuntimeError, 'K01 has not passed'):
            self.plan([Path('/v100/set.json')], name='distill2')

    def test_a_replaced_number_needs_its_reason_and_l01_must_have_passed(self):
        with self.assertRaisesRegex(ValueError, 'reason'):
            self.plan(name='x', changes={'epochs': 4})
        self.assertEqual(self.plan(name='x', changes={'epochs': 4}, after='shorter')['steps']['ce']['total'], 8)
        self.l01['status'] = 'COMPLETE_NEGATIVE'
        with self.assertRaisesRegex(RuntimeError, 'L01 has not passed'):
            self.plan(name='y')


if __name__ == '__main__':
    unittest.main()
