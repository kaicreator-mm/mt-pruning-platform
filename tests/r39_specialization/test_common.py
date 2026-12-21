"""R39-DENSE-R1: the shared helpers (scripts/r39_specialization/common.py). No file outside a temp dir."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402

BURMESE = 'ရန်ကုန်မှာ နေမယ်။'
MY_LONG = 'ရန်ကုန်မြို့မှာ နေမည့်အကြောင်း သူက ပြောခဲ့ပါတယ်။'


class BytesAndFiles(unittest.TestCase):
    def test_sha_is_of_the_utf8_bytes(self):
        self.assertEqual(common.sha('ab'), common.sha(b'ab'))
        self.assertEqual(len(common.sha('အ')), 64)

    def test_canonical_is_one_form_for_one_value(self):
        self.assertEqual(common.canonical({'b': 1, 'a': [2, 3]}), b'{"a":[2,3],"b":1}')

    def test_write_new_creates_once_and_refuses_a_second_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'node' / 'receipt.json'
            first = common.write_new(path, {'a': 1})
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), {'a': 1})
            self.assertEqual(first, common.sha256_file(path))
            with self.assertRaises(FileExistsError):
                common.write_new(path, {'a': 2})
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), {'a': 1})

    def test_read_jsonl_skips_blank_lines_and_rejects_a_non_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rows.jsonl'
            path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding='utf-8')
            self.assertEqual(common.read_jsonl(path), [{'a': 1}, {'a': 2}])
            path.write_text('[1, 2]\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                common.read_jsonl(path)

    def test_code_sha_ignores_the_checkout_line_ending(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'x.py'
            path.write_bytes(b'a = 1\nb = 2\n')
            self.assertEqual(common.code_sha(path), common.sha(b'a = 1\nb = 2\n'))
            path.write_bytes(b'a = 1\r\nb = 2\r\n')
            self.assertEqual(common.code_sha(path), common.sha(b'a = 1\nb = 2\n'))


class Routing(unittest.TestCase):
    """The routing of common.py is the routing of docs/research/r39-specialization/check_dag.py."""

    def setUp(self):
        self.plan = common.load_plan()

    def test_check_dag_passes_and_the_plan_is_the_frozen_one(self):
        run = subprocess.run([sys.executable, '-I', '-B', str(common.DOCS / 'check_dag.py')],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('PASS 19 nodes, 33 dependencies, 8 routing checks', run.stdout)
        # the plan in the working tree is the blob of the planning commit (CRLF checkout aside)
        blob = subprocess.run(['git', '-C', str(common.REPO), 'cat-file', 'blob',
                               '6df1fa212649d793ca30db6ca56ddadeb218a556:docs/research/r39-specialization/task-dag.json'],
                              capture_output=True, check=True).stdout
        self.assertEqual(common.code_sha(common.PLAN), common.sha(blob))

    def test_the_eight_routing_checks(self):
        simulate, plan = common.simulate, self.plan
        self.assertEqual(set(simulate(plan, {}).values()), {'PASS'})
        self.assertEqual(simulate(plan, {'D02': 'BLOCKED'})['D03'], 'PASS')
        states = simulate(plan, {}, model7_ready=False, usable7=False)
        self.assertEqual(states['F02'], 'SKIPPED_CONDITION')
        self.assertEqual(states['F01'], 'PASS')
        self.assertEqual(states['K02'], 'PASS')
        states = simulate(plan, {}, teacher_available=False)
        self.assertEqual(states['K02'], 'SKIPPED_CONDITION')
        self.assertEqual(states['L02'], 'PASS')
        states = simulate(plan, {'F01': 'COMPLETE_NEGATIVE', 'F02': 'COMPLETE_NEGATIVE',
                                 'E01': 'COMPLETE_NEGATIVE', 'L02': 'COMPLETE_NEGATIVE'}, new_candidate=False)
        self.assertEqual(states['X01'], 'SKIPPED_CONDITION')
        self.assertEqual(states['Q01'], 'SKIPPED_CONDITION')
        states = simulate(plan, {'D01': 'BLOCKED', 'D02': 'BLOCKED'}, qualified_data=False,
                          usable18=False, usable7=False)
        self.assertEqual(states['D03'], 'SKIPPED_CONDITION')
        self.assertEqual(states['P01'], 'PASS')
        self.assertEqual(simulate(plan, {'Q01': 'BLOCKED'})['Q02'], 'SKIPPED_CONDITION')
        self.assertEqual(common.route(common.node('Q01', plan), {}, {}), 'WAIT')

    def test_a_blocked_upstream_waits_and_a_terminal_one_does_not(self):
        node = common.node('D03')
        self.assertEqual(common.route(node, {'D01': 'BLOCKED', 'D02': 'PASS'}, dict.fromkeys(common.FACT_KEYS, True)), 'RUN')
        self.assertEqual(common.route(node, {'D01': 'BLOCKED'}, dict.fromkeys(common.FACT_KEYS, True)), 'WAIT')
        self.assertEqual(common.route(node, {'D01': 'BLOCKED', 'D02': 'BLOCKED'}, dict.fromkeys(common.FACT_KEYS, True)),
                         'SKIPPED_CONDITION')

    def test_every_node_is_reachable_in_order(self):
        base = common.order(common.read_json(common.PLAN))
        order = common.order(self.plan)
        self.assertEqual((len(base), base[0], base[-1]), (19, 'R00', 'Z01'))
        self.assertEqual(order[-1], 'Z01')
        self.assertEqual([k for k in order if k in base], base)              # the nodes of version 1.0 keep their order


class Increments(unittest.TestCase):
    """The registered increments of the frozen plan (task-dag-increments.json), read after version 1.0."""

    def setUp(self):
        self.steps = common.registered_increments()

    def test_the_registered_file_is_the_one_hashed_and_adds_what_it_counts(self):
        self.assertEqual([step['id'] for step in self.steps], ['R39-DENSE-R1-DELTA-MULTI-TEACHER'])
        base = {n['id']: n for n in common.read_json(common.PLAN)['nodes']}
        plan = common.load_plan()
        self.assertEqual(plan['increments_read'], [step['id'] for step in self.steps])
        self.assertEqual(len(plan['nodes']), 19 + sum(step['node_count'] for step in self.steps))
        added = []
        for step in self.steps:
            delta = common.read_json(common.DOCS / step['file'])
            self.assertEqual(common.file_sha256(common.DOCS / step['file']), step['sha256'])
            self.assertEqual((len(delta['nodes']), delta['node_count'], delta['edge_count']),
                             (step['node_count'], step['node_count'], step['edge_count']))
            added += [n['id'] for n in delta['nodes']]
            for target, parents in delta.get('extra_edges', {}).items():     # edges are appended to version 1.0, nothing else
                self.assertEqual(common.node(target, plan)['after_terminal'], base[target]['after_terminal'] + parents)
        self.assertEqual([k for k in common.order(plan) if k not in base], added)
        for key, node in base.items():
            self.assertEqual({k: v for k, v in common.node(key, plan).items() if k != 'after_terminal'},
                             {k: v for k, v in node.items() if k != 'after_terminal'})

    def test_a_file_that_is_not_the_one_hashed_stops_the_reader(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            registry = Path(tmp) / 'task-dag-increments.json'
            with patch.object(common, 'INCREMENTS', registry):
                registry.write_text(json.dumps({'increments': [dict(self.steps[0], sha256='0' * 64)]}), encoding='utf-8')
                with self.assertRaisesRegex(RuntimeError, 'not the file its registration hashed'):
                    common.load_plan()
                registry.write_text(json.dumps({'increments': [dict(self.steps[0], edge_count=self.steps[0]['edge_count'] + 1)]}),
                                     encoding='utf-8')
                with self.assertRaisesRegex(RuntimeError, 'counts its dependencies wrong'):
                    common.load_plan()
                registry.unlink()
                self.assertEqual(common.load_plan()['nodes'], common.read_json(common.PLAN)['nodes'])   # none registered: version 1.0

    def test_the_increment_check_passes(self):
        run = subprocess.run([sys.executable, '-I', '-B', str(common.DOCS / 'check_dag_increment.py')],
                             capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(run.returncode, 0, run.stderr)
        for step in self.steps:
            self.assertIn('PASS increment %s: %d nodes, %d dependencies' % (step['id'], step['node_count'], step['edge_count']),
                          run.stdout)

    def test_the_selection_reads_the_candidates_of_the_increment(self):
        plan = common.load_plan()
        marked = [n['id'] for n in plan['nodes'] if n.get('candidate')]
        self.assertEqual(marked, ['K02A', 'K02B', 'K02C', 'K02D', 'K02E', 'L02B'])
        self.assertEqual(common.candidates(), common.CANDIDATES + tuple(marked))
        self.assertEqual(common.node('X01', plan)['after_terminal'][6:], list(common.candidates())[6:])
        self.assertEqual(sorted(common.node('X01', plan)['after_terminal']), sorted(common.candidates()))
        states = common.simulate(plan, {}, teacher_source_reviewed=False)
        self.assertEqual([states[k] for k in ('K01A', 'K01C', 'K02D', 'K02B')], ['SKIPPED_CONDITION'] * 4)
        self.assertEqual(states['X01'], 'PASS')                               # K02A and K02C pass without a source pack


class TextChecks(unittest.TestCase):
    def test_digits_in_three_writings_are_one_multiset(self):
        self.assertEqual(common.digit_multiset('500 ကီလို'), common.digit_multiset('၅၀၀ ကီလို'))
        self.assertEqual(common.digit_multiset('５００'), common.digit_multiset('500'))
        self.assertNotEqual(common.digit_multiset('500'), common.digit_multiset('5000'))

    def test_a_clean_pair_has_no_fail(self):
        fails, flags = common.pair_checks('他三点到。', 'သူ နာရီ ၃ ချက်မှာ ရောက်မယ်။', 'zh-my')
        self.assertEqual(fails, [])
        self.assertNotIn('digit_multiset_differs', flags)
        self.assertNotIn('no_sentence_end', flags)

    def test_the_checks_that_fail(self):
        self.assertEqual(common.pair_checks('', 'x', 'zh-my')[0], ['empty_side'])
        self.assertEqual(common.pair_checks('你好 ', 'မင်္ဂလာပါ', 'zh-my')[0], ['whitespace_or_control'])
        self.assertEqual(common.pair_checks('abc', 'abc', 'zh-my')[0], ['same_text', 'no_han_on_zh_side',
                                                                       'no_myanmar_on_my_side'])
        self.assertIn('no_han_on_zh_side', common.pair_checks('hello', 'မင်္ဂလာပါ', 'zh-my')[0])
        self.assertIn('no_myanmar_on_my_side', common.pair_checks('你好', 'hello', 'zh-my')[0])
        # the sides follow the direction
        self.assertIn('no_myanmar_on_my_side', common.pair_checks('hello', 'မင်္ဂလာပါ', 'my-zh')[0])

    def test_the_flags_that_only_report(self):
        flags = common.pair_checks('他500元。', 'သူ ဒေါ်လာ ၄၀၀။', 'zh-my')[1]
        self.assertIn('digit_multiset_differs', flags)
        self.assertIn('digits_on_one_side_only', common.pair_checks('三个人', 'လူ ၃ ယောက်', 'zh-my')[1])
        self.assertIn('han_on_myanmar_side', common.pair_checks('你好', 'မင်္ဂလာ (你好)', 'zh-my')[1])
        self.assertIn('myanmar_letters_on_zh_side', common.pair_checks('你好 က', 'မင်္ဂလာပါ', 'zh-my')[1])
        self.assertIn('no_sentence_end', common.pair_checks('你好', 'မင်္ဂလာပါ', 'zh-my')[1])
        self.assertIn('length_ratio_outlier',
                      common.pair_checks('你好。', 'မင်္ဂလာပါ' * 40 + '။', 'zh-my')[1])
        self.assertIn('length_ratio_outlier', common.pair_checks(MY_LONG, '好。', 'my-zh')[1])
        self.assertNotIn('length_ratio_outlier', common.pair_checks(MY_LONG, '他三点到这里。', 'my-zh')[1])

    def test_zawgyi_marker(self):
        self.assertFalse(common.zawgyi_marker(BURMESE))
        self.assertTrue(common.zawgyi_marker(BURMESE + '\u1075'))

    def test_normalization_is_the_rule_of_r7(self):
        self.assertEqual(common.textutil.normalize('Hello,  World!'), 'helloworld')
        self.assertEqual(common.NEAR_DUPLICATE_JACCARD, 0.80)

    def test_scripts_are_told_apart(self):
        self.assertEqual(common.script_counts('abc'), {'han': 0, 'my': 0, 'latin': 3})
        self.assertEqual(common.script_counts('你好OK'), {'han': 2, 'my': 0, 'latin': 2})
        self.assertEqual(common.script_counts(BURMESE), {'han': 0, 'my': 16, 'latin': 0})
        self.assertEqual(common.script_counts('\U00020000' + BURMESE)['han'], 1)


if __name__ == '__main__':
    unittest.main()
