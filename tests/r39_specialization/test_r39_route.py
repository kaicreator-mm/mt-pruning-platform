"""R39-DENSE-R1: the nodes the Task DAG routes (scripts/r39_specialization/r39_route.py) and the teacher node
K01 (scripts/r39_specialization/k01_teacher/k01_node.py). Receipts are written into a temporary tree."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'k01_teacher',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import k01_node  # noqa: E402
import r39_route  # noqa: E402

REAL = common.RESULTS


class Tree:
    """The real tree copied, so that the receipts the routes read are the committed ones."""

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        shutil.copytree(REAL, root / 'results')
        shutil.copy(REAL.parent / 'task-dag.json', root / 'task-dag.json')
        common.RESULTS = root / 'results'
        return root / 'results'

    def __exit__(self, *exc):
        common.RESULTS = REAL
        self.tmp.cleanup()


def clear(node):
    """The tree of the test: every receipt of a node goes, whatever its name; a real one is never replaced."""
    for path in (common.RESULTS / node).glob('receipt*.json'):
        path.unlink()


def put(node, status, **extra):
    (common.RESULTS / node).mkdir(parents=True, exist_ok=True)
    clear(node)
    common.write_new(common.RESULTS / node / 'receipt.json', dict({'node': node, 'status': status}, **extra))


def build(node):
    """r39_route.build inside the tree of the test, where a committed receipt of the node itself is removed first."""
    assert common.RESULTS != REAL, 'build() writes a receipt: call it inside a Tree'
    clear(node)
    return r39_route.build(node)


def skip(node):
    """The receipt the route writes for a node it skipped: it binds every dependency of the node as it counts."""
    assert common.RESULTS != REAL, 'skip() writes a receipt: call it inside a Tree'
    clear(node)
    return r39_route.skipped(node, 'K01', 'of the test')


class Routes(unittest.TestCase):
    def test_the_route_reads_without_writing_and_reads_what_it_would_write(self):
        with Tree() as results:
            put('K01', 'BLOCKED')
            clear('K02')
            read, digest = r39_route.build('K02', write=False)
            self.assertEqual((read['status'], read['failed_on'], digest), ('SKIPPED_CONDITION', 'K01', None))
            self.assertEqual(list((results / 'K02').glob('receipt*.json')), [])
            written, digest = build('K02')
            self.assertEqual(len(digest), 64)
            for key in ('status', 'failed_on', 'detail', 'dependencies', 'condition', 'run_if', 'after_terminal', 'scope'):
                self.assertEqual(written[key], read[key], key)

    def test_a_node_whose_route_did_not_open_is_skipped_and_names_the_dependency(self):
        with Tree() as results:
            put('K01', 'BLOCKED')
            value, digest = build('K02')
            self.assertEqual((value['status'], value['failed_on'], value['run']), ('SKIPPED_CONDITION', 'K01', False))
            self.assertEqual(value['dependencies']['K01']['status'], 'BLOCKED')
            self.assertEqual(len(digest), 64)
            clear('L01')                                                   # committed as PASS: the route is read without it
            value, _ = build('L02')
            self.assertEqual(value['status'], 'WAITING')
            self.assertFalse((results / 'L02' / 'receipt.json').exists())
            put('L01', 'PASS')
            self.assertEqual(build('L02')[0]['detail'], 'CE_ONLY')
            put('L01', 'COMPLETE_NEGATIVE')
            self.assertEqual(build('L02')[0]['status'], 'SKIPPED_CONDITION')

    def test_positive_routes_do_not_write_terminal_receipts(self):
        with Tree():
            for node in ('K01', 'L01', 'Q01'):
                put(node, 'PASS')
            for node in ('K02', 'K03', 'L02', 'Q02'):
                value, digest = build(node)
                self.assertEqual(value['status'], 'READY')
                self.assertIsNone(digest)
            put('F01', 'FAILED_TECHNICAL', usable18=False)
            self.assertEqual(build('K02')[0]['failed_on'], 'F01')

    def test_historical_unreached_loop_keeps_selection_pending(self):
        with Tree():
            self.assertEqual(build('X01')[0]['status'], 'WAITING')
            from unittest.mock import patch
            with patch('admission.admitted', side_effect=RuntimeError('no fit')):
                self.assertEqual(build('L01')[0]['status'], 'WAITING')
            with patch('admission.admitted', return_value=([1, 2], 'review')):
                self.assertEqual(build('L01')[0]['status'], 'READY')

    def test_x01_keeps_the_bases_without_a_new_candidate_and_passes_one_through(self):
        with Tree() as results:
            put('F01', 'COMPLETE_NEGATIVE', new_candidate=False)
            put('F02', 'COMPLETE_NEGATIVE', new_candidate=False)
            for name in ('K02', 'K03', 'L02'):
                put(name, 'SKIPPED_CONDITION')                               # a skip that binds no dependency
            for name in ('K01A', 'K01B', 'K01C', 'K01D', 'K01E'):
                put(name, 'COMPLETE_NEGATIVE')
            for name in ('K02A', 'K02B', 'K02C', 'K02D', 'K02E', 'L02B'):
                skip(name)
            (results / 'E02' / 'receipt.json').unlink(missing_ok=True)      # E02 not reached in this tree
            self.assertEqual(build('X01')[0]['status'], 'WAITING')
            put('E02', 'COMPLETE_NEGATIVE', new_candidate=False)
            value, _ = build('X01')                                          # a skip without its dependencies is not a closed route
            self.assertEqual((value['status'], value['detail']),
                             ('WAITING', 'stale route: K02 was skipped without its dependencies'))
            for name in ('K02', 'K03', 'L02', 'L02B'):                       # L02B again: its skip was bound to the older L02
                skip(name)
            value, _ = build('X01')
            self.assertEqual((value['status'], value['passed'], value['new_qualification_closed']), ('COMPLETE_NEGATIVE', [], True))
            self.assertEqual(list(value['candidates']), list(r39_route.common.candidates()))
            self.assertEqual(value['candidates']['E02']['status'], 'COMPLETE_NEGATIVE')
            self.assertEqual(build('Q01')[0]['status'], 'SKIPPED_CONDITION')
            self.assertEqual(build('Q02')[0]['failed_on'], 'Q01')

    def test_x01_passes_a_candidate_and_q01_is_blocked_without_reading_the_holdout(self):
        with Tree() as results:
            for node in ('F01', 'F02', 'E02', 'K02', 'K03', 'L02', 'K01A', 'K01B', 'K01C', 'K01D', 'K01E'):
                put(node, 'COMPLETE_NEGATIVE', new_candidate=False)
            for name in ('K02A', 'K02B', 'K02C', 'K02D', 'K02E', 'L02B'):
                skip(name)
            put('E02', 'PASS', new_candidate=True)
            value, _ = build('X01')
            self.assertEqual((value['status'], value['passed']), ('PASS', ['E02']))
            self.assertFalse(value['promoted_on_cross_entropy_or_proxy'])
            q01, _ = build('Q01')
            self.assertEqual((q01['status'], q01['holdout_read'], q01['run']), ('BLOCKED', False, False))
            self.assertEqual(build('Q02')[0]['status'], 'SKIPPED_CONDITION')


    def test_a_skip_whose_dependency_changed_since_does_not_close_the_selection(self):
        with Tree():
            for node in ('F01', 'F02', 'E02'):
                put(node, 'COMPLETE_NEGATIVE', new_candidate=False)
            for name in r39_route.common.candidates():
                skip(name)
            put('K01', 'PASS')                                               # a teacher set admitted after the skips
            value, _ = build('X01')
            self.assertEqual((value['status'], value['detail']), ('WAITING', 'stale route: K02'))
            self.assertFalse((common.RESULTS / 'X01' / 'receipt.json').exists())

    def test_d03_is_a_data_entry_while_its_structure_passed(self):
        with Tree():
            from unittest.mock import patch
            clear('L01')
            put('D03', 'BLOCKED', structure_passed=True)                     # what D02/D03 write while admission is pending
            with patch('admission.admitted', return_value=([1, 2], 'review')):
                value, digest = build('L01')
            self.assertEqual((value['status'], digest), ('READY', None))
            self.assertEqual(value['detail'], {'pairs': 1, 'review_sha256': 'review'})
            put('D03', 'BLOCKED', structure_passed=False)
            self.assertEqual(build('L01')[0]['failed_on'], 'D03')

    def test_the_nodes_of_the_increment_route_on_the_receipts_of_their_dependencies(self):
        from unittest.mock import patch
        with Tree():
            with patch('admission.admitted', return_value=([1, 2, 3, 4], 'review')):
                value, digest = build('K01A')
            self.assertEqual((value['status'], digest), ('READY', None))
            self.assertEqual(value['detail'], {'teacher_source_rows': 4, 'review_sha256': 'review'})
            with patch('admission.admitted', side_effect=RuntimeError('no review')):
                value, _ = build('K01A')
            self.assertEqual((value['status'], value['failed_on']), ('SKIPPED_CONDITION', 'D03'))
            self.assertEqual(value['dependencies']['K01']['status'], 'PASS')
            for node in ('K01B', 'K01D'):
                self.assertEqual(build(node)[0]['status'], 'READY')
            put('K01A', 'PASS', teacher30b_ready=False)
            self.assertEqual(build('K01C')[0]['failed_on'], 'K01A')
            put('K01A', 'PASS', teacher30b_ready=True)
            self.assertEqual(build('K01C')[0]['status'], 'READY')
            for node, status in (('K01B', 'COMPLETE_NEGATIVE'), ('K01C', 'COMPLETE_NEGATIVE'), ('K01D', 'COMPLETE_NEGATIVE')):
                put(node, status)
            self.assertEqual(build('K01E')[0]['failed_on'], 'K01B')
            put('K01B', 'PASS')
            self.assertEqual(build('K01E')[0]['status'], 'READY')
            put('K01E', 'COMPLETE_NEGATIVE')
            self.assertEqual(build('K02A')[0]['failed_on'], 'K01E')
            put('K01E', 'PASS', multi_teacher_rule=True)
            self.assertEqual(build('K02A')[0]['status'], 'READY')
            self.assertEqual(build('K02B')[0]['failed_on'], 'K01C')          # the 30B teacher has no admitted set here
            self.assertEqual(build('K02C')[0]['status'], 'READY')
            put('K01E', 'PASS', multi_teacher_rule=False)
            self.assertEqual(build('K02C')[0]['failed_on'], 'K01E')
            self.assertEqual(build('K02D')[0]['status'], 'READY')
            put('F01', 'COMPLETE_NEGATIVE', new_candidate=False, usable18=False)
            self.assertEqual(build('K02D')[0]['failed_on'], 'F01')
            put('F01', 'COMPLETE_NEGATIVE', new_candidate=False, usable18=True)
            self.assertEqual(build('K02E')[0]['failed_on'], 'K01D')
            put('K01D', 'PASS')
            self.assertEqual(build('K02E')[0]['status'], 'READY')
            self.assertEqual(build('L02B')[0]['failed_on'], 'L02')           # the committed L02 is the skip of the first round
            put('L02', 'PASS')
            self.assertEqual(build('L02B')[0]['status'], 'READY')


class Teacher(unittest.TestCase):
    def test_k01_is_blocked_on_the_real_records_and_reads_no_candidate(self):
        common.RESULTS = REAL
        try:
            value = k01_node.build()
        finally:
            common.RESULTS = REAL
        teacher = value['teachers']['historical_four_teacher']
        self.assertEqual(value['status'], 'BLOCKED')
        self.assertEqual((teacher['candidates'], teacher['admitted_for_training']), ({'dev': 600, 'train': 3400}, False))
        self.assertEqual(value['teachers']['k128']['speed']['rows'], 192)
        self.assertGreater(value['teachers']['k128']['hours_for_the_fit_sources'], value['teachers']['dense_7b']['hours_for_the_fit_sources'])
        self.assertEqual(value['fit_sources']['rows'], 2971)
        self.assertIsNone(value['usable_training_set'])


if __name__ == '__main__':
    unittest.main()
