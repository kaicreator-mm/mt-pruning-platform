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


def put(node, status, **extra):
    path = common.RESULTS / node / 'receipt.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)                      # the tree of the test: a receipt is replaced, never a real one
    common.write_new(path, dict({'node': node, 'status': status}, **extra))


def build(node):
    """r39_route.build inside the tree of the test, where a committed receipt of the node itself is removed first."""
    assert common.RESULTS != REAL, 'build() writes a receipt: call it inside a Tree'
    (common.RESULTS / node / 'receipt.json').unlink(missing_ok=True)
    return r39_route.build(node)


class Routes(unittest.TestCase):
    def test_a_node_whose_route_did_not_open_is_skipped_and_names_the_dependency(self):
        with Tree() as results:
            put('K01', 'BLOCKED')
            value, digest = build('K02')
            self.assertEqual((value['status'], value['failed_on'], value['run']), ('SKIPPED_CONDITION', 'K01', False))
            self.assertEqual(value['dependencies']['K01']['status'], 'BLOCKED')
            self.assertEqual(len(digest), 64)
            value, _ = build('L02')
            self.assertEqual((value['status'], value['dependencies']['L01']['status']), ('SKIPPED_CONDITION', 'NOT_RUN'))

    def test_x01_keeps_the_bases_without_a_new_candidate_and_passes_one_through(self):
        with Tree() as results:
            put('F01', 'COMPLETE_NEGATIVE', new_candidate=False)
            put('F02', 'COMPLETE_NEGATIVE', new_candidate=False)
            (results / 'E02' / 'receipt.json').unlink(missing_ok=True)      # E02 not reached in this tree
            value, _ = build('X01')
            self.assertEqual((value['status'], value['passed'], value['new_qualification_closed']), ('COMPLETE_NEGATIVE', [], True))
            self.assertEqual(value['candidates']['E02']['status'], 'NOT_RUN')
            self.assertEqual(build('Q01')[0]['status'], 'SKIPPED_CONDITION')
            self.assertEqual(build('Q02')[0]['failed_on'], 'Q01')

    def test_x01_passes_a_candidate_and_q01_is_blocked_without_reading_the_holdout(self):
        with Tree() as results:
            for node in ('F01', 'F02', 'E02', 'K02', 'K03', 'L02'):
                put(node, 'COMPLETE_NEGATIVE', new_candidate=False)
            put('E02', 'PASS', new_candidate=True)
            value, _ = build('X01')
            self.assertEqual((value['status'], value['passed']), ('PASS', ['E02']))
            self.assertFalse(value['promoted_on_cross_entropy_or_proxy'])
            q01, _ = build('Q01')
            self.assertEqual((q01['status'], q01['holdout_read'], q01['run']), ('BLOCKED', False, False))
            self.assertEqual(build('Q02')[0]['status'], 'SKIPPED_CONDITION')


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
