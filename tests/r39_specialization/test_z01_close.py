"""R39-DENSE-R1 Z01: the closing receipt (scripts/r39_specialization/z01_close/) over a copy of the real results,
and the reading of the lease history. Torch-free; nothing is written into the real tree."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'z01_close'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import z01_node  # noqa: E402

REAL = common.RESULTS
KINDS = ('pass', 'complete_negative', 'blocked', 'skipped_by_route', 'failed_technical', 'not_run', 'waiting_on_route')


class Tree:
    """The real tree copied: the builders of the experience records run over the committed receipts."""

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        common.RESULTS = Path(self.tmp.name) / 'results'
        shutil.copytree(REAL, common.RESULTS)
        (common.RESULTS / 'Z01' / 'receipt.json').unlink(missing_ok=True)      # the node under test has no receipt in the tree
        return common.RESULTS

    def __exit__(self, *exc):
        common.RESULTS = REAL
        self.tmp.cleanup()


class Close(unittest.TestCase):
    def test_the_lease_history_is_counted_by_node_of_this_round_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            history = Path(tmp) / 'history.log'
            history.write_text('\n'.join([
                json.dumps({'event': 'acquire_refused', 'batch': 'r39-r1-e02-memory-v1', 'time': 't'}),
                'a line the lease writes outside its events',
                json.dumps({'event': 'release', 'batch': 'r39-r1-e02-memory-v1', 'rc': 0, 'wall_ms': 60000, 'time': 't'}),
                json.dumps({'event': 'release', 'batch': 'r39-r1-f02-attention-direction-v1', 'rc': 1, 'wall_ms': 120000}),
                json.dumps({'event': 'release', 'batch': 'another-project-batch', 'rc': 0, 'wall_ms': 99999999}),
                json.dumps({'event': 'release', 'batch': 'r39-r1-e02-memory-v1', 'rc': 0})]) + '\n', encoding='utf-8')
            lease = z01_node.lease_resources(str(history))
        self.assertEqual(lease['by_node'], {
            'E02': {'batches': 2, 'wall_ms': 60000, 'not_zero': 0},
            'F02': {'batches': 1, 'wall_ms': 120000, 'not_zero': 1}})
        self.assertEqual((lease['acquire_refused'], lease['hours_under_the_lease'], len(lease['batches'])), (1, 0.05, 3))
        self.assertEqual([b['node'] for b in lease['batches']], ['E02', 'F02', 'E02'])
        self.assertEqual((lease['under_five_seconds']['count'], lease['under_five_seconds']['batches']), (1, ['r39-r1-e02-memory-v1']))
        self.assertEqual(len(lease['sha256']), 64)

    def test_every_node_is_counted_once_and_the_closing_node_is_not_listed_as_not_reached(self):
        with Tree():
            # L01 is committed as PASS; the closing is read here from a tree where its receipt is missing
            (common.RESULTS / 'L01' / 'receipt.json').unlink(missing_ok=True)
            value = z01_node.build(None, None)
            tree = common.RESULTS
            missing = [n for n in common.order() if n != 'Z01' and common.current_receipt(n, tree)[0] is None]
        order = common.order()
        self.assertEqual(list(value['nodes']), order)
        self.assertIn('L01', value['unresolved'])
        self.assertFalse(value['all_terminal'])
        self.assertEqual(value['status'], 'BLOCKED')
        counted = [n for kind in KINDS for n in value['counts'][kind]]
        self.assertEqual(sorted(counted), sorted(n for n in order if n != 'Z01'))
        self.assertEqual((value['nodes']['Z01']['status'], value['nodes']['Z01']['receipt_sha256']), ('CLOSING', None))
        self.assertNotIn('Z01', value['not_reached'])
        self.assertEqual(value['not_reached'], missing)
        # the resume admitted the teacher set of K01: the skip of K03 the route wrote in the round no longer counts,
        # K03 waits ready on its route, and X01 waits on it: the closing of the resume is BLOCKED, not PASS
        self.assertEqual((value['nodes']['K03']['status'], value['nodes']['K03']['receipt_status']), ('READY', 'SKIPPED_CONDITION'))
        self.assertEqual((value['nodes']['X01']['status'], value['nodes']['X01']['receipt_status']),
                         ('WAITING', 'COMPLETE_NEGATIVE'))
        self.assertEqual(value['nodes']['X01']['route']['status'], 'WAITING')
        # L02B is read waiting here too: its skip binds L01, whose receipt this tree lacks
        self.assertEqual(sorted(value['counts']['waiting_on_route']), ['K03', 'L02B', 'X01'])
        self.assertTrue({'K03', 'X01'} <= set(value['unresolved']))
        for node in order:                                   # the receipt that counts is the one recorded last
            expected = None if node in ('Z01', 'L01') else common.current_receipt(node, REAL)[2]
            self.assertEqual(value['nodes'][node]['receipt_sha256'], expected, node)
            self.assertEqual(value['nodes'][node].get('receipt_file'), None if expected is None else common.current_receipt(node, REAL)[1].name, node)
        self.assertTrue(value['counts']['blocked_not_counted_as_passed'])
        self.assertIsNone(value['resources']['lease'])                # no history handed over: nothing is claimed

    def test_a_receipt_the_route_wrote_counts_while_the_route_reads_it_again_the_same(self):
        ready = {'status': 'READY', 'detail': 'matched-source distillation', 'failed_on': None}
        skip = {'status': 'SKIPPED_CONDITION', 'failed_on': 'K01'}
        self.assertIn('the route reads READY now', z01_node.reopened('K03', skip, ready))
        self.assertIsNone(z01_node.reopened('K03', skip, dict(ready, status='SKIPPED_CONDITION', failed_on='K01')))
        self.assertIn('would write SKIPPED_CONDITION on F02 now',
                      z01_node.reopened('K03', skip, dict(ready, status='SKIPPED_CONDITION', failed_on='F02')))
        self.assertIsNone(z01_node.reopened('K02', {'status': 'COMPLETE_NEGATIVE'}, ready))      # a node script wrote it
        self.assertIsNone(z01_node.reopened('K02', {'status': 'PASS'}, ready))
        self.assertIsNone(z01_node.reopened('K03', None, ready))
        waiting = {'status': 'WAITING', 'detail': 'stale route: K03', 'failed_on': None}
        self.assertIn('the route reads WAITING now', z01_node.reopened('X01', {'status': 'COMPLETE_NEGATIVE'}, waiting))
        self.assertIsNone(z01_node.reopened('X01', {'status': 'COMPLETE_NEGATIVE'},
                                             {'status': 'COMPLETE_NEGATIVE', 'detail': 'no new candidate', 'failed_on': None}))


if __name__ == '__main__':
    unittest.main()
