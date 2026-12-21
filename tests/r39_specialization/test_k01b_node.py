"""R39-DENSE-R1 K01B: the receipt of the Gemini delivery from a bound set and the import ledger
(scripts/r39_specialization/k01_teacher/k01b_node.py). A synthetic delivery; nothing is written into the real tree."""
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
import k01b_node  # noqa: E402
import r39_experience  # noqa: E402
from tests.r39_specialization.test_k01c_node import REJECTED, ids, verdict  # noqa: E402

REAL = common.RESULTS


class Node(unittest.TestCase):
    def test_the_receipt_reads_the_ledger_the_self_claims_and_the_set_and_admits_what_was_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common.RESULTS = root / 'results'
            shutil.copytree(REAL, common.RESULTS)
            run = root / 'K01B' / 'gemini-v1'
            (run / 'imports').mkdir(parents=True)
            manifest = common.read_json(common.RESULTS / 'K01A' / 'receipt.json')['manifest_sha256']
            common.write_new(run / 'plan.json', {'node': 'K01B', 'original_model': 'gemini', 'pack': {'manifest_sha256': manifest}, 'pilot': ids()[:8],
                                                 'review_sha256': 'r' * 64, 'rule': 'two readers decide'})
            for n, row_id in enumerate(ids()):
                common.write_new(run / (common.sha(row_id) + '.json'), {
                    'id': row_id, 'plan_sha256': 'p', 'text': 't ' + row_id, 'text_sha256': common.text_sha('t ' + row_id),
                    'status': 'CANDIDATE_ONLY',
                    'evidence': {'model': 'gemini-2.5-pro' if n % 3 else 'gemini-2.5-flash', 'shard': 'T01/T01-part001.jsonl',
                                 'self_check': {'complete': row_id not in REJECTED}}})
            common.write_new(run / 'imports' / 'import-001.json', {
                'import': 1, 'at': '2026-12-21T00:00:00Z', 'manifest_sha256': 'm' * 64, 'teacher_model': None, 'batch_id': 'b01', 'shards': [
                    {'path': 'T01/T01-part001.jsonl', 'track': 'T01', 'sha256': 'a' * 64, 'same_source': True, 'lineage': {'same_source_pack_used': True},
                     'imported': 16, 'skipped_same': 0, 'conflicts': [], 'issues': []},
                    {'path': 'T03/T03-part001.jsonl', 'track': 'T03', 'sha256': 'b' * 64, 'same_source': False, 'lineage': {}, 'imported': 0,
                     'skipped_same': 0, 'conflicts': [], 'issues': []}]})
            for name, reader in (('a.json', 'g-a'), ('b.json', 'g-b')):
                common.write_new(root / name, [verdict(i, reader) for i in ids()])
            rows = [{'id': i, 'key': common.sha(i)[:12], 'direction': 'zh-my' if i.startswith('zh') else 'my-zh',
                     'decision': 'REJECT' if i in REJECTED else 'ACCEPT', 'reasons': [], 'chrfpp_against_reference': 30.0} for i in ids()]
            by_direction = {}
            for d in common.DIRECTIONS:
                part = [r for r in rows if r['direction'] == d]
                by_direction[d] = {'candidates': len(part), 'accepted': sum(r['decision'] == 'ACCEPT' for r in part)}
            bound = {'node': 'K01', 'part': 'teacher_set', 'status': 'BOUND', 'plan_sha256': common.sha256_file(run / 'plan.json'),
                     'units': 16, 'accepted': 13, 'rejected': 3, 'undecided': 0, 'disputes_left': [], 'by_direction': by_direction, 'rows': rows,
                     'verdict_files': [str(root / 'a.json'), str(root / 'b.json')], 'adjudication_file': None}
            common.write_new(root / 'set.json', bound)
            try:
                value, digest = k01b_node.build(root / 'set.json', run, out_tag='gemini-v1')
            finally:
                common.RESULTS = REAL
            self.assertEqual((value['status'], value['training_admitted'], value['accepted']), ('PASS', True, 13))
            self.assertEqual((value['delivery']['imports'], value['delivery']['imported'], value['delivery']['same_source_shards'],
                              value['delivery']['other_tracks_listed']), (1, 16, 1, 1))
            self.assertEqual(value['teacher']['models_the_candidates_name'], {'gemini-2.5-flash': 6, 'gemini-2.5-pro': 10})
            self.assertEqual(value['self_claims']['rows'], {'claim_complete_false__reject': 3, 'claim_complete_true__accept': 13})
            self.assertNotIn('time', value['readings'])
            self.assertEqual(value['readings']['pack']['rows'], 16)
            record = r39_experience.k01b(value, [])
            self.assertTrue(r39_experience.emit(record).startswith('experiment_id:'))
            self.assertIn('self-check', ' '.join(record['negative_findings']))


if __name__ == '__main__':
    unittest.main()
