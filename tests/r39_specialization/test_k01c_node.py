"""R39-DENSE-R1 K01C: the receipt of the K128 teacher from a bound set, the plan and the batch receipts
(scripts/r39_specialization/k01_teacher/k01c_node.py). A synthetic generation; nothing is written into the real tree."""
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
import k01c_node  # noqa: E402
import r39_experience  # noqa: E402

REAL = common.RESULTS
CHECKS = ('meaning', 'completeness', 'naturalness', 'numbers_units', 'polarity_roles', 'entities')
REJECTED = {'zh-1': ('meaning', 'naturalness'), 'zh-2': ('entities',), 'my-3': ('completeness',)}


def ids():
    return ['zh-%d' % n for n in range(8)] + ['my-%d' % n for n in range(8)]


def direction_of(row_id):
    return 'zh-my' if row_id.startswith('zh') else 'my-zh'


def verdict(row_id, reader):
    failed = REJECTED.get(row_id, ())
    standing = 'teacher_better' if row_id == 'zh-0' else 'teacher_worse' if row_id in REJECTED or row_id == 'my-0' else 'equal'
    return {'key': common.sha(row_id)[:12], 'decision': 'REJECT' if failed else 'ACCEPT',
            'checks': {c: c not in failed for c in CHECKS}, 'evidence': 'the word of %s' % row_id, 'standing': standing, 'reviewer': reader}


class Node(unittest.TestCase):
    def test_the_receipt_reads_the_set_the_batches_and_the_identity_and_admits_what_was_accepted(self):
        real_before = sorted(p.name for p in (REAL / 'K01C').glob('receipt*.json'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common.RESULTS = root / 'results'
            shutil.copytree(REAL, common.RESULTS)
            shutil.rmtree(common.RESULTS / 'K01C', ignore_errors=True)
            run = root / 'K01C' / 'k128-v2'
            run.mkdir(parents=True)
            manifest = common.read_json(common.RESULTS / 'K01A' / 'receipt.json')['manifest_sha256']
            common.write_new(run / 'plan.json', {'node': 'K01C', 'pack': {'manifest_sha256': manifest}, 'pilot': ids()[:8],
                                                 'teacher': {'server_command': ['llama-server', '--n-gpu-layers', '99']},
                                                 'prompt': 'the prompt of the student', 'greedy': True, 'cap_rule': 'v2', 'cap': 'the cap of v2',
                                                 'review_sha256': 'r' * 64})
            for name, reader in (('a.json', 'k128-a'), ('b.json', 'k128-b')):
                common.write_new(root / name, [verdict(i, reader) for i in ids()])
            (run / 'batches').mkdir()
            common.write_new(run / 'batches' / 'props-batch-001.json', {'route_check': {'ok': True}})      # not a batch receipt
            common.write_new(run / 'batches' / 'batch-001.json', {
                'lease': 'r39-r1-k01c-k128-v2', 'started_at': '2026-12-21T01:58:36Z', 'finished_at': '2026-12-21T02:25:17Z',
                'seconds': 100.0, 'startup_seconds': 1.6, 'gpu_memory_peak_mib': 4677, 'gpu_memory_readings': 12,
                'server_log_sha256': 's' * 64, 'route_check': {'ok': True}, 'rows_failed': [],
                'rows_done': [{'id': i, 'finish': 'budget' if i == 'zh-3' else 'eos', 'tokens': 640 if i == 'zh-3' else 50, 'cap': 640,
                               'wall_seconds': 5.0 if i.startswith('zh') else 7.5} for i in ids()]})
            common.write_new(root / 'K01C' / 'identity-a9d04884.json', {
                'verified': True, 'model': {'path': '/x/k128.gguf', 'bytes': 18236702240, 'sha256': '5c19d11c', 'matches': True},
                'binary': {'path': '/x/llama-server', 'sha256': 'cf2b8861', 'matches': True},
                'protocol': {'path': '/x/r21.py', 'sha256': 'f1e766db', 'matches': True},
                'gguf': {'metadata': {'general.architecture': 'hy_v3', 'general.quantization_version': 2}, 'tensor_types': {'Q4_K': 407}},
                'gpu': {'name': 'Tesla V100'}})
            rows = [{'id': i, 'key': common.sha(i)[:12], 'direction': direction_of(i), 'decision': 'REJECT' if i in REJECTED or i == 'zh-3' else 'ACCEPT',
                     'reasons': ['truncated_at_the_budget'] if i == 'zh-3' else ['semantic:' + ','.join(REJECTED[i])] if i in REJECTED else [],
                     'chrfpp_against_reference': 30.0 + n} for n, i in enumerate(ids())]
            by_direction = {}
            for d in common.DIRECTIONS:
                part = [r for r in rows if r['direction'] == d]
                by_direction[d] = {'candidates': len(part), 'accepted': sum(r['decision'] == 'ACCEPT' for r in part)}
            bound = {'node': 'K01', 'part': 'teacher_set', 'status': 'BOUND', 'plan_sha256': common.sha256_file(run / 'plan.json'),
                     'units': 16, 'accepted': 12, 'rejected': 4, 'undecided': 0, 'disputes_left': [], 'by_direction': by_direction, 'rows': rows,
                     'verdict_files': [str(root / 'a.json'), str(root / 'b.json')], 'adjudication_file': None}
            common.write_new(root / 'set.json', bound)
            try:
                value, digest = k01c_node.build(root / 'set.json', run, batches=[('r39-r1-k01c-k128-v2', 70)], out_tag='k128-v2')
            finally:
                common.RESULTS = REAL
            self.assertEqual((value['status'], value['training_admitted'], value['accepted']), ('PASS', True, 12))
            self.assertEqual((Path(value['teacher_set']['file']).name, value['teacher']['identity']['architecture']), ('set.json', 'hy_v3'))
            read = value['readings']
            self.assertEqual((read['pilot']['rows'], read['pack']['rows']), (8, 16))
            self.assertEqual(read['pilot']['by_direction']['zh-my']['acceptance_rate'], 0.625)        # zh-1, zh-2 and zh-3 rejected of eight
            self.assertEqual(read['pack']['severe_errors']['zh-my']['mechanical'], 1)
            self.assertEqual(read['pack']['naturalness']['zh-my']['naturalness_failed_among_the_rejected'], 1)
            self.assertEqual(read['pack']['standing_against_the_reference']['zh-my'], {'equal': 4, 'teacher_better': 1, 'teacher_worse': 3})
            self.assertEqual(read['pack']['unfinished']['zh-my'], {'candidates_cut_at_the_budget': 1, 'accepted_among_them': 0})
            self.assertEqual((read['time']['seconds_a_row'], read['time']['startup_seconds']), (6.25, [1.6]))
            self.assertEqual((read['vram']['gpu_memory_peak_mib'], read['resumability']['batches'], read['resumability']['rows_failed']), (4677, 1, 0))
            self.assertEqual(read['pilot']['seconds_a_row'], {'zh-my': 5.0, 'my-zh': None})               # the synthetic pilot is zh-my only
            self.assertFalse(value['against_the_7b']['read'])                                      # the sets of the 7B are on the V100
            self.assertEqual(sorted(p.name for p in (REAL / 'K01C').glob('receipt*.json')), real_before)       # the real tree is not written
            self.assertEqual(sorted(p.name for p in (root / 'results' / 'K01C').glob('receipt*.json')), ['receipt.json'])
            record = r39_experience.k01c(value, [])
            self.assertEqual(record['experiment_id'], 'r39-r1-k01c-k128-teacher-%s' % value['recorded_at'][:10].replace('-', ''))
            self.assertTrue(r39_experience.emit(record).startswith('experiment_id:'))
            bound['status'], bound['disputes_left'] = 'DISPUTES_LEFT', [rows[0]['key']]
            common.write_new(root / 'set2.json', bound)
            common.RESULTS = root / 'results'
            try:
                blocked, _ = k01c_node.build(root / 'set2.json', run, out_tag='disputed')
            finally:
                common.RESULTS = REAL
            self.assertEqual((blocked['status'], blocked['training_admitted']), ('BLOCKED', False))


if __name__ == '__main__':
    unittest.main()
