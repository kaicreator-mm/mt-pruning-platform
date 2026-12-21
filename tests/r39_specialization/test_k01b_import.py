"""R39-DENSE-R1 K01B: the Gemini delivery imported as candidates over the pack
(scripts/r39_specialization/k01_teacher/k01b_import.py). The delivery is synthetic; nothing is read from the Drive
and nothing is written into the real tree."""
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'k01_teacher',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tests.r39_specialization.test_k01_pack import admit, rows  # noqa: E402
import common  # noqa: E402
import k01_pack  # noqa: E402
import k01c_generate  # noqa: E402
import k01b_import  # noqa: E402


def gemini(record, text, **extra):
    """A record as the delivery writes it (schema r39-gemini-teacher-v1)."""
    return dict({'id': 'T01-%s' % record['source_id'][-4:], 'family_id': record['family_id'], 'track': 'T01',
                 'direction': record['direction'], 'source': record['source'], 'teacher_target': text, 'teacher_provider': 'Gemini',
                 'teacher_model': 'gemini-test-1', 'source_id': record['source_id'], 'source_sha256': record['source_sha256'],
                 'quality_checks': {'fidelity': True, 'completeness': True, 'naturalness': True}, 'self_review_status': 'CANDIDATE_ACCEPT',
                 'admission_status': 'PENDING', 'split_eligibility': 'FIT_CANDIDATE', 'source_origin': 'same_source_pack'}, **extra)


class Delivery:
    """A delivery directory: shards written, then the manifest over them."""

    def __init__(self, root):
        self.root = Path(root)
        self.shards = []

    def shard(self, path, records, track, lineage):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        data = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records).encode('utf-8')
        target.write_bytes(data)
        self.shards.append({'track': track, 'path': path, 'batch_id': 'wave03-batch09', 'record_count': len(records),
                            'direction_counts': dict(Counter(r['direction'] for r in records)),
                            'family_count': len({r['family_id'] for r in records}), 'byte_size': len(data),
                            'sha256': common.sha(data), 'source_lineage': lineage})
        return target

    def manifest(self):
        common.write_new(self.root / 'manifest.json', {
            'wave': 'R39-WAVE03-GEMINI-TEACHER-DISTILLATION', 'schema_version': 'r39-gemini-teacher-v1', 'batch_id': 'wave03-batch09',
            'teacher_model': 'gemini-test-1', 'total_shards': len(self.shards), 'total_records': sum(s['record_count'] for s in self.shards),
            'shards': self.shards})


class Control(unittest.TestCase):
    def test_the_control_teacher_is_registered_from_the_receipts_and_generates_nothing(self):
        import shutil
        import k01d_node
        with tempfile.TemporaryDirectory() as tmp:
            real = common.RESULTS
            common.RESULTS = Path(tmp) / 'results'
            shutil.copytree(real, common.RESULTS)
            shutil.rmtree(common.RESULTS / 'K01D')                      # the node under test has no receipt in the tree
            try:
                with patch('common.now', side_effect=['2026-12-21T00:00:00Z', '2026-12-21T00:00:01Z']):
                    value, digest = k01d_node.build()
                    second = k01d_node.build()
            finally:
                common.RESULTS = real
            names = sorted(p.name for p in (Path(tmp) / 'results' / 'K01D').iterdir())
            first = common.read_json(Path(tmp) / 'results' / 'K01D' / 'receipt.json')
            file_sha = common.sha256_file(Path(tmp) / 'results' / 'K01D' / 'receipt.json')
        self.assertEqual((value['status'], value['new_candidate'], value['not_a_prerequisite']), ('PASS', False, True))
        self.assertEqual(value['accepted_by_direction'], {'zh-my': 84, 'my-zh': 92})
        self.assertEqual([s['name'] for s in value['sets']], ['K01 wave 01', 'K01 wave 02', 'K01 wave 03', 'K01 wave 04',
                                                              'K01L-01 (the loop rows)'])
        self.assertEqual(value['sets'][-1]['sha256'][:12], 'f9fd00ced6d2')
        self.assertEqual(value['sets'][-1]['by_direction'], {'my-zh': 63, 'zh-my': 59})
        self.assertEqual((names[1], names[0][:16], len(names)), ('receipt.json', 'receipt-register', 2))   # a rerun writes another name
        self.assertEqual((first['recorded_at'], second[0]['recorded_at']), ('2026-12-21T00:00:00Z', '2026-12-21T00:00:01Z'))
        self.assertEqual((first, file_sha), (value, digest))


class Import(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.table = rows()
        admitted, snapshot, environment = admit(self.table)
        d03 = self.root / 'results'
        (d03 / 'D03').mkdir(parents=True)
        common.write_new(d03 / 'D03' / 'receipt.json', {'snapshot': {'rows.jsonl': {'sha256': 'b' * 64}}})
        real = common.RESULTS
        common.RESULTS = d03
        try:
            with admitted, snapshot, environment:
                k01_pack.build(Path('/none'), self.root / 'pack')
        finally:
            common.RESULTS = real
        self.records = k01c_generate.pack_rows(self.root / 'pack')[0]

    def tearDown(self):
        self.tmp.cleanup()

    def generation(self):
        """The plan of the Gemini generation, over the delivery as it stands."""
        admitted, snapshot, environment = admit(self.table)
        d03 = self.root / 'results'
        real = common.RESULTS
        common.RESULTS = d03
        try:
            with admitted, snapshot, environment:
                self.plan, self.plan_sha = k01b_import.plan(self.root / 'delivery', self.root / 'pack', self.root / 'generation', Path('/none'))
        finally:
            common.RESULTS = real
        return self.plan

    def candidates(self):
        return {p.name: common.read_json(p) for p in (self.root / 'generation').glob('*.json') if p.name != 'plan.json'}

    def test_same_source_records_become_candidates_once_and_the_rest_is_listed(self):
        delivery = Delivery(self.root / 'delivery')
        good, other, missing = self.records[0], self.records[1], self.records[2]
        first_text = '设备甲号。' if good['direction'] == 'my-zh' else 'စက်ပစ္စည်း အမှတ် ၅။'
        t01 = [
            gemini(good, first_text),
            gemini(other, '译文甲。', teacher_target=None, translation='译文乙。', teacher_model=None, teacher={'provider': 'Gemini', 'model': 'gemini-test-2'}),
            gemini(missing, '译文。', source_id='NO-SUCH-ROW'),
            gemini(self.records[3], '译文。', source_sha256='f' * 64),
            gemini(self.records[4], '译文。', teacher_model='unknown'),
            gemini(self.records[5], '译文。', admission_status='ACCEPTED'),
        ]
        delivery.shard('T01_ZH_MY/T01-part001.jsonl', t01, 'T01', {'source_origin': 'same_source_pack', 'same_source_pack_used': True})
        synthetic = [dict(gemini(self.records[6], 'xy'), source_id=None, track='T03', id='T03-000001')]
        delivery.shard('T03_Context_WSD/T03-part001.jsonl', synthetic, 'T03', {'source_origin': 'gemini_synthetic_wave03_batch01', 'same_source_pack_used': False})
        delivery.manifest()
        self.generation()
        entry, digest = k01b_import.import_delivery(self.root / 'delivery', self.root / 'generation')
        self.assertEqual(len(entry['shards']), 2)
        same, other_track = entry['shards']
        self.assertEqual((same['imported'], len(same['issues']), same['model_unnamed']), (3, 3, 1))
        self.assertTrue(any('not a row of the pack' in i for i in same['issues']))
        self.assertTrue(any('source_sha256' in i for i in same['issues']))
        self.assertTrue(any('model is not named' in i for i in same['notes']))          # a gap of the lineage, recorded, not a stop
        self.assertTrue(any('no admission' in i for i in same['issues']))
        self.assertEqual((other_track['imported'], other_track['same_source']), (0, False))
        self.assertEqual(entry['imported'], 3)
        files = self.candidates()
        self.assertEqual(sorted(files), sorted(common.sha(r['source_id']) + '.json' for r in (good, other, self.records[4])))
        first, second = files[common.sha(good['source_id']) + '.json'], files[common.sha(other['source_id']) + '.json']
        self.assertEqual((first['id'], first['status'], first['teacher'], first['finish']), (good['source_id'], 'CANDIDATE_ONLY', 'gemini', 'eos'))
        self.assertEqual((first['text'], first['text_sha256']), (t01[0]['teacher_target'], common.text_sha(t01[0]['teacher_target'])))
        self.assertEqual((first['plan_sha256'], first['evidence']['shard_sha256'], first['evidence']['model']),
                         (self.plan_sha, delivery.shards[0]['sha256'], 'gemini-test-1'))
        self.assertEqual((second['text'], second['evidence']['model']), ('译文乙。', 'gemini-test-2'))
        unnamed = files[common.sha(self.records[4]['source_id']) + '.json']
        self.assertEqual((unnamed['evidence']['model'], unnamed['evidence']['lineage_notes']), ('unknown', ['the model is not named: the delivery writes unknown']))
        state = k01b_import.status(self.root / 'generation')
        self.assertEqual((state['imported'], state['rows']), (3, len(self.records)))
        self.assertEqual(state['by_direction'], {d: {'rows': sum(r['direction'] == d for r in self.records), 'imported': sum(r['direction'] == d for r in (good, other, self.records[4]))}
                                                 for d in common.DIRECTIONS})
        # delivered again in another shard: the same text is skipped, another text is a conflict, nothing is overwritten
        again = Delivery(self.root / 'delivery')
        again.shards.append(delivery.shards[0])
        again.shards.append(delivery.shards[1])
        again.shard('T01_ZH_MY/T01-part002.jsonl', [gemini(good, t01[0]['teacher_target']), gemini(other, '另一个译文。')],
                    'T01', {'same_source_pack_used': True})
        (again.root / 'manifest.json').unlink()
        again.manifest()
        entry, _ = k01b_import.import_delivery(self.root / 'delivery', self.root / 'generation')
        self.assertEqual((entry['imported'], entry['shards'][2]['skipped_same'], entry['shards'][2]['conflicts']), (0, 1, [other['source_id']]))
        self.assertEqual(self.candidates()[common.sha(other['source_id']) + '.json']['text'], '译文乙。')
        # a shard whose file is not what the manifest hashes imports nothing and says why
        path = self.root / 'delivery' / 'T01_ZH_MY' / 'T01-part001.jsonl'
        path.write_bytes(path.read_bytes() + (json.dumps(gemini(self.records[7], '新译文。'), ensure_ascii=False) + '\n').encode('utf-8'))
        entry, _ = k01b_import.import_delivery(self.root / 'delivery', self.root / 'generation')
        self.assertTrue(any('sha256 is not the one' in i for i in entry['shards'][0]['issues']))
        self.assertNotIn(common.sha(self.records[7]['source_id']) + '.json', self.candidates())
        # published again under another hash with the manifest updated: listed, not imported
        (again.root / 'manifest.json').unlink()
        again.shards[0].update(sha256=common.sha256_file(path), byte_size=path.stat().st_size, record_count=3)
        again.manifest()
        entry, _ = k01b_import.import_delivery(self.root / 'delivery', self.root / 'generation')
        self.assertTrue(any('another hash' in i for i in entry['shards'][0]['issues']))
        self.assertEqual(entry['shards'][0]['imported'], 0)

    def test_a_shard_that_is_not_what_its_manifest_says_imports_nothing(self):
        delivery = Delivery(self.root / 'delivery')
        good = self.records[0]
        delivery.shard('T01_ZH_MY/T01-part001.jsonl', [gemini(good, '译文。')], 'T01', {'same_source_pack_used': True})
        delivery.manifest()
        self.generation()
        path = self.root / 'delivery' / 'T01_ZH_MY' / 'T01-part001.jsonl'
        path.write_bytes(path.read_bytes() + (json.dumps(gemini(self.records[1], '译文。'), ensure_ascii=False) + '\n').encode('utf-8'))
        entry, _ = k01b_import.import_delivery(self.root / 'delivery', self.root / 'generation')
        shard = entry['shards'][0]
        self.assertEqual((shard['imported'], shard['rows']), (0, 2))
        self.assertTrue(any('sha256' in i for i in shard['issues']) and any('record_count' in i for i in shard['issues']))
        self.assertEqual(self.candidates(), {})

    def test_the_manifest_is_read_and_a_delivery_without_it_stops(self):
        with self.assertRaises((RuntimeError, OSError)):
            k01b_import.read_manifest(self.root / 'nowhere')
        delivery = Delivery(self.root / 'delivery')
        delivery.shard('T03_Context_WSD/T03-part001.jsonl', [dict(gemini(self.records[6], 'xy'), source_id=None, track='T03')], 'T03',
                      {'source_origin': 'gemini_synthetic_wave03_batch01', 'same_source_pack_used': False})
        delivery.manifest()
        self.generation()
        self.assertEqual((self.plan['node'], self.plan['original_model'], self.plan['training_admitted']), ('K01B', 'gemini', False))
        self.assertEqual(len(self.plan['units']), len(self.records))
        self.assertEqual(self.plan['teacher']['wave'], 'R39-WAVE03-GEMINI-TEACHER-DISTILLATION')


if __name__ == '__main__':
    unittest.main()
