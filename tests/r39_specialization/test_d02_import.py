"""R39-DENSE-R1: D02 validates and imports the Wave01 snapshot (scripts/r39_specialization/d02_import.py)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import d02_import as d02  # noqa: E402

ZH, MY = '他三点到。', 'သူ နာရီ ၃ ချက်မှာ ရောက်မယ်။'


def row(track, number, **changes):
    base = {'id': 'R39-W01-%s-%06d' % (track, number), 'family_id': 'R39-W01-%s-F%06d' % (track, number), 'track': track,
            'direction': 'zh-my', 'source': ZH, 'capabilities': ['x'], 'register': 'spoken', 'domain': 'd',
            'origin': 'gemini_synthetic_original', 'role': 'training_candidate', 'self_check': 'PASS', 'uncertainty_note': ''}
    base.update({'B1': {'target': MY, 'alignments': [{'source_span': '三点', 'target_span': 'နာရီ', 'sense_id': 's'}]},
                 'B2': {'target': MY},
                 'B3': {'target': MY, 'sense_id': 's1', 'sense_candidates': ['s1', 's2'], 'context_evidence': 'e', 'alignments': []},
                 'B4': {'visible_source_prefix': ZH, 'full_source': ZH + '好的。', 'candidate_sense_id': 's1',
                        'expected_action': 'ACCEPT', 'evidence_visible': 'e', 'target': MY},
                 'B5': {'target': MY, 'variant_id': 'A', 'changed_fact': 'c', 'affected_spans': ['နာရီ'], 'expected_relation': 'r'},
                 'B6': {'target': MY, 'entity_id': 'E', 'name_status': 'verified_official', 'source_evidence': 'w',
                        'alignments': [{'source_span': '他', 'target_span': 'သူ', 'sense_id': 's'}]}}[track])
    base.update(changes)
    return base


class Rows(unittest.TestCase):
    def test_a_row_of_every_track_is_valid(self):
        for track in ('B1', 'B2', 'B3', 'B4', 'B5', 'B6'):
            self.assertEqual(d02.validate_row(track, row(track, 1)), [], track)
            self.assertEqual(d02.span_problems(track, row(track, 1)), [], track)

    def test_what_makes_a_row_invalid(self):
        self.assertEqual(d02.validate_row('B2', row('B2', 1, id='R39-W01-B1-000001')), ['id_not_of_the_track'])
        self.assertEqual(d02.validate_row('B2', row('B2', 1, direction='en-my')), ['direction_not_zh_my_or_my_zh'])
        self.assertEqual(d02.validate_row('B2', row('B2', 1, self_check='UNCERTAIN')), ['uncertain_without_a_note'])
        self.assertEqual(d02.validate_row('B2', row('B2', 1, target='')), ['empty_target'])
        self.assertEqual(d02.validate_row('B2', {k: v for k, v in row('B2', 1).items() if k != 'target'}),
                         ['missing target'])
        self.assertEqual(d02.validate_row('B3', row('B3', 1, sense_id='s9')), ['sense_id_not_among_the_candidates'])

    def test_a_gating_row_carries_only_its_visible_prefix(self):
        bad = row('B4', 1, expected_action='MAYBE')
        self.assertEqual(d02.validate_row('B4', bad), ['expected_action_not_accept_reject_abstain'])
        bad = row('B4', 1, visible_source_prefix='不在全文里的前缀')
        self.assertEqual(d02.validate_row('B4', bad), ['visible_prefix_not_a_prefix_of_the_full_source',
                                                        'source_is_not_the_visible_prefix'])
        self.assertEqual(d02.validate_row('B4', row('B4', 1, target=None)), ['accept_case_without_a_target'])
        self.assertEqual(d02.validate_row('B4', row('B4', 1, expected_action='ABSTAIN', target=None, source='他三点',
                                                    visible_source_prefix='他三点')), [])

    def test_a_span_that_is_not_in_its_text_is_a_problem(self):
        self.assertEqual(d02.span_problems('B1', row('B1', 1, alignments=[{'source_span': '五点', 'target_span': 'နာရီ'}])),
                         ['source_span_not_in_its_text'])
        self.assertEqual(d02.span_problems('B1', row('B1', 1, alignments=[{'source_span': '三点'}])),
                         ['target_span_not_in_its_text'])
        self.assertEqual(d02.span_problems('B5', row('B5', 1, affected_spans=['နာရီ', 'မရှိ'])),
                         ['affected_span_not_in_the_target'])


class Families(unittest.TestCase):
    def test_three_senses_two_variants_and_three_actions(self):
        self.assertEqual(d02.family_problems('B3', [row('B3', n) for n in (1, 2, 3)]), [])
        self.assertEqual(d02.family_problems('B3', [row('B3', 1), row('B3', 2)]), ['family_has_2_records_not_3'])
        self.assertEqual(d02.family_problems('B3', [row('B3', n, direction=d) for n, d in ((1, 'zh-my'), (2, 'zh-my'), (3, 'my-zh'))]),
                         ['direction_differs_inside_the_family'])
        self.assertEqual(d02.family_problems('B5', [row('B5', 1, variant_id='A'), row('B5', 1, variant_id='B')]), [])
        self.assertEqual(d02.family_problems('B5', [row('B5', 1, variant_id='A'), row('B5', 1, variant_id='A')]),
                         ['family_is_not_variants_A_and_B'])
        actions = [row('B4', 1, expected_action=a) for a in ('ACCEPT', 'REJECT', 'ABSTAIN')]
        self.assertEqual(d02.family_problems('B4', actions), [])
        self.assertEqual(d02.family_problems('B4', [actions[0], actions[1], actions[1]]),
                         ['family_is_not_one_accept_one_reject_one_abstain'])
        self.assertEqual(d02.family_problems('B2', [row('B2', 1)]), [])
        self.assertEqual(d02.family_problems('B2', [row('B2', 1), row('B2', 2)]), ['family_has_more_than_one_record'])


class States(unittest.TestCase):
    def test_the_states_of_a_row(self):
        self.assertEqual(d02.classify('B2', row('B2', 1)), ('QUALIFIED_CANDIDATE', [], ['digits_on_one_side_only']))
        self.assertEqual(d02.classify('B2', row('B2', 1, self_check='UNCERTAIN'))[0], 'ISOLATED_UNCERTAIN')
        self.assertEqual(d02.classify('B2', row('B2', 1, source='他3点到。', target='သူ နာရီ ၄ ချက်မှာ ရောက်မယ်။'))[0],
                         'ISOLATED_MECHANICAL_REVIEW')
        self.assertEqual(d02.classify('B2', row('B2', 1, target='hello'))[0], 'FAILED')
        self.assertEqual(d02.classify('B4', row('B4', 1)), ('GATING_CASE', [], []))


class Snapshot(unittest.TestCase):
    """The node over a small synthetic folder: identity, the declared counts, the later files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / 'supplement').mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def shards(self):
        family = lambda track: 'R39-W01-%s-F000001' % track      # noqa: E731
        return {'B1': [row('B1', 1), row('B1', 2)], 'B2': [row('B2', 1)],
                'B3': [row('B3', n, family_id=family('B3')) for n in (1, 2, 3)],
                'B4': [row('B4', n, family_id=family('B4'), expected_action=a,
                           **({'target': None} if a != 'ACCEPT' else {}))
                       for n, a in enumerate(('ACCEPT', 'REJECT', 'ABSTAIN'), 1)],
                'B5': [row('B5', n, family_id=family('B5'), variant_id=v) for n, v in ((1, 'A'), (2, 'B'))],
                'B6': [row('B6', 1)]}

    def write_snapshot(self, tracks, name='wave01-snapshot.json'):
        files, progress = {}, {'total_completed_records': 0, 'total_uncertain_records': 0}
        for track, rows in tracks.items():
            path = self.root / 'supplement' / ('%s-part001.jsonl' % track)
            data = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode('utf-8')
            path.write_bytes(data)
            files[track] = {'records': len(rows), 'families': len({r['family_id'] for r in rows}),
                            'uncertain': sum(r['self_check'] == 'UNCERTAIN' for r in rows),
                            'direction_counts': {'zh-my': len(rows)},
                            'files': [{'name': path.name, 'expected_bytes': len(data), 'declared_rows': len(rows),
                                       'declared_sha256': common.sha(data),
                                       'drive_matches': [{'id': 'drive-%s' % track, 'size': len(data)}]}]}
            progress['total_completed_records'] += len(rows)
            progress['total_uncertain_records'] += files[track]['uncertain']
        target = self.root / name
        target.write_text(json.dumps({'checked_at': 'x', 'status': 'MANIFEST_AND_SIZE_CHECKED_NOT_ADMITTED',
                                      'tracks': files, 'progress': progress}), encoding='utf-8')
        return target

    def test_the_node_passes_over_a_sound_folder_and_counts_candidates_and_trainable_apart(self):
        snapshot = self.write_snapshot(self.shards())
        (self.root / 'supplement' / 'B1-part002.jsonl').write_text(json.dumps(row('B1', 9)) + '\n', encoding='utf-8')  # a later file
        original = common.WAVE01
        common.WAVE01, original_results = snapshot, common.RESULTS
        common.RESULTS = self.root / 'results'
        try:
            receipt, digest = d02.run(self.root, 'receipt.json', 'd02', with_drive=False)
        finally:
            common.WAVE01, common.RESULTS = original, original_results
        self.assertEqual(receipt['status'], 'BLOCKED')
        self.assertEqual(receipt['totals']['structural_pairs'], 9)
        self.assertEqual(receipt['identity']['files'], {'VERIFIED': 6})
        self.assertEqual((receipt['totals']['candidates'], receipt['totals']['trainable_pairs'],
                          receipt['totals']['gating_cases']), (12, 0, 3))
        self.assertEqual(len(receipt['later_files_not_in_this_snapshot']), 1)
        self.assertEqual(receipt['row_problems'], {})
        self.assertTrue(all(all(v.values()) for v in [t['declared_agrees'] for t in receipt['tracks'].values()]))
        self.assertEqual(json.loads((self.root / 'results' / 'D02' / 'receipt.json').read_text(encoding='utf-8'))['node'], 'D02')
        self.assertEqual(common.sha256_file(self.root / 'results' / 'D02' / 'receipt.json'), digest)
        self.assertTrue((self.root / 'd02' / 'items-B2.jsonl').exists())

    def test_a_shard_whose_bytes_are_not_the_declared_ones_fails_the_node(self):
        snapshot = self.write_snapshot(self.shards())
        path = self.root / 'supplement' / 'B2-part001.jsonl'
        path.write_bytes(path.read_bytes() + b'\n')      # one more empty line: the bytes differ, the rows do not
        original, original_results = common.WAVE01, common.RESULTS
        common.WAVE01, common.RESULTS = snapshot, self.root / 'results'
        try:
            receipt, _ = d02.run(self.root, 'receipt.json', 'd02', with_drive=False)
        finally:
            common.WAVE01, common.RESULTS = original, original_results
        self.assertEqual(receipt['status'], 'FAILED_TECHNICAL')
        self.assertEqual(receipt['identity']['not_established_or_disagreeing'], ['B2/B2-part001.jsonl'])
        self.assertEqual(receipt['tracks']['B2']['actual']['candidates'], 0)

    def test_a_family_that_lost_a_member_is_reported(self):
        tracks = self.shards()
        tracks['B3'] = tracks['B3'][:2]
        snapshot = self.write_snapshot(tracks)
        common.WAVE01, original_results = snapshot, common.RESULTS
        common.RESULTS = self.root / 'results'
        try:
            receipt, _ = d02.run(self.root, 'receipt.json', 'd02', with_drive=False)
        finally:
            common.WAVE01, common.RESULTS = common.DOCS / 'wave01-snapshot.json', original_results
        self.assertEqual(receipt['status'], 'FAILED_TECHNICAL')
        self.assertEqual(receipt['family_problems'], {'family_has_2_records_not_3': 1})


if __name__ == '__main__':
    unittest.main()
