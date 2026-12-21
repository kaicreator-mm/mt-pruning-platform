"""R39-DENSE-R1: D01 identifies, flattens, patches and classifies (scripts/r39_specialization/d01_recover.py)."""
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
import d01_recover as d01  # noqa: E402

ZH, MY = '他三点到。', 'သူ နာရီ ၃ ချက်မှာ ရောက်မယ်။'


def entry(name, data, rows=None, drive='id-1'):
    return {'name': name, 'expected_bytes': len(data), 'expected_rows': rows, 'sha256': common.sha(data),
            'drive_ids': [drive], 'drive_sizes': [len(data)], 'status': 'SIZE_MATCH'}


def write(directory, name, data):
    path = Path(directory) / name
    path.write_bytes(data if isinstance(data, bytes) else data.encode('utf-8'))
    return path


class Identity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        write(self.dir, 'ft-001-part01.jsonl', '{"a": 1}\n{"a": 2}\n')
        write(self.dir, 'entities-005.jsonl', 'original')
        write(self.dir, 'entities-005-fixed.jsonl', 'fixed')
        write(self.dir, 'aliases-004-part1.jsonl', 'ab')
        write(self.dir, 'aliases-004-part2.jsonl', 'cd')
        self.hashed = d01.hash_directory(self.dir)
        self.drive = {'files': {'ft-001-part01.jsonl': {'id': 'id-1', 'bytes': 20}}, 'by_id': {'id-1': 'ft-001-part01.jsonl'}}

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_file_whose_bytes_are_the_hashed_bytes_is_verified(self):
        row = d01.verify_entry(entry('ft-001-part01.jsonl', '{"a": 1}\n{"a": 2}\n', 2), self.hashed, self.drive)
        self.assertEqual((row['status'], row['rows'], row['bytes_agree'], row['rows_agree']),
                         ('VERIFIED', 2, True, True))
        self.assertTrue(row['inventory_id_names_this_file'])

    def test_a_listing_whose_hash_belongs_to_another_name_of_the_directory(self):
        row = d01.verify_entry(entry('entities-005.jsonl', 'fixed', drive='id-9'), self.hashed, None)
        self.assertEqual(row['status'], 'VERIFIED_UNDER_ANOTHER_NAME')
        self.assertEqual(row['actual_name'], 'entities-005-fixed.jsonl')
        self.assertTrue(row['bytes_agree'])

    def test_a_file_split_into_parts_is_reconstructed_only_when_the_joined_bytes_hash(self):
        row = d01.verify_entry(entry('aliases-004.jsonl', b'abcd'), self.hashed, None)
        self.assertEqual(row['status'], 'RECONSTRUCTED_FROM_SPLIT_PARTS')
        self.assertEqual(row['parts'], ['aliases-004-part1.jsonl', 'aliases-004-part2.jsonl'])
        self.assertEqual(row['bytes'], 4)
        row = d01.verify_entry(entry('aliases-004.jsonl', b'abce'), self.hashed, None)
        self.assertEqual(row['status'], 'MISSING')

    def test_a_file_that_is_there_but_different_is_a_mismatch_and_an_absent_one_is_missing(self):
        row = d01.verify_entry(entry('entities-005-fixed.jsonl', 'another!'), self.hashed, None)
        self.assertEqual(row['status'], 'MISMATCH')
        self.assertEqual(row['actual_sha256'], common.sha(b'fixed'))
        self.assertFalse(row['bytes_agree'])
        self.assertEqual(d01.verify_entry(entry('nothing.jsonl', b'x'), self.hashed, None)['status'], 'MISSING')

    def test_the_drive_id_of_the_listing_must_name_the_file(self):
        drive = {'files': {}, 'by_id': {'id-1': 'some-other-file.jsonl'}}
        row = d01.verify_entry(entry('ft-001-part01.jsonl', '{"a": 1}\n{"a": 2}\n'), self.hashed, drive)
        self.assertEqual(row['status'], 'VERIFIED')
        self.assertIsNone(row['drive_id'])
        self.assertFalse(row['inventory_id_names_this_file'])

    def test_a_row_count_or_size_that_differs_is_recorded_on_a_verified_file(self):
        row = d01.verify_entry(entry('ft-001-part01.jsonl', '{"a": 1}\n{"a": 2}\n', 5), self.hashed, self.drive)
        self.assertEqual(row['status'], 'VERIFIED')
        self.assertFalse(row['rows_agree'])
        wrong = entry('ft-001-part01.jsonl', '{"a": 1}\n{"a": 2}\n')
        wrong['expected_bytes'] = 99
        self.assertFalse(d01.verify_entry(wrong, self.hashed, self.drive)['bytes_agree'])


def reviews():
    return {
        'v2_language': {
            ('FT', 'FT-001-0001'): {'correction_id': 'LANG-CORR-0001', 'review_verdict': 'RECOMMEND_PASS',
                                    'corrected_target_text': 'ပြင်ပြီး', 'recommended_self_check': 'PASS'},
            ('FT', 'FT-001-0002'): {'correction_id': 'LANG-CORR-0002', 'review_verdict': 'KEEP_UNCERTAIN_WITH_VERIFIED_NOTE',
                                    'recommended_self_check': 'UNCERTAIN'},
            ('E2', 'E2-001-0001-EX1'): {'correction_id': 'LANG-CORR-0003', 'corrected_source_text': 'ပြင်ထားသော မြန်မာ',
                                        'source_span': 'မြန်မာ', 'span_verified_in_corrected_text': True},
            ('L', 'L-001-0001'): {'correction_id': 'LANG-CORR-0004', 'corrected_contrast_type': 'compound',
                                  'corrected_changed_factors': ['a', 'b']}},
        'v2_lineage': {'LIN-REL-0001': {'relation_id': 'LIN-REL-0001', 'unified_lineage_group_id': 'ULG-1',
                                        'members': [{'item_id': 'FT-001-0226'}, {'example_id': 'E2-001-0003-EX2'}]}},
        'v2_e3': {},
        'v3_language': {
            ('E2', 'E2-001-0002-EX1'): {'patch_id': 'LANG-PATCH-0001', 'review_verdict': 'REVISED',
                                        'after_object': {'source_text': 'ပြန်လည်ရေးသား', 'target_text': '重写',
                                                         'source_span': 'ပြန်လည်', 'target_span': '重写'}},
            ('E2', 'E2-001-0002-EX2'): {'patch_id': 'LANG-PATCH-0002', 'review_verdict': 'RETAIN_UNCERTAIN', 'after_object': None}},
        'v3_lineage': {'LIN-RES-0001': {'resolution_id': 'LIN-RES-0001', 'final_decision': 'REPLACE_AND_PRESERVE_LINEAGE_HISTORY',
                                         'unified_lineage_group_id': 'ULG-1', 'replacement_target_item_id': 'FT-001-0226',
                                         'final_replacement_object': {'source_text': '替换后的中文。', 'target_text': 'အစားထိုးပြီး။',
                                                                      'semantic_invariants': ['x=1']},
                                         'original_lineage_history': [{'item_id': 'FT-001-0226'}],
                                         'split_isolation_required': True}},
        'v3_canonical': {('E2', 'E2-001-0001-EX1'): {'assigned_canonical_sense_id': 'CANON-1', 'mapping_status': 'EXACT_MATCH'}},
        'v3_e3_patches': {'E3-001-0001-C01': {'patch_id': 'E3-PATCH-0001', 'after_case': {'expected_action': 'ABSTAIN',
                                                                                         'expected_sense_id': 'S2'}}},
        'v3_e3_disposition': {'E3-001-0001-C01': {'disposition_status': 'PATCHED_IN_V3', 'final_expected_action': 'ABSTAIN',
                                                  'final_expected_sense_id': 'S2'}},
        'v31_e3_patches': {'E3-001-0001-C01': {'patch_id': 'E3-V31-PREFIX-PATCH-0001',
                                               'after_case': {'expected_action': 'ACCEPT', 'expected_sense_id': 'S1'}}},
        'v31_controls': [],
    }


def records():
    return {
        'FT': [{'record_id': 'FT-001-0001', 'lineage_group_id': 'LG-1', 'direction': 'zh-my', 'source_text': ZH,
                'target_text': MY, 'self_check': 'UNCERTAIN', 'category': '日常'},
               {'record_id': 'FT-001-0002', 'lineage_group_id': 'LG-2', 'direction': 'my-zh', 'source_text': MY,
                'target_text': ZH, 'self_check': 'UNCERTAIN'},
               {'record_id': 'FT-001-0226', 'lineage_group_id': 'LG-3', 'direction': 'zh-my', 'source_text': '原来。',
                'target_text': 'မူရင်း။', 'self_check': 'PASS'}],
        'E2': [{'record_id': 'E2-001-0001', 'lineage_group_id': 'LG-E2-1', 'direction': 'my-zh', 'self_check': 'PASS',
                'sense_id': 'my.nay', 'examples': [{'example_id': 'E2-001-0001-EX1', 'source_text': 'နေ', 'target_text': '太阳',
                                                    'source_span': 'နေ', 'target_span': '太阳'}]},
               {'record_id': 'E2-001-0002', 'lineage_group_id': 'LG-E2-2', 'direction': 'zh-my', 'self_check': 'PASS',
                'examples': [{'example_id': 'E2-001-0002-EX1', 'source_text': '原来', 'target_text': 'မူရင်း'},
                             {'example_id': 'E2-001-0002-EX2', 'source_text': '太阳', 'target_text': 'နေ'}]},
               {'record_id': 'E2-001-0003', 'lineage_group_id': 'LG-E2-3', 'direction': 'zh-my', 'self_check': 'PASS',
                'examples': [{'example_id': 'E2-001-0003-EX2', 'source_text': '你好', 'target_text': 'မင်္ဂလာပါ'}]}],
        'E3': [{'record_id': 'E3-001-0001', 'lineage_group_id': 'LG-E3-1', 'direction': 'zh-my', 'self_check': 'PASS',
                'cases': [{'case_id': 'E3-001-0001-C01', 'source_text': ZH, 'target_text': MY, 'expected_action': 'ACCEPT',
                           'expected_sense_id': 'S1', 'visibility_phase': 'prefix_sufficient'}]}],
        'L': [{'record_id': 'L-001-0001', 'lineage_group_id': 'LG-L-1', 'direction': 'zh-my', 'self_check': 'PASS',
               'category': 'condition_negation_scope', 'contrast_type': 'single', 'changed_factors': ['c'],
               'variants': [{'variant_id': 'L-001-0001-A', 'source_text': ZH, 'target_text': MY},
                            {'variant_id': 'L-001-0001-B', 'source_text': '他四点到。', 'target_text': MY}]}],
    }


def flattened():
    return {track: d01.flatten(track, rows)[0] for track, rows in records().items()}


class Items(unittest.TestCase):
    def test_every_record_becomes_the_items_a_later_node_addresses(self):
        items = flattened()
        self.assertEqual([len(items[t]) for t in ('FT', 'E2', 'E3', 'L')], [3, 4, 1, 2])
        self.assertEqual(items['E2'][0]['id'], 'E2-001-0001-EX1')
        self.assertEqual((items['E2'][0]['parent'], items['E2'][0]['group']), ('E2-001-0001', 'LG-E2-1'))
        self.assertEqual(items['L'][1]['id'], 'L-001-0001-B')
        self.assertEqual(items['E3'][0]['label']['expected_action'], 'ACCEPT')
        docs, problems = d01.flatten('E1', [{'record_id': 'E1-1', 'lineage_group_id': 'LG', 'text': MY, 'lang': 'my',
                                             'self_check': 'PASS', 'candidate_spans': [{'span': 'နေ'}]}])
        self.assertEqual((len(docs), problems), (1, []))
        self.assertEqual(docs[0]['spans'], [{'span': 'နေ'}])

    def test_a_record_without_the_keys_of_its_track_is_a_problem_not_an_item(self):
        items, problems = d01.flatten('FT', [{'record_id': 'FT-9', 'direction': 'zh-my', 'source_text': 'a', 'target_text': 'b'}])
        self.assertEqual(items, [])
        self.assertEqual(problems, [{'id': 'FT-9', 'problem': 'missing lineage_group_id,self_check'}])
        items, problems = d01.flatten('E2', [{'record_id': 'E2-9', 'lineage_group_id': 'LG', 'direction': 'zh-my',
                                              'self_check': 'PASS', 'examples': [{'example_id': 'X'}]}])
        self.assertEqual((items, problems[0]['problem']), ([], 'a examples misses source_text,target_text'))


class Reviews(unittest.TestCase):
    def setUp(self):
        self.items = flattened()
        for track in ('FT', 'E2', 'E3', 'L'):
            d01.resolve(self.items[track], reviews())

    def by_id(self, track, item_id):
        return next(i for i in self.items[track] if i['id'] == item_id)

    def test_a_review_that_recommends_pass_lifts_the_doubt_and_one_that_keeps_it_does_not(self):
        item = self.by_id('FT', 'FT-001-0001')
        self.assertEqual((item['effective_self_check'], item['target'], item['chain']), ('PASS', 'ပြင်ပြီး', ['LANG-CORR-0001']))
        self.assertEqual(self.by_id('FT', 'FT-001-0002')['effective_self_check'], 'UNCERTAIN')
        self.assertEqual(self.by_id('FT', 'FT-001-0002')['chain'], ['LANG-CORR-0002'])

    def test_the_later_patch_wins_and_records_its_chain(self):
        item = self.by_id('E2', 'E2-001-0001-EX1')
        self.assertEqual((item['source'], item['source_span'], item['canonical_sense']['id']), ('ပြင်ထားသော မြန်မာ', 'မြန်မာ', 'CANON-1'))
        item = self.by_id('E2', 'E2-001-0002-EX1')
        self.assertEqual((item['source'], item['target'], item['chain']), ('ပြန်လည်ရေးသား', '重写', ['LANG-PATCH-0001']))
        self.assertEqual(self.by_id('E2', 'E2-001-0002-EX2')['effective_self_check'], 'UNCERTAIN')

    def test_e3_patches_apply_in_order_v3_then_v3_1(self):
        item = self.by_id('E3', 'E3-001-0001-C01')
        self.assertEqual(item['label']['expected_action'], 'ACCEPT')
        self.assertEqual(item['chain'], ['E3-PATCH-0001', 'E3-V31-PREFIX-PATCH-0001'])
        # the v3.1 patch moved the label away from what the v3 disposition recorded
        self.assertFalse(item['label_agrees_with_disposition'])
        self.assertEqual(item['disposition'], 'PATCHED_IN_V3')

    def test_a_lineage_replacement_keeps_the_id_and_binds_the_unified_group(self):
        item = self.by_id('FT', 'FT-001-0226')
        self.assertEqual((item['source'], item['target'], item['unified_group']), ('替换后的中文。', 'အစားထိုးပြီး။', 'ULG-1'))
        self.assertTrue(item['replaced_by_lineage_resolution'])
        self.assertEqual(self.by_id('E2', 'E2-001-0003-EX2')['unified_group'], 'ULG-1')
        self.assertNotIn('unified_group', self.by_id('FT', 'FT-001-0001'))

    def test_an_l_reclassification_changes_the_type_and_the_factors(self):
        for item in self.items['L']:
            self.assertEqual((item['contrast_type'], item['changed_factors']), ('compound', ['a', 'b']))

    def test_the_review_files_are_loaded_by_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = {('review-v2', 'language-corrections.jsonl'): [{'track': 'FT', 'item_id': 'FT-1', 'correction_id': 'C-1'}],
                    ('review-v3', 'e3-case-patches.jsonl'): [{'case_id': 'E3-1-C1', 'patch_id': 'P-1'}],
                    ('review-v3.1', 'prefix-case-patches.jsonl'): [{'case_id': 'E3-1-C1', 'patch_id': 'P-2'}]}
            for track in d01.REVIEW_TRACKS:
                (Path(tmp) / track).mkdir()
            for track, names in {'review-v2': ('canonical-sense-map.jsonl', 'e3-label-corrections.jsonl', 'lineage-relations.jsonl'),
                                 'review-v3': ('e3-case-disposition.jsonl', 'canonical-sense-refinements.jsonl',
                                               'lineage-resolution.jsonl', 'language-patches.jsonl'),
                                 'review-v3.1': ('prefix-abstain-controls.jsonl',)}.items():
                for name in names:
                    (Path(tmp) / track / name).write_text('', encoding='utf-8')
            for (track, name), content in rows.items():
                (Path(tmp) / track / name).write_text(''.join(json.dumps(r) + '\n' for r in content), encoding='utf-8')
            loaded = d01.load_reviews(Path(tmp))
            self.assertEqual(list(loaded['v2_language']), [('FT', 'FT-1')])
            self.assertEqual(list(loaded['v3_e3_patches']), ['E3-1-C1'])
            self.assertEqual(list(loaded['v31_e3_patches']), ['E3-1-C1'])
            self.assertEqual(loaded['v3_e3_disposition'], {})


class States(unittest.TestCase):
    def item(self, **changes):
        base = {'track': 'FT', 'id': 'F-1', 'direction': 'zh-my', 'source': ZH, 'target': MY, 'effective_self_check': 'PASS'}
        base.update(changes)
        return base

    def test_the_four_states(self):
        self.assertEqual(d01.classify(self.item()), ('QUALIFIED_CANDIDATE', [], ['digits_on_one_side_only']))
        # a Chinese numeral against a Burmese digit is digits on one side only; 3 against 4 is a disagreement
        self.assertEqual(d01.classify(self.item(source='他3点到。', target='သူ နာရီ ၄ ချက်မှာ ရောက်မယ်။'))[0],
                         'ISOLATED_MECHANICAL_REVIEW')
        self.assertEqual(d01.classify(self.item(effective_self_check='UNCERTAIN'))[0], 'ISOLATED_UNCERTAIN')
        self.assertEqual(d01.classify(self.item(target=MY + ' (你好)'))[0], 'ISOLATED_MECHANICAL_REVIEW')
        self.assertEqual(d01.classify(self.item(direction='my-zh'))[0], 'FAILED')     # the sides do not follow the direction
        self.assertEqual(d01.classify(self.item(direction='my-zh', source=MY, target=ZH + ' က'))[0],
                         'ISOLATED_MECHANICAL_REVIEW')                                 # Burmese letters in the Chinese target
        self.assertEqual(d01.classify(self.item(target='hello'))[0], 'FAILED')
        self.assertEqual(d01.classify(self.item(direction='en-my'))[0], 'FAILED')
        self.assertEqual(d01.classify(self.item(target=MY + ' '))[0], 'FAILED')

    def test_an_e3_case_without_a_translation_is_a_gating_case(self):
        case = self.item(track='E3', label={'expected_action': 'ABSTAIN'}, target=None)
        self.assertEqual(d01.classify(case), ('GATING_CASE_WITHOUT_TARGET', [], []))
        case = self.item(track='E3', label={'expected_action': 'ACCEPT'}, target=None)
        self.assertEqual(d01.classify(case), ('GATING_CASE_WITHOUT_TARGET', [], ['accept_without_target']))
        case = self.item(track='E3', label={'expected_action': 'REJECT'})
        self.assertEqual(d01.classify(case)[0], 'QUALIFIED_CANDIDATE')
        # on any other track an empty side is a failed pair
        self.assertEqual(d01.classify(self.item(target=None))[0], 'FAILED')

    def test_e1_documents(self):
        problems, facts = d01.check_doc({'lang': 'my', 'text': MY, 'spans': [{'span': 'နာရီ'}, {'span': '不在'}]})
        self.assertEqual((problems, facts), ([], {'spans': 2, 'spans_in_text': 1, 'zawgyi_marker': 0}))
        problems, facts = d01.check_doc({'lang': 'zh', 'text': '你好', 'spans': []})
        self.assertEqual(problems, ['not_marked_burmese', 'no_myanmar'])

    def test_the_dictionary_holds_the_verified_names_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / 'raw' / 'E4'
            raw.mkdir(parents=True)
            body = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in (
                {'entity_id': 'E1', 'my_name': 'ရန်ကုန်', 'zh_name': '仰光', 'zh_verified': True, 'zh_name_status': 'VERIFIED_OFFICIAL'},
                {'entity_id': 'E2', 'my_name': 'x', 'zh_name': '推测', 'zh_verified': False},
                {'entity_id': 'E1', 'my_name': 'ရန်ကုန်', 'zh_name': '仰光', 'zh_verified': True}))
            (raw / 'entities-002.jsonl').write_text(body, encoding='utf-8')
            ok = {'status': 'VERIFIED'}
            first_ok = {('E4', n): (ok if n == 'entities-002.jsonl' else {'status': 'MISSING'}) for n in d01.ENTITY_FILES}
            rows, facts = d01.dictionary(Path(tmp) / 'raw', first_ok)
            self.assertEqual([r['entity_id'] for r in rows], ['E1', 'E1'])
            self.assertEqual((facts['rows'], facts['unique_entity_ids'], facts['duplicate_entity_ids']), (2, 1, ['E1']))
            self.assertEqual(facts['per_file']['entities-002.jsonl'], 2)
            self.assertEqual(facts['per_file']['entities-001-revised.jsonl'], 'NOT_VERIFIED:MISSING')

    def test_the_manifest_is_read_against_the_inventory_and_the_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = '{"a": 1}\n'
            write(tmp, 'ft-001-part01.jsonl', data)
            hashed = d01.hash_directory(tmp)
            files = {'ft-001-part01.jsonl': {'status': 'VERIFIED', 'sha256': common.sha(data), 'rows': 1}}
            manifest = {'actual_records': 1, 'files': [{'name': 'ft-001-part01.jsonl', 'rows': 1, 'sha256': common.sha(data)}],
                        'direction_counts': {'zh-my': 1}, 'uncertain_count': 0}
            write(tmp, 'ft-001-manifest.json', json.dumps(manifest))
            hashed = d01.hash_directory(tmp)
            batch = {'manifest': 'ft-001-manifest.json', 'manifest_id': 'm', 'records': 1, 'direction_counts': {'zh-my': 1},
                     'uncertain_count': 0}
            row = d01.manifest_check(batch, hashed, files)
            self.assertEqual((row['status'], row['files_agreeing'], row['records_agree'], row['direction_counts_agree']),
                             ('READ', 1, True, True))
            self.assertEqual(d01.manifest_check({'manifest': 'absent.json'}, hashed, files)['status'], 'MISSING')
            # FT-006 names its shards parts, with filename and record_count
            manifest = {'total_records': 1, 'direction_counts': {'zh-my': 1}, 'uncertain_count': 0,
                        'parts': [{'filename': 'ft-006-part01.jsonl', 'record_count': 1, 'sha256': common.sha(data)}]}
            write(tmp, 'ft-006-manifest.json', json.dumps(manifest))
            hashed = d01.hash_directory(tmp)
            files = {'ft-006-part01.jsonl': {'status': 'VERIFIED', 'sha256': common.sha(data), 'rows': 1}}
            row = d01.manifest_check({'manifest': 'ft-006-manifest.json', 'records': 1}, hashed, files)
            self.assertEqual((row['files_agreeing'], row['records_agree']), (1, True))


if __name__ == '__main__':
    unittest.main()
