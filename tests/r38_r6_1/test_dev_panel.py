"""Development diagnosis and panel rules on ASCII-only toy rows (no torch)."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r6_1', 'scripts/r38_r6/f01', 'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import dev_panel


def row(panel, number, direction='my-zh', family='reviewed'):
    ids = [10, 11, 12, 13, 14]
    return {'panel': panel, 'group': '%s:%d' % (panel, number), 'direction': direction,
            'semantic_family': family, 'ids': ids, 'start': len(ids), 'source_span': (1, 3),
            'reference': 'ref', 'reference_tokens': 2, 'generation_cap': 64,
            'token_record_sha256': __import__('hashlib').sha256(dev_panel.canon(ids)).hexdigest(),
            'source_sha256': '%064x' % (number + 1), 'reference_sha256': 'r',
            'prompt_token_sha256': 'p', 'train_allowed': False, 'screen': panel == 'dev-k'}


class SpanAndDiagnosis(unittest.TestCase):
    def test_source_span_uses_offsets_and_excludes_the_wrapper(self):
        rendered = 'system [source text] suffix'
        source = 'source text'
        offsets = [(0, 6), (7, 8), (8, 9), (9, 14), (14, 15), (15, 20), (21, 27)]
        self.assertEqual(dev_panel.locate_span(rendered, source, offsets), (2, 6))
        with self.assertRaises(ValueError):
            dev_panel.locate_span(rendered, source + source, offsets)
        with self.assertRaises(ValueError):
            dev_panel.locate_span('no source here', source, offsets)

    def test_knowledge_and_computation_labels_are_not_recovery_claims(self):
        reviewed = {'error_type': 'wrong_body_part', 'class_base': 'major', 'class_b01': 'major',
                    'class_teacher': 'correct'}
        diagnosis = dev_panel.development_diagnosis('dev-k', {}, reviewed)
        self.assertEqual((diagnosis['kind'], diagnosis['category']), ('knowledge_gap', 'anatomical_terms'))
        self.assertIn('K128_correct_K64_wrong', diagnosis['evidence'])
        self.assertIn('unrecovered_by_the_R5_candidate', diagnosis['evidence'])
        self.assertEqual(diagnosis['loop_or_state_recovery'], 'NOT_ESTABLISHED')
        contrast = dev_panel.development_diagnosis('dev-c', {'semantic_family': 'negation'})
        self.assertEqual((contrast['kind'], contrast['category']), ('computation_gap', 'negation'))
        self.assertTrue(contrast['hypothesis_only'])
        retention = dev_panel.development_diagnosis('dev-r', {})
        self.assertEqual(retention['kind'], 'retention')


class Cases(unittest.TestCase):
    def test_literal_cases_are_deduplicated_with_all_provenance(self):
        cases = [
            {'direction': 'zh-my', 'semantic_family': 'unit', 'source': 'a', 'reference': 'b',
             'provenance': {'index': 0}},
            {'direction': 'zh-my', 'semantic_family': 'unit', 'source': 'a', 'reference': 'b',
             'provenance': {'index': 1}},
            {'direction': 'my-zh', 'semantic_family': 'time', 'source': 'c', 'reference': 'd',
             'provenance': {'index': 2}},
        ]
        unique = dev_panel.deduplicate(cases)
        self.assertEqual(len(unique), 2)
        merged = [row for row in unique if row['direction'] == 'zh-my'][0]
        self.assertEqual(len(merged['provenance']), 2)
        self.assertEqual(unique[0]['direction'], 'my-zh')

    def test_screening_is_deterministic_and_family_balanced(self):
        rows = [row('dev-k', i, 'my-zh' if i < 8 else 'zh-my') for i in range(16)]
        families = ('time', 'unit', 'negation', 'scope')
        for i in range(40):
            direction = 'my-zh' if i < 12 else 'zh-my'
            rows.append(row('dev-c', i, direction, families[i % 4]))
        rows += [row('dev-r', i, 'my-zh' if i < 8 else 'zh-my') for i in range(16)]
        screened = dev_panel.screening_rows(copy.deepcopy(rows))
        self.assertEqual(sum(r['screen'] for r in screened), 32)
        self.assertEqual(sum(r['screen'] and r['panel'] == 'dev-k' for r in screened), 16)
        self.assertEqual(sum(r['screen'] and r['panel'] == 'dev-r' for r in screened), 0)
        contrast = [r for r in screened if r['screen'] and r['panel'] == 'dev-c']
        self.assertEqual(len(contrast), 16)
        self.assertEqual(sum(r['direction'] == 'my-zh' for r in contrast), 8)
        self.assertLessEqual(max(__import__('collections').Counter(r['semantic_family'] for r in contrast).values()), 6)
        self.assertEqual([r['group'] for r in screened], [r['group'] for r in rows])
        summary = dev_panel.validate(screened)
        self.assertEqual(summary['screen_rows'], 32)
        self.assertEqual(summary['training_rows'], 0)

    def test_validate_reuses_only_expected_roles_and_checks_identity(self):
        rows = [row('dev-k', i, 'my-zh' if i < 8 else 'zh-my') for i in range(16)]
        rows += [row('dev-c', 0), row('dev-r', 0)]
        rows += [row('dev-r', i + 1, 'my-zh' if i < 7 else 'zh-my') for i in range(15)]
        rows[16]['group'] = rows[0]['group']
        with self.assertRaisesRegex(ValueError, 'twice'):
            dev_panel.validate(rows)
        rows[16]['group'] = 'dev-c:unique'
        rows[16]['train_allowed'] = True
        with self.assertRaisesRegex(ValueError, 'trainable'):
            dev_panel.validate(rows)
        rows[16]['train_allowed'] = False
        rows[16]['token_record_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'identity'):
            dev_panel.validate(rows)


if __name__ == '__main__':
    unittest.main()
