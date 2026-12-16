"""The R6.1 semantic binder on toy rows: identity, rates and the recovery requirement."""
import copy
import hashlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r6_1', 'scripts/r38_r6/f01', 'scripts/r38_r6/b01',
           'scripts/r38_r5/b01', 'scripts/r38_r4/l02', 'tests/r38_r6_1'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import analyze_memory
import bind_memory_review
import test_analyze_memory as toy


def result_of():
    rows = [toy.row(0), toy.row(1, 'my-zh')]
    outputs = toy.outputs(('N0', 'N1', 'N2', 'N3', 'N4'), (10, 11, 12, 13, 14))
    for arm in ('N3', 'N4'):
        outputs[arm][1] = outputs['N0'][1]
    for records in outputs.values():
        for record in records:
            record['hypothesis_sha256'] = hashlib.sha256(repr(record['generated_ids']).encode()).hexdigest()
    decisions = {}
    for arm in outputs:
        decisions[arm] = {row['token_record_sha256']: {
            'enabled': arm != 'N0' and (arm not in ('N3', 'N4') or row['direction'] == 'zh-my'),
            'reason': 'test'} for row in rows}
    result = analyze_memory.derive(rows, outputs, 'n02', decisions)
    result.update(scope='toy', generation_batch='gen', experiment='n02')
    return result


def judgments_of(result):
    rows = []
    for row in result['rows']:
        systems = {}
        for arm in result['scores']:
            systems[arm] = {'class': 'correct', 'facts': 'kept', 'note': arm + ' note'}
            if row['direction'] == 'zh-my':
                systems[arm]['fluency'] = 'natural'
        if row['direction'] == 'zh-my':
            systems['N0']['class'] = 'major'
        else:
            systems['N4'] = {'same_as': 'N0'}
        rows.append({'key': row['token_record_sha256'][:12], 'systems': systems})
    return {'reviewer': 'toy', 'limitations': 'toy', 'rows': rows}


class Binder(unittest.TestCase):
    def test_binding_and_research_candidate_require_real_recovery(self):
        result = result_of()
        review = bind_memory_review.derive(result, judgments_of(result))
        self.assertEqual(review['summary']['N0']['all:zh-my']['major'], 1)
        comparison = review['comparisons']['N4-vs-N0']['all:zh-my']
        self.assertEqual((comparison['recovered_errors'], comparison['new_major_errors']), (1, 0))
        self.assertTrue(result['screening_eligibility']['N4']['mechanical_expansion_eligible'])
        self.assertTrue(review['selection']['N4']['research_candidate'])
        self.assertFalse(review['selection']['N4']['adopted'])
        # A positive metric without semantic recovery is not a research candidate.
        changed = judgments_of(result)
        for row in changed['rows']:
            for arm in row['systems']:
                if 'same_as' not in row['systems'][arm]:
                    row['systems'][arm]['class'] = 'correct'
        review = bind_memory_review.derive(result, changed)
        self.assertFalse(review['selection']['N4']['research_candidate'])

    def test_same_as_requires_the_same_text_hash(self):
        result = result_of()
        judgments = judgments_of(result)
        judgments['rows'][1]['systems']['N4'] = {'same_as': 'N2'}
        with self.assertRaisesRegex(ValueError, 'not the text'):
            bind_memory_review.bind(result, judgments)

    def test_missing_marks_and_wrong_fluency_are_refused(self):
        result = result_of()
        judgments = judgments_of(result)
        del judgments['rows'][0]['systems']['N0']['fluency']
        with self.assertRaisesRegex(ValueError, 'fluency'):
            bind_memory_review.bind(result, judgments)
        judgments = judgments_of(result)
        judgments['rows'][1]['systems']['N1']['fluency'] = 'natural'
        with self.assertRaisesRegex(ValueError, 'Chinese output'):
            bind_memory_review.bind(result, judgments)
        judgments = judgments_of(result)
        judgments['rows'].pop()
        with self.assertRaisesRegex(ValueError, 'exactly'):
            bind_memory_review.bind(result, judgments)


if __name__ == '__main__':
    unittest.main()
