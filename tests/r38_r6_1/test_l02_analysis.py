"""Torch-free tests for the L02 mechanical and semantic adoption gates."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r6_1', 'scripts/r38_r5/b01'):
    sys.path.insert(0, str(ROOT / _p))

import bind_l02_review
import l02_analyze


def row(direction, number):
    return {'group': 'g%d' % number, 'panel': 'dev-c', 'direction': direction,
            'semantic_family': 'test', 'family': 'test', 'token_record_sha256': 't%d' % number,
            'reference_sha256': 'r%d' % number, 'source_span': (0, 1),
            'diagnosis': {'category': 'test'}}


def record(ids, score):
    return {'generated_ids': ids, 'top2_margins': [0.5] * len(ids), 'prompt_tokens': 3,
            'chrfpp': score, 'generated_tokens': len(ids), 'elapsed_seconds': 1.0,
            'eos': True, 'capped': False, 'digit_multiset_diff': 0,
            'generated_ids_sha256': 'ids%d' % score, 'hypothesis_sha256': 'text%d' % score,
            'min_top2_margin': 0.5}


def outputs(score=14):
    rows = [row('my-zh', 0), row('my-zh', 1), row('zh-my', 2), row('zh-my', 3)]
    return {'r5': [record([1, 2], 10) for _ in rows],
            'direct': [record([1, 3], 12) for _ in rows],
            'recurrent': [record([1, 4], score) for _ in rows]}


def judgments(result, introduced=False):
    rows = []
    for index, row in enumerate(result['rows']):
        systems = {}
        for arm in ('r5', 'direct', 'recurrent'):
            klass = 'minor' if index == 0 and arm != 'recurrent' else 'correct'
            if introduced and index == 1 and arm == 'recurrent':
                klass = 'major'
            systems[arm] = {'class': klass, 'facts': 'kept', 'note': arm + ' reviewed',
                            'fluency': 'natural' if row['direction'] == 'zh-my' else None}
        rows.append({'key': row['token_record_sha256'][:12], 'systems': systems})
    return {'reviewer': 'test', 'limitations': 'test', 'rows': rows}


class AnalysisTests(unittest.TestCase):
    def test_prompt_tokens_can_be_backfilled_from_row_ids(self):
        source = row('my-zh', 0)
        source['ids'] = [7, 8, 9]
        normalized = l02_analyze.normalize_record(source, {})
        self.assertEqual(normalized['prompt_tokens'], 3)

    def test_recurrent_must_beat_direct_and_r5_decisively(self):
        rows = [row('my-zh', 0), row('my-zh', 1), row('zh-my', 2), row('zh-my', 3)]
        result = l02_analyze.derive(rows, outputs())
        self.assertTrue(result['mechanical_gate']['eligible'])
        self.assertEqual(result['row_count'], 4)
        self.assertIsInstance(result['rows'], list)
        losing = l02_analyze.derive(rows, outputs(score=11))
        self.assertFalse(losing['mechanical_gate']['eligible'])

    def test_semantic_recovery_and_no_new_error_are_required(self):
        rows = [row('my-zh', 0), row('my-zh', 1), row('zh-my', 2), row('zh-my', 3)]
        result = l02_analyze.derive(rows, outputs())
        result.update(scope='test', generation_batch='batch')
        review = bind_l02_review.derive(result, judgments(result))
        self.assertTrue(review['selection']['adopted'])
        introduced = bind_l02_review.derive(result, judgments(result, introduced=True))
        self.assertFalse(introduced['selection']['adopted'])
        all_same = judgments(result)
        for entry in all_same['rows']:
            for mark in entry['systems'].values():
                mark['class'] = 'correct'
        unchanged = bind_l02_review.derive(result, all_same)
        self.assertFalse(unchanged['selection']['adopted'])


if __name__ == '__main__':
    unittest.main()
