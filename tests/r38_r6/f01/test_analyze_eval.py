"""The mechanical part of the final comparison on toy rows and outputs: groups, scores,
paired deltas, the unknown decisiveness of the native system, and the identity checks."""
import hashlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/f01', 'scripts/r38_r6/a02', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import analyze_eval


def row(direction, number, role='fresh', corpus='OmniL2L', start=50, reference=None):
    reference = reference if reference is not None else (
        'In 2019 Texas reported %d cases.' % number if direction == 'my-zh'
        else 'day \u1041\u1042 no. %d' % number)  # Myanmar digits in a Burmese-style reference
    return {'group': '%s:%d' % (corpus, number), 'role': role, 'corpus': corpus, 'direction': direction,
            'start': start, 'reference': reference, 'reference_sha256': 'ref%d' % number,
            'reference_tokens': 10, 'token_record_sha256': 'tok%d' % number, 'generation_cap': 64}


def record(reference, ids, chrfpp, digits=0, eos=True, margins=True, text=None):
    return {'text': text or '',
            'text_sha256': hashlib.sha256(((text or '') + repr(ids)).encode()).hexdigest(),
            'reference_sha256': reference['reference_sha256'],
            'chrfpp': chrfpp, 'digit_diff': digits, 'tokens': len(ids), 'eos': eos, 'capped': not eos,
            'min_top2_margin': (0.5 if margins else None), 'ids': list(ids),
            'top2_margins': ([0.5] * len(ids) if margins else None), 'seconds': len(ids) / 10.0}


def outputs(rows, base_ids, chrfpp, *, margins=True, digits=0, eos=True, text=None):
    return [record(row, base_ids, chrfpp, digits=digits, eos=eos, margins=margins,
                   text=(text(row) if text else None)) for row in rows]


def long_rows():
    rows = []
    for number in range(30):
        rows.append(row('my-zh', number, start=50 + number))
    for number in range(30, 60):
        rows.append(row('zh-my', number, role='retention' if number % 2 else 'fresh',
                        corpus='TICO19' if number % 3 else 'OmniL2L', start=40 + number))
    return rows


class Parts(unittest.TestCase):
    def test_difference(self):
        first = {'ids': [1, 2, 3], 'top2_margins': [0.9, 0.8, 0.7]}
        self.assertIsNone(analyze_eval.difference(first, dict(first)))
        self.assertEqual(analyze_eval.difference(first, {'ids': [1, 2], 'top2_margins': [0.9, 0.8]})['step'], 2)
        far = analyze_eval.difference(first, {'ids': [1, 4, 3], 'top2_margins': [0.9, 0.6, 0.7]})
        self.assertEqual((far['step'], far['decision_margin'], far['robust']), (1, 0.6, True))
        tie = analyze_eval.difference(first, {'ids': [1, 4, 3], 'top2_margins': [0.9, 0.2, 0.7]})
        self.assertEqual((tie['decision_margin'], tie['robust']), (0.2, False))
        native = analyze_eval.difference(first, {'ids': [1, 4, 3], 'top2_margins': None})
        self.assertEqual((native['step'], native['decision_margin'], native['robust']), (1, None, None))

    def test_score_counts_fidelity_where_the_reference_asks_for_it(self):
        rows = [row('my-zh', 1, reference='Texas reported 12 cases in 2019.'),
                row('my-zh', 2, reference='A quiet day.'), row('zh-my', 3, reference='day \u1041\u1042')]
        records = {0: record(rows[0], [1, 2], 30.0, digits=1, text='Texas reported 13 cases in 2019.'),
                   1: record(rows[1], [1, 2], 40.0, eos=False, text=rows[1]['reference']),
                   2: record(rows[2], [1, 2, 3], 50.0)}
        wanted = {i: analyze_eval.facts(r) for i, r in enumerate(rows)}
        self.assertEqual(wanted, {0: {'numbers': True, 'latin': ['cases', 'in', 'reported', 'texas']},
                                  1: {'numbers': False, 'latin': ['day', 'quiet']},
                                  2: {'numbers': True, 'latin': []}})   # Myanmar digits count as digits
        score = analyze_eval.score(records, wanted)
        self.assertEqual((score['rows'], score['eos'], score['capped'], score['complete']), (3, 2, 1, 2))
        self.assertEqual((score['rows_with_numbers'], score['number_errors']), (2, 1))
        self.assertEqual((score['entity_rows'], score['entity_errors']), (2, 0))
        self.assertAlmostEqual(score['chrfpp_mean'], 40.0)
        self.assertAlmostEqual(score['tokens_per_second'], 10.0)
        records[0]['text'] = 'Texas reported 13 cases.'
        self.assertEqual(analyze_eval.score(records, wanted)['entity_errors'], 1)
        self.assertIsNone(analyze_eval.score([], {}))

    def test_paired_reads_only_complete_pairs_and_knows_when_it_cannot_be_decisive(self):
        reference = row('my-zh', 1)
        before = {0: record(reference, [1, 2, 3], 30.0), 1: record(reference, [1, 2, 3], 30.0),
                  2: record(reference, [1, 2, 3], 30.0, digits=1)}
        after = {0: record(reference, [1, 5, 3], 40.0), 1: record(reference, [1, 5, 3], 20.0, eos=False),
                 2: record(reference, [1, 2, 3], 30.0)}
        wanted = {i: {'numbers': True, 'latin': []} for i in range(3)}
        pair = analyze_eval.paired(before, after, wanted)
        self.assertEqual((pair['pairs'], pair['complete_pairs'], pair['same_output']), (3, 2, 1))
        self.assertAlmostEqual(pair['mean_paired_delta'], 5.0)
        self.assertEqual((pair['improved'], pair['worsened'], pair['unchanged']), (1, 0, 1))
        self.assertEqual(pair['decisive'], {'improvements': 1, 'losses': 0})
        self.assertEqual((pair['number_errors_fixed'], pair['number_errors_added']), (1, 0))
        native_before = dict(before)
        native_before[0] = record(reference, [1, 2, 3], 30.0, margins=False)
        self.assertIsNone(analyze_eval.paired(native_before, after, wanted)['decisive'])
        self.assertIsNone(analyze_eval.paired({}, after, wanted))


class Derive(unittest.TestCase):
    def setUp(self):
        self.rows = long_rows()
        self.outputs = {
            'K128': outputs(self.rows, [9, 9], 10.0, margins=False),
            'K64': outputs(self.rows, [1, 2, 3], 20.0),
            'R5': outputs(self.rows, [1, 2, 4], 22.0, text=lambda r: r['reference']),
            'R6': outputs(self.rows, [1, 2, 4], 22.0, text=lambda r: r['reference'])}

    def test_groups_scores_and_pairs(self):
        result = analyze_eval.derive(self.rows, self.outputs)
        self.assertEqual(len(result['long_groups']), 24)
        self.assertEqual(result['scores']['R5']['all:my-zh']['rows'], 30)
        self.assertEqual(result['scores']['R5']['long:zh-my']['rows'], 12)
        self.assertEqual(result['scores']['R5']['retention:zh-my:TICO19']['rows'], 10)
        self.assertEqual(result['scores']['R5']['fresh:zh-my:OmniL2L']['rows'], 5)
        self.assertAlmostEqual(result['paired']['R5-vs-K64']['all:my-zh']['mean_paired_delta'], 2.0)
        self.assertIsNone(result['paired']['K128-vs-R5']['all:my-zh']['decisive'])
        # A difference from the native system is neither robust nor tie-level: it is unknown.
        self.assertEqual(result['paired']['K128-vs-R5']['all:my-zh']['tie_level_differences'], 0)
        self.assertEqual(result['paired']['K128-vs-R5']['all:my-zh']['robust_differences'], 0)
        self.assertEqual(result['paired']['R5-vs-K64']['all:my-zh']['robust_differences'], 30)
        self.assertEqual(result['paired']['R6-vs-R5']['all:zh-my']['same_output'], 30)
        self.assertEqual(sorted(result['paired']), ['K128-vs-K64', 'K128-vs-R5', 'K128-vs-R6', 'R5-vs-K64',
                                                    'R6-vs-K64', 'R6-vs-R5'])
        self.assertEqual(len(result['rows']), 60)
        self.assertEqual(result['row_count'], 60)
        self.assertIsInstance(result['rows'], list)
        self.assertIsNone(result['rows'][30]['systems']['R5']['entity_ok'])  # zh-my: not defined
        self.assertEqual(result['rows'][0]['systems']['R5']['entity_ok'], True)
        self.assertEqual(result['rows'][0]['systems']['K64']['entity_ok'], False)
        self.assertNotIn('reference', result['rows'][0]['systems']['R5'])

    def test_another_reference_or_length_is_refused(self):
        changed = [dict(r) for r in self.outputs['R5']]
        changed[0]['reference_sha256'] = 'another'
        with self.assertRaisesRegex(ValueError, 'another reference'):
            analyze_eval.derive(self.rows, dict(self.outputs, R5=changed))
        with self.assertRaisesRegex(ValueError, 'another number of outputs'):
            analyze_eval.derive(self.rows, dict(self.outputs, R5=changed[:-1]))

    def test_the_records_in_their_common_shape(self):
        native = analyze_eval.native_record({
            'text': 'a', 'hypothesis_sha256': 'h', 'reference_sha256': 'r', 'chrfpp': 1.5,
            'digit_multiset_diff': 2, 'generated_tokens': 3, 'finish': 'length', 'tokens': [1, 2, 3],
            'predicted_ms': 500.0})
        self.assertEqual((native['system'], native['eos'], native['capped'], native['seconds'],
                          native['top2_margins'], native['text_sha256']),
                         ('K128', False, True, 0.5, None, 'h'))
        student = analyze_eval.student_record({
            'hypothesis': 'a', 'hypothesis_sha256': 'h', 'reference_sha256': 'r', 'chrfpp': 1.5,
            'digit_multiset_diff': 2, 'generated_tokens': 3, 'eos': True, 'capped': False,
            'min_top2_margin': 0.25, 'generated_ids': [1, 2, 3], 'top2_margins': [0.3, 0.25, 0.9],
            'elapsed_seconds': 1.5}, 'R5')
        self.assertEqual((student['system'], student['min_top2_margin'], student['seconds'],
                          student['text_sha256'], student['ids']), ('R5', 0.25, 1.5, 'h', [1, 2, 3]))


if __name__ == '__main__':
    unittest.main()
