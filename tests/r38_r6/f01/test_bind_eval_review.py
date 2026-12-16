"""The binder of the final comparison's semantic review: it accepts only a review that lines
up with the redacted rows and derives the rates and the class comparisons."""
import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/f01', 'scripts/r38_r6/a02', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02', 'tests/r38_r6/f01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import analyze_eval
import bind_eval_review
import review_sheet
import test_analyze_eval as toy


def result_of():
    rows = toy.long_rows()
    outputs = {
        'K128': toy.outputs(rows, [9, 9], 10.0, margins=False),
        'K64': toy.outputs(rows, [1, 2, 3], 20.0),
        'R5': toy.outputs(rows, [1, 2, 4], 22.0, text=lambda r: r['reference']),
        'R6': toy.outputs(rows, [1, 2, 4], 22.0, text=lambda r: r['reference'])}
    result = analyze_eval.derive(rows, outputs)
    result.update(scope='SCOPE', panel_sha256='p' * 64, contract_sha256='c' * 64)
    return result


def judgments_of(result, *, change=None):
    rows = []
    for row in result['rows']:
        marks = {'K128': {'class': 'correct', 'facts': 'kept', 'note': 'K128 note'},
                 'K64': {'class': 'minor', 'facts': 'kept', 'note': 'K64 note'},
                 'R5': {'class': 'correct', 'facts': 'kept', 'note': 'R5 note'},
                 'R6': {'same_as': 'R5'}}
        if row['direction'] == 'zh-my':
            for system in ('K128', 'K64', 'R5'):
                marks[system]['fluency'] = 'natural'
        if change:
            change(row, marks)
        rows.append({'key': row['token_record_sha256'][:12], 'systems': marks})
    return {'reviewer': 'toy', 'limitations': 'toy', 'rows': rows}


class Bind(unittest.TestCase):
    def setUp(self):
        self.result = result_of()

    def test_a_complete_review_binds_and_derives_its_rates(self):
        review = bind_eval_review.derive(self.result, judgments_of(self.result))
        self.assertEqual(review['status'], 'F01_BOUND_SEMANTIC_REVIEW')
        self.assertEqual(len(review['rows']), 60)
        all_my_zh = review['summary']['R5']['all:my-zh']
        self.assertEqual((all_my_zh['rows'], all_my_zh['correct'], all_my_zh['semantic_accuracy']), (30, 30, 1.0))
        self.assertIsNone(all_my_zh['burmese_naturalness'])
        k64 = review['summary']['K64']['all:zh-my']
        self.assertEqual((k64['minor'], k64['severe_error_rate'], k64['natural'], k64['burmese_naturalness']),
                         (30, 0.0, 30, 1.0))
        self.assertEqual(review['summary']['R6']['long:zh-my']['rows'], 12)
        against = review['class_comparisons']['all:my-zh']['R5 against K64']
        self.assertEqual((against['rows'], against['better_class'], against['same_class']), (30, 30, 0))
        self.assertNotIn('text', review['rows'][0]['systems']['R5'])
        self.assertEqual(review['rows'][0]['systems']['R6']['same_as'], 'R5')
        self.assertEqual(review['rows'][0]['systems']['R6']['class'], 'correct')
        self.assertEqual(review['disagreements_with_mechanical_facts'], [])

    def test_a_disagreement_with_the_digits_is_listed_not_hidden(self):
        result = copy.deepcopy(self.result)
        result['rows'][3]['systems']['K64']['digit_diff'] = 2

        def change(row, marks):
            if row['token_record_sha256'][:12] == result['rows'][3]['token_record_sha256'][:12]:
                marks['K64']['class'] = 'correct'
        review = bind_eval_review.derive(result, judgments_of(result, change=change))
        self.assertEqual([d['index'] for d in review['disagreements_with_mechanical_facts']], [3])

    def test_a_review_that_does_not_line_up_is_refused(self):
        good = judgments_of(self.result)
        broken = copy.deepcopy(good)
        broken['rows'].pop()
        with self.assertRaisesRegex(ValueError, 'exactly once'):
            bind_eval_review.bind(self.result, broken)
        broken = copy.deepcopy(good)
        broken['rows'][1]['key'] = broken['rows'][0]['key']
        with self.assertRaisesRegex(ValueError, 'twice'):
            bind_eval_review.bind(self.result, broken)
        broken = copy.deepcopy(good)
        del broken['rows'][2]['systems']['K128']
        with self.assertRaisesRegex(ValueError, 'every system'):
            bind_eval_review.bind(self.result, broken)
        broken = copy.deepcopy(good)
        broken['rows'][4]['systems']['K64']['same_as'] = 'K128'   # another text
        with self.assertRaisesRegex(ValueError, 'not the text'):
            bind_eval_review.bind(self.result, broken)
        broken = copy.deepcopy(good)
        broken['rows'][4]['systems']['K64']['same_as'] = 'R6'    # R6 is itself a same_as
        with self.assertRaisesRegex(ValueError, 'not judged itself'):
            bind_eval_review.bind(self.result, broken)
        broken = copy.deepcopy(good)
        del broken['rows'][30]['systems']['K64']['fluency']
        with self.assertRaisesRegex(ValueError, 'no fluency mark'):
            bind_eval_review.bind(self.result, broken)
        broken = copy.deepcopy(good)
        broken['rows'][0]['systems']['K64']['fluency'] = 'natural'
        with self.assertRaisesRegex(ValueError, 'Chinese output'):
            bind_eval_review.bind(self.result, broken)
        broken = copy.deepcopy(good)
        broken['rows'][0]['systems']['K64']['class'] = 'fine'
        with self.assertRaisesRegex(ValueError, 'no class'):
            bind_eval_review.bind(self.result, broken)
        broken = copy.deepcopy(good)
        broken['rows'][0]['systems']['K64']['note'] = ' '
        with self.assertRaisesRegex(ValueError, 'no note'):
            bind_eval_review.bind(self.result, broken)


class Sheet(unittest.TestCase):
    def test_the_header_has_matching_fields(self):
        result = result_of()
        header = review_sheet.header(0, result['rows'][0])
        self.assertEqual(header, '[00] fresh OmniL2L  my-zh  prompt 50 tokens  key tok0')

    def test_the_sheet_line_carries_the_key_of_the_output(self):
        result = result_of()
        line = review_sheet.line(result['rows'][0], 'K64')
        self.assertIn('20.000', line)
        self.assertIn('3 tokens eos', line)
        self.assertIn('digits 0', line)
        self.assertIn('min margin 0.500', line)
        self.assertTrue(line.endswith(result['rows'][0]['systems']['K64']['text_sha256'][:8]))
        native = review_sheet.line(result['rows'][0], 'K128')
        self.assertNotIn('margin', native)  # the native run has no per-step margins
        self.assertTrue(native.endswith(result['rows'][0]['systems']['K128']['text_sha256'][:8]))


if __name__ == '__main__':
    unittest.main()
