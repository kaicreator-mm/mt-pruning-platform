import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/r38_r6/a01'))

import bind_review

# (BASE class, B01 class, teacher class) per row: fixed, regression, persisting, kept, ...
CASES = [('major', 'correct', 'correct'), ('correct', 'major', 'correct'), ('major', 'major', 'major'),
         ('correct', 'correct', 'correct'), ('minor', 'minor', 'correct'), ('correct', 'correct', 'major'),
         ('major', 'minor', 'major'), ('minor', 'major', 'minor')]


def judgment(classes):
    base, b01, teacher = classes
    row = {'source': 'a gloss of the source sentence'}
    for arm, cls in zip(('BASE', 'B01', 'teacher'), classes):
        row['class_' + arm.lower()] = cls
        row[arm.lower()] = 'judgement text'
    if base != 'correct' or b01 != 'correct':
        row['error_type'] = 'some_error_type'
    return row


def fixture():
    rows = [{'index': i, 'direction': 'my-zh', 'token_record_sha256': 'r%d' % i,
             'reference_sha256': 'f' * 64, 'same_output': False, 'first_difference': None,
             'base_chrfpp': 10.0, 'b01_chrfpp': 11.0} for i in range(8)]
    teacher = [{'token_record_sha256': 'r%d' % i,
                'teacher': {'chrfpp': 20.0 + i, 'tokens': 9, 'finish': 'eos'},
                'same_text_teacher_base': False, 'same_text_teacher_b01': False} for i in range(8)]
    return rows, {r['token_record_sha256']: r for r in teacher}


class BindReviewTests(unittest.TestCase):
    def test_taxonomy_and_counts(self):
        rows, teacher = fixture()
        records, summary = bind_review.bind('my-zh', [judgment(c) for c in CASES], rows, teacher)
        self.assertEqual(summary['base'], {'correct': 3, 'minor': 2, 'major': 3})
        self.assertEqual(summary['b01'], {'correct': 3, 'minor': 2, 'major': 3})
        self.assertEqual(summary['teacher'], {'correct': 4, 'minor': 1, 'major': 3})
        self.assertEqual(summary['taxonomy'], {'both_right': 2, 'pruning_loss': 2, 'teacher_gap': 3,
                                               'specialization_gain_vs_teacher': 1})
        self.assertEqual(summary['b01_vs_base'], {'kept': 2, 'regression': 2, 'fixed': 1,
                                                  'softened': 1, 'persisting': 2})
        self.assertEqual(summary['new_errors_vs_base'], {'major': 2, 'minor': 0})
        self.assertFalse(summary['no_new_error'])
        self.assertEqual([r['b01_vs_base'] for r in records],
                         ['fixed', 'regression', 'persisting', 'kept', 'persisting', 'kept', 'softened',
                          'regression'])
        self.assertEqual(records[2]['teacher_chrfpp'], 22.0)
        self.assertTrue(all(not ({'text', 'hypothesis'} & set(r)) for r in records))

    def test_without_a_teacher_only_the_student_classes_are_required(self):
        rows, teacher = fixture()
        judgments = []
        for classes in CASES:
            row = judgment(classes)
            del row['class_teacher'], row['teacher']
            judgments.append(row)
        records, summary = bind_review.bind('my-zh', judgments, rows)
        self.assertNotIn('taxonomy', summary)
        self.assertNotIn('teacher', summary)
        self.assertTrue(all('class_teacher' not in r for r in records))
        self.assertEqual(summary['new_errors_vs_base'], {'major': 2, 'minor': 0})
        self.assertEqual(summary['b01_vs_base']['fixed'], 1)

    def test_a_clean_direction_passes_the_no_new_error_rule(self):
        rows, teacher = fixture()
        cases = [('major', 'correct', 'correct')] * 4 + [('correct', 'correct', 'correct')] * 4
        _, summary = bind_review.bind('my-zh', [judgment(c) for c in cases], rows, teacher)
        self.assertTrue(summary['no_new_error'])
        self.assertEqual(summary['new_errors_vs_base'], {'major': 0, 'minor': 0})

    def test_incomplete_judgments_are_refused(self):
        rows, teacher = fixture()
        with self.assertRaisesRegex(ValueError, 'count does not match'):
            bind_review.bind('my-zh', [judgment(c) for c in CASES][:-1], rows, teacher)
        missing = [judgment(c) for c in CASES]
        del missing[0]['error_type']  # BASE major must name its error type
        with self.assertRaisesRegex(ValueError, 'error_type missing'):
            bind_review.bind('my-zh', missing, rows, teacher)
        blank = [judgment(c) for c in CASES]
        blank[3]['class_b01'] = 'perfect'
        with self.assertRaisesRegex(ValueError, 'judgement incomplete'):
            bind_review.bind('my-zh', blank, rows, teacher)


if __name__ == '__main__':
    unittest.main()
