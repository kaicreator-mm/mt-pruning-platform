"""The screen binder of R7-GATE-v1 on a toy analysis: the matched control comes from the
analysis, and a new major class is counted against it."""
import contextlib
import io
import sys
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/b02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import review_screen

ARMS = ('L0', 'L3@64', 'L4@64')
# the class of every arm on four rows; None marks the text of the control L0
CLASSES = (
    {'L0': 'correct', 'L3@64': 'correct', 'L4@64': 'major'},   # a new major of the loop
    {'L0': 'minor', 'L3@64': 'major', 'L4@64': 'correct'},     # recovered by the loop; a new major of L3
    {'L0': 'correct', 'L3@64': 'major', 'L4@64': None},        # the loop keeps the text of the base
    {'L0': 'correct', 'L3@64': None, 'L4@64': 'minor'},        # a new minor of the loop
)


def toy(mechanical=True):
    rows, judgments = [], []
    for index, classes in enumerate(CLASSES):
        key = '%012d' % index + '0' * 52          # the row key is the first twelve signs
        systems, marks = {}, {}
        for arm in ARMS:
            same = classes[arm] is None
            text = 'base %d' % index if arm == 'L0' or same else '%s %d' % (arm, index)
            systems[arm] = {'hypothesis_sha256': review_screen.textutil.sha(text)}
            marks[arm] = ({'same_as': 'L0'} if same else
                          {'class': classes[arm], 'facts': 'lost' if classes[arm] == 'major' else 'kept',
                           'note': 'row %d' % index, 'fluency': None})
        rows.append({'index': index, 'token_record_sha256': key, 'group': 'g%d' % (index % 2),
                     'panel': 'p%d' % (index % 2), 'direction': 'my-zh', 'family': 'f%d' % index,
                     'systems': systems})
        judgments.append({'key': key[:12], 'systems': marks})
    result = {'rows': rows, 'scores': {arm: {} for arm in ARMS},
              'results': {'L4@64': {'control': 'L0', 'screen_chrf_not_negative': mechanical},
                          'L3@64': {'control': 'L0', 'screen_chrf_not_negative': False}}}
    return review_screen.bind({'rows': judgments, 'reviewer': 'toy', 'limitations': 'toy'}, result)


class CommandLineTests(unittest.TestCase):
    """sheet and bind take the derived directory as their own argument, not the last one."""

    def setUp(self):
        import json
        import tempfile
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.out = Path(self.folder.name) / 'derived'
        self.out.mkdir()
        keys = ['%012d' % index + '0' * 52 for index in range(4)]
        self.rows = [{'panel': 'p%d' % (i % 2), 'direction': 'my-zh' if i < 2 else 'zh-my', 'group': 'g%d' % i,
                      'primary_capability': 'cap', 'difficulty': 1, 'token_record_sha256': key,
                      'source': 'source %d' % i, 'reference': 'reference %d' % i, 'family': 'f%d' % i}
                     for i, key in enumerate(keys)]
        (self.out / 'texts-v100-only.json').write_text(json.dumps({'rows': [
            {'index': i, 'group': 'g%d' % i, 'systems': {'N0': 'base %d' % i, 'E1': 'base %d' % i if i % 2 else 'E1 %d' % i}}
            for i in range(4)]}), encoding='utf-8')
        (self.out / 'actual-results.json').write_text(json.dumps({
            'results': {'E1': {'control': 'N0', 'screen_chrf_not_negative': True}}}), encoding='utf-8')
        marks = Path(self.folder.name) / 'marks.json'
        systems = []
        for i in range(2):                       # the my-zh rows: E1 equals the base on row 1
            base = {'class': 'correct', 'facts': 'kept', 'note': 'toy', 'fluency': None}
            systems.append({'key': keys[i][:12], 'systems': {
                'N0': base, 'E1': ({'same_as': 'N0'} if i == 1 else
                                   {'class': 'major', 'facts': 'lost', 'note': 'toy', 'fluency': None})}})
        marks.write_text(json.dumps({'rows': systems, 'reviewer': 'toy', 'limitations': 'toy'}), encoding='utf-8')
        self.marks = str(marks)
        patcher = unittest.mock.patch.multiple(review_screen, ROOT=Path(self.folder.name),
                                               screen_rows=lambda version: self.rows)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_sheet_prints_the_requested_rows_and_bind_takes_a_direction(self):
        printed = io.StringIO()
        with mock.patch.object(sys, 'argv', ['review_screen.py', 'sheet', 'derived', '1', '1', '3']),                 contextlib.redirect_stdout(printed):
            self.assertEqual(review_screen.main(), 0)
        self.assertEqual([line for line in printed.getvalue().splitlines() if line.startswith('  SOURCE')],
                         ['  SOURCE: source 1', '  SOURCE: source 2'])
        self.assertIn('N0    : same text as E1', printed.getvalue())      # row 1: one text for both arms
        printed = io.StringIO()
        with mock.patch.object(sys, 'argv', ['review_screen.py', 'sheet', 'derived', '1', '0', '9']),                 contextlib.redirect_stdout(printed):
            review_screen.main()                      # a range beyond the rows is cut to them
        self.assertEqual(printed.getvalue().count('  SOURCE:'), 4)
        # a bind on one direction needs a result of that direction's rows, as the L01 analysis writes
        narrow = Path(self.folder.name) / 'narrow'
        narrow.mkdir()
        texts = review_screen.analyze_run.load(self.out / 'texts-v100-only.json')
        review_screen.analyze_run.dump(narrow, 'texts-v100-only.json', dict(texts, rows=texts['rows'][:2]))
        review_screen.analyze_run.dump(narrow, 'actual-results.json',
                         review_screen.analyze_run.load(self.out / 'actual-results.json'))
        with mock.patch.object(sys, 'argv', ['review_screen.py', 'bind', self.marks, 'derived', 'my-zh']),                 self.assertRaisesRegex(SystemExit, 'the result holds 4 rows'):
            review_screen.main()
        with mock.patch.object(sys, 'argv', ['review_screen.py', 'bind', self.marks, 'narrow', 'my-zh']),                 contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(review_screen.main(), 0)
        self.out = narrow
        review = review_screen.analyze_run.load(self.out / 'semantic-review.json')
        self.assertEqual((review['status'], review['screens']['E1']['new_major_errors'],
                          review['screens']['E1']['screen_pass']), ('R38_R7_B02_BOUND_SEMANTIC_SCREEN', 1, True))
        self.assertEqual(len(review['rows']), 2)

class ScreenBindTests(unittest.TestCase):
    def test_one_new_major_passes_and_two_fail(self):
        review = toy()
        loop, direct = review['screens']['L4@64'], review['screens']['L3@64']
        self.assertEqual((loop['control'], loop['new_major_errors'], loop['recovered_errors'], loop['new_errors']),
                         ('L0', 1, 1, 2))
        self.assertTrue(loop['screen_pass'])
        self.assertEqual((loop['chrf_not_negative_both_directions'], loop['by_group']['all:my-zh']['new_major_errors']),
                         (True, 1))
        self.assertEqual((direct['control'], direct['new_major_errors'], direct['recovered_errors'],
                          direct['new_errors']), ('L0', 2, 0, 1))
        self.assertFalse(direct['screen_pass'])
        # the controls carry no screen of their own and nothing is adopted here
        self.assertEqual(sorted(review['screens']), ['L3@64', 'L4@64'])
        self.assertEqual((review['reviewer'], review['promotion_eligible'], review['max_new_major']),
                         ('toy', False, 1))

    def test_a_negative_paired_chrf_fails_even_with_clean_classes(self):
        loop = toy(mechanical=False)['screens']['L4@64']
        self.assertEqual((loop['new_major_errors'], loop['chrf_not_negative_both_directions'],
                          loop['screen_pass']), (1, False, False))


if __name__ == '__main__':
    unittest.main()
