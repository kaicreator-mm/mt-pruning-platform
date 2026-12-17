"""The screen binder of R7-GATE-v1 on a toy analysis: the matched control comes from the
analysis, and a new major class is counted against it."""
import sys
import unittest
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
