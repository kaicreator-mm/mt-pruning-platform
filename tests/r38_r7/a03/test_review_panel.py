"""The baseline review binder: toy judgments, torch-free."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/a03', 'scripts/r38_r6_1'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import hashlib

import review_panel


def token(i):
    return hashlib.sha256(str(i).encode()).hexdigest()


def toy():
    rows = [{'token_record_sha256': token(i), 'group': 'G%d' % i, 'panel': 'DEV_KNOWLEDGE',
             'direction': 'my-zh', 'family': 'f%d' % i} for i in range(2)]
    # result rows name their panel row; they may be a subset in another order than the panel
    texts = [{'index': 1, 'systems': {'T0': 'c', 'T1': 'd', 'S0': 'd', 'S1': 'e'}},
             {'index': 0, 'systems': {'T0': 'a', 'T1': 'a', 'S0': 'b', 'S1': 'a'}}]
    judgments = {'reviewer': 'toy', 'limitations': 'none', 'rows': [
        {'key': token(i)[:12], 'systems': marks} for i, marks in enumerate([
            {'T0': {'class': 'correct', 'facts': 'kept', 'note': 'n'},
             'T1': {'same_as': 'T0'},
             'S0': {'class': 'minor', 'facts': 'kept', 'note': 'n'},
             'S1': {'same_as': 'T0'}},
            {'T0': {'class': 'correct', 'facts': 'kept', 'note': 'n'},
             'T1': {'class': 'major', 'facts': 'lost', 'note': 'n'},
             'S0': {'same_as': 'T1'},
             'S1': {'class': 'correct', 'facts': 'kept', 'note': 'n'}}])]}
    return judgments, {'scores': {}}, texts, rows


class ReviewPanelTests(unittest.TestCase):
    def test_bind_summarizes_and_compares(self):
        review, bound = review_panel.bind(*toy())
        self.assertEqual(sorted(review['systems']), ['S0', 'S1', 'T0', 'T1'])
        self.assertEqual((review['summary']['S0']['all:my-zh']['minor'], review['summary']['S0']['all:my-zh']['major']), (1, 1))
        self.assertEqual(review['summary']['S1']['all:my-zh']['correct'], 2)
        self.assertEqual(review['comparisons']['S1-vs-S0']['all:my-zh']['recovered_errors'], 2)
        self.assertEqual(review['comparisons']['S0-vs-T0']['all:my-zh']['new_errors'], 2)
        self.assertEqual(review['comparisons']['S1-vs-T0']['all:my-zh']['new_errors'], 0)
        self.assertEqual(review_panel.PAIRS[0], ('S1', 'S0'))

    def test_a_wrong_same_as_is_refused(self):
        judgments, result, texts, rows = toy()
        judgments['rows'][1]['systems']['S0'] = {'same_as': 'T0'}      # text differs from T0
        with self.assertRaises(ValueError):
            review_panel.bind(judgments, result, texts, rows)


if __name__ == '__main__':
    unittest.main()
