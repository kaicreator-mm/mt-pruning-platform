"""R38-R7 text utilities: the pool's normalization and near-duplicate rule."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'scripts/r38_r7') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts/r38_r7'))

import textutil


class TextUtilTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(textutil.normalize('Hello, World!'), 'helloworld')
        self.assertEqual(textutil.normalize(' \u1000\u102d\u103a\u1015\u103c\u101e\u102d\u102f\u1004\u103a\u3002'),
                         '\u1000\u102d\u103a\u1015\u103c\u101e\u102d\u102f\u1004\u103a')
        self.assertEqual(textutil.normalize('\uff21\uff22'), 'ab')       # NFKC then casefold
        self.assertEqual(textutil.normalize(''), '')

    def test_trigrams_and_jaccard(self):
        self.assertEqual(textutil.trigrams('abcd'), {'abc', 'bcd'})
        self.assertEqual(textutil.trigrams('ab'), {'ab'})
        self.assertEqual(textutil.trigrams(''), set())
        self.assertAlmostEqual(textutil.jaccard({'a', 'b', 'c'}, {'b', 'c', 'd'}), 0.5)
        self.assertEqual(textutil.jaccard(set(), set()), 1.0)

    def test_near_duplicates(self):
        base = 'abcdefghijklmnop'
        index = textutil.NearDuplicates([('e1', base), ('e2', 'zzzzzzzzzzzzzzzz')])
        self.assertEqual(index.matches(base), ['e1'])
        # The base has 14 trigrams; a 13-character prefix has 11: 11/14 = 0.79, below the rule.
        self.assertEqual(index.matches(base[:13]), [])
        # A 14-character prefix: 12/14 = 0.86, a near-duplicate.
        self.assertEqual(index.matches(base[:14]), ['e1'])
        self.assertEqual(index.matches(base + 'x'), ['e1'])
        self.assertEqual(index.matches('zzzzzzzzzzzzzzz'), ['e2'])
        self.assertEqual(textutil.NearDuplicates([('a', 'same'), ('b', 'same')]).matches('same'), ['a', 'b'])

    def test_pins(self):
        self.assertEqual(textutil.SPLIT_SENTENCES, {'train': 18088, 'dev': 1000, 'test': 1018})
        self.assertEqual(textutil.NEAR_DUPLICATE_JACCARD, 0.80)
        self.assertEqual(textutil.sha('abc'),
                         'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')


if __name__ == '__main__':
    unittest.main()
