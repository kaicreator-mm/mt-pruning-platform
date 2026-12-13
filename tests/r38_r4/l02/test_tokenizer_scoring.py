import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts/r38_r4/l02'))
import l02_eval

class StubTokenizer:
    def id_to_token(self, i):
        return {1: 'a', 2: 'b', 120025: '<eos>'}.get(i)
    def decode(self, ids, skip_special_tokens=True):
        return ''.join(self.id_to_token(i) for i in ids if i != 120025)

class TokenizerScoringTests(unittest.TestCase):
    def test_exact_text(self):
        self.assertEqual(l02_eval.score_token_ids(StubTokenizer(), [1,2,120025], 'ab')['chrfpp'], 100)
    def test_unknown_and_invalid(self):
        for i in [120818,120831,-1,True,1.5]:
            with self.assertRaises(ValueError):
                l02_eval.score_token_ids(StubTokenizer(), [1,i], 'a')
    def test_empty_reference(self):
        with self.assertRaises(ValueError):
            l02_eval.score_token_ids(StubTokenizer(), [1], ' ')
    def test_no_output_is_not_gain(self):
        self.assertEqual(l02_eval.score_token_ids(StubTokenizer(), [], 'a')['chrfpp'], 0)
