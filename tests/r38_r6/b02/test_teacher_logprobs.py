import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/b02', 'scripts/r38_r6/a02', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import teacher_logprobs


def response(tokens, top):
    """A completion response as the server returns it: one entry per generated token."""
    return {'completion_probabilities': [
        {'id': token, 'logprob': candidates[0][1], 'token': 'x', 'bytes': [],
         'top_logprobs': [{'id': i, 'logprob': logp, 'token': 'x', 'bytes': []} for i, logp in candidates]}
        for token, candidates in zip(tokens, top)]}


class DistributionTests(unittest.TestCase):
    """Reading the teacher's per-token probabilities out of a completion response."""

    def test_the_top_k_is_returned_with_its_mass_and_renormalizes_to_one(self):
        tokens = [7, 9, 120025]
        top = [[(7, math.log(0.6)), (3, math.log(0.3)), (5, math.log(0.1))],
               [(9, math.log(0.5)), (4, math.log(0.25))],
               [(120025, math.log(1.0))]]
        ids, logprobs, mass, measured = teacher_logprobs.distribution(response(tokens, top), tokens)
        # Every position has the same number of candidates; padding repeats the first with no mass.
        self.assertEqual(ids, [[7, 3, 5], [9, 4, 9], [120025] * 3])
        self.assertEqual(measured, [1, 1, 1])
        self.assertEqual(logprobs[1][2], None)      # padding: no mass, and JSON-compliant
        # The top-k carries all mass except where the candidates listed cover 0.75 of it.
        self.assertTrue(all(abs(m - want) < 1e-9 for m, want in zip(mass, [1.0, 0.75, 1.0])))
        probs = teacher_logprobs.renormalized(logprobs, mass)
        self.assertTrue(all(abs(sum(row) - 1.0) < 1e-9 for row in probs))
        self.assertAlmostEqual(probs[0][0], 0.6, places=6)
        self.assertAlmostEqual(probs[1][1], 0.25 / 0.75, places=6)
        self.assertEqual((probs[1][2], probs[2][1:]), (0.0, [0.0, 0.0]))

    def test_positions_the_server_leaves_out_carry_the_teachers_token_alone(self):
        """The server lists an entry only for a token that completes a UTF-8 character. The
        two 10s are both listed, the fragment between them is not."""
        tokens = [10, 11, 10, 12, 120025]
        top = [[(10, math.log(0.5)), (3, math.log(0.25))],
               [(10, math.log(0.6)), (4, math.log(0.2))],
               [(120025, 0.0)]]
        ids, logprobs, mass, measured = teacher_logprobs.distribution(response([10, 10, 120025], top), tokens)
        self.assertEqual(measured, [1, 0, 1, 0, 1])
        self.assertEqual(ids, [[10, 3], [11, 11], [10, 4], [12, 12], [120025, 120025]])
        probs = teacher_logprobs.renormalized(logprobs, mass)
        self.assertEqual((probs[1], probs[3]), ([1.0, 0.0], [1.0, 0.0]))
        self.assertAlmostEqual(probs[0][0], 2 / 3, places=6)
        self.assertAlmostEqual(probs[2][1], 0.25, places=6)

    def test_the_cache_and_its_summary_are_json_compliant(self):
        """The second capture batch failed after 110 good rows because a padded log-probability
        of -inf cannot be written as JSON; nothing in the cache or the summary may be so."""
        tokens = [7, 8, 9, 120025]
        top = [[(7, math.log(0.6)), (3, math.log(0.4))], [(120025, 0.0)]]
        captured = {'verified': {'tokens': tokens[:-1], 'finish': 'eos', 'text': 'x',
                                 'timings': {'prompt_ms': 1.0, 'predicted_ms': 2.0}},
                    'request_sha256': 'a' * 64, 'response_sha256': 'b' * 64,
                    'response': response([7, 120025], top)}
        protocol = type('P', (), {'EOS': 120025})
        row = {'direction': 'my-zh', 'group': 'g:1', 'token_record_sha256': 'c' * 64, 'prompt_ids': [1, 2], 'cap': 9}
        record = teacher_logprobs.record_of(0, row, captured, protocol, {'c' * 64: {'tokens': [7, 8, 9]}})
        self.assertEqual((record['measured'], record['same_tokens_as_teacher_panel']), ([1, 0, 0, 1], True))
        cache, summary = teacher_logprobs.cache_and_summary([record])
        json.dumps({'records': [record], 'cache': cache, 'summary': summary}, allow_nan=False)
        self.assertEqual(cache['c' * 64]['probs'], [[0.6, 0.4], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        self.assertEqual((summary['cached_rows'], summary['positions'], summary['positions_with_a_distribution'],
                          summary['rows_with_every_position_measured']), (1, 4, 2, 0))

    def test_probabilities_that_do_not_belong_to_the_generated_tokens_are_refused(self):
        good = [[(7, math.log(0.6)), (3, math.log(0.4))]]
        cases = {
            'another token': (response([8], good), [7]),
            'the greedy token is not first': (response([7], [[(3, math.log(0.6)), (7, math.log(0.4))]]), [7]),
            'an entry for a token that was not generated': (response([7, 9], good + good), [7, 8]),
            'a duplicate candidate': (response([7], [[(7, math.log(0.6)), (7, math.log(0.4))]]), [7]),
            'a positive log-probability': (response([7], [[(7, math.log(1.5)), (3, math.log(0.4))]]), [7]),
            'more candidates than the cache holds': (
                response([7], [[(7, math.log(0.5))] + [(i, math.log(0.01)) for i in range(1, 9)]]), [7]),
            'no probabilities at all': ({}, [7]),
            'a non-finite log-probability': (response([7], [[(7, float('nan')), (3, math.log(0.4))]]), [7]),
            'an entry without mass': (response([7], [[(7, float('-inf')), (3, float('-inf'))]]), [7]),
        }
        for name, (given, tokens) in cases.items():
            with self.subTest(name), self.assertRaises(RuntimeError):
                teacher_logprobs.distribution(given, tokens)


if __name__ == '__main__':
    unittest.main()
