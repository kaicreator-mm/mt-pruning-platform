"""Source-aware memory addressing and gates on toy token sequences (no torch)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r6_1', 'scripts/r38_r4/m01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import hierarchical_coverage as coverage
import memory_policy as policy


def slots_for(rows):
    slots, _ = coverage.fit_index([{'ids': list(ids)} for ids in rows], policy.ORDERS, policy.SEED)
    return slots


class Addresses(unittest.TestCase):
    def test_prompt_addresses_match_the_historical_causal_rule(self):
        ids = [17, 23, 29, 31]
        indices, history = policy.prompt_addresses(ids)
        sequence, _ = coverage.keys(ids, [0] * len(ids), orders=policy.ORDERS)
        expected = [[offset + coverage.tag(key, head, policy.SEED) % size
                     for head, (key, offset, size) in enumerate(zip(keys, policy.OFFSETS, policy.SIZES))]
                    for keys in sequence]
        self.assertEqual(indices, expected)
        self.assertEqual(history, ((29, 31), 0))
        more, end = policy.prompt_addresses(ids, [37, 41])
        self.assertEqual(more[:4], indices)
        self.assertNotEqual(more[4], more[3])
        self.assertEqual(end, ((37, 41), 0))

    def test_source_and_target_segments_reset_history(self):
        ids = [11, 12, 13, 14, 15, 16]
        span = (2, 4)
        prompt, history = policy.source_addresses(ids, span)
        self.assertEqual(history, ((15, 16), 0))
        full, target_history = policy.source_addresses(ids, span, [21, 22])
        self.assertEqual(full[:6], prompt)
        source_only, _ = policy.addresses(ids[2:4], [1, 1])
        self.assertEqual(full[2:4], source_only)
        target_only, _ = policy.addresses([21, 22], [2, 2])
        self.assertEqual(full[6:], target_only)
        self.assertEqual(target_history, ((21, 22), 2))
        self.assertNotEqual(full[5], full[3])
        self.assertEqual(policy.prompt_mask(ids, span), [False, False, True, True, False, False])
        self.assertEqual(policy.prompt_mask(ids), [True] * 6)
        with self.assertRaises(ValueError):
            policy.source_addresses(ids, (0, 7))

    def test_eos_resets_the_suffix(self):
        first, history = policy.prompt_addresses([17, 23, coverage.EOS])
        second, _ = policy.addresses([29], [0], history)
        fresh, _ = policy.addresses([29], [0])
        self.assertEqual(second, fresh)


class FeaturesAndGates(unittest.TestCase):
    def setUp(self):
        # The fit-time index contains one source family; the wrapper is deliberately absent.
        self.rows = [[101, 102, 103, 104, 105], [201, 202, 203]]
        self.slots = slots_for(self.rows)

    def test_features_use_only_the_source_span(self):
        ids = [901, 902, 101, 102, 103, 104, 903]
        features = policy.source_features(ids, (2, 6), self.slots)
        self.assertEqual(features['source_tokens'], 4)
        self.assertEqual(features['longest_match'], 3)
        self.assertGreater(features['source_ngram_coverage'], 0.5)
        self.assertGreaterEqual(features['matched_span_length'], 2)
        self.assertEqual(features['collision_positions'], 0)
        self.assertGreater(features['retrieval_confidence'], 0.0)
        wrapper = policy.source_features(ids, (0, 2), self.slots)
        self.assertEqual(wrapper['safe_positions'], 0)
        self.assertEqual(wrapper['longest_match'], 0)

    def test_collision_is_not_an_exact_match(self):
        # A one-slot toy index forces a collision; lookup must abstain.
        slots, _ = coverage.fit_index([{'ids': [1, 2]}, {'ids': [3, 4]}], policy.ORDERS,
                                      policy.SEED, sizes=(1, 1, 1, 1))
        old = policy.SIZES
        try:
            policy.SIZES = (1, 1, 1, 1)
            features = policy.source_features([1, 2, 3, 4], (0, 4), slots)
        finally:
            policy.SIZES = old
        self.assertEqual(features['safe_positions'], 0)
        self.assertGreater(features['ambiguity'], 0.0)
        self.assertFalse(policy.confidence_passes(features))

    def test_arm_policy_and_strict_fallback(self):
        ids = [901, 101, 102, 103, 104, 902]
        features = policy.source_features(ids, (1, 5), self.slots)
        self.assertTrue(policy.decide('prompt', 'my-zh')['enabled'])
        self.assertTrue(policy.decide('source', 'my-zh', features)['enabled'])
        self.assertFalse(policy.decide('direction', 'my-zh', features)['enabled'])
        self.assertTrue(policy.decide('direction', 'zh-my', features)['enabled'])
        self.assertEqual(policy.decide('confidence', 'my-zh', features)['reason'],
                         'direction_gate_my_zh_research_off')
        if policy.confidence_passes(features):
            self.assertTrue(policy.decide('confidence', 'zh-my', features)['enabled'])
        empty = policy.source_features(ids, (0, 1), self.slots)
        self.assertFalse(policy.confidence_passes(empty))
        off = policy.config('confidence', 'zh-my', empty)
        self.assertFalse(off['enabled'])
        self.assertEqual(off['reason'], 'confidence_gate_fallback')
        with self.assertRaises(ValueError):
            policy.decide('unknown', 'zh-my', features)
        with self.assertRaises(ValueError):
            policy.decide('source', 'zh-my')


if __name__ == '__main__':
    unittest.main()
