"""R38-R8 D03: the per-expert coefficients, their controls and both phases on toy data. numpy only."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r8/d01', 'scripts/r38_r8/d02', 'scripts/r38_r8/d03', 'scripts/r38_r8/a01',
           'scripts/r38_r8/a02', 'scripts/r38_r7', 'scripts/r38_r7/a01', 'scripts/r38_r7/b01', 'scripts/r38_r7/b02',
           'scripts/r38_r6_1'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import offline  # noqa: E402
from tests.r38_r8.d01.test_offline import facts  # noqa: E402
from tests.r38_r8.d02.test_conditional import routing  # noqa: E402

spec = importlib.util.spec_from_file_location('_r8_d03_experts', str(ROOT / 'scripts/r38_r8/d03/experts.py'))
experts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experts)


class ExpertTests(unittest.TestCase):
    def test_the_effective_sample_of_every_expert_and_the_rare_ones(self):
        rng = np.random.default_rng(4)
        weights = routing(rng, 400)
        weights[:, 5] = 0.0                                     # never selected
        weights[:, 7] = 1e-4                                    # rare
        weights = weights / weights.sum(1, keepdims=True)
        f = facts(['fit'] * 400, ['a'] * 400, ['my-zh'] * 400, ['prompt'] * 400)
        table = experts.expert_table(weights, np.arange(400))
        self.assertEqual(table['never_selected_on_fit'], [5])
        self.assertIn(7, table['rare_experts'])
        self.assertAlmostEqual(sum(table['weight_share']), 1.0, places=6)
        self.assertEqual(table['selected_positions'][5], 0)
        rare, flagged = experts.rare_positions(weights, f, table, 'fit', 'prompt', 'my-zh')
        self.assertEqual(flagged, len(table['rare_experts']))            # expert 5 has no weight and is rare too
        self.assertIn(5, table['rare_experts'])
        self.assertEqual(rare.tolist(), np.nonzero(weights[:, 7] > 0)[0].tolist())
        plain = np.zeros((400, 64))
        plain[np.arange(400), np.arange(400) % 4] = 1.0                 # four frequent experts only
        none, flagged = experts.rare_positions(plain, f, {'never_selected_on_fit': [9], 'rare_experts': [10]},
                                               'fit', 'prompt', 'my-zh')
        self.assertEqual((none.tolist(), flagged), ([], 2))
        empty = offline.scores(np.ones((400, 3)), {'zero': None}, np.array([], dtype=np.int64), f)
        self.assertEqual((empty['positions'], empty['predictors']), (0, {}))

    def test_the_shuffled_ids_are_a_seeded_permutation_of_the_experts(self):
        weights = routing(np.random.default_rng(9), 30)
        first = experts.shuffled(weights, 20261218)
        np.testing.assert_array_equal(first, experts.shuffled(weights, 20261218))
        self.assertFalse(np.array_equal(first, experts.shuffled(weights, 20261219)))
        self.assertTrue((first.sum(1) > 0).all() and (first > 0).sum(1).max() == 8)
        self.assertEqual(sorted(first[0][first[0] > 0].tolist()), sorted(weights[0][weights[0] > 0].tolist()))


class FlowTests(unittest.TestCase):
    """Both phases on a toy capture whose difference is a rank-8 map gated by per-expert vectors."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(21)
        rows, width, rank = 150, 16, 8
        x = rng.standard_normal((rows * 8, width)).astype(np.float32)
        weights = np.zeros((rows * 8, 64), dtype=np.float32)
        weights[:, :16] = routing(rng, rows * 8, experts=16)         # sixteen frequent experts, none rare
        down, up = rng.standard_normal((rank, width)) / 4, rng.standard_normal((width, rank)) / 2
        coefficients = 1 + rng.standard_normal((64, rank)) * 1.5
        target = (((x @ down.T) * (weights @ coefficients)) @ up.T).astype(np.float32)
        cls.data = {'x': x, 'student': rng.standard_normal(x.shape).astype(np.float32), 'dr': target, 'weights': weights}
        groups, families, directions = [], [], []
        for i in range(rows):
            groups += [['fit', 'cal', 'dev_probe'][i % 3]] * 8
            families += ['f%d' % i] * 8
            directions += [['my-zh', 'zh-my'][i % 2]] * 8
        cls.facts = facts(groups, families, directions, (['prompt'] * 4 + ['first_response'] + ['later_response'] * 3) * rows)
        cls.d01 = {'chosen_ratio': 1e-4, 'layer': 3}
        cls.original = offline.load
        offline.load = lambda layer, f: dict(cls.data, layer=layer, facts=f)
        cls.folder = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        offline.load = cls.original

    def test_the_fit_chooses_a_ratio_and_the_probe_shows_the_expert_ids_count(self):
        fitted = experts.fit_layer(3, self.facts, self.d01)
        self.assertIn(fitted['chosen_ratio'], experts.conditioned.RIDGE_RATIOS)
        self.assertEqual(len(fitted['experts_on_fit']['weight_share']), 64)
        probed = experts.probe_layer(3, self.facts, self.d01, fitted, Path(self.folder))
        self.assertEqual(probed['verdict']['layer'], 'GENERALIZES')
        for d in experts.DIRECTIONS:
            p = probed['dev_probe']['later_response:%s' % d]['predictors']
            self.assertLess(p['experts']['family_mean_ratio'], 0.8 * p['unconditional']['family_mean_ratio'])
            self.assertTrue(all(p[s]['family_mean_ratio'] > p['experts']['family_mean_ratio'] + 0.05
                                for s in experts.SHUFFLED), {s: round(p[s]['family_mean_ratio'], 4) for s in experts.SHUFFLED})
            self.assertEqual(probed['rare_routings']['later_response:%s' % d]['positions'], 0)
            self.assertTrue(all(probed['verdict']['by_direction'][d]['checks'].values()))
            self.assertFalse(probed['verdict']['by_direction'][d]['falsifying_signal'])
        json.loads(offline.dump(probed))
        with self.assertRaises(RuntimeError):
            experts.probe_layer(3, self.facts, self.d01, dict(fitted, ratios={}), Path(self.folder))

    def test_a_shuffled_arm_or_a_hurt_rare_routing_is_the_falsifying_signal(self):
        def cell(ratio, shuffled, rare=0.0, interval=(-0.3, -0.2)):
            return {'families': 25, 'families_averaged': 25, 'positions': 60, 'predictors': {
                'experts': {'family_mean_ratio': ratio, 'minus_zero': {'interval': interval},
                            'minus_constant': {'interval': interval}, 'minus_unconditional': {'interval': interval},
                            **{'minus_' + s: {'interval': interval} for s in experts.SHUFFLED}},
                'zero': {'family_mean_ratio': 1.0}, 'constant': {'family_mean_ratio': 1.0},
                'unconditional': {'family_mean_ratio': 0.8},
                **{s: {'family_mean_ratio': shuffled} for s in experts.SHUFFLED}}}
        def result(cells, rare):
            return {'dev_probe': {'later_response:my-zh': cells, 'later_response:zh-my': cells,
                                  'prompt:my-zh': {'predictors': {'experts': {'family_mean_ratio': 0.7}}},
                                  'prompt:zh-my': {'predictors': {'experts': {'family_mean_ratio': 0.7}}}},
                    'fit': {('later_response:%s' % d): {'predictors': {'experts': {'family_mean_ratio': 0.1},
                                                                        'unconditional': {'family_mean_ratio': 0.5}}}
                            for d in experts.DIRECTIONS},
                    'near_zero': {'later_response:%s' % d: {'positions': 0} for d in experts.DIRECTIONS},
                    'rare_routings': {'later_response:%s' % d: {'positions': 9, 'families': 6, 'predictors': {
                        'experts': {'family_mean_ratio': 0.2 + rare}, 'unconditional': {'family_mean_ratio': 0.8}}}
                                      for d in experts.DIRECTIONS}}
        clear = experts.verdict(result(cell(0.3, shuffled=0.78), rare=0.0))
        self.assertEqual(clear['layer'], 'GENERALIZES')
        beaten = experts.verdict(result(cell(0.3, shuffled=0.3), rare=0.0))       # the same gain on permuted ids
        self.assertTrue(beaten['by_direction']['my-zh']['falsifying_signal'])
        self.assertEqual(beaten['layer'], 'FAILS')
        hurt = experts.verdict(result(cell(0.3, shuffled=0.78), rare=0.9))         # rare routings made worse
        row = hurt['by_direction']['zh-my']
        self.assertFalse(row['checks']['rare_routings_protected'])
        self.assertTrue(row['falsifying_signal'])
        self.assertEqual(hurt['layer'], 'FAILS')


if __name__ == '__main__':
    unittest.main()
