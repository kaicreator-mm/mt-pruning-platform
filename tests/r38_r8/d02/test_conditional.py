"""R38-R8 D02: the channel gates, their closed-form fit and both phases on toy data. numpy only."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r8/d01', 'scripts/r38_r8/d02', 'scripts/r38_r8/a01', 'scripts/r38_r8/a02',
           'scripts/r38_r7', 'scripts/r38_r7/a01', 'scripts/r38_r7/b01', 'scripts/r38_r7/b02', 'scripts/r38_r6_1'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import conditioned  # noqa: E402
import offline  # noqa: E402
from tests.r38_r8.d01.test_offline import facts  # noqa: E402

spec = importlib.util.spec_from_file_location('_r8_d02_proxy', str(ROOT / 'scripts/r38_r8/d02/routing.py'))
proxy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)


def routing(rng, n, experts=64, top=8):
    """(n, experts) normalized weights over `top` random experts of each position."""
    logits = rng.standard_normal((n, experts)) * 4
    keep = np.argsort(-logits, axis=1)[:, top:]
    np.put_along_axis(logits, keep, -np.inf, 1)
    weights = np.exp(logits - logits.max(1, keepdims=True))
    return (weights / weights.sum(1, keepdims=True)).astype(np.float32)


class FeatureTests(unittest.TestCase):
    def test_the_six_summary_features_of_a_known_routing(self):
        weights = np.array([[0.5, 0.2, 0.1, 0.05, 0.05, 0.04, 0.03, 0.03] + [0.0] * 56])
        f = conditioned.routing_features(weights)[0]
        self.assertAlmostEqual(f[0], 0.25 + 0.04 + 0.01 + 0.0025 * 2 + 0.0016 + 0.0009 * 2, places=6)
        self.assertAlmostEqual(f[1], -(weights[0, :8] * np.log(weights[0, :8])).sum() / np.log(8), places=6)
        self.assertAlmostEqual(f[2], 0.5)
        self.assertAlmostEqual(f[3], 0.3)
        self.assertAlmostEqual(f[4], 0.1)
        self.assertAlmostEqual(f[5], np.log(0.5 + 1e-6) - np.log(0.03 + 1e-6), places=6)
        random = routing(np.random.default_rng(1), 50)
        summary = conditioned.routing_features(random)
        self.assertEqual(summary.shape, (50, 6))
        self.assertTrue((summary[:, 1] <= 1.0 + 1e-9).all() and (summary[:, 2] > 0).all())

    def test_standardize_uses_the_fit_rows_and_keeps_a_constant_feature_finite(self):
        feats = np.arange(30, dtype=float).reshape(10, 3)
        feats[:, 2] = 4.0
        standardized = conditioned.standardize(feats, np.arange(5))
        self.assertAlmostEqual(standardized[:5, 0].mean(), 0.0)
        self.assertAlmostEqual(standardized[:5, 0].std(), 1.0)
        self.assertTrue(np.isfinite(standardized).all())


class GateFitTests(unittest.TestCase):
    def test_the_gate_coefficients_of_a_known_conditioned_map_are_recovered(self):
        rng = np.random.default_rng(7)
        n, width, rank, m = 300, 12, 4, 3
        down, up = rng.standard_normal((rank, width)), rng.standard_normal((width, rank))
        feats = rng.standard_normal((n, m))
        truth = rng.standard_normal((rank, m)) * 0.5
        x = rng.standard_normal((n, width))
        d = x @ down.T
        target = ((d * (1 + feats @ truth.T)) @ up.T) + 0.3 * rng.standard_normal((n, width))
        residual = target - d @ up.T
        A, lam = conditioned.gate_ridge(d, residual, up, feats, 1e-6)
        np.testing.assert_allclose(A, truth, atol=0.08)
        self.assertGreater(lam, 0.0)
        zero, _ = conditioned.gate_ridge(d, np.zeros_like(residual), up, feats, 1e-3)
        np.testing.assert_allclose(zero, 0.0, atol=1e-8)

    def test_the_gated_prediction_reduces_to_the_base_map_and_follows_the_gates(self):
        rng = np.random.default_rng(2)
        x, down, up = rng.standard_normal((20, 6)), rng.standard_normal((3, 6)), rng.standard_normal((6, 3))
        base = offline.predict(x, down, up)
        np.testing.assert_allclose(conditioned.gated(x, down, up, np.ones((20, 3))), base, atol=1e-6)
        gates = np.full((20, 3), 2.0)
        np.testing.assert_allclose(conditioned.gated(x, down, up, gates), 2 * base, atol=1e-5)
        np.testing.assert_allclose(conditioned.gates(np.zeros((20, 4)), np.ones((3, 4))), np.ones((20, 3)))
        with self.assertRaises(RuntimeError):
            conditioned.gate_ridge(x[:0], x, up, np.zeros((0, 4)), 1e-3)

    def test_the_permutation_stays_inside_a_group_and_is_seeded(self):
        groups = ['fit'] * 6 + ['cal'] * 4
        f = facts(groups, ['a'] * 10, ['my-zh'] * 10, ['prompt'] * 10)
        feats = np.arange(10, dtype=float)[:, None] * np.ones((1, 2))
        first = conditioned.permuted(feats, f, 5)
        again = conditioned.permuted(feats, f, 5)
        np.testing.assert_array_equal(first, again)
        self.assertEqual(sorted(first[:6, 0].tolist()), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(sorted(first[6:, 0].tolist()), [6.0, 7.0, 8.0, 9.0])
        self.assertFalse(np.array_equal(first, feats))
        self.assertTrue((feats[:, 0] == np.arange(10)).all())               # the input is not changed


class FlowTests(unittest.TestCase):
    """Both phases on a toy capture whose difference is a rank-8 map gated by the routing."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(13)
        rows, width, rank = 150, 16, 8
        x = rng.standard_normal((rows * 8, width)).astype(np.float32)
        weights = routing(rng, rows * 8)
        down, up = rng.standard_normal((rank, width)) / 4, rng.standard_normal((width, rank)) / 2
        phi = conditioned.routing_features(weights)
        truth = rng.standard_normal((rank, 6)) * 1.5
        target = (((x @ down.T) * (1 + phi @ truth.T)) @ up.T).astype(np.float32)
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

    def test_the_fit_chooses_a_ratio_and_the_probe_shows_the_routing_information_counts(self):
        fitted = proxy.fit_layer(3, self.facts, self.d01)
        self.assertEqual(sorted(fitted['ratios']), ['0.0001', '0.001', '0.01'])
        self.assertIn(fitted['chosen_ratio'], conditioned.RIDGE_RATIOS)
        probed = proxy.probe_layer(3, self.facts, self.d01, fitted, Path(self.folder))
        self.assertEqual(probed['verdict']['layer'], 'GENERALIZES')
        for d in proxy.DIRECTIONS:
            p = probed['dev_probe']['later_response:%s' % d]['predictors']
            self.assertGreater(p['unconditional']['family_mean_ratio'], 0.1)
            self.assertLess(p['conditional']['family_mean_ratio'], 0.5 * p['unconditional']['family_mean_ratio'])
            self.assertTrue(all(abs(p[s]['family_mean_ratio'] - p['unconditional']['family_mean_ratio']) < 0.2
                                for s in proxy.SHUFFLED), {s: round(p[s]['family_mean_ratio'], 4) for s in proxy.SHUFFLED})
            row = probed['verdict']['by_direction'][d]
            self.assertTrue(all(row['checks'].values()), row['checks'])
            self.assertFalse(row['falsifying_signal'])
        json.loads(offline.dump(probed))
        with self.assertRaises(RuntimeError):
            proxy.probe_layer(3, self.facts, self.d01, dict(fitted, ratios={}), Path(self.folder))

    def test_a_shuffled_arm_at_the_gain_of_the_conditional_map_is_the_falsifying_signal(self):
        def cell(ratio, shuffled, interval=(-0.3, -0.2)):
            return {'families': 25, 'positions': 60, 'predictors': {
                'conditional': {'family_mean_ratio': ratio, 'minus_zero': {'interval': interval},
                                'minus_constant': {'interval': interval}, 'minus_unconditional': {'interval': interval},
                                **{'minus_' + s: {'interval': interval} for s in proxy.SHUFFLED}},
                'zero': {'family_mean_ratio': 1.0}, 'constant': {'family_mean_ratio': 1.0},
                'unconditional': {'family_mean_ratio': 0.8},
                **{s: {'family_mean_ratio': shuffled} for s in proxy.SHUFFLED}}}
        def result(cells):
            return {'dev_probe': {'later_response:my-zh': cells, 'later_response:zh-my': cells,
                                  'prompt:my-zh': {'predictors': {'conditional': {'family_mean_ratio': 0.7}}},
                                  'prompt:zh-my': {'predictors': {'conditional': {'family_mean_ratio': 0.7}}}},
                    'fit': {'later_response:my-zh': {'predictors': {'conditional': {'family_mean_ratio': 0.1},
                                                                    'unconditional': {'family_mean_ratio': 0.5}}},
                            'later_response:zh-my': {'predictors': {'conditional': {'family_mean_ratio': 0.1},
                                                                    'unconditional': {'family_mean_ratio': 0.5}}}},
                    'near_zero': {'later_response:%s' % d: {'positions': 0} for d in proxy.DIRECTIONS}}
        beaten = proxy.verdict(result(cell(0.5, shuffled=0.5)))   # the shuffled arms reach the same gain
        row = beaten['by_direction']['my-zh']
        self.assertTrue(row['falsifying_signal'])
        self.assertAlmostEqual(row['gain_vs_unconditional'], 0.3)
        self.assertAlmostEqual(row['gain_of_the_shuffled_arms_vs_unconditional']['shuffled-20261218'], 0.3)
        self.assertFalse(row['checks']['beats_every_shuffled'])
        self.assertEqual(beaten['layer'], 'FAILS')
        clear = proxy.verdict(result(cell(0.3, shuffled=0.75)))
        self.assertEqual(clear['layer'], 'GENERALIZES')
        self.assertFalse(clear['by_direction']['zh-my']['falsifying_signal'])


class CompactTests(unittest.TestCase):
    def test_the_committed_form_keeps_the_probe_tables_and_the_later_cells(self):
        loader = importlib.util.spec_from_file_location('_r8_d02_compact', str(ROOT / 'scripts/r38_r8/d02/compact.py'))
        compact = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(compact)
        layer = {'layer': 3, 'fit': {'all:both': 1, 'later_response:my-zh': 2},
                 'cal': {'all:both': 1, 'later_response:zh-my': 3}, 'dev_probe': {'all:both': 1}}
        out = compact.compact({'layers': [layer], 'status': 'x'}, 'f' * 64, 10)
        self.assertEqual(out['layers'][0]['fit'], {'later_response:my-zh': 2})
        self.assertEqual(out['layers'][0]['cal'], {'later_response:zh-my': 3})
        self.assertEqual(out['layers'][0]['dev_probe'], {'all:both': 1})
        self.assertEqual(layer['fit'], {'all:both': 1, 'later_response:my-zh': 2})
        self.assertEqual(out['committed_form']['full_output_sha256'], 'f' * 64)


if __name__ == '__main__':
    unittest.main()
