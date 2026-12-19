"""R38-R8 D01: the offline harness and the registered reading on toy data. numpy only.

The capture stays on the V100; the estimators, the error tables and the pass rule are exercised
on small arrays whose answer is known.
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r8/d01', 'scripts/r38_r8/a01', 'scripts/r38_r8/a02', 'scripts/r38_r7',
           'scripts/r38_r7/a01', 'scripts/r38_r7/b01', 'scripts/r38_r7/b02', 'scripts/r38_r6_1'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import offline  # noqa: E402

spec = importlib.util.spec_from_file_location('_r8_d01_proxy', str(ROOT / 'scripts/r38_r8/d01/proxy.py'))
proxy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)


def toy(seed=0, n=40, width=12, rank=2, noise=0.0):
    """x and a target made by a rank-`rank` map plus noise."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, width)).astype(np.float32)
    true = rng.standard_normal((width, rank)) @ rng.standard_normal((rank, width))
    y = (x @ true.T + noise * rng.standard_normal((n, width))).astype(np.float32)
    return x, y, true


def facts(groups, families, directions, classes):
    return {'group': np.asarray(groups, dtype=object), 'family': np.asarray(families, dtype=object),
            'direction': np.asarray(directions, dtype=object), 'cls': np.asarray(classes, dtype=object),
            'key': np.asarray(['k%d' % i for i in range(len(groups))], dtype=object)}


class EstimatorTests(unittest.TestCase):
    def test_the_ridge_map_recovers_a_linear_target(self):
        x, y, true = toy(n=200, noise=0.0)
        w, gram, lam = offline.ridge(x.astype(np.float64), y.astype(np.float64), 1e-6)
        np.testing.assert_allclose(w, true, atol=2e-3)
        self.assertGreater(lam, 0.0)

    def test_the_reduced_map_is_of_its_rank_and_the_best_one(self):
        x, y, true = toy(n=200, noise=0.0)
        xf, yf = x.astype(np.float64), y.astype(np.float64)
        w, gram, lam = offline.ridge(xf, yf, 1e-6)
        basis = offline.reduced_basis(w, gram, lam)
        down, up = offline.truncate(*basis, 2)
        self.assertEqual((down.shape, up.shape), ((2, 12), (12, 2)))
        np.testing.assert_allclose(up @ down, true, atol=5e-3)
        self.assertEqual(np.linalg.matrix_rank(up @ down), 2)
        one = offline.truncate(*basis, 1)
        truth = x @ true.T
        self.assertGreater(np.linalg.norm(offline.predict(x, *one) - truth),
                           np.linalg.norm(offline.predict(x, down, up) - truth) + 1.0)
        self.assertLess(np.linalg.norm(offline.predict(x, down, up) - truth) / np.linalg.norm(truth), 1e-4)
        np.testing.assert_array_equal(offline.low_rank(w, gram, lam, 2)[0], down)
        np.testing.assert_allclose(offline.predict(x, down, up), x @ (up @ down).T, atol=1e-4)

    def test_the_effective_rank(self):
        self.assertAlmostEqual(offline.effective_rank(np.eye(4)), 4.0, places=6)
        self.assertAlmostEqual(offline.effective_rank(np.ones((4, 4))), 1.0, places=6)
        self.assertAlmostEqual(offline.effective_rank(np.diag([2.0, 1.0, 0.0, 0.0])), 1.6494, places=3)

    def test_a_non_positive_ridge_factor_is_refused(self):
        w = np.eye(3)
        with self.assertRaises(RuntimeError):
            offline.reduced_basis(w, -np.eye(3) * 5, 1e-9)


class ErrorTableTests(unittest.TestCase):
    def test_the_zero_compensation_is_one_and_a_family_is_one_row(self):
        target = np.array([[3.0, 0.0], [0.0, 4.0], [1.0, 0.0], [0.0, 0.0]])
        f = facts(['fit'] * 4, ['a', 'a', 'b', 'c'], ['my-zh'] * 4, ['later_response'] * 4)
        idx = offline.select(f, 'fit', 'later_response', 'my-zh')
        half = target / 2
        table = offline.scores(target, {'zero': None, 'half': half, 'perfect': target}, idx, f)
        p = table['predictors']
        self.assertEqual((table['positions'], table['families'], table['families_averaged']), (4, 3, 2))
        self.assertEqual(p['zero']['family_mean_ratio'], 1.0)
        self.assertEqual(p['half']['ratio'], 0.25)
        self.assertEqual(p['half']['family_mean_ratio'], 0.25)
        self.assertEqual(p['perfect']['ratio'], 0.0)
        self.assertEqual(p['half']['minus_zero']['family_mean'], -0.75)        # family c has no target and drops out
        self.assertIsNone(p['half']['minus_zero']['interval'])                 # two families only
        self.assertNotIn('minus_zero', p['zero'])

    def test_a_family_whose_only_target_is_zero_has_no_ratio(self):
        # a family of one position where the two models routed alike (norm 1e-7) must not average
        target = np.array([[1.0, 1.0], [1e-7, 0.0], [2.0, 0.0]])
        f = facts(['dev_probe'] * 3, ['a', 'b', 'c'], ['my-zh'] * 3, ['first_response'] * 3)
        added = np.array([[0.0, 0.0], [0.01, 0.0], [0.0, 0.0]])
        table = offline.scores(target, {'zero': None, 'added': target + added}, np.arange(3), f)
        self.assertEqual((table['families'], table['families_averaged']), (3, 2))
        self.assertEqual(table['predictors']['added']['family_mean_ratio'], 0.0)
        self.assertEqual(table['predictors']['added']['minus_zero']['family_mean'], -1.0)
        names, ratios = offline.family_values(added, target, f['family'])
        self.assertEqual(names.tolist(), ['a', 'c'])

    def test_the_interval_brackets_the_mean_and_needs_families(self):
        values = np.random.default_rng(5).standard_normal(40)
        low, high = offline.interval(values)
        self.assertTrue(low <= values.mean() <= high and low < high)
        self.assertEqual(offline.interval([1.0, 2.0]), None)

    def test_the_subsets_and_their_names(self):
        groups = ['fit', 'cal', 'dev_probe', 'dev_probe']
        f = facts(groups, ['a', 'b', 'c', 'd'], ['my-zh', 'zh-my', 'my-zh', 'zh-my'],
                  ['prompt', 'later_response', 'first_response', 'later_response'])
        self.assertEqual(offline.select(f, 'dev_probe').tolist(), [2, 3])
        self.assertEqual(offline.select(f, 'dev_probe', 'later_response', 'zh-my').tolist(), [3])
        target = np.ones((4, 2))
        table = offline.by_subset(target, {'zero': None}, f, 'dev_probe')
        self.assertEqual(sorted(table), ['all:both', 'all:my-zh', 'all:zh-my', 'first_response:both',
                                         'first_response:my-zh', 'later_response:both', 'later_response:zh-my'])
        self.assertEqual(table['later_response:zh-my']['predictors']['zero']['ratio'], 1.0)
        summary = offline.facts_summary(f, 'dev_probe')
        self.assertEqual((summary['positions'], summary['families'], summary['families_by_direction']),
                         (2, 2, {'my-zh': 1, 'zh-my': 1}))

    def test_the_near_zero_positions_and_their_perturbation(self):
        dr = np.array([[0.0, 0.0], [0.0, 0.05], [1.0, 0.0]])
        student = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        self.assertEqual(offline.near_zero(dr, student).tolist(), [True, False, False])
        added = np.array([[0.01, 0.0], [0.02, 0.0], [0.0, 0.0]])
        quiet = offline.near_zero(dr, student)
        self.assertEqual(offline.perturbation(added, student, quiet), {'positions': 1, 'mean': 0.01, 'max': 0.01})
        self.assertEqual(offline.perturbation(added, student, np.zeros(3, bool)), {'positions': 0})


class PositionTests(unittest.TestCase):
    def test_every_position_is_placed_with_its_class_and_group(self):
        meta = {'rows': [{'row': 'r%d' % i, 'direction': 'my-zh', 'pool': 'p', 'positions': list(range(8 * i, 8 * i + 8)),
                          'predicts_response': [False] * 4 + [True] * 4} for i in range(2)]}
        dataset = [{'token_record_sha256': 'r%d' % i, 'semantic_family_id': 'fam%d' % i, 'direction': 'my-zh'} for i in range(2)]
        split = {'rows': {'r0': {'group': 'fit', 'captured': True, 'r7_split': 'fit'},
                          'r1': {'group': 'cal', 'captured': True, 'r7_split': 'validation'}}}
        f = offline.position_facts(meta, split, dataset)
        self.assertEqual(f['cls'][8:].tolist(), ['prompt'] * 4 + ['first_response', 'later_response', 'later_response', 'later_response'])
        self.assertEqual(f['group'].tolist(), ['fit'] * 8 + ['cal'] * 8)
        self.assertEqual(f['family'].tolist(), ['fam0'] * 8 + ['fam1'] * 8)
        self.assertEqual(f['at'].tolist(), list(range(16)))
        self.assertEqual(offline.groups_are_disjoint(f), [])
        meta['rows'][1]['predicts_response'] = [False] * 8
        with self.assertRaises(RuntimeError):
            offline.position_facts(meta, split, dataset)

    def test_a_family_in_two_groups_is_a_problem(self):
        f = facts(['fit', 'cal'], ['a', 'a'], ['my-zh'] * 2, ['prompt'] * 2)
        self.assertEqual(len(offline.groups_are_disjoint(f)), 1)                # the family; the row keys differ
        f['family'] = np.asarray(['a', 'b'], dtype=object)
        self.assertEqual(offline.groups_are_disjoint(f), [])


class RegistrationTests(unittest.TestCase):
    def test_the_registration_is_registered_and_json_clean(self):
        text = offline.dump(proxy.REGISTRATION)
        again = json.loads(text)
        self.assertEqual(again['candidate_rank'], 8)
        self.assertEqual((again['neighbour_ranks'], again['ridge_ratios']), ([4, 16], [1e-4, 1e-3, 1e-2]))
        self.assertEqual(again['interval'], offline.BOOTSTRAP)
        with self.assertRaises(ValueError):
            offline.dump({'x': float('nan')})
        self.assertEqual(offline.clear(np.int64(3)), 3)

    def test_the_choice_value_reads_the_cal_response_positions_of_both_directions(self):
        x, y, _ = toy(n=60)
        groups = (['fit'] * 20 + ['cal'] * 40)
        directions = ['my-zh'] * 10 + ['zh-my'] * 10 + ['my-zh'] * 20 + ['zh-my'] * 20
        classes = ['prompt'] * 6 + ['later_response'] * 14 + ['prompt'] * 8 + ['first_response'] * 4 + ['later_response'] * 28
        f = facts(groups, ['f%d' % (i // 5) for i in range(60)], directions, classes)
        predictions = {'zero': None, 'low_rank_8': y * 0.5, 'low_rank_4': y * 0.5, 'low_rank_16': y * 0.5,
                       'constant': np.zeros_like(y), 'linear': y * 0.5}
        self.assertEqual(proxy.choice_value(f, y, predictions), 0.25)
        self.assertEqual(len(proxy.response_positions(f, 'cal', 'my-zh')), 12)

    def judged(self, later, constant, prompt, quiet, fit, families=25, interval=(-0.2, -0.1)):
        def table(ratio, diff=interval):
            return {'families': families, 'positions': 50, 'predictors': {
                'low_rank_8': {'family_mean_ratio': ratio, 'minus_zero': {'interval': diff}, 'minus_constant': {'interval': diff}},
                'constant': {'family_mean_ratio': constant}}}
        return {'dev_probe': {'later_response:my-zh': table(later), 'later_response:zh-my': table(later),
                              'prompt:my-zh': {'predictors': {'low_rank_8': {'family_mean_ratio': prompt}}},
                              'prompt:zh-my': {'predictors': {'low_rank_8': {'family_mean_ratio': prompt}}}},
                'fit': {'later_response:my-zh': {'predictors': {'low_rank_8': {'family_mean_ratio': fit}}},
                        'later_response:zh-my': {'predictors': {'low_rank_8': {'family_mean_ratio': fit}}}},
                'near_zero': {'later_response:my-zh': {'positions': 1, 'low_rank_8': {'mean': quiet}},
                              'later_response:zh-my': {'positions': 1, 'low_rank_8': {'mean': quiet}}}}

    def test_a_layer_passes_only_on_every_registered_condition(self):
        good = proxy.verdict(self.judged(later=0.7, constant=0.95, prompt=0.8, quiet=0.005, fit=0.5))
        self.assertEqual(good['layer'], 'GENERALIZES')
        self.assertAlmostEqual(good['by_direction']['my-zh']['gain_vs_zero'], 0.3)
        self.assertFalse(good['by_direction']['my-zh']['falsifying_signal'])
        too_small = proxy.verdict(self.judged(0.7, 0.95, 0.8, 0.005, 0.5, families=12))
        self.assertEqual(too_small['layer'], 'INSUFFICIENT_EVIDENCE')
        for name, kwargs in (('beats_zero', dict(later=0.9995, constant=1.5)),
                             ('beats_constant', dict(constant=0.7005)),
                             ('prompt_protected', dict(prompt=1.05)), ('near_zero_protected', dict(quiet=0.05))):
            case = dict(later=0.7, constant=0.95, prompt=0.8, quiet=0.005, fit=0.5)
            result = proxy.verdict(self.judged(**dict(case, **kwargs)))
            self.assertEqual(result['layer'], 'FAILS', name)
            self.assertEqual([k for k, v in result['by_direction']['my-zh']['checks'].items() if not v], [name])
        crossing = proxy.verdict(self.judged(0.7, 0.95, 0.8, 0.005, 0.5, interval=(-0.2, 0.01)))
        self.assertEqual(crossing['layer'], 'FAILS')                           # the interval crosses zero

    def test_the_falsifying_signal_is_a_fit_or_prompt_gain_without_a_later_gain(self):
        result = proxy.verdict(self.judged(later=0.9995, constant=1.5, prompt=0.5, quiet=0.005, fit=0.5,
                                           interval=(-0.2, -0.01)))
        row = result['by_direction']['my-zh']
        self.assertTrue(row['falsifying_signal'])
        self.assertEqual((round(row['gain_vs_zero'], 4), row['gain_on_fit_later_response']), (0.0005, 0.5))
        self.assertEqual(result['layer'], 'FAILS')
        smaller = proxy.verdict(self.judged(later=0.95, constant=1.2, prompt=0.5, quiet=0.005, fit=0.5))
        self.assertFalse(smaller['by_direction']['zh-my']['falsifying_signal'])  # a smaller gain still generalizes
        self.assertEqual(smaller['layer'], 'GENERALIZES')


class FlowTests(unittest.TestCase):
    """Both phases end to end on a toy capture: a rank-3 map of x plus noise."""

    @classmethod
    def setUpClass(cls):
        import tempfile
        rng = np.random.default_rng(11)
        rows, width = 150, 16
        x = rng.standard_normal((rows * 8, width)).astype(np.float32)
        true = rng.standard_normal((width, 3)) @ rng.standard_normal((3, width))
        cls.data = {'x': x, 'student': rng.standard_normal((rows * 8, width)).astype(np.float32)}
        cls.data['dr'] = (x @ true.T + 0.05 * rng.standard_normal(x.shape)).astype(np.float32)
        groups, families, directions = [], [], []
        for i in range(rows):
            groups += [['fit', 'cal', 'dev_probe'][i % 3]] * 8
            families += ['f%d' % i] * 8
            directions += [['my-zh', 'zh-my'][i % 2]] * 8
        classes = ['prompt'] * 4 + ['first_response'] + ['later_response'] * 3
        cls.facts = facts(groups, families, directions, classes * rows)
        cls.original = offline.load
        offline.load = lambda layer, f: dict(cls.data, layer=layer, facts=f)
        cls.folder = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        offline.load = cls.original

    def test_the_fit_phase_chooses_a_ratio_and_the_probe_phase_judges(self):
        fitted = proxy.fit_layer(3, self.facts)
        self.assertEqual(sorted(fitted['ratios']), ['0.0001', '0.001', '0.01'])
        self.assertIn(fitted['chosen_ratio'], proxy.RATIOS)
        self.assertLess(fitted['ratios']['0.001']['cal_response']['my-zh']['predictors']['low_rank_8']['family_mean_ratio'], 0.2)
        offline.dump(fitted)
        probed = proxy.probe_layer(3, self.facts, fitted, Path(self.folder))
        self.assertEqual(probed['verdict']['layer'], 'GENERALIZES')
        self.assertIn('"GENERALIZES"', offline.dump(probed))
        self.assertTrue((Path(self.folder) / probed['sidecar']['file']).is_file())
        self.assertEqual(probed['sidecar']['bytes'], 65536)
        self.assertLess(probed['sidecar']['roundtrip_relative_difference'], 2e-3)
        self.assertEqual(probed['dev_probe_positions']['families_by_direction'], {'my-zh': 25, 'zh-my': 25})
        later = probed['dev_probe']['later_response:my-zh']['predictors']
        self.assertLess(later['low_rank_8']['minus_zero']['interval'][1], 0.0)
        self.assertGreater(later['constant']['family_mean_ratio'], 0.9)
        self.assertLess(later['linear']['family_mean_ratio'], 0.5)
        with self.assertRaises(RuntimeError):
            proxy.probe_layer(3, self.facts, dict(fitted, ratios={}), Path(self.folder))
        result = dict(probed, checks_failed=[], splits_sha256='s' * 64, positive_findings=['a'], negative_findings=['b'],
                      root_cause='not a failure', fit_seconds=1.0, seconds=2.0, next_action='n')
        self.assertEqual(tuple(proxy.experience_record(result, 'c' * 40)), tuple(offline.r8_common.EXPERIENCE_FIELDS))


if __name__ == '__main__':
    unittest.main()
