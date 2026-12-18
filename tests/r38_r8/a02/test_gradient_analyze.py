"""R38-R8 A02: the reading of the direction-gradient probe on constructed receipts.

The real receipts are read on the V100 by the analyzer; here the rule is exercised on receipt
states of the shape `state_metrics` writes. Standard library only.
"""
import copy
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r8/a02', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01',
           'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import r8_common  # noqa: E402

spec = importlib.util.spec_from_file_location('_r8_gradient_analyze', str(ROOT / 'scripts/r38_r8/a02/gradient_analyze.py'))
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def direction(tokens, rows):
    return {'rows': rows, 'supervised_tokens': tokens, 'token_sum_norm': float(tokens), 'row_sum_norm': float(rows),
            'mean_pairwise_row_cosine': 0.2,
            'per_layer_gradient_norm': {'3': tokens / 8.0, '8': tokens / 4.0, '15': tokens / 2.0, '31': float(tokens)}}


def state(my_tokens, my_rows, zh_tokens, zh_rows, cosine=0.1):
    """A receipt state with two directions whose summed gradients have the given norms."""
    pairs = min(my_rows, zh_rows)
    return {'rows': my_rows + zh_rows,
            'by_direction': {'my-zh': direction(my_tokens, my_rows), 'zh-my': direction(zh_tokens, zh_rows)},
            'between_directions': {'cos_token_sum': cosine, 'cos_row_sum': cosine},
            'paired_rows': [{'sample_id': 'p%d' % i, 'cosine': 0.05} for i in range(pairs)]}


def states():
    return {'zero_up': {'fit': state(70, 30, 30, 70), 'cal': state(60, 40, 40, 60)},
            'seeded': {'fit': state(65, 30, 35, 70), 'cal': state(55, 40, 45, 60)}}


def receipt(group, keys, **override):
    base = {'batch': analyze.BATCHES[group], 'source_commit': 'c' * 40, 'status': 'GRADIENT_PROBE_COMPLETE',
            'phase': {'fit': 'gradient', 'cal': 'cal_gradient'}[group],
            'splits_sha256': 'd' * 64, 'model_sha256': 'm' * 64,
            'path_without_compensation_equals_pinned': True, 'zero_compensation_equals_base': True,
            'probe': {'rule': 'r', 'group': group, 'rows': len(keys), 'row_keys': list(keys)},
            'parameters': copy.deepcopy(analyze.PARAMETERS),
            'states': {name: dict(state(70, 30, 30, 70), losses=[{'token_record_sha256': k, 'direction': 'my-zh',
                                                                 'response_tokens': 5, 'mean_response_ce': 2.0}
                                                                for k in keys],
                                  up_weight_abs_sum=0.0, seconds=10.0, gradients_file='g-%s.npy' % name,
                                  gradients_sha256='%064d' % i, gradients_shape=[len(keys), 131072])
                       for i, name in enumerate(analyze.STATES)},
            'memory': {'allocated_peak_mib': 1, 'reserved_peak_mib': 2}}
    base.update(override)
    return base


def split(fit, cal):
    return {'rows': dict({k: {'group': 'fit', 'captured': True} for k in fit},
                         **{k: {'group': 'cal', 'captured': True} for k in cal},
                         **{'dev%d' % i: {'group': 'dev_probe', 'captured': True} for i in range(3)}),
            'x1': {'group': 'fit', 'captured': False}}


class ReadingTests(unittest.TestCase):
    def test_the_bands_are_fixed(self):
        self.assertEqual([analyze.band(x) for x in (0.5, 0.25, 0.75)], ['BALANCED'] * 3)
        self.assertEqual(analyze.band(0.2), 'ZH_MY_DOMINANT')
        self.assertEqual(analyze.band(0.9), 'MY_ZH_DOMINANT')
        self.assertEqual(analyze.band(None), 'NO_GRADIENT')

    def test_the_share_is_read_under_both_loss_forms(self):
        read = analyze.share(state(95, 20, 5, 80))
        self.assertEqual(read['forms']['token_mean']['share_my_zh'], 0.95)
        self.assertEqual(read['forms']['token_mean']['band'], 'MY_ZH_DOMINANT')
        self.assertEqual(read['forms']['sentence_mean']['share_my_zh'], 0.2)
        self.assertEqual(read['forms']['sentence_mean']['band'], 'ZH_MY_DOMINANT')
        self.assertEqual(read['forms']['token_mean']['supervised_tokens'], {'my-zh': 95, 'zh-my': 5})
        self.assertEqual(read['conflict_cosine'], {'token_mean': 0.1, 'sentence_mean': 0.1})
        self.assertEqual((read['pairs'], read['mean_pair_cosine_within_a_pair']), (20, 0.05))
        self.assertEqual(analyze.share(state(10, 2, 3, 0))['mean_pair_cosine_within_a_pair'], None)
        self.assertIsNone(analyze.share(state(0, 2, 0, 3))['forms']['token_mean']['share_my_zh'])

    def test_a_balanced_reading_admits_the_token_mean_arm(self):
        decision = analyze.decide(states())
        self.assertEqual(decision['direction_weights'], {'my-zh': 0.5, 'zh-my': 0.5})
        self.assertTrue(decision['token_mean_arm'].startswith('ADMISSIBLE'))
        self.assertEqual(decision['conflict_between_directions'], {'fit': 'no (cosine >= 0)', 'cal': 'no (cosine >= 0)'})
        self.assertEqual(decision['band_changes_between_states'], [])
        blocks = decision['gradient_blocks']
        self.assertEqual(blocks['zero_up']['fit']['my-zh']['up_at_3_and_8'], 35.0)
        self.assertEqual(blocks['zero_up']['fit']['my-zh']['up_at_15_and_31'], 70.0)
        self.assertEqual(blocks['seeded']['cal']['zh-my']['down_at_15_and_31'], 11.25)
        self.assertIn('verified on the raw files', blocks['note'])
        reading = decision['reading']['zero_up']['fit']['forms']
        self.assertEqual((reading['token_mean']['share_my_zh'], reading['sentence_mean']['share_my_zh']), (0.7, 0.3))

    def test_an_unbalanced_fit_reading_and_a_conflict_are_recorded(self):
        data = states()
        data['zero_up']['fit'] = state(95, 30, 5, 70, cosine=-0.2)
        data['seeded']['fit'] = state(50, 30, 50, 70)
        decision = analyze.decide(data)
        self.assertTrue(decision['token_mean_arm'].startswith('NOT_USED'))
        self.assertEqual(decision['conflict_between_directions']['fit'], 'YES (negative cosine)')
        self.assertEqual(decision['band_changes_between_states'], ['fit:seeded:token_mean'])
        self.assertEqual(decision['reading']['zero_up']['fit']['conflict_cosine']['token_mean'], -0.2)


class IdentityTests(unittest.TestCase):
    fit, cal = ['f%d' % i for i in range(4)], ['c%d' % i for i in range(3)]

    def receipts(self):
        return {'fit': receipt('fit', self.fit), 'cal': receipt('cal', self.cal)}

    def problems(self, receipts=None):
        return analyze.identity_problems(receipts or self.receipts(), split(self.fit, self.cal), 'd' * 64, 'm' * 64)

    def test_the_registered_probes_raise_no_problem(self):
        self.assertEqual(self.problems(), [])

    def test_another_split_model_or_group_is_a_problem(self):
        for field, value in (('splits_sha256', 'e' * 64), ('model_sha256', 'n' * 64), ('status', 'FAILED'),
                             ('zero_compensation_equals_base', False)):
            receipts = self.receipts()
            receipts['fit'][field] = value
            self.assertEqual(len(self.problems(receipts)), 1, field)
        receipts = self.receipts()
        receipts['cal']['probe']['group'] = 'fit'
        self.assertIn('probed another group', ' '.join(self.problems(receipts)))

    def test_the_probed_rows_are_the_captured_rows_of_the_group_and_no_other(self):
        receipts = self.receipts()
        receipts['fit']['probe']['row_keys'] = self.fit[:-1]
        self.assertTrue(any('did not probe exactly' in p for p in self.problems(receipts)))
        receipts = self.receipts()
        receipts['cal']['probe']['row_keys'] = self.cal + [self.fit[0]]
        joined = ' '.join(self.problems(receipts))
        self.assertIn('shares rows with the other probe', joined)
        self.assertIn('did not probe exactly', joined)

    def test_other_parameters_or_a_missing_state_is_a_problem(self):
        receipts = self.receipts()
        receipts['fit']['parameters']['rank'] = 16
        self.assertIn('probed other parameters', ' '.join(self.problems(receipts)))
        receipts = self.receipts()
        del receipts['cal']['states']['seeded']
        self.assertIn('lacks a state', ' '.join(self.problems(receipts)))

    def test_the_first_worker_named_its_group_by_its_phase(self):
        receipts = self.receipts()
        del receipts['fit']['probe']['group']                     # the receipt of the fit batch at db2f5d46
        self.assertEqual(self.problems(receipts), [])
        receipts['fit']['phase'] = 'cal_gradient'
        self.assertIn('probed another group', ' '.join(self.problems(receipts)))


class LayoutTests(unittest.TestCase):
    def toy(self, folder):
        rng, sources, receipts = np.random.default_rng(3), {}, {}
        for group in analyze.BATCHES:
            own = Path(folder) / group
            own.mkdir()
            directions = ['my-zh', 'zh-my', 'my-zh', 'zh-my']
            receipt = {'probe': {'row_keys': ['%02d' % i for i in range(4)]}, 'states': {}}
            for state in analyze.STATES:
                G = (rng.standard_normal((4, 131072)) * 0.01).astype(np.float32)
                if state == 'zero_up':
                    G[:, :65536] = 0.0                           # no down gradient while the up projections are zero
                np.save(own / ('%s.npy' % state), G)
                per = {}
                for d in analyze.DIRECTIONS:
                    summed = G[[i for i, x in enumerate(directions) if x == d]].sum(0)
                    per[d] = {'per_layer_gradient_norm': {str(layer): float(np.linalg.norm(summed[a:a + 32768]))
                                                          for a, layer in zip((0, 32768, 65536, 98304), (3, 8, 15, 31))}}
                receipt['states'][state] = {'gradients_file': '%s.npy' % state,
                                            'losses': [{'direction': x} for x in directions], 'by_direction': per}
            sources[group], receipts[group] = own, receipt
        return rng, sources, receipts

    def test_the_parameter_order_is_read_from_the_raw_files(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            rng, sources, receipts = self.toy(folder)
            facts, ok = analyze.layout(sources, receipts)
            self.assertTrue(ok)
            self.assertEqual((facts['fit']['zero_up']['down_moves'], facts['fit']['zero_up']['up_moves']),
                             (False, True))
            self.assertTrue(facts['cal']['seeded']['down_moves'] and facts['cal']['seeded']['up_moves'])
            self.assertTrue(facts['fit']['zero_up']['receipt_blocks_reproduced']['zh-my'])
            G = rng.standard_normal((4, 131072)).astype(np.float32)
            G[:, 65536:] = 0.0                                    # the other half at rest: not the zero start
            np.save(sources['fit'] / 'zero_up.npy', G)
            facts, ok = analyze.layout(sources, receipts)
            self.assertFalse(ok)
            self.assertEqual((facts['fit']['zero_up']['down_moves'], facts['fit']['zero_up']['up_moves']), (True, False))


class RecordTests(unittest.TestCase):
    def test_the_experience_record_is_complete_and_reads_the_zero_up_state(self):
        decision = analyze.decide(states())
        batches = {group: {'states': {name: {'seconds': 10.0} for name in analyze.STATES}} for group in analyze.BATCHES}
        batches['fit']['probe'] = {'supervised_tokens': {'my-zh': 1000, 'zh-my': 3000}}
        result = {'direction_gradient': {'decision': decision, 'batches': batches},
                  'groups': {g: {'rows': n} for g, n in (('fit', 300), ('cal', 120), ('dev_probe', 180))},
                  'components': {'count': 195}, 'dedup_audit': {'cross_group_links_total': 0},
                  'dataset': {'train_sha256': 't' * 64}, 'splits_sha256': 'd' * 64, 'checks_failed': [], 'seconds': 2.0}
        record = analyze.experience_record(result, 'c' * 40)
        self.assertEqual(tuple(record), r8_common.EXPERIENCE_FIELDS)
        text = r8_common.experience(record)
        self.assertIn('fit 0.7000, cal 0.6000', text)
        self.assertIn('zh-my rows carry 3.0 times the supervised tokens', text)
        self.assertIn('cosine between the two direction gradients on the zero_up state: fit 0.1000, cal 0.1000', text)
        self.assertIn('sentence-mean reading: my-zh share fit 0.300, cal 0.400', text)
        failed = dict(result, checks_failed=['probe_identity'])
        self.assertIn('checks not passed', r8_common.experience(analyze.experience_record(failed, 'c' * 40)))


if __name__ == '__main__':
    unittest.main()
