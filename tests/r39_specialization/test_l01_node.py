"""R39-DENSE-R1: the L01 receipt decides the checks of the plan from the numbers of a qualification (l01_node.decided)."""
import copy
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization', HERE.parents[1] / 'scripts' / 'r39_specialization' / 'l01_loop',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import l01_common  # noqa: E402
import l01_node  # noqa: E402

CLOSE = {'max_abs': 0.0, 'mean_abs': 0.0, 'same_argmax': 10, 'positions': 10}


def arm(second_pass, direct_reentry=0.0):
    log = [dict(gradient_output=1.0, gradient_reentry=direct_reentry, loss=2.0)]
    log += [dict(gradient_output=1.0, gradient_reentry=0.5, loss=1.0) for _ in range(59)]
    stream = [dict(output_matrix_norm=0.0, output=0.0, reentry=0.06, reentry_matrix_norm=2.6, step=0,
                        probe_cross_entropy=2.0, first_visit_update=0.98, second_visit_update=1.0),
              dict(output_matrix_norm=0.4, output=0.02, reentry=0.07, reentry_matrix_norm=2.6, step=60,
                        probe_cross_entropy=1.2, first_visit_update=0.98, second_visit_update=1.0)]
    visit = {'keys_against_the_hand': 0.0, 'values_against_the_hand': 0.0, 'keys_against_the_first_visit': 0.5}
    return {
        'start': dict(CLOSE), 'start_with_a_cache': dict(CLOSE),
        'visits': {'entries': 64 if second_pass else 32, 'lengths': [0, 12] if second_pass else [12], 'tokens': 12,
                   'first_visit_equals_the_base': True, 'second': [dict(visit, entry=62), dict(visit, entry=63)] if second_pass else []},
        'paths_test_state': {'mismatches_outside_near_ties': 0}, 'paths_trained_state': {'mismatches_outside_near_ties': 0},
        'trained_against_the_base': {'max_abs': 3.0, 'mean_abs': 0.1, 'same_argmax': 9, 'positions': 10},
        'steps': {'log': log, 'stream': stream, 'frozen_before': [1.0, 2.0], 'frozen_after': [1.0, 2.0], 'actual_updates': 60,
                  'actual_supervised_tokens': 1000, 'rows_trained_on': 64, 'peak_allocated_mib': 8000, 'seconds_a_step': 1.0},
        'reload': dict(CLOSE, window=[30, 2]),
        'cost': {'decode': {'seconds_a_token': 0.038, 'tokens_a_second': 26.0, 'peak_allocated_mib': 3520, 'steps': 64, 'prompt_tokens': 35},
                 'prefill': {'seconds': 0.15, 'peak_allocated_mib': 5706, 'rows': 4, 'tokens': 476}},
        'trainable_parameters': 8388608,
    }


def reading():
    return {'loop': arm(True), 'equal_compute_nonloop': arm(True), 'direct': arm(False, direct_reentry=6.0),
            'off': {'cost': {'decode': {'seconds_a_token': 0.035}, 'prefill': {'seconds': 0.14}},
                   'paths': {'mismatches_outside_near_ties': 0, 'max_abs': 0.14}}}


PLAN = {'window': {'start': 30, 'size': 2},
        'thresholds': {'reload_tolerance': l01_common.RELOAD_TOLERANCE, 'kv_tolerance': l01_common.KV_TOLERANCE,
                       'near_tie_margin': l01_common.MARGIN, 'decoder_cost': l01_common.DECODER_COST,
                       'prefill_cost': l01_common.PREFILL_COST, 'memory_cost': l01_common.MEMORY_COST}}


class Decided(unittest.TestCase):
    def test_a_clean_reading_passes_every_check(self):
        checks, readings, detail = l01_node.decided(reading(), PLAN)
        self.assertEqual(checks, dict.fromkeys(l01_common.CHECKS, True))
        self.assertEqual(detail['cost']['ratios_to_the_base']['loop']['decode'], 0.038 / 0.035)
        self.assertEqual(detail['cost']['analytic']['share_of_the_layer_compute'], 2 / 32)

    def test_one_number_each(self):
        def broken(change):
            arms = reading()
            change(arms)
            return l01_node.decided(arms, PLAN)[0]

        def each(case):
            failed = [name for name, done in case.items() if not done]
            self.assertEqual(len(failed), 1, case)
            return failed[0]

        self.assertEqual(each(broken(lambda a: a['loop']['start'].__setitem__('max_abs', 0.25))), 'init_equals_the_base')
        self.assertEqual(each(broken(lambda a: a['direct']['start_with_a_cache'].__setitem__('same_argmax', 9))), 'init_equals_the_base')
        self.assertEqual(each(broken(lambda a: a['loop']['visits']['second'][1].__setitem__('keys_against_the_hand', 0.5))), 'kv_of_each_logical_visit')
        self.assertEqual(each(broken(lambda a: a['loop']['visits']['second'][0].__setitem__('keys_against_the_first_visit', 0.0))), 'kv_of_each_logical_visit')
        self.assertEqual(each(broken(lambda a: a['equal_compute_nonloop']['visits'].__setitem__('entries', 63))), 'kv_of_each_logical_visit')
        self.assertEqual(each(broken(lambda a: a['direct']['visits'].__setitem__('entries', 34))), 'kv_of_each_logical_visit')
        self.assertEqual(each(broken(lambda a: a['loop']['paths_trained_state'].__setitem__('mismatches_outside_near_ties', 1))), 'incremental_equals_full_prefix')
        self.assertEqual(each(broken(lambda a: a['loop']['steps']['frozen_after'].__setitem__(0, 1.5))), 'non_zero_learnable_state')
        self.assertEqual(each(broken(lambda a: a['loop']['steps']['log'][5].__setitem__('gradient_reentry', 0.0))), 'non_zero_learnable_state')
        self.assertEqual(each(broken(lambda a: a['direct']['steps']['log'][0].__setitem__('gradient_reentry', 0.0))), 'non_zero_learnable_state')
        self.assertEqual(each(broken(lambda a: a['loop']['steps']['log'].__setitem__(slice(-10), [dict(gradient_output=1.0, gradient_reentry=0.5, loss=3.0)] * 10))),
                         'non_zero_learnable_state')
        self.assertEqual(each(broken(lambda a: a['loop']['steps']['stream'][-1].__setitem__('output', 0.0))), 'non_zero_learnable_state')
        self.assertEqual(each(broken(lambda a: a['loop']['reload'].__setitem__('max_abs', 0.5))), 'reload_reproduces')
        self.assertEqual(each(broken(lambda a: a['loop']['cost']['decode'].__setitem__('seconds_a_token', 0.05))), 'cost_is_bounded')
        self.assertEqual(each(broken(lambda a: a['loop']['cost']['prefill'].__setitem__('seconds', 0.2))), 'cost_is_bounded')
        self.assertEqual(each(broken(lambda a: (a['loop']['steps'].__setitem__('peak_allocated_mib', 13000), a['direct']['steps'].__setitem__('peak_allocated_mib', 8000)))),
                         'cost_is_bounded')
        arms = reading()
        arms['loop']['steps']['log'] = copy.deepcopy(arms['loop']['steps']['log'][:1])
        failed = [name for name, done in l01_node.decided(arms, PLAN)[0].items() if not done]
        self.assertEqual(failed, ['non_zero_learnable_state'])       # one step: the mean of the last ten is the first


if __name__ == '__main__':
    unittest.main()
