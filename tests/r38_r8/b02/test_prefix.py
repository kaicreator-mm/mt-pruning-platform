"""R38-R8 B02: the selection, the worker's pads and oracles, and the reading of a cell.
The forward itself runs on the V100; these helpers are numpy or plain Python."""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))


def load(name, path):
    spec = importlib.util.spec_from_file_location('_r8_b02_' + name, str(ROOT / path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


select = load('select', 'scripts/r38_r8/b02/choose_layers.py')
worker = load('prefix', 'scripts/r38_r8/b02/prefix_worker.py')
analyze = load('analyze', 'scripts/r38_r8/b02/analyze.py')

SPEC = {'resamples': 50, 'seed': 1, 'level': 0.95}
FLAGS = [False] * 4 + [True] * 4


def layer_map(errors):
    # the shape the B01 report writes: r7_splits[split][direction] is the all-class cell
    rows = {'layers': {str(n): {'measured': True, 'r7_splits': {'fit': {d: {'E_student': e, 'positions': 2048}
                                                                        for d in select.DIRECTIONS}}}
                       for n, e in errors}}
    rows['layers']['99'] = {'measured': False, 'reason': 'no mask'}
    return rows


class SelectionTests(unittest.TestCase):
    def test_the_layers_of_the_largest_fit_error(self):
        ranked, score = select.rank_layers(layer_map([(18, 0.5), (9, 0.4), (10, 0.3), (4, 0.2), (7, 0.6), (8, 0.1)]))
        self.assertEqual(ranked, [7, 18, 9, 10])
        self.assertEqual(score[7], 1.2, 'both directions are summed')

    def test_the_rows_are_the_captured_cal_rows_in_capture_order(self):
        captured = [{'row': 'r%d' % n, 'direction': 'my-zh' if n % 2 else 'zh-my', 'positions': list(range(8)),
                     'predicts_response': FLAGS} for n in range(6)]
        chosen = select.select(layer_map([(18, 0.5), (9, 0.4), (10, 0.3), (4, 0.2)]), captured,
                               lambda key: 'cal' if key in ('r1', 'r4') else 'fit')
        self.assertEqual([row['key'] for row in chosen['rows']], ['r1', 'r4'])
        self.assertEqual([row['base'] for row in chosen['rows']], [8, 32], 'the base is the place in the capture')
        self.assertEqual(chosen['layers'], [18, 9, 10, 4])


class WorkerHelperTests(unittest.TestCase):
    def test_the_pad_holds_the_delta_at_the_response_positions(self):
        item = {'predicts_response': FLAGS}
        self.assertEqual(worker.response_offsets(item), [4, 5, 6, 7])
        delta = np.arange(8, dtype=np.float32).reshape(4, 2)
        pad = worker.pad_of(delta, [4, 5, 6, 7], 10, 2)
        self.assertEqual(pad.shape, (1, 10, 2))
        np.testing.assert_array_equal(pad[0, 4:8], delta)
        self.assertEqual(float(pad.sum() - delta.sum()), 0.0)

    def test_the_three_oracles_of_a_row(self):
        pairs = {'target': np.ones((16, 2), np.float32), 'arm_student': np.full((16, 2), 0.25, np.float32),
                 'shared_teacher': np.ones((16, 2), np.float16), 'shared_student': np.full((16, 2), 0.5, np.float16)}
        found = worker.deltas(pairs, 8, [4, 5, 6, 7])
        np.testing.assert_array_equal(found['routed'], np.full((4, 2), 0.75, np.float32))
        np.testing.assert_array_equal(found['shared'], np.full((4, 2), 0.5, np.float32))
        np.testing.assert_array_equal(found['combined'], np.full((4, 2), 1.25, np.float32))
        self.assertEqual(found['routed'][1, 0], pairs['target'][13, 0] - pairs['arm_student'][13, 0])

    def test_the_expert_callable_shifts_only_with_a_pad(self):
        grouped = lambda mlp, value: value * 2  # noqa: E731
        value = np.ones((1, 6, 3), np.float32)

        class Pad:
            def __init__(self, array):
                self.array = array

            def to(self, dtype):
                return self.array

        plain = worker.experts_for(grouped)(None, value)
        np.testing.assert_array_equal(plain, np.full((1, 6, 3), 2.0, np.float32))
        pad = Pad(worker.pad_of(np.ones((2, 3), np.float32), [1, 2], 6, 3))
        moved = worker.experts_for(grouped, pad)(None, value)
        self.assertEqual(float(moved[0, 1, 0]), 3.0)
        self.assertEqual(float(moved[0, 0, 0]), 2.0)


class ReadingTests(unittest.TestCase):
    def test_the_bootstrap_of_a_constant_change(self):
        self.assertEqual(analyze.interval([-0.5] * 6, ['a', 'a', 'b', 'b', 'c', 'c'], SPEC),
                         {'lower': -0.5, 'upper': -0.5})

    def test_the_registered_verdict(self):
        bounds = {'lower': -0.8, 'upper': -0.2}
        self.assertTrue(analyze.verdict(-0.5, bounds, {'0': -0.4, '1': -0.6}, 3, 1)['pass'])
        self.assertEqual(analyze.verdict(0.5, bounds, {'0': -0.4, '1': -0.6}, 3, 1)['failed'], ['mean'])
        self.assertEqual(analyze.verdict(-0.5, {'lower': -0.8, 'upper': 0.2}, {'0': -0.4, '1': -0.6}, 3, 1)['failed'],
                         ['bootstrap'])
        self.assertEqual(analyze.verdict(-0.5, bounds, {'0': 0.4, '1': -0.6}, 3, 1)['failed'], ['halves'])
        self.assertEqual(analyze.verdict(-0.5, bounds, {'0': -0.4, '1': -0.6}, 1, 3)['failed'], ['argmax'])

    def test_a_cell_of_two_directions_and_three_arms(self):
        families = ['f%d' % n for n in range(6)]
        direction_of = ['my-zh', 'zh-my'] * 3
        delta = np.stack([np.full((6, 4), -0.5), np.full((6, 4), 0.5), np.full((6, 4), -0.25)])
        zero_hit = np.ones((6, 4), bool)
        zero_hit[0, 1] = False
        hit = np.stack([zero_hit.copy(), zero_hit.copy(), zero_hit.copy()])
        hit[0, 0, 1] = True
        hit[1, 2, 2] = False
        cells = {'delta': delta, 'hit': hit, 'zero_hit': zero_hit, 'change': np.full((3, 6, 4), 0.1)}
        read = analyze.read_layer(cells, direction_of, families, SPEC, ('routed', 'shared', 'combined'))
        gain = read['my-zh']['routed']
        self.assertEqual((gain['later_response']['positions'], gain['later_response']['mean_change']), (9, -0.5))
        self.assertEqual((gain['later_response']['repairs'], gain['later_response']['regressions']), (1, 0))
        self.assertTrue(gain['later_response']['pass'], gain['later_response'])
        self.assertEqual(gain['first_response']['positions'], 3)
        self.assertEqual(read['my-zh']['shared']['later_response']['failed'],
                         ['mean', 'bootstrap', 'halves', 'argmax'])
        self.assertEqual(read['zh-my']['combined']['later_response']['mean_change'], -0.25)
        self.assertNotIn('pass', read['my-zh']['routed']['first_response'], 'no verdict at the first position')


class AttributeTests(unittest.TestCase):
    def test_every_attribute_of_a_known_module_resolves(self):
        """The forward runs only on the V100; a module attribute that does not exist is caught here."""
        sys.path.insert(0, str(ROOT / 'tests/r38_r8'))
        import test_static_names
        known = {'r8_common': worker.r8_common, 'common': worker.common, 'np': np,
                 'b02_schedule': worker.b02_schedule, 'b02_worker': worker.b02_worker}
        for module in (worker, select, analyze):
            source = Path(module.__file__).read_text(encoding='utf-8')
            self.assertEqual(test_static_names.attribute_errors(source, known), [])


if __name__ == '__main__':
    unittest.main()
