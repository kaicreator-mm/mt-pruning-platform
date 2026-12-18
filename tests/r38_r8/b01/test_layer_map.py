"""R38-R8 B01: the position classes, the subset table and the comparison with the R7 reading.
The worker itself runs on the V100 inside the lease; these helpers are numpy or plain Python."""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r8/b01', 'scripts/r38_r8/a01', 'scripts/r38_r7', 'scripts/r38_r7/a01',
           'scripts/r38_r7/a03', 'scripts/r38_r7/b02', 'scripts/r38_r7/b01', 'scripts/r38_r6_1', 'scripts/r38_r6/b01',
           'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

spec = importlib.util.spec_from_file_location('_r8_b01_layer_map', str(ROOT / 'scripts/r38_r8/b01/layer_map.py'))
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def errors(value):
    return {'E_' + arm: value for arm in worker.ARMS}


def measured(value):
    """What the worker measures, with the class level."""
    return {name: {d: {'all': errors(value)} for d in worker.DIRECTIONS + ('both',)} for name in worker.SPLITS}


def reading(value):
    """What the R7 reading recorded, without the class level."""
    return {name: {d: errors(value) for d in worker.DIRECTIONS + ('both',)} for name in worker.SPLITS}


class HelperTests(unittest.TestCase):
    def test_every_position_gets_its_class(self):
        meta = [{'predicts_response': [False, False, True, True, True]},
                {'predicts_response': [False, True, True, True, True]}]
        self.assertEqual(worker.classes_of(meta),
                         ['prompt', 'prompt', 'first_response', 'later_response', 'later_response',
                          'prompt', 'first_response', 'later_response', 'later_response', 'later_response'])

    def test_the_cells_cover_every_split_direction_and_class(self):
        split = np.asarray(['fit', 'fit', 'validation', 'validation'], dtype=object)
        direction = np.asarray(['my-zh', 'zh-my', 'my-zh', 'zh-my'], dtype=object)
        classes = ['prompt', 'first_response', 'later_response', 'later_response']
        table = worker.cells(split, direction, classes)
        self.assertEqual(sorted(table), ['all', 'fit', 'validation'])
        self.assertEqual(table['fit']['both']['all'].tolist(), [True, True, False, False])
        self.assertEqual(table['fit']['zh-my']['all'].tolist(), [False, True, False, False])
        self.assertEqual(table['fit']['zh-my']['first_response'].tolist(), [False, True, False, False])
        self.assertEqual(table['fit']['my-zh']['later_response'].tolist(), [False] * 4)
        self.assertEqual(table['all']['both']['later_response'].tolist(), [False, False, True, True])
        self.assertEqual(sum(int(table['all']['both'][c].sum()) for c in worker.CLASSES[1:]), 4)

    def test_the_comparison_with_the_capture_reads_every_error(self):
        self.assertEqual(worker.compare_with_capture(measured(0.4), {'by_split': reading(0.4)}), 0.0)
        capture = {'by_split': reading(0.4)}
        mine = measured(0.4)
        mine['validation']['zh-my']['all']['E_student'] = 0.4005
        self.assertAlmostEqual(worker.compare_with_capture(mine, capture), 0.0005)
        self.assertGreater(worker.compare_with_capture(mine, capture), worker.REUSE_TOLERANCE)

    def test_every_attribute_of_a_known_module_resolves(self):
        """The GPU path cannot run here; a module attribute that does not exist is still caught
        before a lease is taken."""
        import capture
        sys.path.insert(0, str(ROOT / 'tests/r38_r8'))
        import test_static_names
        known = {'r7': worker.r7, 'r8_common': worker.r8_common, 'common': worker.common, 'np': np,
                 'r8_capture': capture, 'b02_schedule': worker.b02_schedule, 'b02_worker': worker.b02_worker}
        self.assertEqual(test_static_names.attribute_errors(Path(worker.__file__).read_text(encoding='utf-8'), known), [])

    def test_the_batch_the_lease_and_the_forwarded_arguments(self):
        args = worker.build_parser().parse_args(['controller', '--source-commit', 'c', '--phase', 'layer-map'])
        self.assertEqual(worker.resolve_batch(args), 'r38-r8-b01-layermap-v1')
        self.assertEqual(worker.forward(args), ['--phase', 'layer-map', '--version', '1', '--dataset-version', '1'])
        self.assertEqual(worker.LEASE, (45, 2700))
        self.assertEqual(worker.CAPTURED, (3, 8, 15, 31))
        self.assertEqual(worker.ARMS, ('student', 'student_routing_teacher_functions', 'teacher_routing_retained'))


if __name__ == '__main__':
    unittest.main()
