"""R38-R8 N02: the release rule reads the verdicts of the N01 cells. Standard library only."""
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
import sys
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

spec = importlib.util.spec_from_file_location('_r8_n02_release', str(ROOT / 'scripts/r38_r8/n02/not_released.py'))
n02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n02)


def cell(verdict, support=5):
    return {'verdict': verdict, 'support': support, 'dominance': 0.6, 'occurrence': 0.03}


class ReleaseTests(unittest.TestCase):
    def test_no_verified_cell_releases_nothing(self):
        coverage = {'cells': {d: {'grapheme': cell('N01_NO_GAIN_ON_DEV_PROBE'), 'phrase': cell('N01_CLOSED_ON_CAL')}
                              for d in ('my-zh', 'zh-my')}}
        record = n02.release(coverage)
        self.assertEqual((record['status'], record['directions']), (n02.NOT_RELEASED, []))
        self.assertEqual(record['closed']['my-zh'], {'grapheme': 'N01_NO_GAIN_ON_DEV_PROBE', 'phrase': 'N01_CLOSED_ON_CAL'})
        self.assertIn('no direction', record['reason'])

    def test_a_verified_cell_releases_its_direction_with_the_frozen_thresholds(self):
        coverage = {'cells': {'my-zh': {'grapheme': cell(n02.VERIFIED, 3), 'token': cell('N01_NO_GAIN_ON_DEV_PROBE')},
                              'zh-my': {'grapheme': cell('N01_CLOSED_ON_CAL')}}}
        record = n02.release(coverage)
        self.assertEqual(record['status'], n02.RELEASED)
        self.assertEqual(record['directions'], ['my-zh'])
        self.assertEqual(record['frozen'], {'my-zh': {'grapheme': {'support': 3, 'dominance': 0.6, 'occurrence': 0.03}}})
        self.assertEqual(record['closed'], {'zh-my': {'grapheme': 'N01_CLOSED_ON_CAL'}})


if __name__ == '__main__':
    unittest.main()
