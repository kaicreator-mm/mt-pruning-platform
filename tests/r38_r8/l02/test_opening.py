"""R38-R8 L02: the opening rule reads the B02 reading. Standard library only."""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

spec = importlib.util.spec_from_file_location('_r8_l02', str(ROOT / 'scripts/r38_r8/l02/not_opened.py'))
l02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l02)


class OpeningTests(unittest.TestCase):
    def test_no_passing_cell_closes_l02(self):
        record = l02.open_or_not({'status': 'B02_NO_DOWNSTREAM_GAIN', 'passing_cells': [], 'layers': ['18', '9']})
        self.assertEqual(record['status'], l02.SKIPPED)
        self.assertEqual(record['window_layers'], [15, 16])

    def test_a_passing_cell_opens_l02(self):
        record = l02.open_or_not({'status': 'B02_FIXED_PREFIX_GAIN_FOUND', 'passing_cells': ['layer 15, my-zh, routed'],
                                  'layers': ['15']})
        self.assertEqual(record['status'], l02.OPENED)
        self.assertEqual(record['cells_at_the_window'], ['layer 15, my-zh, routed'])


if __name__ == '__main__':
    unittest.main()
