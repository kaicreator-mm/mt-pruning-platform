"""Every R38-R8 script is read by the R38-R7 static checker: no scope may read an undefined name.

The R7 analyses ran once, on the V100, after hours of GPU work; one reached its first real run
with a name that no import defines. pyflakes is installed nowhere in this project; the stdlib
substitute of R7 (`tests/r38_r7/undefined_names.py`) is reused unchanged.
"""
import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('tests/r38_r7',):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import undefined_names

SCRIPTS = sorted((ROOT / 'scripts/r38_r8').rglob('*.py'))


class UndefinedNamesTests(unittest.TestCase):
    def test_no_script_reads_an_undefined_name(self):
        self.assertTrue(SCRIPTS)
        for path in SCRIPTS:
            with self.subTest(script=str(path.relative_to(ROOT))):
                self.assertEqual(undefined_names.undefined(ast.parse(path.read_text(encoding='utf-8'))), [])


if __name__ == '__main__':
    unittest.main()
