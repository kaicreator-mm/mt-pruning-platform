"""Every R38-R7 script is read by a small static checker: no scope may read an undefined name.

The analyses of R38-R7 run once, on the V100, after hours of GPU work. One of them reached
its first real run with a name that no import defines (`memory_worker` in
analyze_full_prefix.py) and two workers imported modules that their import path did not
hold. pyflakes is installed nowhere in this project; this is the stdlib-only substitute.
"""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import sys

for _p in ('tests/r38_r7',):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import undefined_names

SCRIPTS = sorted((ROOT / 'scripts/r38_r7').rglob('*.py'))


class UndefinedNamesTests(unittest.TestCase):
    def test_checker_sees_what_python_sees(self):
        cases = {
            'x = 1\nprint(x)\n': [],
            'import os as a\na.path; b.path\n': [(2, '<module>', 'b')],
            'def f(a):\n    return a + b\n': [(2, 'f', 'b')],
            'def f():\n    y = 1\n    def g():\n        return y + z\n    return g\n': [(4, 'f.g', 'z')],
            'def f():\n    y = 1\n    class C:\n        y = 2\n        def m(self):\n            return y\n    return C\n': [],
            'def f():\n    outer = range(3)\n    return [i for i in outer], [j for j in outer]\n': [],
            'def f():\n    return [i for i in range(3)], [j for j in i]\n': [(2, 'f', 'i')],
            'print([y := 2, y])\n': [],
            'def f(a, b=1, *c, d=2, **e):\n    return a, b, c, d, e\n': [],
            'def f():\n    x = 1\n    def g(k=x):\n        return k + w\n    return g\n': [(4, 'f.g', 'w')],
            '@deco\nclass C:\n    pass\n': [(1, '<module>', 'deco')],
            'v = [k for k in range(2) if k > q]\n': [(1, '<module>', 'q')],
            'class C:\n    w = 1\n    def m(self):\n        return w\n': [(4, 'C.m', 'w')],
            'def f():\n    if 1:\n        x = 1\n    return x\n    \n': [],
            'try:\n    import a\nexcept ImportError:\n    a = None\nprint(a)\n': [],
            'def f():\n    global g\n    return g\ng = 1\n': [],
            'lambda p: p + r\n': [(1, '<module>.<lambda>', 'r')],
            'def f():\n    x = 1 if c else 2\n    c = 3\n    return x\n': [],
            'with open("x") as handle:\n    handle.read()\n': [],
            'for i in []:\n    pass\nprint(i)\n': [],
            'match 1:\n    case 2 as m:\n        print(m)\n': [],
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(undefined_names.undefined(ast.parse(source)), expected)

    def test_no_script_reads_an_undefined_name(self):
        self.assertTrue(SCRIPTS)
        for path in SCRIPTS:
            with self.subTest(script=str(path.relative_to(ROOT))):
                self.assertEqual(undefined_names.undefined(ast.parse(path.read_text(encoding='utf-8'))), [])


if __name__ == '__main__':
    unittest.main()
