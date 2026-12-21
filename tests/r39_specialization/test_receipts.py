"""R39-DENSE-R1: the receipt of a node that counts is the one recorded last; a rerun writes another name."""
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402


class Receipts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_first_receipt_keeps_its_name_and_a_rerun_takes_another(self):
        first = {'node': 'K01', 'status': 'BLOCKED', 'recorded_at': '2026-12-20T12:00:00Z', 'n': 1}
        self.assertEqual(common.write_receipt('K01', first, results=self.root),
                         common.sha256_file(self.root / 'K01' / 'receipt.json'))
        again = {'node': 'K01', 'status': 'PASS', 'recorded_at': '2026-12-21T12:00:00Z', 'n': 2}
        digest = common.write_receipt('K01', again, 'resume', results=self.root)
        name = 'receipt-resume-%s.json' % common.sha(common.canonical(again))[:12]
        self.assertEqual(digest, common.sha256_file(self.root / 'K01' / name))
        self.assertEqual(sorted(p.name for p in (self.root / 'K01').iterdir()), [name, 'receipt.json'])
        with self.assertRaises(FileExistsError):                                 # the same rerun is not written twice
            common.write_receipt('K01', again, 'resume', results=self.root)
        value, path, pinned = common.current_receipt('K01', self.root)
        self.assertEqual((value, path.name, pinned), (again, name, digest))
        self.assertEqual(common.current_receipt('L99', self.root), (None, None, None))
        later = {'node': 'K01', 'status': 'PASS', 'recorded_at': '2026-12-21T12:00:00Z', 'n': 3}
        common.write_receipt('K01', later, 'route', results=self.root)        # the same second: the name decides
        self.assertEqual(common.current_receipt('K01', self.root)[0]['n'], 3)
        (self.root / 'K01' / 'receipt-x.json').write_text('{"node": "K02"}', encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError, 'mismatch'):
            common.current_receipt('K01', self.root)


if __name__ == '__main__':
    unittest.main()
