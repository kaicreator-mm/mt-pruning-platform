"""Torch-free L02 controller identities and real-check receipt validation."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r6_1', 'scripts/r38_r6/f01', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01'):
    sys.path.insert(0, str(ROOT / _p))

import analyze_run
import importlib.util
import l02_rows

spec = importlib.util.spec_from_file_location('r61_l02_worker', ROOT / 'scripts/r38_r6_1/l02_worker.py')
l02_worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l02_worker)


class WorkerTests(unittest.TestCase):
    def test_controller_import_has_no_torch(self):
        self.assertNotIn('torch', sys.modules)

    def test_batch_identities(self):
        for phase, expected in (('check', 'r38-r6-1-l02-check-v1'),
                                ('train', 'r38-r6-1-l02-train-v1'),
                                ('generate', 'r38-r6-1-l02-generate-v1')):
            self.assertEqual(l02_worker.resolve_batch(SimpleNamespace(phase=phase, version=1)), expected)

    def test_terminal_real_check_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = l02_worker.ROOT
            l02_worker.ROOT = Path(tmp)
            try:
                source = Path(tmp) / 'r38-r6-1-l02-check-v1'
                source.mkdir()
                report = {'config_sha256': l02_rows.config_sha256()}
                (source / 'check.json').write_text(json.dumps(report), encoding='utf-8')
                receipt = {'status': 'L02_CHECK_PASS', 'start_checkpoint_sha256': 'start',
                           'check_sha256': analyze_run.sha(source / 'check.json')}
                (source / 'worker_receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
                chain = {'status': 'CHAIN_TERMINAL', 'worker_receipt_sha256': 'receipt'}
                (Path(tmp) / 'r38-r6-1-l02-check-v1.chain_receipt.json').write_text(
                    json.dumps(chain), encoding='utf-8')
                self.assertEqual(l02_worker.validated_check(1, 'start')['receipt_sha256'], 'receipt')
                with self.assertRaisesRegex(RuntimeError, 'has not passed'):
                    l02_worker.validated_check(1, 'start', 'wrong-source')
                receipt['status'] = 'L02_CHECK_FAILED'
                (source / 'worker_receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
                with self.assertRaisesRegex(RuntimeError, 'has not passed'):
                    l02_worker.validated_check(1, 'start')
            finally:
                l02_worker.ROOT = old


if __name__ == '__main__':
    unittest.main()
