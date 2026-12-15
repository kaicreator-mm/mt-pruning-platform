import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
for rel in ('scripts/r38_r4/l02', 'scripts/r38_r5/b01'):
    sys.path.insert(0, str(ROOT / rel))

import l02_worker
import reconcile

BATCH = 'r38-r5-b01-train-v6'
ACQUIRE = {'event': 'acquire', 'batch': BATCH, 'unit': BATCH, 'holder': 'mt-r38r5-b01-local',
           'project': 'mt-pruning-platform', 'kind': 'gpu', 'acquired_utc': '2026-12-15T08:20:15Z'}
RELEASE = {'event': 'release', 'batch': BATCH, 'unit': BATCH, 'rc': 0, 'result': 'success'}


class ReconcileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patcher = mock.patch.object(l02_worker, 'LEASE_DIR', self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.receipt = self.root / (BATCH + '.chain_receipt.json')
        self.claim = self.root / (BATCH + '.controller_claim')
        self.claim.write_text(BATCH + '\n', encoding='utf-8')
        self.receipt.write_text(json.dumps({'batch': BATCH, 'phase': 'train',
                                            'status': 'CONTROLLER_RESERVED',
                                            'source_commit': 'a' * 40}), encoding='utf-8')
        self.boot = time.time() + 3600          # the host came back an hour after the claim
        self.history = ('\n'.join(json.dumps(r) for r in [dict(ACQUIRE, batch='other'), ACQUIRE])
                        + '\n').encode()

    def run_it(self, **changes):
        arguments = dict(receipt_path=self.receipt, claim_path=self.claim, history_raw=self.history,
                         boot=self.boot, unit_active=False, stale_lease={'batch': BATCH})
        arguments.update(changes)
        return reconcile.reconcile(BATCH, **arguments)

    def test_a_rebooted_chain_is_closed_without_touching_its_files(self):
        before = self.claim.read_bytes()
        receipt = self.run_it()
        self.assertEqual((receipt['status'], receipt['interrupted_by']),
                         ('CHAIN_FAILED_NO_REPLAY', 'HOST_REBOOT'))
        on_disk = json.loads(self.receipt.read_bytes())
        self.assertEqual(on_disk['source_commit'], 'a' * 40)   # what recovery authenticates against
        self.assertEqual(on_disk['lease_acquire'], ACQUIRE)
        self.assertEqual(self.claim.read_bytes(), before)
        self.assertFalse((self.root / (BATCH + '.chain_receipt.json.tmp')).exists())
        with self.assertRaisesRegex(SystemExit, 'not a reserved identity'):
            self.run_it()                                     # closed once, never rewritten

    def test_only_a_reboot_after_the_claim_closes_a_chain(self):
        with self.assertRaisesRegex(SystemExit, 'did not reboot'):
            self.run_it(boot=self.claim.stat().st_mtime - 1)
        with self.assertRaisesRegex(SystemExit, 'still active'):
            self.run_it(unit_active=True)
        with self.assertRaisesRegex(SystemExit, 'exactly one unreleased acquire'):
            self.run_it(history_raw=self.history + json.dumps(RELEASE).encode() + b'\n')
        with self.assertRaisesRegex(SystemExit, 'another batch'):
            self.run_it(stale_lease={'batch': 'someone-else'})
        self.assertEqual(json.loads(self.receipt.read_bytes())['status'], 'CONTROLLER_RESERVED')


class ReleaseRefusedTests(unittest.TestCase):
    """A lease request refused before acquisition never ran and frees its identity."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.receipt = self.root / (BATCH + '.chain_receipt.json')
        self.claim = self.root / (BATCH + '.controller_claim')
        self.claim.write_text(BATCH + '\n', encoding='utf-8')
        self.receipt.write_text(json.dumps({
            'batch': BATCH, 'phase': 'kvcheck', 'status': 'CHAIN_FAILED_NO_REPLAY',
            'return_code': 75, 'release': None, 'source_commit': 'a' * 40}), encoding='utf-8')
        refusal = {'event': 'acquire_refused', 'batch': BATCH, 'reasons': 'CPU_BUSY load1=7.53>=6.0'}
        self.history = ('\n'.join(json.dumps(r) for r in [
            dict(ACQUIRE, batch='earlier'), dict(RELEASE, batch='earlier'), refusal]) + '\n').encode()

    def run_it(self, **changes):
        arguments = dict(receipt_path=self.receipt, claim_path=self.claim,
                         run_dir=self.root / BATCH, history_raw=self.history, unit_active=False)
        arguments.update(changes)
        return reconcile.release_refused(BATCH, **arguments)

    def test_a_refused_request_keeps_its_record_and_frees_the_identity(self):
        receipt = self.run_it()
        self.assertEqual(receipt['status'], 'LEASE_REFUSED_RELEASED')
        self.assertEqual(receipt['source_commit'], 'a' * 40)
        self.assertEqual(receipt['lease_refusals'][0]['reasons'], 'CPU_BUSY load1=7.53>=6.0')
        kept = self.root / (BATCH + '.lease_refused.json')
        self.assertEqual(json.loads(kept.read_bytes())['status'], 'LEASE_REFUSED_RELEASED')
        self.assertFalse(self.receipt.exists() or self.claim.exists())

    def test_only_a_refused_request_is_released(self):
        acquire = {'event': 'acquire', 'batch': BATCH, 'unit': BATCH}
        for changes, message in (
                (dict(history_raw=self.history + json.dumps(acquire).encode() + b'\n'), 'only refusals'),
                (dict(history_raw=json.dumps(acquire).encode() + b'\n'), 'only refusals'),
                (dict(unit_active=True), 'ran or is running'),
                (dict(run_dir=self.root), 'ran or is running')):
            with self.assertRaisesRegex(SystemExit, message):
                self.run_it(**changes)
        self.receipt.write_text(json.dumps({
            'batch': BATCH, 'phase': 'kvcheck', 'status': 'CHAIN_FAILED_NO_REPLAY',
            'return_code': 4, 'release': None}), encoding='utf-8')
        with self.assertRaisesRegex(SystemExit, 'not a refused lease request'):
            self.run_it()                                    # a real failure keeps its identity
        self.assertTrue(self.receipt.exists() and self.claim.exists())


if __name__ == '__main__':
    unittest.main()
