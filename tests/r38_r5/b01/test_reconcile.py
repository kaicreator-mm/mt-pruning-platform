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


if __name__ == '__main__':
    unittest.main()
