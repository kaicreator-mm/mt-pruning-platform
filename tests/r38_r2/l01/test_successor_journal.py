import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from successor_boundary import canonical, DEADLINE
from successor_journal import Journal


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'new'
        self.raw = b'synthetic fixture'
        self.identity = {'index':66}
        # Only the journal's call to the separately tested strict metadata helper
        # is mocked: actual production pins cannot be overridden by Journal.
        p = patch('successor_journal.metadata', return_value=self.raw)
        self.mock = p.start()
        self.addCleanup(p.stop)
        self.plan = dict(index=66,slot=67,planned_segments=4,planned_decisions=64,
                         current_request_decisions=0,elapsed=30890,now=DEADLINE-3600)
        self.actual = dict(planned_segments=4,planned_decisions=64,segments=3,decisions=40,terminal=True)

    def create(self):
        return Journal(self.root,self.raw,self.identity,admission_sha='a'*64)

    def test_import_and_seal(self):
        j = self.create()
        self.mock.assert_called_once_with(self.raw,self.identity)
        self.assertEqual((self.root/'imported-request-066.json').read_bytes(),self.raw)
        a = j.reserve(**self.plan)
        c = j.record(attempt_sha=a,seal_sha='b'*64,release_sha='c'*64,**self.actual)
        self.assertEqual((c.completed,c.reserved_requests,c.leases),(66,67,67))
        self.assertTrue((self.root/'067.sealed.json').is_file())
        j.reserve(**(self.plan|dict(index=67,slot=68)))
        self.assertEqual(j.state.reserved_requests,68)

    def test_no_reopen_even_before_attempt(self):
        self.create()
        with self.assertRaises(FileExistsError): self.create()

    def test_pending_refusal_latches(self):
        j=self.create(); a=j.reserve(**self.plan)
        with self.assertRaises(ValueError): j.reserve(**(self.plan|dict(slot=68)))
        with self.assertRaises(ValueError): j.record(attempt_sha=a,seal_sha='b'*64,release_sha='c'*64,**self.actual)
        with self.assertRaises(FileExistsError): self.create()

    def test_attempt_drift(self):
        j=self.create(); a=j.reserve(**self.plan)
        (self.root/'067.attempt.json').write_bytes(b'drift')
        with self.assertRaises(ValueError): j.record(attempt_sha=a,seal_sha='b'*64,release_sha='c'*64,**self.actual)
        self.assertFalse((self.root/'067.sealed.json').exists())
        self.assertTrue(j.poisoned)

    def test_partial_entry_failure_no_reopen(self):
        with patch('successor_journal.exclusive',side_effect=OSError('simulated storage failure')):
            with self.assertRaises(OSError): self.create()
        with self.assertRaises(FileExistsError): self.create()

    def test_preexisting_seal_never_overwritten(self):
        j=self.create();a=j.reserve(**self.plan)
        p=self.root/'067.sealed.json';p.write_bytes(b'existing')
        with self.assertRaises(FileExistsError): j.record(attempt_sha=a,seal_sha='b'*64,release_sha='c'*64,**self.actual)
        self.assertEqual(p.read_bytes(),b'existing')
        self.assertTrue(j.poisoned)

    def test_metadata_failure_no_root(self):
        self.mock.side_effect=ValueError('metadata drift')
        with self.assertRaises(ValueError): self.create()
        self.assertFalse(self.root.exists())

if __name__=='__main__':unittest.main()
