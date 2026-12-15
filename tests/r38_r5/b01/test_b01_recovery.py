import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
for rel in ('scripts/r38_r4/l02', 'scripts/r38_r5/b01'):
    sys.path.insert(0, str(ROOT / rel))

import b01_worker

TRAINED_BY = 'aed768028e74e52be96aed7f987e2e46fb7d8cb9'
WORKER = '0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f'
CHECKPOINT = b'checkpoint-bytes'
DRIVER = (b01_worker.HERE / 'b01_driver.py').read_bytes()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def args(**extra):
    base = {'phase': 'train', 'step': 128, 'train_batch': '', 'resume_from': ''}
    return SimpleNamespace(**dict(base, **extra))


class RecoveryTests(unittest.TestCase):
    """A training chain that dies (lease timeout) leaves verified checkpoints but no worker
    receipt. The next chain may continue from them, authenticated by the reload record the
    driver wrote, and only with byte-identical training code."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(b01_worker, 'ROOT', Path(tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.root = Path(tmp.name)
        self.source = self.root / 'r38-r5-b01-train-v6'
        self.arm = self.source / 'run' / 'B01'
        self.arm.mkdir(parents=True)
        (self.arm / '096.pt').write_bytes(CHECKPOINT)
        self.chain_path = self.source.with_name(self.source.name + '.chain_receipt.json')
        self.chain = {'batch': self.source.name, 'phase': 'train',
                      'status': 'CHAIN_FAILED_NO_REPLAY', 'return_code': 124,
                      'source_commit': TRAINED_BY}
        self.reload = {'status': 'VERIFIED', 'arm': 'B01', 'step': 96,
                       'checkpoint_path': '096.pt', 'checkpoint_sha256': sha(CHECKPOINT),
                       'adapter_identity': 'a' * 64, 'optimizer_state_verified': True}
        self.resume = args(resume_from='r38-r5-b01-train-v6', resume_step=96,
                           source_commit=WORKER, train_batch='r38-r5-b01-train-v7')

    def write(self, path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    def deploy(self, commit, changed=None, driver=None):
        """The deployed source of the commit that trained the checkpoint. `changed` marks a
        module with different bytes; `driver` replaces the driver file."""
        deployed = self.root / ('r38-r5-b01-source-' + commit[:8]) / 'scripts' / 'r38_r5' / 'b01'
        deployed.mkdir(parents=True)
        for name in b01_worker.TRAINING_CODE:
            data = (b01_worker.HERE / name).read_bytes()
            (deployed / name).write_bytes(data + b'\n# changed\n' if name == changed else data)
        (deployed / 'b01_driver.py').write_bytes(
            driver if driver is not None else (b01_worker.HERE / 'b01_driver.py').read_bytes())

    def test_terminal_chain_reads_its_worker_receipt(self):
        self.write(self.source / 'worker_receipt.json', {
            'phase': 'train', 'source_commit': TRAINED_BY, 'checkpoints': [
                {'step': 96, 'path': '096.pt', 'sha256': sha(CHECKPOINT),
                 'adapter_identity': 'a' * 64, 'reload_verified': True}]})
        same = b01_worker.resolved_resume(
            SimpleNamespace(**dict(self.resume.__dict__, source_commit=TRAINED_BY)))
        self.assertEqual(same[1], TRAINED_BY)
        self.assertEqual((same[0]['path'], same[0]['sha256']), (self.arm / '096.pt', sha(CHECKPOINT)))
        self.assertEqual(same[0]['evidence'], 'WORKER_RECEIPT')
        with self.assertRaisesRegex(RuntimeError, 'not a training batch of this source commit'):
            b01_worker.resolved_resume(self.resume)

    def test_interrupted_chain_resumes_from_its_reload_evidence(self):
        self.write(self.chain_path, self.chain)
        self.write(self.arm / 'reload-096.json', self.reload)
        self.deploy(TRAINED_BY)
        resume, trained_by = b01_worker.resolved_resume(self.resume)
        self.assertEqual(trained_by, TRAINED_BY)  # the checkpoint keeps its training identity
        self.assertEqual(resume, {'path': self.arm / '096.pt', 'sha256': sha(CHECKPOINT),
                                  'evidence': 'RELOAD_RECORD_OF_INTERRUPTED_CHAIN'})
        checkpoint, record = b01_worker.trained_checkpoint(
            args(phase='generate', step=96, resume_from='r38-r5-b01-train-v6'))
        self.assertEqual(checkpoint, self.arm / '096.pt')
        self.assertEqual((record['source_commit'], record['reload_verified']), (TRAINED_BY, True))

    def test_interrupted_chain_needs_identical_training_code(self):
        self.write(self.chain_path, self.chain)
        self.write(self.arm / 'reload-096.json', self.reload)
        refused = 'not a training batch of this source commit'
        with self.assertRaisesRegex(RuntimeError, refused):
            b01_worker.resolved_resume(self.resume)  # nothing deployed of that commit
        for changed, driver in (
                ('adapter.py', None), ('model.py', None),
                (None, DRIVER.replace(b'MAX_GRAD_NORM = 1.0', b'MAX_GRAD_NORM = 0.5'))):
            self.deploy(TRAINED_BY, changed=changed, driver=driver)
            with self.assertRaisesRegex(RuntimeError, refused):
                b01_worker.resolved_resume(self.resume)
            shutil.rmtree(self.root / ('r38-r5-b01-source-' + TRAINED_BY[:8]))
        # Comments, generation code and the resume authentication may differ from the
        # interrupted commit: none of them computes a training step.
        for driver in (DRIVER + b'\n# a comment\n',
                       DRIVER.replace(b'    target = Path(target)\n',
                                      b'    target = Path(target)\n    print("margin code")\n'),
                       DRIVER.replace(b"raise RuntimeError('resume checkpoint hash drift')",
                                      b"raise RuntimeError('changed message')")):
            self.deploy(TRAINED_BY, driver=driver)
            resume, trained_by = b01_worker.resolved_resume(self.resume)
            self.assertEqual((resume['sha256'], trained_by), (sha(CHECKPOINT), TRAINED_BY))
            shutil.rmtree(self.root / ('r38-r5-b01-source-' + TRAINED_BY[:8]))
        self.deploy('1199999999999999999999999999999999999999')  # another commit is irrelevant
        with self.assertRaisesRegex(RuntimeError, refused):
            b01_worker.resolved_resume(self.resume)

    def test_evidence_must_match_the_file_and_an_ended_chain(self):
        self.write(self.arm / 'reload-096.json', self.reload)
        with self.assertRaisesRegex(RuntimeError, 'interrupted chain'):  # chain still reserved
            b01_worker.resolved_resume(self.resume)
        self.write(self.chain_path, dict(self.chain, status='CONTROLLER_RESERVED'))
        with self.assertRaisesRegex(RuntimeError, 'interrupted chain'):
            b01_worker.resolved_resume(self.resume)
        self.write(self.chain_path, self.chain)
        (self.arm / '096.pt').write_bytes(b'other-bytes')
        with self.assertRaisesRegex(RuntimeError, 'does not match'):
            b01_worker.resolved_resume(self.resume)
        (self.arm / '096.pt').write_bytes(CHECKPOINT)
        self.write(self.arm / 'reload-096.json', dict(self.reload, optimizer_state_verified=False))
        with self.assertRaisesRegex(RuntimeError, 'does not match'):
            b01_worker.resolved_resume(self.resume)
        with self.assertRaisesRegex(RuntimeError, 'interrupted chain at step 64'):
            b01_worker.checkpoint_record(self.source, 64)  # no checkpoint at another step

    def test_batch_identity(self):
        self.assertEqual(b01_worker.resolve_batch(args()), b01_worker.TRAIN_BATCH)
        self.assertEqual(b01_worker.resolve_batch(self.resume), 'r38-r5-b01-train-v7')
        self.assertEqual(b01_worker.resolve_batch(args(phase='generate', step=64)),
                         'r38-r5-b01-generate-v2-s064')
        self.assertEqual(b01_worker.resolve_batch(args(phase='kvcheck')), b01_worker.KVCHECK_BATCH)
        for bad in (args(train_batch='r38-r5-b01-train-v7'),  # a fresh run keeps the fixed name
                    args(phase='generate', step=64, train_batch='r38-r5-b01-train-v7'),
                    SimpleNamespace(**dict(self.resume.__dict__, train_batch='r38-r5-b01-kvcheck-v9'))):
            with self.assertRaises(SystemExit):
                b01_worker.resolve_batch(bad)


if __name__ == '__main__':
    unittest.main()
