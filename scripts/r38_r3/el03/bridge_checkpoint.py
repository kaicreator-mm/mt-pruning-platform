"""EL03 CPU-preactivation helper; no admission, dispatch or optimizer restore.

Caller must establish R00, exact role/arm/plan and resource authority first.
Read only an authorized immutable local checkpoint; not a sandbox for hostile files.
"""
import hashlib
import os
import re
import stat
from pathlib import Path

import torch


class CheckpointError(ValueError):
    pass


def _require(ok, message):
    if not ok:
        raise CheckpointError(message)


def read_bridge(path, *, sha256, plan_sha256, arm, width=2048, rank=4,
                max_bytes=16 * 1024 * 1024):
    """Return detached CPU FP32 adapter state only, never predecessor optimizer.

    Expected identity comes from a reviewed, external receipt, not the file.
    Small bounded snapshot avoids hash/load pathname races. No model is loaded.
    """
    for value in (sha256, plan_sha256):
        _require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value),
                 'invalid expected SHA256')
    _require(isinstance(arm, str) and bool(arm), 'missing expected arm')
    _require(type(width) is int and width > 0 and type(rank) is int and rank > 0,
             'invalid geometry')
    _require(type(max_bytes) is int and 0 < max_bytes <= 16 * 1024 * 1024,
             'invalid checkpoint size limit')
    import io
    with Path(path).open('rb') as f:
        info = os.fstat(f.fileno())
        _require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= max_bytes,
                 'checkpoint is not a bounded regular file')
        payload = f.read(max_bytes + 1)
    _require(len(payload) == info.st_size and len(payload) <= max_bytes,
             'checkpoint length mismatch')
    _require(hashlib.sha256(payload).hexdigest() == sha256, 'checkpoint hash mismatch')
    state = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
    _require(isinstance(state, dict) and set(state) ==
             {'plan_sha256', 'arm', 'update', 'adapter', 'optimizer'}, 'checkpoint schema')
    _require(type(state['plan_sha256']) is str and state['plan_sha256'] == plan_sha256,
             'plan mismatch')
    _require(type(state['arm']) is str and state['arm'] == arm, 'arm mismatch')
    _require(type(state['update']) is int and state['update'] == 22, 'not final update22')
    adapter = state['adapter']
    shapes = {'A': (rank, width), 'B': (width, rank), 'g': (width,), 'b': ()}
    _require(isinstance(adapter, dict) and set(adapter) == set(shapes), 'adapter keys')
    result = {}
    for key, shape in shapes.items():
        value = adapter[key]
        _require(type(value) is torch.Tensor and value.layout == torch.strided
                 and value.device.type == 'cpu' and value.dtype == torch.float32
                 and tuple(value.shape) == shape, 'adapter tensor ' + key)
        _require(bool(torch.isfinite(value).all()), 'nonfinite adapter ' + key)
        result[key] = value.detach().clone().contiguous()
    return result


def _self_test():
    import tempfile
    import unittest

    class Tests(unittest.TestCase):
        def setUp(self):
            self.tmp = tempfile.TemporaryDirectory()
            self.addCleanup(self.tmp.cleanup)
            self.path = Path(self.tmp.name) / 'bridge.pt'
            self.state = dict(plan_sha256='a' * 64, arm='fixture', update=22,
                              adapter=dict(A=torch.ones(4, 2048), B=torch.ones(2048, 4),
                                           g=torch.ones(2048), b=torch.tensor(.2)),
                              optimizer={'not_restored': True})

        def load(self, **kw):
            torch.save(self.state, self.path)
            args = dict(sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
                        plan_sha256='a' * 64, arm='fixture')
            args.update(kw)
            return read_bridge(self.path, **args)

        def test_success(self):
            result = self.load()
            self.assertEqual(set(result), {'A', 'B', 'g', 'b'})
            for key in result:
                self.assertTrue(torch.equal(result[key], self.state['adapter'][key]))
                self.assertFalse(result[key].requires_grad)

        def test_hash(self):
            with self.assertRaisesRegex(CheckpointError, 'hash mismatch'):
                self.load(sha256='0' * 64)

        def test_plan(self):
            with self.assertRaisesRegex(CheckpointError, 'plan mismatch'):
                self.load(plan_sha256='b' * 64)

        def test_arm(self):
            with self.assertRaisesRegex(CheckpointError, 'arm mismatch'):
                self.load(arm='other')

        def test_update(self):
            self.state['update'] = 21
            with self.assertRaisesRegex(CheckpointError, 'update22'):
                self.load()

        def test_shape(self):
            self.state['adapter']['A'] = torch.ones(2, 2048)
            with self.assertRaisesRegex(CheckpointError, 'tensor A'):
                self.load()

        def test_dtype(self):
            self.state['adapter']['g'] = torch.ones(2048, dtype=torch.float16)
            with self.assertRaisesRegex(CheckpointError, 'tensor g'):
                self.load()

        def test_nonfinite(self):
            self.state['adapter']['b'] = torch.tensor(float('nan'))
            with self.assertRaisesRegex(CheckpointError, 'nonfinite'):
                self.load()

        def test_extra_key(self):
            self.state['adapter']['extra'] = torch.ones(1)
            with self.assertRaisesRegex(CheckpointError, 'adapter keys'):
                self.load()

        def test_size(self):
            with self.assertRaisesRegex(CheckpointError, 'bounded regular'):
                self.load(max_bytes=1)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == '__main__':
    import sys
    if sys.argv[1:] != ['--self-test']:
        raise SystemExit('Only --self-test is exposed; actual use requires reviewed admission.')
    raise SystemExit(0 if _self_test() else 1)
