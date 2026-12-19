"""Every R38-R8 script that a queue or a hand invokes with `python -I -B` must start cleanly.

Isolated mode leaves the script's directory off the import path: a script that imports a
sibling module without putting its own directory on the path fails only there (the first V100
run of the A01 audit did). Each entry is started without arguments from a neutral working
directory: it must print its usage (argparse exit 2 or SystemExit 1) and never a traceback.
The R7 controller forwards a worker's arguments itself, so every controller command a queue
issues is also parsed by the worker's own parser before anything reaches the lease.
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import r8_common  # noqa: E402

# scripts with a command line; host_readback.py takes no arguments and is run by hand with a
# redirect, so it is covered by its own unit tests
ENTRIES = (
    'scripts/r38_r8/r00/baseline.py',
    'scripts/r38_r8/a01/capture_audit.py',
    'scripts/r38_r8/a02/gradient_worker.py',
    'scripts/r38_r8/a02/gradient_analyze.py',
    'scripts/r38_r8/a03/evaluation_freeze.py',
    'scripts/r38_r8/d01/proxy.py',
    'scripts/r38_r8/d02/routing.py',
    'scripts/r38_r8/d03/experts.py',
    'scripts/r38_r8/b01/layer_map.py',
    'scripts/r38_r8/b01/report.py',
    'scripts/r38_r8/n01/coverage.py',
    'scripts/r38_r8/n02/not_released.py',
    'scripts/r38_r8/b02/choose_layers.py',
    'scripts/r38_r8/b02/prefix_worker.py',
    'scripts/r38_r8/b02/analyze.py',
    'scripts/r38_r8/l01/loop_gate_worker.py',
    'scripts/r38_r8/l01/loop_reading.py',
    'scripts/r38_r8/l01/screen_worker.py',
    'scripts/r38_r8/l01/screen_reading.py',
    'scripts/r38_r8/l02/not_opened.py',
    'scripts/r38_r8/p01/runtime_worker.py',
    'scripts/r38_r8/p01/runtime_report.py',
    'scripts/r38_r8/p02/compatibility.py',
    'scripts/r38_r8/x01/selection.py',
    'scripts/r38_r8/q01/independent.py',
    'scripts/r38_r8/q02/native.py',
    'scripts/r38_r8/z01/final.py',
)
NEEDS_NUMPY = ('scripts/r38_r8/d01/proxy.py', 'scripts/r38_r8/d02/routing.py', 'scripts/r38_r8/d03/experts.py',
               'scripts/r38_r8/b02/analyze.py')

# (worker, controller arguments after the source commit, batch the controller reserves)
QUEUE_COMMANDS = (
    ('scripts/r38_r8/a02/gradient_worker.py',
     '--phase gradient --version 1 --splits-sha256 %s --grouped' % ('a' * 64), 'r38-r8-a02-gradient-v1'),
    ('scripts/r38_r8/a02/gradient_worker.py',
     '--phase cal_gradient --version 1 --splits-sha256 %s --grouped' % ('a' * 64), 'r38-r8-a02-calgradient-v1'),
    ('scripts/r38_r8/b01/layer_map.py', '--phase layer-map --version 1 --dataset-version 1 --grouped',
     'r38-r8-b01-layermap-v1'),
    ('scripts/r38_r8/b02/prefix_worker.py',
     '--phase prefix --version 1 --dataset-version 1 --selection-version 1 --grouped', 'r38-r8-b02-prefix-v1'),
    ('scripts/r38_r8/l01/loop_gate_worker.py', '--phase check --version 1 --dataset-version 1 --grouped',
     'r38-r8-l01-check-v1'),
    ('scripts/r38_r8/l01/loop_gate_worker.py',
     '--phase train --version 1 --module shared-trainable --dataset-version 1 --check-version 1 --grouped',
     'r38-r8-l01-train-shared-trainable-v1'),
    ('scripts/r38_r8/p01/runtime_worker.py', '--phase runtime --version 1 --build-version 1', 'r38-r8-p01-runtime-v1'),
    ('scripts/r38_r8/l01/screen_worker.py', '--phase smoke --version 1 --grouped', 'r38-r8-l01-screen-smoke-v1'),
    ('scripts/r38_r8/l01/screen_worker.py', '--phase screen --version 1 --module L5-trainable --shard 1 --grouped',
     'r38-r8-l01-screen-L5-trainable-s1-v1'),
    ('scripts/r38_r8/l01/screen_worker.py', '--phase off --version 1 --module direct-trainable --shard 0 --grouped',
     'r38-r8-l01-screen-off-direct-s0-v1'),
)


class IsolatedEntryTests(unittest.TestCase):
    def test_every_entry_starts_without_a_traceback(self):
        # the isolated interpreter may lack a library a script needs at import (numpy lives in the
        # user site on a Windows host); such an entry is covered where the library is installed
        has_numpy = subprocess.run([sys.executable, '-I', '-c', 'import numpy'], capture_output=True).returncode == 0
        with tempfile.TemporaryDirectory() as folder:
            for entry in ENTRIES:
                if not has_numpy and entry in NEEDS_NUMPY:
                    continue
                with self.subTest(entry=entry):
                    done = subprocess.run([sys.executable, '-I', '-B', str(ROOT / entry)],
                                          capture_output=True, text=True, cwd=folder)
                    output = done.stdout + done.stderr
                    self.assertIn(done.returncode, (1, 2), output[-600:])
                    self.assertNotIn('Traceback', output, output[-600:])


class QueueCommandTests(unittest.TestCase):
    def test_every_queue_command_reaches_its_worker(self):
        for relative, command, batch in QUEUE_COMMANDS:
            with self.subTest(command=command):
                spec = importlib.util.spec_from_file_location('_r8_queue_' + Path(relative).stem, str(ROOT / relative))
                worker = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(worker)
                args = worker.build_parser().parse_args(
                    ['controller', '--source-commit', 'c'] + command.split())
                args.batch = worker.resolve_batch(args)
                self.assertEqual(args.batch, batch)
                self.assertEqual(r8_common.r7.admitted_worker_command(
                    str(ROOT / relative), args.batch, 'c', worker.forward(args)), None)


if __name__ == '__main__':
    unittest.main()
