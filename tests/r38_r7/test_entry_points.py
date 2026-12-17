"""Every script and every command that an R38-R7 queue issues must work before the GPU is used.

The queues run their analyses and controllers with `python -I -B <script>`: isolated mode
leaves the script's directory off the import path, so a script that imports a sibling module
without putting its own directory on the path fails only there. And the controller forwards
the worker's arguments itself: a forwarding defect shows only after the lease is acquired and
consumes the batch identity (r38-r7-b02-profile-v1). The unit tests of the workers had added
`--phase` by hand and hid both. Nothing is imported from torch here.
"""
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/a03', 'scripts/r38_r7/a01', 'scripts/r38_r7/b02',
           'scripts/r38_r7/l01', 'scripts/r38_r7/n01', 'scripts/r38_r7/a02', 'scripts/r38_r6_1',
           'scripts/r38_r6/f01', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import common

ENTRIES = (
    'scripts/r38_r7/n01/analyze_full_prefix.py',
    'scripts/r38_r7/n01/review_full_prefix.py',
    'scripts/r38_r7/n01/full_prefix_worker.py',
    'scripts/r38_r7/a03/analyze_baselines.py',
    'scripts/r38_r7/a03/review_panel.py',
    'scripts/r38_r7/a03/baseline_worker.py',
    'scripts/r38_r7/b02/b02_analyze.py',
    'scripts/r38_r7/b02/review_screen.py',
    'scripts/r38_r7/b02/b02_worker.py',
    'scripts/r38_r7/l01/l01_analyze.py',
    'scripts/r38_r7/l01/l01_worker.py',
)

# The controller command of every queue step, copied from the queue scripts, and the batch it
# reserves. (worker, controller arguments after the source commit, batch)
QUEUE_COMMANDS = (
    ('a03/baseline_worker.py',
     '--phase kvcheck --version 1 --panel-version 1 --grouped', 'r38-r7-a03-kvcheck-v1'),
    ('a03/baseline_worker.py',
     '--phase torch --version 1 --panel-version 1 --kvcheck-version 1 --grouped', 'r38-r7-a03-torch-v1'),
    ('a03/baseline_worker.py',
     '--phase native --version 1 --panel-version 1 --arms T0', 'r38-r7-a03-native-t0-v1'),
    ('a03/baseline_worker.py',
     '--phase native --version 1 --panel-version 1 --arms T1', 'r38-r7-a03-native-t1-v1'),
    ('b02/b02_worker.py', '--phase profile --version 2 --grouped', 'r38-r7-b02-profile-v2'),
    ('b02/b02_worker.py', '--phase check --version 1 --profile-version 2 --grouped', 'r38-r7-b02-check-v1'),
    ('b02/b02_worker.py',
     '--phase train --arm F2 --version 2 --resume-version 1 --profile-version 2 --grouped',
     'r38-r7-b02-train-f2-v2'),
    ('b02/b02_worker.py',
     '--phase train --arm F3 --version 1 --resume-version 0 --profile-version 2 --grouped',
     'r38-r7-b02-train-f3-v1'),
    ('b02/b02_worker.py',
     '--phase train --arm F4 --version 1 --resume-version 0 --profile-version 2 --grouped',
     'r38-r7-b02-train-f4-v1'),
    ('b02/b02_worker.py',
     '--phase generate --version 1 --profile-version 2 --grouped'
     ' --arms F0 F2@64 F3@64 F4@64 F2@32 F3@32 F4@32', 'r38-r7-b02-generate-v1'),
    ('l01/l01_worker.py', '--phase check --version 1 --grouped', 'r38-r7-l01-check-v1'),
    ('l01/l01_worker.py', '--phase train --version 2 --resume-version 1 --grouped', 'r38-r7-l01-train-v2'),
    ('l01/l01_worker.py',
     '--phase generate --version 1 --grouped --arms L0 L1@64 L1@32', 'r38-r7-l01-generate-v1'),
    ('n01/full_prefix_worker.py',
     '--part c --version 3 --panel-version 1 --start-batch r38-r5-b01-train-v8 --start-step 128'
     ' --reuse-batch r38-r7-n01n02-fullprefix-a-v3 --grouped', 'r38-r7-n01n02-fullprefix-c-v3'),
)


def load(relative):
    """The worker module of one file, executed under a private name as the controller does."""
    spec = importlib.util.spec_from_file_location('_queue_command_' + Path(relative).stem.replace('.', '_'),
                                                  str(ROOT / 'scripts/r38_r7' / relative))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class IsolatedEntryTests(unittest.TestCase):
    def test_every_queue_entry_starts_without_a_traceback(self):
        # a neutral working directory: nothing may be imported from where the queue happens to run
        with tempfile.TemporaryDirectory() as folder:
            for entry in ENTRIES:
                with self.subTest(entry=entry):
                    done = subprocess.run([sys.executable, '-I', '-B', str(ROOT / entry)],
                                          capture_output=True, text=True, cwd=folder)
                    output = done.stdout + done.stderr
                    # 1: SystemExit(usage text); 2: argparse rejects the missing mode
                    self.assertIn(done.returncode, (1, 2), output[-600:])
                    self.assertNotIn('Traceback', output, output[-600:])
                    self.assertNotIn('Error', output, output[-600:])


class QueueCommandTests(unittest.TestCase):
    def test_every_queue_command_reaches_its_worker(self):
        for relative, command, batch in QUEUE_COMMANDS:
            with self.subTest(command=command):
                worker = load(relative)
                # the controller's own main: parse, default the lease, reserve the batch identity
                args = worker.build_parser().parse_args(
                    ['controller', '--source-commit', 'c', '--max-minutes', '10', '--timeout-s', '600']
                    + command.split())
                args.batch = worker.resolve_batch(args)
                self.assertEqual(args.batch, batch)
                self.assertEqual(common.admitted_worker_command(
                    str(ROOT / 'scripts/r38_r7' / relative), args.batch, 'c', worker.forward(args)), None)

    def test_a_forwarding_defect_stops_before_the_lease(self):
        worker = load('b02/b02_worker.py')
        args = worker.build_parser().parse_args(
            ['controller', '--source-commit', 'c', '--phase', 'profile', '--version', '2', '--grouped'])
        args.batch = worker.resolve_batch(args)
        path = str(ROOT / 'scripts/r38_r7/b02/b02_worker.py')
        # the arguments the worker forwarded before the fix: no phase
        with self.assertRaises(SystemExit) as stopped:
            common.admitted_worker_command(path, args.batch, 'c', worker.forward(args)[4:])
        self.assertEqual(stopped.exception.code, 2)
        # a phase and version that reserve another batch than the controller holds
        with self.assertRaises(SystemExit) as stopped:
            common.admitted_worker_command(path, 'r38-r7-b02-profile-v1', 'c', worker.forward(args))
        self.assertIn('reserved r38-r7-b02-profile-v1', str(stopped.exception.code))
        with self.assertRaises(SystemExit):
            common.admitted_worker_command(path, args.batch, 'c', ['--phase', 'train', '--version', '2'])


if __name__ == '__main__':
    unittest.main()
