"""Every script and every command that an R38-R7 queue issues must work before the GPU is used.

The queues run their analyses and controllers with `python -I -B <script>`: isolated mode
leaves the script's directory off the import path, so a script that imports a sibling module
without putting its own directory on the path fails only there. And the controller forwards
the worker's arguments itself: a forwarding defect shows only after the lease is acquired and
consumes the batch identity (r38-r7-b02-profile-v1). The unit tests of the workers had added
`--phase` by hand and hid both. Nothing is imported from torch here.
"""
import ast
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/a03', 'scripts/r38_r7/a01', 'scripts/r38_r7/b02',
           'scripts/r38_r7/b03', 'scripts/r38_r7/b01', 'scripts/r38_r7/l01', 'scripts/r38_r7/n01',
           'scripts/r38_r7/a02', 'scripts/r38_r6_1',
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
    'scripts/r38_r7/b01/same_state_analyze.py',
    'scripts/r38_r7/b01/same_state_direction.py',
    'scripts/r38_r7/b01/same_state_worker.py',
    'scripts/r38_r7/b02/b02_analyze.py',
    'scripts/r38_r7/b02/review_screen.py',
    'scripts/r38_r7/b02/b02_worker.py',
    'scripts/r38_r7/b02/routed_tokens.py',
    'scripts/r38_r7/b03/candidate_build.py',
    'scripts/r38_r7/b03/candidate_worker.py',
    'scripts/r38_r7/b03/candidate_analyze.py',
    'scripts/r38_r7/l01/l01_analyze.py',
    'scripts/r38_r7/l01/l01_worker.py',
)

# The controller command of every queue step, copied from the queue scripts, and the batch it
# reserves. The A03 chain and the B02 profile run as version 3 and the B02 check as version 2:
# earlier identities failed technically (argument forwarding, missing import paths, a missing
# receipt file, a cached-decoder validation that ran out of memory).
QUEUE_COMMANDS = (
    ('a03/baseline_worker.py',
     '--phase kvcheck --version 3 --panel-version 1 --grouped', 'r38-r7-a03-kvcheck-v3'),
    ('a03/baseline_worker.py',
     '--phase torch --version 3 --panel-version 1 --arms S0 --rows screen --grouped',
     'r38-r7-a03-torch-s0-screen-v3'),
    ('a03/baseline_worker.py',
     '--phase torch --version 3 --panel-version 1 --arms S1 --rows rest-a --grouped',
     'r38-r7-a03-torch-s1-rest-a-v3'),
    ('a03/baseline_worker.py',
     '--phase native --version 3 --panel-version 1 --arms T0', 'r38-r7-a03-native-t0-v3'),
    ('a03/baseline_worker.py',
     '--phase native --version 3 --panel-version 1 --arms T1', 'r38-r7-a03-native-t1-v3'),
    ('b02/b02_worker.py', '--phase profile --version 3 --grouped', 'r38-r7-b02-profile-v3'),
    ('b02/b02_worker.py', '--phase check --version 2 --profile-version 3 --grouped', 'r38-r7-b02-check-v2'),
    ('b02/b02_worker.py',
     '--phase train --arm F2 --version 2 --resume-version 1 --profile-version 3 --check-version 2 --grouped',
     'r38-r7-b02-train-f2-v2'),
    ('b02/b02_worker.py', '--phase check --version 4 --profile-version 3 --grouped',
     'r38-r7-b02-check-v4'),
    ('b02/b02_worker.py',
     '--phase train --arm F3 --version 2 --resume-version 0 --profile-version 3 --check-version 4 --grouped',
     'r38-r7-b02-train-f3-v2'),
    ('b02/b02_worker.py',
     '--phase train --arm F4 --version 2 --resume-version 0 --profile-version 3 --check-version 4 --grouped',
     'r38-r7-b02-train-f4-v2'),
    ('b02/b02_worker.py',
     '--phase generate --version 2 --profile-version 3 --check-version 4 --train-version 2 --grouped --arms F0',
     'r38-r7-b02-generate-f0-v2'),
    ('b02/b02_worker.py',
     '--phase generate --version 2 --profile-version 3 --check-version 4 --train-version 2 --grouped'
     ' --arms F4@64', 'r38-r7-b02-generate-f4-64-v2'),
    ('b02/routed_tokens.py', '--phase routed-tokens --version 1 --profile-version 3 --grouped',
     'r38-r7-b02-routed-tokens-v1'),
    ('b01/same_state_worker.py', '--phase same-state --version 1 --grouped', 'r38-r7-b01-same-state-v1'),
    ('l01/l01_worker.py', '--phase check --version 2 --grouped', 'r38-r7-l01-check-v2'),
    ('l01/l01_worker.py',
     '--phase train --arm L4 --version 4 --resume-version 0 --check-version 2 --grouped',
     'r38-r7-l01-train-l4-v4'),
    ('l01/l01_worker.py',
     '--phase train --arm L3 --version 4 --resume-version 0 --check-version 2 --grouped',
     'r38-r7-l01-train-l3-v4'),
    ('l01/l01_worker.py',
     '--phase generate --version 2 --train-version 4 --check-version 2 --grouped'
     ' --arms L0 L1 L3@32 L3@64 L4@32 L4@64', 'r38-r7-l01-generate-v2'),
    ('b03/candidate_worker.py', '--phase native --version 1', 'r38-r7-b03-native-v1'),
    ('b03/candidate_worker.py', '--phase native --version 2', 'r38-r7-b03-native-v2'),
    ('b03/candidate_worker.py', '--phase native --version 3', 'r38-r7-b03-native-v3'),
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
        # two arms in one generation batch: a full-prefix pass of SCREEN-64 takes more than one lease
        with self.assertRaises(SystemExit):
            common.admitted_worker_command(path, 'r38-r7-b02-generate-f0-v1', 'c',
                                           ['--phase', 'generate', '--version', '1', '--arms', 'F0', 'F2@64'])


WORKERS = ('a03/baseline_worker.py', 'b01/same_state_worker.py', 'b01/same_state_direction.py', 'b02/b02_worker.py', 'b02/routed_tokens.py',
           'l01/l01_worker.py', 'b03/candidate_worker.py', 'b03/candidate_build.py',
           'b03/candidate_analyze.py',
           'n01/full_prefix_worker.py', 'n01/analyze_full_prefix.py', 'a03/analyze_baselines.py',
           'b02/b02_analyze.py', 'l01/l01_analyze.py')
# generic module names that earlier rounds use as well: unaliased, they resolve to another
# round's module (b02_worker once imported scripts/r38_r4/l02/driver.py as `driver`)
BARE_FORBIDDEN = {'driver', 'worker', 'schedule', 'analyze'}
LAZY_PROBE = r'''
import ast, importlib, importlib.util, json, sys
from pathlib import Path
path = Path(sys.argv[1])
sys.path.insert(0, str(path.parent))          # what the interpreter adds for a script
spec = importlib.util.spec_from_file_location("_lazy_probe", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
tree = ast.parse(path.read_text(encoding="utf-8"))
names = set()
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef):
        for inner in ast.walk(node):
            if isinstance(inner, ast.Import):
                names |= {alias.name for alias in inner.names}
            elif isinstance(inner, ast.ImportFrom) and inner.module:
                names.add(inner.module)
result = {}
for name in sorted(names):
    try:
        importlib.import_module(name)
        result[name] = "ok"
    except ModuleNotFoundError as error:
        result[name] = "missing:" + str(error.name)
    except Exception as error:
        result[name] = "error:" + type(error).__name__
print(json.dumps(result))
'''


def lazy_imports(path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for inner in ast.walk(node):
                if isinstance(inner, ast.Import):
                    names |= {alias.name.split('.')[0] for alias in inner.names}
                elif isinstance(inner, ast.ImportFrom) and inner.module:
                    names.add(inner.module.split('.')[0])
    return names


class LazyImportTests(unittest.TestCase):
    """The worker process imports modules inside its phase functions, after the model is on
    the GPU. Each must resolve with the worker's own import path, alone in a fresh process."""

    def test_every_lazy_import_resolves_in_a_fresh_worker_process(self):
        for relative in WORKERS:
            path = ROOT / 'scripts/r38_r7' / relative
            done = subprocess.run([sys.executable, '-I', '-B', '-c', LAZY_PROBE, str(path)],
                                  capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr[-800:])
            for name, outcome in json.loads(done.stdout).items():
                with self.subTest(worker=relative, module=name):
                    # torch, numpy and the gguf reader of the pinned build may be absent on a
                    # host without the research environment
                    self.assertTrue(outcome == 'ok' or outcome.startswith(('missing:torch', 'missing:numpy',
                                                                          'missing:gguf')), outcome)

    def test_no_bare_generic_module_names(self):
        for relative in WORKERS:
            self.assertFalse(lazy_imports(ROOT / 'scripts/r38_r7' / relative) & BARE_FORBIDDEN, relative)


if __name__ == '__main__':
    unittest.main()
