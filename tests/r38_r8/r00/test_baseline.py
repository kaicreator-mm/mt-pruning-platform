"""R38-R8 R00: the baseline record is built from an identity readback and refuses what differs.

The fixture is the real host readback of 2026-12-18 (`host-readback-r00.json`: hashes, counts
and labels, no text). The git calls are canned, so the tests need no repository state.
Nothing is imported from torch.
"""
import copy
import hashlib
import importlib.util
import json
import struct
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02', 'docs/research/r38-r8'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import r8_common  # noqa: E402

spec = importlib.util.spec_from_file_location('_r8_baseline', str(ROOT / 'scripts/r38_r8/r00/baseline.py'))
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)

FIXTURE = Path(__file__).with_name('fixtures') / 'host-readback-r00.json'
BASE = '56d48a37467a405aa2543e1db38b4056b8503914'      # the planning commit the handoff names
HEAD = 'c' * 40


def readback():
    return json.loads(FIXTURE.read_bytes())


def canned_git(*arguments):
    """What the repository answers in the tests: HEAD one commit above the planning commit."""
    key = ' '.join(arguments)
    table = {'rev-parse HEAD': HEAD, 'rev-parse %s~1' % BASE: '0dd22dd7c6bf6f5815224780e75daa1c13c15124',
             'rev-parse HEAD^{tree}': 'd' * 40, 'rev-parse --abbrev-ref HEAD': 'task/mt-pruning-platform-i150-zcode',
             'status --porcelain': '?? docs/research/r38-r8/results/R00/\n',
             'rev-list --count %s..HEAD' % BASE: '1'}
    return table[key]


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.readback = readback()
        self.git = self.enterContext(unittest.mock.patch.object(baseline, 'git', canned_git))
        self.run = self.enterContext(unittest.mock.patch.object(
            baseline.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout='', stderr='')))

    def build(self, readback=None):
        return baseline.build(readback or self.readback, BASE, HEAD)

    def test_the_real_readback_locks_the_baseline(self):
        record, failed = self.build()
        self.assertEqual(failed, [])
        self.assertEqual(record['status'], 'R00_BASELINE_LOCKED')
        self.assertEqual(record['checks_failed'], [])
        self.assertEqual(record['plan']['nodes'][0]['id'], 'R00')
        self.assertEqual(record['plan']['nodes'][-1]['id'], 'Z01')
        self.assertEqual(record['plan']['edges'], 34)
        names = {c['name'] for c in record['checks']}
        for required in ('dag_static_check', 'plan_commit', 'model_S0_K64', 'model_T0_native_K128',
                         'model_T1_native_K96_swap8', 'checkpoint_S1', 'capture_files', 'capture_chain',
                         'capture_positions', 'capture_dataset_binding', 'capture_mask', 'capture_archive_md5',
                         'dataset', 'panels', 'lease_free_at_readback', 'r7_batches_terminal'):
            self.assertIn(required, names)
        self.assertEqual(record['capture']['rows'], 256)
        self.assertEqual(record['capture']['positions'], 2048)
        self.assertEqual(sorted(record['capture']['layers']), ['15', '3', '31', '8'])
        self.assertEqual(record['data']['training_dataset']['supervised_tokens'], {'my-zh': 8837, 'zh-my': 76785})
        self.assertEqual(record['data']['development_panels']['screen_rows'], 64)
        self.assertEqual(record['isolated'], [])
        self.assertFalse(record['promotion_eligible'])

    def test_a_changed_student_hash_refuses_the_baseline(self):
        self.readback['models']['S0_K64']['sha256'] = '0' * 64
        record, failed = self.build()
        self.assertEqual(failed, ['model_S0_K64'])
        self.assertEqual(record['status'], 'R00_BASELINE_REFUSED')

    def test_a_differing_plan_parent_refuses_the_baseline(self):
        original = canned_git

        def other(*arguments):
            return 'e' * 40 if arguments[:2] == ('rev-parse', '%s~1' % BASE) else original(*arguments)

        with unittest.mock.patch.object(baseline, 'git', other):
            _, failed = self.build()
        self.assertEqual(failed, ['plan_commit'])

    def test_a_changed_capture_shard_refuses_the_baseline(self):
        self.readback['capture']['layers']['3']['all_files_match_receipt'] = False
        self.readback['capture']['all_layers_match_receipt'] = False
        _, failed = self.build()
        self.assertEqual(failed, ['capture_files'])

    def test_a_changed_dataset_or_panel_refuses_the_baseline(self):
        first = copy.deepcopy(self.readback)
        first['dataset']['train_sha256_in_manifest'] = '1' * 64
        _, failed = self.build(first)
        self.assertEqual(failed, ['dataset'])
        second = copy.deepcopy(self.readback)
        second['panels']['screen_token_records'] = sorted(second['panels']['screen_token_records'])[:-1] + ['f' * 64]
        _, failed = self.build(second)
        self.assertEqual(failed, ['panels'])

    def test_a_missing_teacher_is_isolated_and_the_rest_proceeds(self):
        self.readback['models']['T0_native_K128'] = {'path': '/gone', 'exists': False}
        record, failed = self.build()
        self.assertEqual(failed, [])
        self.assertEqual(record['status'], 'R00_BASELINE_LOCKED')
        self.assertEqual([i['asset'] for i in record['isolated']], ['T0_native_K128'])
        self.assertIn('teacher', record['isolated'][0]['frozen'])
        self.assertFalse([c for c in record['checks'] if c['name'] == 'model_T0_native_K128'][0]['ok'])
        self.assertIn('model_T0_native_K128', record['checks_failed'])

    def test_a_differing_student_size_is_a_core_failure(self):
        self.readback['models']['S0_K64']['bytes'] = 1
        _, failed = self.build()
        self.assertEqual(failed, ['model_S0_K64'])

    def test_the_experience_record_has_the_seventeen_fields_and_a_scope(self):
        record, _ = self.build()
        experience = baseline.experience_record(record, HEAD)
        self.assertEqual(tuple(experience), r8_common.EXPERIENCE_FIELDS)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'x.yaml'
            text = r8_common.write_experience(path, experience)
        # one line per scalar field, one heading and one item per list field
        lines = text.splitlines()
        self.assertEqual(sum(line.startswith('  - ') for line in lines),
                         sum(len(v) for v in experience.values() if isinstance(v, list)))
        self.assertEqual(sum(not line.startswith(' ') for line in lines),
                         sum(not isinstance(v, list) for v in experience.values())
                         + sum(isinstance(v, list) for v in experience.values()))
        self.assertTrue(all(ord(c) < 128 for c in text))
        self.assertIn('scope: "R38_R8_BASELINE_IDENTITY_NOT_A_QUALITY_RESULT"', text)
        self.assertIn('actual_training_updates: 0', text)
        try:
            import yaml
        except ImportError:
            return
        self.assertEqual(yaml.safe_load(text), experience)


class HostReadbackTests(unittest.TestCase):
    def test_npy_header_is_read_without_numpy(self):
        header = "{'descr': '<f2', 'fortran_order': False, 'shape': (12, 7), }"
        padding = (64 - (6 + 2 + 2 + len(header) + 1) % 64) % 64
        data = b'\x93NUMPY' + bytes([1, 0]) + struct.pack('<H', len(header) + padding + 1) + header.encode(
            'latin1') + b' ' * padding + b'\n'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'a.npy'
            path.write_bytes(data + bytes(24 * 2))
            spec = importlib.util.spec_from_file_location('_r8_readback', str(ROOT / 'scripts/r38_r8/r00/host_readback.py'))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.assertEqual(module.npy_header(path), {'shape': [12, 7], 'dtype': '<f2', 'fortran_order': False})
            self.assertEqual(module.NPY_DTYPE[module.npy_header(path)['dtype'].lstrip('<|=')], 'float16')

    def test_the_readback_script_is_the_one_the_fixture_records(self):
        self.assertEqual(baseline.tree_sha256(ROOT / 'scripts/r38_r8/r00/host_readback.py'),
                         readback()['readback_source_sha256'])

    def test_sha256_of_a_file(self):
        spec = importlib.util.spec_from_file_location('_r8_readback2', str(ROOT / 'scripts/r38_r8/r00/host_readback.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'f'
            path.write_bytes(b'abc')
            self.assertEqual(module.sha256_file(path), hashlib.sha256(b'abc').hexdigest())
            self.assertEqual(module.file_identity(path, hash_it=False), {
                'path': str(path), 'exists': True, 'bytes': 3})
            self.assertEqual(module.file_identity(Path(folder) / 'missing'), {'path': str(Path(folder) / 'missing'),
                                                                            'exists': False})


if __name__ == '__main__':
    unittest.main()
