import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/b02', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import distill_worker


class IdentityTests(unittest.TestCase):
    """The batch identities of the distillation stage; the controller imports no torch."""

    def test_a_controller_imports_no_torch(self):
        self.assertNotIn('torch', sys.modules)
        self.assertEqual(distill_worker.SOURCES, (
            'distill_rows.py', 'distill_driver.py', 'distill_worker.py', 'kd_rows.py', 'response_kd.py'))

    def test_the_module_stands_alone(self):
        """Run as a script (`python -B .../distill_worker.py controller`), the worker has
        only its own directory on the path: it must find the stage and R5 workers itself,
        and load no torch before the controller's work is done."""
        code = ('import sys; sys.path.insert(0, sys.argv[1]); import distill_worker;'
                ' print("torch" in sys.modules, distill_worker.HOLDER)')
        done = subprocess.run([sys.executable, '-I', '-B', '-c', code,
                               str(ROOT / 'scripts/r38_r6/b02')],
                              capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split(), ['False', 'mt-r38r6-b01-local'])

    def test_every_b02_module_finds_the_stage_and_r5_code_from_its_own_directory(self):
        """Each module, imported with only the B02 directory on the path (as a script or a
        worker's import), locates the stage (scripts/r38_r6/b01) and the R5 code itself."""
        for name in ('analyze_distill', 'distill_rows', 'distill_worker', 'kd_rows', 'select_distillation',
                     'teacher_logprobs'):
            code = 'import sys; sys.path.insert(0, sys.argv[1]); sys.argv = [sys.argv[0]]; import %s' % name
            done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r6/b02')],
                                  capture_output=True, text=True, cwd=str(ROOT))
            self.assertEqual(done.returncode, 0, '%s: %s' % (name, done.stderr))

    def test_checkpoints_and_batches(self):
        self.assertEqual(distill_worker.checkpoints(128), (192, 256))
        self.assertEqual(distill_worker.checkpoints(256), (320, 384))
        batches = {'teacher': 'r38-r6-b02-k1-teacher-v1', 'reference': 'r38-r6-b02-r2-reference-v1',
                   'selected': 'r38-r6-b02-s3-selected-v1', 'mixed': 'r38-r6-b02-m4-mixed-v1'}
        for arm, batch in batches.items():
            self.assertEqual(distill_worker.resolve_batch(SimpleNamespace(phase='train', arm=arm, version=1)), batch)
            self.assertEqual(distill_worker.generate_batch(arm, 384), 'r38-r6-b02-generate-v1-%s-s384'
                             % distill_worker.CODE[arm])
        self.assertEqual(distill_worker.label('train'), 'MT_PRUNING_R38_R6_B02_TRAIN')
        self.assertEqual(distill_worker.PANEL_BATCH % 2, 'r38-r6-b02-panel-v2')
        self.assertEqual(distill_worker.STAGE_PANEL_VERSION, 1)

    def test_the_start_names_the_r5_candidate_or_a_b01_arm(self):
        self.assertEqual(distill_worker.START_ARMS, {'r38-r6-b01-a1-uniform': 'uniform',
                                                     'r38-r6-b01-a2-curriculum': 'curriculum'})

    def test_the_configuration_is_the_b01_schedule_at_temperature_one(self):
        import stage2_driver
        config = distill_worker.config()
        self.assertEqual(set(config), set(stage2_driver.STAGE) | {'temperature'})
        self.assertEqual({k: config[k] for k in stage2_driver.STAGE}, dict(stage2_driver.STAGE))
        self.assertEqual(config['temperature'], 1.0)
    def test_generation_reads_a_verified_checkpoint_of_an_interrupted_segment(self):
        old_root, old_load = distill_worker.ROOT, distill_worker.torch_load
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'r38-r6-b02-r2-reference-v1'
            arm = source / 'run' / 'B01'
            arm.mkdir(parents=True)
            checkpoint = arm / '192.pt'
            checkpoint.write_bytes(b'checkpoint')
            digest = __import__('hashlib').sha256(b'checkpoint').hexdigest()
            state = {'step': 192, 'source_commit': 'c' * 40, 'stage_arm': 'reference',
                     'adapter_identity': 'adapter-1', 'dataset_manifest_sha256': 'd' * 64}
            (arm / 'reload-192.json').write_text(json.dumps({
                'status': 'VERIFIED', 'step': 192, 'checkpoint_path': '192.pt',
                'checkpoint_sha256': digest, 'optimizer_state_verified': True,
                'adapter_identity': 'adapter-1'}), encoding='utf-8')
            (source.with_name(source.name + '.chain_receipt.json')).write_text(json.dumps({
                'phase': 'train', 'arm': 'reference', 'status': 'CHAIN_FAILED_NO_REPLAY',
                'source_commit': 'c' * 40}), encoding='utf-8')
            distill_worker.ROOT = root
            distill_worker.torch_load = lambda path: state
            try:
                args = SimpleNamespace(arm='reference', version=1, step=192)
                path, record = distill_worker.arm_checkpoint(args)
                self.assertEqual(path, checkpoint)
                self.assertEqual(record['stage_panel_sha256'], 'd' * 64)
                self.assertEqual(record['sha256'], digest)
                _, _, loaded = distill_worker.load_arm_checkpoint(args)
                self.assertIs(loaded, state)
                (arm / 'reload-192.json').write_text(json.dumps({
                    'status': 'VERIFIED', 'step': 192, 'checkpoint_path': '192.pt',
                    'checkpoint_sha256': '0' * 64, 'optimizer_state_verified': True,
                    'adapter_identity': 'adapter-1'}), encoding='utf-8')
                with self.assertRaisesRegex(RuntimeError, 'reload evidence'):
                    distill_worker.arm_checkpoint(args)
            finally:
                distill_worker.ROOT, distill_worker.torch_load = old_root, old_load


if __name__ == '__main__':
    unittest.main()
