"""The generation-only interrupted-checkpoint wrapper (no torch import in the controller)."""
import hashlib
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
import interrupted_generate


class WrapperTests(unittest.TestCase):
    def test_standalone_import_and_new_generation_identity(self):
        code = ('import sys; sys.path.insert(0, sys.argv[1]); import interrupted_generate;'
                ' print("torch" in sys.modules, interrupted_generate.GENERATE_TEMPLATE)')
        done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r6/b02')],
                              capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split(), ['False', 'r38-r6-b02-generate-v3-%s-s%03d'])
        self.assertEqual(distill_worker.generate_batch('reference', 192), 'r38-r6-b02-generate-v3-r2-s192')

    def test_missing_receipt_uses_verified_reload_and_state_identity(self):
        old_root, old_load = distill_worker.ROOT, distill_worker.torch_load
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'r38-r6-b02-r2-reference-v1'
            arm = source / 'run' / 'B01'
            arm.mkdir(parents=True)
            checkpoint = arm / '192.pt'
            checkpoint.write_bytes(b'checkpoint')
            digest = hashlib.sha256(b'checkpoint').hexdigest()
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
                path, record = interrupted_generate.arm_checkpoint(args)
                self.assertEqual(path, checkpoint)
                self.assertEqual(record['stage_panel_sha256'], 'd' * 64)
                self.assertEqual(record['sha256'], digest)
                _, _, loaded = distill_worker.load_arm_checkpoint(args)
                self.assertIs(loaded, state)
            finally:
                distill_worker.ROOT, distill_worker.torch_load = old_root, old_load


if __name__ == '__main__':
    unittest.main()
