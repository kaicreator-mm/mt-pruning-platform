import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/b03', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import pref_worker


class IdentityTests(unittest.TestCase):
    """The batch identities of the preference stage; the controller imports no torch."""

    def test_a_controller_imports_no_torch(self):
        self.assertNotIn('torch', sys.modules)
        self.assertEqual(pref_worker.SOURCES, ('contrast_rows.py', 'pref_rows.py', 'pref_driver.py', 'pref_worker.py'))
        self.assertEqual(pref_worker.ARMS, ('ce', 'margin', 'dpo'))

    def test_the_module_stands_alone(self):
        """Run as a script (`python -B .../pref_worker.py controller`), the worker has only
        its own directory on the path: it must find the stage, B02 and R5 code itself, and
        load no torch before the controller's work is done."""
        code = ('import sys; sys.path.insert(0, sys.argv[1]); import pref_worker;'
                ' print("torch" in sys.modules, pref_worker.HOLDER)')
        done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r6/b03')],
                              capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split(), ['False', 'mt-r38r6-b01-local'])

    def test_the_torch_free_modules_find_the_stage_code_from_their_own_directory(self):
        for name in ('contrast_rows', 'pref_rows'):
            code = 'import sys; sys.path.insert(0, sys.argv[1]); import %s' % name
            done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r6/b03')],
                                  capture_output=True, text=True, cwd=str(ROOT))
            self.assertEqual(done.returncode, 0, '%s: %s' % (name, done.stderr))

    def test_checkpoints_and_batches(self):
        self.assertEqual(pref_worker.checkpoints(128), (192, 256))
        self.assertEqual(pref_worker.checkpoints(256), (320, 384))
        batches = {'ce': 'r38-r6-b03-c1-ce-v1', 'margin': 'r38-r6-b03-m2-margin-v1',
                   'dpo': 'r38-r6-b03-p3-dpo-v1'}
        for arm, batch in batches.items():
            self.assertEqual(pref_worker.resolve_batch(SimpleNamespace(phase='train', arm=arm, version=1)), batch)
            self.assertEqual(pref_worker.generate_batch(arm, 384),
                             'r38-r6-b03-generate-v1-%s-s384' % pref_worker.CODE[arm])
        self.assertEqual(pref_worker.resolve_batch(SimpleNamespace(phase='reference', version=3)), 'r38-r6-b03-reference-v3')
        self.assertEqual(pref_worker.resolve_batch(SimpleNamespace(phase='generate', arm='dpo', step=256)),
                         'r38-r6-b03-generate-v1-p3-s256')
        with self.assertRaises(SystemExit):
            pref_worker.resolve_batch(SimpleNamespace(phase='capture', arm='ce', version=1, step=0))
        self.assertEqual(pref_worker.label('reference'), 'MT_PRUNING_R38_R6_B03_REFERENCE')
        self.assertEqual(pref_worker.PANEL_BATCH % 2, 'r38-r6-b03-panel-v2')
        self.assertEqual(pref_worker.STAGE_PANEL_VERSION, 1)
        self.assertEqual((pref_worker.UPDATES, pref_worker.INTERVAL, pref_worker.SEED), (128, 64, 42))

    def test_the_start_names_the_r5_candidate_or_a_checkpoint_of_an_r6_arm(self):
        self.assertEqual(pref_worker.START_ARMS, {
            'r38-r6-b01-a1-uniform': 'uniform', 'r38-r6-b01-a2-curriculum': 'curriculum',
            'r38-r6-b02-k1-teacher': 'teacher', 'r38-r6-b02-r2-reference': 'reference',
            'r38-r6-b02-s3-selected': 'selected', 'r38-r6-b02-m4-mixed': 'mixed'})
        with self.assertRaisesRegex(RuntimeError, 'not the R5 candidate'):
            pref_worker.start_of(SimpleNamespace(start_batch='r38-r6-b02-generate-v1-k1-s256', start_step=256))

    def test_the_default_lease_fits_the_phases(self):
        self.assertEqual(pref_worker.DEFAULT_LEXICON, '/home/cc/mt-ops/b03-lexicon-v1.json')


if __name__ == '__main__':
    unittest.main()
