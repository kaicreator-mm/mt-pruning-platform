"""The exact-check worker's torch-free identities and qualification rule."""
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7/a02', 'scripts/r38_r6_1', 'scripts/r38_r6/f01', 'scripts/r38_r6/b01',
           'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import exact_worker
import localize_worker


class IdentityTests(unittest.TestCase):
    def test_controller_import_has_no_torch(self):
        # Only the subprocess check is authoritative: another test may import torch first.
        code = ('import sys; sys.path.insert(0, sys.argv[1]); import exact_worker;'
                ' print("torch" in sys.modules, exact_worker.LABEL)')
        done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r7/a02')],
                              capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split(), ['False', 'MT_PRUNING_R38_R7_A02_EXACT_CHECK'])

    def test_batch_identity(self):
        self.assertEqual(exact_worker.resolve_batch(SimpleNamespace(version=1)),
                         'r38-r7-a02-exact-check-v1')

    def test_qualification_repeats_the_r61_check_unchanged(self):
        self.assertEqual(exact_worker.CHECK_STEPS, 24)
        self.assertEqual(exact_worker.ACCEPTED,
                         ('KV_CACHE_TOKEN_IDENTICAL_ON_PANEL', 'KV_CACHE_DIVERGES_ONLY_AT_TOP2_TIES'))
        self.assertEqual([c[0] for c in exact_worker.CONFIGURATIONS], [
            'off_base', 'zero_adapter', 'off_recovered', 'prompt_base', 'prompt_recovered',
            'source_base', 'source_recovered'])

    def test_qualification_needs_agreement_inside_the_tie_epsilon(self):
        def item(mode, diff, equal=True):
            return {'mode': mode, 'max_abs_logit_diff': diff, 'argmax_equal_all': equal}

        self.assertTrue(exact_worker.qualifies([item('padded_all_8', 0.0)], 'padded_all_8', 0.25))
        self.assertTrue(exact_worker.qualifies([item('padded_all_8', 0.25)], 'padded_all_8', 0.25))
        self.assertFalse(exact_worker.qualifies([item('padded_all_8', 0.26)], 'padded_all_8', 0.25))
        self.assertFalse(exact_worker.qualifies([item('padded_all_8', 0.1, False)], 'padded_all_8', 0.25))
        self.assertFalse(exact_worker.qualifies([item('padded_decode', 0.0)], 'padded_all_8', 0.25))
        self.assertFalse(exact_worker.qualifies([], 'padded_all_8', 0.25))

    def test_summary_of_a_step_list(self):
        steps = [{'argmax_equal': True, 'max_abs_logit_diff': 0.0, 'step': 0},
                 {'argmax_equal': True, 'max_abs_logit_diff': 0.5, 'step': 1,
                  'cached_margin': 0.1, 'full_prefix_margin': 0.3}]
        summary = exact_worker.summarize(steps, [7, 8])
        self.assertTrue(summary['argmax_equal_all'])
        self.assertFalse(summary['exact_all'])
        self.assertEqual(summary['max_abs_logit_diff'], 0.5)
        steps[1]['argmax_equal'] = False
        diverged = exact_worker.summarize(steps, [7])
        self.assertEqual(diverged['first_divergence'], {'step': 1, 'cached_margin': 0.1,
                                                        'full_prefix_margin': 0.3})
        self.assertEqual(exact_worker.summarize([], [])['max_abs_logit_diff'], None)

    def test_modes(self):
        self.assertEqual(exact_worker.MODES['padded_decode'], (2, False))
        self.assertEqual(exact_worker.MODES['padded_all_8'], (8, True))
        self.assertEqual(exact_worker.QUALIFY_MODE, 'padded_all_8')
        self.assertEqual(exact_worker.MAX_STEPS, localize_worker.MAX_STEPS)


if __name__ == '__main__':
    unittest.main()
