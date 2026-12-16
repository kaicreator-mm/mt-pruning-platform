"""L01 window and eligibility rules without torch."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r6_1', 'scripts/r38_r6/f01', 'scripts/r38_r6/b01',
           'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import loop_diagnosis
import loop_worker


class LoopRules(unittest.TestCase):
    def test_controller_import_has_no_torch(self):
        self.assertNotIn('torch', sys.modules)
        code = ('import sys; sys.path.insert(0, sys.argv[1]); import loop_worker;'
                ' print("torch" in sys.modules, loop_worker.BATCH % 1)')
        done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r6_1')],
                              capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split(), ['False', 'r38-r6-1-l01-diagnose-v1'])

    def test_exactly_two_length_two_windows(self):
        self.assertTrue(loop_diagnosis.validate_windows())
        self.assertEqual([(w['start'], w['end']) for w in loop_diagnosis.WINDOWS], [(15, 16), (30, 31)])
        with self.assertRaises(ValueError):
            loop_diagnosis.validate_windows(loop_diagnosis.WINDOWS[:1])
        with self.assertRaises(ValueError):
            loop_diagnosis.validate_windows((dict(loop_diagnosis.WINDOWS[0], end=17),
                                             loop_diagnosis.WINDOWS[1]))

    def test_compute_accounting(self):
        first = loop_diagnosis.block_visits(loop_diagnosis.WINDOWS[0])
        second = loop_diagnosis.block_visits(loop_diagnosis.WINDOWS[1])
        self.assertEqual((first['normal'], first['extra'], first['total']), (48, 33, 81))
        self.assertEqual((second['normal'], second['extra'], second['total']), (48, 18, 66))

    def test_l02_gate_is_teacher_forced_research_only(self):
        base = {'relative_delta_mean': 0.02, 'target_logp_delta_mean': 0.01,
                'margin_recoveries': 2, 'margin_harms': 1}
        self.assertTrue(loop_diagnosis.l02_eligibility(base))
        for field, value in (('relative_delta_mean', 0.0), ('target_logp_delta_mean', 0.0),
                             ('margin_recoveries', 1), ('margin_harms', 3)):
            self.assertFalse(loop_diagnosis.l02_eligibility(dict(base, **{field: value})))

    def test_aggregate_is_position_weighted(self):
        rows = [
            {'positions': 2, 'relative_delta_mean': 0.1, 'cosine_h1_h2_mean': 0.9,
             'target_logp_delta_mean': 0.2, 'target_margin_delta_mean': 0.3,
             'margin_recoveries': 1, 'margin_harms': 0, 'argmax_changed_positions': 1},
            {'positions': 1, 'relative_delta_mean': 0.2, 'cosine_h1_h2_mean': 0.8,
             'target_logp_delta_mean': 0.0, 'target_margin_delta_mean': 0.0,
             'margin_recoveries': 0, 'margin_harms': 1, 'argmax_changed_positions': 0}]
        result = loop_diagnosis.aggregate(rows, lambda row: 'all')['all']
        self.assertAlmostEqual(result['relative_delta_mean'], 0.4 / 3)
        self.assertAlmostEqual(result['target_logp_delta_mean'], 0.4 / 3)
        self.assertEqual((result['margin_recoveries'], result['margin_harms']), (1, 1))
        self.assertEqual(result['teacher_state_alignment'], 'NOT_MEASURED_NO_TEACHER_HIDDEN_STATE_CACHE')


if __name__ == '__main__':
    unittest.main()
