"""R38-R8 L01: the reading of the loop gate on toy receipts. Standard library only."""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))


def load(name, path):
    spec = importlib.util.spec_from_file_location('_r8_l01_' + name, str(ROOT / path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker = load('worker', 'scripts/r38_r8/l01/loop_gate_worker.py')
analyze = load('reading', 'scripts/r38_r8/l01/loop_reading.py')

ROWS = [{'token_record_sha256': 'r%d' % n, 'direction': 'my-zh' if n % 2 else 'zh-my'} for n in range(6)]
FAMILIES = ['f%d' % n for n in range(6)]
SPEC = {'resamples': 40, 'seed': 1, 'level': 0.95}


def probe(step, level):
    losses = [level + 0.01 * n for n in range(6)]
    return {'step': step, 'cal_loss': sum(losses) / 6, 'fit_probe_loss': level, 'fit_row_losses': losses[:4],
            'cal_row_losses': losses, 'cal_loss_by_direction': {'my-zh': level, 'zh-my': level},
            'residual_rms_over_h1_rms': 0.02, 'mean_gate_on_response': 0.1,
            'parameter_change': {'adapter': 0.1 * step}}


def receipt(module, start, chosen_level):
    """A toy training batch: the cal loss stands at `chosen_level` at step 16 and worse at 8 and 32."""
    return {'status': worker.TRAIN_STATUS, 'module': module, 'bound': 1.0, 'seconds': 10.0,
            'gradient_rule': {'adapter_at_step_1': True, 'gate_moves_from_step_2': True, 'gate_at_step_1': 0.0,
                              'gate_at_step_2': 0.01},
            'history': [{'loss': 1.0}, {'loss': 0.5}],
            'probes': [probe(0, start), probe(8, chosen_level + 0.1), probe(16, chosen_level), probe(32, chosen_level + 0.2)],
            'checkpoints': [{'step': 16, 'identity': 'identity-' + module}], 'check_batch': worker.BATCHES['check'] % 2,
            'rows': {'cal': [row['token_record_sha256'] for row in ROWS]}}


class ReadingTests(unittest.TestCase):
    def test_the_registered_choice_is_the_lowest_cal_loss(self):
        self.assertEqual(analyze.chosen(receipt('m', 1.0, 0.8)['probes'])['step'], 16)
        with self.assertRaises(RuntimeError):
            analyze.chosen([probe(0, 1.0)])

    def test_the_paired_change_and_its_bootstrap(self):
        change = analyze.paired([1.0] * 6, [0.9] * 6, ROWS, FAMILIES)
        self.assertAlmostEqual(change['mean'], -0.1)
        self.assertEqual(change['interval']['upper'], change['interval']['lower'])
        self.assertEqual([round(v, 9) for v in (change['my-zh'], change['zh-my'])], [-0.1, -0.1])
        mixed = analyze.paired([1.0] * 6, [0.8, 1.2, 0.8, 1.2, 0.8, 1.2], ROWS, FAMILIES)
        self.assertEqual([round(v, 9) for v in (mixed['mean'], mixed['my-zh'], mixed['zh-my'])],
                         [0.0, 0.2, -0.2], 'the odd rows are my-zh and rise')
        bounds = analyze.interval([-0.2, 0.2, -0.2, 0.2, -0.2, 0.2], FAMILIES, SPEC)
        self.assertLess(bounds['lower'], 0.0, 'a change that changes sign keeps an interval over zero')
        self.assertGreater(bounds['upper'], 0.0)

    def test_a_module_is_carried_on_only_below_zero(self):
        down = analyze.module_record('shared-fixed', receipt('shared-fixed', 1.0, 0.9), ROWS, FAMILIES)
        self.assertTrue(down['carried_on'])
        self.assertEqual(down['chosen_step'], 16)
        self.assertAlmostEqual(down['cal_change']['mean'], -0.1)
        self.assertEqual(down['residual_rms_over_h1_rms'], 0.02)
        up = analyze.module_record('L5-fixed', receipt('L5-fixed', 1.0, 1.1), ROWS, FAMILIES)
        self.assertFalse(up['carried_on'])
        self.assertAlmostEqual(up['cal_change']['interval']['upper'], 0.1)

    def test_the_loop_against_the_control(self):
        receipts = {name: receipt(name, 1.0, level) for name, level in (
            ('direct-fixed', 0.9), ('shared-fixed', 0.8), ('L5-fixed', 0.95))}
        trained = {name: analyze.module_record(name, r, ROWS, FAMILIES) for name, r in receipts.items()}
        overview = analyze.summary(trained, receipts, ROWS, FAMILIES)
        self.assertEqual(overview['carried_on'], ['L5-fixed', 'direct-fixed', 'shared-fixed'])
        self.assertAlmostEqual(overview['cal_loss_second_minus_first']['shared_minus_L5_fixed']['mean'], -0.15)
        self.assertTrue(overview['loop_adds_over_L5']['fixed'])
        self.assertNotIn('trainable', overview['loop_adds_over_L5'])
        record = {'check': {'seconds_per_row': {'base': 1.0, 'shared': 1.1}}, 'modules': trained, 'summary': overview,
                  'registration': worker.REGISTRATION}
        found = analyze.findings(record)
        self.assertIn('lowers the cal loss', found['root_cause'])
        self.assertTrue(any('seconds per row' in text for text in found['negative_findings']))
        worse = receipt('L5-fixed', 1.0, 1.2)
        none = analyze.summary({'L5-fixed': analyze.module_record('L5-fixed', worse, ROWS, FAMILIES)},
                               {'L5-fixed': worse}, ROWS, FAMILIES)
        self.assertEqual(none['carried_on'], [])
        self.assertEqual(none['loop_adds_over_L5'], {}, 'no gate has both modules')

    def test_every_attribute_of_a_known_module_resolves(self):
        sys.path.insert(0, str(ROOT / 'tests/r38_r8'))
        import test_static_names
        known = {'r8_common': analyze.r8_common, 'loop_worker': analyze.loop_worker}
        self.assertEqual(test_static_names.attribute_errors(Path(analyze.__file__).read_text(encoding='utf-8'), known), [])


if __name__ == '__main__':
    unittest.main()
