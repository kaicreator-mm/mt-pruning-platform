"""R38-R7 L01: registration, data selection and the gated loop on toy tensors."""
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/b02', 'scripts/r38_r7/l01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import b02_schedule as schedule
import l01_worker  # sets up the pinned module paths; torch-free at import

try:
    import torch
except ImportError:
    torch = None


class LoopRegistrationTests(unittest.TestCase):
    def test_config_and_budget(self):
        spec = l01_worker.config()
        self.assertEqual(spec['trainable_parameters'], 165888)
        self.assertEqual((spec['window'], spec['direction'], spec['gate_bias']), ('W15_16', 'my-zh', -4.0))
        self.assertEqual((spec['optimizer']['updates'], spec['checkpoints']), (64, [32, 64]))

    def test_batches_take_the_my_zh_rows_of_the_plan_in_order(self):
        rows = []
        for pool in schedule.POOLS:
            for direction in schedule.DIRECTIONS:
                for _ in range(25):
                    rows.append({'sample_id': 'r%d' % len(rows), 'capability': pool, 'direction': direction})
        order = schedule.plan(rows)
        self.assertEqual(len(order), 256)
        batches = l01_worker.batches_of(order)
        self.assertEqual(len(batches), 64)
        self.assertTrue(all(len(b) == 2 and all(r['direction'] == 'my-zh' for r in b) for b in batches))
        self.assertEqual([r['sample_id'] for b in batches for r in b],
                         [r['sample_id'] for r in order if r['direction'] == 'my-zh'])

    def test_names_and_arm_parsing(self):
        self.assertEqual(l01_worker.resolve_batch(SimpleNamespace(phase='train', version=2)), 'r38-r7-l01-train-v2')
        self.assertEqual(l01_worker.ARMS, ('L0', 'L1@32', 'L1@64'))
        self.assertEqual(l01_worker.parse_arm('L1@32'), ('L1', 32))
        self.assertEqual(l01_worker.parse_arm('L0'), ('L0', 0))
        for bad in ('L2@8', 'L1', 'F0', 'S0@64'):
            with self.assertRaises(ValueError):
                l01_worker.parse_arm(bad)

    def test_forwarding_round_trip(self):
        """The worker receives what the controller resolved: phase, version and the batch."""
        control = l01_worker.build_parser().parse_args(
            ['controller', '--source-commit', 'x', '--phase', 'generate', '--version', '2',
             '--resume-version', '2', '--deadline-minutes', '140', '--grouped', '--arms', 'L0', 'L1@64'])
        control.batch = l01_worker.resolve_batch(control)
        parsed = l01_worker.build_parser().parse_args(['worker', '--source-commit', 'x'] + l01_worker.forward(control))
        self.assertEqual((parsed.phase, parsed.version, parsed.resume_version, parsed.deadline_minutes,
                          parsed.arms, parsed.grouped), ('generate', 2, 2, 140, ['L0', 'L1@64'], True))
        self.assertEqual(l01_worker.resolve_batch(parsed), control.batch)
        plain = l01_worker.build_parser().parse_args(
            ['worker', '--source-commit', 'x'] + l01_worker.forward(SimpleNamespace(**dict(
                {k: v for k, v in vars(control).items() if k != 'batch'},
                phase='check', version=1, arms=[], grouped=False))))
        self.assertEqual((plain.phase, plain.version, plain.arms, plain.grouped, plain.train_version),
                         ('check', 1, [], False, 1))

    def test_modules_import_without_torch(self):
        for module in ('l01_worker', 'l01_analyze'):
            code = 'import sys; sys.path[:0] = sys.argv[1:4]; import %s; print("torch" in sys.modules)' % module
            done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r7'),
                                   str(ROOT / 'scripts/r38_r7/b02'), str(ROOT / 'scripts/r38_r7/l01')],
                                  capture_output=True, text=True)
            self.assertEqual((done.returncode, done.stdout.strip()), (0, 'False'), module + done.stderr)


@unittest.skipUnless(torch is not None, 'torch not installed')
class GatedLoopTests(unittest.TestCase):
    def test_zero_output_keeps_h1_and_the_gate_starts_closed(self):
        import l01_adapter
        loop = l01_adapter.GatedLoop(width=16, rank=4, gate_rank=2)
        self.assertEqual(loop.trainable_parameters(), 2 * 16 * 4 + 2 * 16 * 2 + 16)
        h1, h2 = torch.randn(1, 5, 16), torch.randn(1, 5, 16)
        self.assertTrue(torch.equal(loop(h1, h2), h1))                 # zero adapter output
        self.assertAlmostEqual(float(torch.sigmoid(loop.gate_up.bias).mean()), 0.0179862, places=5)
        self.assertLess(float(loop.gate_down.weight.abs().max()), 0.1)
        torch.nn.init.normal_(loop.up.weight, std=0.5)
        moved = loop(h1, h2)
        self.assertFalse(torch.equal(moved, h1))
        self.assertLess(float((moved - h1).abs().max()), 0.2)           # the gate is nearly closed
        (moved.float().sum()).backward()
        self.assertGreater(float(loop.gate_down.weight.grad.abs().sum()), 0.0)

    def test_registered_size(self):
        import l01_adapter
        self.assertEqual(l01_adapter.GatedLoop().trainable_parameters(), l01_worker.config()['trainable_parameters'])


if __name__ == '__main__':
    unittest.main()
