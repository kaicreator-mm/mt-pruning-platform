"""R38-R8 L01: the gated corrections and their forward on a toy model. Torch is needed; the
tests run where torch is installed (the V100 worker environment on its CPU)."""
import importlib.util
import sys
import unittest
from pathlib import Path

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch, HAS_TORCH = None, False

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

if HAS_TORCH:
    spec = importlib.util.spec_from_file_location('_r8_l01_loop', str(ROOT / 'scripts/r38_r8/l01/loop_adapter.py'))
    loop = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loop)
else:
    loop = None


class Shared:
    def __init__(self, scale):
        self.scale = scale

    def __call__(self, x):
        return x * self.scale


class Block:
    """y = x * scale + 1 with a shared expert that halves its input."""

    def __init__(self, scale):
        self.scale = scale
        self.mlp = type('Mlp', (), {})()
        self.mlp.shared = Shared(0.5)
        self.n2 = torch.nn.LayerNorm(4)            # the norm the block gives its MoE

    def __call__(self, x):
        return x * self.scale + 1.0


class KV:
    def prefill_block(self, block, value, hook, experts=None):
        return (block(value),)


class Model:
    def __init__(self):
        self.emb = torch.nn.Parameter(torch.randn(11, 4))      # the real model indexes a weight matrix
        self.emb_kind = None
        self.norm = torch.nn.LayerNorm(4)
        self.blocks = [Block(1.0 + 0.1 * n) for n in range(5)]
        self.logits = torch.nn.Linear(4, 11)


def decode(packed, kind):
    return packed


@unittest.skipUnless(HAS_TORCH, 'torch is not installed here')
class AdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.h0, self.h1 = torch.randn(1, 3, 4), torch.randn(1, 3, 4)
        self.s0, self.s1 = self.h0 + 0.5 * self.h0, self.h1 + 0.5 * self.h1

    def test_a_fresh_correction_returns_h1_exactly(self):
        for arm in loop.ARMS:
            for gate in loop.GATES:
                module = loop.Correction(arm, gate, width=4, rank=2, gate_rank=2)
                torch.testing.assert_close(module(self.h1, self.h0, self.s0, self.s1), self.h1, rtol=0, atol=0)

    def test_the_change_each_arm_reads(self):
        read = lambda arm: loop.Correction(arm, width=4, rank=2, gate_rank=2).delta_of(self.h0, self.h1, self.s0, self.s1)  # noqa: E731
        torch.testing.assert_close(read('direct'), self.h1 - self.h0)
        torch.testing.assert_close(read('shared'), self.s1 - self.h1)
        torch.testing.assert_close(read('L5'), self.s0 - self.h0)
        with self.assertRaises(ValueError):
            loop.Correction('shared', width=4, rank=2, gate_rank=2).delta_of(self.h0, self.h1, self.s0, None)
        with self.assertRaises(ValueError):
            loop.Correction('bare', width=4, rank=2, gate_rank=2)

    def test_the_two_gates_and_the_bound(self):
        fixed = loop.Correction('direct', 'fixed', bound=0.5, width=4, rank=2, gate_rank=2)
        trainable = loop.Correction('direct', 'trainable', bound=0.5, width=4, rank=2, gate_rank=2)
        self.assertAlmostEqual(float(fixed.gate_value(self.h1).mean()), 0.1, places=6)
        self.assertAlmostEqual(float(trainable.gate_value(self.h1).mean()), torch.sigmoid(torch.tensor(-2.0)).item(),
                               places=4)
        with torch.no_grad():
            for module in (fixed, trainable):
                module.up.weight.normal_()
        broken = loop.Correction('direct', 'fixed', width=4, rank=2, gate_rank=2)
        nan = self.h1.clone()
        nan[0, 1, 2] = float('nan')
        torch.testing.assert_close(broken(nan, self.h0), nan, rtol=0, atol=0, equal_nan=True,
                                   msg='a non-finite change reads as no change')
        for module, top in ((fixed, 0.5 * 0.1), (trainable, 0.5)):
            added = (module(self.h1, self.h0) - self.h1).float()
            self.assertLessEqual(float(added.abs().max()), top + 1e-6, 'the correction is bounded by b times the gate')
        self.assertEqual(sorted(fixed.groups()), ['adapter'])
        self.assertEqual(sorted(trainable.groups()), ['adapter', 'gate'])

    def test_the_registered_sizes_and_the_schedule(self):
        self.assertEqual(loop.parameter_count('direct', 'fixed'), 2 * 2048 * 8)
        self.assertEqual(loop.parameter_count('shared', 'trainable'), 2 * 2048 * 8 + 2 * 2048 * 8 + 2048)
        self.assertEqual(loop.learning_rate(0, 32, 6, 1e-4), 0.0)
        self.assertAlmostEqual(loop.learning_rate(6, 32, 6, 1e-4), 1e-4)
        self.assertAlmostEqual(loop.learning_rate(32, 32, 6, 1e-4), 0.0)
        self.assertAlmostEqual(loop.learning_rate(19, 32, 6, 1e-4), 5e-5, places=9, msg='half way')

    def test_the_forward_on_a_toy_model(self):
        model = Model()
        hidden = loop.make_hidden(model, decode=decode, kv=KV(), width=4, window=(1, 2))
        ids = torch.tensor([1, 2, 3, 4])
        with torch.no_grad():
            base = hidden(None, ids, False)
            states = hidden(loop.STATES, ids, False)
            manual = model.emb[ids].reshape(1, -1, 4)
            for block in model.blocks:
                manual = block(manual)
            torch.testing.assert_close(base, model.norm(manual), rtol=0, atol=0)
            self.assertEqual(sorted(states), ['h0', 'h1', 's0', 's1'])
            # two visits in sequence, each adding its shared expert to the state it reads
            first = states['h1'] + model.blocks[1].mlp.shared(model.blocks[1].n2(states['h1']))
            expected = first + model.blocks[2].mlp.shared(model.blocks[2].n2(first))
            torch.testing.assert_close(states['s1'], expected, rtol=0, atol=0)
            torch.testing.assert_close(states['h1'], states['s1'] - (expected - states['h1']), rtol=0, atol=0)
            for arm in loop.ARMS:
                module = loop.Correction(arm, width=4, rank=2, gate_rank=2)
                torch.testing.assert_close(hidden(module, ids, False), base, rtol=0, atol=0)
        # the trained path keeps the graph of the correction: one update moves the adapter
        module = loop.Correction('shared', 'fixed', width=4, rank=2, gate_rank=2)
        out = hidden(module, ids, True)
        out.pow(2).sum().backward()
        self.assertGreater(float(module.up.weight.grad.abs().sum()), 0.0, 'the output projection moves first')
        self.assertEqual(float(module.down.weight.grad.abs().sum()), 0.0, 'down waits for up')
        self.assertGreater(float(model.emb.grad.abs().sum()), 0.0, 'the base receives gradient: the caller freezes it')
        with self.assertRaises(ValueError):
            hidden('bare', ids, False)


class WorkerTests(unittest.TestCase):
    """The torch-free helpers of the worker: the row plan, the module names and the arguments."""

    @classmethod
    def setUpClass(cls):
        if not HAS_TORCH:
            raise unittest.SkipTest('the worker imports torch through the adapter')
        spec = importlib.util.spec_from_file_location('_r8_l01_worker', str(ROOT / 'scripts/r38_r8/l01/loop_gate_worker.py'))
        cls.worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.worker)

    def test_the_row_plan_keeps_the_directions_apart(self):
        captured = [{'row': '%s-%02d' % (d, n), 'direction': d} for n in range(50) for d in ('my-zh', 'zh-my')]
        for meta in captured[64:80] + captured[84:100]:
            meta['group'] = 'cal'
        by_key = {meta['row']: {'token_record_sha256': meta['row'], 'direction': meta['direction']}
                  for meta in captured}
        groups = {meta['row']: meta.get('group', 'fit' if int(meta['row'][-2:]) < 40 else 'dev_probe')
                  for meta in captured}
        group_of = groups.__getitem__
        training, probed, cal = self.worker.schedule_rows(captured, group_of, by_key, train=6, probe=2)
        self.assertEqual([row['direction'] for row in training[:4]], ['my-zh', 'zh-my', 'my-zh', 'zh-my'])
        self.assertEqual(len(training), 12, 'six updates of one row per direction')
        self.assertEqual((len(probed), len(cal)), (4, 32))
        self.assertTrue(all(row['token_record_sha256'][-2:] in ('06', '07') for row in probed), 'the next fit rows')
        self.assertNotIn('dev_probe', {group_of(row['token_record_sha256']) for row in training + probed + cal})

    def test_module_names_batches_and_arguments(self):
        self.assertEqual((self.worker.parse('shared-trainable')), ('shared', 'trainable'))
        with self.assertRaises(ValueError):
            self.worker.parse('L4-fixed')
        args = self.worker.build_parser().parse_args(['controller', '--source-commit', 'c', '--phase', 'check'])
        trained = self.worker.build_parser().parse_args(
            ['controller', '--source-commit', 'c', '--phase', 'train', '--module', 'shared-trainable'])
        self.assertEqual(self.worker.resolve_batch(trained), 'r38-r8-l01-train-shared-trainable-v1')
        self.assertEqual(self.worker.forward(trained)[:4], ['--phase', 'train', '--version', '1'])
        self.assertEqual(self.worker.forward(trained)[4:6], ['--module', 'shared-trainable'])
        self.assertEqual(self.worker.LEASES['train'], (60, 3600))
        self.assertEqual(self.worker.resolve_batch(args), 'r38-r8-l01-check-v1')
        self.assertEqual(self.worker.forward(args), ['--phase', 'check', '--version', '1', '--dataset-version', '1',
                                                    '--check-version', '1'])
        self.assertEqual(self.worker.LEASES['check'], (45, 2700))
        self.assertEqual(len(self.worker.MODULES), 6)
        self.assertEqual(self.worker.REGISTRATION['checkpoints'], [8, 16, 32])

    def test_every_attribute_of_a_known_module_resolves(self):
        sys.path.insert(0, str(ROOT / 'tests/r38_r8'))
        import test_static_names
        known = {'r8_common': self.worker.r8_common, 'common': self.worker.common,
                 'b02_schedule': self.worker.b02_schedule, 'b02_worker': self.worker.b02_worker}
        for module in (self.worker, loop):
            self.assertEqual(test_static_names.attribute_errors(Path(module.__file__).read_text(encoding='utf-8'), known), [])


if __name__ == '__main__':
    unittest.main()
