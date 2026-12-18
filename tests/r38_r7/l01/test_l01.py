"""R38-R7 L01: registration, data selection and the gated loop with its controls on toy tensors."""
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/b02', 'scripts/r38_r7/l01', 'scripts/r38_r7/a01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import b02_schedule as schedule
import dataset_factory
import l01_analyze
import l01_worker  # sets up the pinned module paths; torch-free at import

try:
    import torch
except ImportError:
    torch = None


def dataset_rows(per_bucket):
    rows = []
    for pool in schedule.POOLS:
        for direction in schedule.DIRECTIONS:
            for _ in range(per_bucket):
                index = len(rows)
                rows.append({'sample_id': 'r%d' % index, 'capability': pool, 'direction': direction,
                             'token_record_sha256': '%064d' % ((index * 7919) % 1000003)})
    return rows


class LoopRegistrationTests(unittest.TestCase):
    def test_config_and_budget(self):
        for arm, kind, loop in (('L3', 'matched direct adapter', 'h1 - h0'), ('L4', 'residual loop', 'h2 - h1')):
            spec = l01_worker.config(arm, 1.5)
            self.assertEqual(spec['trainable_parameters'], 67584)
            self.assertEqual((spec['kind'], spec['window'], spec['direction'], spec['adapter_rank'],
                              spec['gate_rank'], spec['gate_bias'], spec['residual_bound']),
                             (kind, 'W15_16', 'my-zh', 8, 8, -4.0, 1.5))
            self.assertIn(loop, spec['loop'])
            self.assertEqual((spec['optimizer']['updates'], spec['checkpoints']), (64, [32, 64]))
            self.assertEqual(spec['optimizer']['rows_per_update'], 2)
        with self.assertRaises(ValueError):
            l01_worker.config('L1', 1.0)

    def test_batches_take_the_my_zh_rows_of_the_plan_in_order(self):
        order = schedule.plan(dataset_rows(25))
        self.assertEqual(len(order), 256)
        batches = l01_worker.batches_of(order)
        self.assertEqual(len(batches), 64)
        self.assertTrue(all(len(b) == 2 and all(r['direction'] == 'my-zh' for r in b) for b in batches))
        self.assertEqual([r['sample_id'] for b in batches for r in b],
                         [r['sample_id'] for r in order if r['direction'] == 'my-zh'])

    def test_probe_rows_are_unused_my_zh_rows_in_token_record_order(self):
        rows = dataset_rows(30)
        with mock.patch.object(dataset_factory, 'load_dataset', return_value=(rows, {'train_sha256': 'x'})):
            fit, manifest = l01_worker.probe_rows(1)
        planned = {schedule.row_key(row) for row in schedule.plan(rows)}
        expected = sorted((row for row in rows if row['direction'] == 'my-zh'
                           and schedule.row_key(row) not in planned), key=lambda row: row['token_record_sha256'])
        self.assertEqual(manifest['train_sha256'], 'x')
        self.assertEqual([row['sample_id'] for row in fit], [row['sample_id'] for row in expected[:16]])
        self.assertEqual(len(fit), l01_worker.PROBE_ROWS)
        self.assertFalse(any(schedule.row_key(row) in planned for row in fit))
        self.assertTrue(all(row['direction'] == 'my-zh' for row in fit))

    def test_names_and_arm_parsing(self):
        self.assertEqual(l01_worker.resolve_batch(SimpleNamespace(phase='check', version=2)), 'r38-r7-l01-check-v2')
        self.assertEqual(l01_worker.resolve_batch(SimpleNamespace(phase='train', version=2, arm='L4')),
                         'r38-r7-l01-train-l4-v2')
        self.assertEqual(l01_worker.resolve_batch(SimpleNamespace(phase='train', version=1, arm='L3')),
                         'r38-r7-l01-train-l3-v1')
        with self.assertRaises(SystemExit):
            l01_worker.resolve_batch(SimpleNamespace(phase='train', version=1, arm=None))
        self.assertEqual(l01_worker.resolve_batch(
            SimpleNamespace(phase='generate', version=1, arms=list(l01_worker.GENERATED))),
            'r38-r7-l01-generate-v1')
        # another arm set is another experiment: the generation batch is not resolved
        with self.assertRaises(SystemExit):
            l01_worker.resolve_batch(SimpleNamespace(phase='generate', version=1, arms=['L0', 'L1@64']))
        self.assertEqual(l01_worker.GENERATED, ('L0', 'L1', 'L3@32', 'L3@64', 'L4@32', 'L4@64'))
        self.assertEqual((l01_worker.parse_arm('L4@32'), l01_worker.parse_arm('L3@64'),
                          l01_worker.parse_arm('L0'), l01_worker.parse_arm('L1')),
                         (('L4', 32), ('L3', 64), ('L0', 0), ('L1', 0)))
        for bad in ('L2@8', 'L4', 'L1@64', 'F0', 'S0@64'):
            with self.assertRaises(ValueError):
                l01_worker.parse_arm(bad)

    def test_analysis_controls(self):
        self.assertEqual(l01_analyze.controls('L4', 32), ('L0', 'L1', 'L3@32'))
        self.assertEqual(l01_analyze.controls('L3', 64), ('L0', 'L1'))

    def test_forwarding_round_trip(self):
        """The worker receives what the controller resolved: phase, version, arm and the batch."""
        control = l01_worker.build_parser().parse_args(
            ['controller', '--source-commit', 'x', '--phase', 'generate', '--version', '2',
             '--resume-version', '2', '--deadline-minutes', '140', '--check-version', '1', '--grouped',
             '--arms'] + list(l01_worker.GENERATED))
        control.batch = l01_worker.resolve_batch(control)
        parsed = l01_worker.build_parser().parse_args(['worker', '--source-commit', 'x'] + l01_worker.forward(control))
        self.assertEqual((parsed.phase, parsed.version, parsed.resume_version, parsed.deadline_minutes,
                          parsed.check_version, parsed.arms, parsed.grouped),
                         ('generate', 2, 2, 140, 1, list(l01_worker.GENERATED), True))
        self.assertEqual(l01_worker.resolve_batch(parsed), control.batch)
        train = l01_worker.build_parser().parse_args(
            ['controller', '--source-commit', 'x', '--phase', 'train', '--arm', 'L3', '--version', '1',
             '--resume-version', '0', '--grouped'])
        train.batch = l01_worker.resolve_batch(train)
        parsed = l01_worker.build_parser().parse_args(['worker', '--source-commit', 'x'] + l01_worker.forward(train))
        self.assertEqual((parsed.phase, parsed.arm, parsed.version, parsed.resume_version, parsed.grouped,
                          parsed.arms, l01_worker.resolve_batch(parsed)),
                         ('train', 'L3', 1, 0, True, [], train.batch))
        plain = l01_worker.build_parser().parse_args(
            ['worker', '--source-commit', 'x'] + l01_worker.forward(SimpleNamespace(**dict(
                {k: v for k, v in vars(train).items() if k != 'batch'},
                phase='check', version=1, arm=None, arms=[], grouped=False))))
        self.assertEqual((plain.phase, plain.version, plain.arm, plain.arms, plain.grouped, plain.train_version),
                         ('check', 1, None, [], False, 1))

    def test_modules_import_without_torch(self):
        for module in ('l01_worker', 'l01_analyze'):
            code = 'import sys; sys.path[:0] = sys.argv[1:4]; import %s; print("torch" in sys.modules)' % module
            done = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT / 'scripts/r38_r7'),
                                   str(ROOT / 'scripts/r38_r7/b02'), str(ROOT / 'scripts/r38_r7/l01')],
                                  capture_output=True, text=True)
            self.assertEqual((done.returncode, done.stdout.strip()), (0, 'False'), module + done.stderr)


def toy_runtime(width=8, blocks=20, window=(15, 16), vocab=50, seed=0):
    """A toy of the loop runtime: blocks scale and shift the state and the output norm scales
    it; nothing else is needed."""
    import l01_adapter
    g = torch.Generator().manual_seed(seed)
    model = SimpleNamespace(emb=torch.randn(vocab, width, generator=g), emb_kind='f32',
                            norm=lambda value: value * 0.25,
                            blocks=[{'scale': 1.0 + 0.01 * i, 'shift': 0.02 * i} for i in range(blocks)])
    kv = SimpleNamespace(prefill_block=lambda block, value, hook, experts=None, **kwargs:
                         (value * block['scale'] + block['shift'],))
    return l01_adapter.make_loop_hidden(model, decode=lambda packed, kind: packed, kv=kv, width=width,
                                        window=window), model


@unittest.skipUnless(torch is not None, 'torch not installed')
class GatedLoopTests(unittest.TestCase):
    def setUp(self):
        self.hidden, self.model = toy_runtime()
        self.ids = torch.tensor([1, 2, 3, 4, 5])

    def ordinary(self, state, blocks):
        for block in blocks:
            state = state * block['scale'] + block['shift']
        return state

    def test_base_states_and_bare_loop_follow_the_ordinary_pass(self):
        base = self.hidden(None, self.ids, False)[0]
        # the base is the ordinary block order closed by the output norm, as the plain path is
        self.assertTrue(torch.equal(base, self.model.norm(self.ordinary(self.model.emb[self.ids],
                                                                        self.model.blocks))))
        h0, h1, h2 = self.hidden('states', self.ids, False)
        # h0 enters block 15, h1 leaves block 16, and h2 is the window applied to h1 once more
        before = self.ordinary(self.model.emb[self.ids], self.model.blocks[:15])
        through = self.ordinary(before, self.model.blocks[15:17])
        again = self.ordinary(through, self.model.blocks[15:17])
        self.assertTrue(torch.equal(h0[0], before) and torch.equal(h1[0], through) and torch.equal(h2[0], again))
        self.assertFalse(torch.equal(h2, h1))
        bare = self.hidden('bare', self.ids, False)[0]
        self.assertTrue(torch.equal(bare, self.model.norm(self.ordinary(h2[0], self.model.blocks[17:]))))
        self.assertFalse(torch.equal(bare, base))
        with self.assertRaises(ValueError):
            self.hidden('nonsense', self.ids, False)

    def test_the_base_is_the_plain_path_or_the_check_gate_refuses(self):
        """same_path, the gate of the real check, on the toy: a runtime that returns the
        residual stream without the output norm, or skips a block, is not the plain path."""
        import b02_worker
        def plain(adapter, ids, training):
            return self.model.norm(self.ordinary(self.model.emb[ids], self.model.blocks)).unsqueeze(0)

        def raw(adapter, ids, training):
            return self.ordinary(self.model.emb[ids], self.model.blocks).unsqueeze(0)

        def skipped(adapter, ids, training):
            return self.model.norm(self.ordinary(self.model.emb[ids], self.model.blocks[:15]
                                                 + self.model.blocks[16:])).unsqueeze(0)
        logits = lambda h: h.float() @ torch.ones(8, 3)
        self.assertTrue(b02_worker.same_path(plain, None, self.hidden, None, logits, self.ids))
        self.assertFalse(b02_worker.same_path(plain, None, raw, None, logits, self.ids))
        self.assertFalse(b02_worker.same_path(plain, None, skipped, None, logits, self.ids))

    def test_zero_modules_keep_the_base_bitwise_and_the_bound_holds(self):
        import l01_adapter
        base = self.hidden(None, self.ids, False)[0]
        for arm in ('L3', 'L4'):
            for bound in (None, 0.5):
                loop = l01_adapter.GatedLoop(width=8, rank=2, gate_rank=2, bound=bound, arm=arm)
                self.assertTrue(l01_worker.zero_output(loop))
                self.assertTrue(torch.equal(self.hidden(loop, self.ids, False)[0], base))
        loop = l01_adapter.GatedLoop(width=8, rank=2, gate_rank=2, bound=0.5, arm='L4')
        direct = l01_adapter.GatedLoop(width=8, rank=2, gate_rank=2, bound=0.5, arm='L3')
        direct.load_state_dict(loop.state_dict())
        self.assertEqual(loop.trainable_parameters(), 2 * 8 * 2 + 2 * 8 * 2 + 8)
        self.assertAlmostEqual(float(torch.sigmoid(loop.gate_up.bias).mean()), 0.0179862, places=5)
        self.assertLess(float(loop.gate_down.weight.abs().max()), 0.1)
        torch.nn.init.normal_(loop.up.weight, std=5.0)             # a large adapter output
        torch.nn.init.constant_(loop.gate_up.bias, 4.0)            # and an open gate
        direct.load_state_dict(loop.state_dict())
        h1, h0, h2 = torch.randn(1, 5, 8), torch.randn(1, 5, 8), torch.randn(1, 5, 8)
        out = loop(h1, h0, h2)
        self.assertFalse(torch.equal(out, h1))
        # the bound holds per coordinate whatever the adapter output and the gate
        self.assertLess(float((out.float() - h1.float()).abs().max()), 0.5)
        self.assertGreater(float((out.float() - h1.float()).abs().max()), 0.1)
        # the direct module never reads h2; the loop does
        self.assertTrue(torch.equal(direct(h1, h0, h2), direct(h1, h0)))
        self.assertFalse(torch.equal(direct(h1, h0, h2), out))
        out.float().sum().backward()
        self.assertGreater(float(loop.gate_down.weight.grad.abs().sum()), 0.0)
        for bad in ({'arm': 'L2'}, {'bound': 0.0}):
            with self.assertRaises(ValueError):
                l01_adapter.GatedLoop(width=8, rank=2, gate_rank=2, **bad)

    def test_registered_size(self):
        import l01_adapter
        self.assertEqual(l01_adapter.GatedLoop().trainable_parameters(),
                         l01_worker.config('L4', None)['trainable_parameters'])
        self.assertEqual(l01_adapter.WINDOW, (15, 16))

    def test_probe_statistics_and_parameter_change(self):
        import l01_adapter
        from response_ce import response_ce
        loop = l01_adapter.GatedLoop(width=8, rank=2, gate_rank=2, bound=0.5, arm='L4')
        weights = torch.randn(8, 50, generator=torch.Generator().manual_seed(1))
        logits = lambda h: h.float() @ weights
        rows = [{'ids': [1, 2, 3, 4, 5], 'start': 2, 'token_record_sha256': '%064d' % i} for i in range(3)]
        check = lambda: None
        at_zero = l01_worker.probe(loop, self.hidden, logits, rows, check, device='cpu')
        plain = [float(response_ce(self.hidden(None, torch.tensor(row['ids']), False), torch.tensor(row['ids']),
                                   row['start'], logits)) for row in rows]
        self.assertEqual(at_zero['row_losses'], plain)
        self.assertEqual((at_zero['residual_rms_over_h1_rms'], at_zero['mean_gate_on_response'] > 0),
                         (0.0, True))
        rms_h1, rms_change = l01_worker.state_statistics(self.hidden, rows, check, device='cpu')
        self.assertGreater(rms_h1, 0.0)
        self.assertGreater(rms_change, 0.0)
        self.assertNotEqual(rms_h1, rms_change)
        initial = {name: tensor.detach().clone() for name, tensor in loop.state_dict().items()}
        self.assertTrue(all(value == 0.0 for value in l01_worker.parameter_change(loop, initial).values()))
        torch.nn.init.normal_(loop.up.weight, std=0.5)
        moved = l01_worker.probe(loop, self.hidden, logits, rows, check, device='cpu')
        self.assertNotEqual(moved['row_losses'], plain)
        self.assertGreater(moved['residual_rms_over_h1_rms'], 0.0)
        # the gate still starts nearly closed: the added residual is far below the bound
        self.assertLess(moved['residual_rms_over_h1_rms'], 0.05)
        change = l01_worker.parameter_change(loop, initial)
        self.assertGreater(change['up'], 0.0)
        self.assertEqual(change['down'], 0.0)

    def test_parameter_change_moves_the_stored_state_too(self):
        """The first L4 training on the real model stopped before its first update: the
        parameters were moved to the CPU and the stored initial state stayed on the device.
        One CPU cannot show two devices, so the test holds every tensor that is moved."""
        import l01_adapter
        from unittest import mock
        loop = l01_adapter.GatedLoop(width=8, rank=2, gate_rank=2, bound=0.5, arm='L4')
        initial = {name: tensor.detach().clone() for name, tensor in loop.state_dict().items()}
        torch.nn.init.normal_(loop.up.weight, std=0.5)
        torch.nn.init.normal_(loop.gate_up.bias, std=0.5)
        squares = {name: float((p.detach().float() - initial[name].float()).pow(2).sum())
                   for name, p in loop.named_parameters()}
        moved, native = [], torch.Tensor.cpu
        with mock.patch.object(torch.Tensor, 'cpu', lambda self, *a, **k: moved.append(self) or native(self)):
            change = l01_worker.parameter_change(loop, initial)
        self.assertEqual(len(moved), 2 * len(squares))     # every parameter and every stored state
        self.assertAlmostEqual(change['up'], squares['up.weight'] ** 0.5, places=6)
        self.assertAlmostEqual(change['gate_up'], squares['gate_up.bias'] ** 0.5, places=6)
        self.assertEqual(change['gate_down'], 0.0)


if __name__ == '__main__':
    unittest.main()
