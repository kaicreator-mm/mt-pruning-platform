"""R38-R8 A02: the post-MoE compensation on a toy MoE model, and the metrics of the probe.

The toy has the attribute structure `kv_generate.prefill_block` reads (n1, q, qn, k, kn, v, o,
n2, mlp with a router and a bias) with dense toy experts; the grouped MoE is replaced by a
differentiable toy function so that gradients reach the compensation at every selected layer.
Torch is needed; the tests are skipped on a host without it.
"""
import importlib.util
import sys
import unittest
from pathlib import Path

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = type('NoTorch', (), {'Module': object})      # the toy classes exist but their tests are skipped

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r8', 'scripts/r38_r8/a02', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01',
           'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

spec = importlib.util.spec_from_file_location('_r8_gradient_worker', str(ROOT / 'scripts/r38_r8/a02/gradient_worker.py'))
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class ToyRms(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.5, 1.5, width))

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * self.weight


class ToyRouted(nn.Module):
    """A MoE with a router, a bias and dense toy experts."""

    def __init__(self, width, experts, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.router = nn.Parameter(torch.randn(experts, width, generator=generator) * 0.2)
        self.bias = nn.Parameter(torch.zeros(experts))
        self.table = nn.Parameter(torch.randn(experts, width, width, generator=generator) * 0.05)


def toy_grouped(mlp, value, decode, top_k=8):
    """Top-k routing as the pinned MoE does it, with dense toy experts; differentiable in value."""
    flat = value.reshape(-1, mlp.router.shape[1])
    probability = torch.sigmoid(flat.float() @ mlp.router.float().T)
    ids = (probability + mlp.bias).topk(top_k, dim=-1, sorted=False).indices
    weights = probability.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    out = torch.zeros_like(flat)
    for slot in range(top_k):
        expert = ids[:, slot]
        product = (flat[:, None, :] @ mlp.table[expert].transpose(-1, -2)).squeeze(1)   # (rows, width)
        out = out + product * weights[:, slot, None]
    return out.reshape(value.shape)


class ToyBlock(nn.Module):
    def __init__(self, width, seed, routed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        make = lambda out: nn.Linear(width, out, bias=False)  # noqa: E731
        self.n1, self.q, self.qn, self.k, self.kn, self.v = ToyRms(width), make(2 * (width // 2)), ToyRms(width // 2), \
            make(width // 2), ToyRms(width // 2), make(width // 2)
        self.o, self.n2 = make(width), ToyRms(width)
        self.mlp = ToyRouted(width, 16, seed) if routed else nn.Linear(width, width, bias=False)
        for parameter in self.parameters():
            parameter.data.normal_(generator=generator, std=0.2)
            parameter.requires_grad_(False)


class ToyModel(nn.Module):
    def __init__(self, width=16, blocks=5, vocab=64):
        super().__init__()
        generator = torch.Generator().manual_seed(3)
        self.emb = nn.Parameter(torch.randn(vocab, width, generator=generator), requires_grad=False)
        self.emb_kind = None
        self.blocks = nn.ModuleList([ToyBlock(width, 10 + i, i != 1) for i in range(blocks)])
        self.norm = ToyRms(width)
        self.norm.weight.requires_grad_(False)
        self.head = nn.Linear(width, vocab, bias=False)
        self.head.weight.data.normal_(generator=generator, std=0.3)
        self.head.weight.requires_grad_(False)

    def logits(self, hidden):
        return self.head(hidden)


@unittest.skipUnless(torch is not None, 'torch is not installed')
class PostMoETests(unittest.TestCase):
    def setUp(self):
        import post_moe
        self.post_moe = post_moe
        self.kv = importlib.import_module('kv_generate')
        self.model = ToyModel()
        self.decode = lambda packed, kind: packed
        self.hidden = post_moe.make_hidden(self.model, decode=self.decode, kv=self.kv, width=16, grouped=toy_grouped)
        self.ids = torch.tensor([3, 4, 5, 6, 7, 8])
        torch.manual_seed(1)

    def adapter(self, **options):
        return self.post_moe.PostMoELowRank(16, (2, 4), 3, **options)

    def test_a_zero_compensation_leaves_the_logits_bitwise_unchanged(self):
        zero = self.adapter()
        self.assertEqual(sum(int(p.count_nonzero()) for p in zero.up.parameters()), 0)
        with torch.no_grad():
            plain = self.hidden(None, self.ids, False)
            with_zero = self.hidden(zero, self.ids, False)
        self.assertTrue(torch.equal(plain, with_zero))
        self.assertTrue(torch.equal(self.model.logits(plain[:, -1:]), self.model.logits(with_zero[:, -1:])))

    def test_the_compensation_is_applied_at_its_layers_only(self):
        adapter = self.adapter(zero_up=False)
        calls = []
        original = adapter.forward
        adapter.forward = lambda layer, x, out: calls.append(layer) or original(layer, x, out)
        with torch.no_grad():
            plain, adapted = self.hidden(None, self.ids, False), self.hidden(adapter, self.ids, False)
        self.assertEqual(calls, [2, 4])
        self.assertFalse(torch.equal(plain, adapted))
        adapter.forward = original
        with self.assertRaises(ValueError):
            adapter(3, torch.zeros(2, 16), torch.zeros(2, 16))

    def test_gradients_reach_up_at_the_zero_start_and_both_projections_once_moved(self):
        from response_ce import response_ce
        zero = self.adapter()
        loss = response_ce(self.hidden(zero, self.ids, True), self.ids, 4, self.model.logits, chunk=8, training=True)
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in zero.up.parameters()), 0.0)
        self.assertEqual(sum(float(p.grad.abs().sum()) for p in zero.down.parameters()), 0.0)
        moved = self.adapter(zero_up=False)
        loss = response_ce(self.hidden(moved, self.ids, True), self.ids, 4, self.model.logits, chunk=8, training=True)
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in moved.down.parameters()), 0.0)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in moved.up.parameters()), 0.0)
        flat = self.post_moe.flattened_gradient(moved)
        self.assertEqual(flat.numel(), moved.parameter_count())
        self.assertEqual(moved.parameter_count(), 2 * 2 * 16 * 3)

    def test_the_checkpointed_training_forward_is_the_eval_forward(self):
        adapter = self.adapter(zero_up=False)
        with torch.no_grad():
            self.hidden(adapter, self.ids, True)
            evaluated = self.hidden(adapter, self.ids, False)
        torch.testing.assert_close(self.hidden(adapter, self.ids, True), evaluated, rtol=1e-5, atol=1e-6)

    def test_a_trainable_base_is_refused(self):
        self.model.blocks[1].mlp.weight.requires_grad_(True)          # the dense block
        with self.assertRaises(ValueError):
            self.hidden(None, self.ids, False)

    def test_a_parameter_without_gradient_is_refused(self):
        adapter = self.adapter()
        with self.assertRaises(RuntimeError):
            self.post_moe.flattened_gradient(adapter)


@unittest.skipUnless(torch is not None, 'torch is not installed')
class MetricTests(unittest.TestCase):
    def test_the_metrics_of_a_constructed_probe(self):
        # four rows: two of each direction; the my-zh gradients point along e0, zh-my along e1
        G = torch.tensor([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.0, 3.0]])
        tokens = torch.tensor([1.0, 3.0, 2.0, 4.0])
        metrics = worker.state_metrics(G, tokens, ['my-zh', 'my-zh', 'zh-my', 'zh-my'],
                                       ['p1', 'p2', 'p1', 'p2'], (3,), 1, 1)
        self.assertEqual(metrics['by_direction']['my-zh']['token_sum_norm'], 7.0)      # 1*1 + 2*3
        self.assertEqual(metrics['by_direction']['my-zh']['row_sum_norm'], 3.0)        # 1 + 2
        self.assertEqual(metrics['by_direction']['zh-my']['token_sum_norm'], 14.0)     # 1*2 + 3*4
        self.assertEqual(metrics['between_directions'], {'cos_token_sum': 0.0, 'cos_row_sum': 0.0})
        self.assertEqual(metrics['within_direction'], {'my-zh': 1.0, 'zh-my': 1.0})
        self.assertEqual(metrics['paired_rows'], [{'sample_id': 'p1', 'cosine': 0.0}, {'sample_id': 'p2', 'cosine': 0.0}])
        # the slices of the layers carry the whole gradient
        total = metrics['by_direction']['my-zh']['per_layer_gradient_norm']
        self.assertEqual(total, {'3': 3.0})

    def test_opposing_directions_and_a_single_row(self):
        G = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        metrics = worker.state_metrics(G, torch.tensor([2.0, 2.0]), ['my-zh', 'zh-my'], ['a', 'b'], (3,), 1, 1)
        self.assertAlmostEqual(metrics['between_directions']['cos_row_sum'], -1.0, places=6)
        self.assertIsNone(metrics['within_direction']['my-zh'])
        self.assertEqual(metrics['paired_rows'], [])

    def test_the_parameter_order_must_be_the_layer_order(self):
        with self.assertRaises(RuntimeError):
            worker.per_layer(torch.ones(3), (3,), 1, 1)


class WorkerPlumbingTests(unittest.TestCase):
    def test_the_probe_batch_and_the_forwarded_arguments(self):
        args = worker.build_parser().parse_args(['controller', '--source-commit', 'c', '--phase', 'gradient',
                                                 '--splits-sha256', 'a' * 64, '--grouped'])
        self.assertEqual(worker.resolve_batch(args), 'r38-r8-a02-gradient-v1')
        self.assertEqual(worker.forward(args), ['--phase', 'gradient', '--version', '1', '--splits-sha256', 'a' * 64,
                                                '--grouped'])
        self.assertEqual(worker.LEASE, (120, 7000))
        self.assertEqual(worker.STATES, ('zero_up', 'seeded'))
        self.assertEqual(worker.GROUPS, {'gradient': 'fit', 'cal_gradient': 'cal'})
        for phase, group in worker.GROUPS.items():
            self.assertIn(group, worker.PROBE_RULES[phase])
            self.assertTrue(all(ord(c) < 128 for c in worker.PROBE_RULES[phase]))
        self.assertEqual(worker.resolve_batch(worker.build_parser().parse_args(
            ['controller', '--source-commit', 'c', '--phase', 'cal_gradient', '--version', '1',
             '--splits-sha256', 'a' * 64])), 'r38-r8-a02-calgradient-v1')


if __name__ == '__main__':
    unittest.main()
