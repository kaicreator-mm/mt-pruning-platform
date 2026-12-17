"""B02 expert adapters and the training driver on toy tensors: mechanism checks only."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7', 'scripts/r38_r7/b02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import b02_worker  # sets up the pinned R5/R6.1 module paths; torch-free at import

try:
    import torch
except ImportError:
    torch = None

import b02_driver as driver
import b02_schedule as schedule


def toy_mlp(seed=0, experts=10, width=16, hidden=8):
    g = torch.Generator().manual_seed(seed)
    bank = lambda a, b: SimpleNamespace(packed=torch.randn(experts, a, b, generator=g) * 0.2, kind='q')
    return SimpleNamespace(router=torch.randn(experts, width, generator=g) * 0.5,
                           bias=torch.zeros(experts), gate=bank(hidden, width), up=bank(hidden, width),
                           down=bank(width, hidden), shared=torch.nn.Linear(width, width, bias=False))


def decode(rows, kind, dtype):
    return rows.to(dtype)


@unittest.skipUnless(torch is not None, 'torch not installed')
class ExpertAdapterTests(unittest.TestCase):
    def test_parameter_counts_and_zero_start(self):
        from expert_adapters import ExpertAdapter
        shared = ExpertAdapter(2048, schedule.LAYERS, 'shared', 8, 16)
        routed = ExpertAdapter(2048, schedule.LAYERS, 'routed', 4, 8, {3: [1, 2], 8: [0, 5], 15: [3, 4], 31: [7, 9]})
        self.assertEqual(shared.trainable_parameters(), 131072)
        self.assertEqual(routed.trainable_parameters(), 131072)
        self.assertTrue(driver.zero_output(shared) and driver.zero_output(routed))
        self.assertTrue(shared.has(3) and not shared.has(3, 4))
        self.assertTrue(routed.has(3, 2) and not routed.has(3, 7))
        with self.assertRaises(ValueError):
            routed(3, torch.zeros(1, 2, 2048), 7)
        with self.assertRaises(ValueError):
            ExpertAdapter(2048, (3, 8), 'routed', 4, 8, {3: [1]})
        with self.assertRaises(ValueError):
            ExpertAdapter(2048, (3, 8), 'shared', 4, 8, {3: [1]})

    def test_decorated_moe_is_the_grouped_moe_until_an_adapter_moves(self):
        import fast_moe
        from expert_adapters import ExpertAdapter, adapted_grouped_moe
        mlp, x = toy_mlp(), torch.randn(2, 7, 16, requires_grad=True)
        zero3 = ExpertAdapter(16, (3,), 'shared', 4, 8)
        zero4 = ExpertAdapter(16, (3,), 'routed', 4, 8, {3: [0, 1]})
        plain = fast_moe.grouped_moe(mlp, x, decode)
        self.assertTrue(torch.equal(plain, adapted_grouped_moe(mlp, x, decode)))
        self.assertTrue(torch.equal(plain, adapted_grouped_moe(mlp, x, decode, adapter=zero3, layer=3)))
        self.assertTrue(torch.equal(plain, adapted_grouped_moe(mlp, x, decode, adapter=zero4, layer=3)))
        self.assertTrue(torch.equal(plain, adapted_grouped_moe(mlp, x, decode, adapter=zero3, layer=8)))
        for site in zero4.sites.values():
            torch.nn.init.normal_(site.up.weight, std=0.5)
        moved = adapted_grouped_moe(mlp, x, decode, adapter=zero4, layer=3)
        self.assertFalse(torch.equal(plain, moved))
        moved.sum().backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in zero4.parameters() if p.grad is not None), 0.0)
        self.assertIsNotNone(x.grad)

    def test_composite_and_routing_mass(self):
        from expert_adapters import ExpertAdapter, composite, routing_mass
        attention = SimpleNamespace(layers_selected=(3, 8))
        expert = ExpertAdapter(16, (3,), 'shared', 4, 8)
        self.assertEqual(composite(None), (None, None))
        self.assertEqual(composite(attention), (attention, None))
        self.assertEqual(composite(expert), (None, expert))
        self.assertEqual(composite((attention, expert)), (attention, expert))
        with self.assertRaises(ValueError):
            composite((attention,))
        mlp, x = toy_mlp(), torch.randn(3, 5, 16)
        total = sum(routing_mass(mlp, x).values())
        self.assertAlmostEqual(total, 15 * 2.826, places=3)

    def test_driver_update_moves_and_reload_verifies(self):
        device = 'cpu'
        big = driver.build('F3', {}, device)
        self.assertEqual(sum(p.numel() for p in driver.trainable(big)), schedule.BUDGET)
        from expert_adapters import ExpertAdapter
        adapter = ExpertAdapter(16, (3,), 'shared', 4, 8)
        weight = torch.randn(16, 16)
        hidden = lambda adapter, ids, training: (
            lambda v: v + adapter(3, v))(torch.nn.functional.one_hot(ids, 16).float().unsqueeze(0))
        logits = lambda v: v @ weight
        rows = [{'ids': [1, 2, 3, 4], 'start': 2, 'response_ids': [3, 4], 'token_record_sha256': 'a',
                 'direction': 'my-zh'},
                {'ids': [5, 6, 7, 8], 'start': 2, 'response_ids': [7, 8], 'token_record_sha256': 'b',
                 'direction': 'zh-my'}]
        opt = driver.optimizer(adapter)
        first = driver.update(adapter, rows, hidden, logits, opt, 1, lambda: None, device=device)
        self.assertTrue(first['loss'] > 0 and not driver.zero_output(adapter))
        self.assertEqual(first['sites_received']['3'], {'rows': 2, 'tokens': 4})
        self.assertEqual(first['supervised_tokens'], {'my-zh': 2, 'zh-my': 2})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '001.pt'
            sha = driver.save(path, adapter, opt, 1, {'arm': 'F3'})
            toy = lambda arm, selection, device: ExpertAdapter(16, (3,), 'shared', 4, 8)
            fresh, fresh_opt, info, state = driver.verified_reload(path, 'F3', {}, device, 1, builder=toy)
            self.assertEqual(info['identity'], driver.identity(adapter))
            self.assertEqual(state['step'], 1)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(
                driver.trainable(adapter), driver.trainable(fresh))))
            with self.assertRaises(RuntimeError):
                driver.verified_reload(path, 'F3', {}, device, 2, builder=toy)
            self.assertEqual(len(sha), 64)

    def test_the_composite_hidden_closes_with_the_output_norm(self):
        """The first registration returned the raw residual stream; the plain path returns
        model.norm(x) after the last block, and so must the composite path."""
        from unittest import mock
        import expert_adapters
        width, vocab = 6, 20
        model = SimpleNamespace(emb=torch.randn(vocab, width), emb_kind='f32',
                                norm=lambda value: value * 0.5 - 1.0, blocks=[object()])

        def blocks(all_blocks, x, attention, experts, **options):
            self.assertEqual(len(all_blocks), 1)
            self.assertIsNone(attention)
            self.assertIsNone(experts)
            return x * 3.0

        ids = torch.tensor([1, 2, 3])
        with mock.patch.object(expert_adapters, 'run_blocks', blocks):
            hidden = expert_adapters.make_hidden(model, decode=lambda packed, kind: packed, kv=None, width=width)
            with torch.no_grad():
                none, pair = hidden(None, ids, False), hidden((None, None), ids, False)
        expected = model.norm(model.emb[ids.reshape(-1)].reshape(1, -1, width) * 3.0)
        self.assertTrue(torch.equal(none, expected) and torch.equal(pair, expected))

    def test_the_check_measurements_on_two_toy_paths(self):
        """measure_check, the exact code of the check phase, on a plain and a composite path."""
        import b02_worker as worker
        width, vocab, eos = 16, 24, 7
        g = torch.Generator().manual_seed(3)
        table, embedding = torch.randn(width, vocab, generator=g), torch.randn(vocab, width, generator=g)

        def plain(adapter, ids, training):
            x = embedding[ids.reshape(-1)].unsqueeze(0)
            return x if adapter is None else x + adapter(x)

        def composite(adapter, ids, training):
            # as the real one: a pair, or a bare expert adapter
            attention, expert = adapter if isinstance(adapter, tuple) else (None, adapter)
            x = embedding[ids.reshape(-1)].unsqueeze(0)
            return x + (0 if attention is None else attention(x)) + (0 if expert is None else expert(x))

        class Site(torch.nn.Module):
            def __init__(self):
                super().__init__()
                inner = torch.nn.ModuleDict({'down': torch.nn.Linear(width, 4, bias=False),
                                             'up': torch.nn.Linear(4, width, bias=False)})
                torch.nn.init.zeros_(inner['up'].weight)
                self.blocks = torch.nn.ModuleDict({'a': inner})

            def forward(self, value):
                return self.blocks['a'].up(self.blocks['a'].down(value))

        rows = [{'ids': [1, 2, 3, 4, 5], 'start': 4, 'token_record_sha256': 'long'},
                {'ids': [3, 1, 2], 'start': 2, 'token_record_sha256': 'short'}]
        longest = {'ids': [1, 2, 3, 4, 5, 6], 'start': 3, 'response_ids': [4, 5, 6],
                   'token_record_sha256': 'l', 'direction': 'my-zh'}
        paths, logits = {'F2': plain, 'F3': composite, 'F4': composite}, (lambda value: value @ table)
        zeros = {arm: Site() for arm in ('F2', 'F3', 'F4')}
        result = worker.measure_check(paths, logits, rows, zeros, eos, lambda: None, longest, device='cpu')
        self.assertEqual(result['zero_adapter_equals_base'],
                         {'F2': [True, True], 'F3': [True, True], 'F4': [True, True]})
        self.assertEqual(result['composite_path_equals_plain_path'], [True, True])
        self.assertEqual(result['check_rows'], ['long', 'short'])
        smoke = result['smoke_generation']
        self.assertEqual(result['plain_path_smoke_generation']['generated_ids_sha256'],
                         smoke['F0']['generated_ids_sha256'])
        self.assertEqual(sorted(smoke), ['F0', 'F2', 'F3', 'F4'])
        self.assertTrue(all(record['row'] == 'short' and 1 <= record['tokens'] <= worker.CHECK_TOKENS
                            for record in smoke.values()))
        self.assertEqual(len({record['generated_ids_sha256'] for record in smoke.values()}), 1)
        self.assertTrue(all(result['one_row_probe_memory'][arm]['loss'] > 0 for arm in zeros))
        self.assertEqual(result['one_row_probe_memory']['F3']['tokens'], 6)
        self.assertFalse(driver.zero_output(zeros['F3']))          # the memory probe moved the scratch adapters
        with self.assertRaisesRegex(RuntimeError, 'zero output'):  # a moved adapter stops the check
            worker.measure_check(paths, logits, rows, zeros, eos, lambda: None, longest, device='cpu')
        # a composite path that ends without the output norm, as the first registration did:
        # its zero adapter still equals itself, and the check stops on the plain-path gate
        def closed(adapter, ids, training):
            x = embedding[ids.reshape(-1)].unsqueeze(0)
            return 2.0 * (x if adapter is None else x + adapter(x))

        def raw(adapter, ids, training):
            attention, expert = adapter if isinstance(adapter, tuple) else (None, adapter)
            x = embedding[ids.reshape(-1)].unsqueeze(0)
            return x + (0 if attention is None else attention(x)) + (0 if expert is None else expert(x))

        with self.assertRaisesRegex(RuntimeError, 'not the plain path'):
            worker.measure_check({'F2': closed, 'F3': raw, 'F4': raw}, logits, rows,
                                  {arm: Site() for arm in ('F2', 'F3', 'F4')}, eos, lambda: None, longest,
                                  device='cpu')
        moved = {arm: Site() for arm in ('F2', 'F3', 'F4')}
        torch.nn.init.normal_(moved['F3'].blocks['a'].up.weight, std=0.5)
        former, driver.zero_output = driver.zero_output, (lambda adapter: True)
        try:
            with self.assertRaisesRegex(RuntimeError, 'changes the logits'):
                worker.measure_check(paths, logits, rows, moved, eos, lambda: None, longest, device='cpu')
        finally:
            driver.zero_output = former


if __name__ == '__main__':
    unittest.main()
