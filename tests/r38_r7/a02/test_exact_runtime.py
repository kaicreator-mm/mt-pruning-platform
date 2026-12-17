"""The padded decode runtime on a small random block: plumbing, not model quality.

Torch is optional here; without it the class is skipped, so the torch-free identity tests of
the A02 workers still run everywhere.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r7/a02', 'scripts/r38_r6_1', 'scripts/r38_r6/f01', 'scripts/r38_r6/b01',
           'scripts/r38_r5/b01', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:  # pragma: no cover
    torch = None


if torch is not None:
    def toy_decode(packed, kind, dtype=None):
        """The embedding and expert "dequantization" of the toy: the stored rows as they are."""
        return packed


    class Bank(nn.Module):
        def __init__(self, packed):
            super().__init__()
            self.register_buffer('packed', packed)
            self.kind = 'F16'


    class MoE(nn.Module):
        def __init__(self, width, experts, mid, generator):
            super().__init__()
            self.router = nn.Parameter(torch.randn(experts, width, generator=generator))
            self.bias = nn.Parameter(torch.zeros(experts))
            self.gate = Bank(torch.randn(experts, mid, width, generator=generator))
            self.up = Bank(torch.randn(experts, mid, width, generator=generator))
            self.down = Bank(torch.randn(experts, width, mid, generator=generator))
            self.shared = nn.Linear(width, width, bias=False)

        def forward(self, x):
            import fast_moe
            return fast_moe.grouped_moe(self, x, toy_decode)


    class Block(nn.Module):
        def __init__(self, width, head_dim, q_heads, kv_heads, experts, mid, generator):
            super().__init__()
            self.n1, self.n2 = nn.RMSNorm(width), nn.RMSNorm(width)
            self.qn, self.kn = nn.RMSNorm(head_dim), nn.RMSNorm(head_dim)
            self.q = nn.Linear(width, q_heads * head_dim, bias=False)
            self.k = nn.Linear(width, kv_heads * head_dim, bias=False)
            self.v = nn.Linear(width, kv_heads * head_dim, bias=False)
            self.o = nn.Linear(q_heads * head_dim, width, bias=False)
            self.mlp = MoE(width, experts, mid, generator)
            for part in (self.q, self.k, self.v, self.o, self.mlp.shared):
                nn.init.normal_(part.weight, std=0.05, generator=generator)


    class Model(nn.Module):
        def __init__(self, seed=3):
            super().__init__()
            generator = torch.Generator().manual_seed(seed)
            self.blocks = nn.ModuleList([Block(16, 8, 4, 2, 10, 12, generator) for _ in range(3)])
            self.emb = nn.Parameter(torch.randn(40, 16, generator=generator))
            self.emb_kind = 'F16'
            self.norm = nn.RMSNorm(16)
            self.logits = nn.Linear(16, 40, bias=False)

        def forward(self, token):
            raise AssertionError('the toy model is only used through the decoders')


@unittest.skipIf(torch is None, 'torch is not installed')
class ExactRuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = Model()
        self.decode = toy_decode

    def test_padded_grouped_moe_equals_the_ordinary_forward(self):
        import fast_moe
        import exact_runtime
        x = torch.randn(1, 9, 16)
        expected = fast_moe.grouped_moe(self.model.blocks[0].mlp, x, self.decode)
        for min_rows in (2, 3, 8):
            actual = exact_runtime.padded_grouped_moe(self.model.blocks[0].mlp, x, self.decode,
                                                      min_rows=min_rows)
            self.assertTrue(torch.equal(actual, expected))
        single = torch.randn(1, 1, 16)
        self.assertTrue(torch.equal(exact_runtime.padded_grouped_moe(self.model.blocks[0].mlp, single,
                                                                     self.decode, min_rows=4),
                                    fast_moe.grouped_moe(self.model.blocks[0].mlp, single, self.decode)))

    def test_padded_decode_block_keeps_one_key_and_value(self):
        import kv_generate
        import exact_runtime
        block = self.model.blocks[0]
        import fast_moe
        grouped = lambda mlp, value: fast_moe.grouped_moe(mlp, value, self.decode)
        prompt = torch.randn(1, 7, 16)
        _, keys, values = kv_generate.prefill_block(block, prompt, None, experts=grouped)
        token = torch.randn(1, 1, 16)
        for copies in (2, 5):
            out, padded_keys, padded_values = exact_runtime.padded_decode_block(
                block, token.repeat(1, copies, 1), keys, values, 7)
            self.assertEqual(padded_keys.shape[2], 8)
            self.assertEqual(padded_values.shape[2], 8)
            for row in range(1, copies):
                self.assertTrue(torch.equal(out[:, row], out[:, 0]))
        ordinary, ordinary_keys, _ = kv_generate.decode_block(block, token, keys, values, 7,
                                                              experts=grouped)
        self.assertTrue(torch.equal(padded_keys, ordinary_keys))
        self.assertTrue(torch.equal(out[:, 0], ordinary))

    def test_padded_decoder_matches_the_ordinary_decoder(self):
        import kv_generate
        import exact_runtime
        layers = (1,)
        prompt = [3, 4, 5, 6]
        ordinary = kv_generate.KVDecoder(self.model, layers, decode=self.decode)
        for min_rows, padded in ((2, False), (2, True), (8, True)):
            runtime = exact_runtime.Runtime(self.decode, min_rows=min_rows, padded_experts=padded)
            decoder = runtime.decoder(self.model, layers)
            self.assertEqual(decoder.min_rows, min_rows)
            expected = ordinary.prefill(prompt, None)
            actual = decoder.prefill(prompt, None)
            for _ in range(3):
                self.assertTrue(torch.equal(actual, expected))
                token = int(expected.argmax(-1))
                expected = ordinary.step(token)
                actual = decoder.step(token)
            self.assertEqual(decoder.stats()['min_rows'], min_rows)
        exact_runtime.Runtime.restore()

    def test_runtime_full_logits_match_the_r61_full_prefix(self):
        import kv_generate
        import memory_runtime
        import exact_runtime
        ids = [3, 4, 5, 6, 7]
        layers = (1,)
        expected = memory_runtime.full_prefix_logits(self.model, ids, None, layers, None,
                                                     decode=self.decode, theta=kv_generate.ROPE_THETA)
        for padded in (False, True):
            runtime = exact_runtime.Runtime(self.decode, padded_experts=padded)
            actual = runtime.full_logits(self.model, ids, None, layers, None, len(ids))
            self.assertTrue(torch.equal(actual, expected))
        exact_runtime.Runtime.restore()

    def test_moe_entry_is_restored(self):
        import fast_moe
        import kv_generate
        import exact_runtime
        runtime = exact_runtime.Runtime(self.decode, padded_experts=True)
        runtime.decoder(self.model, ())
        self.assertIsNot(kv_generate.moe_single_token, fast_moe.grouped_moe)
        exact_runtime.Runtime.restore()
        self.assertIs(kv_generate.moe_single_token, fast_moe.grouped_moe)


if __name__ == '__main__':
    unittest.main()
