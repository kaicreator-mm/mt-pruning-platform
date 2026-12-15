import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for rel in ('scripts/r38_r4/l02', 'scripts/r38_r5/b01'):
    sys.path.insert(0, str(ROOT / rel))

import torch
from torch import nn

import kv_generate
from adapter import MultiLayerOutputAdapter

THETA = 100.0
WIDTH, Q, KV, HEAD, HIDDEN, VOCAB = 16, 8, 2, 4, 24, 40
EOS = 3


class Norm(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(n) * 0.5 + 0.75)

    def forward(self, x):
        z = x.float()
        return z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5) * self.weight


class Block(nn.Module):
    """Independent re-implementation of the pinned block math at toy size."""

    def __init__(self):
        super().__init__()
        self.n1, self.n2 = Norm(WIDTH), Norm(WIDTH)
        self.q, self.k, self.v = nn.Linear(WIDTH, Q * HEAD), nn.Linear(WIDTH, KV * HEAD), nn.Linear(WIDTH, KV * HEAD)
        self.o = nn.Linear(Q * HEAD, WIDTH)
        self.qn, self.kn = Norm(HEAD), Norm(HEAD)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, WIDTH))

    def forward(self, x, hook=None):
        b, n, _ = x.shape
        y = self.n1(x)
        q = self.qn(self.q(y).reshape(b, n, Q, HEAD).transpose(1, 2))
        k = self.kn(self.k(y).reshape(b, n, KV, HEAD).transpose(1, 2))
        v = self.v(y).reshape(b, n, KV, HEAD).transpose(1, 2)
        inv = 1. / (THETA ** (torch.arange(0, HEAD, 2, dtype=torch.float32) / HEAD))
        t = torch.arange(n, dtype=torch.float32)[:, None] * inv
        emb = torch.cat((t, t), -1)
        c, s = emb.cos(), emb.sin()
        u, w = q.chunk(2, -1)
        q = q * c + torch.cat((-w, u), -1) * s
        u, w = k.chunk(2, -1)
        k = (k * c + torch.cat((-w, u), -1) * s).repeat_interleave(Q // KV, dim=1)
        v = v.repeat_interleave(Q // KV, dim=1)
        a = q @ k.transpose(-2, -1) * HEAD ** -0.5
        a = a.masked_fill(torch.ones((n, n), dtype=torch.bool).triu(1), float('-inf'))
        z = (a.softmax(-1, dtype=torch.float32) @ v).transpose(1, 2).contiguous().reshape(b, n, -1)
        out = self.o(z)
        x = x + (out if hook is None else hook(out))
        return x + self.mlp(self.n2(x))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Parameter(torch.randn(VOCAB, WIDTH))
        self.emb_kind = 'toy'
        self.blocks = nn.ModuleList(Block() for _ in range(5))
        self.norm = Norm(WIDTH)
        self.head = nn.Parameter(torch.randn(VOCAB, WIDTH) * 2.0)

    def embed(self, ids):
        return self.emb[ids].reshape(1, len(ids), WIDTH)

    def hidden(self, ids, hook_of):
        x = self.embed(ids)
        for index, block in enumerate(self.blocks):
            x = block(x, hook_of(index))
        return self.norm(x)

    def logits(self, x):
        return (x.float() @ self.head.T)


def decode_toy(packed, _kind, dtype=None):
    return packed.to(dtype or packed.dtype)


class ToyBank(nn.Module):
    """Expert bank with the i61 layout: one packed (experts, out, in) buffer."""

    def __init__(self, out, inn, experts):
        super().__init__()
        self.register_buffer('packed', torch.randn(experts, out, inn) * 0.3)
        self.kind = 'toy'

    def forward(self, x, expert):
        return torch.nn.functional.linear(x, decode_toy(self.packed[expert], self.kind, x.dtype))


class ToyMoE(nn.Module):
    """Independent re-implementation of the pinned MoE forward at toy size."""

    def __init__(self, width, hidden, experts, top_k):
        super().__init__()
        self.register_buffer('router', torch.randn(experts, width))
        self.register_buffer('bias', torch.randn(experts) * 0.1)
        self.gate, self.up, self.down = ToyBank(hidden, width, experts), ToyBank(hidden, width, experts), ToyBank(width, hidden, experts)
        self.shared = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))
        self.top_k = top_k

    def forward(self, x):
        shape = x.shape
        v = x.reshape(-1, x.shape[-1])
        p = torch.nn.functional.linear(v.float(), self.router).sigmoid()
        ids = (p + self.bias).topk(self.top_k, dim=-1, sorted=False).indices
        weights = p.gather(1, ids)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * 2.826
        z = torch.zeros_like(v)
        for expert in ids.unique().tolist():
            row, slot = torch.where(ids == expert)
            u = v[row]
            y = self.down(torch.nn.functional.silu(self.gate(u, expert)) * self.up(u, expert), expert)
            z.index_add_(0, row, (y * weights[row, slot, None]).to(v.dtype))
        return (z + self.shared(v)).reshape(shape)


def full_prefix(model, ids, adapter, layers):
    def hook_of(index):
        if adapter is None or index not in layers:
            return None
        return lambda projected: adapter(index, projected)
    return model.logits(model.hidden(ids, hook_of)[:, -1:])


def full_greedy(model, prompt, adapter, layers, cap):
    new = []
    for _ in range(cap):
        token = int(full_prefix(model, prompt + new, adapter, layers).argmax(-1))
        new.append(token)
        if token == EOS:
            break
    return new


class KVTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = Model()

    def decoder(self, layers):
        return kv_generate.KVDecoder(self.model, layers, theta=THETA, decode=decode_toy)

    def test_prefill_matches_block_forward_bitwise_and_keeps_keys(self):
        x = self.model.embed([1, 5, 2, 9, 4, 7])
        running = x
        for block in self.model.blocks:
            out, keys, values = kv_generate.prefill_block(block, running, None, THETA)
            self.assertTrue(torch.equal(out, block(running)))
            self.assertEqual((tuple(keys.shape), tuple(values.shape)), ((1, KV, 6, HEAD), (1, KV, 6, HEAD)))
            running = out

    def test_cache_equals_full_recomputation_after_decoding(self):
        prompt = [1, 5, 2, 9, 4, 7, 8]
        decoder = self.decoder(())
        decoder.prefill(prompt, None)
        for token in (6, 2, 11, 0, 5, 9):
            decoder.step(token)
        whole = prompt + [6, 2, 11, 0, 5, 9]
        x = self.model.embed(whole)
        # Batched products pick their rounding by matrix shape, so even prompt positions can
        # differ by an ulp between a 7-token and a 13-token pass; decoded positions differ
        # by the same floating-point order only.
        for index, block in enumerate(self.model.blocks):
            x, keys, values = kv_generate.prefill_block(block, x, None, THETA)
            for recomputed, cached in ((keys, decoder.cache[index][0]), (values, decoder.cache[index][1])):
                self.assertLess(float((recomputed[:, :, :len(prompt)] - cached[:, :, :len(prompt)]).abs().max()), 1e-5)
                self.assertTrue(torch.allclose(recomputed, cached, atol=1e-4, rtol=1e-4))
        self.assertEqual(decoder.position, len(whole) - 1)

    def test_cached_greedy_matches_full_prefix_with_and_without_adapter(self):
        layers = (0, 1, 3, 4)
        adapter = MultiLayerOutputAdapter(WIDTH, layers, rank=2, alpha=4)
        with torch.no_grad():
            # A nonzero up projection makes the adapter change the trajectory.
            for name, parameter in adapter.named_parameters():
                if name.endswith('up.weight'):
                    parameter.copy_(torch.randn_like(parameter) * 0.05)
        for candidate in (None, adapter):
            for prompt in ([1, 5, 2, 9, 4, 7], [8, 0, 12, 3, 6, 2, 2, 14], [9]):
                row = {'ids': prompt, 'start': len(prompt), 'generation_cap': 12}
                expected = full_greedy(self.model, prompt, candidate, layers, 12)
                new, comparisons = kv_generate.cached_greedy(
                    self.decoder(layers), row, candidate, EOS, full_logits=lambda a, ids: full_prefix(self.model, ids, a, layers),
                    probe_steps=12)
                self.assertEqual(new, expected)
                self.assertTrue(all(c['argmax_equal'] for c in comparisons))
                self.assertLess(max(c['max_abs_logit_diff'] for c in comparisons), 2e-4)

    def test_validate_decoder_reports_identity_and_divergence(self):
        layers = (0, 1, 2, 4)
        rows = [{'ids': [1, 5, 2, 9, 4, 7], 'start': 6, 'generation_cap': 10,
                 'direction': 'my-zh', 'token_record_sha256': 'a'},
                {'ids': [8, 0, 12, 3], 'start': 4, 'generation_cap': 10,
                 'direction': 'zh-my', 'token_record_sha256': 'b'}]
        adapters = {'BASE': None, 'B01': MultiLayerOutputAdapter(WIDTH, layers, rank=2, alpha=4)}
        reference = {arm: {} for arm in adapters}
        for arm, adapter in adapters.items():
            for row in rows:
                reference[arm][row['token_record_sha256']] = kv_generate.digest_ids(
                    full_greedy(self.model, row['ids'], adapter, layers, 10))
        report = kv_generate.validate_decoder(
            self.decoder(layers), rows, reference, adapters=adapters,
            full_logits=lambda a, ids: full_prefix(self.model, ids, a, layers), eos=EOS,
            check=lambda: None, probe={'BASE': [0]}, probe_steps=3)
        self.assertEqual(report['arms']['BASE']['identical_rows'], 2)
        self.assertEqual(report['arms']['B01']['identical_rows'], 2)
        # A comparison is recorded for every decoded step up to the probe limit, EOS included.
        first_tokens = full_greedy(self.model, rows[0]['ids'], None, layers, 10)
        self.assertEqual(len(report['logit_probes']), min(3, len(first_tokens)))
        self.assertTrue(all(row['identical_to_full_prefix'] for row in report['rows']))
        reference['BASE']['a'] = '0' * 64
        report = kv_generate.validate_decoder(
            self.decoder(layers), rows, reference, adapters=adapters,
            full_logits=lambda a, ids: full_prefix(self.model, ids, a, layers), eos=EOS,
            check=lambda: None, probe={}, probe_steps=0)
        self.assertEqual(report['arms']['BASE']['identical_rows'], 1)
        self.assertFalse(report['rows'][0]['identical_to_full_prefix'])

    def test_validate_decoder_diagnoses_a_real_divergence(self):
        layers = (0, 1, 2, 3)
        rows = [{'ids': [1, 5, 2, 9, 4, 7], 'start': 6, 'generation_cap': 8,
                 'direction': 'my-zh', 'token_record_sha256': 'a'}]
        adapters = {'BASE': None}
        reference = {'BASE': {'a': kv_generate.digest_ids(
            full_greedy(self.model, rows[0]['ids'], None, layers, 8))}}
        logits = lambda a, ids: full_prefix(self.model, ids, a, layers)

        def forced_decoder():
            # Third generated token of every decode (the check itself and its diagnosis):
            # the cached path demotes its leading logit by a wide margin.
            decoder, state = self.decoder(layers), {'n': 0}
            prefill, step = decoder.prefill, decoder.step

            def counting_prefill(*args, **kwargs):
                state['n'] = 0
                return prefill(*args, **kwargs)

            def forced(token):
                z = step(token)
                state['n'] += 1
                if state['n'] == 2:
                    z = z.clone()
                    z[0, 0, int(z.argmax(-1))] -= 5.0
                return z
            decoder.prefill, decoder.step = counting_prefill, forced
            return decoder

        cases = ((forced_decoder(), logits, kv_generate.TIE_EPSILON, 'NOT_A_TIE',
                  'KV_CACHE_DIVERGENCE_DO_NOT_USE'),
                 (forced_decoder(), logits, 100.0, 'TOP2_TIE',
                  'KV_CACHE_DIVERGES_ONLY_AT_TOP2_TIES'))
        for decoder, full_logits, epsilon, kind, status in cases:
            report = kv_generate.validate_decoder(
                decoder, rows, reference, adapters=adapters, full_logits=full_logits, eos=EOS,
                check=lambda: None, probe={}, probe_steps=0, tie_epsilon=epsilon)
            self.assertFalse(report['rows'][0]['identical_to_full_prefix'])
            self.assertEqual([(d['kind'], d['step'], d['arm']) for d in report['divergences']],
                             [(kind, 2, 'BASE')])
            self.assertGreater(report['divergences'][0]['cached_logit_gap'], 0.0)
            self.assertEqual(report['status'], status)

        def failing(a, ids):
            raise RuntimeError('logits unavailable')
        report = kv_generate.validate_decoder(
            forced_decoder(), rows, reference, adapters=adapters, full_logits=failing, eos=EOS,
            check=lambda: None, probe={}, probe_steps=0)
        self.assertEqual([(d['kind'], d['error']) for d in report['divergences']],
                         [('UNDIAGNOSED_ERROR', 'RuntimeError: logits unavailable')])
        self.assertEqual(report['status'], 'KV_CACHE_DIVERGENCE_DO_NOT_USE')

    def test_batched_expert_decode_matches_pinned_moe_bitwise(self):
        torch.manual_seed(11)
        mlp = ToyMoE(WIDTH, 6, experts=6, top_k=3)
        # Random routing exercises different expert subsets and orders.
        for _ in range(40):
            x = torch.randn(1, 1, WIDTH)
            self.assertTrue(torch.equal(kv_generate.moe_single_token(mlp, x, decode_toy, top_k=3), mlp(x)))
        x = torch.randn(1, 3, WIDTH)
        self.assertTrue(torch.equal(kv_generate.moe_single_token(mlp, x, decode_toy, top_k=3), mlp(x)))

    def test_cached_greedy_through_routed_blocks_matches_full_prefix(self):
        torch.manual_seed(13)
        for block in self.model.blocks[1:]:
            block.mlp = ToyMoE(WIDTH, 6, experts=10, top_k=8)  # the pinned top-k
        layers = (0, 1, 2, 4)
        adapter = MultiLayerOutputAdapter(WIDTH, layers, rank=2, alpha=4)
        for candidate in (None, adapter):
            for prompt in ([1, 5, 2, 9, 4, 7], [8, 0, 12, 3, 6, 2, 2, 14]):
                row = {'ids': prompt, 'start': len(prompt), 'generation_cap': 12}
                expected = full_greedy(self.model, prompt, candidate, layers, 12)
                new, _ = kv_generate.cached_greedy(self.decoder(layers), row, candidate, EOS)
                self.assertEqual(new, expected)

    def test_first_divergence_locates_a_forced_mismatch(self):
        layers = (0, 1, 2, 3)
        decoder = self.decoder(layers)
        original, calls = decoder.step, []

        def forced(token):
            z = original(token)
            calls.append(token)
            if len(calls) == 2:  # third generated token: demote the leading logit by a wide margin
                z = z.clone()
                z[0, 0, int(z.argmax(-1))] -= 5.0
            return z

        decoder.step = forced
        row = {'ids': [1, 5, 2, 9, 4, 7], 'start': 6, 'generation_cap': 8}
        split = kv_generate.first_divergence(
            decoder, row, None, lambda a, ids: full_prefix(self.model, ids, a, layers), EOS, max_steps=8)
        self.assertEqual((split['step'], len(calls)), (2, 2))
        self.assertNotEqual(split['cached_token'], split['full_prefix_token'])
        # Each path prefers its own token; the gap is the logit distance between the two.
        self.assertGreater(split['full_prefix_logit_gap'], 0.0)
        self.assertGreater(split['cached_logit_gap'], 0.0)
        # Without the forced change both decoders agree on every step.
        decoder.step = original
        self.assertIsNone(kv_generate.first_divergence(
            decoder, row, None, lambda a, ids: full_prefix(self.model, ids, a, layers), EOS, max_steps=8))

    def test_geometry_is_derived_from_block(self):
        self.assertEqual(kv_generate.geometry(self.model.blocks[0]), (HEAD, Q, KV, Q // KV))
        broken = self.model.blocks[1]
        broken.q = nn.Linear(WIDTH, Q * HEAD + 2)
        with self.assertRaises(ValueError):
            kv_generate.geometry(broken)


if __name__ == '__main__':
    unittest.main()
