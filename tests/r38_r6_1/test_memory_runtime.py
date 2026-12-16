"""The memory residual on the cached decoder against full-prefix computation (torch, CPU)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r6_1', 'scripts/r38_r5/b01', 'scripts/r38_r4/l02', 'tests/r38_r5/b01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import torch

import kv_generate
import memory_runtime
import test_kv_generate as toy


class FakeMemory:
    """A deterministic residual with the Memory.forward call shape, at toy hidden width."""

    def forward(self, h, index):
        scale = (index.float() / 120832.0).mean(-1, keepdim=True)
        return h + 0.2 * scale

    __call__ = forward


def residual(mode='prompt', span=None, enabled=True):
    return memory_runtime.MemoryResidual(FakeMemory(), mode=mode, span=span, enabled=enabled, layer=3)


class MemoryRuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = toy.Model()
        self.layers = (0, 1, 3, 4)
        self.adapter = toy.MultiLayerOutputAdapter(toy.WIDTH, self.layers, rank=2, alpha=4)
        with torch.no_grad():
            for name, parameter in self.adapter.named_parameters():
                if name.endswith('up.weight'):
                    parameter.copy_(torch.randn_like(parameter) * 0.05)

    def decoder(self, mode='prompt', span=None, enabled=True):
        return memory_runtime.MemoryKVDecoder(
            self.model, self.layers, residual(mode, span, enabled), theta=toy.THETA, decode=toy.decode_toy)

    def full_logits(self, mode, span, adapter, ids, prompt_tokens=None):
        return memory_runtime.full_prefix_logits(
            self.model, ids, adapter, self.layers, residual(mode, span), decode=toy.decode_toy,
            theta=toy.THETA, prompt_tokens=prompt_tokens)

    def greedy(self, decoder, prompt, adapter, cap=12):
        new = []
        z = decoder.prefill(prompt, adapter)
        for _ in range(cap):
            token = int(z.argmax(-1))
            new.append(token)
            if token == toy.EOS:
                break
            z = decoder.step(token)
        return new

    def test_cached_memory_matches_full_prefix_with_and_without_the_r5_adapter(self):
        for mode, span in (('prompt', None), ('source', (1, 4))):
            for adapter in (None, self.adapter):
                for prompt in ([1, 5, 2, 9, 4, 7], [8, 0, 12, 3, 6, 2, 2, 14]):
                    decoder = self.decoder(mode, span)
                    row = {'ids': prompt, 'start': len(prompt), 'generation_cap': 12}
                    new, comparisons = kv_generate.cached_greedy(
                        decoder, row, adapter, toy.EOS,
                        full_logits=lambda a, ids, m=mode, s=span, p=len(prompt): self.full_logits(
                            m, s, a, ids, p),
                        probe_steps=12)
                    expected = []
                    for _ in range(12):
                        token = int(self.full_logits(mode, span, adapter, prompt + expected,
                                                     len(prompt)).argmax(-1))
                        expected.append(token)
                        if token == toy.EOS:
                            break
                    self.assertEqual(new, expected, (mode, prompt, adapter is not None))
                    self.assertTrue(all(c['argmax_equal'] for c in comparisons))
                    self.assertLess(max(c['max_abs_logit_diff'] for c in comparisons), 3e-4)

    def test_off_is_the_ordinary_decoder_and_exactly_the_original_model(self):
        decoder = memory_runtime.decoder_factory(
            self.model, self.layers, residual(enabled=False), theta=toy.THETA, decode=toy.decode_toy)
        self.assertIs(type(decoder), kv_generate.KVDecoder)
        for prompt in ([1, 5, 2, 9, 4, 7], [8, 0, 12, 3, 6, 2]):
            self.assertEqual(self.greedy(decoder, prompt, None), toy.full_greedy(
                self.model, prompt, None, self.layers, 12))

    def test_cache_before_the_residual_is_shared_and_later_layers_follow_the_residual(self):
        plain = kv_generate.KVDecoder(self.model, self.layers, theta=toy.THETA, decode=toy.decode_toy)
        memory = self.decoder('prompt')
        prompt = [1, 5, 2, 9, 4, 7]
        plain.prefill(prompt, None)
        memory.prefill(prompt, None)
        for index in range(4):
            self.assertTrue(torch.equal(plain.cache[index][0], memory.cache[index][0]))
            self.assertTrue(torch.equal(plain.cache[index][1], memory.cache[index][1]))
        self.assertFalse(torch.equal(plain.cache[4][0], memory.cache[4][0]))
        plain.step(6)
        memory.step(6)
        self.assertTrue(torch.equal(plain.cache[3][0], memory.cache[3][0]))
        self.assertFalse(torch.equal(plain.cache[4][0], memory.cache[4][0]))

    def test_request_reset_and_source_target_boundary(self):
        decoder = self.decoder('source', (1, 3))
        decoder.prefill([8, 11, 12, 13, 14], None)
        first = decoder.residual._history
        decoder.prefill([1, 5, 2, 9], None)
        self.assertEqual(decoder.position, 3)
        self.assertNotEqual(decoder.residual._history, first)
        before = decoder.residual._index
        decoder.step(21)
        fresh, _ = __import__('memory_policy').addresses([21], [2])
        self.assertEqual(decoder.residual._index, fresh)
        self.assertNotEqual(decoder.residual._index, before[:1])
        stats = decoder.stats()
        self.assertEqual(stats['decoder'], 'kv_cache_memory')
        self.assertEqual(stats['memory_layer'], 3)
        self.assertGreater(stats['memory_residual_positions'], 0)
    def test_per_row_configs_select_span_and_exact_fallback(self):
        import hashlib
        import json
        first, second = [1, 5, 2, 9], [8, 11, 12, 13]
        key = lambda ids: hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()  # noqa: E731
        configs = {
            key(first): {'span': (1, 3), 'enabled': True, 'reason': 'confidence_gate_pass'},
            key(second): {'span': (1, 3), 'enabled': False, 'reason': 'confidence_gate_fallback'}}
        decoder = memory_runtime.MemoryKVDecoder(
            self.model, self.layers,
            memory_runtime.MemoryResidual(FakeMemory(), mode='source', row_configs=configs),
            theta=toy.THETA, decode=toy.decode_toy)
        decoder.prefill(first, None)
        self.assertEqual(decoder.stats()['memory_reason'], 'confidence_gate_pass')
        self.assertTrue(decoder.stats()['memory_enabled'])
        enabled_logits = decoder.prefill(first, None)
        decoder.prefill(second, None)
        stats = decoder.stats()
        self.assertEqual((stats['memory_reason'], stats['memory_enabled'], stats['memory_residual_positions']),
                         ('confidence_gate_fallback', False, 0))
        fallback_logits = decoder.prefill(second, None)
        plain = kv_generate.KVDecoder(self.model, self.layers, theta=toy.THETA, decode=toy.decode_toy)
        expected = plain.prefill(second, None)
        self.assertTrue(torch.equal(fallback_logits, expected))
        self.assertFalse(torch.equal(enabled_logits, plain.prefill(first, None)))


if __name__ == '__main__':
    unittest.main()
