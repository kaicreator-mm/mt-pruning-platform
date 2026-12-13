"""L02 adapter x pinned GGUF-bridge integration tests, synthetic payloads only.

All checks run on CPU against fabricated Q4_K/Q6_K/F16/F32 payloads with the
unmodified pinned i60/i61 sources. No model file, panel or fit data identity.
"""
import hashlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for rel in ('scripts/r38_r4/l02', 'scripts/r32-recovery'):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
from i60_gguf_linear import decode
from output_adapter import OutputAdapter, matched_pair
from gguf_output_integration import (ADAPTER_SHA256, I60_SHA256, I61_SHA256, EXPERTS,
                                     FFN_MID, WIDTH, build_adapted_block,
                                     build_pristine_block, pack_q4, pack_q6,
                                     synth_moe_layer, wrap_attention_output)
import gguf_output_integration
import i60_gguf_linear
import i61_gguf_model
import output_adapter

LAYER = 23


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _block_output(block, x):
    with torch.no_grad():
        return block(x)


def _loss_grads(block, x, training):
    from torch.utils.checkpoint import checkpoint
    def f(z):
        return block(z)
    h = checkpoint(f, x, use_reentrant=False) if training else f(x)
    loss = h.float().square().mean()
    loss.backward()
    return h.detach().clone(), [p.grad.detach().clone() for p in block.o.adapter.parameters()]


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.x = torch.randn(1, 4, WIDTH).half()

    def test_pinned_sources_unmodified(self):
        self.assertEqual(_sha(i60_gguf_linear.__file__), I60_SHA256)
        self.assertEqual(_sha(i61_gguf_model.__file__), I61_SHA256)
        self.assertEqual(_sha(output_adapter.__file__), ADAPTER_SHA256)

    def test_synthetic_payload_deterministic_and_finite(self):
        for pack, kind in ((pack_q4, 'Q4_K'), (pack_q6, 'Q6_K')):
            a = pack(FFN_MID, WIDTH, 7)
            b = pack(FFN_MID, WIDTH, 7)
            c = pack(FFN_MID, WIDTH, 8)
            self.assertTrue(np.array_equal(a, b))
            self.assertFalse(np.array_equal(a, c))
            w = decode(torch.from_numpy(a), kind, torch.float32)
            self.assertEqual(w.shape, (FFN_MID, WIDTH))
            self.assertTrue(torch.isfinite(w).all())
        q4 = decode(torch.from_numpy(pack_q4(FFN_MID, WIDTH, 3)), 'Q4_K', torch.float32)
        self.assertGreaterEqual(float(q4.min()), 0.0)
        q6 = decode(torch.from_numpy(pack_q6(WIDTH, FFN_MID, 3)), 'Q6_K', torch.float32)
        self.assertLess(float(q6.min()), 0.0)

    def test_block_tensor_consumption(self):
        block, store = build_pristine_block(LAYER, 5)
        self.assertEqual(len(store.used), 16)
        self.assertEqual(store.used, set(store.tensors))
        self.assertEqual(sum(1 for _ in block.parameters()), 0)

    def test_zero_init_bitwise_parity(self):
        pristine, _ = build_pristine_block(LAYER, 9)
        adapted, adapter, _ = build_adapted_block(LAYER, 9)
        self.assertTrue(torch.equal(adapter(self.x), self.x))
        self.assertTrue(torch.equal(_block_output(adapted, self.x), _block_output(pristine, self.x)))

    def test_adapter_in_path_changes_output(self):
        pristine, _ = build_pristine_block(LAYER, 9)
        adapted, adapter, _ = build_adapted_block(LAYER, 9)
        with torch.no_grad():
            adapter.up.weight.normal_(0, 0.01)
        self.assertFalse(torch.equal(_block_output(adapted, self.x), _block_output(pristine, self.x)))

    def test_gradient_through_frozen_decode_path(self):
        adapted, adapter, _ = build_adapted_block(LAYER, 13)
        self.assertEqual(sum(p.numel() for p in adapter.parameters()), 2 * WIDTH * 4)
        with torch.no_grad():
            adapter.up.weight.normal_(0, 0.01)
        h, grads = _loss_grads(adapted, self.x, training=False)
        self.assertTrue(all(g is not None and torch.isfinite(g).all() and float(g.norm()) > 0 for g in grads))
        named = dict(adapted.named_parameters())
        self.assertEqual(set(named), {'o.adapter.down.weight', 'o.adapter.up.weight'})
        del h

    def test_causal_prefix_moe_block(self):
        adapted, adapter, _ = build_adapted_block(LAYER, 17)
        with torch.no_grad():
            adapter.up.weight.normal_(0, 0.01)
        z = self.x.clone()
        z[:, 2:] += 7
        a = _block_output(adapted, self.x)
        b = _block_output(adapted, z)
        self.assertTrue(torch.equal(a[:, :2], b[:, :2]))

    def test_checkpoint_recompute_parity(self):
        adapted, adapter, _ = build_adapted_block(LAYER, 19)
        with torch.no_grad():
            adapter.up.weight.normal_(0, 0.01)
        h0, g0 = _loss_grads(adapted, self.x, training=False)
        adapted.zero_grad(set_to_none=True)
        h1, g1 = _loss_grads(adapted, self.x, training=True)
        self.assertTrue(torch.equal(h0, h1))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(g0, g1)))
        self.assertTrue(all(float(p.grad.norm()) > 0 for p in adapter.parameters()))

    def test_matched_pair_wrapped_blocks(self):
        nonloop, loop = matched_pair(WIDTH, 4, 29)
        block_a, _ = build_pristine_block(LAYER, 23)
        block_b, _ = build_pristine_block(LAYER, 23)
        wrap_attention_output(block_a, nonloop)
        wrap_attention_output(block_b, loop)
        self.assertTrue(torch.equal(_block_output(block_a, self.x), _block_output(block_b, self.x)))
        with torch.no_grad():
            nonloop.up.weight.normal_(0, 0.01)
        self.assertFalse(torch.equal(_block_output(block_a, self.x), _block_output(block_b, self.x)))
        self.assertNotEqual(block_a.o.adapter.up.weight.data_ptr(), block_b.o.adapter.up.weight.data_ptr())

    def test_wrapper_guards(self):
        from gguf_output_integration import _AdaptedProjection
        adapted, adapter, _ = build_adapted_block(LAYER, 31)
        self.assertRaises(ValueError, wrap_attention_output, adapted, adapter)
        self.assertRaises(ValueError, OutputAdapter, WIDTH, 0)
        self.assertRaises(ValueError, OutputAdapter, WIDTH, WIDTH + 1)
        bad = _AdaptedProjection(adapted.o.projection, OutputAdapter(16, 4))
        self.assertRaises(ValueError, bad, torch.randn(1, 4, 4096).half())


if __name__ == '__main__':
    unittest.main()
