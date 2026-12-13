"""L02 OutputAdapter integrated with the pinned i61 GGUF-bridge block path.

The pinned i60 decode/FrozenLinear and i61 Block sources run unmodified
(hash-pinned by tests); the only change is a wrapper on the attention output
projection (post-o, pre-residual) of the selected block, applying the existing
L02 OutputAdapter. Fixtures use synthetic quantized payloads only; no model,
panel or fit data identity is required on CPU.
"""
import struct
import numpy as np
import torch
from torch import nn

I60_SHA256 = 'f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6'
I61_SHA256 = 'a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35'
ADAPTER_SHA256 = '723d49fff6a634be044c2212153b436114d71b25f96b7d10aadd61091df7ced3'

WIDTH = 2048
HEADS = 32
HEAD_DIM = 128
KV_HEADS = 4
LAYERS = 48
EXPERTS = 64
FFN_MID = 768


def _fp16_le(value):
    """Little-endian fp16 bytes for packed GGUF scale fields."""
    return np.frombuffer(struct.pack('<e', float(value)), dtype=np.uint8).copy()


def pack_q4(rows, inner, seed, scale=0.01):
    """Deterministic Q4_K payload decoding to finite weights w=scale*q, q in [0,15].

    Packed layout: (rows, inner//256) consecutive 144-byte blocks per row, so the
    header bytes are written per block. d=scale, dmin=0, scale bytes a=1,m=0,c=1
    so sc=1, mn=0; quant nibbles are seeded random. This exercises the real
    decode arithmetic without shipping any stored model identity.
    """
    if inner % 256:
        raise ValueError('q4 inner must be a 256 multiple')
    rng = np.random.default_rng(seed)
    blocks = inner // 256
    b = np.zeros((rows, blocks * 144), dtype=np.uint8)
    b[:, 16:] = rng.integers(0, 256, size=(rows, blocks * 144 - 16), dtype=np.uint8)
    v = b.reshape(rows, blocks, 144)
    v[:, :, 0:2] = _fp16_le(scale)
    v[:, :, 2:4] = _fp16_le(0.0)
    v[:, :, 4:8] = 1
    v[:, :, 8:12] = 0
    v[:, :, 12:16] = 1
    return b


def pack_q6(rows, inner, seed, scale=0.01):
    """Deterministic Q6_K payload decoding to finite weights w=scale*q, q in [-32,31].

    Packed layout: (rows, inner//256) consecutive 210-byte blocks per row;
    d=scale, int8 scales=1, ql/qh seeded random.
    """
    if inner % 256:
        raise ValueError('q6 inner must be a 256 multiple')
    rng = np.random.default_rng(seed)
    blocks = inner // 256
    b = rng.integers(0, 256, size=(rows, blocks * 210), dtype=np.uint8)
    v = b.reshape(rows, blocks, 210)
    v[:, :, 192:208] = 1
    v[:, :, 208:210] = _fp16_le(scale)
    return b


class _FakeTensor:
    """Duck-typed gguf ReaderTensor slice: only what pinned i61.Store.get touches.

    .shape is the full logical GGUF ne order (what i61 asserts against);
    .data is the byte-compressed numpy view (what decode consumes).
    """
    BLOCKS = {'Q4_K': 144, 'Q6_K': 210}

    def __init__(self, name, kind, np_array):
        self.name = name
        self.tensor_type = type('TensorType', (), {'name': kind})()
        if kind in self.BLOCKS:
            experts, rows, packed = (int(x) for x in np_array.shape)
            self.shape = (packed * 256 // self.BLOCKS[kind], rows, experts)
        else:
            self.shape = tuple(int(x) for x in np_array.shape[::-1])
        self.data = np_array


class SyntheticStore:
    """Same get() contract as the pinned i61.Store, backed by fabricated payloads."""

    def __init__(self, device='cpu'):
        self.tensors = {}
        self.used = set()
        self.device = device
        self.bytes = 0

    def add(self, name, kind, np_array):
        if name in self.tensors:
            raise ValueError('duplicate synthetic tensor')
        self.tensors[name] = _FakeTensor(name, kind, np_array)

    def get(self, name, kind, shape):
        assert name not in self.used, name
        t = self.tensors[name]
        assert t.tensor_type.name in kind and tuple(map(int, t.shape))[::-1] == shape, (name, t.shape, shape)
        a = np.array(t.data, copy=True)
        self.used.add(name)
        self.bytes += a.nbytes
        z = torch.from_numpy(a).to(self.device)
        expected = torch.uint8 if t.tensor_type.name in ('Q4_K', 'Q6_K') else {
            'F16': torch.float16, 'F32': torch.float32}[t.tensor_type.name]
        assert z.dtype == expected, (name, z.dtype)
        return z, t.tensor_type.name


def synth_moe_layer(store, layer, seed):
    """Fabricate every tensor the pinned i61 Block(layer>0) consumes.

    Same names, kinds and geometries as the real store; deterministic seeds.
    """
    if not 0 < layer < LAYERS:
        raise ValueError('fixture uses a MoE layer')
    p = f'blk.{layer}.'
    base = seed * 65536
    g = np.random.default_rng(base)

    def f16(shape, s):
        r = np.random.default_rng(base + s)
        return (r.standard_normal(shape) * 0.02).astype(np.float16)

    store.add(p + 'attn_norm.weight', 'F32', np.ones(WIDTH, np.float32))
    store.add(p + 'ffn_norm.weight', 'F32', np.ones(WIDTH, np.float32))
    store.add(p + 'attn_q_norm.weight', 'F32', np.ones(HEAD_DIM, np.float32))
    store.add(p + 'attn_k_norm.weight', 'F32', np.ones(HEAD_DIM, np.float32))
    store.add(p + 'attn_q.weight', 'F16', f16((HEADS * HEAD_DIM, WIDTH), 1))
    store.add(p + 'attn_k.weight', 'F16', f16((KV_HEADS * HEAD_DIM, WIDTH), 2))
    store.add(p + 'attn_v.weight', 'F16', f16((KV_HEADS * HEAD_DIM, WIDTH), 3))
    store.add(p + 'attn_output.weight', 'F16', f16((WIDTH, HEADS * HEAD_DIM), 4))
    store.add(p + 'ffn_gate_inp.weight', 'F32', (g.standard_normal((EXPERTS, WIDTH)) * 0.02).astype(np.float32))
    store.add(p + 'exp_probs_b', 'F32', np.zeros(EXPERTS, np.float32))
    store.add(p + 'ffn_gate_exps.weight', 'Q4_K',
              np.stack([pack_q4(FFN_MID, WIDTH, base + 256 + e) for e in range(EXPERTS)]))
    store.add(p + 'ffn_up_exps.weight', 'Q4_K',
              np.stack([pack_q4(FFN_MID, WIDTH, base + 512 + e) for e in range(EXPERTS)]))
    store.add(p + 'ffn_down_exps.weight', 'Q6_K',
              np.stack([pack_q6(WIDTH, FFN_MID, base + 768 + e) for e in range(EXPERTS)]))
    store.add(p + 'ffn_gate_shexp.weight', 'F16', f16((FFN_MID, WIDTH), 5))
    store.add(p + 'ffn_up_shexp.weight', 'F16', f16((FFN_MID, WIDTH), 6))
    store.add(p + 'ffn_down_shexp.weight', 'F16', f16((WIDTH, FFN_MID), 7))


def _bridge_imports():
    """Locate the pinned bridge sources relative to this file; hash-pin is the test's job."""
    import sys
    from pathlib import Path
    recovery = Path(__file__).resolve().parents[2] / 'r32-recovery'
    if str(recovery) not in sys.path:
        sys.path.insert(0, str(recovery))
    import i61_gguf_model
    return i61_gguf_model


class _AdaptedProjection(nn.Module):
    """Only change to the pinned block path: the projected attention output
    passes through the L02 OutputAdapter before the residual add."""

    def __init__(self, projection, adapter):
        super().__init__()
        self.projection = projection
        self.adapter = adapter

    def forward(self, z):
        projected = self.projection(z)
        if projected.dtype != z.dtype or projected.device != z.device:
            raise ValueError('attention output dtype/device')
        if projected.shape[-1] != self.adapter.down.in_features:
            raise ValueError('attention output geometry')
        return self.adapter(projected)


def wrap_attention_output(block, adapter):
    """Swap block.o in place; the pinned i61 Block.forward then routes the
    projected attention output through the L02 adapter before the residual."""
    if isinstance(getattr(block, 'o', None), _AdaptedProjection):
        raise ValueError('already wrapped')
    block.o = _AdaptedProjection(block.o, adapter)
    return block


def build_pristine_block(layer, seed, device='cpu'):
    """Unmodified pinned i61 Block over synthetic payloads (parity reference)."""
    i61 = _bridge_imports()
    store = SyntheticStore(device)
    synth_moe_layer(store, layer, seed)
    block = i61.Block(store, layer, False)
    if store.used != set(store.tensors):
        raise ValueError('fixture tensor set mismatch')
    return block, store


def build_adapted_block(layer, seed, device='cpu', *, rank=4):
    """Pinned i61 Block from synthetic payloads + zero-init adapter wrapper."""
    from output_adapter import OutputAdapter
    block, store = build_pristine_block(layer, seed, device)
    adapter = OutputAdapter(WIDTH, rank).to(device)
    wrap_attention_output(block, adapter)
    return block, adapter, store
