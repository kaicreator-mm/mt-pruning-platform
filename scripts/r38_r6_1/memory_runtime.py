"""R38-R6.1 frozen N-gram residual on the current K64 full-prefix and KV runtimes.

The residual is applied after whole block 3, as in the R4 K96 comparator. The R5 attention
adapter stays at its own post-o sites. Memory changes hidden states, never the K/V layout or
cache identity. A disabled arm uses the ordinary KVDecoder and is therefore exactly BASE.
"""
import hashlib
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import kv_generate
import memory_policy


class MemoryResidual:
    """Per-request address and mask state for one frozen memory module."""

    def __init__(self, memory, *, mode, span=None, enabled=True, layer=3, seed=memory_policy.SEED,
                 row_configs=None):
        if mode not in ('prompt', 'source'):
            raise ValueError('memory mode')
        if mode == 'source' and span is None and row_configs is None:
            raise ValueError('source memory needs a source span or per-row spans')
        if mode == 'prompt' and span is not None:
            raise ValueError('historical prompt memory takes no source span')
        self.memory, self.mode, self.span = memory, mode, span
        self.enabled, self.layer, self.seed = bool(enabled), layer, seed
        self.row_configs = row_configs
        self._active_enabled = self.enabled
        self._active_reason = 'static'
        self._index, self._mask, self._history = None, None, None
        self.calls = self.positions = 0

    def begin_tokens(self, prompt_ids, continuation=()):
        """Start a full-prefix pass with an explicit prompt/continuation boundary."""
        if not prompt_ids:
            raise ValueError('empty prompt')
        span, self._active_enabled, self._active_reason = self.span, self.enabled, 'static'
        if self.row_configs is not None:
            key = hashlib.sha256(json.dumps(list(prompt_ids), separators=(',', ':')).encode()).hexdigest()
            if key not in self.row_configs:
                raise RuntimeError('no memory configuration for this prompt')
            config = self.row_configs[key]
            span, self._active_enabled = config.get('span', span), config['enabled']
            self._active_reason = config['reason']
        if self.mode == 'prompt':
            index, history = memory_policy.prompt_addresses(prompt_ids, continuation, seed=self.seed)
            mask = memory_policy.prompt_mask(prompt_ids) + [True] * len(continuation)
        else:
            index, history = memory_policy.source_addresses(prompt_ids, span, continuation, seed=self.seed)
            mask = memory_policy.prompt_mask(prompt_ids, span) + [True] * len(continuation)
        self._index, self._mask, self._history = index, mask, history
        self.calls = self.positions = 0

    def begin_prompt(self, ids):
        self.begin_tokens(ids)

    def begin_step(self, token):
        if self._history is None:
            raise RuntimeError('step before prefill')
        segment = memory_policy.SEGMENTS['system' if self.mode == 'prompt' else 'target']
        index, self._history = memory_policy.addresses([token], [segment], self._history, seed=self.seed)
        self._index, self._mask = index, [True]

    def post(self, index, x):
        if not self._active_enabled or index != self.layer:
            return x
        if self._index is None or x.shape[:2] != (1, len(self._index)):
            raise RuntimeError('memory state does not match the block shape')
        addresses = torch.tensor(self._index, device=x.device, dtype=torch.long).unsqueeze(0)
        # The historical comparator evaluates the module in fp32 and casts the residual back.
        changed = self.memory(x.float(), addresses).to(x.dtype)
        mask = torch.tensor(self._mask, device=x.device, dtype=torch.bool).reshape(1, -1, 1)
        result = torch.where(mask, changed, x)
        self.calls += 1
        self.positions += int(mask.sum())
        return result

    def stats(self):
        return {'memory_mode': self.mode, 'memory_layer': self.layer, 'memory_enabled': self._active_enabled,
                'memory_reason': self._active_reason,
                'memory_calls': self.calls, 'memory_residual_positions': self.positions,
                'memory_address_id': 'ng02-blake2b64-keyed-le-v2'}


class MemoryKVDecoder(kv_generate.KVDecoder):
    """The validated cached decoder plus one post-block memory residual."""

    def __init__(self, model, layers, residual, **kwargs):
        self.residual = residual
        super().__init__(model, layers, post=self._memory_post, **kwargs)

    def _memory_post(self, index, x):
        return self.residual.post(index, x)

    def prefill(self, prompt_ids, adapter):
        self.residual.begin_prompt(prompt_ids)
        return super().prefill(prompt_ids, adapter)

    def step(self, token):
        self.residual.begin_step(token)
        return super().step(token)

    def stats(self):
        stats = super().stats()
        stats.update(self.residual.stats())
        stats['decoder'] = 'kv_cache_memory' if self.residual._active_enabled else 'kv_cache'
        return stats


def full_prefix_logits(model, ids, adapter, layers, residual=None, *, decode, theta,
                       experts=None, prompt_tokens=None):
    """Next-token logits of a full-prefix pass with the same residual arithmetic.

    `prompt_tokens` separates the original prompt from already generated tokens. Without it
    every id is prompt (teacher forcing); with it, source-mode continuations are target segment.
    """
    if residual is not None:
        prompt_tokens = len(ids) if prompt_tokens is None else prompt_tokens
        residual.begin_tokens(ids[:prompt_tokens], ids[prompt_tokens:])
    packed = model.emb[torch.tensor(ids, device=model.emb.device)].contiguous()
    x = decode(packed, model.emb_kind).reshape(1, len(ids), -1)
    for index, block in enumerate(model.blocks):
        hook = None if adapter is None or index not in layers else lambda projected: adapter(index, projected)
        x, _, _ = kv_generate.prefill_block(block, x, hook, theta, experts,
                                            post=None if residual is None else residual.post, index=index)
    return model.logits(model.norm(x[:, -1:]))


def decoder_factory(model, layers, residual=None, **kwargs):
    """OFF is the ordinary decoder, not a second implementation of it."""
    if residual is None or (not residual.enabled and residual.row_configs is None):
        return kv_generate.KVDecoder(model, layers, **kwargs)
    return MemoryKVDecoder(model, layers, residual, **kwargs)
