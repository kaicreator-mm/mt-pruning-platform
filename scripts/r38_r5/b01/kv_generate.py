"""Cached greedy decoding for the pinned i61 blocks (R38-R5 B00).

The prompt is processed with the same operation sequence as the full-prefix path; each new
token then attends to stored per-layer keys and values instead of recomputing the prefix.
The MoE block is called unchanged. Numerical agreement with full-prefix decoding is an
empirical property of the hardware and must be verified before use: `validate_decoder`
compares cached outputs with reference full-prefix outputs and records per-step logit
deviations. Nothing here confers promotion authority.
"""
import hashlib
import json
import math
import time

import torch

ROPE_THETA = 11158840.0


def rot(z, c, s):
    u, v = z.chunk(2, -1)
    return z * c + torch.cat((-v, u), -1) * s


def rope_tables(positions, head_dim, theta, dtype):
    inv = 1. / (theta ** (torch.arange(0, head_dim, 2, device=positions.device,
                                      dtype=torch.float32) / head_dim))
    emb = torch.cat((positions[:, None] * inv, positions[:, None] * inv), -1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def geometry(block):
    head_dim = block.qn.weight.numel()
    q_heads = block.q.weight.shape[0] // head_dim
    kv_heads = block.k.weight.shape[0] // head_dim
    if q_heads * head_dim != block.q.weight.shape[0] or kv_heads * head_dim != block.k.weight.shape[0]:
        raise ValueError('head geometry')
    if q_heads % kv_heads or block.v.weight.shape[0] != kv_heads * head_dim:
        raise ValueError('grouped-value geometry')
    return head_dim, q_heads, kv_heads, q_heads // kv_heads


def prefill_block(block, x, hook, theta=ROPE_THETA):
    """The pinned block forward, optionally with a post-o pre-residual hook.

    Also returns the rotated keys and the values (grouped heads, not repeated) so that
    later tokens can attend to this prefix without recomputing it.
    """
    head_dim, q_heads, kv_heads, repeat = geometry(block)
    b, n, width = x.shape
    if width != block.q.weight.shape[1] or n < 1:
        raise ValueError('block geometry')
    y = block.n1(x)
    q = block.qn(block.q(y).reshape(b, n, q_heads, head_dim).transpose(1, 2))
    k = block.kn(block.k(y).reshape(b, n, kv_heads, head_dim).transpose(1, 2))
    v = block.v(y).reshape(b, n, kv_heads, head_dim).transpose(1, 2)
    c, s = rope_tables(torch.arange(n, device=x.device, dtype=torch.float32), head_dim, theta, x.dtype)
    q = rot(q, c, s)
    k = rot(k, c, s)
    kr, vr = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)
    a = q @ kr.transpose(-2, -1) * head_dim ** -0.5
    a = a.masked_fill(torch.ones((n, n), device=x.device, dtype=torch.bool).triu(1), float('-inf'))
    z = (a.softmax(-1, dtype=torch.float32).to(x.dtype) @ vr).transpose(1, 2).contiguous().reshape(b, n, -1)
    projected = block.o(z)
    if projected.shape != x.shape or projected.dtype != x.dtype:
        raise ValueError('attention output geometry')
    x = x + (projected if hook is None else hook(projected))
    return x + block.mlp(block.n2(x)), k, v


def decode_block(block, x, keys, values, position, hook, theta=ROPE_THETA):
    """One token through the same block, attending to the stored keys and values.

    `position` is the absolute index of the token. The stored and new keys and values are
    concatenated, so the only difference from full-prefix decoding is the shape of the
    attention matmul.
    """
    head_dim, q_heads, kv_heads, repeat = geometry(block)
    b, n, width = x.shape
    if n != 1 or width != block.q.weight.shape[1]:
        raise ValueError('decode geometry')
    y = block.n1(x)
    q = block.qn(block.q(y).reshape(b, n, q_heads, head_dim).transpose(1, 2))
    k = block.kn(block.k(y).reshape(b, n, kv_heads, head_dim).transpose(1, 2))
    v = block.v(y).reshape(b, n, kv_heads, head_dim).transpose(1, 2)
    c, s = rope_tables(torch.tensor([position], device=x.device, dtype=torch.float32),
                       head_dim, theta, x.dtype)
    q = rot(q, c, s)
    k = rot(k, c, s)
    keys, values = torch.cat((keys, k), dim=2), torch.cat((values, v), dim=2)
    kr, vr = keys.repeat_interleave(repeat, dim=1), values.repeat_interleave(repeat, dim=1)
    a = q @ kr.transpose(-2, -1) * head_dim ** -0.5
    z = (a.softmax(-1, dtype=torch.float32).to(x.dtype) @ vr).transpose(1, 2).contiguous().reshape(b, n, -1)
    projected = block.o(z)
    if projected.shape != x.shape or projected.dtype != x.dtype:
        raise ValueError('attention output geometry')
    x = x + (projected if hook is None else hook(projected))
    return x + block.mlp(block.n2(x)), keys, values


class KVDecoder:
    """prefill(prompt_ids, adapter) and step(token) return the next-token logits."""

    def __init__(self, model, layers, *, theta=ROPE_THETA, decode=None):
        if decode is None:
            from i60_gguf_linear import decode
        self.model, self.layers, self.theta = model, tuple(layers), theta
        self._decode = decode
        self.cache, self.position, self.adapter = None, -1, None
        self._stats = {}

    def _hook(self, index):
        if self.adapter is None or index not in self.layers:
            return None
        return lambda projected: self.adapter(index, projected)

    def _embed(self, ids):
        packed = self.model.emb[torch.tensor(ids, device=self.model.emb.device)].contiguous()
        return self._decode(packed, self.model.emb_kind).reshape(1, len(ids), -1)

    @staticmethod
    def _margin(logits):
        top = logits.float().topk(2, dim=-1).values[0, 0]
        return float(top[0] - top[1])

    def prefill(self, prompt_ids, adapter):
        """Process the prompt like the full-prefix path and keep its keys and values."""
        if not prompt_ids:
            raise ValueError('empty prompt')
        started = time.monotonic()
        self.cache, self.position, self.adapter = [], -1, adapter
        self._stats = {'min_top2_margin': math.inf}
        with torch.no_grad():
            x = self._embed(prompt_ids)
            for index, block in enumerate(self.model.blocks):
                x, keys, values = prefill_block(block, x, self._hook(index), self.theta)
                self.cache.append((keys, values))
            logits = self.model.logits(self.model.norm(x[:, -1:]))
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError('nonfinite prefill logits')
        self.position = len(prompt_ids) - 1
        self._stats.update(prefill_seconds=time.monotonic() - started,
                           min_top2_margin=min(self._stats['min_top2_margin'], self._margin(logits)))
        return logits

    def step(self, token):
        started = time.monotonic()
        with torch.no_grad():
            x = self._embed([token])
            for index, block in enumerate(self.model.blocks):
                keys, values = self.cache[index]
                x, keys, values = decode_block(block, x, keys, values, self.position + 1,
                                               self._hook(index), self.theta)
                self.cache[index] = (keys, values)
            logits = self.model.logits(self.model.norm(x))
        seconds = time.monotonic() - started
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError('nonfinite decode logits')
        self.position += 1
        self._stats['min_top2_margin'] = min(self._stats['min_top2_margin'], self._margin(logits))
        self._stats['decode_seconds'] = self._stats.get('decode_seconds', 0.0) + seconds
        self._stats['decode_tokens'] = self._stats.get('decode_tokens', 0) + 1
        return logits

    def stats(self):
        stats = dict(self._stats)
        tokens = stats.pop('decode_tokens', 0)
        stats['decode_seconds_per_token'] = stats.pop('decode_seconds', 0.0) / tokens if tokens else None
        stats['min_top2_margin'] = None if stats['min_top2_margin'] == math.inf else stats['min_top2_margin']
        stats['decoder'] = 'kv_cache'
        return stats


def digest_ids(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(',', ':')).encode()).hexdigest()


def cached_greedy(decoder, row, adapter, eos, *, full_logits=None, probe_steps=0):
    """Greedy decode with the cached path over one panel row.

    When `full_logits` is given, each of the first `probe_steps` next-token logits is also
    compared with a full-prefix forward over the same prefix.
    """
    prefix, new, comparisons = list(row['ids'][:row['start']]), [], []
    z = decoder.prefill(prefix, adapter)
    for index in range(row['generation_cap']):
        if full_logits is not None and index < probe_steps:
            reference = full_logits(adapter, prefix + new).detach()
            difference = (z.detach().float() - reference.float()).abs()
            cached_top = z.detach().float().topk(2, -1).values[0, 0]
            reference_top = reference.float().topk(2, -1).values[0, 0]
            comparisons.append({
                'step': index,
                'max_abs_logit_diff': float(difference.max()),
                'top1_logit_diff': float(cached_top[0] - reference_top[0]),
                'argmax_equal': int(z.argmax(-1)) == int(reference.argmax(-1)),
                'cached_margin': float(cached_top[0] - cached_top[1]),
                'full_prefix_margin': float(reference_top[0] - reference_top[1]),
            })
        token = int(z.argmax(-1).item())
        new.append(token)
        if token == eos:
            break
        z = decoder.step(token)
    return new, comparisons


def validate_decoder(decoder, rows, reference, *, adapters, full_logits, eos, check, probe,
                     probe_steps):
    """Compare cached greedy decoding with reference full-prefix outputs, arm by arm.

    `reference[arm][token_record_sha256]` is the token-record digest of a full-prefix run.
    `full_logits(adapter, ids)` is the uncached next-token logits of a prefix. `probe[arm]`
    lists row indices whose first `probe_steps` logits are compared directly with it.
    """
    if set(adapters) != set(reference):
        raise ValueError('reference arms')
    report = {'decoder': 'kv_cache', 'arms': {}, 'rows': [], 'logit_probes': []}
    for arm, adapter in adapters.items():
        identical, tokens, decode_seconds, margins = 0, 0, 0.0, []
        for index, row in enumerate(rows):
            check()
            expected = reference[arm][row['token_record_sha256']]
            compare = full_logits if index in probe.get(arm, ()) else None
            new, comparisons = cached_greedy(decoder, row, adapter, eos,
                                             full_logits=compare, probe_steps=probe_steps)
            stats = decoder.stats()
            actual = digest_ids(new)
            identical += actual == expected
            tokens += len(new)
            decode_seconds += (stats['decode_seconds_per_token'] or 0.0) * (len(new) - 1)
            margins.append(stats['min_top2_margin'])
            report['rows'].append({
                'arm': arm, 'index': index, 'direction': row['direction'],
                'token_record_sha256': row['token_record_sha256'],
                'generated_tokens': len(new), 'generated_ids_sha256': actual,
                'reference_sha256': expected, 'identical_to_full_prefix': actual == expected,
                'stats': stats})
            report['logit_probes'].extend(dict(item, arm=arm, index=index) for item in comparisons)
            # Progress line for the service journal; the full report is written by the caller.
            print(json.dumps({'kvcheck_row': arm, 'index': index, 'tokens': len(new),
                              'identical': actual == expected,
                              'decode_seconds_per_token': stats['decode_seconds_per_token'],
                              'min_top2_margin': stats['min_top2_margin'],
                              'logit_probes': len(comparisons),
                              'max_abs_logit_diff': max((c['max_abs_logit_diff'] for c in comparisons),
                                                        default=None)}), flush=True)
        report['arms'][arm] = {
            'rows': len(rows), 'identical_rows': identical, 'generated_tokens': tokens,
            'mean_decode_seconds_per_token': decode_seconds / tokens if tokens else None,
            'min_top2_margin': min(margins) if margins else None}
    return report
