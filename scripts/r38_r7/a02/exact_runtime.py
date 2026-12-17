"""R38-R7 A02: a cached decoder whose fp16 products never see a single row.

The A02 localization found the first cached/full-prefix difference in the first linear
projection of block 0: with bitwise-identical inputs, the one-row product of a decode step is
rounded differently from the same row inside the many-row product of a full-prefix pass. This
module repeats the new position so that every product of a decode step sees at least
`MIN_ROWS` identical rows, stores only the real row's keys and values, and pads one-row
expert batches in the MoE of both paths. It changes no weight, no tolerance, no address and
no output selection. Whether the two paths then agree is measured on the real model.
"""
import time
from functools import partial

import torch

import fast_moe
import kv_generate

MIN_ROWS = 2


def padded_grouped_moe(mlp, x, decode, *, min_rows=MIN_ROWS, top_k=fast_moe.TOP_K,
                       scale=fast_moe.ROUTING_SCALE):
    """fast_moe.grouped_moe with every expert batch repeated up to at least `min_rows` rows."""
    shape = x.shape
    v = x.reshape(-1, mlp.router.shape[1])
    p = torch.nn.functional.linear(v.float(), mlp.router).sigmoid()
    ids = (p + mlp.bias).topk(top_k, dim=-1, sorted=False).indices
    weights = p.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * scale
    order = ids.unique().tolist()
    banks = []
    for name in ('gate', 'up', 'down'):
        bank = getattr(mlp, name)
        rows = bank.packed[order]
        banks.append(decode(rows.reshape(-1, rows.shape[-1]), bank.kind, v.dtype).reshape(
            len(order), rows.shape[1], -1))
    gates, ups, downs = banks
    z = torch.zeros_like(v)
    for slot, expert in enumerate(order):
        row, position = torch.where(ids == expert)
        u = v[row]
        short = max(0, min_rows - len(row))
        if short:
            u = torch.cat((u, u[-1:].expand(short, -1)))
        y = torch.nn.functional.linear(
            torch.nn.functional.silu(torch.nn.functional.linear(u, gates[slot]))
            * torch.nn.functional.linear(u, ups[slot]), downs[slot])[:len(row)]
        z.index_add_(0, row, (y * weights[row, position, None]).to(v.dtype))
    return (z + mlp.shared(v)).reshape(shape)


def padded_decode_block(block, x, keys, values, position, hook, theta=kv_generate.ROPE_THETA,
                        experts=None, post=None, index=None):
    """kv_generate.decode_block for `x.shape[1]` identical copies of the new position.

    Every copy attends to the same stored prefix plus the one real new key and value, so the
    attention products have the same reduction length as in a full-prefix pass.
    """
    head_dim, q_heads, kv_heads, repeat = kv_generate.geometry(block)
    b, n, width = x.shape
    if b != 1 or n < 1 or width != block.q.weight.shape[1]:
        raise ValueError('decode geometry')
    y = block.n1(x)
    q = block.qn(block.q(y).reshape(b, n, q_heads, head_dim).transpose(1, 2))
    k = block.kn(block.k(y).reshape(b, n, kv_heads, head_dim).transpose(1, 2))
    v = block.v(y).reshape(b, n, kv_heads, head_dim).transpose(1, 2)
    c, s = kv_generate.rope_tables(torch.tensor([position], device=x.device, dtype=torch.float32),
                                   head_dim, theta, x.dtype)
    q = kv_generate.rot(q, c, s)
    k = kv_generate.rot(k, c, s)
    keys, values = torch.cat((keys, k[:, :, :1]), dim=2), torch.cat((values, v[:, :, :1]), dim=2)
    kr, vr = keys.repeat_interleave(repeat, dim=1), values.repeat_interleave(repeat, dim=1)
    a = q @ kr.transpose(-2, -1) * head_dim ** -0.5
    z = (a.softmax(-1, dtype=torch.float32).to(x.dtype) @ vr).transpose(1, 2).contiguous().reshape(b, n, -1)
    projected = block.o(z)
    x = x + (projected if hook is None else hook(projected))
    normed = block.n2(x)
    routed = experts is not None and hasattr(block.mlp, 'router')
    x = x + (experts(block.mlp, normed) if routed else block.mlp(normed))
    return kv_generate.post_block(post, index, x), keys, values


def memory_post_rows(residual, index, x):
    """The frozen memory residual of `kv_generate` on every identical row of a padded step.

    The R6.1 residual serves exactly one row. The same module, weights and addresses are
    applied here to all copies, so its product also never sees a single row.
    """
    if residual is None or not residual._active_enabled or index != residual.layer:
        return x
    rows = x.shape[1]
    addresses = torch.tensor(residual._index, device=x.device, dtype=torch.long).unsqueeze(0)
    addresses = addresses.repeat(1, rows, 1)
    changed = residual.memory(x.float(), addresses).to(x.dtype)
    mask = torch.tensor(residual._mask, device=x.device, dtype=torch.bool).reshape(1, -1, 1)
    result = torch.where(mask, changed, x)
    residual.calls += 1
    residual.positions += int(mask.sum()) * rows
    return result


class PaddedKVDecoder(kv_generate.KVDecoder):
    """kv_generate.KVDecoder whose decode step repeats the new position MIN_ROWS times."""

    min_rows = MIN_ROWS

    def __init__(self, model, layers, residual=None, **kwargs):
        self.residual = residual
        # The prefill of the base class applies the residual to the whole prompt itself.
        super().__init__(model, layers, post=None if residual is None else residual.post, **kwargs)

    def prefill(self, prompt_ids, adapter):
        if self.residual is not None:
            self.residual.begin_prompt(prompt_ids)
        return super().prefill(prompt_ids, adapter)

    def step(self, token):
        started = time.monotonic()
        with torch.no_grad():
            x = self._embed([token]).repeat(1, self.min_rows, 1)
            for index, block in enumerate(self.model.blocks):
                keys, values = self.cache[index]
                post = None if self.residual is None else partial(memory_post_rows, self.residual)
                x, keys, values = padded_decode_block(
                    block, x, keys, values, self.position + 1, self._hook(index), self.theta,
                    self._experts, post=post, index=index)
                self.cache[index] = (keys, values)
            logits = self.model.logits(self.model.norm(x[:, :1]))
        seconds = time.monotonic() - started
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError('nonfinite decode logits')
        self.position += 1
        self._stats['min_top2_margin'] = min(self._stats['min_top2_margin'], self._margin(logits))
        self._stats['decode_seconds'] = self._stats.get('decode_seconds', 0.0) + seconds
        self._stats['decode_tokens'] = self._stats.get('decode_tokens', 0) + 1
        return logits

    def step_begin(self, token):
        """The R6.1 memory residual computes the addresses of the new position."""
        if self.residual is not None:
            self.residual.begin_step(token)

    def stats(self):
        stats = super().stats()
        if self.residual is not None:
            stats.update(self.residual.stats())
            stats['decoder'] = 'kv_cache_memory' if self.residual._active_enabled else 'kv_cache'
        stats['min_rows'] = self.min_rows
        return stats


class MemoryPaddedKVDecoder(PaddedKVDecoder):
    def step(self, token):
        self.step_begin(token)
        return super().step(token)


class Runtime:
    """One decode setting shared by the cached and the full-prefix path of a comparison."""

    def __init__(self, decode, *, min_rows=MIN_ROWS, padded_experts=True):
        self.decode, self.min_rows, self.padded_experts = decode, min_rows, bool(padded_experts)

    def experts(self):
        """The MoE of a full-prefix pass."""
        if self.padded_experts:
            return lambda mlp, value: padded_grouped_moe(mlp, value, self.decode, min_rows=self.min_rows)
        return lambda mlp, value: fast_moe.grouped_moe(mlp, value, self.decode)

    def decoder(self, model, layers, residual=None):
        """The cached decoder; its single-token MoE entry follows the same expert rule."""
        cls = PaddedKVDecoder if residual is None else MemoryPaddedKVDecoder
        if self.padded_experts:
            kv_generate.moe_single_token = lambda mlp, value, decode: padded_grouped_moe(
                mlp, value, decode, min_rows=self.min_rows)
        else:
            kv_generate.moe_single_token = fast_moe.grouped_moe
        decoder = cls(model, layers, residual, decode=self.decode)
        decoder.min_rows = self.min_rows
        return decoder

    def full_logits(self, model, ids, adapter, layers, residual, prompt_tokens):
        """memory_runtime.full_prefix_logits under this runtime."""
        if residual is not None:
            residual.begin_tokens(ids[:prompt_tokens], ids[prompt_tokens:])
        experts = self.experts()
        packed = model.emb[torch.tensor(ids, device=model.emb.device)].contiguous()
        x = self.decode(packed, model.emb_kind).reshape(1, len(ids), -1)
        for index, block in enumerate(model.blocks):
            hook = (None if adapter is None or index not in layers
                    else lambda projected, index=index: adapter(index, projected))
            x, _, _ = kv_generate.prefill_block(
                block, x, hook, kv_generate.ROPE_THETA, experts,
                post=None if residual is None else residual.post, index=index)
        return model.logits(model.norm(x[:, -1:]))

    def full_greedy(self, model, row, adapter, layers, residual, eos):
        """Greedy full-prefix generation, as memory_worker.full_greedy, under this runtime."""
        new, ids = [], list(row['ids'])
        for _ in range(row['generation_cap']):
            fresh = None if residual is None else type(residual)(
                residual.memory, mode=residual.mode, span=residual.span, enabled=residual.enabled)
            logits = self.full_logits(model, ids + new, adapter, layers, fresh, len(ids))
            token = int(logits.argmax(-1))
            new.append(token)
            if token == eos:
                break
        return new

    @staticmethod
    def restore():
        kv_generate.moe_single_token = fast_moe.grouped_moe
