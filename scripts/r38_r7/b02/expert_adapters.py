"""R38-R7 B02: expert-level adapters on the frozen K64 forward (F3, F4) and their decoders.

F3 Shared Expert FFN Adapter: a rank-8 zero-initialized residual on the output of the
shared expert of blocks 3, 8, 15 and 31 (4 layers x 2 x 2048 x 8 = 131,072 parameters).
F4 Selected Routed Expert Adapter: a rank-4 residual on the output of two selected routed
experts of the same blocks, added before the routing weight as the expert's own output is
(4 layers x 2 experts x 2 x 2048 x 4 = 131,072 parameters).

The decorated MoE keeps the arithmetic of the R38-R5 grouped path; with a zero output the
forward is bitwise that path, and without an adapter the function is the grouped MoE itself.
Torch is required at import; the torch-free controller imports this module only inside the GPU worker.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

TOP_K, ROUTING_SCALE = 8, 2.826        # the pinned routing constants of fast_moe


class Residual(nn.Module):
    """down random, up zero: the output starts at exactly zero."""

    def __init__(self, width, rank, scale):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = float(scale)

    def forward(self, value):
        delta = self.up(self.down(value.to(self.down.weight.dtype)))
        return (self.scale * delta).to(value.dtype)


class ExpertAdapter(nn.Module):
    """Per-block residuals on expert outputs.

    kind 'shared': one residual per layer on the shared expert's output.
    kind 'routed': one residual per layer for each selected routed expert
    (`experts`: mapping layer -> expert ids).
    """

    def __init__(self, width, layers, kind, rank, alpha, experts=None):
        super().__init__()
        layers = tuple(layers)
        if kind not in ('shared', 'routed') or not layers or len(set(layers)) != len(layers):
            raise ValueError('adapter kind or layers')
        if not 0 < rank <= width or alpha <= 0:
            raise ValueError('rank or alpha')
        self.width, self.kind, self.rank, self.alpha = width, kind, rank, float(alpha)
        self.scale = self.alpha / rank
        self.layers_selected = layers
        self.experts = {int(layer): tuple(sorted(int(e) for e in chosen))
                        for layer, chosen in (experts or {}).items()}
        if kind == 'routed' and (not self.experts or set(self.experts) != set(layers)):
            raise ValueError('a routed adapter needs selected experts for every layer')
        if kind == 'shared' and self.experts:
            raise ValueError('a shared adapter selects no routed experts')
        sites = {}
        for layer in layers:
            for expert in (self.experts[layer] if kind == 'routed' else (None,)):
                sites['%d' % layer if expert is None else '%d:%d' % (layer, expert)] = Residual(
                    width, rank, self.scale)
        self.sites = nn.ModuleDict(sites)

    def forward(self, layer, value, expert=None):
        key = '%d' % layer if expert is None else '%d:%d' % (layer, expert)
        if key not in self.sites:
            raise ValueError('the adapter has no residual at this site')
        return self.sites[key](value)

    def has(self, layer, expert=None):
        return ('%d' % layer if expert is None else '%d:%d' % (layer, expert)) in self.sites

    def trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def adapted_grouped_moe(mlp, x, decode, *, adapter=None, layer=None, top_k=TOP_K, scale=ROUTING_SCALE):
    """fast_moe.grouped_moe with the residuals of `adapter` on expert outputs."""
    shape = x.shape
    v = x.reshape(-1, mlp.router.shape[1])
    p = F.linear(v.float(), mlp.router).sigmoid()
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
    routed = adapter is not None and adapter.kind == 'routed'
    z = torch.zeros_like(v)
    for slot, expert in enumerate(order):
        row, position = torch.where(ids == expert)
        u = v[row]
        y = F.linear(F.silu(F.linear(u, gates[slot])) * F.linear(u, ups[slot]), downs[slot])
        if routed and adapter.has(layer, expert):
            y = y + adapter(layer, y, expert)
        z.index_add_(0, row, (y * weights[row, position, None]).to(v.dtype))
    shared = mlp.shared(v)
    if adapter is not None and adapter.has(layer):
        shared = shared + adapter(layer, shared)
    return (z + shared).reshape(shape)


def routing_mass(mlp, x, *, top_k=TOP_K):
    """Routing weight per expert of the tokens in `x`: {expert: summed weight}."""
    v = x.reshape(-1, mlp.router.shape[1])
    p = F.linear(v.float(), mlp.router).sigmoid()
    ids = (p + mlp.bias).topk(top_k, dim=-1, sorted=False).indices
    weights = p.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * ROUTING_SCALE
    mass = {}
    for expert in ids.unique().tolist():
        row, position = torch.where(ids == expert)
        mass[expert] = float(weights[row, position].sum())
    return mass


def composite(adapter):
    """(attention adapter, expert adapter) of whatever reached a forward or a decoder.
    An expert adapter carries `kind`; an attention adapter carries layers only."""
    if adapter is None:
        return None, None
    if isinstance(adapter, tuple):
        if len(adapter) != 2:
            raise ValueError('a composite adapter holds an attention and an expert adapter')
        return adapter
    return (None, adapter) if hasattr(adapter, 'kind') else (adapter, None)


def run_blocks(blocks, x, attention, experts, *, training, decode, kv):
    """The 48 blocks in order; attention sites and expert sites visit their adapters and
    every routed block dequantizes its expert banks once per call. Checkpointed per block."""
    from torch.utils.checkpoint import checkpoint
    import fast_moe
    if experts is not None and not hasattr(experts, 'kind'):
        raise ValueError('expert adapter expected')
    if any(p.requires_grad for block in blocks for p in block.parameters()):
        raise ValueError('base must remain frozen')

    def site(index):
        if experts is not None and index in experts.layers_selected:
            return lambda mlp, value: adapted_grouped_moe(mlp, value, decode, adapter=experts, layer=index)
        return lambda mlp, value: fast_moe.grouped_moe(mlp, value, decode)

    for index, block in enumerate(blocks):
        hook = ((lambda projected, index=index: attention(index, projected))
                if attention is not None and index in attention.layers_selected else None)
        forward = lambda value, block=block, hook=hook, fn=site(index): kv.prefill_block(
            block, value, hook, experts=fn)[0]
        x = checkpoint(forward, x, use_reentrant=False) if training else forward(x)
    return x


def make_hidden(model, *, decode, kv, width):
    """hidden(adapter, ids, training): the full-prefix forward with a composite adapter. It
    ends with the output norm as the plain path does (b01_worker.make_hidden); the first
    registration returned the raw residual stream, and its logits were not the model's."""
    import contextlib

    def hidden(adapter, ids, training):
        attention, experts = composite(adapter)
        context = contextlib.nullcontext() if training else torch.no_grad()
        with context:
            packed = model.emb[ids.reshape(-1)].contiguous()
            x = decode(packed, model.emb_kind).reshape(1, -1, width)
            return model.norm(run_blocks(tuple(model.blocks), x, attention, experts, training=training,
                                         decode=decode, kv=kv))
    return hidden


def make_decoder(model, layers, *, decode, kv):
    """A cached decoder whose prefill(prompt_ids, adapter) and step(token) take a composite
    adapter; the expert sites use the same decorated grouped MoE as the training path."""
    import time

    import fast_moe

    class CompositeDecoder(kv.KVDecoder):

        def __init__(self):
            super().__init__(model, layers, decode=decode, batched_experts=False)
            self._experts_adapter = None

        def _site(self, index):
            adapter = self._experts_adapter
            if adapter is not None and index in adapter.layers_selected:
                return lambda mlp, value: adapted_grouped_moe(mlp, value, self._decode,
                                                              adapter=adapter, layer=index)
            return lambda mlp, value: fast_moe.grouped_moe(mlp, value, self._decode)

        def prefill(self, prompt_ids, adapter):
            if not prompt_ids:
                raise ValueError('empty prompt')
            started = time.monotonic()
            self.cache, self.position, self.adapter = [], -1, composite(adapter)[0]
            self._experts_adapter = composite(adapter)[1]
            self._stats = {'min_top2_margin': float('inf')}
            x = self._embed(prompt_ids)
            for index, block in enumerate(self.model.blocks):
                x, keys, values = kv.prefill_block(block, x, self._hook(index), self.theta,
                                                   self._site(index), index=index)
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
            x = self._embed([token])
            for index, block in enumerate(self.model.blocks):
                keys, values = self.cache[index]
                x, keys, values = kv.decode_block(block, x, keys, values, self.position + 1,
                                                  self._hook(index), self.theta, self._site(index),
                                                  index=index)
                self.cache[index] = (keys, values)
            logits = self.model.logits(self.model.norm(x))
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError('nonfinite decode logits')
            seconds = time.monotonic() - started
            self.position += 1
            self._stats['min_top2_margin'] = min(self._stats['min_top2_margin'], self._margin(logits))
            self._stats['decode_seconds'] = self._stats.get('decode_seconds', 0.0) + seconds
            self._stats['decode_tokens'] = self._stats.get('decode_tokens', 0) + 1
            return logits

    return CompositeDecoder()
