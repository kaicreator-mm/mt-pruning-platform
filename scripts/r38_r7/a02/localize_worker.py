"""R38-R7 A02: locate the first difference between cached and full-prefix decoding.

The archived R6.1 memory check (r38-r6-1-memory-check-v1) shows that the two paths differ
before any memory is applied: off_base logit probes deviate from the first decode step and
one off row diverges at a top-2 tie. This worker therefore compares the paths operator by
operator on the real K64 and real panel rows, and measures whether the fp16 products depend
on the number of rows in a call. The controller is torch-free. Nothing here changes a
tolerance, a weight or the qualification rule; it only reports where the paths first differ.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parents[1] / 'r38_r6_1') not in sys.path:
    sys.path.insert(0, str(HERE.parents[1] / 'r38_r6_1'))

import memory_worker as mw

LOCALIZE_BATCH = 'r38-r7-a02-localize-v%d'
LABEL = 'MT_PRUNING_R38_R7_A02_LOCALIZE'
MAX_STEPS = 16
AUDIT_CONTINUATION = 24
# (name, uses the recovered R5 adapter, memory arm)
CONFIGURATIONS = (('off_base', False, None), ('off_recovered', True, None),
                  ('source_base', False, 'source'), ('source_recovered', True, 'source'),
                  ('prompt_base', False, 'prompt'))
CANDIDATE_CONFIGURATIONS = (('off_base', False, None), ('source_base', False, 'source'),
                            ('off_recovered', True, None), ('source_recovered', True, 'source'))
# (name, disable fp16 reduced-precision reductions, ascending expert accumulation)
CANDIDATES = (('default', False, False), ('no_reduced_precision_reduction', True, False),
              ('ordered_expert_accumulation', False, True), ('flag_and_ordered', True, True))
# Computational order inside one block.
OPS = ('x_in', 'y', 'q_raw', 'k_raw', 'v_raw', 'q', 'k', 'v', 'score', 'prob', 'z', 'projected',
       'x1', 'normed', 'moe', 'x2', 'out')
ROW_OPS = ('x_in', 'y', 'z', 'projected', 'x1', 'normed', 'moe', 'x2', 'out', 'q_raw', 'k_raw',
           'v_raw')
SHAPES = (2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
SCOPE = 'R38_R7_DEVELOPMENT_ONLY_RUNTIME_DIAGNOSIS'


def continuation_addresses(mode, prompt, span, continuation):
    """Continuation addresses from one full-prefix pass and from one-token steps."""
    if mode == 'prompt':
        whole, _ = mw.memory_policy.prompt_addresses(prompt, continuation)
        _, history = mw.memory_policy.prompt_addresses(prompt, ())
        segment = mw.memory_policy.SEGMENTS['system']
    else:
        whole, _ = mw.memory_policy.source_addresses(prompt, span, continuation)
        _, history = mw.memory_policy.source_addresses(prompt, span, ())
        segment = mw.memory_policy.SEGMENTS['target']
    stepwise = []
    for token in continuation:
        index, history = mw.memory_policy.addresses([token], [segment], history)
        stepwise.append(index[0])
    return whole[len(prompt):], stepwise


def audit_row(row, length=AUDIT_CONTINUATION):
    """Address and layout facts of one real row; no model and no GPU."""
    prompt, span = list(row['ids']), tuple(row['source_span'])
    continuation = list(row['response_ids'])[:length]
    result = {'token_record_sha256': row['token_record_sha256'], 'direction': row['direction'],
              'prompt_tokens': len(prompt), 'source_span': list(span),
              'source_positions': sum(mw.memory_policy.prompt_mask(prompt, span)),
              'continuation_tokens': len(continuation)}
    for mode in ('prompt', 'source'):
        whole, stepwise = continuation_addresses(mode, prompt, span, continuation)
        mismatches = [i for i, (a, b) in enumerate(zip(whole, stepwise)) if a != b]
        segment = mw.memory_policy.SEGMENTS['system' if mode == 'prompt' else 'target']
        fresh, _ = mw.memory_policy.addresses(continuation[:1], [segment])
        result[mode] = {'mismatches': len(mismatches),
                        'first_mismatch': mismatches[0] if mismatches else None,
                        'first_key_equals_fresh_segment': bool(stepwise) and fresh[0] == stepwise[0]}
    return result


def summarize_audit(audits):
    return {'rows': len(audits),
            'address_mismatches': {mode: sum(a[mode]['mismatches'] for a in audits)
                                   for mode in ('prompt', 'source')},
            'source_first_key_isolated_rows': sum(a['source']['first_key_equals_fresh_segment']
                                                  for a in audits),
            'prompt_first_key_isolated_rows': sum(a['prompt']['first_key_equals_fresh_segment']
                                                  for a in audits),
            'continuation_tokens': sum(a['continuation_tokens'] for a in audits),
            'memory_positions_per_prompt': {'min': min(a['source_positions'] for a in audits),
                                            'max': max(a['source_positions'] for a in audits)}}


def logits_record(cached, full):
    """The same probe fields as kv_generate.cached_greedy, without token identities."""
    cached, full = cached.detach().float()[0, 0], full.detach().float()[0, 0]
    cached_top, full_top = cached.topk(2).values, full.topk(2).values
    return {'max_abs_logit_diff': float((cached - full).abs().max()),
            'top1_logit_diff': float(cached_top[0] - full_top[0]),
            'argmax_equal': int(cached.argmax()) == int(full.argmax()),
            'cached_margin': float(cached_top[0] - cached_top[1]),
            'full_prefix_margin': float(full_top[0] - full_top[1])}


def resolve_batch(args):
    return LOCALIZE_BATCH % args.version


def preflight(args):
    """CPU-only: real panel, checkpoint, memory and address facts; no GPU."""
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    panel, panel_report = mw.load_panel(args.panel_version)
    mw.load_memory('cpu')
    state, start = mw.eval_worker.load_checkpoint(args.start_batch, args.start_step)
    audits = [audit_row(row) for row in panel['rows']]
    summary = summarize_audit(audits)
    if summary['address_mismatches'] != {'prompt': 0, 'source': 0}:
        raise RuntimeError('full-prefix and one-token addresses differ on real rows')
    if summary['source_first_key_isolated_rows'] != len(audits):
        raise RuntimeError('a first target key retrieves through the source or wrapper suffix')
    return {'status': 'R38_R7_A02_PREFLIGHT_PASS', 'source_commit': args.source_commit,
            'panel_sha256': panel_report['panel_sha256'],
            'start_checkpoint': {k: start[k] for k in ('batch', 'step', 'sha256')},
            'ngram_sha256': mw.NGRAM_SHA256, 'address_audit': summary,
            'check_rows': [{'direction': row['direction'], 'group': row['group'],
                            'prompt_tokens': len(row['ids']), 'start': row['start']}
                           for row in mw.check_rows(panel['rows'])],
            'max_steps': MAX_STEPS, 'scope': SCOPE}


def embed(model, ids, decode):
    import torch
    packed = model.emb[torch.tensor(ids, device=model.emb.device)].contiguous()
    return decode(packed, model.emb_kind).reshape(1, len(ids), -1)


def hook_for(adapter, index, layers):
    if adapter is None or index not in layers:
        return None
    return lambda projected: adapter(index, projected)


def last_row(**parts):
    """Intermediates of the last position; heads keep their axis."""
    return {name: value[:, -1] if name in ROW_OPS else value[:, :, -1]
            for name, value in parts.items()}


def traced_prefill_block(block, x, hook, experts, post, index):
    """kv_generate.prefill_block arithmetic, also returning the last position's products."""
    import torch
    import kv_generate
    head_dim, q_heads, kv_heads, repeat = kv_generate.geometry(block)
    b, n, width = x.shape
    y = block.n1(x)
    q_raw, k_raw, v_raw = block.q(y), block.k(y), block.v(y)
    q = block.qn(q_raw.reshape(b, n, q_heads, head_dim).transpose(1, 2))
    k = block.kn(k_raw.reshape(b, n, kv_heads, head_dim).transpose(1, 2))
    v = v_raw.reshape(b, n, kv_heads, head_dim).transpose(1, 2)
    c, s = kv_generate.rope_tables(torch.arange(n, device=x.device, dtype=torch.float32),
                                   head_dim, kv_generate.ROPE_THETA, x.dtype)
    q = kv_generate.rot(q, c, s)
    k = kv_generate.rot(k, c, s)
    kr, vr = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)
    a = q @ kr.transpose(-2, -1) * head_dim ** -0.5
    a = a.masked_fill(torch.ones((n, n), device=x.device, dtype=torch.bool).triu(1), float('-inf'))
    prob = a.softmax(-1, dtype=torch.float32).to(x.dtype)
    z = (prob @ vr).transpose(1, 2).contiguous().reshape(b, n, -1)
    projected = block.o(z)
    x1 = x + (projected if hook is None else hook(projected))
    normed = block.n2(x1)
    routed = experts is not None and hasattr(block.mlp, 'router')
    moe = experts(block.mlp, normed) if routed else block.mlp(normed)
    x2 = x1 + moe
    result = kv_generate.post_block(post, index, x2)
    parts = last_row(x_in=x, y=y, q_raw=q_raw, k_raw=k_raw, v_raw=v_raw, q=q, k=k, v=v, score=a,
                     prob=prob, z=z, projected=projected, x1=x1, normed=normed, moe=moe, x2=x2,
                     out=result)
    # The whole batch of normalized MoE inputs is kept for the operator-level dive.
    return result, k, v, parts, kr, vr, normed


def traced_decode_block(block, x, keys, values, position, hook, experts, post, index):
    """kv_generate.decode_block arithmetic, also returning the new position's products."""
    import torch
    import kv_generate
    head_dim, q_heads, kv_heads, repeat = kv_generate.geometry(block)
    b, n, width = x.shape
    y = block.n1(x)
    q_raw, k_raw, v_raw = block.q(y), block.k(y), block.v(y)
    q = block.qn(q_raw.reshape(b, n, q_heads, head_dim).transpose(1, 2))
    k = block.kn(k_raw.reshape(b, n, kv_heads, head_dim).transpose(1, 2))
    v = v_raw.reshape(b, n, kv_heads, head_dim).transpose(1, 2)
    c, s = kv_generate.rope_tables(torch.tensor([position], device=x.device, dtype=torch.float32),
                                   head_dim, kv_generate.ROPE_THETA, x.dtype)
    q = kv_generate.rot(q, c, s)
    k = kv_generate.rot(k, c, s)
    keys, values = torch.cat((keys, k), dim=2), torch.cat((values, v), dim=2)
    kr, vr = keys.repeat_interleave(repeat, dim=1), values.repeat_interleave(repeat, dim=1)
    a = q @ kr.transpose(-2, -1) * head_dim ** -0.5
    prob = a.softmax(-1, dtype=torch.float32).to(x.dtype)
    z = (prob @ vr).transpose(1, 2).contiguous().reshape(b, n, -1)
    projected = block.o(z)
    x1 = x + (projected if hook is None else hook(projected))
    normed = block.n2(x1)
    routed = experts is not None and hasattr(block.mlp, 'router')
    moe = experts(block.mlp, normed) if routed else block.mlp(normed)
    x2 = x1 + moe
    result = kv_generate.post_block(post, index, x2)
    parts = last_row(x_in=x, y=y, q_raw=q_raw, k_raw=k_raw, v_raw=v_raw, q=q, k=k, v=v, score=a,
                     prob=prob, z=z, projected=projected, x1=x1, normed=normed, moe=moe, x2=x2,
                     out=result)
    return result, keys, values, parts, kr, vr


def projection_weight(module, decode):
    """The fp16 matrix of a Dense projection or of a packed expert bank."""
    if hasattr(module, 'packed'):
        import torch
        return decode(module.packed, module.kind, torch.float16)
    return module.weight


def difference(cached, full):
    """None when bitwise equal, else [differing elements, largest absolute gap]."""
    import torch
    if cached.shape != full.shape or cached.dtype != full.dtype:
        return ['shape', list(cached.shape), list(full.shape)]
    if torch.equal(cached, full):
        return None
    return [int((cached != full).sum()), float((cached.float() - full.float()).abs().max())]


def compare_blocks(cached_last, full_last, full_inputs, prefill_inputs, prompt_tokens, keep=3):
    """First differing block and operation, with details for the first differing blocks."""
    blocks, first_block, first_op = {}, None, None
    for index, (cached, full) in enumerate(zip(cached_last, full_last)):
        ops = {op: difference(cached[op], full[op]) for op in OPS}
        differing = [op for op in OPS if ops[op] is not None]
        if not differing:
            continue
        if first_block is None:
            first_block, first_op = index, differing[0]
        blocks[index] = {'first_op': differing[0], 'ops': ops} if len(blocks) < keep else differing[0]
    prompt = [index for index, (full, cached) in enumerate(zip(full_inputs, prefill_inputs))
              if difference(full[:, :prompt_tokens], cached) is not None]
    return {'first_block': first_block, 'first_op': first_op,
            'differing_blocks': len(blocks), 'blocks': blocks,
            'prompt_rows_first_block': prompt[0] if prompt else None,
            'prompt_rows_differing_blocks': len(prompt)}


def traced_grouped_moe(mlp, x, decode):
    """fast_moe.grouped_moe arithmetic with every per-expert product."""
    import torch
    import torch.nn.functional as F
    import fast_moe
    shape = x.shape
    v = x.reshape(-1, mlp.router.shape[1])
    logits = F.linear(v.float(), mlp.router)
    p = logits.sigmoid()
    ids = (p + mlp.bias).topk(fast_moe.TOP_K, dim=-1, sorted=False).indices
    weights = p.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * fast_moe.ROUTING_SCALE
    order = ids.unique().tolist()
    banks = []
    for name in ('gate', 'up', 'down'):
        bank = getattr(mlp, name)
        rows = bank.packed[order]
        banks.append(decode(rows.reshape(-1, rows.shape[-1]), bank.kind, v.dtype).reshape(
            len(order), rows.shape[1], -1))
    gates, ups, downs = banks
    z = torch.zeros_like(v)
    outputs = {}
    for slot, expert in enumerate(order):
        row, position = torch.where(ids == expert)
        u = v[row]
        y = F.linear(F.silu(F.linear(u, gates[slot])) * F.linear(u, ups[slot]), downs[slot])
        z.index_add_(0, row, (y * weights[row, position, None]).to(v.dtype))
        outputs[int(expert)] = y
    shared = mlp.shared(v)
    return (z + shared).reshape(shape), {'router_logits': logits, 'p': p, 'ids': ids, 'weights': weights,
                                         'order': order, 'experts': outputs, 'shared': shared, 'z': z}


def ordered_grouped_moe(mlp, x, decode):
    """fast_moe.grouped_moe with each expert's contribution added in ascending expert order."""
    import torch
    import torch.nn.functional as F
    import fast_moe
    shape = x.shape
    v = x.reshape(-1, mlp.router.shape[1])
    p = F.linear(v.float(), mlp.router).sigmoid()
    ids = (p + mlp.bias).topk(fast_moe.TOP_K, dim=-1, sorted=False).indices
    weights = p.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * fast_moe.ROUTING_SCALE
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
        y = F.linear(F.silu(F.linear(u, gates[slot])) * F.linear(u, ups[slot]), downs[slot])
        z[row] += (y * weights[row, position, None]).to(v.dtype)
    return (z + mlp.shared(v)).reshape(shape)


def residuals(memory, arm, row):
    """(residual for the cached decoder, factory of a fresh residual per full-prefix pass)."""
    decision = {'enabled': True, 'reason': 'real_row_config_check'} if arm else {
        'enabled': False, 'reason': 'memory_off'}
    cached = (mw.residual_for_rows(memory, arm, [row], {row['token_record_sha256']: decision})
              if arm == 'source' else mw.residual_for(memory, arm, row, decision))
    return cached, (lambda: mw.residual_for(memory, arm, row, decision))


def traced_cached_prefill(model, prompt, adapter, residual, decode, experts, layers):
    """The prefill of kv_generate.KVDecoder, keeping every block input of the prompt."""
    post = None if residual is None else residual.post
    if residual is not None:
        residual.begin_prompt(prompt)
    x = embed(model, prompt, decode)
    inputs, cache = [], []
    for index, block in enumerate(model.blocks):
        inputs.append(x)
        x, k, v, _, _, _, _ = traced_prefill_block(block, x, hook_for(adapter, index, layers),
                                                   experts, post, index)
        cache.append((k, v))
    return model.logits(model.norm(x[:, -1:])), cache, inputs


def traced_cached_step(model, token, cache, position, adapter, residual, decode, experts, layers):
    if residual is not None:
        residual.begin_step(token)
    x = embed(model, [token], decode)
    last, attention, updated = [], [], []
    for index, block in enumerate(model.blocks):
        keys, values = cache[index]
        x, keys, values, parts, kr, vr = traced_decode_block(
            block, x, keys, values, position, hook_for(adapter, index, layers), experts,
            None if residual is None else residual.post, index)
        last.append(parts)
        attention.append((kr, vr))
        updated.append((keys, values))
    return model.logits(model.norm(x)), updated, last, attention


def traced_full(model, ids, adapter, residual, decode, experts, layers, prompt_tokens):
    """memory_runtime.full_prefix_logits arithmetic, keeping block inputs and last products."""
    if residual is not None:
        residual.begin_tokens(ids[:prompt_tokens], ids[prompt_tokens:])
    post = None if residual is None else residual.post
    x = embed(model, ids, decode)
    inputs, last, attention, normeds = [], [], [], []
    for index, block in enumerate(model.blocks):
        inputs.append(x)
        x, _, _, parts, kr, vr, normed = traced_prefill_block(
            block, x, hook_for(adapter, index, layers), experts, post, index)
        last.append(parts)
        attention.append((kr, vr))
        normeds.append(normed)
    return model.logits(model.norm(x[:, -1:])), inputs, last, attention, normeds


def dive(block, index, first_op, cached, full, full_normed, cached_attention, full_attention, decode):
    """One level below the first differing operation of one block."""
    import torch
    import torch.nn.functional as F
    out = {'block': index, 'first_op': first_op}
    weight = lambda name: projection_weight(getattr(block, name), decode)
    if first_op in ('q_raw', 'k_raw', 'v_raw', 'projected'):
        name = 'o' if first_op == 'projected' else first_op[:-4]
        source = full['z'] if first_op == 'projected' else full['y']
        single = F.linear(source, weight(name))
        out.update(linear=name, single_row_vs_full=difference(single, full[first_op]),
                   single_row_vs_cached=difference(single, cached[first_op]))
    elif first_op == 'score':
        scale = block.qn.weight.numel() ** -0.5
        kr = full_attention[index][0]
        single = full['q'] @ kr.transpose(-2, -1) * scale
        out.update(single_row_vs_full=difference(single, full['score']),
                   single_row_vs_cached=difference(single, cached['score']),
                   cached_vs_full=difference(cached['score'], full['score']))
    elif first_op == 'prob':
        single = full['score'].softmax(-1, dtype=torch.float32).to(full['prob'].dtype)
        out.update(single_row_vs_full=difference(single, full['prob']),
                   single_row_vs_cached=difference(single, cached['prob']))
    elif first_op == 'z':
        vr = full_attention[index][1]
        single = (full['prob'] @ vr).transpose(1, 2).contiguous().reshape(1, -1)
        out.update(single_row_vs_full=difference(single, full['z']),
                   single_row_vs_cached=difference(single, cached['z']))
    elif first_op == 'moe':
        # The whole batch enters the MoE; only its last row is the new position.
        whole, detail_full = traced_grouped_moe(block.mlp, full_normed, decode)
        single, detail_single = traced_grouped_moe(block.mlp, full_normed[:, -1:], decode)
        cached_output, detail_cached = traced_grouped_moe(block.mlp, cached['normed'].unsqueeze(1), decode)
        shared = sorted(set(detail_full['order']) & set(detail_cached['order']))
        out.update(
            batch_reproduces_full=difference(whole[:, -1], full['moe']),
            normed_equal=difference(cached['normed'], full['normed']),
            router_single_row_vs_full=difference(detail_single['router_logits'],
                                                 detail_full['router_logits'][-1:]),
            router_cached_vs_full=difference(detail_cached['router_logits'],
                                             detail_full['router_logits'][-1:]),
            same_experts_cached_vs_full=sorted(detail_cached['order']) == sorted(detail_full['order']),
            expert_rows_full={str(e): int((detail_full['ids'] == e).sum()) for e in detail_full['order']},
            expert_single_row_vs_full={str(e): difference(detail_single['experts'][e],
                                                          detail_full['experts'][e][-1:])
                                       for e in detail_single['order']},
            expert_cached_vs_full={str(e): difference(detail_cached['experts'][e],
                                                      detail_full['experts'][e][-1:]) for e in shared},
            shared_single_row_vs_full=difference(detail_single['shared'], detail_full['shared'][-1:]),
            shared_cached_vs_full=difference(detail_cached['shared'], detail_full['shared'][-1:]),
            output_single_row_vs_full=difference(single, whole[:, -1:]),
            output_cached_vs_full=difference(cached_output, whole[:, -1:]))
    return out


def shape_dependence(fn, row, sizes):
    """Row 0 of fn(row repeated m times) against m=1 and against the largest m."""
    single, results = fn(row)[0], {}
    for m in sizes:
        results[m] = fn(row.expand(m, -1).contiguous())[0]
    largest = results[max(sizes)]
    return {str(m): {'vs_1': difference(single, results[m]) or [0, 0.0],
                     'vs_largest': difference(largest, results[m]) or [0, 0.0]} for m in sizes}


def shape_stage(model, decode, rows_count):
    """Whether real fp16 products depend on the number of rows in a call."""
    import torch
    import torch.nn.functional as F
    import fast_moe
    report = {}
    x = embed(model, list(range(min(rows_count, 256))), decode)[0]
    for index in (1, 3, 15, 31, 47):  # block 0 is dense and has no router
        block = model.blocks[index]
        y = block.n1(x)
        generator = torch.Generator(device='cuda').manual_seed(7)
        entry = {}
        for name in ('q', 'k', 'v', 'o'):
            weight = projection_weight(getattr(block, name), decode)
            if weight.shape[1] == y.shape[1]:
                source = y[:1]
            else:
                source = torch.randn(1, weight.shape[1], generator=generator, device='cuda',
                                     dtype=torch.float16)
            entry[name] = shape_dependence(lambda rows, w=weight: F.linear(rows, w), source, SHAPES)
        normed = block.n2(y)[:1]
        entry['moe'] = shape_dependence(
            lambda rows: fast_moe.grouped_moe(block.mlp, rows.reshape(1, -1, 2048), decode).reshape(-1, 2048),
            normed, SHAPES)
        entry['router_fp32'] = shape_dependence(
            lambda rows: F.linear(rows.float(), block.mlp.router), normed, SHAPES)
        entry['shared'] = shape_dependence(
            lambda rows: block.mlp.shared(rows.reshape(1, -1, 2048)).reshape(-1, 2048), normed, SHAPES)
        report[str(index)] = entry
    return report


def candidate_stage(model, memory, row, adapter, arm, decode, flag, ordered, max_steps):
    """Untraced cached and full-prefix logits under one candidate runtime setting."""
    import torch
    import kv_generate
    import fast_moe
    import memory_runtime
    layers, eos = mw.b01_worker.LAYERS, mw.b01_worker.EOS
    prompt = list(row['ids'][:row['start']])
    cached_residual, full_factory = residuals(memory, arm, row)
    previous_flag = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    original = kv_generate.moe_single_token
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False if flag else previous_flag
    if ordered:
        kv_generate.moe_single_token = ordered_grouped_moe
    try:
        moe = ordered_grouped_moe if ordered else fast_moe.grouped_moe
        experts = lambda mlp, value: moe(mlp, value, decode)
        decoder = memory_runtime.decoder_factory(model, layers, cached_residual, decode=decode)
        z = decoder.prefill(prompt, adapter)
        new, steps = [], []
        for step in range(max_steps):
            reference = memory_runtime.full_prefix_logits(
                model, prompt + new, adapter, layers, full_factory(), decode=decode,
                theta=kv_generate.ROPE_THETA, experts=experts, prompt_tokens=len(prompt))
            record = dict(logits_record(z, reference), step=step, prefix_tokens=len(prompt) + len(new))
            steps.append(record)
            if not record['argmax_equal']:
                break
            token = int(z.argmax(-1))
            new.append(token)
            if token == eos:
                break
            z = decoder.step(token)
        diverged = next((s for s in steps if not s['argmax_equal']), None)
        return {'steps': steps, 'steps_compared': len(steps), 'shared_tokens': len(new),
                'argmax_equal_all': diverged is None,
                'first_divergence': None if diverged is None else {
                    k: diverged[k] for k in ('step', 'cached_margin', 'full_prefix_margin')},
                'max_abs_logit_diff': max(s['max_abs_logit_diff'] for s in steps),
                'exact_all': all(s['max_abs_logit_diff'] == 0.0 for s in steps)}
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = previous_flag
        kv_generate.moe_single_token = original


def self_check_stage(model, row, decode, experts, layers):
    """The traced arithmetic must equal the validated functions bitwise."""
    import torch
    import kv_generate
    prompt = list(row['ids'][:row['start']])
    decoder = kv_generate.KVDecoder(model, layers, decode=decode)
    reference = decoder.prefill(prompt, None)
    traced_logits, cache, _ = traced_cached_prefill(model, prompt, None, None, decode, experts, layers)
    token = int(reference.argmax(-1))
    reference_step = decoder.step(token)
    traced_step = traced_cached_step(model, token, cache, len(prompt), None, None, decode,
                                     experts, layers)[0]
    again_step = decoder.prefill(prompt, None)
    again_step = decoder.step(token)
    return {'prefill_bitwise_equal': torch.equal(reference, traced_logits),
            'decode_bitwise_equal': torch.equal(reference_step, traced_step),
            'run_to_run_prefill_and_decode_equal': torch.equal(reference_step, again_step)}


def traced_stage(model, memory, rows, recovered, decode, experts, batch):
    """Per block and operation, the first difference of the two paths on real rows."""
    layers, eos = mw.b01_worker.LAYERS, mw.b01_worker.EOS
    traced = []
    for name, use_adapter, arm in CONFIGURATIONS:
        adapter = recovered if use_adapter else None
        for index, row in enumerate(rows):
            mw.stage2_worker.guard(batch)()
            prompt = list(row['ids'][:row['start']])
            cached_residual, full_factory = residuals(memory, arm, row)
            logits_c, cache, prefill_inputs = traced_cached_prefill(
                model, prompt, adapter, cached_residual, decode, experts, layers)
            new, steps, cached_last, cached_attention, dives = [], [], None, None, []
            for step in range(min(MAX_STEPS, row['generation_cap'])):
                mw.stage2_worker.guard(batch)()
                logits_f, full_inputs, full_last, full_attention, full_normeds = traced_full(
                    model, prompt + new, adapter, full_factory(), decode, experts, layers, len(prompt))
                record = dict(logits_record(logits_c, logits_f), step=step,
                              prefix_tokens=len(prompt) + len(new))
                if cached_last is not None:
                    record.update(compare_blocks(cached_last, full_last, full_inputs,
                                                 prefill_inputs, len(prompt)))
                    first = record['first_block']
                    if first is not None and len(dives) < 2 and (not dives or not record['argmax_equal']):
                        try:
                            detail = dive(model.blocks[first], first, record['first_op'],
                                          cached_last[first], full_last[first], full_normeds[first],
                                          cached_attention[first], full_attention[first], decode)
                        except Exception as exc:  # a dive is evidence, not a precondition
                            detail = {'block': first, 'first_op': record['first_op'],
                                      'error': '%s: %s' % (type(exc).__name__, exc)}
                        dives.append(dict(detail, step=step))
                steps.append(record)
                print(json.dumps({'a02_trace': name, 'row': index, 'step': step,
                                  'argmax_equal': record['argmax_equal'],
                                  'max_abs_logit_diff': record['max_abs_logit_diff'],
                                  'first_block': record.get('first_block'),
                                  'first_op': record.get('first_op')}), flush=True)
                if not record['argmax_equal']:
                    break
                token = int(logits_c.argmax(-1))
                new.append(token)
                if token == eos:
                    break
                logits_c, cache, cached_last, cached_attention = traced_cached_step(
                    model, token, cache, len(prompt) + len(new) - 1, adapter, cached_residual,
                    decode, experts, layers)
            traced.append({'configuration': name, 'row': index, 'direction': row['direction'],
                           'steps': steps, 'dives': dives})
    return traced


def worker_localize(args, out):
    """GPU: address facts, traced comparison, product shape dependence and candidate settings."""
    import torch
    panel, panel_report = mw.load_panel(args.panel_version)
    state, start = mw.eval_worker.load_checkpoint(args.start_batch, args.start_step)
    recovered = mw.eval_worker.loaded_adapter(state)
    memory = mw.load_memory('cuda')
    model = mw.stage2_worker.build_model(args.grouped)['model']
    decode, experts = mw.model_extras()
    rows = mw.check_rows(panel['rows'])
    started = time.monotonic()
    audit = summarize_audit([audit_row(row) for row in panel['rows']])
    self_check = self_check_stage(model, rows[0], decode, experts, mw.b01_worker.LAYERS)
    traced = traced_stage(model, memory, rows, recovered, decode, experts, args.batch)
    shapes = {}
    for flag in (False, True):
        previous = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = not flag and previous
        try:
            try:
                shapes['no_reduced_precision_reduction' if flag else 'default'] = shape_stage(
                    model, decode, len(rows[1]['ids']))
            except Exception as exc:
                shapes['no_reduced_precision_reduction' if flag else 'default'] = {
                    'error': '%s: %s' % (type(exc).__name__, exc)}
        finally:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = previous
    candidates = []
    for name, flag, ordered in CANDIDATES:
        for configuration, use_adapter, arm in CANDIDATE_CONFIGURATIONS:
            for index in (0, 1):
                mw.stage2_worker.guard(args.batch)()
                row = rows[index]
                try:
                    result = candidate_stage(model, memory, row, recovered if use_adapter else None,
                                             arm, decode, flag, ordered, MAX_STEPS)
                except Exception as exc:
                    result = {'error': '%s: %s' % (type(exc).__name__, exc), 'steps': [],
                              'steps_compared': 0, 'exact_all': False, 'argmax_equal_all': False,
                              'max_abs_logit_diff': None, 'first_divergence': None}
                    torch.cuda.empty_cache()
                candidates.append(dict(result, candidate=name, configuration=configuration,
                                       row=index, direction=row['direction']))
                print(json.dumps({'a02_candidate': name, 'configuration': configuration,
                                  'row': index, 'exact_all': result['exact_all'],
                                  'argmax_equal_all': result['argmax_equal_all'],
                                  'max_abs_logit_diff': result['max_abs_logit_diff']}), flush=True)
    report = {'status': 'A02_LOCALIZATION_COMPLETE', 'batch': args.batch,
              'source_commit': args.source_commit, 'panel_sha256': panel_report['panel_sha256'],
              'start_checkpoint': {k: start[k] for k in ('batch', 'step', 'sha256')},
              'model_sha256': mw.l02_worker.MODEL_SHA256, 'ngram_sha256': mw.NGRAM_SHA256,
              'kv_generate_sha256': mw.l02_worker.sha256_file(mw.R5 / 'kv_generate.py'),
              'fast_moe_sha256': mw.l02_worker.sha256_file(mw.R5 / 'fast_moe.py'),
              'memory_runtime_sha256': mw.l02_worker.sha256_file(mw.HERE / 'memory_runtime.py'),
              'torch': torch.__version__, 'cuda': torch.version.cuda,
              'device': torch.cuda.get_device_name(0),
              'flags': {'allow_fp16_reduced_precision_reduction':
                        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                        'allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled()},
              'address_audit': audit, 'traced_self_check': self_check, 'traced': traced,
              'shape_dependence': shapes, 'candidates': candidates,
              'max_steps': MAX_STEPS, 'promotion_eligible': False, 'scope': SCOPE,
              'seconds': time.monotonic() - started,
              'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                         'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20}}
    mw.write_new(out / 'localize.json', report)
    receipt = {'batch': args.batch, 'phase': 'localize', 'source_commit': args.source_commit,
               'status': report['status'],
               'localize_sha256': mw.l02_worker.sha256_file(out / 'localize.json'),
               'address_mismatches': audit['address_mismatches'], 'promotion_eligible': False}
    mw.write_new(out / 'worker_receipt.json', receipt)
    return receipt


def worker(args):
    os.umask(0o077)
    mw.l02_worker.assert_pins()
    out = mw.ROOT / args.batch
    out.mkdir(mode=0o700, exist_ok=False)
    try:
        receipt = worker_localize(args, out)
    except Exception:
        (out / 'worker_error.log').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0


def controller(args):
    os.umask(0o077)
    batch = args.batch
    out = mw.ROOT / batch
    receipt_path = out.with_name(out.name + '.chain_receipt.json')
    claim = out.with_name(out.name + '.controller_claim')
    if any(p.exists() or p.is_symlink() for p in (out, receipt_path, claim)):
        raise SystemExit('run or receipt identity exists; no replay')
    admitted, reasons = mw.b01_worker.lease_admits()
    if not admitted:
        raise SystemExit('GPU or shared locks busy (%s); defer without acquiring' % reasons)
    before = mw.l02_worker.lease_history()
    if mw.b01_worker.used_identity(mw.l02_worker.batch_records(before[1], batch)):
        raise SystemExit('batch identity exists; no replay')
    receipt = {'label': LABEL, 'batch': batch, 'phase': 'localize', 'status': 'CONTROLLER_RESERVED',
               'source_commit': args.source_commit}
    with claim.open('x', encoding='utf-8') as handle:
        handle.write(batch + '\n')
    mw.write_new(receipt_path, receipt)
    command = [str(mw.l02_worker.LEASE), 'run', '--holder', mw.stage2_worker.HOLDER,
               '--project', mw.stage2_worker.PROJECT, '--batch', batch, '--kind', 'gpu',
               '--max-minutes', str(args.max_minutes), '--unit', batch, '--hold-akg-lock', '--',
               '/usr/bin/timeout', '--signal=TERM', '--kill-after=10s', '%ds' % args.timeout_s,
               str(mw.l02_worker.WORKER_PY_GPU), '-B', str(Path(__file__).resolve()), 'worker',
               '--source-commit', args.source_commit, '--version', str(args.version),
               '--panel-version', str(args.panel_version), '--start-batch', args.start_batch,
               '--start-step', str(args.start_step)]
    if args.grouped:
        command.append('--grouped')
    rc = None
    try:
        rc = subprocess.run(command).returncode
        release = mw.stage2_worker.fresh_release(batch, before)
        worker_path = out / 'worker_receipt.json'
        complete = rc == 0 and release is not None and worker_path.is_file()
        refusals = None if complete else mw.b01_worker.refused_request(
            batch, before, return_code=rc, release=release, ran=out.exists())
        if refusals:
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            receipt.update(return_code=rc, status='LEASE_REFUSED_RELEASED', lease_refusals=refusals)
            mw.write_new(receipt_path.with_name('%s.lease_refused-%s.json' % (batch, stamp)), receipt)
            receipt_path.unlink()
            claim.unlink()
            print('GPU or shared locks busy; the lease refused before acquisition', file=sys.stderr, flush=True)
            return 75
        receipt.update(return_code=rc, release=release,
                       worker_receipt_sha256=mw.l02_worker.sha256_file(worker_path) if worker_path.is_file() else None,
                       status='CHAIN_TERMINAL' if complete else 'CHAIN_FAILED_NO_REPLAY')
    except Exception as exc:
        receipt.update(return_code=rc if rc is not None else 4, error=type(exc).__name__,
                       reason=str(exc), status='CHAIN_FAILED_NO_REPLAY')
    mw.l02_worker.write_receipt(receipt_path, receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0 if receipt['status'] == 'CHAIN_TERMINAL' else (receipt['return_code'] or 4)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('preflight', 'controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--version', type=int, default=1)
        p.add_argument('--panel-version', type=int, default=1)
        p.add_argument('--start-batch', default='r38-r5-b01-train-v8')
        p.add_argument('--start-step', type=int, default=128)
        p.add_argument('--grouped', action='store_true')
        if name == 'controller':
            p.add_argument('--max-minutes', type=int, default=60)
            p.add_argument('--timeout-s', type=int, default=3000)
    args = parser.parse_args()
    if args.mode == 'preflight':
        print(json.dumps(preflight(args), sort_keys=True))
        return
    args.batch = resolve_batch(args)
    if args.mode == 'controller':
        raise SystemExit(controller(args))
    try:
        raise SystemExit(worker(args))
    except SystemExit:
        raise
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise SystemExit(4)


if __name__ == '__main__':
    main()
