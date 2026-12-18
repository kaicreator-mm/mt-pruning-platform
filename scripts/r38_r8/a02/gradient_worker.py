"""R38-R8 A02: the direction-gradient probe on the real K64. No-replay GPU batches.

On the captured rows of a fit group (the rows on which D01 to D03 fit their maps), for each
row the gradient of the response-token cross entropy with respect to one fixed set of trainable
parameters: a rank-8 post-MoE compensation at layers 3, 8, 15 and 31 (4 x 2 x 2048 x 8 =
131,072 parameters). It is measured twice: at its zero start, where `up` is zero and the model
is S0 exactly, and at a seeded non-zero state. Per direction the token-summed and the row-
summed gradient are the gradients of the token-mean and the sentence-mean loss; their norms and
the angle between the two directions are recorded, and the direction weights of the round are
fixed from them. The split is rebuilt on the host and must equal the published one.

Two batches: `--phase gradient` probes the fit rows; `--phase cal_gradient` probes the cal rows
of the capture as the second reading (the weights are fixed on fit and cal, never on dev_probe).

The controller stays torch-free (the R7 lease controller, imported unchanged); the worker runs
inside the shared lease. Raw gradients stay on the V100; the receipt holds losses, norms and
cosines. Before the first backward pass the worker checks on the real model that the path
without a compensation is the pinned forward and that a zero compensation changes no logit.

  gradient_worker.py controller|worker --source-commit SHA --phase gradient|cal_gradient
                               --version N --splits-sha256 SHA [--grouped] [--max-minutes M --timeout-s S]
"""
import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'a01', HERE.parents[1] / 'r38_r7', HERE.parents[1] / 'r38_r6_1',
           HERE.parents[1] / 'r38_r6/b01', HERE.parents[1] / 'r38_r5/b01', HERE.parents[1] / 'r38_r4/l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

common = r8_common.r7
LABEL = 'MT_PRUNING_R38_R8_A02_DIRECTION_GRADIENT'
SCOPE = 'R38_R8_TRAINING_DIAGNOSIS_NOT_A_QUALITY_RESULT'
BATCHES = {'gradient': 'r38-r8-a02-gradient-v%d', 'cal_gradient': 'r38-r8-a02-calgradient-v%d'}
GROUPS = {'gradient': 'fit', 'cal_gradient': 'cal'}
PROBE_RULES = {
    'gradient': 'the fit rows that the capture holds, both directions, in token-record order',
    'cal_gradient': 'the cal rows that the capture holds, both directions, in token-record order'}
LEASE = (120, 7000)
FORWARDED = ('splits_sha256',)
STATES = ('zero_up', 'seeded')
RANK, SEED = 8, 42
LAYERS = r8_common.LAYERS
WIDTH = r8_common.WIDTH
DIRECTIONS = r8_common.DIRECTIONS


def resolve_batch(args):
    return BATCHES[args.phase] % args.version


def norm(vector):
    import torch
    return float(vector.norm())


def cosine(a, b):
    import torch
    return float((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-30))


def state_metrics(G, tokens, directions, samples, layers, rank, width):
    """Norms and angles of one state from the row gradients G (rows, parameters)."""
    import torch
    token_sum = G * tokens[:, None]
    index = {d: [i for i, x in enumerate(directions) if x == d] for d in DIRECTIONS}
    out = {'rows': len(directions), 'parameters': int(G.shape[1]),
           'by_direction': {}, 'between_directions': {}, 'within_direction': {}, 'paired_rows': []}
    for d, members in index.items():
        if not members:
            continue
        rows = G[members]
        unit = rows / rows.norm(dim=1, keepdim=True).clamp(min=1e-30)
        gram = unit @ unit.T
        off = (gram.sum() - gram.diagonal().sum()) / max(len(members) * (len(members) - 1), 1)
        out['by_direction'][d] = {
            'rows': len(members), 'supervised_tokens': int(tokens[members].sum()),
            'token_sum_norm': norm(token_sum[members].sum(0)), 'row_sum_norm': norm(rows.sum(0)),
            'mean_row_gradient_norm': float(rows.norm(dim=1).mean()),
            'cos_token_sum_row_sum': cosine(token_sum[members].sum(0), rows.sum(0)),
            'mean_pairwise_row_cosine': float(off) if len(members) > 1 else None,
            'per_layer_gradient_norm': per_layer(rows.sum(0), layers, rank, width),
            'per_layer_token_sum_norm': per_layer(token_sum[members].sum(0), layers, rank, width)}
        out['within_direction'][d] = float(off) if len(members) > 1 else None
    if all(index[d] for d in DIRECTIONS):
        a, b = index[DIRECTIONS[0]], index[DIRECTIONS[1]]
        out['between_directions'] = {
            'cos_token_sum': cosine(token_sum[a].sum(0), token_sum[b].sum(0)),
            'cos_row_sum': cosine(G[a].sum(0), G[b].sum(0))}
    for sample in sorted(set(samples)):
        members = [i for i, x in enumerate(samples) if x == sample]
        if len(members) == 2:
            out['paired_rows'].append({'sample_id': sample, 'cosine': cosine(G[members[0]], G[members[1]])})
    return out


def per_layer(vector, layers, rank, width):
    """The norm of the gradient slice of every layer (down then up)."""
    import torch
    out, offset = {}, 0
    for layer in layers:
        size = 2 * rank * width
        out[str(layer)] = float(vector[offset:offset + size].norm())
        offset += size
    if offset != vector.numel():
        raise RuntimeError('the parameter order is not the layer order')
    return out


def probe(state, hidden, logits, rows, check):
    """The row gradients of one adapter state."""
    import torch
    import post_moe
    from response_ce import response_ce
    adapter = post_moe.PostMoELowRank(WIDTH, LAYERS, RANK, zero_up=state == 'zero_up', seed=SEED).to('cuda')
    if adapter.parameter_count() != 4 * 2 * WIDTH * RANK:
        raise RuntimeError('the probe does not hold 131,072 parameters')
    gradients, losses, started = [], [], time.monotonic()
    for row in rows:
        check()
        adapter.zero_grad(set_to_none=True)
        ids = torch.tensor(row['ids'], device='cuda', dtype=torch.long)
        loss = response_ce(hidden(adapter, ids, True), ids, row['start'], logits, chunk=8, training=True)
        loss.backward()
        gradients.append(post_moe.flattened_gradient(adapter))
        losses.append(float(loss))
    G = torch.stack(gradients)
    if not bool(torch.isfinite(G).all()) or not all(math.isfinite(x) for x in losses):
        raise RuntimeError('a nonfinite gradient or loss')
    return adapter, G, losses, time.monotonic() - started


def worker_gradient(args, out):
    """GPU: the probe, after the identity checks on the real model."""
    import numpy as np
    import torch
    import capture
    import dataset_factory
    import fast_moe
    import kv_generate
    import post_moe
    import splits as split_module
    rows, manifest = dataset_factory.load_dataset(1)
    meta = capture.positions_meta()
    split = split_module.build(rows, meta)
    if split_module.digest(split) != args.splits_sha256:
        raise RuntimeError('the split built on this host is not the published one')
    by_hash = {row['token_record_sha256']: row for row in rows}
    group = GROUPS[args.phase]
    probe_rows = sorted((by_hash[key] for key, facts in split['rows'].items()
                         if facts['group'] == group and facts['captured']),
                        key=lambda row: row['token_record_sha256'])
    if not probe_rows:
        raise RuntimeError('no captured fit row to probe')
    check = r8_common.guard(args)
    model = common.mw.stage2_worker.build_model(args.grouped)
    decode, _ = common.mw.model_extras()
    hidden = post_moe.make_hidden(model['model'], decode=decode, kv=kv_generate, width=WIDTH,
                                  grouped=fast_moe.grouped_moe)
    first = torch.tensor(probe_rows[0]['ids'], device='cuda', dtype=torch.long)
    zero = post_moe.PostMoELowRank(WIDTH, LAYERS, RANK).to('cuda')
    with torch.no_grad():
        pinned = model['logits'](model['hidden'](None, first, False)[:, -1:])
        plain = model['logits'](hidden(None, first, False)[:, -1:])
        with_zero = model['logits'](hidden(zero, first, False)[:, -1:])
        path_equals_pinned, zero_equals_base = bool(torch.equal(plain, pinned)), bool(torch.equal(with_zero, pinned))
        del zero
    if not (path_equals_pinned and zero_equals_base):
        raise RuntimeError('the compensation path is not the pinned forward at zero')
    tokens = torch.tensor([len(row['response_ids']) for row in probe_rows], device='cuda', dtype=torch.float32)
    directions = [row['direction'] for row in probe_rows]
    samples = [row['sample_id'] for row in probe_rows]
    states, started = {}, time.monotonic()
    for state in STATES:
        adapter, G, losses, seconds = probe(state, hidden, model['logits'], probe_rows, check)
        path = out / ('gradients-%s.npy' % state)
        np.save(path, G.cpu().numpy())
        moved = float(sum(p.detach().abs().sum() for p in adapter.parameters()))
        states[state] = dict(
            state_metrics(G, tokens, directions, samples, LAYERS, RANK, WIDTH),
            up_weight_abs_sum=moved, seconds=seconds,
            losses=[{'token_record_sha256': row['token_record_sha256'], 'direction': row['direction'],
                     'response_tokens': len(row['response_ids']), 'mean_response_ce': loss}
                    for row, loss in zip(probe_rows, losses)],
            gradients_file=path.name, gradients_sha256=r8_common.sha256_file(path),
            gradients_shape=list(G.shape))
        print(json.dumps({'state': state, 'rows': len(probe_rows), 'seconds': round(seconds, 1),
                          'between': states[state]['between_directions']}), flush=True)
        del adapter, G
        torch.cuda.empty_cache()
    return {'batch': args.batch, 'phase': args.phase, 'source_commit': args.source_commit,
            'status': 'GRADIENT_PROBE_COMPLETE', 'splits_sha256': args.splits_sha256,
            'dataset_sha256': manifest['train_sha256'], 'model_sha256': r8_common.MODEL_SHA256,
            'path_without_compensation_equals_pinned': path_equals_pinned,
            'zero_compensation_equals_base': zero_equals_base,
            'probe': {'rule': PROBE_RULES[args.phase], 'group': group, 'rows': len(probe_rows),
                      'rows_by_direction': {d: directions.count(d) for d in DIRECTIONS},
                      'pairs': len(set(samples)),
                      'supervised_tokens': {d: int(sum(len(r['response_ids']) for r in probe_rows if r['direction'] == d))
                                            for d in DIRECTIONS},
                      'row_keys': [row['token_record_sha256'] for row in probe_rows]},
            'parameters': {'module': 'PostMoELowRank', 'rank': RANK, 'layers': list(LAYERS),
                           'count': 4 * 2 * WIDTH * RANK, 'states': list(STATES), 'seed': SEED},
            'states': states, 'seconds': time.monotonic() - started,
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                       'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
            'scope': SCOPE, 'promotion_eligible': False}


def worker(args):
    return r8_common.worker_shell(args, worker_gradient, resolve_batch(args))


def forward(args):
    """The worker arguments after the source commit: phase and version first, so the worker
    resolves the batch the controller reserved."""
    return (['--phase', args.phase, '--version', str(args.version), '--splits-sha256', args.splits_sha256]
            + (['--grouped'] if args.grouped else []))


def build_parser():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--phase', choices=sorted(BATCHES), required=True)
        p.add_argument('--version', type=int, default=1)
        p.add_argument('--splits-sha256', required=True, help='the published assignment the probe must rebuild')
        p.add_argument('--grouped', action='store_true')
        if name == 'controller':
            p.add_argument('--max-minutes', type=int)
            p.add_argument('--timeout-s', type=int)
    return parser


def main():
    args = build_parser().parse_args()
    args.batch = resolve_batch(args)
    if args.mode == 'controller':
        args.max_minutes = args.max_minutes or LEASE[0]
        args.timeout_s = args.timeout_s or LEASE[1]
        raise SystemExit(common.controller(args, Path(__file__), LABEL, args.phase, forward))
    try:
        raise SystemExit(worker(args))
    except SystemExit:
        raise
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise SystemExit(4)


if __name__ == '__main__':
    main()
