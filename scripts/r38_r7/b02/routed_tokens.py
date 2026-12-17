"""R38-R7 B02: the tokens every expert of the selected layers is routed on.

The training record of a routed-expert adapter states the tokens each selected expert
actually received. The training run counts, per site, the rows whose backward pass changed
the site's gradient and their response tokens; it does not count the routed tokens. This
batch measures that count on the real model: one forward pass over the 256 planned training
rows in their fixed order, without adapter, counting for every position which experts the
router selects. A routed adapter starts at zero output, so this is the routing of the first
training update exactly; later updates differ only through the adapter's own output.
Positions are counted over the whole row (prompt and response) and over the response alone.
The summed routing weight of every layer is recomputed and must select the experts that the
profile fixed for F4; otherwise the batch fails. No text is written.

  routed_tokens.py controller|worker --source-commit SHA [--version N] [--dataset-version 1]
                      [--profile-version 3] --grouped
      the same grouped build as the profile and the training; the controller also takes
      --max-minutes and --timeout-s. One no-replay batch r38-r7-b02-routed-tokens-vN.
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import b02_worker  # sets up the pinned module paths; torch-free at import
import b02_schedule as schedule
import common

LABEL = 'MT_PRUNING_R38_R7_B02_ROUTED_TOKENS'
SCOPE = 'R38_R7_DEVELOPMENT_RECORD_NOT_A_QUALITY_RESULT'
PHASE = 'routed-tokens'
BATCHES = {PHASE: 'r38-r7-b02-routed-tokens-v%d'}
LEASE = (45, 2400)
FORWARDED = ('dataset_version', 'profile_version')
DEFAULTS = {'dataset_version': 1, 'profile_version': 3}


def resolve_batch(args):
    return BATCHES[args.phase] % args.version


def routed(mlp, value, top_k):
    """The router's choice for every position of `value`, computed as fast_moe computes it."""
    import torch
    v = value.reshape(-1, mlp.router.shape[1])
    p = torch.nn.functional.linear(v.float(), mlp.router).sigmoid()
    return (p + mlp.bias).topk(top_k, dim=-1, sorted=False).indices


def hits(ids, experts):
    """{expert: positions} of one routing decision."""
    import torch
    count = torch.bincount(ids.reshape(-1), minlength=experts)
    return {int(expert): int(number) for expert, number in enumerate(count.tolist()) if number}


def add(table, counts):
    for expert, number in counts.items():
        table[expert] = table.get(expert, 0) + number


def worker_count(args, out):
    """GPU: the routed-token count of every expert of the selected layers."""
    import torch
    import dataset_factory
    import expert_adapters
    import fast_moe
    model, decode, kv, _, _ = b02_worker.parts(args)
    check = b02_worker.guard(args)
    rows, manifest = dataset_factory.load_dataset(args.dataset_version)
    order = schedule.plan(rows)
    fixed = b02_worker.load_selection(args.profile_version)
    total = {str(layer): {} for layer in range(48)}
    whole = {str(layer): {} for layer in schedule.LAYERS}
    response = {str(layer): {} for layer in schedule.LAYERS}
    by_direction = {d: {str(layer): {} for layer in schedule.LAYERS} for d in schedule.DIRECTIONS}
    context, started = {}, time.monotonic()

    def site(layer):
        def experts(mlp, value):
            ids = routed(mlp, value, expert_adapters.TOP_K)
            if ids.shape[0] != context['tokens']:
                raise RuntimeError('the MoE call does not see one position per token')
            count = hits(ids, mlp.router.shape[0])
            mass = expert_adapters.routing_mass(mlp, value)
            if sorted(count) != sorted(mass):
                raise RuntimeError('the counted routing is not the routing of the MoE')
            for expert, weight in mass.items():
                total[str(layer)][expert] = total[str(layer)].get(expert, 0.0) + weight
            if layer in schedule.LAYERS:
                key = str(layer)
                add(whole[key], count)
                add(by_direction[context['direction']][key], count)
                add(response[key], hits(ids[context['start']:], mlp.router.shape[0]))
            return fast_moe.grouped_moe(mlp, value, decode)
        return experts

    tokens = response_tokens = 0
    for index, row in enumerate(order):
        check()
        context.update(direction=row['direction'], start=row['start'], tokens=len(row['ids']))
        tokens += len(row['ids'])
        response_tokens += len(row['ids']) - row['start']
        with torch.no_grad():
            ids = torch.tensor(row['ids'], device='cuda')
            packed = model['model'].emb[ids.reshape(-1)].contiguous()
            x = decode(packed, model['model'].emb_kind).reshape(1, -1, schedule.WIDTH)
            for layer, block in enumerate(model['model'].blocks):
                x = kv.prefill_block(block, x, None, experts=site(layer))[0]
        if index % 32 == 31:
            print('routed tokens: row %d of %d, %.0f s' % (index + 1, len(order), time.monotonic() - started),
                  flush=True)
    if schedule.select_experts(total) != fixed:
        raise RuntimeError('the routing of this pass does not select the experts F4 adapts')
    experts = {}
    for layer in schedule.LAYERS:
        key, everything = str(layer), sum(total[str(layer)].values())
        experts[key] = {}
        for expert in fixed[key]:
            experts[key][str(expert)] = {
                'all_positions': whole[key].get(expert, 0),
                'response_positions': response[key].get(expert, 0),
                'routing_mass': total[key][expert], 'mass_share': total[key][expert] / everything,
                'all_positions_by_direction': {d: by_direction[d][key].get(expert, 0)
                                               for d in schedule.DIRECTIONS}}
    result = {'rows': len(order), 'tokens': tokens, 'response_tokens': response_tokens,
              'selection': fixed, 'experts': experts,
              'rule': 'positions of the planned training rows in their fixed order on which the '
                      'router selects the expert, frozen model without adapter'}
    common.mw.write_new(out / 'routed-tokens.json', result)
    return {'batch': args.batch, 'phase': PHASE, 'source_commit': args.source_commit, 'status': 'COMPLETE',
            'rows': len(order), 'tokens': tokens, 'response_tokens': response_tokens,
            'dataset_sha256': manifest['train_sha256'], 'selection': fixed, 'experts': experts,
            'result_sha256': common.mw.l02_worker.sha256_file(out / 'routed-tokens.json'),
            'seconds': time.monotonic() - started,
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20},
            'scope': SCOPE, 'promotion_eligible': False}


def worker(args):
    return common.worker_shell(args, worker_count, resolve_batch(args))


def forward(args):
    """The worker arguments after the source commit: phase and version first, so the worker
    resolves the batch the controller reserved."""
    return (['--phase', args.phase, '--version', str(args.version)]
            + [item for name in FORWARDED
               for item in ('--' + name.replace('_', '-'), str(getattr(args, name)))]
            + (['--grouped'] if args.grouped else []))


def build_parser():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--phase', choices=sorted(BATCHES), required=True)
        p.add_argument('--version', type=int, default=1)
        p.add_argument('--grouped', action='store_true')
        for field in FORWARDED:
            p.add_argument('--' + field.replace('_', '-'), type=int, default=DEFAULTS[field])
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
