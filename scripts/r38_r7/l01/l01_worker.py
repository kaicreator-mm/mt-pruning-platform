"""R38-R7 L01 run entry: the h1-preserving gated residual loop on W15_16, my-zh only.

Phases, each one no-replay batch under the shared lease (the controller stays torch-free):
  check     GPU. Zero loop equals BASE bitwise on the panel rows, the gate starts nearly
            closed, and the memory of one training update on the longest row.
  train     GPU. 64 updates of two my-zh rows of the B02 plan (128 rows, same order), AdamW
            and schedule of B02, checkpoints at 32 and 64 verified by a fresh reload; stops
            at a verified checkpoint when the lease nears its end and resumes later.
  generate  GPU. Full-prefix generation (no loop KV cache) of L0 (base), L1@32 and L1@64 on
            the 32 my-zh rows of SCREEN-64.
"""
import argparse
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parent / 'a01', HERE.parent / 'a03', HERE.parent / 'b02',
           HERE.parents[1] / 'r38_r6_1'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import b02_schedule as schedule
import b02_worker
import common

LABEL = 'MT_PRUNING_R38_R7_L01_GATED_LOOP'
SCOPE = 'R38_R7_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY'
BATCHES = {'check': 'r38-r7-l01-check-v%d', 'train': 'r38-r7-l01-train-v%d',
           'generate': 'r38-r7-l01-generate-v%d'}
LEASES = {'check': (90, 5100), 'train': (175, 10200), 'generate': (175, 10200)}
DIRECTION = 'my-zh'
ROWS_PER_UPDATE = 2
FORWARDED = ('dataset_version', 'panel_version', 'resume_version', 'train_version', 'deadline_minutes')
DEFAULTS = {'dataset_version': 1, 'panel_version': 1, 'resume_version': 0, 'train_version': 1,
            'deadline_minutes': 145}
ARMS = ('L0', 'L1@32', 'L1@64')


def resolve_batch(args):
    return BATCHES[args.phase] % args.version


def config():
    return {'loop': 'h_out = h1 + Gate(h1) * Adapter(Norm(h2 - h1))', 'window': 'W15_16',
            'adapter_rank': 32, 'gate_rank': 8, 'gate_bias': -4.0,
            'trainable_parameters': 2 * schedule.WIDTH * 32 + 2 * schedule.WIDTH * 8 + schedule.WIDTH,
            'direction': DIRECTION, 'initialization': 'down_random_up_zero_gate_small_random',
            'optimizer': {'name': 'AdamW', 'learning_rate': schedule.LR, 'weight_decay': schedule.WEIGHT_DECAY,
                          'gradient_clip': schedule.CLIP, 'rows_per_update': ROWS_PER_UPDATE,
                          'warmup_updates': schedule.WARMUP, 'scheduler': 'cosine', 'updates': schedule.UPDATES,
                          'seed': schedule.SEED},
            'loss': 'response-token cross entropy; every row weighted equally',
            'checkpoints': list(schedule.CHECKPOINTS),
            'generation': 'full-prefix only; no loop KV cache'}


def parse_arm(name):
    """'L1@64' -> ('L1', 64); the control is 'L0'."""
    arm, _, step = name.partition('@')
    if arm == 'L0':
        return 'L0', 0
    if arm != 'L1' or not step.isdigit():
        raise ValueError('L0 or L1@step expected: ' + name)
    return arm, int(step)


def batches_of(order):
    """The my-zh rows of a B02 plan in its order, in batches of two (the L01 schedule)."""
    chosen = [row for row in order if row['direction'] == DIRECTION]
    if len(chosen) != schedule.UPDATES * ROWS_PER_UPDATE:
        raise RuntimeError('the plan does not hold %d my-zh rows' % (schedule.UPDATES * ROWS_PER_UPDATE))
    return [chosen[i:i + ROWS_PER_UPDATE] for i in range(0, len(chosen), ROWS_PER_UPDATE)]


def loop_rows(dataset_version):
    import dataset_factory
    rows, manifest = dataset_factory.load_dataset(dataset_version)
    return batches_of(schedule.plan(rows)), manifest


def screen_rows(panel_version):
    import panels
    panel, preflight = panels.load_panels(panel_version)
    rows = [row for row in panel['rows'] if row['screen'] and row['direction'] == DIRECTION]
    if len(rows) != 32:
        raise RuntimeError('SCREEN-64 holds 32 my-zh rows, not %d' % len(rows))
    return rows, preflight


def parts(args):
    import kv_generate
    import l01_adapter
    model = common.mw.stage2_worker.build_model(args.grouped)
    decode, _ = common.mw.model_extras()
    hidden = l01_adapter.make_loop_hidden(model['model'], decode=decode, kv=kv_generate)
    return model, hidden


def build(arm, selection, device):
    import torch
    import l01_adapter
    torch.manual_seed(schedule.SEED)
    return l01_adapter.GatedLoop().to(device)


def chain(version):
    """Terminal L01 training batches from `version` on, following PARTIAL resumes."""
    members = []
    for candidate in range(version, version + b02_worker.MAX_CHAIN):
        batch = BATCHES['train'] % candidate
        if not (common.mw.ROOT / batch).with_name(batch + '.chain_receipt.json').is_file():
            break
        source, receipt = b02_worker.terminal(batch)
        members.append((source, receipt))
        if receipt['status'] == 'COMPLETE':
            break
    return members


def find_checkpoint(version, step):
    for source, receipt in chain(version):
        record = next((c for c in receipt['checkpoints'] if c['step'] == step), None)
        if record is not None:
            path = source / 'run' / record['path']
            if common.mw.l02_worker.sha256_file(path) != record['sha256']:
                raise RuntimeError('checkpoint drift: L1 %d' % step)
            return path, receipt
    raise RuntimeError('no verified L01 checkpoint at step %d from v%d' % (step, version))


def worker_check(args, out):
    """GPU: zero loop equals BASE, the gate is nearly closed, one update fits."""
    import torch
    import b02_driver as driver
    model, hidden = parts(args)
    check = b02_worker.guard(args)
    loop = build('L1', {}, 'cuda')
    if not driver.zero_output(loop) or sum(p.numel() for p in driver.trainable(loop)) != config()['trainable_parameters']:
        raise RuntimeError('a fresh loop does not start at zero output with the registered size')
    rows, preflight = screen_rows(args.panel_version)
    probes = sorted(rows, key=lambda r: (r['start'], r['group']))
    equal = []
    for row in (probes[0], probes[-1]):
        ids = torch.tensor(row['ids'][:row['start']], device='cuda')
        with torch.no_grad():
            base = model['logits'](hidden(None, ids, False)[:, -1:])
            zero = model['logits'](hidden(loop, ids, False)[:, -1:])
        equal.append(bool(torch.equal(base, zero)))
    if not all(equal):
        raise RuntimeError('a zero loop changes the logits: %s' % equal)
    # With small random gate weights the gate at start is sigmoid(bias) up to a small term.
    gates = [float(torch.sigmoid(loop.gate_up.bias).mean())]
    batches, _ = loop_rows(args.dataset_version)
    longest = max((row for batch in batches for row in batch), key=lambda r: len(r['ids']))
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    record = driver.update(loop, [longest], hidden, model['logits'], driver.optimizer(loop), 1, check)
    return {'batch': args.batch, 'phase': 'check', 'source_commit': args.source_commit,
            'status': 'L01_ZERO_LOOP_EQUALS_BASE', 'zero_loop_equals_base': equal,
            'mean_gate_at_start': gates, 'panel_sha256': preflight['panel_sha256'],
            'one_row_probe': {'tokens': len(longest['ids']), 'loss': record['loss'],
                              'seconds': time.monotonic() - started,
                              'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                              'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
            'config': config(), 'promotion_eligible': False}


def worker_train(args, out):
    """GPU: 64 updates of two my-zh rows, verified checkpoints at 32 and 64."""
    import torch
    import b02_driver as driver
    check = b02_worker.guard(args)
    batches, manifest = loop_rows(args.dataset_version)
    check_receipt = b02_worker.terminal(BATCHES['check'] % 1)[1]
    if check_receipt['status'] != 'L01_ZERO_LOOP_EQUALS_BASE':
        raise RuntimeError('the loop has not passed its zero check')
    model, hidden = parts(args)
    spec = config()
    config_sha = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    meta = {'arm': 'L1', 'config_sha256': config_sha, 'dataset_sha256': manifest['train_sha256'],
            'source_commit': args.source_commit}
    started, history, checkpoints = time.monotonic(), [], []
    if args.resume_version:
        previous = chain(args.resume_version)[-1][1]
        if previous['status'] != 'PARTIAL_RESUMABLE':
            raise RuntimeError('the training chain is not waiting for a resume')
        path, _ = find_checkpoint(args.resume_version, previous['last_step'])
        loop, opt, info, _ = driver.verified_reload(path, 'L1', {}, 'cuda', previous['last_step'], builder=build)
        if previous['config_sha256'] != config_sha or previous['dataset_sha256'] != manifest['train_sha256']:
            raise RuntimeError('the resumed run has another configuration or dataset')
        first, resumed = previous['last_step'], {'batch': previous['batch'], 'step': previous['last_step'],
                                                 'identity': info['identity']}
    else:
        loop = build('L1', {}, 'cuda')
        if not driver.zero_output(loop):
            raise RuntimeError('a fresh loop does not start at zero output')
        opt, first, resumed = driver.optimizer(loop), 0, None
    (out / 'run').mkdir(mode=0o700)
    deadline = args.deadline_minutes * 60
    step = first
    for step in range(first + 1, schedule.UPDATES + 1):
        record = driver.update(loop, batches[step - 1], hidden, model['logits'], opt, step, check)
        record.pop('site_gradient_norms'), record.pop('sites_received')
        history.append(record)
        print(json.dumps({'arm': 'L1', 'step': step, 'loss': record['loss'],
                          'grad_norm': record['gradient_norm_before_clip']}), flush=True)
        partial = (time.monotonic() - started > deadline and step % 8 == 0
                   and step < schedule.UPDATES)
        if step in schedule.CHECKPOINTS or partial:
            path = out / 'run' / ('%03d.pt' % step)
            sha = driver.save(path, loop, opt, step, meta)
            _, _, info, _ = driver.verified_reload(path, 'L1', {}, 'cuda', step, builder=build)
            checkpoints.append({'step': step, 'path': path.name, 'sha256': sha, 'identity': info['identity'],
                                'reload_verified': True, 'partial': partial})
        if partial:
            break
    if not all(math.isfinite(r['loss']) for r in history):
        raise RuntimeError('a nonfinite loss')
    moved = sum(float(p.detach().abs().sum()) for name, p in loop.named_parameters() if '.up.' in name)
    if moved == 0.0:
        raise RuntimeError('the loop never left zero output')
    with torch.no_grad():
        gate_bias = float(loop.gate_up.bias.mean())
    return {'batch': args.batch, 'phase': 'train', 'arm': 'L1', 'source_commit': args.source_commit,
            'status': 'COMPLETE' if step == schedule.UPDATES else 'PARTIAL_RESUMABLE', 'last_step': step,
            'resumed_from': resumed, 'config': spec, 'config_sha256': config_sha,
            'dataset_sha256': manifest['train_sha256'], 'model_sha256': common.mw.l02_worker.MODEL_SHA256,
            'trainable_parameters': sum(p.numel() for p in driver.trainable(loop)),
            'optimizer_updates': len(history), 'rows_consumed': len(history) * ROWS_PER_UPDATE,
            'supervised_tokens': {DIRECTION: sum(r['supervised_tokens'].get(DIRECTION, 0) for r in history)},
            'first_loss': history[0]['loss'], 'last_loss': history[-1]['loss'],
            'loss_history': [r['loss'] for r in history],
            'gradient_norms': [r['gradient_norm_before_clip'] for r in history],
            'mean_gate_bias': gate_bias, 'up_weight_abs_sum': moved, 'checkpoints': checkpoints,
            'seconds': time.monotonic() - started,
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                       'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
            'scope': SCOPE, 'promotion_eligible': False}


def worker_generate(args, out):
    """GPU: full-prefix generation of L0, L1@32 and L1@64 on the 32 my-zh screen rows."""
    import torch
    import baseline_worker
    import b02_driver as driver
    import kv_generate
    model, hidden = parts(args)
    check = b02_worker.guard(args)
    rows, preflight = screen_rows(args.panel_version)
    score = baseline_worker.score_factory()
    eos = common.mw.b01_worker.EOS
    summaries = {}
    for name in args.arms:
        arm, step = parse_arm(name)
        target = out / name
        target.mkdir(mode=0o700)
        if arm == 'L0':
            loop, identity = None, 'base_full_prefix'
        else:
            path, receipt = find_checkpoint(args.train_version, step)
            loop, _, info, _ = driver.verified_reload(path, 'L1', {}, 'cuda', step, builder=build)
            loop, identity = loop.requires_grad_(False).eval(), info['identity']
        records, started = [], time.monotonic()
        for index, row in enumerate(rows):
            check()
            new = b02_worker.greedy_full(hidden, model['logits'], row, loop, eos, check)
            record = score(row, new)
            record.update({'arm': name, 'index': index, 'panel': row['panel'], 'direction': row['direction'],
                           'group': row['group'], 'token_record_sha256': row['token_record_sha256'],
                           'generated_ids': new, 'generated_tokens': len(new),
                           'generated_ids_sha256': kv_generate.digest_ids(new),
                           'eos': new[-1] == eos, 'capped': len(new) == row['generation_cap'] and new[-1] != eos,
                           'decoder': 'full_prefix_loop' if loop is not None else 'full_prefix'})
            records.append(record)
            common.mw.write_new(target / ('gen-%02d.result.json' % index), record)
        summaries[name] = dict(baseline_worker.summarize(records, rows), identity=identity,
                               seconds=time.monotonic() - started)
    return {'batch': args.batch, 'phase': 'generate', 'source_commit': args.source_commit,
            'panel_sha256': preflight['panel_sha256'], 'rows': len(rows), 'arms': summaries,
            'promotion_eligible': False}


def worker(args):
    run = {'check': worker_check, 'train': worker_train, 'generate': worker_generate}[args.phase]
    return common.worker_shell(args, run, resolve_batch(args))


def forward(args):
    """The worker arguments after the source commit: phase and version first, so the worker
    resolves the batch the controller reserved."""
    extra = (['--grouped'] if args.grouped else []) + ((['--arms'] + list(args.arms)) if args.arms else [])
    return (['--phase', args.phase, '--version', str(args.version)]
            + [item for name in FORWARDED
               for item in ('--' + name.replace('_', '-'), str(getattr(args, name)))] + extra)


def build_parser():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--phase', choices=sorted(BATCHES), required=True)
        p.add_argument('--version', type=int, default=1)
        for field in FORWARDED:
            p.add_argument('--' + field.replace('_', '-'), type=int, default=DEFAULTS[field])
        p.add_argument('--grouped', action='store_true')
        p.add_argument('--arms', nargs='+', default=[])
        if name == 'controller':
            p.add_argument('--max-minutes', type=int)
            p.add_argument('--timeout-s', type=int)
    return parser


def main():
    args = build_parser().parse_args()
    args.batch = resolve_batch(args)
    if args.mode == 'controller':
        args.max_minutes = args.max_minutes or LEASES[args.phase][0]
        args.timeout_s = args.timeout_s or LEASES[args.phase][1]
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
