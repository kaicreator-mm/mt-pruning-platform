"""R38-R7 L01 run entry: the h1-preserving gated residual loop on W15_16, my-zh only, with
the controls of the specification: the base L0, the bare loop L1, the matched direct adapter
L3 and the residual loop L4.

Phases, each one no-replay batch under the shared lease (the controller stays torch-free):
  check     GPU. A zero module of L3 and L4 equals BASE bitwise on the panel rows, the bare
            loop generates, the residual bound is measured on the planned training rows, and
            the memory of one training update of each arm on the longest row.
  train     GPU, one arm (L3 or L4). 64 updates of two my-zh rows of the B02 plan (128 rows,
            same order), AdamW and schedule of B02, checkpoints at 32 and 64 verified by a
            fresh reload; a fixed fit probe, the size of the added residual and the parameter
            change at every checkpoint; stops at a verified checkpoint when the lease nears
            its end and resumes later.
  generate  GPU. Full-prefix generation (no loop KV cache) of L0, L1, L3 and L4 at 32 and 64
            on the 32 my-zh rows of SCREEN-64, in one lease.

Raw text and token ids stay on the V100; receipts hold hashes, counts and losses.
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
BATCHES = {'check': 'r38-r7-l01-check-v%d', 'train': 'r38-r7-l01-train-%s-v%d',
           'generate': 'r38-r7-l01-generate-v%d'}
LEASES = {'check': (90, 5100), 'train': (175, 10200), 'generate': (175, 10200)}
DIRECTION = 'my-zh'
ROWS_PER_UPDATE = 2
PROBE_ROWS = 16
TRAIN_ARMS = ('L3', 'L4')
GENERATED = ('L0', 'L1', 'L3@32', 'L3@64', 'L4@32', 'L4@64')
FORWARDED = ('dataset_version', 'panel_version', 'check_version', 'resume_version', 'train_version',
             'deadline_minutes')
DEFAULTS = {'dataset_version': 1, 'panel_version': 1, 'check_version': 1, 'resume_version': 0,
            'train_version': 1, 'deadline_minutes': 145}
ZERO_STATUS = 'L01_ZERO_LOOP_EQUALS_BASE'
BOUND_RULE = 'one quarter of the RMS of h1 over every position of the planned training rows'
PROBE_RULE = ('the first unused my-zh rows of the dataset in token-record order; a '
              'training-split fit probe, not a quality measure')


def resolve_batch(args):
    if args.phase == 'train':
        if args.arm not in TRAIN_ARMS:
            raise SystemExit('--arm L3 or L4 is required for the train phase')
        return BATCHES['train'] % (args.arm.lower(), args.version)
    if args.phase == 'generate' and tuple(args.arms) != GENERATED:
        # six arms on the my-zh screen rows fit one lease; another set is another experiment
        raise SystemExit('one generation batch with exactly the arms %s' % ' '.join(GENERATED))
    return BATCHES[args.phase] % args.version


def config(arm, bound):
    if arm not in TRAIN_ARMS:
        raise ValueError('unknown arm: %s' % arm)
    return {'arm': arm, 'kind': 'residual loop' if arm == 'L4' else 'matched direct adapter',
            'loop': ('h_out = h1 + Gate(h1) * Bound(Adapter(Norm(h2 - h1)))' if arm == 'L4'
                     else 'h_out = h1 + Gate(h1) * Bound(Adapter(Norm(h1 - h0)))'),
            'window': 'W15_16', 'adapter_rank': 8, 'gate_rank': 8, 'gate_bias': -4.0,
            'residual_bound': bound, 'residual_bound_rule': BOUND_RULE,
            'trainable_parameters': 2 * schedule.WIDTH * 8 + 2 * schedule.WIDTH * 8 + schedule.WIDTH,
            'direction': DIRECTION, 'initialization': 'down_random_up_zero_gate_small_random',
            'optimizer': {'name': 'AdamW', 'learning_rate': schedule.LR, 'weight_decay': schedule.WEIGHT_DECAY,
                          'gradient_clip': schedule.CLIP, 'rows_per_update': ROWS_PER_UPDATE,
                          'warmup_updates': schedule.WARMUP, 'scheduler': 'cosine', 'updates': schedule.UPDATES,
                          'seed': schedule.SEED},
            'loss': 'response-token cross entropy; every row weighted equally',
            'checkpoints': list(schedule.CHECKPOINTS),
            'generation': 'full-prefix only; no loop KV cache'}


def parse_arm(name):
    """'L4@64' -> ('L4', 64); L0 and L1 carry no checkpoint."""
    arm, _, step = name.partition('@')
    if arm in ('L0', 'L1') and not step:
        return arm, 0
    if arm not in TRAIN_ARMS or not step.isdigit():
        raise ValueError('L0, L1, L3@step or L4@step expected: ' + name)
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


def probe_rows(dataset_version):
    """PROBE_ROWS my-zh rows of the dataset that the training plan does not use, in token-record
    order: a fixed fit probe. Never trained on, never evaluated for quality."""
    import dataset_factory
    rows, manifest = dataset_factory.load_dataset(dataset_version)
    planned = {schedule.row_key(row) for row in schedule.plan(rows)}
    rest = sorted((row for row in rows if row['direction'] == DIRECTION
                   and schedule.row_key(row) not in planned), key=lambda row: row['token_record_sha256'])
    if len(rest) < PROBE_ROWS:
        raise RuntimeError('the dataset holds %d unused my-zh rows, not %d' % (len(rest), PROBE_ROWS))
    return rest[:PROBE_ROWS], manifest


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
    """A fresh module of one arm on `device` from the registered seed, with the measured bound.
    Both arms start from the same weights."""
    import torch
    import l01_adapter
    torch.manual_seed(schedule.SEED)
    return l01_adapter.GatedLoop(bound=selection['bound'], arm=arm).to(device)


def zero_output(loop):
    """True while the correction is exactly zero: the up matrix is zero. (The B02 test looks
    for a site prefix in the parameter names and does not cover this module.)"""
    import torch
    return int(torch.count_nonzero(loop.up.weight)) == 0


def chain(version, arm):
    """Terminal L01 training batches of one arm from `version` on, following PARTIAL resumes."""
    members = []
    for candidate in range(version, version + b02_worker.MAX_CHAIN):
        batch = BATCHES['train'] % (arm.lower(), candidate)
        if not (common.mw.ROOT / batch).with_name(batch + '.chain_receipt.json').is_file():
            break
        source, receipt = b02_worker.terminal(batch)
        if receipt.get('phase') != 'train' or receipt.get('arm') != arm:
            raise RuntimeError('not a training batch of arm %s: %s' % (arm, batch))
        members.append((source, receipt))
        if receipt['status'] == 'COMPLETE':
            break
    return members


def find_checkpoint(version, arm, step):
    for source, receipt in chain(version, arm):
        record = next((c for c in receipt['checkpoints'] if c['step'] == step), None)
        if record is not None:
            path = source / 'run' / record['path']
            if common.mw.l02_worker.sha256_file(path) != record['sha256']:
                raise RuntimeError('checkpoint drift: %s %d' % (arm, step))
            return path, receipt
    raise RuntimeError('no verified %s checkpoint at step %d from v%d' % (arm, step, version))


def bound_of(version):
    """The residual bound from the terminal check batch."""
    receipt = b02_worker.terminal(BATCHES['check'] % version)[1]
    if receipt['status'] != ZERO_STATUS:
        raise RuntimeError('the loop has not passed its zero check')
    return receipt['residual_bound']


def state_statistics(hidden, rows, check, device='cuda'):
    """The RMS of h1 and of the loop's change h2 - h1 over every position of `rows`."""
    import torch
    import l01_adapter
    square_h1 = square_change = 0.0
    positions = 0
    for row in rows:
        check()
        ids = torch.tensor(row['ids'], device=device)
        h0, h1, h2 = hidden(l01_adapter.STATES, ids, False)
        h1, change = h1.float(), h2.float() - h1.float()
        square_h1 += float(h1.pow(2).sum())
        square_change += float(change.pow(2).sum())
        positions += h1.numel()
    return (square_h1 / positions) ** 0.5, (square_change / positions) ** 0.5


def probe(loop, hidden, logits, rows, check, device='cuda'):
    """The fixed fit probe of one module state: the mean response cross entropy per row, the
    RMS of the residual the module adds relative to the RMS of h1 on the response positions,
    and the mean gate there."""
    import torch
    from response_ce import response_ce
    captured = []

    def capture(module, inputs, output):
        captured.append((inputs[0], output))

    handle = loop.register_forward_hook(capture)
    losses, scales, gates = [], [], []
    try:
        for row in rows:
            check()
            ids = torch.tensor(row['ids'], device=device)
            captured.clear()
            with torch.no_grad():
                losses.append(float(response_ce(hidden(loop, ids, False), ids, row['start'], logits, chunk=8)))
            h1, out = captured[0]
            span = slice(row['start'] - 1, -1)
            state, added = h1.float()[0, span], (out.float() - h1.float())[0, span]
            scales.append(float(added.pow(2).mean().sqrt() / state.pow(2).mean().sqrt()))
            gates.append(float(loop.gate(state.unsqueeze(0)).mean()))
    finally:
        handle.remove()
    return {'loss': sum(losses) / len(losses), 'row_losses': losses,
            'residual_rms_over_h1_rms': sum(scales) / len(scales),
            'mean_gate_on_response': sum(gates) / len(gates)}


def parameter_change(loop, initial):
    """L2 change of every parameter group since the start. Both states are read on the CPU: a
    fresh run keeps its initial state on the device, a resumed run loads it from disk."""
    groups = {}
    for name, p in loop.named_parameters():
        group = name.split('.')[0]
        delta = p.detach().float().cpu() - initial[name].detach().float().cpu()
        groups[group] = groups.get(group, 0.0) + float(delta.pow(2).sum())
    return {group: value ** 0.5 for group, value in groups.items()}


def worker_check(args, out):
    """GPU: a zero module of L3 and L4 equals BASE bitwise, the bare loop generates, the
    residual bound is measured on the planned training rows, and one update of each arm fits."""
    import torch
    import b02_driver as driver
    import kv_generate
    import l01_adapter
    model, hidden = parts(args)
    check = b02_worker.guard(args)
    zeros = {arm: build(arm, {'bound': None}, 'cuda') for arm in TRAIN_ARMS}
    for arm, loop in zeros.items():
        if not zero_output(loop) or sum(p.numel() for p in driver.trainable(loop)) != config(arm, None)[
                'trainable_parameters']:
            raise RuntimeError('a fresh %s does not start at zero output with the registered size' % arm)
    rows, preflight = screen_rows(args.panel_version)
    probes = sorted(rows, key=lambda r: (r['start'], r['group']))
    equal = {arm: [] for arm in TRAIN_ARMS}
    plain = []
    for row in (probes[0], probes[-1]):
        ids = torch.tensor(row['ids'][:row['start']], device='cuda')
        with torch.no_grad():
            base = model['logits'](hidden(None, ids, False)[:, -1:])
            for arm, loop in zeros.items():
                equal[arm].append(bool(torch.equal(base, model['logits'](hidden(loop, ids, False)[:, -1:]))))
            # a gate: the base of the loop runtime is the plain path, every position bitwise
            plain.append(b02_worker.same_path(model['hidden'], None, hidden, None, model['logits'], ids))
    if not all(all(values) for values in equal.values()):
        raise RuntimeError('a zero module changes the logits: %s' % equal)
    if not all(plain):
        raise RuntimeError('the base of the loop runtime is not the plain path: %s' % plain)
    batches, _ = loop_rows(args.dataset_version)
    planned = [row for batch in batches for row in batch]
    rms_h1, rms_change = state_statistics(hidden, planned, check)
    bound = l01_adapter.BOUND_SHARE * rms_h1
    smoke, plain_smoke = {}, {}
    for name, mode in (('L0', None), ('L1', l01_adapter.BARE)):
        new = b02_worker.greedy_full(hidden, model['logits'], dict(probes[0], generation_cap=b02_worker.CHECK_TOKENS),
                                     mode, common.mw.b01_worker.EOS, check)
        smoke[name] = {'tokens': len(new), 'generated_ids_sha256': kv_generate.digest_ids(new)}
    new = b02_worker.greedy_full(model['hidden'], model['logits'],
                                 dict(probes[0], generation_cap=b02_worker.CHECK_TOKENS), None,
                                 common.mw.b01_worker.EOS, check)
    plain_smoke = {'tokens': len(new), 'generated_ids_sha256': kv_generate.digest_ids(new)}
    if smoke['L0']['generated_ids_sha256'] != plain_smoke['generated_ids_sha256']:
        raise RuntimeError('L0 does not generate what the plain path generates on the check row')
    longest = max(planned, key=lambda r: len(r['ids']))
    memory = {}
    for arm in TRAIN_ARMS:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        loop = build(arm, {'bound': bound}, 'cuda')
        started = time.monotonic()
        record = driver.update(loop, [longest], hidden, model['logits'], driver.optimizer(loop), 1, check)
        memory[arm] = {'tokens': len(longest['ids']), 'loss': record['loss'],
                       'gradient_norm_before_clip': record['gradient_norm_before_clip'],
                       'seconds': time.monotonic() - started,
                       'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                       'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20}
        del record, loop                         # the probed modules are scratch
    return {'batch': args.batch, 'phase': 'check', 'source_commit': args.source_commit, 'status': ZERO_STATUS,
            'zero_loop_equals_base': equal, 'base_equals_plain_path': plain,
            'mean_gate_at_start': float(torch.sigmoid(zeros['L4'].gate_up.bias).mean()),
            'smoke_generation': smoke, 'plain_path_smoke_generation': plain_smoke,
            'state_statistics': {'rows': len(planned), 'rms_h1': rms_h1, 'rms_h2_minus_h1': rms_change,
                                 'rule': 'RMS over every position and coordinate of h1 and of h2 - h1 '
                                         'on the planned training rows'},
            'residual_bound': bound, 'residual_bound_rule': BOUND_RULE,
            'one_row_probe': memory, 'config': {arm: config(arm, bound) for arm in TRAIN_ARMS},
            'panel_sha256': preflight['panel_sha256'], 'promotion_eligible': False}


def worker_train(args, out):
    """GPU: 64 updates of two my-zh rows for one arm, verified checkpoints at 32 and 64, the
    fit probe at every checkpoint."""
    import torch
    import b02_driver as driver
    arm = args.arm
    check = b02_worker.guard(args)
    batches, manifest = loop_rows(args.dataset_version)
    fit, _ = probe_rows(args.dataset_version)
    bound = bound_of(args.check_version)
    model, hidden = parts(args)
    spec = dict(config(arm, bound), probe={'rows': len(fit), 'rule': PROBE_RULE,
                                           'token_records_sha256': [row['token_record_sha256'] for row in fit]})
    config_sha = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    meta = {'arm': arm, 'config_sha256': config_sha, 'dataset_sha256': manifest['train_sha256'],
            'source_commit': args.source_commit}
    selected = {'bound': bound}
    started, history, checkpoints, probes = time.monotonic(), [], [], []
    (out / 'run').mkdir(mode=0o700)
    if args.resume_version:
        previous = chain(args.resume_version, arm)[-1][1]
        if previous['status'] != 'PARTIAL_RESUMABLE':
            raise RuntimeError('the training chain is not waiting for a resume')
        path, _ = find_checkpoint(args.resume_version, arm, previous['last_step'])
        loop, opt, info, _ = driver.verified_reload(path, arm, selected, 'cuda', previous['last_step'], builder=build)
        if (previous['config_sha256'] != config_sha or previous['dataset_sha256'] != manifest['train_sha256']
                or previous['residual_bound'] != bound):
            raise RuntimeError('the resumed run has another configuration, dataset or bound')
        initial = torch.load(chain(args.resume_version, arm)[0][0] / 'run' / 'initial.pt', map_location='cpu',
                             weights_only=True)
        first, resumed = previous['last_step'], {'batch': previous['batch'], 'step': previous['last_step'],
                                                 'identity': info['identity']}
    else:
        loop = build(arm, selected, 'cuda')
        if not zero_output(loop):
            raise RuntimeError('a fresh module does not start at zero output')
        opt, first, resumed = driver.optimizer(loop), 0, None
        initial = {name: tensor.detach().clone() for name, tensor in loop.state_dict().items()}
        with (out / 'run' / 'initial.pt').open('xb') as handle:
            torch.save(initial, handle)
    probes.append(dict(probe(loop, hidden, model['logits'], fit, check), step=first,
                       parameter_change=parameter_change(loop, initial)))
    deadline = args.deadline_minutes * 60
    step = first
    for step in range(first + 1, schedule.UPDATES + 1):
        record = driver.update(loop, batches[step - 1], hidden, model['logits'], opt, step, check)
        record.pop('site_gradient_norms'), record.pop('sites_received')
        history.append(record)
        print(json.dumps({'arm': arm, 'step': step, 'loss': record['loss'],
                          'grad_norm': record['gradient_norm_before_clip']}), flush=True)
        partial = (time.monotonic() - started > deadline and step % 8 == 0
                   and step < schedule.UPDATES)
        if step in schedule.CHECKPOINTS or partial:
            path = out / 'run' / ('%03d.pt' % step)
            sha = driver.save(path, loop, opt, step, meta)
            _, _, info, _ = driver.verified_reload(path, arm, selected, 'cuda', step, builder=build)
            checkpoints.append({'step': step, 'path': path.name, 'sha256': sha, 'identity': info['identity'],
                                'reload_verified': True, 'partial': partial})
            probes.append(dict(probe(loop, hidden, model['logits'], fit, check), step=step,
                               parameter_change=parameter_change(loop, initial)))
        if partial:
            break
    if not all(math.isfinite(r['loss']) for r in history):
        raise RuntimeError('a nonfinite loss')
    moved = sum(float(p.detach().abs().sum()) for name, p in loop.named_parameters() if name in ('up.weight',))
    if moved == 0.0:
        raise RuntimeError('the module never left zero output')
    return {'batch': args.batch, 'phase': 'train', 'arm': arm, 'source_commit': args.source_commit,
            'status': 'COMPLETE' if step == schedule.UPDATES else 'PARTIAL_RESUMABLE', 'last_step': step,
            'resumed_from': resumed, 'config': spec, 'config_sha256': config_sha, 'residual_bound': bound,
            'dataset_sha256': manifest['train_sha256'], 'model_sha256': common.mw.l02_worker.MODEL_SHA256,
            'trainable_parameters': sum(p.numel() for p in driver.trainable(loop)),
            'optimizer_updates': len(history), 'rows_consumed': len(history) * ROWS_PER_UPDATE,
            'supervised_tokens': {DIRECTION: sum(r['supervised_tokens'].get(DIRECTION, 0) for r in history)},
            'first_loss': history[0]['loss'], 'last_loss': history[-1]['loss'],
            'loss_history': [r['loss'] for r in history],
            'gradient_norms': [r['gradient_norm_before_clip'] for r in history],
            'mean_gate_bias': float(loop.gate_up.bias.mean()), 'up_weight_abs_sum': moved,
            'checkpoints': checkpoints, 'probe': probes, 'seconds': time.monotonic() - started,
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                       'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
            'scope': SCOPE, 'promotion_eligible': False}


def worker_generate(args, out):
    """GPU: full-prefix generation of L0, the bare loop L1, and L3 and L4 at 32 and 64 on the
    32 my-zh screen rows."""
    import torch
    import baseline_worker
    import b02_driver as driver
    import kv_generate
    import l01_adapter
    model, hidden = parts(args)
    check = b02_worker.guard(args)
    rows, preflight = screen_rows(args.panel_version)
    score = baseline_worker.score_factory()
    eos = common.mw.b01_worker.EOS
    bound = bound_of(args.check_version)
    summaries = {}
    for name in args.arms:
        arm, step = parse_arm(name)
        target = out / name
        target.mkdir(mode=0o700)
        if arm == 'L0':
            mode, identity, decoder = None, 'base_full_prefix', 'full_prefix'
        elif arm == 'L1':
            mode, identity, decoder = l01_adapter.BARE, 'bare_loop_full_prefix', 'full_prefix_bare_loop'
        else:
            path, _ = find_checkpoint(args.train_version, arm, step)
            mode, _, info, _ = driver.verified_reload(path, arm, {'bound': bound}, 'cuda', step, builder=build)
            mode, identity, decoder = mode.requires_grad_(False).eval(), info['identity'], 'full_prefix_loop'
        records, started = [], time.monotonic()
        for index, row in enumerate(rows):
            check()
            new = b02_worker.greedy_full(hidden, model['logits'], row, mode, eos, check)
            record = score(row, new)
            record.update({'arm': name, 'index': index, 'panel': row['panel'], 'direction': row['direction'],
                           'group': row['group'], 'token_record_sha256': row['token_record_sha256'],
                           'generated_ids': new, 'generated_tokens': len(new),
                           'generated_ids_sha256': kv_generate.digest_ids(new),
                           'eos': new[-1] == eos, 'capped': len(new) == row['generation_cap'] and new[-1] != eos,
                           'decoder': decoder})
            records.append(record)
            common.mw.write_new(target / ('gen-%02d.result.json' % index), record)
        summaries[name] = dict(baseline_worker.summarize(records, rows), identity=identity,
                               seconds=time.monotonic() - started)
    return {'batch': args.batch, 'phase': 'generate', 'source_commit': args.source_commit,
            'panel_sha256': preflight['panel_sha256'], 'rows': len(rows), 'arms': summaries,
            'residual_bound': bound, 'promotion_eligible': False}


def worker(args):
    run = {'check': worker_check, 'train': worker_train, 'generate': worker_generate}[args.phase]
    return common.worker_shell(args, run, resolve_batch(args))


def forward(args):
    """The worker arguments after the source commit: phase and version first, so the worker
    resolves the batch the controller reserved."""
    extra = (['--grouped'] if args.grouped else [])
    if getattr(args, 'arm', None):
        extra += ['--arm', args.arm]
    if getattr(args, 'arms', None):
        extra += ['--arms'] + list(args.arms)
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
        p.add_argument('--arm', choices=TRAIN_ARMS)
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
