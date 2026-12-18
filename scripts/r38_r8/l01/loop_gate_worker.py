"""R38-R8 L01: the loop gate at W15_16. One no-replay batch per phase.

The round asks for a comparison, at the window of blocks 15 and 16, of a direct correction, one
extra visit to the shared experts and the registered control L5 of equal computation, with a
fixed gate of 0.1 against a trainable gate of bias -2 and a zero output projection. The
training rows are the captured fit rows of A02 (32 per direction, in token-record order; every
update holds one row of each direction, so the loss is the direction-balanced token-mean cross
entropy of the round). The fit probe is the next 16 fit rows per direction; the cal rows are the
diagnostic group. No dev_probe row is read.

Phases, each one batch under the shared lease:
  check   GPU. A fresh module of every arm and gate equals the base bitwise; the base of this
          runtime is the plain path; the RMS of h1 and of the change each arm reads over the
          training rows, which fixes the residual bound; two updates of every module on the
          first batch with the gradient of the adapter and of the gate at each step; the
          residual actually added after them; the seconds per row of each arm; a smoke
          generation of the base and of a fresh module.
  train   GPU, one module (an arm and a gate). 32 updates, checkpoints at 8, 16 and 32, the
          fit probe and the cal rows at every checkpoint.

  loop_gate_worker.py controller|worker --source-commit SHA --phase check --version N [--dataset-version 1]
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
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'a01', HERE.parents[0] / 'a02', HERE.parents[1],
           HERE.parents[1] / 'r38_r7', HERE.parents[1] / 'r38_r7' / 'a01', HERE.parents[1] / 'r38_r7' / 'a03',
           HERE.parents[1] / 'r38_r7' / 'b02', HERE.parents[1] / 'r38_r7' / 'b01', HERE.parents[1] / 'r38_r6_1',
           HERE.parents[1] / 'r38_r6/b01', HERE.parents[1] / 'r38_r5/b01', HERE.parents[1] / 'r38_r4/l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

import b02_schedule  # noqa: E402
import b02_worker  # noqa: E402

common = r8_common.r7
LABEL = 'MT_PRUNING_R38_R8_L01_LOOP_GATE'
SCOPE = 'R38_R8_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY'
BATCHES = {'check': 'r38-r8-l01-check-v%d', 'train': 'r38-r8-l01-train-%s-v%d'}
LEASES = {'check': (45, 2700), 'train': (60, 3600)}
FORWARDED = ('dataset_version', 'check_version')
DEFAULTS = {'dataset_version': 1, 'check_version': 1}
TRAIN_STATUS = 'L01_TRAIN_COMPLETE'
RESIDUAL_ROWS = 16                     # the cal rows the residual is read on: eight per direction
DIRECTIONS = r8_common.DIRECTIONS
ARMS, GATES = ('direct', 'shared', 'L5'), ('fixed', 'trainable')
MODULES = [(arm, gate) for arm in ARMS for gate in GATES]
PUBLISHED_SPLITS_SHA256 = 'db5cc8ba1e982f55a29fddebb263bc8fa99f24aa21685a2185c2a735170750e5'
UPDATES, CHECKPOINTS, WARMUP, SEED = 32, (8, 16, 32), 6, 20261218
LR, WEIGHT_DECAY, CLIP = b02_schedule.LR, b02_schedule.WEIGHT_DECAY, b02_schedule.CLIP
TRAIN_PER_DIRECTION, PROBE_PER_DIRECTION, TIMING_ROWS, SMOKE_TOKENS = 32, 16, 4, 8
CHECK_STATUS = 'L01_CHECK_COMPLETE'
REGISTRATION = {
    'window': 'W15_16: the blocks 15 and 16; h0 is the input of block 15, h1 the output of block 16',
    'arms': {'direct': 'delta = h1 - h0: the change of the ordinary pass; no extra computation',
             'shared': 'delta = s(h1) - h1 with s(x) = x + shared16(n2(x + shared15(n2(x)))): one extra visit '
                       'to the shared expert of each block of the window on the residual state, a loop through '
                       'the shared path only',
             'L5': 'delta = s(h0) - h0: the same two shared visits reading the input of the window; the control '
                   'of equal computation that is not a loop'},
    'form': 'h_out = h1 + gate * b * tanh(Adapter(Norm(delta)) / b); adapter rank 8, output projection zero',
    'gates': {'fixed': '0.1', 'trainable': 'rank 8, bias -2 (0.119 at the start), trained'},
    'bound': 'one quarter of the RMS of h1 over every position of the training rows (the R7 rule)',
    'loss': 'the direction-balanced token-mean cross entropy of the response tokens: one row of each direction '
            'per update, weighted one half each',
    'optimizer': {'name': 'AdamW', 'learning_rate': LR, 'weight_decay': WEIGHT_DECAY, 'gradient_clip': CLIP,
                  'warmup_updates': WARMUP, 'scheduler': 'cosine to zero at update %d' % UPDATES,
                  'updates': UPDATES, 'seed': SEED},
    'rows': 'the captured fit rows of A02 per direction in token-record order: %d to train, the next %d as the '
            'fit probe; the captured cal rows are the diagnostic group; no dev_probe row' % (
                TRAIN_PER_DIRECTION, PROBE_PER_DIRECTION),
    'checkpoints': list(CHECKPOINTS),
    'gradient_check': 'after the first update the adapter has a gradient and the gate none; after the second '
                      'update a trainable gate has a gradient too',
    'selection': 'per module, the checkpoint with the lowest mean cross entropy of the cal rows; a module '
                 'whose cal loss does not fall below its start is not carried on',
    'off_pairing': 'every generation of a module is paired with the same path and the module output set to '
                   'zero; the paired OFF generations run in the reverse row order and must equal the base '
                   'generation of the row token for token',
    'development_gate': 'SCREEN-64 of A03 under R7-GATE-v1, both directions; a module is kept only when it '
                        'passes that gate',
    'hypothesis': 'At W15_16 a gated correction lowers the cross entropy of the response tokens on unseen '
                  'rows of both directions, and the loop through the shared path adds something over the '
                  'direct correction and over the equal-computation control L5',
    'historical_difference': 'R7 L4@32 used the full block as its loop, a gate of bias -4 and my-zh only, and '
                             'repaired nothing; here the loop is the shared path only, the gates are 0.1 fixed '
                             'against a trainable bias of -2, the control L5 is registered, and both directions '
                             'are trained',
    'falsifier': 'no module lowers the cal loss below its start, or L5 does as well as the shared loop: the '
                 'loop adds nothing over extra computation'}


def resolve_batch(args):
    if args.phase == 'train':
        return BATCHES['train'] % (args.module, args.version)
    return BATCHES[args.phase] % args.version


def name_of(arm, gate):
    return '%s-%s' % (arm, gate)


def parse(name):
    arm, _, gate = name.partition('-')
    if (arm, gate) not in MODULES:
        raise ValueError('a module is an arm and a gate: %s' % name)
    return arm, gate


def schedule_rows(captured, group_of, by_key, train=TRAIN_PER_DIRECTION, probe=PROBE_PER_DIRECTION):
    """The training rows, the fit probe and the cal rows from the capture, the dataset and the split."""
    fit = {d: sorted((by_key[meta['row']] for meta in captured
                      if meta['direction'] == d and group_of(meta['row']) == 'fit'),
                     key=lambda row: row['token_record_sha256']) for d in DIRECTIONS}
    if any(len(rows) < train + probe for rows in fit.values()):
        raise RuntimeError('a direction has fewer captured fit rows than the plan needs')
    training = [row for index in range(train) for d in DIRECTIONS for row in [fit[d][index]]]
    probed = [row for d in DIRECTIONS for row in fit[d][train:train + probe]]
    cal = [by_key[meta['row']] for meta in captured if group_of(meta['row']) == 'cal']
    return training, probed, cal


def rows_of(dataset_version):
    import capture
    import dataset_factory
    import splits as split_module
    rows, manifest = dataset_factory.load_dataset(dataset_version)
    meta = capture.positions_meta()
    split = split_module.build(rows, meta)
    if split_module.digest(split) != PUBLISHED_SPLITS_SHA256:
        raise RuntimeError('the split built on this host is not the published one')
    by_key = {row['token_record_sha256']: row for row in rows}
    training, probed, cal = schedule_rows(meta['rows'], lambda key: split['rows'][key]['group'], by_key)
    return training, probed, cal, manifest


def parts(args):
    """The pinned model and the forward of the window: base, states or a correction."""
    import kv_generate
    import loop_adapter
    model = common.mw.stage2_worker.build_model(args.grouped)
    decode, _ = common.mw.model_extras()
    hidden = loop_adapter.make_hidden(model['model'], decode=decode, kv=kv_generate)
    return model, hidden


def build(arm, gate, bound):
    """A fresh module from the registered seed: the same start for every module of a size."""
    import torch
    import loop_adapter
    torch.manual_seed(SEED)
    return loop_adapter.Correction(arm, gate, bound).to('cuda')


def gradient_norms(module):
    """The L2 norm of the gradient of every parameter group."""
    import torch
    norms = {}
    for name, params in module.groups().items():
        squares = [p.grad.detach().float().pow(2).sum() for p in params if p.grad is not None]
        norms[name] = float(torch.sqrt(sum(squares))) if squares else 0.0
    return norms


def update(module, rows, hidden, logits, opt, step, check):
    """One optimizer update: the rows weigh one over their number, so one row of each direction
    gives the direction-balanced token-mean cross entropy."""
    import torch
    from response_ce import response_ce
    import loop_adapter
    opt.zero_grad(set_to_none=True)
    losses = []
    for row in rows:
        check()
        ids = torch.tensor(row['ids'], device='cuda', dtype=torch.long)
        loss = response_ce(hidden(module, ids, True), ids, row['start'], logits, chunk=8, training=True)
        (loss / len(rows)).backward()
        losses.append(float(loss))
    norms = gradient_norms(module)
    norm = float(torch.nn.utils.clip_grad_norm_([p for p in module.parameters() if p.requires_grad], CLIP))
    rate = loop_adapter.learning_rate(step, UPDATES, WARMUP, LR)
    for group in opt.param_groups:
        group['lr'] = rate
    opt.step()
    return {'step': step, 'loss': sum(losses) / len(losses), 'row_losses': losses,
            'gradient_norm_before_clip': norm, 'group_gradients': norms, 'learning_rate': rate}


def state_statistics(hidden, rows, check):
    """The RMS of h1 and of the change each arm reads, over every position of the rows."""
    import torch
    import loop_adapter
    square = {'h1': 0.0, 'direct': 0.0, 'shared': 0.0, 'L5': 0.0}
    count = 0
    for row in rows:
        check()
        ids = torch.tensor(row['ids'], device='cuda')
        states = hidden(loop_adapter.STATES, ids, False)
        h0, h1 = states['h0'].float(), states['h1'].float()
        for name, value in (('h1', h1), ('direct', h1 - h0), ('shared', states['s1'].float() - h1),
                            ('L5', states['s0'].float() - h0)):
            square[name] += float(value.pow(2).sum())
        count += h1.numel()
    rms = {name: (value / count) ** 0.5 for name, value in square.items()}
    return {'rows': len(rows), 'rms': rms, 'change_over_h1': {name: rms[name] / rms['h1'] for name in ARMS}}


def residual_of(module, hidden, rows, check):
    """What the module adds on the response positions: its RMS over the RMS of h1 and the mean gate."""
    import torch
    import loop_adapter
    scales, gates = [], []
    for row in rows:
        check()
        ids = torch.tensor(row['ids'], device='cuda')
        with torch.no_grad():
            states = hidden(loop_adapter.STATES, ids, False)
            s0 = states['s0'] if module.arm == 'L5' else None
            s1 = states['s1'] if module.arm == 'shared' else None
            out = module(states['h1'], states['h0'], s0, s1)
            span = slice(row['start'] - 1, -1)
            state, added = states['h1'].float()[0, span], (out.float() - states['h1'].float())[0, span]
            scales.append(float(added.pow(2).mean().sqrt() / state.pow(2).mean().sqrt()))
            gates.append(float(module.gate_value(state.unsqueeze(0)).mean()))
    return {'residual_rms_over_h1_rms': sum(scales) / len(scales), 'mean_gate_on_response': sum(gates) / len(gates)}


def worker_check(args, out):
    """GPU: the identities, the state statistics, the bound, two updates of every module, the
    seconds per row and a smoke generation."""
    import torch
    import b02_driver as driver
    import loop_adapter
    model, hidden = parts(args)
    check = b02_worker.guard(args)
    logits = model['logits']
    training, probed, cal, manifest = rows_of(args.dataset_version)
    eos = common.mw.b01_worker.EOS
    shortest = min(cal, key=lambda row: row['start'])
    ids = torch.tensor(shortest['ids'][:shortest['start']], device='cuda')
    fresh = {name_of(*key): build(*key, None) for key in MODULES}
    with torch.no_grad():
        base = logits(hidden(None, ids, False)[:, -1:])
        equal = {name: bool(torch.equal(base, logits(hidden(module, ids, False)[:, -1:])))
                 for name, module in fresh.items()}
    plain = b02_worker.same_path(model['hidden'], None, hidden, None, logits, ids)
    if not all(equal.values()) or not plain:
        raise RuntimeError('a fresh module changes the logits, or the base is not the plain path: '
                           'equal %s, plain %s' % (equal, plain))
    del fresh
    torch.cuda.empty_cache()
    started = time.monotonic()
    stats = state_statistics(hidden, training, check)
    bound = stats['rms']['h1'] * loop_adapter.BOUND_SHARE
    statistics_seconds = time.monotonic() - started
    first = training[:2]
    gradients, residuals = {}, {}
    for key in MODULES:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        module = build(*key, bound)
        opt = torch.optim.AdamW(driver.trainable(module), lr=LR, weight_decay=WEIGHT_DECAY)
        began = time.monotonic()
        gradients[name_of(*key)] = [update(module, first, hidden, logits, opt, step, check) for step in (1, 2)]
        residuals[name_of(*key)] = dict(residual_of(module, hidden, first, check),
                                        seconds=time.monotonic() - began,
                                        allocated_peak_mib=torch.cuda.max_memory_allocated() >> 20)
        del module, opt
        print(json.dumps({'module': name_of(*key), 'gradients': [g['group_gradients'] for g in gradients[name_of(*key)]]}),
              flush=True)
    seconds = {}
    timed = training[2:2 + TIMING_ROWS]
    for label, mode in [('base', None)] + [(arm, build(arm, 'fixed', bound)) for arm in ARMS]:
        torch.cuda.synchronize()
        began = time.monotonic()
        for row in timed:
            check()
            with torch.no_grad():
                hidden(mode, torch.tensor(row['ids'], device='cuda'), False)
        torch.cuda.synchronize()
        seconds[label] = (time.monotonic() - began) / len(timed)
        if mode is not None:
            del mode
    smoke = {'base': b02_worker.greedy_full(hidden, logits, dict(shortest, generation_cap=SMOKE_TOKENS), None, eos, check)}
    for arm in ARMS:
        module = build(arm, 'fixed', bound)
        smoke[arm] = b02_worker.greedy_full(hidden, logits, dict(shortest, generation_cap=SMOKE_TOKENS), module, eos, check)
    digests = {name: r8_common.digest(tokens) for name, tokens in smoke.items()}
    if len(set(digests.values())) != 1:
        raise RuntimeError('a fresh module does not generate what the base generates: %s' % digests)
    return {'batch': args.batch, 'phase': 'check', 'source_commit': args.source_commit, 'status': CHECK_STATUS,
            'zero_module_equals_base': equal, 'base_equals_plain_path': plain,
            'state_statistics': stats, 'residual_bound': bound, 'bound_rule': REGISTRATION['bound'],
            'statistics_seconds': statistics_seconds,
            'two_updates': {name: {'steps': gradients[name], **residuals[name]} for name in gradients},
            'seconds_per_row': seconds, 'rows_timed': len(timed),
            'smoke_generation': {'tokens': [len(t) for t in smoke.values()], 'digests': digests,
                                 'rule': 'the base and a fresh module of every arm generate the same tokens'},
            'rows': {'training': [row['token_record_sha256'] for row in training],
                     'fit_probe': [row['token_record_sha256'] for row in probed],
                     'cal': [row['token_record_sha256'] for row in cal]},
            'registration': REGISTRATION,
            'parameters': {'fixed': loop_adapter.parameter_count('direct', 'fixed'),
                           'trainable': loop_adapter.parameter_count('direct', 'trainable')},
            'model_sha256': r8_common.MODEL_SHA256, 'dataset_sha256': manifest['train_sha256'],
            'seconds': time.monotonic() - started, 'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20},
            'scope': SCOPE, 'promotion_eligible': False}


def read_losses(module, hidden, logits, rows, check):
    """The teacher-forced cross entropy of every row under the module, in the order of the rows."""
    import torch
    from response_ce import response_ce
    losses = []
    for row in rows:
        check()
        ids = torch.tensor(row['ids'], device='cuda')
        with torch.no_grad():
            losses.append(float(response_ce(hidden(module, ids, False), ids, row['start'], logits, chunk=8)))
    return losses


def by_direction(losses, rows):
    return {d: sum(v for v, row in zip(losses, rows) if row['direction'] == d)
            / max(1, sum(row['direction'] == d for row in rows)) for d in DIRECTIONS}


def parameter_change(module, initial):
    """The L2 change of every parameter group since the start."""
    import torch
    groups = {}
    for name, parameter in module.named_parameters():
        delta = parameter.detach().float().cpu() - initial[name].detach().float().cpu()
        key = 'gate' if name.startswith('gate') else 'adapter'
        groups[key] = groups.get(key, 0.0) + float(delta.pow(2).sum())
    return {key: value ** 0.5 for key, value in groups.items()}


def worker_train(args, out):
    """GPU: 32 updates of one module, checkpoints at 8, 16 and 32, the fit probe and the cal rows at every checkpoint."""
    import torch
    import b02_driver as driver
    arm, gate = parse(args.module)
    model, hidden = parts(args)
    check = b02_worker.guard(args)
    logits = model['logits']
    training, probed, cal, manifest = rows_of(args.dataset_version)
    source, checked = r8_common.terminal(BATCHES['check'] % args.check_version)
    if checked['status'] != CHECK_STATUS or checked['rows']['training'] != [r['token_record_sha256'] for r in training] \
            or checked['rows']['cal'] != [r['token_record_sha256'] for r in cal]:
        raise RuntimeError('the check batch is not the one of this plan')
    bound = checked['residual_bound']
    del source
    module = build(arm, gate, bound)
    if int(torch.count_nonzero(module.up.weight)) != 0:
        raise RuntimeError('a fresh module does not start at zero output')
    opt = torch.optim.AdamW(driver.trainable(module), lr=LR, weight_decay=WEIGHT_DECAY)
    initial = {name: tensor.detach().clone() for name, tensor in module.state_dict().items()}
    residual_rows = [row for d in DIRECTIONS for row in [r for r in cal if r['direction'] == d][:RESIDUAL_ROWS // 2]]
    meta = {'module': args.module, 'bound': bound, 'dataset_sha256': manifest['train_sha256'],
            'source_commit': args.source_commit}
    started, history, checkpoints, probes = time.monotonic(), [], [], []
    (out / 'run').mkdir(mode=0o700)

    def probe(step):
        fit, seen = read_losses(module, hidden, logits, probed, check), read_losses(module, hidden, logits, cal, check)
        return dict({'step': step, 'fit_probe_loss': sum(fit) / len(fit), 'cal_loss': sum(seen) / len(seen),
                     'cal_loss_by_direction': by_direction(seen, cal), 'fit_row_losses': fit, 'cal_row_losses': seen,
                     'parameter_change': parameter_change(module, initial)},
                    **residual_of(module, hidden, residual_rows, check))

    def keep(step):
        path = out / 'run' / ('%03d.pt' % step)
        sha = driver.save(path, module, opt, step, meta)
        reloaded = build(arm, gate, bound)
        reloaded.load_state_dict(torch.load(path, map_location='cuda', weights_only=True)['adapter'])
        if driver.identity(reloaded) != driver.identity(module):
            raise RuntimeError('the checkpoint of step %d does not reload to the same module' % step)
        del reloaded
        return {'step': step, 'path': path.name, 'sha256': sha, 'identity': driver.identity(module)}

    probes.append(probe(0))
    print(json.dumps({'module': args.module, 'step': 0, 'cal_loss': probes[-1]['cal_loss']}), flush=True)
    for step in range(1, UPDATES + 1):
        record = update(module, training[2 * (step - 1):2 * step], hidden, logits, opt, step, check)
        history.append(record)
        print(json.dumps({'module': args.module, 'step': step, 'loss': round(record['loss'], 5),
                          'gradients': record['group_gradients']}), flush=True)
        if step in CHECKPOINTS:
            checkpoints.append(keep(step))
            probes.append(probe(step))
    if not all(math.isfinite(r['loss']) for r in history):
        raise RuntimeError('a nonfinite loss')
    return {'batch': args.batch, 'phase': 'train', 'module': args.module, 'arm': arm, 'gate': gate,
            'source_commit': args.source_commit, 'status': TRAIN_STATUS, 'check_batch': BATCHES['check'] % args.check_version,
            'bound': bound, 'history': history, 'checkpoints': checkpoints, 'probes': probes,
            'gradient_rule': gradient_rule(history),
            'rows': {'training': [row['token_record_sha256'] for row in training],
                     'fit_probe': [row['token_record_sha256'] for row in probed],
                     'cal': [row['token_record_sha256'] for row in cal],
                     'residual': [row['token_record_sha256'] for row in residual_rows]},
            'registration': REGISTRATION, 'model_sha256': r8_common.MODEL_SHA256,
            'dataset_sha256': manifest['train_sha256'], 'seconds': time.monotonic() - started,
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20},
            'scope': SCOPE, 'promotion_eligible': False}


def gradient_rule(history):
    """Whether the gradients behaved as registered: the adapter from the first update, a trainable
    gate only from the second."""
    first, second = history[0]['group_gradients'], history[1]['group_gradients']
    return {'adapter_at_step_1': first.get('adapter', 0.0) > 0,
            'gate_at_step_1': first.get('gate'), 'gate_at_step_2': second.get('gate'),
            'gate_moves_from_step_2': ('gate' not in first) or (first['gate'] == 0 and second['gate'] > 0)}


def worker(args):
    return common.worker_shell(args, {'check': worker_check, 'train': worker_train}[args.phase], resolve_batch(args))


def forward(args):
    """The worker arguments after the source commit: phase and version first, so the worker
    resolves the batch the controller reserved."""
    return (['--phase', args.phase, '--version', str(args.version)]
            + (['--module', args.module] if getattr(args, 'module', None) else [])
            + [item for field in FORWARDED for item in ('--' + field.replace('_', '-'), str(getattr(args, field)))]
            + (['--grouped'] if args.grouped else []))


def build_parser():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for mode in ('controller', 'worker'):
        p = sub.add_parser(mode)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--phase', choices=sorted(BATCHES), required=True)
        p.add_argument('--version', type=int, default=1)
        for field in FORWARDED:
            p.add_argument('--' + field.replace('_', '-'), type=int, default=DEFAULTS[field])
        p.add_argument('--module', default=None, help='train: the arm and the gate, as direct-fixed')
        p.add_argument('--grouped', action='store_true')
        if mode == 'controller':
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
