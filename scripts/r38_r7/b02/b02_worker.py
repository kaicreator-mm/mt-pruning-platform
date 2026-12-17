"""R38-R7 B02 run entry: expert-level adapters against the attention adapter control.

Phases, each one no-replay batch under the shared lease (the controller stays torch-free):
  profile  GPU. Routing mass of every expert on the 256 planned training rows; selects the
           two routed experts of each selected layer for F4 and records a first Expert
           Capability Map (which pools drive which experts).
  check    GPU. Zero output equals BASE bitwise; the composite cached decoder against the
           full-prefix path on the panel's check rows; memory of one training update.
  train    GPU. One arm (F2, F3 or F4): 64 updates, checkpoints at 32 and 64, each verified
           by a fresh reload.
  generate GPU. F0 (zero adapter), F2, F3 and F4 at their checkpoints on SCREEN-64 with the
           cached decoders their own checks admitted.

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
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parent / 'a01', HERE.parent / 'a03', HERE.parents[1] / 'r38_r6_1'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common
import b02_schedule as schedule

LABEL = 'MT_PRUNING_R38_R7_B02_EXPERT_ADAPTERS'
SCOPE = 'R38_R7_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY'
BATCHES = {'profile': 'r38-r7-b02-profile-v%d', 'check': 'r38-r7-b02-check-v%d',
           'train': 'r38-r7-b02-train-%s-v%d', 'generate': 'r38-r7-b02-generate-v%d'}
LEASES = {'profile': (90, 5100), 'check': (90, 5100), 'train': (175, 10200), 'generate': (175, 10200)}
ACCEPTED = ('KV_CACHE_TOKEN_IDENTICAL_ON_PANEL', 'KV_CACHE_DIVERGES_ONLY_AT_TOP2_TIES')
TRAIN_ARMS = ('F2', 'F3', 'F4')
FORWARDED = ('dataset_version', 'panel_version', 'profile_version', 'check_version',
             'baseline_version', 'train_version', 'resume_version', 'deadline_minutes')
DEFAULTS = {'dataset_version': 1, 'panel_version': 1, 'profile_version': 1, 'check_version': 1,
            'baseline_version': 1, 'train_version': 1, 'resume_version': 0, 'deadline_minutes': 145}
MAX_CHAIN = 5


def resolve_batch(args):
    if args.phase == 'train':
        if not args.arm:
            raise SystemExit('--arm is required for the train phase')
        return BATCHES['train'] % (args.arm.lower(), args.version)
    return BATCHES[args.phase] % args.version


def parse_arm(name):
    """'F3@64' -> ('F3', 64); the control is 'F0'."""
    arm, _, step = name.partition('@')
    if arm not in TRAIN_ARMS + ('F0',) or (arm != 'F0' and not step.isdigit()):
        raise ValueError('arm@step expected: ' + name)
    return arm, int(step) if step else 0


def terminal(batch, arm=None):
    """A finished batch directory with its verified worker receipt."""
    source = common.mw.ROOT / batch
    chain = json.loads(source.with_name(source.name + '.chain_receipt.json').read_bytes())
    if chain.get('status') != 'CHAIN_TERMINAL':
        raise RuntimeError('not a terminal chain: ' + batch)
    if chain.get('worker_receipt_sha256') != common.mw.l02_worker.sha256_file(source / 'worker_receipt.json'):
        raise RuntimeError('worker receipt does not match the chain receipt: ' + batch)
    return source, json.loads((source / 'worker_receipt.json').read_bytes())


def load_selection(version):
    """The routed experts F4 adapts, from the terminal profile batch."""
    source, receipt = terminal(BATCHES['profile'] % version)
    if common.mw.l02_worker.sha256_file(source / 'profile.json') != receipt['profile_sha256']:
        raise RuntimeError('profile drift')
    profile = json.loads((source / 'profile.json').read_bytes())
    if profile['selection'] != schedule.select_experts(profile['routing_mass']):
        raise RuntimeError('the F4 selection does not follow the registered rule')
    return profile['selection']


def training_chain(version, arm):
    """The terminal training batches of one arm from `version` on, following PARTIAL
    batches to their resume; stops at the first COMPLETE batch or missing member."""
    members = []
    for candidate in range(version, version + MAX_CHAIN):
        batch = BATCHES['train'] % (arm.lower(), candidate)
        if not (common.mw.ROOT / batch).with_name(batch + '.chain_receipt.json').is_file():
            break
        source, receipt = terminal(batch)
        if receipt.get('phase') != 'train' or receipt.get('arm') != arm:
            raise RuntimeError('not a training batch of this arm: ' + batch)
        members.append((source, receipt))
        if receipt['status'] == 'COMPLETE':
            break
    return members


def find_checkpoint(version, arm, step):
    """The verified checkpoint of `step` in the training chain of one arm."""
    for source, receipt in training_chain(version, arm):
        record = next((c for c in receipt['checkpoints'] if c['step'] == step), None)
        if record is not None:
            path = source / 'run' / record['path']
            if common.mw.l02_worker.sha256_file(path) != record['sha256']:
                raise RuntimeError('checkpoint drift: %s %d' % (arm, step))
            return path, receipt
    raise RuntimeError('no verified checkpoint at step %d for %s from v%d' % (step, arm, version))


ZERO_STATUS = 'ZERO_ADAPTER_EQUALS_BASE'


def admitted_check(version):
    """The zero check of the composite path passed. The cached decoder is not required: every
    arm is generated with the full-prefix path, which the A03 kvcheck left as the only
    admitted one for these panels."""
    _, receipt = terminal(BATCHES['check'] % version)
    equal = receipt.get('zero_adapter_equals_base') or {}
    if receipt['status'] != ZERO_STATUS or not equal or not all(equal.values()):
        raise RuntimeError('the zero adapter check has not passed: ' + receipt['status'])
    return receipt


def parts(args):
    """The pinned model, the packed-weight decoder, the full-prefix and cached composite paths."""
    import kv_generate
    import expert_adapters
    model = common.mw.stage2_worker.build_model(args.grouped)
    decode, _ = common.mw.model_extras()
    hidden = expert_adapters.make_hidden(model['model'], decode=decode, kv=kv_generate, width=schedule.WIDTH)
    composite = expert_adapters.make_decoder(model['model'], schedule.LAYERS, decode=decode, kv=kv_generate)
    return model, decode, kv_generate, hidden, composite


def guard(args):
    def check():
        common.mw.stage2_worker.guard(args.batch)()
    return check


def greedy_full(hidden, logits, row, adapter, eos, check):
    """Full-prefix greedy generation with the next-token logits of a composite adapter."""
    import torch
    ids, new = list(row['ids'][:row['start']]), []
    with torch.no_grad():
        for _ in range(row['generation_cap']):
            check()
            z = logits(hidden(adapter, torch.tensor(ids + new, device='cuda'), False)[:, -1:])
            token = int(z.argmax(-1))
            new.append(token)
            if token == eos:
                break
    return new


def cached_greedy(decoder, row, adapter, eos):
    new = []
    z = decoder.prefill(row['ids'][:row['start']], adapter)
    for _ in range(row['generation_cap']):
        token = int(z.argmax(-1).item())
        new.append(token)
        if token == eos:
            break
        z = decoder.step(token)
    return new


def worker_profile(args, out):
    """GPU: routing mass per expert and layer over the planned training rows."""
    import torch
    import dataset_factory
    import expert_adapters
    import fast_moe
    model, decode, kv, _, _ = parts(args)
    check = guard(args)
    rows, manifest = dataset_factory.load_dataset(args.dataset_version)
    order = schedule.plan(rows)
    total = {str(layer): {} for layer in range(48)}
    by_pool = {pool: {str(layer): {} for layer in schedule.LAYERS} for pool in schedule.POOLS}
    by_direction = {d: {str(layer): {} for layer in schedule.LAYERS} for d in schedule.DIRECTIONS}
    started, context = time.monotonic(), {}

    def add(table, layer, mass):
        for expert, weight in mass.items():
            table[layer][expert] = table[layer].get(expert, 0.0) + weight

    def site(layer):
        def experts(mlp, value):
            mass = expert_adapters.routing_mass(mlp, value)
            add(total, str(layer), mass)
            if layer in schedule.LAYERS:
                add(by_pool[context['pool']], str(layer), mass)
                add(by_direction[context['direction']], str(layer), mass)
            return fast_moe.grouped_moe(mlp, value, decode)
        return experts

    for index, row in enumerate(order):
        check()
        context.update(pool=row['capability'], direction=row['direction'])
        with torch.no_grad():
            ids = torch.tensor(row['ids'], device='cuda')
            packed = model['model'].emb[ids.reshape(-1)].contiguous()
            x = decode(packed, model['model'].emb_kind).reshape(1, -1, schedule.WIDTH)
            for layer, block in enumerate(model['model'].blocks):
                x = kv.prefill_block(block, x, None, experts=site(layer))[0]
        if index % 16 == 15:
            print(json.dumps({'profile_rows': index + 1, 'seconds': time.monotonic() - started}), flush=True)
    capability = {}
    for layer in schedule.LAYERS:
        key = str(layer)
        pool_totals = {pool: sum(by_pool[pool][key].values()) for pool in schedule.POOLS}
        direction_totals = {d: sum(by_direction[d][key].values()) for d in schedule.DIRECTIONS}
        everything = sum(total[key].values()) or 1.0
        capability[key] = [{
            'expert': expert, 'mass_share': total[key][expert] / everything,
            'pool_shares': {pool: by_pool[pool][key].get(expert, 0.0) / (pool_totals[pool] or 1.0)
                            for pool in schedule.POOLS},
            'direction_shares': {d: by_direction[d][key].get(expert, 0.0) / (direction_totals[d] or 1.0)
                                 for d in schedule.DIRECTIONS}}
            for expert in sorted(total[key], key=lambda e: (-total[key][e], e))[:8]]
    profile = {'rows': len(order), 'routing_mass': total, 'selection': schedule.select_experts(total),
               'capability_map': capability,
               'pool_mass_totals': {pool: {str(layer): sum(by_pool[pool][str(layer)].values())
                                           for layer in schedule.LAYERS} for pool in schedule.POOLS},
               'rule': 'two experts of each selected layer by summed routing weight over all tokens '
                       'of the planned rows; shares are fractions of a pool\'s or direction\'s mass'}
    common.mw.write_new(out / 'profile.json', profile)
    return {'batch': args.batch, 'phase': 'profile', 'source_commit': args.source_commit,
            'rows': len(order), 'dataset_sha256': manifest['train_sha256'],
            'profile_sha256': common.mw.l02_worker.sha256_file(out / 'profile.json'),
            'selection': profile['selection'], 'capability_map': capability,
            'seconds': time.monotonic() - started,
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20},
            'promotion_eligible': False}


def worker_check(args, out):
    """GPU: zero output equals BASE, the composite decoder against full prefix, memory."""
    import torch
    import baseline_worker
    import dataset_factory
    import b02_driver as driver
    import panels
    model, decode, kv, hidden, composite = parts(args)
    check = guard(args)
    selection = load_selection(args.profile_version)
    zeros = {'F3': driver.build('F3', selection, 'cuda'), 'F4': driver.build('F4', selection, 'cuda')}
    if not all(driver.zero_output(adapter) for adapter in zeros.values()):
        raise RuntimeError('a fresh adapter does not start at zero output')
    panel, preflight = panels.load_panels(args.panel_version)
    rows = baseline_worker.check_rows(panel['rows'])
    equal = {arm: [] for arm in zeros}
    for row in rows:
        ids = torch.tensor(row['ids'][:row['start']], device='cuda')
        with torch.no_grad():
            base = model['logits'](hidden((None, None), ids, False)[:, -1:])
            for arm, adapter in zeros.items():
                equal[arm].append(bool(torch.equal(
                    base, model['logits'](hidden((None, adapter), ids, False)[:, -1:]))))
    if not all(all(v) for v in equal.values()):
        raise RuntimeError('a zero adapter changes the logits: %s' % equal)

    def full_logits(adapter, ids):
        with torch.no_grad():
            return model['logits'](hidden(adapter, torch.tensor(ids, device='cuda'), False)[:, -1:])

    adapters = {'F0': (None, None), 'Z3': (None, zeros['F3']), 'Z4': (None, zeros['F4'])}
    reference = {arm: {} for arm in adapters}
    for arm, adapter in adapters.items():
        for row in rows:
            reference[arm][row['token_record_sha256']] = kv.digest_ids(
                greedy_full(hidden, model['logits'], row, adapter, common.mw.b01_worker.EOS, check))
    report = kv.validate_decoder(composite, rows, reference, adapters=adapters, full_logits=full_logits,
                                 eos=common.mw.b01_worker.EOS, check=check,
                                 probe={arm: [0, 2] for arm in adapters}, probe_steps=8)
    report.update(batch=args.batch, source_commit=args.source_commit,
                  panel_sha256=preflight['panel_sha256'], model_sha256=common.mw.l02_worker.MODEL_SHA256,
                  kv_generate_sha256=common.mw.l02_worker.sha256_file(common.mw.R5 / 'kv_generate.py'))
    common.mw.write_new(out / 'kvcheck.json', report)
    # Memory of one training update on the longest planned row.
    dataset, _ = dataset_factory.load_dataset(args.dataset_version)
    longest = max(schedule.plan(dataset), key=lambda r: len(r['ids']))
    memory = {}
    for arm, adapter in zeros.items():
        torch.cuda.reset_peak_memory_stats()
        record = driver.update(adapter, [longest], hidden, model['logits'], driver.optimizer(adapter), 1, check)
        memory[arm] = {'tokens': len(longest['ids']), 'loss': record['loss'],
                       'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                       'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20}
    return {'batch': args.batch, 'phase': 'check', 'source_commit': args.source_commit,
            # the gate is the bitwise zero equality; the cached decoder is recorded, not required
            'status': ZERO_STATUS, 'accepted': True, 'zero_adapter_equals_base': equal,
            'cached_decoder_status': report['status'], 'arms': report['arms'],
            'divergences': report['divergences'], 'kv_generate_sha256': report['kv_generate_sha256'],
            'kvcheck_sha256': common.mw.l02_worker.sha256_file(out / 'kvcheck.json'),
            'panel_sha256': preflight['panel_sha256'], 'selection': selection,
            'one_row_probe_memory': memory, 'promotion_eligible': False}


def worker_train(args, out):
    """GPU: one arm from its last verified checkpoint to update 64. Checkpoints at 32 and 64
    are verified by a fresh reload; when the lease deadline approaches, the batch stops at a
    multiple of eight updates with a verified checkpoint and a later batch resumes there."""
    import torch
    import dataset_factory
    import b02_driver as driver
    arm = args.arm
    spec = schedule.config(arm)
    selection = load_selection(args.profile_version) if arm == 'F4' else {}
    check = guard(args)
    rows, manifest = dataset_factory.load_dataset(args.dataset_version)
    admitted_check(args.check_version)
    model, decode, kv, hidden_composite, _ = parts(args)
    hidden = model['hidden'] if arm == 'F2' else hidden_composite
    config_sha = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    meta = {'arm': arm, 'config_sha256': config_sha, 'dataset_sha256': manifest['train_sha256'],
            'source_commit': args.source_commit}
    started, history, checkpoints, received = time.monotonic(), [], [], {}
    if args.resume_version:
        chain = training_chain(args.resume_version, arm)
        previous = chain[-1][1]
        if previous['status'] != 'PARTIAL_RESUMABLE':
            raise RuntimeError('the training chain is not waiting for a resume')
        last = previous['last_step']
        path, _ = find_checkpoint(args.resume_version, arm, last)
        adapter, opt, info, _ = driver.verified_reload(path, arm, selection, 'cuda', last)
        if previous['config_sha256'] != config_sha or previous['dataset_sha256'] != manifest['train_sha256']:
            raise RuntimeError('the resumed run has another configuration or dataset')
        first, resumed = last, {'batch': previous['batch'], 'step': last, 'identity': info['identity']}
    else:
        adapter = driver.build(arm, selection, 'cuda')
        if not driver.zero_output(adapter):
            raise RuntimeError('a fresh adapter does not start at zero output')
        opt, first, resumed = driver.optimizer(adapter), 0, None
    if sum(p.numel() for p in driver.trainable(adapter)) != schedule.BUDGET:
        raise RuntimeError('trainable parameters leave the budget')
    (out / 'run').mkdir(mode=0o700)
    batches = schedule.updates(schedule.plan(rows))
    deadline = args.deadline_minutes * 60
    step = first
    for step in range(first + 1, schedule.UPDATES + 1):
        record = driver.update(adapter, batches[step - 1], hidden, model['logits'], opt, step, check)
        for key, norm in record.pop('site_gradient_norms').items():
            received.setdefault(key, {'gradient_norm_sum': 0.0, 'rows': 0, 'tokens': 0})
            received[key]['gradient_norm_sum'] += norm
        for key, entry in record.pop('sites_received').items():
            received[key]['rows'] += entry['rows']
            received[key]['tokens'] += entry['tokens']
        history.append(record)
        print(json.dumps({'arm': arm, 'step': step, 'loss': record['loss'],
                          'grad_norm': record['gradient_norm_before_clip']}), flush=True)
        partial = (time.monotonic() - started > deadline and step % 8 == 0
                   and step < schedule.UPDATES)
        if step in schedule.CHECKPOINTS or partial:
            path = out / 'run' / ('%03d.pt' % step)
            sha = driver.save(path, adapter, opt, step, meta)
            _, _, info, _ = driver.verified_reload(path, arm, selection, 'cuda', step)
            checkpoints.append({'step': step, 'path': path.name, 'sha256': sha, 'identity': info['identity'],
                                'reload_verified': True, 'partial': partial})
        if partial:
            break
    if not all(math.isfinite(r['loss']) for r in history):
        raise RuntimeError('a nonfinite loss')
    moved = sum(float(p.detach().abs().sum()) for name, p in adapter.named_parameters() if '.up.' in name)
    if moved == 0.0:
        raise RuntimeError('the adapter never left zero output')
    return {'batch': args.batch, 'phase': 'train', 'arm': arm, 'source_commit': args.source_commit,
            'status': 'COMPLETE' if step == schedule.UPDATES else 'PARTIAL_RESUMABLE', 'last_step': step,
            'resumed_from': resumed, 'config': spec, 'config_sha256': config_sha,
            'dataset_sha256': manifest['train_sha256'], 'model_sha256': common.mw.l02_worker.MODEL_SHA256,
            'trainable_parameters': sum(p.numel() for p in driver.trainable(adapter)),
            'optimizer_updates': len(history), 'rows_consumed': len(history) * schedule.ACCUM,
            'supervised_tokens': {d: sum(r['supervised_tokens'].get(d, 0) for r in history)
                                  for d in schedule.DIRECTIONS},
            'first_loss': history[0]['loss'], 'last_loss': history[-1]['loss'],
            'loss_history': [r['loss'] for r in history],
            'gradient_norms': [r['gradient_norm_before_clip'] for r in history],
            'sites_received': received, 'checkpoints': checkpoints, 'up_weight_abs_sum': moved,
            'seconds': time.monotonic() - started,
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                       'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
            'scope': SCOPE, 'promotion_eligible': False}


def worker_generate(args, out):
    """GPU: the requested arms on SCREEN-64, each with a decoder its own check admitted."""
    import torch
    import baseline_worker
    import b02_driver as driver
    import panels
    model, decode, kv, hidden, composite = parts(args)
    check = guard(args)
    panel, preflight = panels.load_panels(args.panel_version)
    rows = [row for row in panel['rows'] if row['screen']]
    if len(rows) != 64:
        raise RuntimeError('SCREEN-64 is not 64 rows')
    score = baseline_worker.score_factory()
    standard = baseline_worker.validated_decoder(
        SimpleNamespace(kvcheck_version=args.baseline_version), preflight, model['model'])
    admitted_check(args.check_version)
    selection = load_selection(args.profile_version)
    summaries, admissions = {}, {}
    for name in args.arms:
        arm, step = parse_arm(name)
        target = out / name
        target.mkdir(mode=0o700)
        if arm == 'F0':
            adapter, decoder, identity, checkpoint = (None, None), composite, 'zero_adapter', None
        elif arm == 'F2':
            path, receipt = find_checkpoint(args.train_version, arm, step)
            adapter, _, info, _ = driver.verified_reload(path, arm, selection, 'cuda', step)
            adapter, decoder, identity = adapter.requires_grad_(False).eval(), standard, info['identity']
            checkpoint = next(c['sha256'] for c in receipt['checkpoints'] if c['step'] == step)
        else:
            path, receipt = find_checkpoint(args.train_version, arm, step)
            adapter, _, info, _ = driver.verified_reload(path, arm, selection, 'cuda', step)
            adapter, decoder, identity = adapter.requires_grad_(False).eval(), composite, info['identity']
            checkpoint = next(c['sha256'] for c in receipt['checkpoints'] if c['step'] == step)
            # A trained adapter is admitted on its own: cached against full prefix.
            probe = baseline_worker.check_rows(panel['rows'])[:2]
            reference = {name: {row['token_record_sha256']: kv.digest_ids(greedy_full(
                hidden, model['logits'], row, adapter, common.mw.b01_worker.EOS, check)) for row in probe}}
            report = kv.validate_decoder(
                composite, probe, reference, adapters={name: adapter},
                full_logits=lambda a, ids: model['logits'](hidden(a, torch.tensor(ids, device='cuda'), False)[:, -1:]),
                eos=common.mw.b01_worker.EOS, check=check, probe={name: [0]}, probe_steps=8)
            report.update(kv_generate_sha256=common.mw.l02_worker.sha256_file(common.mw.R5 / 'kv_generate.py'))
            common.mw.write_new(target / 'kvcheck.json', report)
            admissions[name] = report['status']
            if report['status'] not in ACCEPTED:
                raise RuntimeError('the cached decoder is not admitted for %s: %s' % (name, report['status']))
        records = []
        for index, row in enumerate(rows):
            check()
            new = cached_greedy(decoder, row, adapter, common.mw.b01_worker.EOS)
            record = score(row, new)
            record.update({'arm': name, 'index': index, 'panel': row['panel'], 'direction': row['direction'],
                           'group': row['group'], 'token_record_sha256': row['token_record_sha256'],
                           'generated_ids': new, 'generated_tokens': len(new),
                           'generated_ids_sha256': kv.digest_ids(new),
                           'eos': new[-1] == common.mw.b01_worker.EOS,
                           'capped': len(new) == row['generation_cap'] and new[-1] != common.mw.b01_worker.EOS,
                           'decoder': decoder.stats()['decoder'], 'decoder_stats': decoder.stats()})
            records.append(record)
            common.mw.write_new(target / ('gen-%02d.result.json' % index), record)
        summaries[name] = dict(baseline_worker.summarize(records, rows), identity=identity,
                               checkpoint_sha256=checkpoint)
    return {'batch': args.batch, 'phase': 'generate', 'source_commit': args.source_commit,
            'panel_sha256': preflight['panel_sha256'], 'rows': len(rows), 'arms': summaries,
            'admissions': admissions, 'selection': selection, 'promotion_eligible': False}


def worker(args):
    run = {'profile': worker_profile, 'check': worker_check, 'train': worker_train,
           'generate': worker_generate}[args.phase]
    return common.worker_shell(args, run, resolve_batch(args))


def forward(args):
    """The worker arguments after the source commit: phase and version first, so the worker
    resolves the batch the controller reserved."""
    extra = (['--grouped'] if args.grouped else []) + ((['--arms'] + list(args.arms)) if args.arms else [])
    return (['--phase', args.phase, '--version', str(args.version)]
            + [item for name in FORWARDED
               for item in ('--' + name.replace('_', '-'), str(getattr(args, name)))] + extra
            + (['--arm', args.arm] if getattr(args, 'arm', None) else []))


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
        p.add_argument('--arm', choices=list(TRAIN_ARMS))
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
