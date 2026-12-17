"""R38-R7 B02 run entry: expert-level adapters against the attention adapter control.

Phases, each one no-replay batch under the shared lease (the controller stays torch-free):
  profile  GPU. Routing mass of every expert on the 256 planned training rows; selects the
           two routed experts of each selected layer for F4 and records a first Expert
           Capability Map (which pools drive which experts).
  check    GPU. Gate before training: a fresh adapter of F2, F3 and F4 leaves the logits
           bitwise unchanged; the full-prefix generation path of every arm family runs; one
           optimizer update on the longest planned row fits in memory. The cached decoder is
           not validated (the A03 check did not admit it for these panels).
  train    GPU. One arm (F2, F3 or F4): 64 updates, checkpoints at 32 and 64, each verified
           by a fresh reload.
  generate GPU. F0 (zero adapter), F2, F3 and F4 at their checkpoints on SCREEN-64 with the
           full-prefix path, one arm per lease.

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
    if args.phase == 'generate':
        arms = args.arms or []
        if len(arms) != 1:
            raise SystemExit('one arm per generation batch: --arms NAME')
        # One arm per lease: a full-prefix pass over SCREEN-64 takes more than an hour.
        return 'r38-r7-b02-generate-%s-v%d' % (arms[0].lower().replace('@', '-'), args.version)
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
CHECK_TOKENS = 8                         # smoke generation on the shortest check row
CACHED_DECODER = 'NOT_RUN_NOT_ADMITTED_SEE_A03_KVCHECK'


def admitted_check(version):
    """The gate before training and generation: a terminal check in which every arm's zero
    adapter left the logits unchanged on every check row and the composite path without an
    adapter was the plain path. A check batch of the first registration, whose composite path
    returned the residual stream without the output norm, does not pass here. The cached
    decoder is not required: every arm is generated with the full-prefix path, the only
    admitted one for these panels."""
    _, receipt = terminal(BATCHES['check'] % version)
    equal = receipt.get('zero_adapter_equals_base') or {}
    plain = receipt.get('composite_path_equals_plain_path') or []
    complete = (set(TRAIN_ARMS) <= set(equal) and all(v and all(v) for v in equal.values())
                and bool(plain) and all(plain))
    if receipt['status'] != ZERO_STATUS or not complete:
        raise RuntimeError('the zero adapter and plain path check has not passed: %s %s %s'
                           % (receipt['status'], equal, plain))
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


def greedy_full(hidden, logits, row, adapter, eos, check, device='cuda'):
    """Full-prefix greedy generation with the next-token logits of a composite adapter."""
    import torch
    ids, new = list(row['ids'][:row['start']]), []
    with torch.no_grad():
        for _ in range(row['generation_cap']):
            check()
            z = logits(hidden(adapter, torch.tensor(ids + new, device=device), False)[:, -1:])
            token = int(z.argmax(-1))
            new.append(token)
            if token == eos:
                break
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


def argument(arm, adapter):
    """How a phase hands an adapter to its full-prefix path: the attention adapter of F2 is
    one object, the composite path takes (attention adapter, expert adapter)."""
    return adapter if arm == 'F2' else (None, adapter)


def same_path(first, first_adapter, second, second_adapter, logits, ids):
    """Whether two full-prefix paths are one function bitwise on `ids`: every position of
    the hidden state and the next-token logits. A path that returns the residual stream
    without the output norm, or skips a block, fails here and not after a training batch."""
    import torch
    with torch.no_grad():
        one, two = first(first_adapter, ids, False), second(second_adapter, ids, False)
        return bool(torch.equal(one, two) and torch.equal(logits(one[:, -1:]), logits(two[:, -1:])))


def measure_check(paths, logits, rows, zeros, eos, check, longest, device='cuda'):
    """The measurements of the check phase on the given full-prefix paths: for every arm and
    check row, whether a fresh adapter leaves the logits bitwise unchanged; whether the
    composite path without an adapter is the plain path (F0 against S0), on every position
    and in a short generation; a short generation of every arm family on the shortest row;
    and the memory of one optimizer update on the longest planned row. The first two are
    gates: the first registration recorded the second as false and trained anyway. The zero
    adapters are scratch: the memory probe moves them."""
    import torch
    import b02_driver as driver
    import kv_generate as kv
    for arm, adapter in zeros.items():
        if not driver.zero_output(adapter):
            raise RuntimeError('a fresh %s adapter does not start at zero output' % arm)
    equal = {arm: [] for arm in zeros}
    composite_equals_plain = []
    for row in rows:
        check()
        ids = torch.tensor(row['ids'][:row['start']], device=device)
        with torch.no_grad():
            base = {arm: logits(path(argument(arm, None), ids, False)[:, -1:])
                    for arm, path in paths.items()}
            composite_equals_plain.append(same_path(paths['F2'], None, paths['F3'], (None, None), logits, ids))
            for arm, adapter in zeros.items():
                equal[arm].append(bool(torch.equal(
                    base[arm], logits(paths[arm](argument(arm, adapter), ids, False)[:, -1:]))))
    if not all(all(v) for v in equal.values()):
        raise RuntimeError('a zero adapter changes the logits: %s' % equal)
    if not all(composite_equals_plain):
        raise RuntimeError('the composite path without an adapter is not the plain path: %s'
                           % composite_equals_plain)
    smoke = {}
    row = min(rows, key=lambda r: r['start'])
    plain = greedy_full(paths['F2'], logits, dict(row, generation_cap=CHECK_TOKENS), None, eos, check, device)
    plain_smoke = {'row': row['token_record_sha256'], 'tokens': len(plain),
                   'generated_ids_sha256': kv.digest_ids(plain)}
    for arm in (None,) + TRAIN_ARMS:
        path = paths[arm or 'F3']
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        new = greedy_full(path, logits, dict(row, generation_cap=CHECK_TOKENS),
                          (None, None) if arm is None else argument(arm, zeros[arm]), eos, check, device)
        smoke[arm or 'F0'] = {
            'row': row['token_record_sha256'], 'tokens': len(new), 'generated_ids_sha256': kv.digest_ids(new),
            'seconds_per_token': (time.monotonic() - started) / max(len(new), 1),
            'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20 if device == 'cuda' else None}
    if smoke['F0']['generated_ids_sha256'] != plain_smoke['generated_ids_sha256']:
        raise RuntimeError('F0 does not generate what the plain path generates on the check row')
    memory = {}
    for arm, adapter in zeros.items():
        if device == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        record = driver.update(adapter, [longest], paths[arm], logits, driver.optimizer(adapter), 1, check,
                               device=device)
        memory[arm] = {
            'tokens': len(longest['ids']), 'loss': record['loss'],
            'gradient_norm_before_clip': record['gradient_norm_before_clip'],
            'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20 if device == 'cuda' else None,
            'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20 if device == 'cuda' else None}
        del record
    return {'zero_adapter_equals_base': equal, 'composite_path_equals_plain_path': composite_equals_plain,
            'check_rows': [row['token_record_sha256'] for row in rows], 'smoke_generation': smoke,
            'plain_path_smoke_generation': plain_smoke,
            'one_row_probe_memory': memory, 'longest_planned_row_tokens': len(longest['ids'])}


def worker_check(args, out):
    """GPU gate before any training, on the real model: a fresh adapter of F2, F3 and F4
    leaves the logits bitwise unchanged; the full-prefix generation path of every arm family
    runs; one optimizer update on the longest planned row fits in memory. The cached decoder
    is not validated here: the A03 check did not admit it for these panels, and validating
    the composite cached decoder ran out of memory (check-v1)."""
    import baseline_worker
    import dataset_factory
    import b02_driver as driver
    import panels
    model, _, _, hidden, _ = parts(args)
    # the same two full-prefix paths that training and generation use
    paths = {'F2': model['hidden'], 'F3': hidden, 'F4': hidden}
    check = guard(args)
    selection = load_selection(args.profile_version)
    zeros = {arm: driver.build(arm, selection, 'cuda') for arm in TRAIN_ARMS}
    panel, preflight = panels.load_panels(args.panel_version)
    dataset, _ = dataset_factory.load_dataset(args.dataset_version)
    longest = max(schedule.plan(dataset), key=lambda r: len(r['ids']))
    measured = measure_check(paths, model['logits'], baseline_worker.check_rows(panel['rows']), zeros,
                             common.mw.b01_worker.EOS, check, longest)
    report = dict(measured, batch=args.batch, source_commit=args.source_commit, status=ZERO_STATUS,
                  panel_sha256=preflight['panel_sha256'], model_sha256=common.mw.l02_worker.MODEL_SHA256,
                  kv_generate_sha256=common.mw.l02_worker.sha256_file(common.mw.R5 / 'kv_generate.py'),
                  selection=selection, cached_decoder=CACHED_DECODER, promotion_eligible=False)
    common.mw.write_new(out / 'check.json', report)
    return {'batch': args.batch, 'phase': 'check', 'source_commit': args.source_commit,
            # the gate is the bitwise zero equality; every arm is generated on the full-prefix path
            'status': ZERO_STATUS, 'accepted': True, **measured,
            'cached_decoder_status': CACHED_DECODER,
            'check_sha256': common.mw.l02_worker.sha256_file(out / 'check.json'),
            'panel_sha256': preflight['panel_sha256'], 'selection': selection, 'promotion_eligible': False}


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
    """GPU: one arm on SCREEN-64 with the full-prefix path. The cached decoders are not used:
    the A03 kvcheck of these panels ended KV_CACHE_DIVERGENCE_DO_NOT_USE and the composite
    cached decoder is recorded in the check batch for information only."""
    import torch
    import baseline_worker
    import b02_driver as driver
    import panels
    model, decode, kv, composite, _ = parts(args)
    check = guard(args)
    panel, preflight = panels.load_panels(args.panel_version)
    rows = [row for row in panel['rows'] if row['screen']]
    if len(rows) != 64:
        raise RuntimeError('SCREEN-64 is not 64 rows')
    score = baseline_worker.score_factory()
    admitted_check(args.check_version)
    selection = load_selection(args.profile_version)
    name, = args.arms
    arm, step = parse_arm(name)
    target = out / name
    target.mkdir(mode=0o700)
    eos = common.mw.b01_worker.EOS
    if arm == 'F0':
        adapter, hidden, identity, checkpoint = (None, None), composite, 'zero_adapter', None
    elif arm == 'F2':
        path, receipt = find_checkpoint(args.train_version, arm, step)
        adapter, _, info, _ = driver.verified_reload(path, arm, selection, 'cuda', step)
        adapter, hidden, identity = adapter.requires_grad_(False).eval(), model['hidden'], info['identity']
        checkpoint = next(c['sha256'] for c in receipt['checkpoints'] if c['step'] == step)
    else:
        path, receipt = find_checkpoint(args.train_version, arm, step)
        expert, _, info, _ = driver.verified_reload(path, arm, selection, 'cuda', step)
        expert = expert.requires_grad_(False).eval()
        adapter, hidden, identity = (None, expert), composite, info['identity']
        checkpoint = next(c['sha256'] for c in receipt['checkpoints'] if c['step'] == step)
    mw = common.mw
    mw.write_new(target / 'rows.json', [
        {key: row[key] for key in ('panel', 'group', 'direction', 'start', 'token_record_sha256')}
        for row in rows])
    records, started = [], time.monotonic()
    for index, row in enumerate(rows):
        check()
        new = greedy_full(hidden, model['logits'], row, adapter, eos, check)
        record = score(row, new)
        record.update({'arm': name, 'index': index, 'panel': row['panel'], 'direction': row['direction'],
                       'group': row['group'], 'token_record_sha256': row['token_record_sha256'],
                       'generated_ids': new, 'generated_tokens': len(new),
                       'generated_ids_sha256': kv.digest_ids(new),
                       'eos': new[-1] == eos, 'capped': len(new) == row['generation_cap'] and new[-1] != eos,
                       'decoder': 'full_prefix'})
        records.append(record)
        mw.write_new(target / ('gen-%02d.result.json' % index), record)
    return {'batch': args.batch, 'phase': 'generate', 'source_commit': args.source_commit,
            'panel_sha256': preflight['panel_sha256'], 'rows': len(rows), 'row_set': 'screen',
            'decoder': 'full_prefix',
            'arms': {name: dict(baseline_worker.summarize(records, rows), identity=identity,
                                checkpoint_sha256=checkpoint, seconds=time.monotonic() - started)},
            'row_keys': [row['token_record_sha256'] for row in rows],
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20},
            'selection': selection, 'promotion_eligible': False}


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
