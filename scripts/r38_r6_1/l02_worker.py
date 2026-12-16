"""R38-R6.1 L02 no-replay controller and real-model check/train/generate workers."""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'r38_r6' / 'f01', HERE.parent / 'r38_r6' / 'b01',
           HERE.parent / 'r38_r5' / 'b01', HERE.parent / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_run
import b01_worker
import eval_worker
import l02_rows
import memory_worker
import stage2_worker

HOLDER, PROJECT = stage2_worker.HOLDER, stage2_worker.PROJECT
write_new = stage2_worker.write_new


def resolve_batch(args):
    template = {'check': l02_rows.CHECK_BATCH, 'train': l02_rows.TRAIN_BATCH,
                'generate': l02_rows.GENERATE_BATCH}[args.phase]
    return template % args.version


def preflight(args):
    report = l02_rows.preflight(args)
    report['batch'] = resolve_batch(args)
    return report


def validated_check(version, start_sha256, source_commit=None):
    source = ROOT / (l02_rows.CHECK_BATCH % version)
    chain = json.loads(source.with_name(source.name + '.chain_receipt.json').read_bytes())
    receipt = json.loads((source / 'worker_receipt.json').read_bytes())
    if (chain.get('status') != 'CHAIN_TERMINAL' or receipt.get('status') != 'L02_CHECK_PASS'
            or receipt.get('start_checkpoint_sha256') != start_sha256
            or (source_commit is not None and receipt.get('source_commit') != source_commit)
            or receipt.get('check_sha256') != analyze_run.sha(source / 'check.json')):
        raise RuntimeError('L02 real-model check has not passed')
    report = json.loads((source / 'check.json').read_bytes())
    if report['config_sha256'] != l02_rows.config_sha256():
        raise RuntimeError('L02 check config mismatch')
    return {'batch': source.name, 'receipt_sha256': chain['worker_receipt_sha256']}


def trained_checkpoint(arm, step, version, start, r5_manifest):
    import l02_adapter
    import real_driver
    source = ROOT / (l02_rows.TRAIN_BATCH % version)
    chain = json.loads(source.with_name(source.name + '.chain_receipt.json').read_bytes())
    receipt = json.loads((source / 'worker_receipt.json').read_bytes())
    if chain.get('status') != 'CHAIN_TERMINAL' or chain.get('worker_receipt_sha256') != analyze_run.sha(
            source / 'worker_receipt.json'):
        raise RuntimeError('L02 training is not terminal')
    matches = [c for c in receipt['arms'][arm]['checkpoints'] if c['step'] == step]
    if len(matches) != 1:
        raise RuntimeError('L02 checkpoint not found')
    record = matches[0]
    path = source / arm / record['path']
    if not record.get('reload_verified') or stage2_worker.l02_worker.sha256_file(path) != record['sha256']:
        raise RuntimeError('L02 checkpoint hash or reload evidence mismatch')
    payload = stage2_worker.torch_load(path)
    if (payload['arm'] != arm or payload['step'] != step
            or payload['start_checkpoint_sha256'] != start['sha256']
            or payload['r5_training_manifest_sha256'] != r5_manifest
            or payload['config_sha256'] != l02_rows.config_sha256()
            or payload['source_commit'] != receipt['source_commit']
            or payload['adapter_identity'] != record['adapter_identity']):
        raise RuntimeError('L02 checkpoint identity mismatch')
    adapter = l02_adapter.StateDeltaAdapter(payload['adapter']['down.weight'].shape[1],
                                            l02_rows.RANK, l02_rows.BOUND).to('cuda')
    adapter.load_state_dict(payload['adapter'])
    if real_driver._adapter_identity(adapter) != record['adapter_identity']:
        raise RuntimeError('L02 adapter identity mismatch after load')
    return adapter, record


def worker_check(args, out):
    import torch
    import l02_adapter
    panel, panel_report = memory_worker.load_panel(args.panel_version)
    state, start = eval_worker.load_checkpoint(args.start_batch, args.start_step)
    l02_rows.l01_evidence(start['sha256'], panel_report['panel_sha256'])
    recovered = eval_worker.loaded_adapter(state)
    model = stage2_worker.build_model(args.grouped)
    decode, experts = memory_worker.model_extras()
    torch.manual_seed(l02_rows.SEED)
    zero = l02_adapter.StateDeltaAdapter(model['model'].norm.weight.numel(), l02_rows.RANK,
                                         l02_rows.BOUND).to('cuda')
    if bool(zero.up.weight.count_nonzero()):
        raise RuntimeError('L02 output projection is not zero')
    rows = [row for row in panel['rows'] if row['screen']]
    selected = [next(row for row in rows if row['direction'] == 'my-zh'),
                next(row for row in rows if row['direction'] == 'zh-my')]
    records = []
    for row in selected:
        ids = list(row['ids'])
        with torch.no_grad():
            normal = l02_adapter.state_delta_logits(
                model['model'], ids, recovered, b01_worker.LAYERS, l02_rows.WINDOW, decode,
                recurrent=False, experts=experts, last_only=False)
            direct = l02_adapter.state_delta_logits(
                model['model'], ids, recovered, b01_worker.LAYERS, l02_rows.WINDOW, decode,
                state_adapter=zero, recurrent=False, experts=experts, last_only=False)
            recurrent_zero = l02_adapter.state_delta_logits(
                model['model'], ids, recovered, b01_worker.LAYERS, l02_rows.WINDOW, decode,
                recurrent=True, experts=experts, last_only=False)
            recurrent = l02_adapter.state_delta_logits(
                model['model'], ids, recovered, b01_worker.LAYERS, l02_rows.WINDOW, decode,
                state_adapter=zero, recurrent=True, experts=experts, last_only=False)
        if not all(bool(torch.isfinite(value).all()) for value in (normal, direct, recurrent_zero, recurrent)):
            raise RuntimeError('nonfinite L02 check logits')
        direct_diff = float((direct - normal).abs().max())
        recurrent_diff = float((recurrent - recurrent_zero).abs().max())
        if direct_diff != 0.0 or recurrent_diff != 0.0:
            raise RuntimeError('zero state-delta adapter changes its reference path')
        records.append({'group': row['group'], 'direction': row['direction'],
                        'direct_zero_max_abs_diff': direct_diff,
                        'recurrent_zero_max_abs_diff': recurrent_diff})
    report = {'status': 'L02_CHECK_PASS', 'batch': args.batch, 'source_commit': args.source_commit,
              'panel_sha256': panel_report['panel_sha256'], 'start_checkpoint': start,
              'config_sha256': l02_rows.config_sha256(), 'records': records,
              'block_visits': {'direct': 48, 'recurrent': 81},
              'parameter_count': zero.parameter_count,
              'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                         'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
              'promotion_eligible': False}
    write_new(out / 'check.json', report)
    receipt = {'batch': args.batch, 'phase': 'check', 'status': report['status'],
               'source_commit': args.source_commit, 'check_sha256': analyze_run.sha(out / 'check.json'),
               'panel_sha256': panel_report['panel_sha256'], 'start_checkpoint_sha256': start['sha256'],
               'promotion_eligible': False}
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def worker_train(args, out):
    import torch
    import l02_adapter
    panel, panel_report = memory_worker.load_panel(args.panel_version)
    state, start = eval_worker.load_checkpoint(args.start_batch, args.start_step)
    l02_rows.l01_evidence(start['sha256'], panel_report['panel_sha256'])
    validated_check(args.check_version, start['sha256'], args.source_commit)
    recovered = eval_worker.loaded_adapter(state)
    r5_panel, r5_report = b01_worker.load_panel()
    batches = l02_rows.schedule(l02_rows.training_rows(r5_panel))
    model = stage2_worker.build_model(args.grouped)
    torch.manual_seed(l02_rows.SEED)
    initial = l02_adapter.StateDeltaAdapter(model['model'].norm.weight.numel(), l02_rows.RANK,
                                            l02_rows.BOUND).state_dict()

    def check():
        stage2_worker.guard(args.batch)()

    summaries = {}
    model_identity = __import__('stage2_driver').stable_identity(model['frozen_identity']())
    for arm in l02_rows.ARMS:
        summaries[arm] = __import__('l02_driver').train_arm(
            arm, model['model'], recovered, initial, batches, out / arm, start,
            r5_report['panel_sha256'], check, args.source_commit, model_identity)
        torch.cuda.empty_cache()
    write_new(out / 'arms.json', summaries)
    receipt = {'batch': args.batch, 'phase': 'train', 'source_commit': args.source_commit,
               'status': 'L02_TRAIN_COMPLETE', 'panel_sha256': panel_report['panel_sha256'],
               'start_checkpoint': start, 'r5_training_manifest_sha256': r5_report['panel_sha256'],
               'config_sha256': l02_rows.config_sha256(), 'arms': summaries,
               'arms_sha256': analyze_run.sha(out / 'arms.json'),
               'optimizer_updates_per_arm': l02_rows.UPDATES,
               'trainable_parameters_per_arm': summaries['direct']['parameter_count'],
               'promotion_eligible': False}
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def greedy_row(model, row, adapter, state_adapter, recurrent, decode, experts, score, check):
    import torch
    import l02_adapter
    ids = list(row['ids'])
    new, margins = [], []
    started = time.monotonic()
    with torch.no_grad():
        for _ in range(row['generation_cap']):
            check()
            logits = l02_adapter.state_delta_logits(
                model, ids + new, adapter, b01_worker.LAYERS, l02_rows.WINDOW, decode,
                state_adapter=state_adapter, recurrent=recurrent, experts=experts)
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError('nonfinite L02 generation logits')
            leading = logits.float().topk(2, dim=-1).values[0, 0]
            margins.append(float(leading[0] - leading[1]))
            token = int(logits.argmax(-1))
            new.append(token)
            if token == b01_worker.EOS:
                break
    result = score(row, new)
    eos = bool(new and new[-1] == b01_worker.EOS)
    result.update(generated_tokens=len(new), eos=eos,
                  capped=len(new) == row['generation_cap'] and not eos,
                  token_record_sha256=row['token_record_sha256'], group=row['group'],
                  direction=row['direction'], generated_ids=new,
                  generated_ids_sha256=__import__('kv_generate').digest_ids(new),
                  prompt_tokens=len(ids),
                  top2_margins=margins, min_top2_margin=min(margins) if margins else None,
                  elapsed_seconds=time.monotonic() - started,
                  decoder='full_prefix_l02', block_visits=81 if recurrent else 48)
    return result


def worker_generate(args, out):
    import torch
    panel, panel_report = memory_worker.load_panel(args.panel_version)
    state, start = eval_worker.load_checkpoint(args.start_batch, args.start_step)
    l02_rows.l01_evidence(start['sha256'], panel_report['panel_sha256'])
    validated_check(args.check_version, start['sha256'], args.source_commit)
    recovered = eval_worker.loaded_adapter(state)
    _, r5_report = b01_worker.load_panel()
    model = stage2_worker.build_model(args.grouped)
    decode, experts = memory_worker.model_extras()
    score = b01_worker.score_factory(b01_worker.load_tokenizer(b01_worker.load_panel()[1]))
    adapters = {'direct': trained_checkpoint('direct', 32, args.train_version, start,
                                             r5_report['panel_sha256'])[0],
                'recurrent': trained_checkpoint('recurrent', 32, args.train_version, start,
                                                r5_report['panel_sha256'])[0]}
    rows = [row for row in panel['rows'] if row['screen']]
    summaries = {}
    for arm in ('r5', 'direct', 'recurrent'):
        target = out / arm
        target.mkdir(parents=True, exist_ok=False)
        records = []
        for index, row in enumerate(rows):
            write_new(target / ('gen-%02d.attempt.json' % index), {
                'group': row['group'], 'token_record_sha256': row['token_record_sha256'],
                'cap': row['generation_cap'], 'decoder': 'full_prefix_l02'})
            record = greedy_row(model['model'], row, recovered,
                                None if arm == 'r5' else adapters[arm], arm == 'recurrent',
                                decode, experts, score, stage2_worker.guard(args.batch))
            write_new(target / ('gen-%02d.result.json' % index), record)
            records.append(record)
        summaries[arm] = memory_worker.summarize_generation(records)
    receipt = {'batch': args.batch, 'phase': 'generate', 'source_commit': args.source_commit,
               'status': 'L02_GENERATION_COMPLETE', 'panel_sha256': panel_report['panel_sha256'],
               'start_checkpoint': start, 'train_version': args.train_version,
               'config_sha256': l02_rows.config_sha256(), 'rows': len(rows), 'arms': summaries,
               'decoder': 'full_prefix_l02', 'memory': {
                   'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                   'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
               'promotion_eligible': False}
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def worker(args):
    os.umask(0o077)
    stage2_worker.l02_worker.assert_pins()
    out = ROOT / args.batch
    out.mkdir(mode=0o700, exist_ok=False)
    try:
        if args.phase == 'check':
            receipt = worker_check(args, out)
        elif args.phase == 'train':
            receipt = worker_train(args, out)
        else:
            receipt = worker_generate(args, out)
    except Exception:
        (out / 'worker_error.log').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0


def controller(args):
    os.umask(0o077)
    batch = args.batch
    out = ROOT / batch
    receipt_path = out.with_name(out.name + '.chain_receipt.json')
    claim = out.with_name(out.name + '.controller_claim')
    if any(path.exists() or path.is_symlink() for path in (out, receipt_path, claim)):
        raise SystemExit('run or receipt identity exists; no replay')
    admitted, reasons = b01_worker.lease_admits()
    if not admitted:
        raise SystemExit('GPU or shared locks busy (%s); defer without acquiring' % reasons)
    before = stage2_worker.l02_worker.lease_history()
    if b01_worker.used_identity(stage2_worker.l02_worker.batch_records(before[1], batch)):
        raise SystemExit('batch identity exists; no replay')
    receipt = {'label': 'MT_PRUNING_R38_R6_1_L02_' + args.phase.upper(), 'batch': batch,
               'phase': args.phase, 'status': 'CONTROLLER_RESERVED', 'source_commit': args.source_commit}
    with claim.open('x', encoding='utf-8') as handle:
        handle.write(batch + '\n')
    write_new(receipt_path, receipt)
    command = [str(stage2_worker.l02_worker.LEASE), 'run', '--holder', HOLDER, '--project', PROJECT,
               '--batch', batch, '--kind', 'gpu', '--max-minutes', str(args.max_minutes),
               '--unit', batch, '--hold-akg-lock', '--', '/usr/bin/timeout', '--signal=TERM',
               '--kill-after=10s', '%ds' % args.timeout_s, str(stage2_worker.l02_worker.WORKER_PY_GPU), '-B',
               str(Path(__file__).resolve()), 'worker', '--phase', args.phase,
               '--source-commit', args.source_commit, '--version', str(args.version),
               '--panel-version', str(args.panel_version), '--train-version', str(args.train_version),
               '--check-version', str(args.check_version),
               '--start-batch', args.start_batch, '--start-step', str(args.start_step)]
    if args.grouped:
        command.append('--grouped')
    rc = None
    try:
        rc = subprocess.run(command).returncode
        release = stage2_worker.fresh_release(batch, before)
        worker_path = out / 'worker_receipt.json'
        complete = rc == 0 and release is not None and worker_path.is_file()
        refusals = None if complete else b01_worker.refused_request(
            batch, before, return_code=rc, release=release, ran=out.exists())
        if refusals:
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            receipt.update(return_code=rc, status='LEASE_REFUSED_RELEASED', lease_refusals=refusals)
            write_new(receipt_path.with_name('%s.lease_refused-%s.json' % (batch, stamp)), receipt)
            receipt_path.unlink()
            claim.unlink()
            print('GPU or shared locks busy; the lease refused before acquisition', file=sys.stderr, flush=True)
            return 75
        receipt.update(return_code=rc, release=release,
                       worker_receipt_sha256=analyze_run.sha(worker_path) if worker_path.is_file() else None,
                       status='CHAIN_TERMINAL' if complete else 'CHAIN_FAILED_NO_REPLAY')
    except Exception as exc:
        receipt.update(return_code=rc if rc is not None else 4, error=type(exc).__name__,
                       reason=str(exc), status='CHAIN_FAILED_NO_REPLAY')
    stage2_worker.l02_worker.write_receipt(receipt_path, receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0 if receipt['status'] == 'CHAIN_TERMINAL' else (receipt['return_code'] or 4)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('preflight', 'controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--phase', required=True, choices=('check', 'train', 'generate'))
        p.add_argument('--source-commit', required=True)
        p.add_argument('--version', type=int, default=1)
        p.add_argument('--train-version', type=int, default=1)
        p.add_argument('--check-version', type=int, default=1)
        p.add_argument('--panel-version', type=int, default=1)
        p.add_argument('--start-batch', default='r38-r5-b01-train-v8')
        p.add_argument('--start-step', type=int, default=128)
        p.add_argument('--grouped', action='store_true')
        if name == 'controller':
            p.add_argument('--max-minutes', type=int, default=170)
            p.add_argument('--timeout-s', type=int, default=9900)
    args = parser.parse_args()
    if args.mode == 'preflight':
        args.batch = resolve_batch(args)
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
