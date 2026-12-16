"""R38-R6.1 L01 worker and no-replay controller: two-window real state diagnosis."""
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
           HERE.parent / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import b01_worker
import eval_worker
import l02_worker
import loop_diagnosis
import memory_worker
import moe_worker  # selects the R6.1 grouped-MoE report in this process only
import stage2_worker

BATCH = 'r38-r6-1-l01-diagnose-v%d'
HOLDER, PROJECT = stage2_worker.HOLDER, stage2_worker.PROJECT
write_new = stage2_worker.write_new


def preflight(args):
    panel, panel_report = memory_worker.load_panel(args.panel_version)
    _, start = eval_worker.load_checkpoint(args.start_batch, args.start_step)
    loop_diagnosis.validate_windows()
    rows = [row for row in panel['rows'] if row['screen']]
    if any(not row.get('response_ids') or row['response_ids'][-1] != b01_worker.EOS for row in rows):
        raise RuntimeError('L01 needs response ids ending in EOS')
    if len(rows) != 32:
        raise RuntimeError('L01 uses the fixed 32-row screening subset')
    return {'status': 'R38_R6_1_L01_PREFLIGHT_PASS', 'source_commit': args.source_commit,
            'panel_sha256': panel_report['panel_sha256'], 'start_checkpoint': start,
            'rows': len(rows), 'windows': loop_diagnosis.WINDOWS, 'arms': loop_diagnosis.ARMS,
            'extra_visits': loop_diagnosis.EXTRA_VISITS,
            'block_visits': {w['name']: loop_diagnosis.block_visits(w) for w in loop_diagnosis.WINDOWS},
            'teacher_state_cache': 'NOT_PRESENT_IN_R5_R6_ASSETS',
            'eligibility': {'min_recoveries': loop_diagnosis.MIN_RECOVERIES,
                            'min_mean_target_logp_delta': loop_diagnosis.MIN_MEAN_TARGET_LOGP_DELTA,
                            'min_relative_delta': loop_diagnosis.MIN_RELATIVE_DELTA},
            'optimizer_updates': 0, 'generation_requests': 0}


def diagnose_row(model, row, adapter, window, decode, return_logits=False,
                 theta=11158840.0):  # pinned model RoPE base; toy tests inject their own
    """One teacher-forced row through the normal and one-extra-visit paths."""
    import torch
    import fast_moe
    import kv_generate
    ids = list(row['ids']) + list(row['response_ids'])
    targets = torch.tensor(ids[row['start']:], device=model.emb.device, dtype=torch.long)
    packed = model.emb[torch.tensor(ids, device=model.emb.device)].contiguous()
    initial = decode(packed, model.emb_kind).reshape(1, len(ids), -1)
    routes = {}
    context = {'visit': None, 'block': None}

    def experts(mlp, value):
        if context['visit'] in ('first', 'second') and hasattr(mlp, 'router'):
            import torch.nn.functional as F
            flat = value.reshape(-1, mlp.router.shape[1])
            probabilities = F.linear(flat.float(), mlp.router).sigmoid()
            selected = (probabilities + mlp.bias).topk(8, dim=-1, sorted=False).indices
            routes[(context['visit'], context['block'])] = selected.detach().cpu()
        return fast_moe.grouped_moe(mlp, value, decode)

    def forward(index, value, visit):
        context['visit'], context['block'] = visit, index
        hook = None if adapter is None or index not in b01_worker.LAYERS else lambda p: adapter(index, p)
        return kv_generate.prefill_block(block=model.blocks[index], x=value, hook=hook,
                                         theta=theta, experts=experts)[0]

    started = time.monotonic()
    with torch.no_grad():
        x = initial
        h0 = None
        for index in range(window['end'] + 1):
            if index == window['start']:
                h0 = x
            x = forward(index, x, 'first' if index >= window['start'] else 'prefix')
        h1 = x
        recurrent = h1
        for index in range(window['start'], window['end'] + 1):
            recurrent = forward(index, recurrent, 'second')
        h2 = recurrent
        normal, other = h1, h2
        for index in range(window['end'] + 1, len(model.blocks)):
            normal = forward(index, normal, 'normal_rest')
            other = forward(index, other, 'recurrent_rest')
        normal_logits = model.logits(model.norm(normal))
        recurrent_logits = model.logits(model.norm(other))
    metrics = loop_diagnosis.position_metrics(h0, h1, h2, normal_logits, recurrent_logits,
                                              targets, row['start'])
    overlaps = []
    for index in range(window['start'], window['end'] + 1):
        first, second = routes.get(('first', index)), routes.get(('second', index))
        if first is None or second is None:
            continue
        overlap = (first.unsqueeze(-1) == second.unsqueeze(-2)).any(-1).float().mean(-1)
        overlaps.append(overlap[row['start'] - 1:-1])
    route_overlap = torch.cat(overlaps) if overlaps else None
    summary = loop_diagnosis.summarize_row(metrics, route_overlap)
    summary.update(seconds=time.monotonic() - started, **loop_diagnosis.block_visits(window))
    raw = {name: value.detach().cpu() for name, value in metrics.items()}
    raw.update(h0=h0[:, row['start'] - 1:-1].half().cpu(),
               h1=h1[:, row['start'] - 1:-1].half().cpu(),
               h2=h2[:, row['start'] - 1:-1].half().cpu(), targets=targets.cpu())
    if return_logits:
        return summary, raw, normal_logits
    return summary, raw


def generation_probe(model, row, adapter, window, decode, score, check):
    """A tiny normal/recurrent free-generation pair for an eligible window only."""
    import analyze_run
    import loop_generation
    normal = loop_generation.greedy(model, row['ids'], adapter, b01_worker.LAYERS, window, decode,
                                    b01_worker.EOS, 32, recurrent=False, check=check)
    recurrent = loop_generation.greedy(model, row['ids'], adapter, b01_worker.LAYERS, window, decode,
                                       b01_worker.EOS, 32, recurrent=True, check=check)
    normal_score, recurrent_score = score(row, normal['generated_ids']), score(row, recurrent['generated_ids'])
    difference = analyze_run.first_difference(normal, recurrent)
    def metrics(result, scored):
        return {'chrfpp': scored['chrfpp'], 'generated_tokens': len(result['generated_ids']),
                'generated_ids_sha256': __import__('kv_generate').digest_ids(result['generated_ids']),
                'hypothesis_sha256': scored['hypothesis_sha256'],
                'digit_multiset_diff': scored['digit_multiset_diff'],
                'min_top2_margin': min(result['top2_margins']) if result['top2_margins'] else None,
                'eos': result['eos'], 'capped': result['capped'], 'seconds': result['seconds']}
    record = {'window': window['name'], 'direction': row['direction'], 'group': row['group'],
              'token_record_sha256': row['token_record_sha256'],
              'normal': metrics(normal, normal_score), 'recurrent': metrics(recurrent, recurrent_score),
              'paired_chrfpp_delta': recurrent_score['chrfpp'] - normal_score['chrfpp'],
              'complete_pair': normal['eos'] and recurrent['eos'] and not normal['capped'] and not recurrent['capped'],
              'first_difference': difference}
    raw = {'window': window['name'], 'group': row['group'], 'reference': row['reference'],
           'normal': normal_score['hypothesis'], 'recurrent': recurrent_score['hypothesis'],
           'normal_ids': normal['generated_ids'], 'recurrent_ids': recurrent['generated_ids']}
    return record, raw


def worker(args):
    """GPU only, inside the shared lease. No optimizer and no Loop KV generation."""
    import torch
    from i60_gguf_linear import decode
    os.umask(0o077)
    l02_worker.assert_pins()
    panel, panel_report = memory_worker.load_panel(args.panel_version)
    state, start = eval_worker.load_checkpoint(args.start_batch, args.start_step)
    recovered = eval_worker.loaded_adapter(state)
    binding = stage2_worker.build_model(args.grouped)
    model = binding['model']
    frozen = binding['frozen_identity']()
    rows = [row for row in panel['rows'] if row['screen']]
    out = ROOT / args.batch
    out.mkdir(mode=0o700, exist_ok=False)
    records, raw_states, off_checks = [], [], []
    try:
        for window in loop_diagnosis.WINDOWS:
            for arm in loop_diagnosis.ARMS:
                adapter = recovered if arm == 'R5' else None
                for index, row in enumerate(rows):
                    stage2_worker.guard(args.batch)()
                    if index == 0:
                        summary, raw, normal_logits = diagnose_row(
                            model, row, adapter, window, decode, return_logits=True)
                        ids = list(row['ids']) + list(row['response_ids'])
                        expected = binding['logits'](binding['hidden'](
                            adapter, torch.tensor(ids, device=model.emb.device), False))
                        difference = float((expected - normal_logits).abs().max())
                        off_checks.append({'window': window['name'], 'arm': arm, 'row': index,
                                           'max_abs_logit_diff': difference})
                        if difference != 0.0:
                            raise RuntimeError('L01 normal path differs from the existing hidden path')
                    else:
                        summary, raw = diagnose_row(model, row, adapter, window, decode)
                    record = {'window': window['name'], 'arm': arm, 'row': index,
                              'group': row['group'], 'direction': row['direction'],
                              'panel': row['panel'], 'family': row['diagnosis']['category'],
                              'token_record_sha256': row['token_record_sha256'], **summary}
                    records.append(record)
                    raw_states.append({'window': window['name'], 'arm': arm, 'row': index,
                                       'token_record_sha256': row['token_record_sha256'], **raw})
                    print(json.dumps({'l01': window['name'], 'arm': arm, 'row': index,
                                      'relative_delta': summary['relative_delta_mean'],
                                      'target_logp_delta': summary['target_logp_delta_mean'],
                                      'recoveries': summary['margin_recoveries'],
                                      'harms': summary['margin_harms']}), flush=True)
        if binding['frozen_identity']() != frozen:
            raise RuntimeError('frozen model drift during L01')
        torch.save({'rows': raw_states, 'panel_sha256': panel_report['panel_sha256'],
                    'start_checkpoint_sha256': start['sha256']}, out / 'states-v100-only.pt')
        aggregates = {}
        for window in loop_diagnosis.WINDOWS:
            for arm in loop_diagnosis.ARMS:
                subset = [r for r in records if r['window'] == window['name'] and r['arm'] == arm]
                aggregates['%s:%s' % (window['name'], arm)] = {
                    'by_direction': loop_diagnosis.aggregate(subset, lambda r: r['direction']),
                    'by_panel': loop_diagnosis.aggregate(subset, lambda r: r['panel']),
                    'by_family': loop_diagnosis.aggregate(subset, lambda r: r['family'])}
        candidates = []
        selection = {}
        for window in loop_diagnosis.WINDOWS:
            subset = [r for r in records if r['window'] == window['name'] and r['arm'] == 'R5']
            by_direction = loop_diagnosis.aggregate(subset, lambda r: r['direction'])
            eligible = [direction for direction, summary in by_direction.items()
                        if loop_diagnosis.l02_eligibility(summary)]
            candidates.extend({'window': window['name'], 'direction': direction} for direction in eligible)
            selection[window['name']] = {'eligible_directions': eligible, 'by_direction': by_direction,
                                         'evidence': window['evidence'],
                                         'teacher_forced_research_gate_only': True}
        generation_records, generation_texts = [], []
        if candidates:
            score = b01_worker.score_factory(b01_worker.load_tokenizer(b01_worker.load_panel()[1]))
            for candidate in candidates:
                eligible_rows = sorted((row for row in rows if row['direction'] == candidate['direction']),
                                       key=lambda row: (row['panel'] != 'dev-c', row['reference_tokens'], row['group']))[:4]
                for row in eligible_rows:
                    record, raw = generation_probe(model, row, recovered,
                                                   next(w for w in loop_diagnosis.WINDOWS
                                                        if w['name'] == candidate['window']),
                                                   decode, score, stage2_worker.guard(args.batch))
                    generation_records.append(record)
                    generation_texts.append(raw)
                    print(json.dumps({'l01_generation': candidate['window'], 'direction': candidate['direction'],
                                      'group': row['group'], 'delta': record['paired_chrfpp_delta']}), flush=True)
        if generation_texts:
            write_new(out / 'generation-v100-only.json', {'rows': generation_texts})
        status = 'L01_COMPLETE_L02_RESEARCH_CANDIDATE' if candidates else 'L01_COMPLETE_NO_L02_CANDIDATE'
        report = {'status': status, 'batch': args.batch, 'source_commit': args.source_commit,
                  'panel_sha256': panel_report['panel_sha256'], 'start_checkpoint': start,
                  'windows': loop_diagnosis.WINDOWS, 'rows': len(rows),
                  'arms': loop_diagnosis.ARMS, 'extra_visits': loop_diagnosis.EXTRA_VISITS,
                  'records': records, 'aggregates': aggregates, 'selection': selection,
                  'normal_path_equivalence': off_checks,
                  'generation_probe': generation_records,
                  'generation_requests': 2 * len(generation_records),
                  'generation_texts_sha256': (l02_worker.sha256_file(out / 'generation-v100-only.json')
                                               if generation_texts else None),
                  'l02_candidates': candidates, 'optimizer_updates': 0,
                  'teacher_state_alignment': 'NOT_MEASURED_NO_TEACHER_HIDDEN_STATE_CACHE',
                  'states_sha256': l02_worker.sha256_file(out / 'states-v100-only.pt'),
                  'scope': memory_worker.SCOPE, 'promotion_eligible': False}
        write_new(out / 'diagnosis.json', report)
        receipt = {'batch': args.batch, 'phase': 'l01', 'source_commit': args.source_commit,
                   'status': status, 'panel_sha256': panel_report['panel_sha256'],
                   'start_checkpoint_sha256': start['sha256'],
                   'diagnosis_sha256': l02_worker.sha256_file(out / 'diagnosis.json'),
                   'rows': len(records), 'l02_candidates': candidates,
                   'normal_path_equivalence': all(c['max_abs_logit_diff'] == 0.0 for c in off_checks),
                   'generation_probe_rows': len(generation_records),
                   'generation_requests': 2 * len(generation_records),
                   'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                              'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
                   'promotion_eligible': False}
        write_new(out / 'worker_receipt.json', receipt)
        print(json.dumps(receipt, sort_keys=True), flush=True)
        return 0
    except Exception:
        (out / 'worker_error.log').write_text(traceback.format_exc(), encoding='utf-8')
        raise


def controller(args):
    os.umask(0o077)
    batch = args.batch
    out = ROOT / batch
    receipt_path = out.with_name(out.name + '.chain_receipt.json')
    claim = out.with_name(out.name + '.controller_claim')
    if any(p.exists() or p.is_symlink() for p in (out, receipt_path, claim)):
        raise SystemExit('run or receipt identity exists; no replay')
    admitted, reasons = b01_worker.lease_admits()
    if not admitted:
        raise SystemExit('GPU or shared locks busy (%s); defer without acquiring' % reasons)
    before = l02_worker.lease_history()
    if b01_worker.used_identity(l02_worker.batch_records(before[1], batch)):
        raise SystemExit('batch identity exists; no replay')
    receipt = {'label': 'MT_PRUNING_R38_R6_1_L01', 'batch': batch, 'phase': 'l01',
               'status': 'CONTROLLER_RESERVED', 'source_commit': args.source_commit}
    with claim.open('x', encoding='utf-8') as handle:
        handle.write(batch + '\n')
    write_new(receipt_path, receipt)
    command = [str(l02_worker.LEASE), 'run', '--holder', HOLDER, '--project', PROJECT,
               '--batch', batch, '--kind', 'gpu', '--max-minutes', str(args.max_minutes),
               '--unit', batch, '--hold-akg-lock', '--', '/usr/bin/timeout', '--signal=TERM',
               '--kill-after=10s', '%ds' % args.timeout_s, str(l02_worker.WORKER_PY_GPU), '-B',
               str(Path(__file__).resolve()), 'worker', '--source-commit', args.source_commit,
               '--version', str(args.version), '--panel-version', str(args.panel_version),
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
                       worker_receipt_sha256=l02_worker.sha256_file(worker_path) if worker_path.is_file() else None,
                       status='CHAIN_TERMINAL' if complete else 'CHAIN_FAILED_NO_REPLAY')
    except Exception as exc:
        receipt.update(return_code=rc if rc is not None else 4, error=type(exc).__name__,
                       reason=str(exc), status='CHAIN_FAILED_NO_REPLAY')
    l02_worker.write_receipt(receipt_path, receipt)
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
            p.add_argument('--max-minutes', type=int, default=150)
            p.add_argument('--timeout-s', type=int, default=8700)
    args = parser.parse_args()
    if args.mode == 'preflight':
        print(json.dumps(preflight(args), sort_keys=True))
        return
    args.batch = BATCH % args.version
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
