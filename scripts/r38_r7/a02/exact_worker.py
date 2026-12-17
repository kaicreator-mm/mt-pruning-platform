"""R38-R7 A02: measure whether a padded decode step makes cached and full-prefix agree.

Stage one compares untraced cached and full-prefix logits under three runtime settings: the
new position repeated so that no product of a decode step sees one row; the same with
one-row expert batches also repeated in the MoE of both paths, for two repeat counts. When
the remaining difference stays inside the tie epsilon, stage two repeats the R6.1 memory
qualification unchanged (seven configurations, four rows, 24 steps, tie epsilon 0.25) with
that runtime. The controller is torch-free; no weight or tolerance changes.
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
for _p in (HERE, HERE.parents[1] / 'r38_r6_1'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import memory_worker as mw
from localize_worker import CANDIDATE_CONFIGURATIONS, logits_record, shape_stage

EXACT_BATCH = 'r38-r7-a02-exact-check-v%d'
LABEL = 'MT_PRUNING_R38_R7_A02_EXACT_CHECK'
MAX_STEPS = 16
CHECK_STEPS = mw.CHECK_STEPS
QUALIFY_MODE = 'padded_all_8'
# mode: (rows the new position is repeated to, one-row expert batches repeated in both paths)
MODES = {'padded_decode': (2, False), 'padded_all_2': (2, True), 'padded_all_8': (8, True)}
# (name, adapter, memory arm); zero_adapter is checked against off_base as in the R6.1 check.
CONFIGURATIONS = (('off_base', 'off', None), ('zero_adapter', 'zero', None),
                  ('off_recovered', 'recovered', None), ('prompt_base', 'off', 'prompt'),
                  ('prompt_recovered', 'recovered', 'prompt'), ('source_base', 'off', 'source'),
                  ('source_recovered', 'recovered', 'source'))
ACCEPTED = mw.ACCEPTED
SCOPE = 'R38_R7_DEVELOPMENT_ONLY_RUNTIME_DIAGNOSIS'


def resolve_batch(args):
    return EXACT_BATCH % args.version


def summarize(steps, new):
    diverged = next((s for s in steps if not s['argmax_equal']), None)
    return {'steps_compared': len(steps), 'shared_tokens': len(new),
            'argmax_equal_all': diverged is None,
            'first_divergence': None if diverged is None else {
                k: diverged[k] for k in ('step', 'cached_margin', 'full_prefix_margin')},
            'max_abs_logit_diff': max((s['max_abs_logit_diff'] for s in steps), default=None),
            'exact_all': bool(steps) and all(s['max_abs_logit_diff'] == 0.0 for s in steps)}


def qualifies(stage_one, mode, tie_epsilon):
    """The qualification stage runs only when every remaining difference is inside the tie epsilon."""
    rows = [item for item in stage_one if item['mode'] == mode]
    return bool(rows) and all(item['argmax_equal_all'] for item in rows) and all(
        item['max_abs_logit_diff'] is not None and item['max_abs_logit_diff'] <= tie_epsilon
        for item in rows)


def exact(args, out):
    """GPU: padded versus ordinary decode, then the R6.1 qualification with the padded runtime."""
    import torch
    import kv_generate
    import exact_runtime
    panel, panel_report = mw.load_panel(args.panel_version)
    state, start = mw.eval_worker.load_checkpoint(args.start_batch, args.start_step)
    adapters = {'off': None, 'zero': mw.b01_worker.new_adapter('cuda').eval().requires_grad_(False),
                'recovered': mw.eval_worker.loaded_adapter(state)}
    memory = mw.load_memory('cuda')
    model = mw.stage2_worker.build_model(args.grouped)['model']
    decode, _ = mw.model_extras()
    rows = mw.check_rows(panel['rows'])
    layers, eos = mw.b01_worker.LAYERS, mw.b01_worker.EOS
    started = time.monotonic()

    def check():
        mw.stage2_worker.guard(args.batch)()

    def residuals(arm, row):
        """(residual for the cached decoder, fresh residual for each full-prefix pass)."""
        decision = {'enabled': True, 'reason': 'real_row_config_check'} if arm else {
            'enabled': False, 'reason': 'memory_off'}
        cached = (mw.residual_for_rows(memory, arm, [row], {row['token_record_sha256']: decision})
                  if arm == 'source' else mw.residual_for(memory, arm, row, decision))
        return cached, (lambda: mw.residual_for(memory, arm, row, decision))

    def compare(runtime, name, adapter_kind, arm, index, max_steps):
        """Step both paths of one runtime on the shared prefix; stop at the first disagreement."""
        row = rows[index]
        cached_residual, full_factory = residuals(arm, row)
        adapter = adapters['recovered' if adapter_kind else 'off']
        prompt = list(row['ids'][:row['start']])
        decoder = runtime.decoder(model, layers, cached_residual)
        z = decoder.prefill(prompt, adapter)
        new, steps = [], []
        for step in range(max_steps):
            check()
            reference = runtime.full_logits(model, prompt + new, adapter, layers, full_factory(),
                                            len(prompt))
            record = dict(logits_record(z, reference), step=step, prefix_tokens=len(prompt) + len(new))
            steps.append(record)
            if not record['argmax_equal']:
                break
            token = int(z.argmax(-1))
            new.append(token)
            if token == eos:
                break
            z = decoder.step(token)
        return dict(summarize(steps, new), configuration=name, row=index, direction=row['direction'],
                    steps=steps)

    try:
        stage_one = []
        for mode, (min_rows, padded) in MODES.items():
            runtime = exact_runtime.Runtime(decode, min_rows=min_rows, padded_experts=padded)
            for name, adapter_kind, arm in CANDIDATE_CONFIGURATIONS:
                for index in (0, 1):
                    check()
                    stage_one.append(dict(compare(runtime, name, adapter_kind, arm, index, MAX_STEPS),
                                          mode=mode, min_rows=min_rows, padded_experts=padded))
                    print(json.dumps({'a02_exact': mode, 'configuration': name, 'row': index,
                                      'exact_all': stage_one[-1]['exact_all'],
                                      'argmax_equal_all': stage_one[-1]['argmax_equal_all'],
                                      'max_abs_logit_diff': stage_one[-1]['max_abs_logit_diff']}),
                          flush=True)
        min_rows, padded = MODES[QUALIFY_MODE]
        runtime = exact_runtime.Runtime(decode, min_rows=min_rows, padded_experts=padded)
        run_qualification = qualifies(stage_one, QUALIFY_MODE, kv_generate.TIE_EPSILON)
        stage_two, baseline_ids = [], {}
        if run_qualification:
            for name, adapter_kind, arm in CONFIGURATIONS:
                adapter = adapters[adapter_kind]
                for index, row in enumerate(rows):
                    check()
                    cached_residual, full_factory = residuals(arm, row)
                    reference_ids = runtime.full_greedy(model, row, adapter, layers, full_factory(), eos)
                    if name == 'off_base':
                        baseline_ids[index] = reference_ids
                    if name == 'zero_adapter' and reference_ids != baseline_ids.get(index):
                        raise RuntimeError('zero-initialized R5 Adapter is not BASE on row %d' % index)
                    reference = {name: {row['token_record_sha256']: kv_generate.digest_ids(reference_ids)}}
                    decoder = runtime.decoder(model, layers, cached_residual)

                    def full_logits(candidate, ids, row=row, full_factory=full_factory):
                        return runtime.full_logits(model, ids, candidate, layers, full_factory(),
                                                    len(row['ids']))

                    report = kv_generate.validate_decoder(
                        decoder, [row], reference, adapters={name: adapter}, full_logits=full_logits,
                        eos=eos, check=check, probe={name: [0]}, probe_steps=4)
                    stage_two.append({
                        'configuration': name, 'row': index, 'direction': row['direction'],
                        'status': report['status'], 'arms': report['arms'],
                        'divergences': report['divergences'],
                        'max_abs_logit_diff': max((p['max_abs_logit_diff']
                                                  for p in report['logit_probes']), default=None)})
                    print(json.dumps({'a02_qualify': name, 'row': index, 'status': report['status'],
                                      'max_abs_logit_diff': stage_two[-1]['max_abs_logit_diff']}),
                          flush=True)
        # Whether real fp16 products depend on the number of rows in a call.
        shapes = {}
        for flag in (False, True):
            previous = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = not flag and previous
            try:
                shapes['no_reduced_precision_reduction' if flag else 'default'] = shape_stage(
                    model, decode, len(rows[1]['ids']))
            except Exception as exc:
                shapes['no_reduced_precision_reduction' if flag else 'default'] = {
                    'error': '%s: %s' % (type(exc).__name__, exc)}
            finally:
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = previous
    finally:
        exact_runtime.Runtime.restore()

    passed = bool(stage_two) and all(r['status'] in ACCEPTED for r in stage_two)
    status = ('EXACT_RUNTIME_QUALIFIED' if passed else
              'EXACT_RUNTIME_NOT_QUALIFIED' if stage_two else 'EXACT_RUNTIME_NOT_CLOSE_ENOUGH')
    report = {'status': status, 'batch': args.batch, 'source_commit': args.source_commit,
              'panel_sha256': panel_report['panel_sha256'],
              'start_checkpoint': {k: start[k] for k in ('batch', 'step', 'sha256')},
              'model_sha256': mw.l02_worker.MODEL_SHA256, 'ngram_sha256': mw.NGRAM_SHA256,
              'kv_generate_sha256': mw.l02_worker.sha256_file(mw.R5 / 'kv_generate.py'),
              'fast_moe_sha256': mw.l02_worker.sha256_file(mw.R5 / 'fast_moe.py'),
              'exact_runtime_sha256': mw.l02_worker.sha256_file(HERE / 'exact_runtime.py'),
              'modes': {mode: {'min_rows': m, 'padded_experts': p} for mode, (m, p) in MODES.items()},
              'qualify_mode': QUALIFY_MODE, 'max_steps': MAX_STEPS, 'check_steps': CHECK_STEPS,
              'tie_epsilon': kv_generate.TIE_EPSILON, 'accepted': list(ACCEPTED),
              'stage_one': stage_one, 'stage_two': stage_two, 'qualification_run': run_qualification,
              'shape_dependence': shapes,
              'promotion_eligible': False, 'scope': SCOPE,
              'seconds': time.monotonic() - started,
              'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                         'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20}}
    mw.write_new(out / 'exact-check.json', report)
    receipt = {'batch': args.batch, 'phase': 'exact', 'source_commit': args.source_commit,
               'status': status, 'exact_check_sha256': mw.l02_worker.sha256_file(out / 'exact-check.json'),
               'promotion_eligible': False}
    mw.write_new(out / 'worker_receipt.json', receipt)
    return receipt


def worker(args):
    os.umask(0o077)
    mw.l02_worker.assert_pins()
    out = mw.ROOT / args.batch
    out.mkdir(mode=0o700, exist_ok=False)
    try:
        receipt = exact(args, out)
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
    receipt = {'label': LABEL, 'batch': batch, 'phase': 'exact', 'status': 'CONTROLLER_RESERVED',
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
    for name in ('controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--version', type=int, default=1)
        p.add_argument('--panel-version', type=int, default=1)
        p.add_argument('--start-batch', default='r38-r5-b01-train-v8')
        p.add_argument('--start-step', type=int, default=128)
        p.add_argument('--grouped', action='store_true')
        if name == 'controller':
            p.add_argument('--max-minutes', type=int, default=110)
            p.add_argument('--timeout-s', type=int, default=6300)
    args = parser.parse_args()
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
