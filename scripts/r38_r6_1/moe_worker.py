"""R38-R6.1 grouped-MoE check wrapper with a worker path of its own.

The R5 worker file and its panel-pinned hash stay unchanged. This process and the worker it
launches both use the R6.1 identity, so the controller cannot fall back to the old v4 report.
"""
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / 'r38_r5' / 'b01', HERE.parent / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import b01_worker
import l02_worker

MOECHECK_BATCH = 'r38-r6-1-moecheck-v3'
b01_worker.BATCHES['moecheck'] = MOECHECK_BATCH


def controller(args):
    os.umask(0o077)
    batch = args.batch
    out = b01_worker.ROOT / batch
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
    receipt = {'label': 'MT_PRUNING_R38_R6_1_MOECHECK', 'batch': batch, 'phase': 'moecheck',
               'status': 'CONTROLLER_RESERVED', 'source_commit': args.source_commit}
    with claim.open('x', encoding='utf-8') as handle:
        handle.write(batch + '\n')
    b01_worker.write_new(receipt_path, receipt)
    command = [str(l02_worker.LEASE), 'run', '--holder', b01_worker.HOLDER, '--project', b01_worker.PROJECT,
               '--batch', batch, '--kind', 'gpu', '--max-minutes', str(args.max_minutes),
               '--unit', batch, '--hold-akg-lock', '--', '/usr/bin/timeout', '--signal=TERM',
               '--kill-after=10s', '%ds' % args.timeout_s, str(l02_worker.WORKER_PY_GPU), '-B',
               str(Path(__file__).resolve()), 'worker', '--phase', args.phase,
               '--source-commit', args.source_commit, '--arms', ','.join(args.arms),
               '--decoder', args.decoder, '--step', str(args.step),
               '--resume-from', args.resume_from, '--resume-step', str(args.resume_step),
               '--train-batch', args.train_batch,
               '--reference-generation', args.reference_generation,
               '--probe-steps', str(args.probe_steps), '--moe-samples', str(args.moe_samples)]
    try:
        rc = subprocess.run(command).returncode
        release = b01_worker.fresh_release(batch, before)
        worker_path = out / 'worker_receipt.json'
        complete = rc == 0 and release is not None and worker_path.is_file()
        refusals = None if complete else b01_worker.refused_request(
            batch, before, return_code=rc, release=release, ran=out.exists())
        if refusals:
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            receipt.update(return_code=rc, status='LEASE_REFUSED_RELEASED', lease_refusals=refusals)
            b01_worker.write_new(receipt_path.with_name('%s.lease_refused-%s.json' % (batch, stamp)), receipt)
            receipt_path.unlink()
            claim.unlink()
            print('GPU or shared locks busy; the lease refused before acquisition', file=sys.stderr, flush=True)
            return 75
        receipt.update(return_code=rc, release=release,
                       worker_receipt_sha256=l02_worker.sha256_file(worker_path) if worker_path.is_file() else None,
                       status='CHAIN_TERMINAL' if complete else 'CHAIN_FAILED_NO_REPLAY')
    except Exception as exc:
        receipt.update(return_code=rc if 'rc' in locals() else 4, error=type(exc).__name__,
                       reason=str(exc), status='CHAIN_FAILED_NO_REPLAY')
    l02_worker.write_receipt(receipt_path, receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0 if receipt['status'] == 'CHAIN_TERMINAL' else (receipt['return_code'] or 4)


# b01_worker.main parses the same arguments, but its controller must launch this wrapper.
b01_worker.controller = controller

if __name__ == '__main__':
    b01_worker.main()
