"""R38-R7 shared lease controller. Torch-free: the controller runs under the system Python.

The same no-replay, fresh-release and lease protocol as the R6.1 workers: a batch identity
is claimed once, the GPU work runs inside the shared V100 lease as its own transient unit,
and the chain receipt records exactly one acquire and one release.
"""
import datetime
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent / 'r38_r6_1') not in sys.path:
    sys.path.insert(0, str(HERE.parent / 'r38_r6_1'))

import memory_worker as mw


def admitted_worker_command(worker_file, batch, source_commit, forwarded):
    """The worker must accept exactly the arguments the controller forwards and must resolve
    the batch the controller reserved. Checked before any lease or claim: an argument defect
    must not consume a batch identity (r38-r7-b02-profile-v1 did)."""
    spec = importlib.util.spec_from_file_location('_r7_forwarded_worker', worker_file)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    parsed = worker.build_parser().parse_args(['worker', '--source-commit', source_commit] + forwarded)
    resolved = worker.resolve_batch(parsed)
    if resolved != batch:
        raise SystemExit('the worker would write batch %s; the controller reserved %s' % (resolved, batch))


def controller(args, worker_file, label, phase, worker_args):
    """Run one bounded GPU batch under the shared lease and write its chain receipt."""
    os.umask(0o077)
    batch = args.batch
    out = mw.ROOT / batch
    receipt_path = out.with_name(out.name + '.chain_receipt.json')
    claim = out.with_name(out.name + '.controller_claim')
    forwarded = [str(item) for item in worker_args(args)]
    admitted_worker_command(worker_file, batch, args.source_commit, forwarded)
    if any(p.exists() or p.is_symlink() for p in (out, receipt_path, claim)):
        raise SystemExit('run or receipt identity exists; no replay')
    admitted, reasons = mw.b01_worker.lease_admits()
    if not admitted:
        raise SystemExit('GPU or shared locks busy (%s); defer without acquiring' % reasons)
    before = mw.l02_worker.lease_history()
    if mw.b01_worker.used_identity(mw.l02_worker.batch_records(before[1], batch)):
        raise SystemExit('batch identity exists; no replay')
    receipt = {'label': label, 'batch': batch, 'phase': phase, 'status': 'CONTROLLER_RESERVED',
               'source_commit': args.source_commit}
    with claim.open('x', encoding='utf-8') as handle:
        handle.write(batch + '\n')
    mw.write_new(receipt_path, receipt)
    command = [str(mw.l02_worker.LEASE), 'run', '--holder', mw.stage2_worker.HOLDER,
               '--project', mw.stage2_worker.PROJECT, '--batch', batch, '--kind', 'gpu',
               '--max-minutes', str(args.max_minutes), '--unit', batch, '--hold-akg-lock', '--',
               '/usr/bin/timeout', '--signal=TERM', '--kill-after=10s', '%ds' % args.timeout_s,
               str(mw.l02_worker.WORKER_PY_GPU), '-B', str(Path(worker_file).resolve()), 'worker',
               '--source-commit', args.source_commit] + forwarded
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


def worker_shell(args, run, out_name):
    """Create the batch directory, run `run(args, out)`, and keep a traceback on failure."""
    os.umask(0o077)
    mw.l02_worker.assert_pins()
    out = mw.ROOT / out_name
    out.mkdir(mode=0o700, exist_ok=False)
    try:
        receipt = run(args, out)
    except Exception:
        import traceback
        (out / 'worker_error.log').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    if not (out / 'worker_receipt.json').is_file():
        # the controller reads the file, not the standard output: without it a finished batch
        # counts as failed (r38-r7-a03-kvcheck-v2 did)
        mw.write_new(out / 'worker_receipt.json', receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0
