"""Generate a B02 arm checkpoint, including a verified checkpoint of an interrupted segment.

This wrapper changes no pinned worker, panel or KV file. It delegates every normal checkpoint
to distill_worker and only supplies the missing-receipt fallback. R2 generation uses a new v2
identity because the earlier v1 generation failed before producing outputs.
"""
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import distill_worker
import l02_worker

GENERATE_TEMPLATE = 'r38-r6-b02-generate-v3-%s-s%03d'
_original = distill_worker.arm_checkpoint


def arm_checkpoint(args):
    source = distill_worker.ROOT / distill_worker.train_batch(args.arm, args.version)
    if (source / 'worker_receipt.json').is_file():
        return _original(args)
    chain_path = source.with_name(source.name + '.chain_receipt.json')
    chain = json.loads(chain_path.read_bytes()) if chain_path.is_file() else {}
    record_path = source / 'run' / 'B01' / ('reload-%03d.json' % args.step)
    checkpoint = source / 'run' / 'B01' / ('%03d.pt' % args.step)
    if (chain.get('phase') != 'train' or chain.get('arm') != args.arm
            or chain.get('status') not in ('CHAIN_TERMINAL', 'CHAIN_FAILED_NO_REPLAY')
            or not record_path.is_file() or not checkpoint.is_file()):
        raise RuntimeError('no ended training segment has this checkpoint: %s %d' % (source.name, args.step))
    record = json.loads(record_path.read_bytes())
    if (record.get('status') != 'VERIFIED' or record.get('step') != args.step
            or record.get('checkpoint_path') != checkpoint.name
            or record.get('checkpoint_sha256') != l02_worker.sha256_file(checkpoint)
            or record.get('optimizer_state_verified') is not True or not record.get('adapter_identity')):
        raise RuntimeError('reload evidence does not match the checkpoint file')
    state = distill_worker.torch_load(checkpoint)
    if state['source_commit'] != chain.get('source_commit') or state['stage_arm'] != args.arm:
        raise RuntimeError('interrupted checkpoint identity mismatch')
    return checkpoint, dict(record, sha256=record['checkpoint_sha256'], source_commit=chain['source_commit'],
                            stage_panel_sha256=state['dataset_manifest_sha256'], batch=source.name)


def controller(args):
    """The B02 controller with this wrapper as the worker, never the original module."""
    os.umask(0o077)
    batch = args.batch
    out = distill_worker.ROOT / batch
    receipt_path = out.with_name(out.name + '.chain_receipt.json')
    claim = out.with_name(out.name + '.controller_claim')
    if any(p.exists() or p.is_symlink() for p in (out, receipt_path, claim)):
        raise SystemExit('run or receipt identity exists; no replay')
    admitted, reasons = distill_worker.b01_worker.lease_admits()
    if not admitted:
        raise SystemExit('GPU or shared locks busy (%s); defer without acquiring' % reasons)
    before = l02_worker.lease_history()
    if distill_worker.b01_worker.used_identity(l02_worker.batch_records(before[1], batch)):
        raise SystemExit('batch identity exists; no replay')
    receipt = {'label': distill_worker.label(args.phase), 'batch': batch, 'phase': args.phase,
               'arm': args.arm, 'status': 'CONTROLLER_RESERVED', 'source_commit': args.source_commit}
    with claim.open('x', encoding='utf-8') as handle:
        handle.write(batch + '\n')
    distill_worker.write_new(receipt_path, receipt)
    command = [str(l02_worker.LEASE), 'run', '--holder', distill_worker.HOLDER,
               '--project', distill_worker.PROJECT, '--batch', batch, '--kind', 'gpu',
               '--max-minutes', str(args.max_minutes), '--unit', batch, '--hold-akg-lock', '--',
               '/usr/bin/timeout', '--signal=TERM', '--kill-after=10s', '%ds' % args.timeout_s,
               str(l02_worker.WORKER_PY_GPU), '-B', str(Path(__file__).resolve()), 'worker',
               '--phase', args.phase, '--source-commit', args.source_commit, '--arm', args.arm,
               '--version', str(args.version), '--panel-version', str(args.panel_version),
               '--step', str(args.step), '--decoder', args.decoder,
               '--start-batch', args.start_batch, '--start-step', str(args.start_step),
               '--stop-after', str(args.stop_after),
               '--resume-from', args.resume_from, '--resume-step', str(args.resume_step)]
    if args.grouped:
        command.append('--grouped')
    rc = None
    try:
        rc = subprocess.run(command).returncode
        release = distill_worker.stage2_worker.fresh_release(batch, before)
        worker_path = out / 'worker_receipt.json'
        complete = rc == 0 and release is not None and worker_path.is_file()
        refusals = None if complete else distill_worker.b01_worker.refused_request(
            batch, before, return_code=rc, release=release, ran=out.exists())
        if refusals:
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            receipt.update(return_code=rc, status='LEASE_REFUSED_RELEASED', lease_refusals=refusals)
            distill_worker.write_new(receipt_path.with_name('%s.lease_refused-%s.json' % (batch, stamp)), receipt)
            receipt_path.unlink()
            claim.unlink()
            print('GPU or shared locks busy; the lease refused before acquisition',
                  file=sys.stderr, flush=True)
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



distill_worker.arm_checkpoint = arm_checkpoint
distill_worker.GENERATE_TEMPLATE = GENERATE_TEMPLATE
distill_worker.controller = controller

if __name__ == '__main__':
    distill_worker.main()
