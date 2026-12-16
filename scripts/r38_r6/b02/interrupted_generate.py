"""Generate a B02 arm checkpoint, including a verified checkpoint of an interrupted segment.

This wrapper changes no pinned worker, panel or KV file. It delegates every normal checkpoint
to distill_worker and only supplies the missing-receipt fallback. R2 generation uses a new v2
identity because the earlier v1 generation failed before producing outputs.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import distill_worker
import l02_worker

GENERATE_TEMPLATE = 'r38-r6-b02-generate-v2-%s-s%03d'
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
    return checkpoint, dict(record, source_commit=chain['source_commit'],
                            stage_panel_sha256=state['dataset_manifest_sha256'], batch=source.name)


distill_worker.arm_checkpoint = arm_checkpoint
distill_worker.GENERATE_TEMPLATE = GENERATE_TEMPLATE

if __name__ == '__main__':
    distill_worker.main()
