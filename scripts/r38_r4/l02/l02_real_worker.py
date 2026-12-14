"""L02 CORE_LIMITED real-fit four-arm training entry.

The controller observes the shared V100 lease and starts one bounded worker.
The worker binds the exact L01 development panel (whose training subset is
shared with M02), pinned Fusion GGUF bridge and matched adapters under the
Owner's explicit 2026-12-15 ALT110 fine-tuning authorization. This is fit-only research, not Fresh, Retention,
independent quality or product qualification.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/cc/.cache/mt-pruning')
OLD = ROOT / 'r38-r3-el03-executable-v7-deadline'
for _p in (HERE, OLD, ROOT / 'r38-r4-w1-loop-v1'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import l02_worker

BATCH = 'r38-r4-l02-real-fit-v4'
OUT = ROOT / BATCH
HOLDER = l02_worker.HOLDER
PROJECT = l02_worker.PROJECT
SEED = 20261211
# The Owner's explicit 2026-12-15 instruction "使用 ALT 数据微调" reauthorizes
# the existing ALT110 CORE_LIMITED panel for this bounded L02 experiment only.
ALT110_NEW_TRAINING_ADMITTED = True
DATA_AUTHORITY = 'OWNER_20261215_USE_ALT_DATA_FINE_TUNE_L02_CORE_LIMITED'


def require_current_data_scope():
    if not ALT110_NEW_TRAINING_ADMITTED:
        raise RuntimeError('DATA_SCOPE_HOLD: ALT110 training is not admitted')
    return DATA_AUTHORITY


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode()


def digest_bytes(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def real_panel():
    """Authenticate historical source/data pins; do not use the stale lease pin."""
    import live_entry as old
    from packed_entry import pin_file
    from technical_worker import fit_only, validate_bundle
    from loop_panel import select, meta
    from tokenizers import Tokenizer

    ticket_path = ROOT / 'r38-r3-el03-v7-7654926551-once-ticket.json'
    ticket = old.validate_ticket(old.read_json(ticket_path))
    stage = Path(ticket['stage'])
    if set(ticket['bundle_files']) != {p.name for p in stage.glob('*.py')}:
        raise ValueError('incomplete staged source manifest')
    for name, expected in ticket['bundle_files'].items():
        pin_file(stage / name, expected)
    for path, expected in ticket['tokenizer_files'].items():
        pin_file(Path(path), expected)
    pin_file(old.WORKER_PYTHON.resolve(), old.WORKER_PYTHON_SHA)
    bundle = ticket['bundle']
    if validate_bundle(bundle) != ticket['bundle_sha256']:
        raise ValueError('bundle identity drift')
    contract, fit = fit_only(bundle['fit_stage'], bundle['fit_source'])
    train, probe, generation, available = select(ROOT, bundle, contract, fit)
    prior_path = ROOT / 'r38-r4-l01-loop-v1-01/worker/panel.json'
    prior = json.loads(prior_path.read_bytes())
    for name, rows in (('train', train), ('probe', probe), ('generation', generation)):
        if [meta(r) for r in rows] != prior[name]:
            raise ValueError('reused development panel drift: ' + name)
    for row in generation:
        row['generation_cap'] = min(192, max(64, len(row['ids']) - row['start'] + 48))
    tokenizer_spec = contract['baseline']['models']['tokenizer']
    tokenizer_path = Path(tokenizer_spec['host_path']) / 'tokenizer.json'
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer_spec['eos_token'] != l02_worker.EOS:
        raise ValueError('EOS identity drift')
    for row in generation:
        reference = tokenizer.decode(row['ids'][row['start']:], skip_special_tokens=True)
        if not reference.strip():
            raise ValueError('empty real reference')
    panel_sha = l02_worker.sha256_file(prior_path)
    identity = {
        'bundle_sha256': ticket['bundle_sha256'],
        'fit_source_sha256': l02_worker.sha256_file(bundle['fit_source']),
        'panel_sha256': panel_sha,
        'panel_reuse': 'EXACT_L01_PANEL_M02_TRAIN_SUBSET_ONLY',
        'eligible_scope': 'CORE_LIMITED',
        'data_authority': require_current_data_scope(),
        'alt110_training_admitted': True,
        'independent_quality': False,
    }
    metadata = {
        'status': 'REAL_FIT_PANEL_METADATA_PASS',
        'dataset_identity': identity,
        'dataset_manifest_sha256': digest_bytes(identity),
        'rows': {name: [meta(r) for r in rows] for name, rows in
                 (('train', train), ('probe', probe), ('generation', generation))},
        'train_tokens': sum(len(r['ids']) - r['start'] for r in train),
        'direction_tokens': {d: sum(len(r['ids']) - r['start'] for r in train
                                    if r['direction'] == d) for d in ('zh-my', 'my-zh')},
        'available_after_prior': available,
        'tokenizer_json_sha256': l02_worker.sha256_file(tokenizer_path),
        'current_lease_sha256': l02_worker.sha256_file(old.LEASE),
        'superseded_lease_pin': old.LEASE_SHA,
    }
    return {'train': train, 'probe': probe, 'generation': generation}, tokenizer, metadata


def worker(args):
    require_current_data_scope()
    import torch
    import l02_eval
    import real_driver
    from el03_zero_update import storage
    from output_adapter import matched_pair

    started = time.monotonic()
    l02_worker.assert_pins()
    rows, tokenizer, panel_metadata = real_panel()
    OUT.mkdir(mode=0o700, exist_ok=False)
    write_new(OUT / 'preflight.json', panel_metadata)
    guard = l02_worker.guard_from_lease(args.batch)
    guard()
    binding = l02_worker.build_target()
    model = binding['model']
    frozen_storage = storage(model)
    base_identity = binding['frozen_identity']()

    def frozen_identity():
        return base_identity, storage(model)

    expected_frozen = frozen_identity()
    nonloop, loop = matched_pair(l02_worker.WIDTH, l02_worker.RANK, SEED)
    adapters = {'NONREPEAT_ADAPTER': nonloop.to(binding['device']),
                'REPEAT_ADAPTER': loop.to(binding['device'])}
    training_config = {
        'model_sha256': l02_worker.MODEL_SHA256,
        'quantization': 'EXISTING_Q4MP_GGUF',
        'frozen_backbone': True,
        'hidden_size': l02_worker.WIDTH,
        'adapter': {'rank': l02_worker.RANK, 'layer': l02_worker.LAYER,
                    'loop_extra_visits': 1, 'zero_initialized_residual': True,
                    'train_router': False, 'dtype': 'FP32_INHERITED'},
        'optimizer': {'name': 'AdamW', 'learning_rate': args.lr,
                      'weight_decay': args.weight_decay,
                      'micro_batch_size': 1, 'gradient_accumulation': 1,
                      'gradient_clip_norm': 1.0, 'state_precision': 'FP32'},
        'loss': {'name': 'RESPONSE_ONLY_CE', 'precision': 'FP32',
                 'retention_weight': 0.0, 'semantic_weight': 0.0, 'kd_weight': 0.0},
        'updates_per_trainable_arm': 12,
        'checkpoint_interval_updates': 4,
        'seed': SEED,
        'max_sequence_length_observed': max(len(r['ids']) for r in rows['train']),
        'generation': {'decoding': 'GREEDY_FULL_PREFIX', 'eos': l02_worker.EOS,
                       'cap_per_row': [r['generation_cap'] for r in rows['generation']]},
        'promotion_eligible': False,
    }

    def score(row, new_ids):
        reference = tokenizer.decode(row['ids'][row['start']:], skip_special_tokens=True)
        result = l02_eval.score_token_ids(tokenizer, new_ids, reference)
        result['hypothesis'] = tokenizer.decode(new_ids, skip_special_tokens=True)
        result['reference'] = reference
        return result

    run_dir = OUT / 'run'
    try:
        result = real_driver.run(
            run_dir, rows, adapters, binding['hidden'], binding['logits'], score,
            guard=guard, frozen_identity=frozen_identity, expected_frozen=expected_frozen,
            eos=binding['eos'], device=binding['device'], lr=args.lr,
            weight_decay=args.weight_decay, source_commit=args.source_commit,
            dataset_manifest_sha256=panel_metadata['dataset_manifest_sha256'],
            training_config=training_config)
        import attribution
        arms = {arm: [json.loads(p.read_text()) for p in
                      sorted((run_dir / arm).glob('gen-*.result.json'))]
                for arm in real_driver.ARMS}
        attr = attribution.analyze(arms)
        write_new(run_dir / 'attribution.json', attr)
        checkpoints = [{'path': str(p.relative_to(run_dir)),
                        'sha256': l02_worker.sha256_file(p)}
                       for p in sorted(run_dir.rglob('*.pt'))]
        write_new(run_dir / 'checkpoints.json',
                  {'checkpoints': checkpoints, 'recovery': 'FINAL_RELOAD_VERIFIED_NO_AUTO_RESUME'})
        if len(checkpoints) != 6:
            raise RuntimeError('checkpoint count')
        memory = {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                  'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20}
        del adapters, nonloop, loop, binding, model
        torch.cuda.empty_cache()
        free_mib = torch.cuda.mem_get_info()[0] >> 20
        receipt = {
            'batch': args.batch,
            'mode': 'gpu',
            'binding': 'w1-target-a196d5a-real-fit',
            'model_sha256': l02_worker.MODEL_SHA256,
            'source_commit': args.source_commit,
            'dataset_manifest_sha256': panel_metadata['dataset_manifest_sha256'],
            'training_config_sha256': digest_bytes(training_config),
            'totals': result['totals'],
            'terminal_status': result['status'],
            'attribution_directions': attr['directions'],
            'promotion_eligible': False,
            'checkpoints': checkpoints,
            'memory': memory,
            'gpu_free_mib_after_free': free_mib,
            'worker_wall_s': round(time.monotonic() - started, 1),
        }
        write_new(OUT / 'worker_receipt.json', receipt)
        print(json.dumps(receipt, sort_keys=True), flush=True)
        return 0
    except Exception as exc:
        write_new(OUT / 'worker_failure.json',
                  {'status': 'FAILED_RETAINED', 'error_type': type(exc).__name__,
                   'reason': str(exc), 'elapsed_seconds': time.monotonic() - started})
        raise


def controller(args):
    require_current_data_scope()
    run_dir = OUT / 'run'
    receipt_path = OUT.with_name(OUT.name + '.chain_receipt.json')
    claim = OUT.with_name(OUT.name + '.controller_claim')
    if any(p.exists() or p.is_symlink() for p in
           (OUT, receipt_path, claim, receipt_path.with_name(receipt_path.name + '.tmp'))):
        raise SystemExit('run or receipt identity exists; no replay')
    status = l02_worker.lease_status()
    if status['gpu_used_mib'] != 0 or not status['locks_all_free']:
        raise SystemExit('GPU or shared locks busy; defer without acquiring')
    before = l02_worker.lease_history()
    if l02_worker.batch_records(before[1], args.batch):
        raise SystemExit('batch identity exists; no replay')
    receipt = {'label': 'MT_PRUNING_R38_R4_L02_REAL_FIT_MATCHED_TRAINING',
               'batch': args.batch, 'mode': 'gpu', 'status': 'CONTROLLER_RESERVED',
               'source_commit': args.source_commit}
    with claim.open('x', encoding='utf-8') as f:
        f.write(args.batch + '\n')
    write_new(receipt_path, receipt)
    command = [str(l02_worker.LEASE), 'run', '--holder', HOLDER,
               '--project', PROJECT, '--batch', args.batch, '--kind', 'gpu',
               '--max-minutes', str(args.max_minutes), '--unit', args.batch,
               '--hold-akg-lock', '--', '/usr/bin/timeout', '--signal=TERM',
               '--kill-after=10s', '%ds' % args.timeout_s,
               str(l02_worker.WORKER_PY_GPU), '-B', str(Path(__file__).resolve()),
               'worker', '--batch', args.batch, '--source-commit', args.source_commit,
               '--lr', str(args.lr), '--weight-decay', str(args.weight_decay)]
    try:
        rc = subprocess.run(command).returncode
        release = l02_worker.fresh_release(args.batch, 'gpu', before)
        worker_receipt = json.loads((OUT / 'worker_receipt.json').read_bytes())
        terminal = json.loads((run_dir / 'terminal.json').read_text())
        complete = (rc == 0 and release is not None
                    and worker_receipt['terminal_status'] == 'DEVELOPMENT_TERMINAL'
                    and terminal['status'] == 'DEVELOPMENT_TERMINAL'
                    and worker_receipt['totals'] == terminal['totals']
                    and worker_receipt['promotion_eligible'] is False)
        receipt.update(return_code=rc, release=release,
                       worker_receipt_sha256=l02_worker.sha256_file(OUT / 'worker_receipt.json'),
                       status='CHAIN_TERMINAL' if complete else 'CHAIN_FAILED_NO_REPLAY')
    except Exception as exc:
        complete = False
        receipt.update(return_code=rc if 'rc' in locals() else 4,
                       error=type(exc).__name__, reason=str(exc),
                       status='CHAIN_FAILED_NO_REPLAY')
    l02_worker.write_receipt(receipt_path, receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0 if complete else (receipt['return_code'] or 4)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='phase', required=True)
    for name in ('controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--batch', default=BATCH)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--lr', type=float, default=0.0001)
        p.add_argument('--weight-decay', type=float, default=0.01)
        if name == 'controller':
            p.add_argument('--max-minutes', type=int, default=180)
            p.add_argument('--timeout-s', type=int, default=10500)
    args = parser.parse_args()
    os.umask(0o077)
    if args.batch != BATCH:
        raise SystemExit('fixed no-replay batch identity')
    if args.phase == 'controller':
        raise SystemExit(controller(args))
    try:
        raise SystemExit(worker(args))
    except SystemExit:
        raise
    except Exception:
        import traceback
        tb = traceback.format_exc()
        try:
            (OUT / 'worker_error.log').write_text(tb, encoding='utf-8')
        except OSError:
            pass
        print(tb, flush=True)
        raise SystemExit(4)


if __name__ == '__main__':
    main()
