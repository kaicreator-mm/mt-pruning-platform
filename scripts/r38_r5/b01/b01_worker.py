"""R38-R5 B01 run entry: CPU controller outside the shared V100 lease, GPU worker inside.

Two decoupled phases, each with its own no-replay batch and lease:
  train     32 optimizer steps, fixed before/after probes, checkpoint + reload
  generate  BASE and/or B01 greedy generation over the same fixed panel
"""
import argparse
import contextlib
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
OLD = ROOT / 'r38-r3-el03-executable-v7-deadline'
for _p in (HERE, OLD, HERE.parents[1] / 'r38_r4' / 'l02', HERE.parents[1] / 'r32-recovery'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import l02_worker

PANEL = ROOT / 'r38-r5-b01-panel-v1'
HOLDER = 'mt-r38r5-b01-local'
PROJECT = 'mt-pruning-platform'
LAYERS = (3, 8, 15, 31)
RANK, ALPHA = 8, 16
LR, WEIGHT_DECAY = 0.0001, 0.01
EOS = l02_worker.EOS
WIDTH = l02_worker.WIDTH
BATCHES = {'train': 'r38-r5-b01-train-v4', 'generate': 'r38-r5-b01-generate-v1'}
TRAIN_BATCH = BATCHES['train']


def sha256_file(path):
    return l02_worker.sha256_file(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())


def load_panel():
    preflight = json.loads((PANEL / 'preflight.json').read_bytes())
    if preflight['status'] != 'B01_PANEL_PREFLIGHT_PASS':
        raise RuntimeError('panel preflight not passed')
    if sha256_file(PANEL / 'panel.json') != preflight['panel_sha256']:
        raise RuntimeError('panel drift')
    for name, expected in preflight['source_hashes'].items():
        if sha256_file(HERE / name) != expected:
            raise RuntimeError('B01 source drift: ' + name)
    return json.loads((PANEL / 'panel.json').read_bytes()), preflight


def guard_from_lease(batch):
    def guard():
        state = l02_worker.LEASE_DIR / 'lease.json'
        if not state.is_file():
            raise RuntimeError('shared lease state missing')
        lease = l02_worker.parse_legacy_json(state.read_text())
        if lease.get('batch') != batch or lease.get('holder') != HOLDER:
            raise RuntimeError('shared lease held by another batch')
        deadline = datetime.datetime.fromisoformat(lease['deadline_utc'].replace('Z', '+00:00')).timestamp()
        if time.time() > deadline:
            raise RuntimeError('shared lease expired')
    return guard


def fresh_release(batch, before):
    identity, prefix = before
    current_identity, raw = l02_worker.lease_history()
    if (identity is not None and identity != current_identity) or not raw.startswith(prefix):
        return None
    records = l02_worker.batch_records(raw[len(prefix):], batch)
    if len(records) != 2:
        return None
    acquire, release = records
    for record in records:
        if (record.get('holder'), record.get('project'), record.get('kind')) != (HOLDER, PROJECT, 'gpu'):
            return None
    if (acquire.get('event') != 'acquire' or release.get('event') != 'release'
            or not acquire.get('unit') or acquire.get('unit') != release.get('unit')
            or release.get('rc') != 0 or release.get('result') != 'success'
            or release.get('tree_terminated') is not True):
        return None
    return release


def training_config():
    return {
        'base_model_sha256': l02_worker.MODEL_SHA256,
        'adapter': {'type': 'low_rank_residual', 'rank': RANK, 'alpha': ALPHA,
                    'scale': ALPHA / RANK, 'target_modules': ['attention_output'],
                    'layers': list(LAYERS), 'trainable_parameters': 4 * 2 * WIDTH * RANK,
                    'initialization': 'down_random_up_zero'},
        'optimizer': {'name': 'AdamW', 'learning_rate': LR, 'weight_decay': WEIGHT_DECAY,
                      'gradient_clip': 1.0, 'micro_batch_size': 1, 'gradient_accumulation': 4,
                      'warmup_steps': 2, 'scheduler': 'cosine', 'max_optimizer_steps': 32,
                      'seed': 42},
        'precision': {'adapter': 'FP32', 'loss': 'FP32', 'optimizer_state': 'FP32'},
        'data_scope': 'ALT110_CORE_LIMITED_TRAIN_EVAL_GROUPS_DEV',
        'promotion_eligible': False,
    }


def make_hidden(model):
    """Full-prefix forward: pristine BASE blocks or four selected Adapter sites."""
    import torch
    from i60_gguf_linear import decode
    from model import run_blocks

    def rot(z, c, s):
        u, v = z.chunk(2, -1)
        return z * c + torch.cat((-v, u), -1) * s

    def hidden(adapter, ids, training):
        context = contextlib.nullcontext() if training else torch.no_grad()
        with context:
            packed = model.emb[ids.reshape(-1)].contiguous()
            x = decode(packed, model.emb_kind).reshape(1, -1, WIDTH)
            if adapter is None:
                for block in model.blocks:
                    x = block(x)
            else:
                x = run_blocks(model.blocks, x, adapter, LAYERS, rot, training=training)
            return model.norm(x)
    return hidden


def build_model():
    from el03_zero_update import storage
    binding = l02_worker.build_target()
    model = binding['model']
    base = binding['frozen_identity']()
    return {'model': model, 'logits': model.logits, 'hidden': make_hidden(model),
            'frozen_identity': lambda: (base, storage(model))}


def score_factory(tokenizer):
    import l02_eval

    def score(row, new_ids):
        hypothesis = tokenizer.decode(new_ids, skip_special_tokens=True)
        result = l02_eval.score_texts(hypothesis, row['reference'])
        result['hypothesis'] = hypothesis
        return result
    return score


def load_tokenizer(preflight):
    from tokenizers import Tokenizer
    path = Path(preflight['evidence']['tokenizer_host_path']) / 'tokenizer.json'
    if sha256_file(path) != preflight['evidence']['tokenizer_json_sha256']:
        raise RuntimeError('tokenizer drift')
    return Tokenizer.from_file(str(path))


def new_adapter(device):
    import torch
    from adapter import MultiLayerOutputAdapter
    torch.manual_seed(42)
    return MultiLayerOutputAdapter(WIDTH, LAYERS, rank=RANK, alpha=ALPHA).to(device)


def worker_train(args, out, preflight, panel):
    import torch
    import b01_driver
    model = build_model()
    adapter = new_adapter('cuda')
    result = b01_driver.run(
        out / 'run', panel['rows'], adapter, model['hidden'], model['logits'],
        guard=guard_from_lease(args.batch), frozen_identity=model['frozen_identity'],
        expected_frozen=model['frozen_identity'](), eos=EOS, device='cuda',
        lr=LR, weight_decay=WEIGHT_DECAY, source_commit=args.source_commit,
        dataset_manifest_sha256=preflight['panel_sha256'], training_config=training_config())
    receipt = {
        'batch': args.batch, 'phase': 'train', 'source_commit': args.source_commit,
        'model_sha256': l02_worker.MODEL_SHA256, 'panel_sha256': preflight['panel_sha256'],
        'training_config_sha256': digest(training_config()),
        'checkpoint_sha256': result['checkpoint_sha256'],
        'adapter_identity': result['final_reload']['adapter_identity'],
        'totals': result['totals'], 'train_seconds': result['train_seconds'],
        'probe': result['probe'], 'reload': result['final_reload']['status'],
        'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                   'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
        'promotion_eligible': False,
    }
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def worker_generate(args, out, preflight, panel):
    import torch
    import b01_driver
    model = build_model()
    tokenizer = load_tokenizer(preflight)
    score = score_factory(tokenizer)
    train_out = ROOT / TRAIN_BATCH
    train_receipt = json.loads((train_out / 'worker_receipt.json').read_bytes())
    checkpoint = train_out / 'run' / 'B01' / '32.pt'
    if sha256_file(checkpoint) != train_receipt['checkpoint_sha256']:
        raise RuntimeError('training checkpoint drift')
    guard = guard_from_lease(args.batch)

    def check():
        guard()

    summary = {}
    for arm in args.arms:
        adapter = None
        if arm == 'B01':
            adapter = new_adapter('cuda')
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if (state['adapter_identity'] != train_receipt['adapter_identity']
                    or state['source_commit'] != train_receipt['source_commit']
                    or state['dataset_manifest_sha256'] != train_receipt['panel_sha256']):
                raise RuntimeError('checkpoint identity mismatch')
            adapter.load_state_dict(state['adapter'], strict=True)
            adapter.eval()
            adapter.requires_grad_(False)
        started = time.monotonic()
        records = b01_driver.generate_panel(
            panel['rows']['generation'], adapter, model['hidden'], model['logits'], score,
            check=check, frozen_identity=model['frozen_identity'], eos=EOS, device='cuda',
            target=out / arm, name=arm)
        summary[arm] = {
            'rows': len(records),
            'eos': sum(r['eos'] for r in records), 'capped': sum(r['capped'] for r in records),
            'chrfpp_mean': sum(r['chrfpp'] for r in records) / len(records),
            'seconds': time.monotonic() - started,
            'generation_tokens_per_second': (sum(r['generated_tokens'] for r in records)
                                             / sum(r['elapsed_seconds'] for r in records)),
        }
    receipt = {
        'batch': args.batch, 'phase': 'generate', 'source_commit': args.source_commit,
        'model_sha256': l02_worker.MODEL_SHA256, 'panel_sha256': preflight['panel_sha256'],
        'checkpoint_sha256': train_receipt['checkpoint_sha256'], 'arms': summary,
        'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                   'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
        'promotion_eligible': False,
    }
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def worker(args):
    os.umask(0o077)
    panel, preflight = load_panel()
    l02_worker.assert_pins()
    out = ROOT / args.batch
    out.mkdir(mode=0o700, exist_ok=False)
    if args.phase == 'train':
        receipt = worker_train(args, out, preflight, panel)
    else:
        receipt = worker_generate(args, out, preflight, panel)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0


def controller(args):
    os.umask(0o077)
    batch = BATCHES[args.phase]
    out = ROOT / batch
    receipt_path = out.with_name(out.name + '.chain_receipt.json')
    claim = out.with_name(out.name + '.controller_claim')
    if any(p.exists() or p.is_symlink() for p in (out, receipt_path, claim)):
        raise SystemExit('run or receipt identity exists; no replay')
    status = l02_worker.lease_status()
    if status['gpu_used_mib'] != 0 or not status['locks_all_free']:
        raise SystemExit('GPU or shared locks busy; defer without acquiring')
    before = l02_worker.lease_history()
    if l02_worker.batch_records(before[1], batch):
        raise SystemExit('batch identity exists; no replay')
    receipt = {'label': 'MT_PRUNING_R38_R5_B01_' + args.phase.upper(),
               'batch': batch, 'phase': args.phase, 'status': 'CONTROLLER_RESERVED',
               'source_commit': args.source_commit}
    with claim.open('x', encoding='utf-8') as handle:
        handle.write(batch + '\n')
    write_new(receipt_path, receipt)
    command = [str(l02_worker.LEASE), 'run', '--holder', HOLDER, '--project', PROJECT,
               '--batch', batch, '--kind', 'gpu', '--max-minutes', str(args.max_minutes),
               '--unit', batch, '--hold-akg-lock', '--', '/usr/bin/timeout', '--signal=TERM',
               '--kill-after=10s', '%ds' % args.timeout_s, str(l02_worker.WORKER_PY_GPU), '-B',
               str(Path(__file__).resolve()), 'worker', '--phase', args.phase,
               '--source-commit', args.source_commit, '--arms', ','.join(args.arms)]
    try:
        rc = subprocess.run(command).returncode
        release = fresh_release(batch, before)
        worker_path = out / 'worker_receipt.json'
        complete = rc == 0 and release is not None and worker_path.is_file()
        receipt.update(return_code=rc, release=release,
                       worker_receipt_sha256=sha256_file(worker_path) if worker_path.is_file() else None,
                       status='CHAIN_TERMINAL' if complete else 'CHAIN_FAILED_NO_REPLAY')
    except Exception as exc:
        complete = False
        receipt.update(return_code=rc if 'rc' in locals() else 4, error=type(exc).__name__,
                       reason=str(exc), status='CHAIN_FAILED_NO_REPLAY')
    l02_worker.write_receipt(receipt_path, receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0 if complete else (receipt['return_code'] or 4)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--phase', required=True, choices=('train', 'generate'))
        p.add_argument('--source-commit', required=True)
        p.add_argument('--arms', default='BASE,B01')
        if name == 'controller':
            p.add_argument('--max-minutes', type=int, default=175)
            p.add_argument('--timeout-s', type=int, default=10200)
    args = parser.parse_args()
    args.batch = BATCHES[args.phase]
    args.arms = [a for a in args.arms.split(',') if a]
    if args.phase == 'train':
        args.arms = []
    elif args.arms not in (['BASE'], ['B01'], ['BASE', 'B01']):
        raise SystemExit('unsupported arm set')
    if args.mode == 'controller':
        raise SystemExit(controller(args))
    try:
        raise SystemExit(worker(args))
    except SystemExit:
        raise
    except Exception:
        tb = traceback.format_exc()
        try:
            (ROOT / BATCHES[args.phase] / 'worker_error.log').write_text(tb, encoding='utf-8')
        except OSError:
            pass
        print(tb, flush=True)
        raise SystemExit(4)


if __name__ == '__main__':
    main()
