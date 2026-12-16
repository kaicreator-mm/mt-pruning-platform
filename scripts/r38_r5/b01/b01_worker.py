"""R38-R5 B01 run entry: CPU controller outside the shared V100 lease, GPU worker inside.

Decoupled phases, each with its own no-replay batch and lease:
  train     the 128-step budget, fixed probe and verified checkpoint every 32 steps;
            may start explicitly from a verified checkpoint of the same configuration,
            including one left by an interrupted chain (then under a new batch identity)
  generate  BASE and/or B01 greedy generation over the same fixed panel, full-prefix or
            with the cached decoder after that decoder passed the token-level check
  kvcheck   token-level equivalence check of the cached decoder against a terminal
            full-prefix run
  moecheck grouped expert dequantization against the pinned forward on the real model
"""
import argparse
import ast
import contextlib
import datetime
import hashlib
import json
import os
import re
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

PANEL = ROOT / 'r38-r5-b01-panel-v14'
# The admission rule of v100_lease.sh `run`, mirrored so that a claim is never written
# while the lease would refuse the request.
LEASE_LOAD_MAX = 6.0                   # 1-minute load average of the 16-core host
LEASE_MIN_FREE_BYTES = 12 * 1024 ** 3
HOLDER = 'mt-r38r5-b01-local'
PROJECT = 'mt-pruning-platform'
LAYERS = (3, 8, 15, 31)
RANK, ALPHA = 8, 16
LR, WEIGHT_DECAY = 0.0001, 0.01
CHECKPOINT_STEPS = (32, 64, 96, 128)
EOS = l02_worker.EOS
WIDTH = l02_worker.WIDTH
BATCHES = {'train': 'r38-r5-b01-train-v6', 'kvcheck': 'r38-r5-b01-kvcheck-v4',
           # R6.1 extends kv_generate with a post-block hook; a new bitwise check covers it.
           'moecheck': 'r38-r6-1-moecheck-v1'}
GENERATE_TEMPLATE = 'r38-r5-b01-generate-v2-s%03d'  # one no-replay identity per checkpoint step
TRAIN_BATCH_PATTERN = re.compile(r'r38-r5-b01-train-v[0-9]+')
# Recovery from an interrupted chain requires byte-identical adapter and model modules and
# an unchanged training part of the driver. Generation code and the resume authentication
# (no arithmetic of a training step; covered by the resume tests) may differ.
TRAINING_CODE = ('adapter.py', 'model.py')
NON_TRAINING_FUNCTIONS = ('generate_panel', 'resume_state')
TRAIN_BATCH = BATCHES['train']
KVCHECK_BATCH = BATCHES['kvcheck']
REFERENCE_GENERATION = 'r38-r5-b01-generate-v1'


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
                      'warmup_steps': b01_steps()['warmup'], 'scheduler': 'cosine',
                      'max_optimizer_steps': b01_steps()['steps'], 'seed': 42},
        'schedule': {'epochs': 4, 'samples_per_epoch': 128,
                     'order': 'epoch 0 keeps the panel order; later epochs are seeded reshuffles',
                     'checkpoint_every': b01_steps()['checkpoint_every']},
        'precision': {'adapter': 'FP32', 'loss': 'FP32', 'optimizer_state': 'FP32'},
        'data_scope': 'ALT110_CORE_LIMITED_TRAIN_EVAL_GROUPS_DEV',
        'promotion_eligible': False,
    }


def b01_steps():
    import b01_driver
    return {'steps': b01_driver.STEPS, 'warmup': b01_driver.WARMUP,
            'checkpoint_every': b01_driver.CHECKPOINT_EVERY}


def make_hidden(model, grouped=False):
    """Full-prefix forward: pristine BASE blocks or four selected Adapter sites.

    With `grouped`, routed blocks dequantize their expert banks once per call
    (fast_moe.grouped_moe); the arithmetic is that of the pinned forward.
    """
    import torch
    import fast_moe
    import kv_generate
    from i60_gguf_linear import decode
    from model import run_blocks

    def rot(z, c, s):
        u, v = z.chunk(2, -1)
        return z * c + torch.cat((-v, u), -1) * s

    def experts(mlp, value):
        return fast_moe.grouped_moe(mlp, value, decode)

    def hidden(adapter, ids, training):
        context = contextlib.nullcontext() if training else torch.no_grad()
        with context:
            packed = model.emb[ids.reshape(-1)].contiguous()
            x = decode(packed, model.emb_kind).reshape(1, -1, WIDTH)
            if not grouped:
                if adapter is None:
                    for block in model.blocks:
                        x = block(x)
                else:
                    x = run_blocks(model.blocks, x, adapter, LAYERS, rot, training=training)
            elif adapter is None:
                for block in model.blocks:
                    x = kv_generate.prefill_block(block, x, None, kv_generate.ROPE_THETA, experts)[0]
            else:
                x = fast_moe.run_blocks(model.blocks, x, adapter, LAYERS, rot, training=training,
                                        decode=decode, block_forward=kv_generate.prefill_block)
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


def reload_evidence(source, step):
    """Checkpoint evidence of an interrupted training chain.

    The driver saves a checkpoint and verifies it by an explicit reload before it trains
    on, so a reload record whose checkpoint hash matches the file on disk authenticates
    that file. Only a chain that has ended with a failure qualifies; a chain that is still
    reserved or running is never resumed from.
    """
    arm = source / 'run' / 'B01'
    record_path, checkpoint = arm / ('reload-%03d.json' % step), arm / ('%03d.pt' % step)
    chain_path = source.with_name(source.name + '.chain_receipt.json')
    chain = json.loads(chain_path.read_bytes()) if chain_path.is_file() else {}
    if (chain.get('phase') != 'train' or chain.get('status') != 'CHAIN_FAILED_NO_REPLAY'
            or not record_path.is_file() or not checkpoint.is_file()):
        raise RuntimeError('no reload evidence from an interrupted chain at step %d' % step)
    record = json.loads(record_path.read_bytes())
    sha256 = sha256_file(checkpoint)
    if (record.get('status') != 'VERIFIED' or record.get('arm') != 'B01' or record.get('step') != step
            or record.get('checkpoint_path') != checkpoint.name
            or record.get('checkpoint_sha256') != sha256
            or record.get('optimizer_state_verified') is not True or not record.get('adapter_identity')):
        raise RuntimeError('reload evidence does not match the checkpoint file')
    return {'step': step, 'path': checkpoint.name, 'sha256': sha256,
            'adapter_identity': record['adapter_identity'], 'reload_verified': True,
            'evidence': 'RELOAD_RECORD_OF_INTERRUPTED_CHAIN',
            'chain_return_code': chain.get('return_code')}, chain['source_commit']


def checkpoint_record(source, step):
    """The verified checkpoint record of training batch `source` at `step`, with the commit
    that trained it: read from the worker receipt of a terminal chain, or from the reload
    evidence of an interrupted one."""
    receipt_path = source / 'worker_receipt.json'
    if not receipt_path.is_file():
        return reload_evidence(source, step)
    receipt = json.loads(receipt_path.read_bytes())
    if receipt.get('phase') != 'train':
        raise RuntimeError('checkpoint source is not a training batch')
    # Rung-1 receipts predate the per-checkpoint list and describe a single 32-step file.
    checkpoints = receipt.get('checkpoints') or [{
        'step': 32, 'path': '32.pt', 'sha256': receipt['checkpoint_sha256'],
        'adapter_identity': receipt['adapter_identity'],
        'reload_verified': receipt.get('reload') == 'VERIFIED'}]
    matches = [c for c in checkpoints if c['step'] == step]
    if len(matches) != 1 or matches[0]['reload_verified'] is not True:
        raise RuntimeError('checkpoint step missing or unverified: %d' % step)
    return dict(matches[0]), receipt['source_commit']


def training_ast(path):
    """The driver module as an AST without its generation function: everything that can
    change a training step, a checkpoint or a resume."""
    tree = ast.parse(path.read_bytes())
    tree.body = [node for node in tree.body
                 if not (isinstance(node, ast.FunctionDef) and node.name in NON_TRAINING_FUNCTIONS)]
    return ast.dump(tree)


def same_training_code(commit):
    """Recovery may only continue a checkpoint with byte-identical training code: the
    adapter and model modules and the training part of the driver are compared with the
    deployed source of the commit that trained the checkpoint."""
    deployed = ROOT / ('r38-r5-b01-source-' + commit[:8]) / 'scripts' / 'r38_r5' / 'b01'
    try:
        return (all(sha256_file(deployed / name) == sha256_file(HERE / name)
                    for name in TRAINING_CODE)
                and training_ast(deployed / 'b01_driver.py') == training_ast(HERE / 'b01_driver.py'))
    except (OSError, SyntaxError):
        return False


def resolved_resume(args):
    """Explicit continuation from a training batch. The checkpoint hash is taken from that
    batch's own records, never from the caller: its worker receipt when the chain ended
    normally, or its reload evidence when the chain was interrupted. Returns the resume
    description and the commit that trained the checkpoint."""
    if not args.resume_from:
        return None, args.source_commit
    source = ROOT / args.resume_from
    record, trained_by = checkpoint_record(source, args.resume_step)
    if trained_by != args.source_commit and not (
            record.get('evidence') == 'RELOAD_RECORD_OF_INTERRUPTED_CHAIN'
            and same_training_code(trained_by)):
        raise RuntimeError('resume source is not a training batch of this source commit')
    return ({'path': source / 'run' / 'B01' / record['path'], 'sha256': record['sha256'],
             'evidence': record.get('evidence', 'WORKER_RECEIPT')}, trained_by)


def worker_train(args, out, preflight, panel):
    import torch
    import b01_driver
    model = build_model()
    adapter = new_adapter('cuda')
    resume, trained_by = resolved_resume(args)
    result = b01_driver.run(
        out / 'run', panel['rows'], adapter, model['hidden'], model['logits'],
        guard=guard_from_lease(args.batch), frozen_identity=model['frozen_identity'],
        expected_frozen=model['frozen_identity'](), eos=EOS, device='cuda',
        lr=LR, weight_decay=WEIGHT_DECAY, source_commit=trained_by,
        dataset_manifest_sha256=preflight['panel_sha256'], training_config=training_config(),
        resume=resume)
    receipt = {
        'batch': args.batch, 'phase': 'train', 'source_commit': trained_by,
        'worker_source_commit': args.source_commit,
        'resumed_from': None if resume is None else dict(
            resume, batch=args.resume_from, step=args.resume_step, path=str(resume['path'])),
        'model_sha256': l02_worker.MODEL_SHA256, 'panel_sha256': preflight['panel_sha256'],
        'training_config_sha256': digest(training_config()),
        'checkpoint_sha256': result['checkpoint_sha256'],
        'adapter_identity': result['final_reload']['adapter_identity'],
        'checkpoints': [{k: c[k] for k in ('step', 'path', 'sha256', 'adapter_identity', 'reload_verified')}
                        for c in result['checkpoints']],
        'start_step': result['start_step'],
        'totals': result['totals'], 'train_seconds': result['train_seconds'],
        'probe': result['probe'], 'reload': result['final_reload']['status'],
        'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                   'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
        'promotion_eligible': False,
    }
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def trained_checkpoint(args):
    """Locate and authenticate the B01 checkpoint that the generation arms must load."""
    source = ROOT / (args.resume_from or TRAIN_BATCH)
    record, trained_by = checkpoint_record(source, args.step)
    checkpoint = source / 'run' / 'B01' / record['path']
    if sha256_file(checkpoint) != record['sha256']:
        raise RuntimeError('training checkpoint drift')
    # The checkpoint belongs to the commit that trained it, which may precede this source.
    return checkpoint, dict(record, source_commit=trained_by)


def validated_kv_decoder(preflight, model):
    """A cached decoder is usable only if the same module passed the token-level check on
    the same model and panel; the check result is read, never assumed."""
    import kv_generate
    path = ROOT / KVCHECK_BATCH / 'kvcheck.json'
    if not path.is_file():
        raise RuntimeError('KV cache has not been validated; use the full-prefix decoder')
    report = json.loads(path.read_bytes())
    module = sha256_file(HERE / 'kv_generate.py')
    if (report['status'] not in ('KV_CACHE_TOKEN_IDENTICAL_ON_PANEL', 'KV_CACHE_DIVERGES_ONLY_AT_TOP2_TIES')
            or report['kv_generate_sha256'] != module
            or report['model_sha256'] != l02_worker.MODEL_SHA256
            or report['panel_sha256'] != preflight['panel_sha256']):
        raise RuntimeError('KV cache validation does not cover this module, model and panel')
    return kv_generate.KVDecoder(model, LAYERS), module


def worker_kvcheck(args, out, preflight, panel):
    """Token-level equivalence check of the cached decoder against a terminal full-prefix run."""
    import torch
    import kv_generate
    model = build_model()
    checkpoint, record = trained_checkpoint(args)
    adapter = new_adapter('cuda')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['adapter_identity'] != record['adapter_identity']:
        raise RuntimeError('validation checkpoint identity mismatch')
    adapter.load_state_dict(state['adapter'], strict=True)
    adapter.eval()
    adapter.requires_grad_(False)
    source = ROOT / args.reference_generation
    reference_receipt = json.loads((source / 'worker_receipt.json').read_bytes())
    if (reference_receipt.get('decoder', 'full') != 'full'
            or reference_receipt['panel_sha256'] != preflight['panel_sha256']
            or reference_receipt['checkpoint_sha256'] != record['sha256']
            or reference_receipt['model_sha256'] != l02_worker.MODEL_SHA256):
        raise RuntimeError('reference generation is not the matching full-prefix run')
    rows = panel['rows']['generation']
    reference = {arm: {} for arm in ('BASE', 'B01')}
    for arm in reference:
        for index, row in enumerate(rows):
            result = json.loads((source / arm / ('gen-%02d.result.json' % index)).read_bytes())
            if result['token_record_sha256'] != row['token_record_sha256'] or result.get('decoder', 'full') != 'full':
                raise RuntimeError('reference row identity mismatch')
            reference[arm][row['token_record_sha256']] = result['generated_ids_sha256']

    def check():
        guard_from_lease(args.batch)()

    def full_logits(candidate, ids):
        with torch.no_grad():
            tokens = torch.tensor(ids, device='cuda', dtype=torch.long)
            return model['logits'](model['hidden'](candidate, tokens, False)[:, -1:])

    # The shortest row of each direction: my-zh is panel row 0, zh-my is panel row 8.
    probe = {'BASE': [0, 8], 'B01': [0, 8]}
    started = time.monotonic()
    report = kv_generate.validate_decoder(
        kv_generate.KVDecoder(model['model'], LAYERS), rows, reference,
        adapters={'BASE': None, 'B01': adapter}, full_logits=full_logits, eos=EOS,
        check=check, probe=probe, probe_steps=args.probe_steps)
    report.update(
        batch=args.batch, source_commit=args.source_commit,
        kv_generate_sha256=sha256_file(HERE / 'kv_generate.py'),
        model_sha256=l02_worker.MODEL_SHA256, panel_sha256=preflight['panel_sha256'],
        reference_generation=args.reference_generation, checkpoint_sha256=record['sha256'],
        probe_rows=probe, probe_steps=args.probe_steps, wall_seconds=time.monotonic() - started,
        promotion_eligible=False)
    write_new(out / 'kvcheck.json', report)
    receipt = {
        'batch': args.batch, 'phase': 'kvcheck', 'source_commit': args.source_commit,
        'status': report['status'], 'arms': report['arms'],
        'divergences': report['divergences'],
        'logit_probe_steps': len(report['logit_probes']),
        'max_abs_logit_diff': max((p['max_abs_logit_diff'] for p in report['logit_probes']), default=None),
        'kv_generate_sha256': report['kv_generate_sha256'],
        'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                   'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
        'promotion_eligible': False,
    }
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def worker_moecheck(args, out, preflight, panel):
    """On-GPU check that grouped expert dequantization reproduces the pinned forward and
    the adapter gradients, with the wall time of one micro-sample for each path."""
    import torch
    from response_ce import response_ce
    model = build_model()
    checkpoint, record = trained_checkpoint(args)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['adapter_identity'] != record['adapter_identity']:
        raise RuntimeError('validation checkpoint identity mismatch')

    def micro(hidden, row):
        guard_from_lease(args.batch)()
        adapter = new_adapter('cuda')
        adapter.load_state_dict(state['adapter'], strict=True)
        ids = torch.tensor(row['ids'], device='cuda', dtype=torch.long)
        torch.cuda.synchronize()
        started = time.monotonic()
        loss = response_ce(hidden(adapter, ids, True), ids, row['start'], model['logits'],
                           chunk=8, training=True)
        loss.backward()
        torch.cuda.synchronize()
        gradients = {name: p.grad.detach().float().cpu().clone()
                     for name, p in adapter.named_parameters()}
        return float(loss), gradients, time.monotonic() - started

    # `build_model` returns the binding dictionary; make_hidden takes the raw model.
    pinned, grouped = model['hidden'], make_hidden(model['model'], grouped=True)
    records = []
    status = 'GROUPED_MOE_BITWISE_EQUAL_TO_PINNED'
    for index, row in enumerate(panel['rows']['train'][:args.moe_samples]):
        reference, candidate = micro(pinned, row), micro(grouped, row)
        same_loss = reference[0] == candidate[0]
        same_gradients = all(torch.equal(reference[1][name], candidate[1][name]) for name in reference[1])
        worst = max(float((reference[1][name] - candidate[1][name]).abs().max()) for name in reference[1])
        if not (same_loss and same_gradients):
            status = 'GROUPED_MOE_DIFFERS_FROM_PINNED_DO_NOT_USE'
        records.append({
            'index': index, 'direction': row['direction'],
            'token_record_sha256': row['token_record_sha256'], 'tokens': len(row['ids']) - row['start'],
            'pinned_loss': reference[0], 'grouped_loss': candidate[0], 'same_loss': same_loss,
            'same_gradients': same_gradients, 'max_gradient_abs_diff': worst,
            'pinned_seconds': reference[2], 'grouped_seconds': candidate[2],
            'memory_mib': {'allocated': torch.cuda.max_memory_allocated() >> 20,
                           'reserved': torch.cuda.max_memory_reserved() >> 20}})
        print(json.dumps(records[-1]), flush=True)
    report = {
        'status': status, 'batch': args.batch, 'source_commit': args.source_commit,
        'fast_moe_sha256': sha256_file(HERE / 'fast_moe.py'),
        'kv_generate_sha256': sha256_file(HERE / 'kv_generate.py'),
        'model_sha256': l02_worker.MODEL_SHA256, 'panel_sha256': preflight['panel_sha256'],
        'checkpoint_sha256': record['sha256'], 'records': records,
        'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                   'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
        'promotion_eligible': False}
    write_new(out / 'moecheck.json', report)
    receipt = dict(report, records=len(records),
                   mean_pinned_seconds=sum(r['pinned_seconds'] for r in records) / len(records),
                   mean_grouped_seconds=sum(r['grouped_seconds'] for r in records) / len(records))
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def worker_generate(args, out, preflight, panel):
    import torch
    import b01_driver
    model = build_model()
    tokenizer = load_tokenizer(preflight)
    score = score_factory(tokenizer)
    checkpoint, record = trained_checkpoint(args)
    guard = guard_from_lease(args.batch)

    def check():
        guard()

    cache, kv_module = None, None
    if args.decoder == 'kv':
        cache, kv_module = validated_kv_decoder(preflight, model['model'])

    summary = {}
    for arm in args.arms:
        adapter = None
        if arm == 'B01':
            adapter = new_adapter('cuda')
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if (state['adapter_identity'] != record['adapter_identity']
                    or state['source_commit'] != record['source_commit']
                    or state['dataset_manifest_sha256'] != preflight['panel_sha256']):
                raise RuntimeError('checkpoint identity mismatch')
            adapter.load_state_dict(state['adapter'], strict=True)
            adapter.eval()
            adapter.requires_grad_(False)
        started = time.monotonic()
        records = b01_driver.generate_panel(
            panel['rows']['generation'], adapter, model['hidden'], model['logits'], score,
            check=check, frozen_identity=model['frozen_identity'], eos=EOS, device='cuda',
            target=out / arm, name=arm, cache=cache)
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
        'checkpoint_sha256': record['sha256'], 'checkpoint_step': args.step,
        'checkpoint_source': args.resume_from or TRAIN_BATCH,
        'checkpoint_source_commit': record['source_commit'],
        'checkpoint_evidence': record.get('evidence', 'WORKER_RECEIPT'),
        'decoder': args.decoder,
        'kv_generate_sha256': kv_module, 'arms': summary,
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
    elif args.phase == 'generate':
        receipt = worker_generate(args, out, preflight, panel)
    elif args.phase == 'moecheck':
        receipt = worker_moecheck(args, out, preflight, panel)
    else:
        receipt = worker_kvcheck(args, out, preflight, panel)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0


def lease_admits():
    """Whether the shared lease would admit a GPU batch right now, by the lease's own
    signals: GPU memory and apps, the lease state and the lock files, MT units and
    processes, the host load and free disk. No claim is written while it would refuse."""
    out = subprocess.run([str(l02_worker.LEASE), 'status'], capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        return False, 'lease status failed'
    state = l02_worker.parse_legacy_json(out.stdout.strip().splitlines()[0])
    reasons = []
    if state.get('lease') is not None:
        reasons.append('lease held')
    if not state.get('locks_all_free'):
        reasons.append('shared locks busy')
    if state.get('gpu_used_mib') != 0:
        reasons.append('GPU memory busy')
    if state.get('gpu_compute_apps') != 0:
        reasons.append('GPU apps busy')
    if state.get('mt_active_units'):
        reasons.append('MT wave active')
    if state.get('mt_procs') != 0:
        reasons.append('MT processes active')
    if float(state.get('load1') or 0) >= LEASE_LOAD_MAX:
        reasons.append('host load busy')
    if int(state.get('free_bytes') or 0) < LEASE_MIN_FREE_BYTES:
        reasons.append('disk guard')
    return not reasons, ', '.join(reasons)


def used_identity(records):
    """Lease-history records that show a batch identity has been used: an acquire means the
    worker started. A refused request never ran and does not use the identity."""
    return [record for record in records if record.get('event') == 'acquire']


def refused_request(batch, before, *, return_code, release, ran):
    """Refusals in the lease history when the lease turned a request down before it acquired
    anything: its refusal exit code, no release and no run directory, and not one acquire
    of the batch since the request. None for anything that ran or failed for another reason."""
    if return_code != 75 or release is not None or ran:
        return None
    _, prefix = before
    _, raw = l02_worker.lease_history()
    records = l02_worker.batch_records(raw[len(prefix):] if raw.startswith(prefix) else b'', batch)
    if used_identity(records):
        return None
    # A lock held by someone else leaves no record; an acquire always leaves one.
    return records or [{'event': 'LEASE_BUSY_UNRECORDED'}]


def controller(args):
    os.umask(0o077)
    batch = args.batch
    out = ROOT / batch
    receipt_path = out.with_name(out.name + '.chain_receipt.json')
    claim = out.with_name(out.name + '.controller_claim')
    if any(p.exists() or p.is_symlink() for p in (out, receipt_path, claim)):
        raise SystemExit('run or receipt identity exists; no replay')
    admitted, reasons = lease_admits()
    if not admitted:
        raise SystemExit('GPU or shared locks busy (%s); defer without acquiring' % reasons)
    before = l02_worker.lease_history()
    if used_identity(l02_worker.batch_records(before[1], batch)):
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
               '--source-commit', args.source_commit, '--arms', ','.join(args.arms),
               '--decoder', args.decoder, '--step', str(args.step),
               '--resume-from', args.resume_from, '--resume-step', str(args.resume_step),
               '--train-batch', args.train_batch,
               '--reference-generation', args.reference_generation,
               '--probe-steps', str(args.probe_steps), '--moe-samples', str(args.moe_samples)]
    try:
        rc = subprocess.run(command).returncode
        release = fresh_release(batch, before)
        worker_path = out / 'worker_receipt.json'
        complete = rc == 0 and release is not None and worker_path.is_file()
        refusals = None if complete else refused_request(
            batch, before, return_code=rc, release=release, ran=out.exists())
        if refusals:
            # The lease turned the request down before anything ran: keep that record and
            # free the identity, so a waiting queue may ask again.
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            receipt.update(return_code=rc, status='LEASE_REFUSED_RELEASED', lease_refusals=refusals)
            write_new(receipt_path.with_name('%s.lease_refused-%s.json' % (batch, stamp)), receipt)
            receipt_path.unlink()
            claim.unlink()
            print('GPU or shared locks busy; the lease refused the request before acquisition',
                  file=sys.stderr, flush=True)
            return 75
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


def resolve_batch(args):
    """The no-replay identity of a run: fixed per phase, except that a training run which
    explicitly continues an interrupted chain takes a new identity of the same family."""
    if not args.train_batch:
        return GENERATE_TEMPLATE % args.step if args.phase == 'generate' else BATCHES[args.phase]
    if (args.phase != 'train' or not args.resume_from
            or not TRAIN_BATCH_PATTERN.fullmatch(args.train_batch)):
        raise SystemExit('a batch override is only for a training run that resumes a checkpoint')
    return args.train_batch


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--phase', required=True,
                       choices=('train', 'generate', 'kvcheck', 'moecheck'))
        p.add_argument('--source-commit', required=True)
        p.add_argument('--arms', default='BASE,B01')
        p.add_argument('--decoder', default='full', choices=('full', 'kv'))
        p.add_argument('--step', type=int, default=CHECKPOINT_STEPS[-1], choices=CHECKPOINT_STEPS)
        p.add_argument('--resume-from', default='')
        p.add_argument('--resume-step', type=int, default=0, choices=(0,) + CHECKPOINT_STEPS[:-1])
        # A training run that continues an interrupted chain needs a fresh identity.
        p.add_argument('--train-batch', default='')
        p.add_argument('--reference-generation', default=REFERENCE_GENERATION)
        p.add_argument('--probe-steps', type=int, default=12)
        p.add_argument('--moe-samples', type=int, default=2)
        if name == 'controller':
            p.add_argument('--max-minutes', type=int, default=175)
            p.add_argument('--timeout-s', type=int, default=10200)
    args = parser.parse_args()
    args.batch = resolve_batch(args)
    args.arms = [a for a in args.arms.split(',') if a]
    if args.phase == 'train':
        args.arms = []
        if bool(args.resume_from) != bool(args.resume_step):
            raise SystemExit('resume needs both a source batch and a checkpoint step')
        if args.decoder != 'full':
            raise SystemExit('training does not take a decoder')
    elif args.phase in ('kvcheck', 'moecheck'):
        args.arms = []
        if args.decoder != 'full' or args.resume_step:
            raise SystemExit('validation phases take no decoder and no resume step')
    elif args.decoder == 'kv' and args.arms != ['BASE', 'B01']:
        # A cached run must measure its own control: ties resolve differently per decoder.
        raise SystemExit('cached generation needs the BASE and B01 arms in one lease')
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
            (ROOT / args.batch / 'worker_error.log').write_text(tb, encoding='utf-8')
        except OSError:
            pass
        print(tb, flush=True)
        raise SystemExit(4)


if __name__ == '__main__':
    main()
