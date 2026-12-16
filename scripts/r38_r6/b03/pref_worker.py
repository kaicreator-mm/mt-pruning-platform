"""R38-R6 B03 run entry: CPU controller outside the shared V100 lease, GPU worker inside.

Phases, each one no-replay batch:
  panel      CPU. The preference panel: the reference rows of the frozen stage panel, each
             with a corrupted twin (contrast_rows.py), built from a lexicon record.
  preflight  CPU. The panel, an arm's schedule and the start, checked against the real files.
  reference  GPU. The start model's log-probability of every chosen and rejected translation
             (the DPO reference and the margin targets), in one pass.
  train      GPU. One arm for 128 updates from the R6 current model, inheriting its optimizer.
  generate   GPU. BASE and the arm's checkpoint on the fixed 16-row panel.

`panel` and `preflight` run directly. The GPU phases run through the controller, which claims
the batch identity and starts the worker inside the lease.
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
from types import SimpleNamespace

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
R5 = HERE.parents[1] / 'r38_r5' / 'b01'
for _p in (HERE, HERE.parent / 'b01', HERE.parent / 'b02', R5):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import b01_worker  # sets up the pinned bridge paths and the shared lease worker
import l02_worker
import stage2_worker

ARMS = ('ce', 'margin', 'dpo')
CODE = {'ce': 'c1', 'margin': 'm2', 'dpo': 'p3'}
PHASES = ('reference', 'train', 'generate')
# The same holder as the B01 stage, so its lease guard and release check apply unchanged.
HOLDER = stage2_worker.HOLDER
PROJECT = 'mt-pruning-platform'
PANEL_BATCH = 'r38-r6-b03-panel-v%d'
REFERENCE_BATCH = 'r38-r6-b03-reference-v%d'
STAGE_PANEL_VERSION = 1            # the frozen stage panel whose reference rows are the chosen rows
TRAIN_BATCH = {'ce': 'r38-r6-b03-c1-ce-v%d', 'margin': 'r38-r6-b03-m2-margin-v%d',
               'dpo': 'r38-r6-b03-p3-dpo-v%d'}
# The R6 current model is the R5 candidate or the checkpoint of an arm of the B01 stage or of B02.
START_ARMS = {'r38-r6-b01-a1-uniform': 'uniform', 'r38-r6-b01-a2-curriculum': 'curriculum',
              'r38-r6-b02-k1-teacher': 'teacher', 'r38-r6-b02-r2-reference': 'reference',
              'r38-r6-b02-s3-selected': 'selected', 'r38-r6-b02-m4-mixed': 'mixed'}
GENERATE_TEMPLATE = 'r38-r6-b03-generate-v1-%s-s%03d'
UPDATES, INTERVAL, SEED = 128, 64, 42
DIRECTIONS = ('my-zh', 'zh-my')
SOURCES = ('contrast_rows.py', 'pref_rows.py', 'pref_driver.py', 'pref_worker.py')
PANEL_STATUS = 'R38_R6_B03_PANEL_PASS'
DEFAULT_LEXICON = '/home/cc/mt-ops/b03-lexicon-v1.json'
write_new, torch_load = stage2_worker.write_new, stage2_worker.torch_load


def checkpoints(start_step):
    """The checkpoint steps of an arm that starts from step `start_step`."""
    return tuple(range(start_step + INTERVAL, start_step + UPDATES + 1, INTERVAL))


def train_batch(arm, version):
    return TRAIN_BATCH[arm] % version


def generate_batch(arm, step):
    return GENERATE_TEMPLATE % (CODE[arm], step)


def label(phase):
    return 'MT_PRUNING_R38_R6_B03_' + phase.upper()


def load_panel(version):
    out = ROOT / (PANEL_BATCH % version)
    preflight = json.loads((out / 'preflight.json').read_bytes())
    if preflight['status'] != PANEL_STATUS:
        raise RuntimeError('B03 panel preflight not passed')
    if l02_worker.sha256_file(out / 'panel.json') != preflight['panel_sha256']:
        raise RuntimeError('B03 panel drift')
    for name, expected in preflight['source_hashes'].items():
        if l02_worker.sha256_file(HERE / name) != expected:
            raise RuntimeError('B03 source drift: ' + name)
    import pref_rows
    panel = json.loads((out / 'panel.json').read_bytes())
    pref_rows.validate_panel(panel)
    return panel, preflight


def start_of(args):
    """The R6 current model an arm starts from, with the identities it is checked against.

    An R5 checkpoint carries the R5 training configuration and the R5 data manifest; the
    checkpoint of an arm of B01 or B02 carries that arm, the configuration of its stage and
    the panel it was trained on."""
    batch, step = args.start_batch, args.start_step
    if batch.startswith('r38-r5-b01-train-v'):
        checkpoint, record = b01_worker.trained_checkpoint(SimpleNamespace(resume_from=batch, step=step))
        if record['step'] != step:
            raise RuntimeError('the start is not the checkpoint it names')
        _, preflight = b01_worker.load_panel()
        start = {'path': checkpoint, 'sha256': record['sha256'], 'step': step,
                 'training_config_sha256': b01_worker.digest(b01_worker.training_config()),
                 'dataset_manifest_sha256': preflight['panel_sha256']}
    else:
        family, _, version = batch.rpartition('-v')
        if family not in START_ARMS or not version.isdigit():
            raise RuntimeError('the start is not the R5 candidate or a checkpoint of an R6 arm: %s' % batch)
        source = ROOT / batch
        trained = json.loads((source / 'worker_receipt.json').read_bytes())
        matches = [c for c in trained['checkpoints'] if c['step'] == step] if trained.get('phase') == 'train' \
            and trained.get('arm') == START_ARMS[family] else []
        if len(matches) != 1 or matches[0].get('reload_verified') is not True:
            raise RuntimeError('the start is not a verified checkpoint of that arm: %s %d' % (batch, step))
        checkpoint = source / 'run' / 'B01' / matches[0]['path']
        record = dict(matches[0], source_commit=trained['source_commit'])
        start = {'path': checkpoint, 'sha256': record['sha256'], 'step': step,
                 'training_config_sha256': trained['stage_config_sha256'],
                 'dataset_manifest_sha256': trained.get('b02_panel_sha256') or trained['stage_panel_sha256'],
                 'stage_arm': trained['arm']}
    # The commit that trained the checkpoint, which is not this run's commit.
    start['source_commit'] = record['source_commit']
    return start, record


def load_reference(version):
    """The reference pass, bound to its chain receipt."""
    source = ROOT / (REFERENCE_BATCH % version)
    chain = json.loads(source.with_name(source.name + '.chain_receipt.json').read_bytes())
    receipt = json.loads((source / 'worker_receipt.json').read_bytes())
    if (chain.get('status') != 'CHAIN_TERMINAL'
            or chain.get('worker_receipt_sha256') != l02_worker.sha256_file(source / 'worker_receipt.json')):
        raise RuntimeError('the reference pass is not a complete chain')
    reference = json.loads((source / 'reference.json').read_bytes())
    if l02_worker.sha256_file(source / 'reference.json') != receipt['reference_sha256']:
        raise RuntimeError('reference pass drift')
    return reference, {'batch': source.name, 'reference_sha256': receipt['reference_sha256'],
                       'receipt_sha256': chain['worker_receipt_sha256']}


def resolve_batch(args):
    if args.phase == 'reference':
        return REFERENCE_BATCH % args.version
    if args.phase == 'train':
        return train_batch(args.arm, args.version)
    if args.phase == 'generate':
        return generate_batch(args.arm, args.step)
    raise SystemExit('unknown phase')


def worker_panel(args):
    """CPU: build and freeze the preference panel. No lease, no GPU."""
    import contrast_rows
    import pref_rows
    os.umask(0o077)
    out = ROOT / (PANEL_BATCH % args.version)
    if out.exists():
        raise SystemExit('B03 panel identity exists; no replay')
    panel, preflight = b01_worker.load_panel()
    stage, stage_preflight = stage2_worker.load_stage_panel(STAGE_PANEL_VERSION)
    tokenizer = b01_worker.load_tokenizer(preflight)
    lexicon = json.loads(Path(args.lexicon).read_bytes())
    pairs, rejected, summary = contrast_rows.build_pairs(
        stage['rows']['train'], lexicon['rules'], tokenizer, seed=SEED)
    built = pref_rows.build(stage, stage_preflight['panel_sha256'], panel, pairs, rejected, summary,
                            contrast_rows.lexicon_sha256(args.lexicon))
    pref_rows.validate_panel(built)
    if ([r['token_record_sha256'] for r in built['rows']['generation']]
            != [r['token_record_sha256'] for r in panel['rows']['generation']]
            or built['b03']['pairs'] == 0):
        raise SystemExit('the panel does not carry the fixed generation rows, or has no pair')
    out.mkdir(mode=0o700)
    write_new(out / 'panel.json', built)
    report = {
        'status': PANEL_STATUS, 'source_commit': args.source_commit,
        'panel_sha256': l02_worker.sha256_file(out / 'panel.json'),
        'r5_panel_sha256': preflight['panel_sha256'], 'stage_panel_sha256': stage_preflight['panel_sha256'],
        'lexicon_sha256': built['b03']['lexicon_sha256'], 'lexicon_version': lexicon.get('version'),
        'b03': built['b03'], 'promotion_eligible': False,
        'source_hashes': {name: l02_worker.sha256_file(HERE / name) for name in SOURCES}}
    write_new(out / 'preflight.json', report)
    print(json.dumps({k: report[k] for k in ('status', 'panel_sha256', 'lexicon_sha256')}, sort_keys=True))
    print(json.dumps(report['b03'], sort_keys=True))
    return 0


def resume_of(args):
    """The verified checkpoint that a later segment of an arm continues from (as in B01):
    the reload record of an ended segment of the same arm and source must match the file."""
    source = ROOT / args.resume_from
    family = train_batch(args.arm, 1).rsplit('-v', 1)[0]
    step = args.resume_step
    arm_dir = source / 'run' / 'B01'
    record_path, checkpoint = arm_dir / ('reload-%03d.json' % step), arm_dir / ('%03d.pt' % step)
    chain_path = source.with_name(source.name + '.chain_receipt.json')
    chain = json.loads(chain_path.read_bytes()) if chain_path.is_file() else {}
    if (not source.name.startswith(family + '-v') or source.name == args.batch
            or chain.get('phase') != 'train' or chain.get('arm') != args.arm
            or chain.get('status') not in ('CHAIN_TERMINAL', 'CHAIN_FAILED_NO_REPLAY')
            or chain.get('source_commit') != args.source_commit
            or not record_path.is_file() or not checkpoint.is_file()):
        raise RuntimeError('no ended segment of this arm and source to resume from')
    record = json.loads(record_path.read_bytes())
    sha256 = l02_worker.sha256_file(checkpoint)
    if (record.get('status') != 'VERIFIED' or record.get('arm') != 'B01' or record.get('step') != step
            or record.get('checkpoint_path') != checkpoint.name
            or record.get('checkpoint_sha256') != sha256
            or record.get('optimizer_state_verified') is not True or not record.get('adapter_identity')):
        raise RuntimeError('reload evidence does not match the checkpoint file')
    return {'batch': source.name, 'step': step, 'path': checkpoint, 'sha256': sha256,
            'arm': args.arm, 'evidence': 'RELOAD_RECORD_OF_ENDED_SEGMENT', 'chain_status': chain['status']}


def arm_settings(args, start):
    """An arm's configuration, and the reference pass it needs (None for plain CE)."""
    import pref_driver
    if args.arm == 'ce':
        return pref_driver.config('ce'), None, None
    reference, bound = load_reference(args.reference_version)
    # The reference pass belongs to the preference panel, not to the start model's R5
    # training manifest. The start checkpoint has its own separate identity check.
    preference_panel_sha256 = load_panel(args.panel_version)[1]['panel_sha256']
    if reference['panel_sha256'] != preference_panel_sha256 or (
            reference['start_checkpoint_sha256'] != start['sha256']
            or reference['start_step'] != start['step']):
        raise RuntimeError('the reference pass was measured under another panel or start')
    return pref_driver.config(args.arm, reference.get('margin_targets')), reference, bound


def stage2_driver_load(adapter, start, args, model):
    """The start checkpoint loaded into a fresh adapter with its optimizer, through the
    stage's own identity check (the same call the training segment makes)."""
    import stage2_driver
    return stage2_driver.load_start(
        adapter, start['path'], expected_sha256=start['sha256'], expected_step=start['step'],
        stage1_config_sha256=start['training_config_sha256'],
        stage1_dataset_sha256=start['dataset_manifest_sha256'], source_commit=args.source_commit,
        model_identity=model['frozen_identity'](), lr=b01_worker.LR,
        weight_decay=b01_worker.WEIGHT_DECAY, start_source_commit=start.get('source_commit'),
        start_stage_arm=start.get('stage_arm'))


def worker_reference(args, out):
    """GPU: the start model on every chosen and rejected translation of the panel."""
    import torch
    import pref_driver
    panel, preflight = load_panel(args.panel_version)
    start, record = start_of(args)
    model = stage2_worker.build_model(args.grouped)

    def check():
        stage2_worker.guard(args.batch)()

    adapter, _, _ = stage2_driver_load(b01_worker.new_adapter('cuda'), start, args, model)
    adapter.eval()
    adapter.requires_grad_(False)
    started = time.monotonic()
    reference = pref_driver.reference_pass(
        panel, adapter, model['hidden'], model['logits'], guard=check, device='cuda')
    reference.update(panel_sha256=preflight['panel_sha256'], start_checkpoint_sha256=record['sha256'],
                     start_step=start['step'], start_batch=args.start_batch, batch=args.batch,
                     seconds=time.monotonic() - started,
                     by_chosen={entry['chosen']: entry for entry in reference['pairs']})
    pref_driver.validate_reference(reference, panel, record['sha256'])
    write_new(out / 'reference.json', reference)
    receipt = {
        'batch': args.batch, 'phase': 'reference', 'source_commit': args.source_commit,
        'model_sha256': l02_worker.MODEL_SHA256, 'panel_sha256': preflight['panel_sha256'],
        'start_step': start['step'], 'start_checkpoint_sha256': record['sha256'],
        'start_batch': args.start_batch, 'start_written_by': start['source_commit'][:8],
        'reference_sha256': l02_worker.sha256_file(out / 'reference.json'),
        'pairs': len(reference['pairs']), 'margin_targets': reference['margin_targets'],
        'summary': reference['summary'], 'grouped_experts': args.grouped,
        'seconds': reference['seconds'],
        'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                   'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
        'promotion_eligible': False}
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def worker_train(args, out):
    """GPU: one segment of an arm of the preference stage."""
    import torch
    import pref_driver
    import pref_rows
    panel, preflight = load_panel(args.panel_version)
    schedule = pref_rows.schedule(panel, args.arm, seed=SEED)
    start, record = start_of(args)
    resume = resume_of(args) if args.resume_from else None
    settings, reference, bound = arm_settings(args, start)
    model = stage2_worker.build_model(args.grouped)

    def check():
        stage2_worker.guard(args.batch)()

    result = pref_driver.run_preference(
        out / 'run', panel, b01_worker.new_adapter('cuda'), model['hidden'], model['logits'],
        arm=args.arm, schedule=schedule, start=start, guard=check,
        frozen_identity=model['frozen_identity'], expected_frozen=model['frozen_identity'](),
        eos=l02_worker.EOS, device='cuda', lr=b01_worker.LR, weight_decay=b01_worker.WEIGHT_DECAY,
        source_commit=args.source_commit, dataset_manifest_sha256=preflight['panel_sha256'],
        config=settings, reference=reference, stop_after=args.stop_after or None, resume=resume)
    receipt = {
        'batch': args.batch, 'phase': 'train', 'arm': args.arm, 'source_commit': args.source_commit,
        'model_sha256': l02_worker.MODEL_SHA256, 'panel_sha256': start['dataset_manifest_sha256'],
        'stage_panel_sha256': preflight['panel_sha256'],
        'stage_config_sha256': result['stage_config_sha256'],
        'training_config_sha256': result['stage_config_sha256'],
        'grouped_experts': args.grouped, 'config': result['config'],
        'reference_batch': bound['batch'] if bound else None,
        'reference_sha256': bound['reference_sha256'] if bound else None,
        'checkpoint_sha256': result['checkpoint_sha256'],
        'adapter_identity': result['final_reload']['adapter_identity'],
        'checkpoints': [{k: c[k] for k in ('step', 'path', 'sha256', 'adapter_identity', 'reload_verified')}
                        for c in result['checkpoints']],
        'start_step': result['start_step'], 'start_checkpoint_sha256': record['sha256'],
        'segment': result['segment'],
        'resumed_from': {k: resume[k] for k in ('batch', 'step', 'sha256', 'chain_status')} if resume else None,
        'totals': result['totals'], 'train_seconds': result['train_seconds'],
        'probe': result['probe'], 'reload': result['final_reload']['status'],
        'schedule': result['schedule'],
        'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                   'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
        'promotion_eligible': False}
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def arm_checkpoint(args):
    """Locate and authenticate the arm checkpoint that generation must load."""
    source = ROOT / train_batch(args.arm, args.version)
    receipt = json.loads((source / 'worker_receipt.json').read_bytes())
    if receipt.get('phase') != 'train' or receipt.get('arm') != args.arm:
        raise RuntimeError('checkpoint source is not a training batch of this arm')
    matches = [c for c in receipt['checkpoints'] if c['step'] == args.step]
    if len(matches) != 1 or matches[0]['reload_verified'] is not True:
        raise RuntimeError('checkpoint step missing or unverified: %d' % args.step)
    checkpoint = source / 'run' / 'B01' / matches[0]['path']
    if l02_worker.sha256_file(checkpoint) != matches[0]['sha256']:
        raise RuntimeError('arm checkpoint drift')
    return checkpoint, dict(matches[0], source_commit=receipt['source_commit'],
                            stage_panel_sha256=receipt['stage_panel_sha256'], batch=source.name)


def load_arm_checkpoint(args):
    """The arm checkpoint and its saved state for generation, after the identity checks."""
    checkpoint, record = arm_checkpoint(args)
    state = torch_load(checkpoint)
    if (state['adapter_identity'] != record['adapter_identity'] or state['step'] != args.step
            or state['source_commit'] != record['source_commit']
            or state['dataset_manifest_sha256'] != record['stage_panel_sha256']):
        raise RuntimeError('arm checkpoint identity mismatch')
    return checkpoint, record, state


def worker_generate(args, out):
    """GPU: BASE and the arm's checkpoint on the fixed panel, both in this lease."""
    import torch
    import b01_driver
    panel, preflight = b01_worker.load_panel()
    checkpoint, record, state = load_arm_checkpoint(args)
    model = stage2_worker.build_model(args.grouped)
    score = b01_worker.score_factory(b01_worker.load_tokenizer(preflight))

    def check():
        stage2_worker.guard(args.batch)()

    # A cached run measures its own BASE control in the same lease.
    cache = None
    if args.decoder == 'kv':
        cache, _ = b01_worker.validated_kv_decoder(preflight, model['model'])
    summary = {}
    for arm in ('BASE', 'B01'):
        adapter = None
        if arm == 'B01':
            adapter = b01_worker.new_adapter('cuda')
            adapter.load_state_dict(state['adapter'], strict=True)
            adapter.eval()
            adapter.requires_grad_(False)
        started = time.monotonic()
        records = b01_driver.generate_panel(
            panel['rows']['generation'], adapter, model['hidden'], model['logits'], score,
            check=check, frozen_identity=model['frozen_identity'], eos=l02_worker.EOS, device='cuda',
            target=out / arm, name=arm, cache=cache)
        summary[arm] = {
            'rows': len(records), 'eos': sum(r['eos'] for r in records),
            'capped': sum(r['capped'] for r in records),
            'chrfpp_mean': sum(r['chrfpp'] for r in records) / len(records),
            'seconds': time.monotonic() - started,
            'generation_tokens_per_second': (sum(r['generated_tokens'] for r in records)
                                             / sum(r['elapsed_seconds'] for r in records))}
    receipt = {
        'batch': args.batch, 'phase': 'generate', 'arm': args.arm,
        'source_commit': args.source_commit, 'model_sha256': l02_worker.MODEL_SHA256,
        'panel_sha256': preflight['panel_sha256'],
        'checkpoint_sha256': record['sha256'], 'checkpoint_step': args.step,
        'checkpoint_source': record['batch'], 'checkpoint_source_commit': record['source_commit'],
        'decoder': args.decoder,
        'kv_generate_sha256': l02_worker.sha256_file(R5 / 'kv_generate.py') if cache is not None else None,
        'arms': summary, 'grouped_experts': args.grouped,
        'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                   'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
        'promotion_eligible': False}
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def settings_of(arm, reference):
    """An arm's configuration; the margin arm takes its targets from the reference pass, and
    zero targets only where the pass does not exist yet and no target is read (schedules,
    checkpoint identity of the other arms)."""
    import pref_driver
    if arm == 'margin' and reference is None:
        return pref_driver.config('margin', {d: 0.0 for d in DIRECTIONS})
    return pref_driver.config(arm, reference['margin_targets'] if (arm == 'margin' and reference) else None)


def preflight(args):
    """CPU-only check before any lease: the panel validates, every arm's schedule builds, the
    start passes the driver's own identity check, and, once the reference pass exists, it
    belongs to this panel and start. The frozen model is the one thing not rebuilt here, so
    the identity saved in the start checkpoint stands in for it."""
    import b01_driver
    import pref_driver
    import pref_rows
    import stage2_driver
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    panel, report = load_panel(args.panel_version)
    start, record = start_of(args)
    reference = None
    if (ROOT / (REFERENCE_BATCH % args.reference_version)).is_dir():
        reference, bound = load_reference(args.reference_version)
        pref_driver.validate_reference(reference, panel, start['sha256'])
        report['reference'] = dict(bound, margin_targets=reference['margin_targets'])
    schedules = {}
    for arm in ARMS:
        schedule = pref_rows.schedule(panel, arm, seed=SEED)
        settings = settings_of(arm, reference)
        pref_rows.validate_schedule(schedule, panel, arm, settings)
        schedules[arm] = pref_rows.schedule_summary(schedule)
    report.update(status='B03_PREFLIGHT_PASS', source_commit=args.source_commit, schedules=schedules)
    resume = resume_of(args) if args.resume_from else None
    source = resume or start
    identity = torch_load(source['path'])['model_identity']
    _, _, loaded = stage2_driver.load_start(
        b01_worker.new_adapter('cpu'), source['path'], expected_sha256=source['sha256'],
        expected_step=source['step'], stage1_config_sha256=start['training_config_sha256'],
        # A start is bound to the manifest it was trained on, a segment checkpoint to the B03 panel.
        stage1_dataset_sha256=(start['dataset_manifest_sha256'] if resume is None else report['panel_sha256']),
        source_commit=args.source_commit, model_identity=identity, lr=b01_worker.LR,
        weight_decay=b01_worker.WEIGHT_DECAY, stage_arm=None if resume is None else args.arm,
        stage_config_sha256=b01_driver.digest(settings_of(args.arm, reference)),
        start_source_commit=start.get('source_commit'), start_stage_arm=start.get('stage_arm'))
    after = loaded['validation_result']['after']
    report.update(
        start_step=source['step'], start_sha256=source['sha256'][:12], start_batch=args.start_batch,
        start_stage_arm=start.get('stage_arm'), start_written_by=loaded['source_commit'][:8],
        checkpoints=[step for step in checkpoints(args.start_step)],
        probe_in_the_compared_shape=all('weighted_nll' in after['directions'][d] for d in DIRECTIONS))
    # Generation loads what training wrote: every verified checkpoint of this arm and version.
    trained = ROOT / train_batch(args.arm, args.version)
    if (trained / 'worker_receipt.json').is_file():
        receipt = json.loads((trained / 'worker_receipt.json').read_bytes())
        if receipt.get('phase') != 'train' or receipt.get('arm') != args.arm:
            raise RuntimeError('the training batch on disk is not this arm')
        report['checkpoints_for_generation'] = []
        for saved in receipt['checkpoints']:
            step = saved['step']
            _, record_ckpt, state = load_arm_checkpoint(SimpleNamespace(**dict(vars(args), step=step)))
            if not record_ckpt['reload_verified'] or state['stage_arm'] != args.arm:
                raise RuntimeError('a checkpoint of this arm is not verified for generation')
            report['checkpoints_for_generation'].append([step, int(state['stage_updates'])])
    return report


def worker(args):
    os.umask(0o077)
    l02_worker.assert_pins()
    out = ROOT / args.batch
    out.mkdir(mode=0o700, exist_ok=False)
    receipt = {'reference': worker_reference, 'train': worker_train,
               'generate': worker_generate}[args.phase](args, out)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0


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
    receipt = {'label': label(args.phase), 'batch': batch, 'phase': args.phase,
               'arm': '' if args.phase == 'reference' else args.arm,
               'status': 'CONTROLLER_RESERVED', 'source_commit': args.source_commit}
    with claim.open('x', encoding='utf-8') as handle:
        handle.write(batch + '\n')
    write_new(receipt_path, receipt)
    command = [str(l02_worker.LEASE), 'run', '--holder', HOLDER, '--project', PROJECT,
               '--batch', batch, '--kind', 'gpu', '--max-minutes', str(args.max_minutes),
               '--unit', batch, '--hold-akg-lock', '--', '/usr/bin/timeout', '--signal=TERM',
               '--kill-after=10s', '%ds' % args.timeout_s, str(l02_worker.WORKER_PY_GPU), '-B',
               str(Path(__file__).resolve()), 'worker', '--phase', args.phase,
               '--source-commit', args.source_commit, '--arm', args.arm,
               '--version', str(args.version), '--panel-version', str(args.panel_version),
               '--reference-version', str(args.reference_version),
               '--step', str(args.step), '--decoder', args.decoder,
               '--start-batch', args.start_batch, '--start-step', str(args.start_step),
               '--stop-after', str(args.stop_after),
               '--resume-from', args.resume_from, '--resume-step', str(args.resume_step),
               '--lexicon', args.lexicon]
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
            # The lease turned the request down before anything ran.
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            receipt.update(return_code=rc, status='LEASE_REFUSED_RELEASED', lease_refusals=refusals)
            write_new(receipt_path.with_name('%s.lease_refused-%s.json' % (batch, stamp)), receipt)
            receipt_path.unlink()
            claim.unlink()
            print('GPU or shared locks busy; the lease refused the request before acquisition',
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


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('controller', 'worker', 'panel', 'preflight'):
        p = sub.add_parser(name)
        p.add_argument('--phase', default='train', choices=PHASES)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--arm', default='ce', choices=ARMS)
        p.add_argument('--version', type=int, default=1, help='batch identity version')
        p.add_argument('--panel-version', type=int, default=1, help='frozen B03 panel version')
        p.add_argument('--reference-version', type=int, default=1, help='the reference pass version')
        p.add_argument('--step', type=int, default=0, help='generation: a checkpoint of the arm')
        p.add_argument('--decoder', default='kv', choices=('full', 'kv'))
        p.add_argument('--start-batch', default='r38-r5-b01-train-v8',
                       help='the batch of the R6 current model every arm starts from')
        p.add_argument('--start-step', type=int, default=128, help='its step')
        p.add_argument('--lexicon', default=DEFAULT_LEXICON, help='the lexicon record of the rules')
        # The shared lease is shorter than some runs: an arm may run as segments.
        p.add_argument('--stop-after', type=int, default=0,
                       help='training: end this segment at this update (a checkpoint interval)')
        p.add_argument('--resume-from', default='',
                       help='training: the batch of the earlier segment of this arm')
        p.add_argument('--resume-step', type=int, default=0)
        p.add_argument('--grouped', action='store_true',
                       help='dequantize expert banks once per call (needs the real-model check)')
        if name == 'controller':
            p.add_argument('--max-minutes', default='', help='lease minutes of this phase (a default per phase)')
            p.add_argument('--timeout-s', type=int, default=0, help='worker timeout in seconds (a default per phase)')
    args = parser.parse_args()
    if args.mode == 'panel':
        raise SystemExit(worker_panel(args))
    if args.mode == 'preflight':
        print(json.dumps(preflight(args), sort_keys=True))
        return
    if args.phase != 'train' and (args.stop_after or args.resume_from):
        parser.error('--stop-after and --resume-from belong to the training phase')
    if args.stop_after and args.resume_from:
        parser.error('a resumed segment runs to the end; it does not stop early')
    if args.phase == 'reference' and args.version != args.reference_version:
        parser.error('a reference pass runs under its own version')
    args.batch = resolve_batch(args)
    if args.phase != 'reference':
        steps = checkpoints(args.start_step)
        if args.stop_after and args.stop_after not in steps[:-1]:
            parser.error('the stop is not a checkpoint of an arm from this start')
        if args.resume_from and args.resume_step not in steps[:-1]:
            parser.error('the resume step is not a checkpoint of an arm from this start')
        if args.phase == 'generate' and args.step not in steps:
            parser.error('the step is not a checkpoint of an arm from this start')
    if args.mode == 'controller':
        # Leases per phase: the reference pass is short, training long, generation in between.
        defaults = {'reference': ('45', 2700), 'train': ('170', 9900), 'generate': ('45', 2700)}
        args.max_minutes = args.max_minutes or defaults[args.phase][0]
        args.timeout_s = args.timeout_s or defaults[args.phase][1]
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
