"""R38-R6 B01 run entry: CPU controller outside the shared V100 lease, GPU worker inside.

Phases, each one no-replay batch:
  panel       CPU. The stage panel (training rows and pools) from the R5 panel, the K128
              teacher outputs and the difficulty probe.
  difficulty  GPU. Teacher-forced NLL of every stage row under BASE and under the R5
              checkpoint the stage starts from.
  train       GPU. One arm (uniform or curriculum, or a rung of the R38-R5 ladder) for 128
              updates from that checkpoint, inheriting its optimizer state.
  generate    GPU. BASE and the arm's checkpoint on the fixed 16-row panel.

`panel` runs directly. The other phases run through the controller, which claims the batch
identity and starts the worker inside the lease.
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
for _p in (HERE, R5):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import b01_worker  # sets up the pinned bridge paths and the shared lease worker
import l02_worker

HOLDER = 'mt-r38r6-b01-local'
PROJECT = 'mt-pruning-platform'
TEACHER_BATCH = 'r38-r6-a02-teacher-v1'
TEACHER_MODEL_SHA256 = '5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619'
PANEL_BATCH = 'r38-r6-b01-stage-panel-v%d'
DIFFICULTY_BATCH = 'r38-r6-b01-difficulty-v%d'
# `repeat` is a rung of the R38-R5 ladder (the R5 recipe again from an R5 checkpoint); the
# other two arms are the R38-R6 stage. Rung 3 goes from 128 to 256 steps, rung 4 from 256
# to 512 (scripts/r38_r6/b01/stage2_driver.py has both configurations).
TRAIN_BATCH = {'uniform': 'r38-r6-b01-a1-uniform-v%d', 'curriculum': 'r38-r6-b01-a2-curriculum-v%d'}
ARMS = ('uniform', 'curriculum', 'repeat')
GENERATE_TEMPLATE = {'uniform': 'r38-r6-b01-generate-v1-a1-s%03d',
                     'curriculum': 'r38-r6-b01-generate-v1-a2-s%03d'}
START_STEP = 128                       # rung 3, and the stage unless a later checkpoint is the R5 best
R5_STEPS = (128,) + tuple(range(160, 513, 32))     # R5 checkpoints a rung or the stage may start from
RUNG_OF = {128: 3, 256: 4}             # the rungs of the ladder by their start step
RUNG_STARTS = {128: (128, 32), 256: (256, 64)}     # a rung's updates and checkpoint interval
STEPS = tuple(range(160, 513, 32))     # every checkpoint an arm can write
RESUME_STEPS = tuple(range(160, 481, 32))          # every checkpoint but the last of an arm
DIRECTIONS = ('my-zh', 'zh-my')
SOURCES = ('stage2_driver.py', 'stage_rows.py', 'stage2_worker.py')
PANEL_STATUS = 'R38_R6_B01_STAGE_PANEL_PASS'


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())


def torch_load(checkpoint):
    import torch
    return torch.load(checkpoint, map_location='cpu', weights_only=True)


def checkpoints(arm, start_step):
    """The checkpoint steps of an arm that starts from R5 step `start_step`: four for a rung
    of the R5 ladder, two for a stage arm."""
    if arm == 'repeat':
        if start_step not in RUNG_STARTS:
            raise ValueError('no rung of the ladder starts from step %d' % start_step)
        steps, interval = RUNG_STARTS[start_step]
    else:
        steps, interval = 128, 64
    return tuple(range(start_step + interval, start_step + steps + 1, interval))


def rung_start_of(step):
    """The start step of the rung whose checkpoint `step` is, or None for a checkpoint of the
    original R5 chain."""
    for start in RUNG_OF:
        if step in checkpoints('repeat', start):
            return start
    return None


def train_batch(arm, start_step, version):
    """The no-replay identity of a training batch of `arm` from R5 step `start_step`."""
    if arm == 'repeat':
        return 'r38-r5-b01-rung%d-v%d' % (RUNG_OF[start_step], version)
    return TRAIN_BATCH[arm] % version


def label(arm, start_step, phase):
    """The output label of a controller receipt."""
    if arm == 'repeat':
        return 'MT_PRUNING_R38_R5_B01_RUNG%d_%s' % (RUNG_OF[start_step], phase.upper())
    return 'MT_PRUNING_R38_R6_B01_' + phase.upper()


def guard(batch):
    def check():
        state = l02_worker.LEASE_DIR / 'lease.json'
        if not state.is_file():
            raise RuntimeError('shared lease state missing')
        lease = l02_worker.parse_legacy_json(state.read_text())
        if lease.get('batch') != batch or lease.get('holder') != HOLDER:
            raise RuntimeError('shared lease held by another batch')
        deadline = datetime.datetime.fromisoformat(lease['deadline_utc'].replace('Z', '+00:00')).timestamp()
        if time.time() > deadline:
            raise RuntimeError('shared lease expired')
    return check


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


def load_stage_panel(version):
    out = ROOT / (PANEL_BATCH % version)
    preflight = json.loads((out / 'preflight.json').read_bytes())
    if preflight['status'] != PANEL_STATUS:
        raise RuntimeError('stage panel preflight not passed')
    if l02_worker.sha256_file(out / 'panel.json') != preflight['panel_sha256']:
        raise RuntimeError('stage panel drift')
    for name, expected in preflight['source_hashes'].items():
        if l02_worker.sha256_file(HERE / name) != expected:
            raise RuntimeError('stage source drift: ' + name)
    return json.loads((out / 'panel.json').read_bytes()), preflight


def teacher_records(r5_panel_sha256):
    """The K128 teacher's outputs, bound to the same R5 panel and the pinned teacher model."""
    source = ROOT / TEACHER_BATCH
    receipt = json.loads((source / 'worker_receipt.json').read_bytes())
    raw = source / 'teacher-panel-v100-only.json'
    if (receipt['panel_sha256'] != r5_panel_sha256
            or receipt['rows'] != {'dev': 32, 'train': 110}
            or receipt['teacher']['model_sha256'] != TEACHER_MODEL_SHA256):
        raise RuntimeError('teacher panel does not match the R5 panel and the pinned teacher')
    return json.loads(raw.read_bytes())['records'], {
        'batch': TEACHER_BATCH, 'raw_sha256': l02_worker.sha256_file(raw),
        'receipt_sha256': l02_worker.sha256_file(source / 'worker_receipt.json')}


def r5_start(args):
    """The verified R5 checkpoint a stage or a rung starts from, and the identities it is
    checked against. It is a checkpoint of the original chain (the R5 training configuration)
    or, for a later rung, the checkpoint of an earlier rung (the rung's arm and configuration)."""
    import stage2_driver  # the worker side only; the controller never comes here
    checkpoint, record = b01_worker.trained_checkpoint(
        SimpleNamespace(resume_from=args.r5_batch, step=args.r5_step))
    if record['step'] != args.r5_step:
        raise RuntimeError('the start is not the checkpoint it names')
    _, preflight = b01_worker.load_panel()
    # A checkpoint of a rung carries the rung's arm and configuration instead of the R5 ones.
    rung = (rung_start_of(args.r5_step)
            if args.r5_batch.startswith('r38-r5-b01-rung') else None)
    config = stage2_driver.rung_config(rung) if rung else b01_worker.training_config()
    start = {'path': checkpoint, 'sha256': record['sha256'], 'step': args.r5_step,
             'training_config_sha256': b01_worker.digest(config),
             'dataset_manifest_sha256': preflight['panel_sha256'],
             # The commit that trained the checkpoint, which need not be this run's commit.
             'source_commit': record['source_commit']}
    if rung:
        start['stage_arm'] = 'repeat'
    return start, record, preflight


def build_model(grouped):
    """The pinned K64 binding. With `grouped`, expert banks are dequantized once per call,
    which is allowed only after the real-model check of that path passed on this source."""
    from el03_zero_update import storage
    binding = l02_worker.build_target()
    model = binding['model']
    base = binding['frozen_identity']()
    if grouped:
        path = ROOT / b01_worker.BATCHES['moecheck'] / 'moecheck.json'
        if not path.is_file():
            raise RuntimeError('grouped expert path has not been validated')
        report = json.loads(path.read_bytes())
        if (report['status'] != 'GROUPED_MOE_BITWISE_EQUAL_TO_PINNED'
                or report['fast_moe_sha256'] != l02_worker.sha256_file(R5 / 'fast_moe.py')
                or report['kv_generate_sha256'] != l02_worker.sha256_file(R5 / 'kv_generate.py')
                or report['model_sha256'] != l02_worker.MODEL_SHA256):
            raise RuntimeError('grouped expert path validation does not cover this source and model')
    return {'model': model, 'logits': model.logits,
            'hidden': b01_worker.make_hidden(model, grouped=grouped),
            'frozen_identity': lambda: (base, storage(model))}


def worker_panel(args):
    """CPU: freeze the stage panel. No lease, no GPU."""
    import stage_rows
    os.umask(0o077)
    out = ROOT / (PANEL_BATCH % args.version)
    if out.exists():
        raise SystemExit('stage panel identity exists; no replay')
    panel, preflight = b01_worker.load_panel()
    records, teacher = teacher_records(preflight['panel_sha256'])
    _, record, _ = r5_start(args)
    difficulty_dir = ROOT / (DIFFICULTY_BATCH % args.difficulty_version)
    raw = difficulty_dir / 'difficulty.json'
    difficulty = json.loads(raw.read_bytes())
    if (difficulty['checkpoint']['sha256'] != record['sha256']
            or json.loads((difficulty_dir / 'worker_receipt.json').read_bytes())['checkpoint_sha256']
            != record['sha256']):
        raise RuntimeError('difficulty was not measured under the stage start checkpoint')
    stage = stage_rows.build(panel, records, difficulty['rows'])
    out.mkdir(mode=0o700)
    write_new(out / 'panel.json', stage)
    report = {
        'status': PANEL_STATUS, 'source_commit': args.source_commit,
        'panel_sha256': l02_worker.sha256_file(out / 'panel.json'),
        'r5_panel_sha256': preflight['panel_sha256'], 'teacher': teacher,
        'difficulty_batch': difficulty_dir.name,
        'difficulty_sha256': l02_worker.sha256_file(raw),
        'start_checkpoint': {'batch': args.r5_batch or b01_worker.TRAIN_BATCH, 'step': args.r5_step,
                             'sha256': record['sha256']},
        'rows': dict({'train': len(stage['rows']['train'])}, **stage['stage']['pools']),
        'skipped_teacher_outputs': stage['stage']['skipped_teacher_outputs'],
        'bands': stage['stage']['bands'], 'mix': stage['stage']['mix'],
        'promotion_eligible': False,
        'source_hashes': {name: l02_worker.sha256_file(HERE / name) for name in SOURCES}}
    write_new(out / 'preflight.json', report)
    print(json.dumps({k: report[k] for k in ('status', 'panel_sha256', 'rows',
                                              'skipped_teacher_outputs')}, sort_keys=True))
    return 0


def worker_difficulty(args, out):
    """GPU: teacher-forced NLL of every stage row under BASE and under the start checkpoint."""
    import torch
    import b01_driver
    import stage_rows
    panel, preflight = b01_worker.load_panel()
    start, record, _ = r5_start(args)
    records, _ = teacher_records(preflight['panel_sha256'])
    sources = stage_rows.unique_sources(panel['rows']['train'])
    teacher_rows, skipped = stage_rows.teacher_token_rows(sources, records)
    rows = stage_rows.reference_rows(sources) + teacher_rows
    model = build_model(args.grouped)
    state = torch.load(start['path'], map_location='cpu', weights_only=True)
    if state['adapter_identity'] != record['adapter_identity']:
        raise RuntimeError('stage start identity mismatch')
    adapter = b01_worker.new_adapter('cuda')
    adapter.load_state_dict(state['adapter'], strict=True)
    adapter.eval()
    adapter.requires_grad_(False)

    def check():
        guard(args.batch)()

    started = time.monotonic()
    probes = {arm: b01_driver.probe_rows(rows, candidate, model['hidden'], model['logits'], check, 'cuda')
              for arm, candidate in (('base', None), ('start', adapter))}
    result = {}
    for row, base, start_row in zip(rows, probes['base'], probes['start']):
        if not (row['token_record_sha256'] == base['token_record_sha256'] == start_row['token_record_sha256']):
            raise RuntimeError('difficulty row identity mismatch')
        # `nll` is the difficulty under the stage start, which is what the pools are built on.
        result[row['token_record_sha256']] = {
            'direction': row['direction'], 'group': row['group'], 'origin': row['origin'],
            'tokens': len(row['ids']) - row['start'],
            'base_nll': base['nll'], 'start_nll': start_row['nll'], 'nll': start_row['nll']}
    summary = {}
    for direction in DIRECTIONS:
        for origin in stage_rows.ORIGINS:
            subset = [e for e in result.values()
                      if e['direction'] == direction and e['origin'] == origin]
            if subset:
                tokens = sum(e['tokens'] for e in subset)
                summary['%s:%s' % (direction, origin)] = {
                    'rows': len(subset), 'tokens': tokens,
                    'base_nll': sum(e['base_nll'] * e['tokens'] for e in subset) / tokens,
                    'start_nll': sum(e['start_nll'] * e['tokens'] for e in subset) / tokens}
    write_new(out / 'difficulty.json', {
        'rows': result, 'skipped_teacher_outputs': skipped,
        'checkpoint': {'batch': args.r5_batch or b01_worker.TRAIN_BATCH, 'step': args.r5_step,
                       'sha256': record['sha256'], 'adapter_identity': record['adapter_identity']},
        'summary': summary, 'seconds': time.monotonic() - started, 'promotion_eligible': False})
    receipt = {'batch': args.batch, 'phase': 'difficulty', 'source_commit': args.source_commit,
               'model_sha256': l02_worker.MODEL_SHA256, 'panel_sha256': preflight['panel_sha256'],
               'checkpoint_sha256': record['sha256'], 'checkpoint_step': args.r5_step,
               'rows': len(result), 'summary': summary,
               'skipped_teacher_outputs': skipped, 'grouped_experts': args.grouped,
               'seconds': time.monotonic() - started,
               'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                          'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
               'promotion_eligible': False}
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def stage_resume(args):
    """The verified checkpoint that a later segment of an arm continues from.

    The driver verifies each checkpoint by an explicit reload before it trains on, so a
    reload record whose hash matches the file authenticates it. The earlier segment must
    have ended (at its planned stop or with a failure) and come from the same code and
    arm; a segment that is still reserved or running is never resumed from. The driver
    then checks the panel, the stage configuration, the model and the probe itself.
    """
    source = ROOT / args.resume_from
    family = train_batch(args.arm, args.r5_step, 1).rsplit('-v', 1)[0]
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
            'arm': args.arm, 'evidence': 'RELOAD_RECORD_OF_ENDED_SEGMENT',
            'chain_status': chain['status']}


def arm_rows(args):
    """The fixed roles an arm trains on and the preflight they are bound to. Both panels keep
    their rows under a `rows` key; the driver takes the roles themselves. Rung 3 (the repeat
    arm) trains on the R5 panel: the samples of rungs 1 and 2."""
    if args.arm == 'repeat':
        panel, preflight = b01_worker.load_panel()
    else:
        panel, preflight = load_stage_panel(args.panel_version)
    return panel['rows'], preflight


def worker_train(args, out):
    """GPU: one segment of an arm of the continued-training stage."""
    import torch
    import b01_driver
    import stage2_driver
    rows, stage_preflight = arm_rows(args)
    # A rung is the R5 recipe again, the R5 learning rate included.
    config = dict(stage2_driver.rung_config(args.r5_step) if args.arm == 'repeat'
                  else stage2_driver.STAGE)
    start, record, _ = r5_start(args)
    resume = stage_resume(args) if args.resume_from else None
    model = build_model(args.grouped)

    def check():
        guard(args.batch)()

    result = stage2_driver.run_stage(
        out / 'run', rows, b01_worker.new_adapter('cuda'), model['hidden'], model['logits'],
        arm=args.arm, start=start, guard=check,
        frozen_identity=model['frozen_identity'], expected_frozen=model['frozen_identity'](),
        eos=l02_worker.EOS, device='cuda', lr=b01_worker.LR, weight_decay=b01_worker.WEIGHT_DECAY,
        source_commit=args.source_commit, dataset_manifest_sha256=stage_preflight['panel_sha256'],
        stage_config=config, stop_after=args.stop_after or None, resume=resume)
    if args.arm == 'repeat' and resume is None:
        # The BASE probe of this lease, so that the chain is analysed like an R5 run.
        base = b01_driver.probe_rows(rows['probe'], None, model['hidden'], model['logits'],
                                     check, 'cuda')
        write_new(out / 'run' / 'BASE' / 'probe.json', base)
    receipt = {
        'batch': args.batch, 'phase': 'train', 'arm': args.arm, 'source_commit': args.source_commit,
        'model_sha256': l02_worker.MODEL_SHA256, 'panel_sha256': start['dataset_manifest_sha256'],
        'stage_panel_sha256': stage_preflight['panel_sha256'],
        'stage_config_sha256': result['stage_config_sha256'],
        'training_config_sha256': result['stage_config_sha256'],
        'grouped_experts': args.grouped,
        'checkpoint_sha256': result['checkpoint_sha256'],
        'adapter_identity': result['final_reload']['adapter_identity'],
        'checkpoints': [{k: c[k] for k in ('step', 'path', 'sha256', 'adapter_identity', 'reload_verified')}
                        for c in result['checkpoints']],
        'start_step': result['start_step'], 'start_checkpoint_sha256': record['sha256'],
        'segment': result['segment'],
        'resumed_from': {k: resume[k] for k in ('batch', 'step', 'sha256', 'chain_status')}
        if resume else None,
        'totals': result['totals'], 'train_seconds': result['train_seconds'],
        'probe': result['probe'], 'reload': result['final_reload']['status'],
        'schedule': result['schedule'],
        'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                   'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20},
        'promotion_eligible': False}
    write_new(out / 'worker_receipt.json', receipt)
    return receipt


def stage_checkpoint(args):
    """Locate and authenticate the arm checkpoint that generation must load."""
    source = ROOT / train_batch(args.arm, args.r5_step, args.version)
    receipt = json.loads((source / 'worker_receipt.json').read_bytes())
    if (receipt.get('phase') != 'train' or receipt.get('arm') != args.arm
            or receipt.get('start_step') != args.r5_step):
        raise RuntimeError('checkpoint source is not a training batch of this arm from this start')
    matches = [c for c in receipt['checkpoints'] if c['step'] == args.step]
    if len(matches) != 1 or matches[0]['reload_verified'] is not True:
        raise RuntimeError('checkpoint step missing or unverified: %d' % args.step)
    checkpoint = source / 'run' / 'B01' / matches[0]['path']
    if l02_worker.sha256_file(checkpoint) != matches[0]['sha256']:
        raise RuntimeError('stage checkpoint drift')
    return checkpoint, dict(matches[0], source_commit=receipt['source_commit'],
                            stage_panel_sha256=receipt['stage_panel_sha256'],
                            batch=source.name)


def load_arm_checkpoint(args):
    """The arm checkpoint and its saved state for generation, after the identity checks."""
    checkpoint, record = stage_checkpoint(args)
    state = torch_load(checkpoint)
    if (state['adapter_identity'] != record['adapter_identity'] or state['step'] != args.step
            or state['source_commit'] != record['source_commit']
            or state['dataset_manifest_sha256'] != record['stage_panel_sha256']):
        raise RuntimeError('stage checkpoint identity mismatch')
    return checkpoint, record, state


def worker_generate(args, out):
    """GPU: BASE and the arm's checkpoint on the fixed panel, both in this lease."""
    import torch
    import b01_driver
    panel, preflight = b01_worker.load_panel()
    checkpoint, record, state = load_arm_checkpoint(args)
    model = build_model(args.grouped)
    score = b01_worker.score_factory(b01_worker.load_tokenizer(preflight))

    def check():
        guard(args.batch)()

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
            'rows': len(records),
            'eos': sum(r['eos'] for r in records), 'capped': sum(r['capped'] for r in records),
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


def resolve_batch(args):
    if args.phase == 'difficulty':
        return DIFFICULTY_BATCH % args.version
    if args.phase == 'train':
        return train_batch(args.arm, args.r5_step, args.version)
    if args.phase == 'generate':
        if args.arm == 'repeat':
            return 'r38-r5-b01-generate-v%d-s%03d' % (RUNG_OF[args.r5_step], args.step)
        return GENERATE_TEMPLATE[args.arm] % args.step
    raise SystemExit('unknown phase')


def worker(args):
    os.umask(0o077)
    l02_worker.assert_pins()
    out = ROOT / args.batch
    out.mkdir(mode=0o700, exist_ok=False)
    if args.phase == 'train':
        receipt = worker_train(args, out)
    elif args.phase == 'generate':
        receipt = worker_generate(args, out)
    else:
        receipt = worker_difficulty(args, out)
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
    receipt = {'label': label(args.arm, args.r5_step, args.phase), 'batch': batch,
               'phase': args.phase,
               'arm': args.arm if args.phase in ('train', 'generate') else None,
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
               '--step', str(args.step), '--decoder', args.decoder,
               '--difficulty-version', str(args.difficulty_version),
               '--r5-batch', args.r5_batch, '--r5-step', str(args.r5_step),
               '--stop-after', str(args.stop_after),
               '--resume-from', args.resume_from, '--resume-step', str(args.resume_step)]
    if args.grouped:
        command.append('--grouped')
    try:
        rc = subprocess.run(command).returncode
        release = fresh_release(batch, before)
        worker_path = out / 'worker_receipt.json'
        complete = rc == 0 and release is not None and worker_path.is_file()
        refusals = None if complete else b01_worker.refused_request(
            batch, before, return_code=rc, release=release, ran=out.exists())
        if refusals:
            # The lease turned the request down before anything ran (b01_worker.controller).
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
        complete = False
        receipt.update(return_code=rc if 'rc' in locals() else 4, error=type(exc).__name__,
                       reason=str(exc), status='CHAIN_FAILED_NO_REPLAY')
    l02_worker.write_receipt(receipt_path, receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0 if complete else (receipt['return_code'] or 4)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('controller', 'worker', 'panel'):
        p = sub.add_parser(name)
        p.add_argument('--phase', default='difficulty', choices=('difficulty', 'train', 'generate'))
        p.add_argument('--source-commit', required=True)
        p.add_argument('--arm', default='uniform', choices=ARMS)
        p.add_argument('--version', type=int, default=1, help='batch identity version')
        p.add_argument('--panel-version', type=int, default=1, help='frozen stage panel version')
        p.add_argument('--step', type=int, default=256, choices=STEPS)  # a checkpoint of the arm
        p.add_argument('--decoder', default='kv', choices=('full', 'kv'))
        p.add_argument('--difficulty-version', type=int, default=1)
        p.add_argument('--r5-batch', default='')
        p.add_argument('--r5-step', type=int, default=START_STEP, choices=R5_STEPS,
                       help='the R5 checkpoint the arm starts from')
        # The shared lease is shorter than the stage: an arm runs as segments.
        p.add_argument('--stop-after', type=int, default=0,
                       help='training: end this segment at this update (a checkpoint interval)')
        p.add_argument('--resume-from', default='',
                       help='training: the batch of the earlier segment of this arm')
        p.add_argument('--resume-step', type=int, default=192, choices=RESUME_STEPS)
        p.add_argument('--grouped', action='store_true',
                       help='dequantize expert banks once per call (needs the real-model check)')
        if name == 'controller':
            p.add_argument('--max-minutes', type=int, default=175)
            p.add_argument('--timeout-s', type=int, default=10200)
    args = parser.parse_args()
    if args.mode == 'panel':
        raise SystemExit(worker_panel(args))
    if args.phase != 'train' and (args.stop_after or args.resume_from):
        parser.error('--stop-after and --resume-from belong to the training phase')
    if args.stop_after and args.resume_from:
        parser.error('a resumed segment runs to the end of the stage; it does not stop early')
    args.batch = resolve_batch(args)
    if args.phase == 'train' and args.resume_from and args.resume_step not in checkpoints(args.arm, args.r5_step)[:-1]:
        parser.error('the resume step is not a checkpoint of this arm')
    if args.phase == 'generate' and args.step not in checkpoints(args.arm, args.r5_step):
        parser.error('the step is not a checkpoint of this arm from this start')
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
