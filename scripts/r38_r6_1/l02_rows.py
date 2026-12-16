"""R38-R6.1 L02 pre-registered data, schedule and L01 evidence binding.

Only admitted my-zh ALT training rows are used. Development and F01 rows are never scheduled.
The last checkpoint (32) decides; step 16 is diagnostic. No quality result is implied here.
"""
import hashlib
import json
import random

import analyze_run
import b01_worker
import eval_worker
import loop_diagnosis
import memory_worker

DIRECTION = 'my-zh'
WINDOW = loop_diagnosis.WINDOWS[0]
UPDATES = 32
SAMPLES_PER_UPDATE = 2
SEED = 42
RANK = 4
BOUND = 0.1
LEARNING_RATE = 1e-5
WARMUP = 4
CHECKPOINTS = (16, 32)
TRAIN_BATCH = 'r38-r6-1-l02-train-v%d'
CHECK_BATCH = 'r38-r6-1-l02-check-v%d'
GENERATE_BATCH = 'r38-r6-1-l02-generate-v%d'
ARMS = ('direct', 'recurrent')
CONFIG = {'direction': DIRECTION, 'window': WINDOW['name'], 'updates': UPDATES,
          'samples_per_update': SAMPLES_PER_UPDATE, 'seed': SEED, 'rank': RANK,
          'bound': BOUND, 'learning_rate': LEARNING_RATE, 'warmup': WARMUP,
          'checkpoints': CHECKPOINTS, 'objective': 'response cross-entropy',
          'adapter': 'bound*tanh(up(down(delta))) with zero up initialization'}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def config_sha256():
    return hashlib.sha256(canonical(CONFIG).encode()).hexdigest()


def training_rows(panel):
    unique = {}
    for row in panel['rows']['train']:
        unique.setdefault(row['token_record_sha256'], row)
    rows = [row for row in unique.values() if row['direction'] == DIRECTION]
    if len(rows) != 55 or any(row['ids'][-1] != b01_worker.EOS for row in rows):
        raise RuntimeError('L02 needs the 55 admitted my-zh ALT rows with EOS')
    return rows


def schedule(rows):
    order = list(range(UPDATES * SAMPLES_PER_UPDATE))
    random.Random(SEED).shuffle(order)
    selected = [rows[index % len(rows)] for index in order]
    if len({row['token_record_sha256'] for row in selected}) != len(rows):
        raise RuntimeError('the L02 schedule does not cover every admitted my-zh row')
    counts = {}
    for row in selected:
        counts[row['token_record_sha256']] = counts.get(row['token_record_sha256'], 0) + 1
    if set(counts.values()) - {1, 2}:
        raise RuntimeError('L02 row repeats are not bounded')
    return [selected[i:i + SAMPLES_PER_UPDATE] for i in range(0, len(selected), SAMPLES_PER_UPDATE)]


def l01_evidence(start_sha256, panel_sha256):
    source = memory_worker.ROOT / 'r38-r6-1-l01-diagnose-v1'
    chain = json.loads(source.with_name(source.name + '.chain_receipt.json').read_bytes())
    receipt = json.loads((source / 'worker_receipt.json').read_bytes())
    diagnosis = json.loads((source / 'diagnosis.json').read_bytes())
    if (chain.get('status') != 'CHAIN_TERMINAL'
            or chain.get('worker_receipt_sha256') != analyze_run.sha(source / 'worker_receipt.json')
            or receipt['diagnosis_sha256'] != analyze_run.sha(source / 'diagnosis.json')
            or diagnosis['start_checkpoint']['sha256'] != start_sha256
            or diagnosis['panel_sha256'] != panel_sha256
            or diagnosis['l02_candidates'] != [{'direction': DIRECTION, 'window': WINDOW['name']}]
            or any(record['max_abs_logit_diff'] != 0.0
                   for record in diagnosis['normal_path_equivalence'])):
        raise RuntimeError('L01 does not admit exactly the W15_16 my-zh L02 candidate')
    return {'batch': source.name, 'diagnosis_sha256': receipt['diagnosis_sha256'],
            'receipt_sha256': chain['worker_receipt_sha256'],
            'candidate': diagnosis['l02_candidates'][0]}


def preflight(args):
    _, start = eval_worker.load_checkpoint(args.start_batch, args.start_step)
    panel, panel_report = memory_worker.load_panel(args.panel_version)
    r5_panel, r5_report = b01_worker.load_panel()
    evidence = l01_evidence(start['sha256'], panel_report['panel_sha256'])
    rows = training_rows(r5_panel)
    batches = schedule(rows)
    development_groups = {row['group'] for row in panel['rows']}
    overlap = sum(row['group'] in development_groups for row in rows)
    if overlap:
        raise RuntimeError('L02 training and development groups overlap')
    response_tokens = sum(len(row['ids']) - row['start'] for batch in batches for row in batch)
    return {'status': 'R38_R6_1_L02_PREFLIGHT_PASS', 'source_commit': args.source_commit,
            'start_checkpoint': start, 'panel_sha256': panel_report['panel_sha256'],
            'r5_training_manifest_sha256': r5_report['panel_sha256'], 'l01_evidence': evidence,
            'config': CONFIG, 'config_sha256': config_sha256(), 'training_rows': len(rows),
            'scheduled_draws_per_arm': UPDATES * SAMPLES_PER_UPDATE,
            'scheduled_response_tokens_per_arm': response_tokens,
            'development_overlap': overlap, 'evaluation_rows_scheduled': 0,
            'protected_rows_scheduled': 0, 'training_source': 'admitted R5 train rows only',
            'block_visits': {'direct': 48, 'recurrent': loop_diagnosis.block_visits(WINDOW)['total']},
            'optimizer_updates_per_arm': UPDATES, 'trainable_parameters_formula': '2*hidden_size*rank'}


def learning_rate(update):
    if update <= WARMUP:
        return LEARNING_RATE * update / WARMUP
    import math
    progress = (update - WARMUP) / (UPDATES - WARMUP)
    return LEARNING_RATE * 0.5 * (1 + math.cos(math.pi * progress))
