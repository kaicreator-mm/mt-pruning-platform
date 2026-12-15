"""R38-R5 B01 CPU preflight: authenticate the historical bundle and freeze the panel.

Train rows: the 110 ALT110 fit rows (Owner 2026-12-15 ALT fine-tuning authority,
R38-R5 D1 target 100-300 rows). Evaluation rows: the already approved OmniL2L
calibration/selection eval-only groups, reused as a revealed DEV panel. No FT120,
Native200, #13 or unadmitted synthetic candidate is read.
"""
import hashlib
import importlib
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
OLD = ROOT / 'r38-r3-el03-executable-v7-deadline'
TICKET = ROOT / 'r38-r3-el03-v7-7654926551-once-ticket.json'
OUT = ROOT / 'r38-r5-b01-panel-v10'
FIT_SOURCE_SHA = '9ec5619ffef6016c844063453828432110c3b3275cdf2738dde50915437155d4'
SEED = 42
TRAIN_MICRO = 128
EPOCH2_PER_DIRECTION = 9
MAX_SEQUENCE = 512
EOS = 120025
GENERATION_PER_DIRECTION = 8
DIRECTIONS = ('my-zh', 'zh-my')
LAYERS = (3, 8, 15, 31)
B01_SOURCES = ('adapter.py', 'model.py', 'b01_driver.py', 'panel.py', 'b01_worker.py')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())


def build():
    sys.path.insert(0, str(OLD))
    import live_entry as old
    from packed_entry import pin_file
    from fit_witness_input import sha, canon
    from technical_worker import validate_bundle
    ticket = old.validate_ticket(old.read_json(TICKET))
    stage = Path(ticket['stage'])
    if set(ticket['bundle_files']) != {p.name for p in stage.glob('*.py')}:
        raise ValueError('staged source manifest')
    for name, expected in ticket['bundle_files'].items():
        pin_file(stage / name, expected)
    for path, expected in ticket['tokenizer_files'].items():
        pin_file(Path(path), expected)
    bundle = ticket['bundle']
    if validate_bundle(bundle) != ticket['bundle_sha256']:
        raise ValueError('bundle identity drift')
    source = pin_file(bundle['fit_source'], FIT_SOURCE_SHA)
    sys.path.insert(0, str(source.parent))
    module = importlib.import_module('prepare_inputs')
    if Path(module.__file__).resolve() != source:
        raise ValueError('fit verifier origin')
    plan, contract, fit, evaluation, tok, spec, report = module.prepare(
        Path(bundle['fit_stage']), include_eval=True)
    if len(fit) != 110 or len(evaluation) != 32:
        raise ValueError('unexpected fit/evaluation coverage')

    def fit_row(group):
        value = fit[group]
        return {'group': group, 'direction': value['direction'], 'ids': list(value['ids']),
                'start': value['start'], 'token_record_sha256': value['token_record_sha256']}

    pool = [group for group in sorted(fit) if len(fit[group]['ids']) <= MAX_SEQUENCE]
    if len(pool) != 110:
        raise ValueError('ALT110 rows unexpectedly exceed the sequence bound')
    rng = random.Random(SEED)
    epoch1 = rng.sample(pool, len(pool))
    by_direction = {d: [g for g in pool if fit[g]['direction'] == d] for d in DIRECTIONS}
    extra = (rng.sample(by_direction['my-zh'], EPOCH2_PER_DIRECTION)
             + rng.sample(by_direction['zh-my'], EPOCH2_PER_DIRECTION))
    train = [fit_row(group) for group in epoch1 + extra]
    rng.shuffle(train)

    def evaluation_rows(direction):
        rows = []
        for group, item in sorted(evaluation.items()):
            if item['direction'] != direction:
                continue
            reference_ids = tok.encode(item['reference'], add_special_tokens=False) + [EOS]
            full = list(item['ids']) + reference_ids
            if len(full) > MAX_SEQUENCE:
                raise ValueError('evaluation row exceeds the sequence bound')
            rows.append({'group': group, 'direction': direction, 'ids': full,
                         'start': len(item['ids']), 'prompt_ids': list(item['ids']),
                         'reference': item['reference'], 'role': item['role'],
                         'reference_tokens': len(reference_ids),
                         'token_record_sha256': sha(canon(full))})
        return rows

    probe = evaluation_rows('my-zh') + evaluation_rows('zh-my')
    generation = []
    for direction in DIRECTIONS:
        rows = sorted((r for r in probe if r['direction'] == direction),
                      key=lambda r: (r['reference_tokens'], r['group']))
        drop = (len(rows) - GENERATION_PER_DIRECTION) // 2
        for row in rows[drop:drop + GENERATION_PER_DIRECTION]:
            reference_tokens = row['reference_tokens']
            generation.append({
                'group': row['group'], 'direction': direction, 'ids': row['prompt_ids'],
                'start': len(row['prompt_ids']), 'reference': row['reference'],
                'role': row['role'], 'reference_tokens': reference_tokens,
                'token_record_sha256': sha(canon(row['prompt_ids'])),
                'generation_cap': min(192, max(64, reference_tokens + 48)),
            })
    return {'train': train, 'probe': probe, 'generation': generation}, {
        'fit_bundle_sha256': ticket['bundle_sha256'],
        'fit_source_sha256': FIT_SOURCE_SHA,
        'tokenizer_json_sha256': contract['baseline']['models']['tokenizer']['tokenizer_json_sha256'],
        'tokenizer_host_path': contract['baseline']['models']['tokenizer']['host_path'],
        'prepare_report': report,
    }


def main():
    source_commit = sys.argv[1]
    os.umask(0o077)
    rows, evidence = build()
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[1] / 'r38_r4' / 'l02'))
    sys.path.insert(0, str(here))
    import b01_driver
    b01_driver.validate_rows(rows)  # same guard the GPU worker applies, on CPU first
    counts = {role: {d: sum(r['direction'] == d for r in rows[role]) for d in DIRECTIONS}
              for role in rows}
    tokens = {role: {d: sum(len(r['ids']) - r['start'] for r in rows[role] if r['direction'] == d)
                     for d in DIRECTIONS} for role in rows}
    unique_train = len({r['group'] for r in rows['train']})
    OUT.mkdir(mode=0o700, exist_ok=False)
    dump(OUT / 'panel.json', {'rows': rows, 'layers': list(LAYERS)})
    here = Path(__file__).resolve().parent
    preflight = {
        'status': 'B01_PANEL_PREFLIGHT_PASS',
        'source_commit': source_commit,
        'panel_sha256': sha256_file(OUT / 'panel.json'),
        'source_hashes': {name: sha256_file(here / name) for name in B01_SOURCES},
        'layers': list(LAYERS),
        'layer_rationale': {
            '3': 'Lowest early mapped top8 overlap and high deleted-expert routing mismatch (fit26/fit38).',
            '8': 'Largest teacher-expert availability gap in both directions (fit38).',
            '15': 'Measured donor-state drift and prior R37.1 layer-15 training evidence (r37 d01/d03).',
            '31': 'Largest unconfounded L30-33 state-drift window with stable my-zh prefill overlap.',
        },
        'counts': counts,
        'supervised_tokens': tokens,
        'unique_train_rows': unique_train,
        'repeated_train_rows': len(rows['train']) - unique_train,
        'train_seconds_epoch': '1 epoch over 110 ALT110 rows plus 18 seeded repeats (9 per direction)',
        'generation_rule': 'Per direction, the median-length 8 of 16 approved evaluation rows; cap=min(192,max(64,reference+48)).',
        'data_authority': {
            'train': 'ALT110_EXISTING_CORE_LIMITED; Owner 2026-12-15 "使用 ALT 数据微调"; R38-R5 D1 100-300 target.',
            'probe_generation': 'Approved OmniL2L calibration/selection eval-only groups reused as revealed DEV; never trained on.',
            'excluded': ['FT120_HOLD', 'Native200_PROTECTED', 'ISSUE_13_PROTECTED', 'SYNTHETIC_CANDIDATES_UNADMITTED'],
            'independent_quality': False,
        },
        'evidence': evidence,
    }
    dump(OUT / 'preflight.json', preflight)
    print(json.dumps({k: preflight[k] for k in ('status', 'panel_sha256', 'counts', 'supervised_tokens',
                                                  'unique_train_rows', 'repeated_train_rows', 'layers')},
                     sort_keys=True))


if __name__ == '__main__':
    main()
