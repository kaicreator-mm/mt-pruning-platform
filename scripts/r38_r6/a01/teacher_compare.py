"""R38-R6 A02/A01: original K128 teacher outputs against the student's on the same rows.

Usage: teacher_compare.py OUT_DIR GENERATION_BATCH [...]

The teacher panel job answered the 32 development prompts; the 16 generation rows are a
subset of them. Every generation batch (BASE and B01 arms of one checkpoint) is compared
with the teacher row by row. Every recorded score must reproduce from its text with the
student's chrF++ implementation (which ignores surrounding whitespace), so teacher and
student numbers are comparable. Raw text is written only to files named
*-v100-only.json. The output directory must not exist; nothing is replayed.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1] / 'r38_r4' / 'l02', HERE.parents[1] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import b01_worker
import l02_eval

TEACHER = 'r38-r6-a02-teacher-v1'
DIRECTIONS = ('my-zh', 'zh-my')
GENERATION_ROWS = 16
ARMS = ('BASE', 'B01')


def load(path):
    return json.loads(Path(path).read_bytes())


def text_sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def dump(out, name, value):
    with (out / name).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')


def score(hypothesis, reference):
    return l02_eval.score_texts(hypothesis, reference)['chrfpp']


def development_by_group(development):
    """The teacher's development records by (direction, group). A generation row is one of
    the development prompts, but its own token record covers the prompt only while the
    development row's covers prompt and reference, so the record cannot be looked up by it."""
    by_group = {}
    for record in development.values():
        key = (record['direction'], record['group'])
        if key in by_group:
            raise ValueError('duplicate development group')
        by_group[key] = record
    return by_group


def teacher_development(probe):
    """The teacher's development records, checked against their own hashes and scores.
    `probe` holds the development rows by (direction, group)."""
    source = ROOT / TEACHER
    records = load(source / 'teacher-panel-v100-only.json')['records']
    receipt = load(source / 'worker_receipt.json')
    development = {r['token_record_sha256']: r for r in records if r['kind'] == 'dev'}
    if (len(development) != receipt['rows']['dev'] or receipt['dev_rows_scored'] != len(development)
            or receipt['dev_teacher_outputs_are_diagnostic_only'] is not True):
        raise ValueError('teacher development records incomplete')
    for record in development.values():
        row = probe[(record['direction'], record['group'])]
        if row['token_record_sha256'] != record['token_record_sha256']:
            raise ValueError('teacher record does not match the development row')
        if (text_sha256(record['text']) != record['text_sha256']
                or record['reference_sha256'] != text_sha256(row['reference'])
                or score(record['text'], row['reference']) != record['chrfpp']):
            raise ValueError('teacher record does not reproduce its score')
    return development, receipt


def arm_record(result, reference):
    if (text_sha256(reference) != result['reference_sha256']
            or score(result['hypothesis'], reference) != result['chrfpp']):
        raise ValueError('student result does not reproduce its score')
    return {'chrfpp': result['chrfpp'],
            'digit_multiset_diff': result['digit_multiset_diff'],
            'tokens': result['generated_tokens'], 'eos': result['eos'], 'capped': result['capped'],
            'text_sha256': text_sha256(result['hypothesis'].strip())}


def teacher_record(record):
    return {'chrfpp': record['chrfpp'], 'digit_multiset_diff': record['digit_multiset_diff'],
            'tokens': record['generated_tokens'], 'finish': record['finish'],
            'text_sha256': record['text_sha256'], 'text': record['text']}


def means(rows, arm):
    values = [r[arm]['chrfpp'] for r in rows]
    return sum(values) / len(values)


def development_summary(records):
    """Teacher rows alone: chrF++ against the panel references, termination and speed."""
    predicted_seconds = sum(r['predicted_ms'] for r in records) / 1000
    return {'rows': len(records),
            'mean_chrfpp': sum(r['chrfpp'] for r in records) / len(records),
            'capped': sum(r['finish'] == 'length' for r in records),
            'digit_errors': sum(r['digit_multiset_diff'] for r in records),
            'mean_generated_tokens': sum(r['generated_tokens'] for r in records) / len(records),
            'tokens_per_second': (sum(r['generated_tokens'] for r in records) / predicted_seconds
                                  if predicted_seconds else None)}


def compare(out, name, generation, rows, teacher):
    """One generation batch against the teacher, row by row; `teacher` by (direction, group)."""
    receipt = load(generation / 'worker_receipt.json')
    records, texts = [], []
    for index, row in enumerate(rows):
        base = load(generation / 'BASE' / ('gen-%02d.result.json' % index))
        candidate = load(generation / 'B01' / ('gen-%02d.result.json' % index))
        record = teacher[(row['direction'], row['group'])]
        if not (base['token_record_sha256'] == candidate['token_record_sha256']
                == row['token_record_sha256']):
            raise ValueError('row identity mismatch: %d' % index)
        arms = {'BASE': arm_record(base, row['reference']),
                'B01': arm_record(candidate, row['reference']),
                'teacher': teacher_record(record)}
        arms['teacher'].pop('text')
        records.append({
            'index': index, 'direction': row['direction'], 'group': row['group'],
            'token_record_sha256': row['token_record_sha256'],
            'teacher_token_record_sha256': record['token_record_sha256'],
            'reference_sha256': text_sha256(row['reference']), 'reference_tokens': row['reference_tokens'],
            **arms,
            'teacher_minus_base': arms['teacher']['chrfpp'] - arms['BASE']['chrfpp'],
            'teacher_minus_b01': arms['teacher']['chrfpp'] - arms['B01']['chrfpp'],
            'b01_minus_base': arms['B01']['chrfpp'] - arms['BASE']['chrfpp'],
            'same_text_teacher_base': arms['teacher']['text_sha256'] == arms['BASE']['text_sha256'],
            'same_text_teacher_b01': arms['teacher']['text_sha256'] == arms['B01']['text_sha256'],
            'same_text_base_b01': arms['BASE']['text_sha256'] == arms['B01']['text_sha256']})
        texts.append({'index': index, 'direction': row['direction'],
                      'token_record_sha256': row['token_record_sha256'], 'reference': row['reference'],
                      'teacher': record['text'], 'BASE': base['hypothesis'], 'B01': candidate['hypothesis']})
    summary = {}
    for direction in DIRECTIONS:
        subset = [r for r in records if r['direction'] == direction]
        if len(subset) != GENERATION_ROWS // 2:
            raise ValueError('expected eight rows per direction')
        summary[direction] = {
            'rows': len(subset),
            **{arm + '_mean_chrfpp': means(subset, arm) for arm in ('teacher', 'BASE', 'B01')},
            'teacher_above_base': sum(r['teacher_minus_base'] > 0 for r in subset),
            'teacher_below_base': sum(r['teacher_minus_base'] < 0 for r in subset),
            'teacher_above_b01': sum(r['teacher_minus_b01'] > 0 for r in subset),
            'teacher_below_b01': sum(r['teacher_minus_b01'] < 0 for r in subset),
            'teacher_capped': sum(r['teacher']['finish'] == 'length' for r in subset),
            'teacher_digit_errors': sum(r['teacher']['digit_multiset_diff'] for r in subset),
            **{arm.lower() + '_digit_errors': sum(r[arm]['digit_multiset_diff'] for r in subset)
               for arm in ARMS},
            'same_text_teacher_base': sum(r['same_text_teacher_base'] for r in subset),
            'same_text_teacher_b01': sum(r['same_text_teacher_b01'] for r in subset),
            'max_teacher_minus_base': max(r['teacher_minus_base'] for r in subset),
            'min_teacher_minus_base': min(r['teacher_minus_base'] for r in subset)}
    dump(out, 'teacher-compare-%s-v100-only.json' % name, texts)
    dump(out, 'teacher-compare-%s.json' % name, {
        'generation_batch': name, 'decoder': receipt.get('decoder', 'full'),
        'checkpoint_step': receipt.get('checkpoint_step', 32),
        'checkpoint_sha256': receipt['checkpoint_sha256'], 'directions': summary, 'rows': records})
    return summary


def main():
    out_name, generations = Path(ROOT / sys.argv[1]), sys.argv[2:]
    if out_name.exists():
        raise SystemExit('output exists; no replay')
    panel = load(b01_worker.PANEL / 'panel.json')
    probe = {(row['direction'], row['group']): row for row in panel['rows']['probe']}
    rows = panel['rows']['generation']
    if (len(rows) != GENERATION_ROWS
            or any(sum(row['direction'] == direction for row in rows) != GENERATION_ROWS // 2
                   for direction in DIRECTIONS)):
        raise ValueError('generation panel must be eight development rows per direction')
    teacher, receipt = teacher_development(probe)
    by_group = development_by_group(teacher)
    for row in rows:
        development = probe.get((row['direction'], row['group']))
        record = by_group.get((row['direction'], row['group']))
        if (development is None or record is None
                or record['token_record_sha256'] != development['token_record_sha256']
                or record['prompt_tokens'] != row['start']):
            raise ValueError('generation row is not a development prompt: %s' % row['group'])
    joined = {(row['direction'], row['group']): by_group[(row['direction'], row['group'])]
              for row in rows}  # the teacher's records of the 16 generation prompts
    out_name.mkdir(mode=0o700)
    result = {
        'status': 'TEACHER_DIAGNOSTIC_ONLY_NOT_A_QUALITY_CLAIM',
        'teacher_batch': TEACHER, 'teacher': receipt['teacher'], 'panel_sha256': receipt['panel_sha256'],
        'development_rows': {
            'all_32': {direction: development_summary(
                [r for r in teacher.values() if r['direction'] == direction]) for direction in DIRECTIONS},
            'generation_16': {direction: development_summary(
                [joined[(row['direction'], row['group'])] for row in rows if row['direction'] == direction])
                for direction in DIRECTIONS}},
        'scoring': 'student chrF++ implementation (char6 word2 beta2), reproduced from text for every arm',
        'promotion_eligible': False}
    result['generation'] = {name: compare(out_name, name, ROOT / name, rows, joined)
                            for name in generations}
    dump(out_name, 'teacher-compare.json', result)
    print(json.dumps({'development': result['development_rows'], 'generation': result['generation']},
                     sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
