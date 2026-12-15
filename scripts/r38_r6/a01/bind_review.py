"""R38-R6 A01: bind an authored semantic review to the redacted row records.

Usage: bind_review.py JUDGMENTS PAIRED OUT_JSON [TEACHER_ROWS [--teacher TEACHER_ALL]]

JUDGMENTS is written by the reviewer after reading the V100-only text files: for each
direction, eight entries in panel order with an English gloss of the source (never the
source itself) and one judgement per arm (BASE, B01, and the K128 teacher when a teacher
rows file is given) with a class: correct, minor (meaning kept, wrong or missing content)
or major (meaning changed or lost).

The script checks that the authored rows line up with the redacted records, attaches
hashes and metrics, counts classes per arm and derives, for B01 against BASE, fixed errors,
regressions and persisting errors; with the teacher it also derives the error taxonomy: a
pruning loss (teacher right, student wrong), a teacher gap (both wrong) and a
specialization gain (student right, teacher wrong). Nothing in the output is raw text.
"""
import hashlib
import json
import sys
from pathlib import Path

DIRECTIONS = ('my-zh', 'zh-my')
CLASSES = ('correct', 'minor', 'major')
RANK = {'correct': 0, 'minor': 1, 'major': 2}
STUDENTS = ('BASE', 'B01')
TAXONOMY = ('both_right', 'pruning_loss', 'teacher_gap', 'specialization_gain_vs_teacher')
VERSUS_BASE = ('kept', 'regression', 'fixed', 'softened', 'persisting')


def load(path):
    return json.loads(Path(path).read_bytes())


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def bind(direction, judgments, rows, teacher_rows=None):
    """Rows of one direction with their judgements; `teacher_rows` by token record."""
    if len(judgments) != len(rows) or not rows:
        raise ValueError('%s: judgment count does not match the paired rows' % direction)
    arms = STUDENTS + (('teacher',) if teacher_rows is not None else ())
    records = []
    for judgment, row in zip(judgments, rows):
        if not isinstance(judgment.get('source'), str) or not judgment['source'].strip():
            raise ValueError('%s: source gloss missing' % direction)
        record = {'index': row['index'], 'source_gloss': judgment['source'],
                  'token_record_sha256': row['token_record_sha256'],
                  'reference_sha256': row['reference_sha256'],
                  'same_output_base_b01': row['same_output'], 'first_difference': row['first_difference'],
                  'base_chrfpp': row['base_chrfpp'], 'b01_chrfpp': row['b01_chrfpp']}
        for arm in arms:
            if judgment.get('class_' + arm.lower()) not in CLASSES or not isinstance(judgment.get(arm.lower()), str):
                raise ValueError('%s row %d: %s judgement incomplete' % (direction, row['index'], arm))
            record['class_' + arm.lower()] = judgment['class_' + arm.lower()]
            record[arm.lower()] = judgment[arm.lower()]
        if record['class_base'] != 'correct' or record['class_b01'] != 'correct':
            record['error_type'] = judgment.get('error_type')
            if not isinstance(record['error_type'], str) or not record['error_type'].strip():
                raise ValueError('%s row %d: error_type missing' % (direction, row['index']))
        if judgment.get('change'):
            record['change'] = judgment['change']
        if record['class_base'] == 'correct':
            record['b01_vs_base'] = 'kept' if record['class_b01'] == 'correct' else 'regression'
        else:
            record['b01_vs_base'] = (
                {'correct': 'fixed', 'minor': 'softened', 'major': 'persisting'}[record['class_b01']]
                if record['class_base'] == 'major' else
                {'correct': 'fixed', 'minor': 'persisting', 'major': 'regression'}[record['class_b01']])
        if teacher_rows is not None:
            teacher = teacher_rows[row['token_record_sha256']]
            record.update(
                teacher_chrfpp=teacher['teacher']['chrfpp'], teacher_tokens=teacher['teacher']['tokens'],
                teacher_finish=teacher['teacher']['finish'],
                same_text_teacher_base=teacher['same_text_teacher_base'],
                same_text_teacher_b01=teacher['same_text_teacher_b01'])
            if record['class_teacher'] == 'correct':
                record['taxonomy'] = 'both_right' if record['class_b01'] == 'correct' else 'pruning_loss'
            else:
                record['taxonomy'] = ('teacher_gap' if record['class_b01'] != 'correct'
                                      else 'specialization_gain_vs_teacher')
        records.append(record)
    summary = {'rows': len(records)}
    for arm in arms:
        summary[arm.lower()] = {c: sum(r['class_' + arm.lower()] == c for r in records) for c in CLASSES}
    summary['b01_vs_base'] = {name: sum(r['b01_vs_base'] == name for r in records) for name in VERSUS_BASE}
    # An error B01 has where BASE had none, or a worse class than BASE.
    summary['new_errors_vs_base'] = {
        'major': sum(RANK[r['class_b01']] == 2 and RANK[r['class_base']] < 2 for r in records),
        'minor': sum(RANK[r['class_b01']] == 1 and RANK[r['class_base']] == 0 for r in records)}
    summary['no_new_error'] = all(RANK[r['class_b01']] <= RANK[r['class_base']] for r in records)
    if teacher_rows is not None:
        summary['taxonomy'] = {name: sum(r['taxonomy'] == name for r in records) for name in TAXONOMY}
        summary['teacher_above_both_students'] = sum(
            r['class_teacher'] == 'correct' and r['class_b01'] != 'correct' and r['class_base'] != 'correct'
            for r in records)
    return records, summary


def main():
    arguments = sys.argv[1:]
    if len(arguments) < 3:
        raise SystemExit(__doc__)
    judgments_path, paired_path, out = arguments[:3]
    teacher_path = arguments[3] if len(arguments) > 3 else None
    teacher_all = arguments[5] if len(arguments) > 5 and arguments[4] == '--teacher' else None
    out = Path(out)
    if out.exists():
        raise SystemExit('output exists; no replay')
    authored, paired = load(judgments_path), load(paired_path)
    teacher_rows = None
    inputs = {'judgments': judgments_path, 'paired': paired_path}
    if teacher_path:
        teacher = load(teacher_path)
        teacher_rows = {r['token_record_sha256']: r for r in teacher['rows']}
        if (paired['checkpoint_step'] != teacher['checkpoint_step']
                or paired['checkpoint_sha256'] != teacher['checkpoint_sha256']):
            raise SystemExit('paired and teacher records describe different checkpoints')
        inputs['teacher_rows'] = teacher_path
    if teacher_all:
        inputs['teacher_all'] = teacher_all
    result = {
        'schema': 'mt-pruning/r38-r6-a01-semantic-review/v1',
        'status': 'AUTHORED_SEMANTIC_REVIEW_BOUND_TO_REDACTED_RECORDS',
        'reviewer': authored.get('reviewer'), 'limitations': authored.get('limitations'),
        'checkpoint_step': paired['checkpoint_step'], 'checkpoint_sha256': paired['checkpoint_sha256'],
        'generation_batch': paired['generation_batch'], 'decoder': paired.get('decoder'),
        'teacher_bound': teacher_rows is not None,
        'inputs': {name: {'path': Path(path).name, 'sha256': sha256_file(path)}
                   for name, path in inputs.items()},
        'directions': {}, 'promotion_eligible': False}
    for direction in DIRECTIONS:
        rows = [r for r in paired['rows'] if r['direction'] == direction]
        records, summary = bind(direction, authored['rows'][direction], rows, teacher_rows)
        result['directions'][direction] = {'summary': summary, 'rows': records}
    if teacher_all:
        result['teacher_development_rows'] = load(teacher_all)['development_rows']
    rules = {d: result['directions'][d]['summary']['no_new_error'] for d in DIRECTIONS}
    result['selection_rule_2_no_new_semantic_error'] = dict(rules, both=all(rules.values()))
    with out.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({d: result['directions'][d]['summary'] for d in DIRECTIONS}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
