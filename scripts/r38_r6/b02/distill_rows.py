"""R38-R6 B02: the training rows of the distillation stage and the schedule of each arm.

The rows are those of the frozen stage panel — the 110 reference rows and the teacher-token
rows of the sources where the K128 teacher differs from the reference — with the teacher's
distribution attached to every row that holds the teacher's tokens (kd_rows.py), and with one
attribute per source: whether the source contains a digit.

Each arm draws every source about equally often and differs only in what supervises a draw
(the table in the README, section B02). Development rows are never read here.
"""
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import kd_rows
import stage_rows

ARMS = ('teacher', 'reference', 'selected', 'mixed')
CODE = {'teacher': 'k1', 'reference': 'r2', 'selected': 's3', 'mixed': 'm4'}
TRANSLATION, DISTILLATION = 'translation', 'distillation'
REFERENCE_ORIGIN, TEACHER_ORIGIN = 'ALT_REFERENCE', 'K128_TEACHER_TOKENS'
DIRECTIONS = stage_rows.DIRECTIONS
# Arabic and Burmese digits; a Chinese numeral word is not a digit.
DIGITS = set('0123456789') | {chr(c) for c in range(0x1040, 0x104A)}


def source_has_digit(text):
    """Whether the text to translate holds a digit. The prompt starts with the instruction
    template; the text is what the last pair of backticks encloses when there is one."""
    parts = text.split('`')
    body = parts[-2] if len(parts) >= 2 and parts[-1].strip() in ('', '<think></think>') else text
    return any(character in DIGITS for character in body)


def build(r5_panel, stage_train_rows, cache, decode):
    """The B02 panel. `decode` maps token ids to text (the student's tokenizer)."""
    sources = stage_rows.unique_sources(r5_panel['rows']['train'])
    teacher = kd_rows.kd_rows(sources, cache, stage_train_rows)
    by_hash = {row['token_record_sha256']: row for row in stage_train_rows}
    reference = [dict(row) for row in stage_train_rows if row['origin'] == REFERENCE_ORIGIN]
    agreeing = {row['token_record_sha256'] for row in teacher if row['token_record_sha256'] in sources}
    distillation = []
    for row in teacher:
        if row['token_record_sha256'] in agreeing:
            continue                       # the teacher says the reference: one row carries both
        saved = by_hash.get(row['token_record_sha256'])
        if (saved is None or saved['origin'] != TEACHER_ORIGIN or saved['ids'] != row['ids']
                or saved['pool'] != row['pool']):
            raise ValueError('the teacher tokens differ from the teacher-token rows of the stage panel')
        distillation.append(row)
    if sorted(agreeing) != sorted(
            row['token_record_sha256'] for row in reference if row['token_record_sha256'] in agreeing):
        raise ValueError('a source where the teacher agrees is not a reference row of the stage panel')
    if sorted(row['token_record_sha256'] for row in distillation) != sorted(
            row['token_record_sha256'] for row in stage_train_rows if row['origin'] == TEACHER_ORIGIN):
        raise ValueError('the teacher-token rows of the stage panel are not all reproduced')
    for row in reference:
        if row['token_record_sha256'] in agreeing:
            mine = next(t for t in teacher if t['token_record_sha256'] == row['token_record_sha256'])
            row.update(teacher_ids=mine['teacher_ids'], teacher_probs=mine['teacher_probs'],
                       teacher_measured=mine['teacher_measured'])
    rows = reference + distillation
    for row in rows:
        key = row.get('source_record_sha256', row['token_record_sha256'])
        if key not in sources:
            raise ValueError('a row without its source')
        source = sources[key]
        row['source_has_digit'] = source_has_digit(decode(list(source['ids'][:source['start']])))
    stage = {
        'sources': len(sources), 'reference_rows': len(reference),
        'sources_where_the_teacher_agrees': len(agreeing), 'distillation_rows': len(distillation),
        'sources_without_a_complete_teacher_output': len(sources) - len(teacher),
        # The server lists the teacher's distribution only at tokens that complete a UTF-8
        # character; at the other positions the teacher's token stands alone.
        'positions': sum(len(row['ids']) - row['start'] for row in rows if 'teacher_ids' in row),
        'positions_with_a_distribution': sum(sum(row['teacher_measured']) for row in rows if 'teacher_ids' in row),
        'sources_with_a_digit': sum(
            source_has_digit(decode(list(row['ids'][:row['start']]))) for row in sources.values()),
        'per_direction': {d: {
            'sources': sum(r['direction'] == d for r in sources.values()),
            'distillation_rows': sum(r['direction'] == d for r in distillation),
            'sources_with_a_digit': sum(r['direction'] == d and source_has_digit(
                decode(list(r['ids'][:r['start']]))) for r in sources.values())} for d in DIRECTIONS}}
    return {'rows': {'train': rows, 'probe': r5_panel['rows']['probe'],
                     'generation': r5_panel['rows']['generation']},
            'layers': r5_panel['layers'], 'b02': stage}


def supervision(arm, reference, teacher, draw):
    """The samples of one draw of a source. `reference` is its reference row (it carries the
    teacher's distribution when the teacher's output equals the reference); `teacher` is the
    row with the teacher's own tokens, None when the teachers agree or the teacher's output is
    incomplete; `draw` numbers the draws of the source."""
    agrees = 'teacher_ids' in reference
    if arm == 'reference':
        return [(reference, [(TRANSLATION, 1.0)])]
    if arm == 'teacher':
        if teacher is not None:
            return [(teacher, [(DISTILLATION, 1.0)])]
        return [(reference, [(DISTILLATION, 1.0)])] if agrees else []
    if teacher is None and not agrees:              # no complete teacher output
        return [(reference, [(TRANSLATION, 1.0)])]
    if arm == 'selected':
        if agrees:
            return [(reference, [(DISTILLATION, 1.0)])]
        if reference['source_has_digit']:
            return [(reference, [(TRANSLATION, 1.0)])]
        return [(teacher, [(DISTILLATION, 1.0)])]
    if arm == 'mixed':
        if agrees:
            return [(reference, [(TRANSLATION, 0.5), (DISTILLATION, 0.5)])]
        return ([(reference, [(TRANSLATION, 1.0)])] if draw % 2 == 0
                else [(teacher, [(DISTILLATION, 1.0)])])
    raise ValueError('unknown arm: %s' % arm)


def schedule(rows, arm, *, steps=128, accum=4, seed=42):
    """The micro-samples of one arm: `steps` updates of `accum` samples, half per direction,
    every source about equally often."""
    if arm not in ARMS or steps * accum % 2 or accum % 2:
        raise ValueError('schedule parameters')
    rng = random.Random(seed)
    queues = {}
    for direction in DIRECTIONS:
        references = [row for row in rows if row['direction'] == direction and row['origin'] == REFERENCE_ORIGIN]
        teachers = {row.get('source_record_sha256'): row for row in rows
                    if row['direction'] == direction and row['origin'] == TEACHER_ORIGIN}
        pairs = [(reference, teachers.get(reference['token_record_sha256'])) for reference in references]
        if arm == 'teacher':                # only sources with a complete teacher output
            pairs = [pair for pair in pairs if pair[1] is not None or 'teacher_ids' in pair[0]]
            if not pairs:
                raise ValueError('no source with a teacher row in ' + direction)
        total = steps * accum // 2
        base, extra = divmod(total, len(pairs))
        chosen = set(id(pair) for pair in rng.sample(pairs, extra))
        queue = []
        for pair in pairs:
            draws = base + (id(pair) in chosen)
            for draw in range(draws):
                queue.extend(supervision(arm, pair[0], pair[1], draw))
        # An arm may draw nothing for a source; every update still needs accum // 2 samples.
        if len(queue) < total or (len(queue) - total) % (accum // 2):
            raise ValueError('the arm leaves a direction without enough samples')
        rng.shuffle(queue)
        queues[direction] = queue
    updates = []
    for step in range(len(queues[DIRECTIONS[0]]) // (accum // 2)):
        micro = [queues[direction][(accum // 2) * step + index]
                 for direction in DIRECTIONS for index in range(accum // 2)]
        rng.shuffle(micro)
        updates.append(micro)
    return updates


def summary(updates):
    samples = [sample for update in updates for sample in update]
    counts = Counter(row['token_record_sha256'] for row, _ in samples)
    return {'updates': len(updates), 'samples': len(samples),
            'max_row_repeats': max(counts.values()),
            'term_sets': dict(sorted(Counter('+'.join(sorted(name for name, _ in terms))
                                         for _, terms in samples).items())),
            'origins': dict(sorted(Counter(row['origin'] for row, _ in samples).items())),
            'digit_sources': sum(row['source_has_digit'] for row, _ in samples)}
