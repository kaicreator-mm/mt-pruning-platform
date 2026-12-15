"""R38-R6 A03: training rows of the continued-training stage and their curriculum pools.

Every unique ALT110 source contributes its reference row and, when the K128 teacher
answered the same prompt to EOS with other tokens, a teacher-token row. A difficulty probe
(teacher-forced NLL of a row under the stage start model) ranks the reference rows inside
each direction; the ranks fix the pools:

  persistent_errors   reference rows of the hardest band, and their teacher-token rows
  teacher_corrections teacher-token rows of the middle band
  normal_translation  reference rows of the middle band
  retention           reference rows of the easiest band

The same rows are given to both arms; only the sampling differs. Development rows are
never turned into training rows: only training sources are read here.
"""
import hashlib
import json

POOLS = ('persistent_errors', 'teacher_corrections', 'normal_translation', 'retention')
ORIGINS = ('ALT_REFERENCE', 'K128_TEACHER_TOKENS')
DIRECTIONS = ('my-zh', 'zh-my')
MIX = {'persistent_errors': 0.35, 'teacher_corrections': 0.25,
       'normal_translation': 0.25, 'retention': 0.15}
EOS = 120025
BANDS = {'hard': 0.2, 'easy': 0.2}


def digest_ids(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(',', ':')).encode()).hexdigest()


def text_sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def unique_sources(train_rows):
    """The unique training sources of the R5 panel, in panel order."""
    sources = {}
    for row in train_rows:
        sources.setdefault(row['token_record_sha256'], row)
    return sources


def teacher_token_rows(sources, teacher_records):
    """Rows whose target is the K128 teacher's own token sequence for a training prompt.

    A teacher output that hit the cap is not a complete target and is skipped. A teacher
    output identical to the reference tokens adds nothing and is skipped as well.
    """
    records = {r['token_record_sha256']: r for r in teacher_records if r['kind'] == 'train'}
    rows, skipped = [], {'no_teacher_output': 0, 'truncated': 0, 'same_as_reference': 0,
                         'too_long': 0}
    for record_sha, source in sources.items():
        record = records.get(record_sha)
        if record is None:
            skipped['no_teacher_output'] += 1
            continue
        prompt = list(source['ids'][:source['start']])
        if (record['prompt_tokens'] != len(prompt) or record['direction'] != source['direction']
                or text_sha256(record['text']) != record['text_sha256']):
            raise ValueError('teacher record does not match the training prompt')
        if record['finish'] != 'eos':
            skipped['truncated'] += 1
            continue
        reference = list(source['ids'][source['start']:])
        tokens = list(record['tokens'])
        if tokens + [EOS] == reference or tokens == reference:
            skipped['same_as_reference'] += 1
            continue
        ids = prompt + tokens + [EOS]
        if len(ids) > 512:
            skipped['too_long'] += 1
            continue
        rows.append({
            'ids': ids, 'start': len(prompt), 'direction': source['direction'],
            'group': 'KD_' + source['group'], 'token_record_sha256': digest_ids(ids),
            'pool': None, 'origin': 'K128_TEACHER_TOKENS',
            'source_record_sha256': record_sha, 'teacher_text_sha256': record['text_sha256'],
            'shared_prefix_with_reference': next(
                (i for i, (a, b) in enumerate(zip(tokens, reference)) if a != b), min(len(tokens), len(reference)))})
    return rows, skipped


def reference_rows(sources):
    return [dict(row, pool=None, origin='ALT_REFERENCE') for row in sources.values()]


def assign_pools(reference, teacher, difficulty, *, bands=BANDS):
    """Fix the pool of every row from the reference-row difficulty ranks of its direction.

    `difficulty` maps a row's token record to its teacher-forced NLL under the stage start
    model; higher is harder. Bands are fractions of the sources of one direction.
    """
    # The probe reports the mean loss per supervised token of a row; that is its difficulty.
    # Dividing by the token count again would rank the shortest rows as the hardest.
    nll = {sha: value['nll'] for sha, value in difficulty.items()}
    for row in reference:
        if row['token_record_sha256'] not in nll:
            raise ValueError('difficulty missing for a reference row')
    ranked = {}
    for direction in DIRECTIONS:
        rows = [row for row in reference if row['direction'] == direction]
        ranked[direction] = sorted(rows, key=lambda row: (-nll[row['token_record_sha256']],
                                                          row['token_record_sha256']))
    for direction, order in ranked.items():
        hard, easy = int(len(order) * bands['hard']), int(len(order) * bands['easy'])
        bands_of = {}
        for index, row in enumerate(order):
            bands_of[row['token_record_sha256']] = (
                'hard' if index < hard else 'easy' if index >= len(order) - easy else 'middle')
            row['pool'] = {'hard': 'persistent_errors', 'middle': 'normal_translation',
                           'easy': 'retention'}[bands_of[row['token_record_sha256']]]
        for row in teacher:
            if row['direction'] != direction:
                continue
            band = bands_of.get(row['source_record_sha256'])
            if band is None:
                raise ValueError('teacher-token row without its reference row')
            row['pool'] = {'hard': 'persistent_errors', 'middle': 'teacher_corrections',
                           'easy': 'retention'}[band]
    pools = {}
    for direction in DIRECTIONS:
        for pool in POOLS:
            pools['%s:%s' % (direction, pool)] = sum(
                row['direction'] == direction and row['pool'] == pool for row in reference + teacher)
    return pools


def build(panel, teacher_records, difficulty, *, bands=BANDS):
    """The stage panel: the R5 development rows unchanged, plus the pooled training rows."""
    sources = unique_sources(panel['rows']['train'])
    teacher, skipped = teacher_token_rows(sources, teacher_records)
    reference = reference_rows(sources)
    pools = assign_pools(reference, teacher, difficulty, bands=bands)
    stage = {'rows': {'probe': panel['rows']['probe'], 'generation': panel['rows']['generation'],
                      'train': reference + teacher},
             'layers': panel['layers'],
             'stage': {'sources': len(sources), 'skipped_teacher_outputs': skipped, 'pools': pools,
                       'bands': dict(bands), 'mix': dict(MIX)}}
    import stage2_driver  # torch: not needed to build, only to validate
    stage2_driver.validate_stage_rows(stage['rows'], 'curriculum')
    return stage
