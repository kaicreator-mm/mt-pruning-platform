"""R38-R6 B02: training rows that carry the K128 teacher's distribution over its top-k tokens.

A row is the teacher's own token sequence for one training prompt (its greedy output, ending
with EOS) with, at every position, the teacher's distribution over its top-k candidates,
renormalized over them (scripts/r38_r6/b02/response_kd.py scores the student against it).
The tokens come from the teacher-probability cache (teacher_logprobs.py), keyed by the token
record of the source's reference row. The pool of a row is the pool the frozen stage panel
gave its source: the band of the source's difficulty under the stage start model.

A source whose teacher output equals its reference gets a row too: there the teacher's
trajectory is the reference, and the distribution adds what the one-hot target leaves out.
Development rows are never read here.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent / 'b01') not in sys.path:
    sys.path.insert(0, str(HERE.parent / 'b01'))

import stage_rows

EOS = stage_rows.EOS
ORIGIN = 'K128_TEACHER_TOKENS'


def as_lists(value):
    """Tensors or nested lists as plain nested lists."""
    return value.tolist() if hasattr(value, 'tolist') else [list(v) if isinstance(v, (list, tuple)) else v
                                                            for v in value]


def pool_of_source(stage_train_rows):
    """{source token record: pool} from the rows of the frozen stage panel: the pool of the
    source's teacher-token row, or of its reference row when it has none. The two rows of a
    source may sit in different pools (the middle band keeps its reference row in
    `normal_translation` and its teacher-token row in `teacher_corrections`); a distillation
    row is the teacher-token row, so it takes that row's pool."""
    references = {row['token_record_sha256']: row['pool'] for row in stage_train_rows
                  if row['origin'] != ORIGIN}
    pools = {}
    for row in stage_train_rows:
        if row['origin'] != ORIGIN:
            continue
        key = row['source_record_sha256']
        if key in pools and pools[key] != row['pool']:
            raise ValueError('a source has two teacher-token rows in different pools')
        pools[key] = row['pool']
    for key, pool in references.items():
        pools.setdefault(key, pool)
    return pools


def kd_rows(sources, cache, stage_train_rows, *, tolerance=1e-3):
    """Distillation rows for every source the cache holds, in source order.

    `sources` maps the token record of a unique training row of the R5 panel to that row;
    `cache` maps the same token record to {'tokens', 'ids', 'probs'}."""
    pools = pool_of_source(stage_train_rows)
    rows = []
    for record_sha, source in sources.items():
        entry = cache.get(record_sha)
        if entry is None:
            continue
        tokens, ids, probs = (as_lists(entry[k]) for k in ('tokens', 'ids', 'probs'))
        measured = as_lists(entry['measured']) if 'measured' in entry else [1] * len(tokens)
        reference = list(source['ids'][source['start']:])
        if (not tokens or tokens[-1] != EOS or len(ids) != len(tokens) or len(probs) != len(tokens)
                or len(measured) != len(tokens)
                or any(len(c) != len(p) or not c for c, p in zip(ids, probs))
                or any(abs(sum(map(float, p)) - 1.0) > tolerance or min(map(float, p)) < 0 for p in probs)
                or record_sha not in pools):
            raise ValueError('the teacher cache does not hold a complete distribution for a source')
        full = list(source['ids'][:source['start']]) + tokens
        rows.append({
            'ids': full, 'start': source['start'], 'direction': source['direction'],
            'group': 'KD_' + source['group'], 'token_record_sha256': stage_rows.digest_ids(full),
            'pool': pools[record_sha], 'origin': ORIGIN, 'source_record_sha256': record_sha,
            'teacher_ids': ids, 'teacher_probs': probs,
            # 1 at every position where the server listed the teacher's distribution.
            'teacher_measured': measured,
            'shared_prefix_with_reference': next(
                (i for i, (a, b) in enumerate(zip(tokens, reference)) if a != b),
                min(len(tokens), len(reference)))})
    return rows
