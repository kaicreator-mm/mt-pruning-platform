"""R39-D01: the arithmetic of the comparison. Pure functions, standard library only, no host path.

Every function here works on plain dictionaries so the tests exercise it off the V100.
"""
import random
import re

CLASSES = ('correct', 'minor', 'major')
RESAMPLES, SEED = 1000, 20261219
EPSILON = 1e-9                                   # two chrF++ values closer than this are the same
MARK = re.compile(r'^([0-9a-f]{12}) (\S+) (correct|minor|major) (kept|lost)(?: (natural|awkward|broken))? : (.*)$')


def mean(values):
    return sum(values) / len(values) if values else None


def family_bootstrap(values, families, resamples=RESAMPLES, seed=SEED):
    """The 95 percent interval of a mean, resampling whole families with replacement.

    `values` are paired deltas (or scores), `families` the family of each; rows of one family are
    always drawn together. None when the inputs are empty or of different lengths."""
    if not values or len(values) != len(families):
        return None
    grouped, order = {}, []
    for value, family in zip(values, families):
        grouped.setdefault(family, []).append(value)
        if family not in order:
            order.append(family)
    names, rng, means = sorted(order), random.Random(seed), []
    for _ in range(resamples):
        pool = [value for name in (rng.choice(names) for _ in names) for value in grouped[name]]
        means.append(mean(pool))
    means.sort()
    return {'mean': mean(values),
            'ci95': [means[int(0.025 * resamples)], means[min(resamples - 1, int(0.975 * resamples))]],
            'families': len(names), 'rows': len(values), 'resamples': resamples,
            'improved': sum(v > EPSILON for v in values), 'worsened': sum(v < -EPSILON for v in values),
            'same': sum(abs(v) <= EPSILON for v in values)}


def paired(rows_arm, rows_control, keys):
    """The paired chrF++ deltas of an arm against a control on the rows both have."""
    values, families = [], []
    for key in keys:
        if key in rows_arm and key in rows_control:
            values.append(rows_arm[key]['chrfpp'] - rows_control[key]['chrfpp'])
            families.append(rows_arm[key]['family'])
    return family_bootstrap(values, families)


def parse_marks(text):
    """`KEY ARM CLASS FACTS [FLUENCY] : NOTE` lines; comments and blank lines are skipped."""
    marks = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        found = MARK.match(line.rstrip('\r'))
        if not found:
            raise ValueError('mark line %d is not KEY ARM CLASS FACTS [FLUENCY] : NOTE' % number)
        key, arm, cls, facts, fluency, note = found.groups()
        if (key, arm) in marks:
            raise ValueError('mark line %d marks an output twice' % number)
        marks[(key, arm)] = {'class': cls, 'facts': facts, 'fluency': fluency, 'note': note}
    return marks


def class_counts(classes):
    """correct / minor / major counts of one arm over the outputs it has a class for."""
    return {'rows': len(classes), **{name: sum(v == name for v in classes.values()) for name in CLASSES}}


def transitions(control, arm):
    """Class transitions of an arm against a control on the outputs both classify."""
    out = {'rows': 0, 'recovered': 0, 'recovered_from_major': 0, 'new_errors': 0, 'new_major': 0}
    for key, after in arm.items():
        if key not in control:
            continue
        before = control[key]
        out['rows'] += 1
        out['recovered'] += before != 'correct' and after == 'correct'
        out['recovered_from_major'] += before == 'major' and after == 'correct'
        out['new_errors'] += before == 'correct' and after != 'correct'
        out['new_major'] += before != 'major' and after == 'major'
    return out


def speed_from_records(records):
    """Decode speed and prefill time of native records that carry tokens and timings."""
    tokens = sum(r['generated_tokens'] for r in records)
    predicted_ms = sum(r['predicted_ms'] for r in records)
    prompt_ms, prompt_tokens = sum(r['prompt_ms'] for r in records), sum(r['prompt_tokens'] for r in records)
    return {'requests': len(records),
            'decode_tok_s': tokens / (predicted_ms / 1000.0) if predicted_ms > 0 else None,
            'prefill_ms_per_token': prompt_ms / prompt_tokens if prompt_tokens else None}


def within(value, anchor, tolerance):
    return value is not None and abs(value - anchor) <= tolerance
