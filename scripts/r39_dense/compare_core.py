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


CORPUS_RESAMPLES, CORPUS_SEED = 2000, 42      # the resamples and the seed of the project's bootstrap


def percentile(sorted_values, q):
    """The q-th percentile of sorted values, interpolated linearly (as numpy.percentile)."""
    position = (len(sorted_values) - 1) * q / 100.0
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def paired_corpus_bootstrap(base, other, score, resamples=CORPUS_RESAMPLES, seed=CORPUS_SEED):
    """Paired bootstrap of a corpus-level difference (other - base), in the manner of the project's
    paired bootstrap: rows are drawn with replacement, `score` maps per-row statistics to the
    corpus value, and the interval is between the 2.5th and the 97.5th percentile. `base` and
    `other` map a row key to its statistics. None when either is missing, empty, or their keys differ."""
    if not base or not other or set(base) != set(other):
        return None
    keys = sorted(base)
    rng, deltas = random.Random(seed), []
    for _ in range(resamples):
        drawn = [keys[rng.randrange(len(keys))] for _ in keys]
        deltas.append(score([other[k] for k in drawn]) - score([base[k] for k in drawn]))
    deltas.sort()
    return {'delta': score([other[k] for k in keys]) - score([base[k] for k in keys]),
            'ci95': [percentile(deltas, 2.5), percentile(deltas, 97.5)],
            'rows': len(keys), 'resamples': resamples, 'seed': seed}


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


def inherit_classes(rows, classified, arms):
    """Classes of the outputs of `arms` on each row: the authored mark, else the class of a classified
    output of that row with the same text (the same_as rule of the R7 review). `classified` maps
    (key, arm) to its class with the facts and the fluency. Returns the classes by (key, arm), each
    with its source, and the outputs that neither a mark nor an identical classified text covers."""
    out, missing = {}, []
    for row in rows:
        by_text = {}
        for arm, item in row['outputs'].items():
            if (row['key'], arm) in classified:
                by_text.setdefault(item['text_sha256'], arm)
        for arm in arms:
            item = row['outputs'].get(arm)
            if item is None:
                continue
            key = (row['key'], arm)
            same = by_text.get(item['text_sha256'])
            if key in classified:
                out[key] = dict(classified[key], source='mark')
            elif same is not None:
                out[key] = dict(classified[(row['key'], same)], source='same text as ' + same)
            else:
                missing.append('%s %s' % key)
    return out, missing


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
