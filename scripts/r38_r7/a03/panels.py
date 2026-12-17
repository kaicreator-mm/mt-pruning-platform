"""R38-R7 A03: the four development panels, their selection rule and the loader.

The selection is a pure function of the authored labels (`docs/research/r38-r7/a03/labels-v1.json`)
and was fixed on 2026-12-17, before any R7 model output existed on these rows. The candidates
are the 384 optional evaluation-only OmniL2L rows of the R38-R1 candidate pool; every row was
labelled from the sentence pair alone, and a questionable or wrong reference is not admitted.

Rule, in this order and separately for each direction:
  DEV_LONG_CONTEXT   16  the longest sources by character count;
  DEV_KNOWLEDGE      32  primary capability in entity_poi, rare_word_loanword, terminology,
                         idiom_culture, apportioned over them by availability;
  DEV_COMPUTATION    32  primary capability in negation, number_time_unit, roles_relations,
                         condition_cause, apportioned the same way;
  DEV_RETENTION      16  ordinary sentences first, then difficulty-1 multi-clause, then other
                         difficulty-1, then multi-clause, then the rest.
A family label shared by two candidates keeps only the lower source hash. Rows are ordered by
source hash inside a panel and direction; the first eight of each group form SCREEN-64.

Torch-free. Raw text and token ids exist only in the V100 panel file; the labels and the
manifest carry hashes, labels and counts.
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parents[1] / 'r38_r6_1'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import textutil

ROOT = Path('/home/cc/.cache/mt-pruning')
PANEL_BATCH = 'r38-r7-a03-panels-v%d'
PANEL_STATUS = 'R38_R7_A03_PANEL_PASS'
SCOPE = 'R38_R7_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY'
LABELS = ('/home/cc/mt-ops/r7-a03-labels-v1.json',
          'ab978fb0bcb8616ec74fb1dad50ebc64bc439bd84cdd72dc968f415ab52364dd')
LABELS_IN_TREE = HERE.parents[2] / 'docs/research/r38-r7/a03/labels-v1.json'
CSV = ('r38-r1-a01-data-v1/burmese-chinese.csv',
       '4947fa6b539b5979a0f6dea47707a3c93468080e25b8af3e0940cd1c83153f82')
DIRECTIONS = ('my-zh', 'zh-my')
COLUMN = {'my': 'burmese', 'zh': 'chinese'}
SCREEN_PER_GROUP = 8
KNOWLEDGE = ('entity_poi', 'rare_word_loanword', 'terminology', 'idiom_culture')
COMPUTATION = ('negation', 'number_time_unit', 'roles_relations', 'condition_cause')
PANELS = {'DEV_KNOWLEDGE': 64, 'DEV_COMPUTATION': 64, 'DEV_LONG_CONTEXT': 32, 'DEV_RETENTION': 32}
SELECTION_ORDER = ('DEV_LONG_CONTEXT', 'DEV_KNOWLEDGE', 'DEV_COMPUTATION', 'DEV_RETENTION')
LABEL_KEYS = ('row', 'group', 'direction', 'source_sha256', 'reference_sha256', 'my_normalized_sha256',
              'zh_normalized_sha256', 'source_chars', 'pool_phase', 'pool_role', 'capabilities',
              'primary_capability', 'difficulty', 'family', 'reference_quality')
BUILT_KEYS = ('ids', 'start', 'source_span', 'source', 'reference', 'response_ids', 'reference_tokens',
              'generation_cap', 'token_record_sha256', 'prompt_token_sha256')
ROW_KEYS = LABEL_KEYS + BUILT_KEYS + ('panel', 'index', 'screen', 'semantic_family', 'train_allowed')
SOURCES = ('a03/panels.py', 'textutil.py', 'a03/build_panels.py')   # relative to scripts/r38_r7


def apportion(available, total):
    """Largest-remainder apportionment of `total` in proportion to availability."""
    keys = sorted(available)
    whole = sum(available.values())
    if not keys or whole < total:
        raise ValueError('not enough candidates to apportion')
    if whole == total:
        return dict(available)
    exact = {key: total * available[key] / whole for key in keys}
    quota = {key: int(exact[key]) for key in keys}
    left = total - sum(quota.values())
    for key in sorted(keys, key=lambda k: (-(exact[k] - quota[k]), k))[:left]:
        quota[key] += 1
    return quota


def retention_tier(label):
    if label['primary_capability'] == 'ordinary':
        return 0
    if label['difficulty'] == 1:
        return 1 if label['primary_capability'] == 'multi_clause' else 2
    return 3 if label['primary_capability'] == 'multi_clause' else 4


def by_hash(label):
    return label['source_sha256'], label['row']


def take(panel, pool, count):
    """The `count` candidates of one direction that a panel admits, in its own rule."""
    if panel == 'DEV_LONG_CONTEXT':
        chosen = sorted(pool, key=lambda r: (-r['source_chars'],) + by_hash(r))
    elif panel in ('DEV_KNOWLEDGE', 'DEV_COMPUTATION'):
        capabilities = KNOWLEDGE if panel == 'DEV_KNOWLEDGE' else COMPUTATION
        members = [r for r in pool if r['primary_capability'] in capabilities]
        quota = apportion(Counter(r['primary_capability'] for r in members), count)
        chosen = [r for capability in sorted(quota)
                  for r in sorted((m for m in members if m['primary_capability'] == capability),
                                  key=by_hash)[:quota[capability]]]
    else:
        chosen = sorted(pool, key=lambda r: (retention_tier(r),) + by_hash(r))
    if len(chosen) < count:
        raise ValueError('%s has only %d of %d candidates' % (panel, len(chosen), count))
    return chosen[:count]


def select(labels, excluded=()):
    """The 192 development rows. `excluded`: row numbers that failed a later isolation check."""
    adequate = sorted((r for r in labels if r['reference_quality'] == 'adequate'
                       and r['row'] not in set(excluded)), key=by_hash)
    families, admitted = set(), []
    for label in adequate:
        if label['family'] not in families:
            families.add(label['family'])
            admitted.append(label)
    chosen, used, remaining = [], set(), list(admitted)
    for panel in SELECTION_ORDER:
        count = PANELS[panel] // 2
        for direction in DIRECTIONS:
            for label in take(panel, [r for r in remaining if r['direction'] == direction], count):
                chosen.append((panel, label))
                used.add(label['row'])
        remaining = [r for r in remaining if r['row'] not in used]
    rows = []
    for panel in PANELS:
        for direction in DIRECTIONS:
            subset = sorted((r for p, r in chosen if p == panel and r['direction'] == direction),
                            key=by_hash)
            for index, label in enumerate(subset):
                rows.append(dict(label, panel=panel, index=index, screen=index < SCREEN_PER_GROUP,
                                 semantic_family=label['family'], train_allowed=False))
    return validate_selection(rows)


def validate_selection(rows):
    """The selection on its own: sizes, order, uniqueness and admission, before tokenization."""
    if sum(PANELS.values()) != len(rows):
        raise ValueError('not %d rows but %d' % (sum(PANELS.values()), len(rows)))
    for panel, size in PANELS.items():
        for direction in DIRECTIONS:
            subset = [r for r in rows if r['panel'] == panel and r['direction'] == direction]
            if len(subset) != size // 2 or sum(r['screen'] for r in subset) != SCREEN_PER_GROUP:
                raise ValueError('wrong size or screen count: %s %s' % (panel, direction))
            hashes = [r['source_sha256'] for r in subset]
            if hashes != sorted(hashes) or [r['index'] for r in subset] != list(range(len(subset))):
                raise ValueError('rows are not in source hash order: %s %s' % (panel, direction))
            if any(r['screen'] != (r['index'] < SCREEN_PER_GROUP) for r in subset):
                raise ValueError('screen flag disagrees with the row index')
    for key in ('row', 'group', 'family', 'source_sha256'):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError('a %s is in the panels twice' % key)
    for row in rows:
        if row['reference_quality'] != 'adequate' or row['train_allowed']:
            raise ValueError('a development row is not an adequate evaluation-only row: %s' % row['group'])
    return rows


def validate(rows):
    """A built panel: the selection checks and every row shaped for generation."""
    validate_selection(rows)
    for row in rows:
        if (tuple(sorted(row)) != tuple(sorted(ROW_KEYS)) or not row['ids']
                or row['start'] != len(row['ids']) or row['semantic_family'] != row['family']):
            raise ValueError('a malformed development row: %s' % row['group'])
        first, last = row['source_span']
        if not 0 <= first < last < row['start']:
            raise ValueError('source span outside the prompt: %s' % row['group'])
        if row['token_record_sha256'] != textutil.sha(textutil.canon(row['ids'])):
            raise ValueError('row identity: %s' % row['group'])
    return rows


def summarize(rows):
    """Counts, labels and lengths per panel and direction; no text."""
    rows = list(rows)

    def median(values):
        values = sorted(values)
        return values[len(values) // 2] if len(values) % 2 else (values[len(values) // 2 - 1]
                                                                   + values[len(values) // 2]) / 2

    groups = {}
    for panel in PANELS:
        for direction in DIRECTIONS:
            subset = [r for r in rows if r['panel'] == panel and r['direction'] == direction]
            groups['%s:%s' % (panel, direction)] = {
                'rows': len(subset), 'screen': sum(r['screen'] for r in subset),
                'primary_capability': dict(sorted(Counter(r['primary_capability'] for r in subset).items())),
                'difficulty': dict(sorted(Counter(r['difficulty'] for r in subset).items())),
                'pool_role': dict(sorted(Counter(r['pool_role'] for r in subset).items())),
                'source_chars': {'min': min(r['source_chars'] for r in subset),
                                 'median': median([r['source_chars'] for r in subset]),
                                 'max': max(r['source_chars'] for r in subset)},
                'prompt_tokens_max': max(r['start'] for r in subset),
                'reference_tokens_max': max(r['reference_tokens'] for r in subset),
                'families': len({r['family'] for r in subset})}
    return {'rows': len(rows), 'screen_rows': sum(r['screen'] for r in rows), 'groups': groups,
            'families': len({r['family'] for r in rows}),
            'prompt_plus_cap_max': max(r['start'] + r['generation_cap'] for r in rows),
            'directions': dict(sorted(Counter(r['direction'] for r in rows).items()))}


def manifest(rows, preflight):
    """The commit-safe record: labels, hashes and lengths of every row, no text or token ids."""
    return {'schema': 'R38-R7-A03-PANEL-MANIFEST-v1', 'panel_batch': preflight['panel_batch'],
            'panel_sha256': preflight['panel_sha256'], 'labels_sha256': LABELS[1],
            'csv_sha256': CSV[1], 'summary': preflight['summary'],
            'isolation': preflight['isolation'], 'exposure': preflight['exposure'],
            'rows': [dict({k: row[k] for k in LABEL_KEYS + ('panel', 'index', 'screen', 'token_record_sha256')},
                          prompt_tokens=len(row['ids']), source_span=list(row['source_span']))
                     for row in rows]}


def load_labels(path=None):
    path = Path(path or (LABELS[0] if Path(LABELS[0]).is_file() else LABELS_IN_TREE))
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LABELS[1]:
        raise RuntimeError('A03 label file drift')
    labels = json.loads(raw)['rows']
    if len(labels) != 384 or any(tuple(sorted(r)) != tuple(sorted(LABEL_KEYS)) for r in labels):
        raise RuntimeError('A03 labels are not the 384 labelled candidates')
    return labels


def load_panels(version):
    out = ROOT / (PANEL_BATCH % version)
    preflight = json.loads((out / 'preflight.json').read_bytes())
    if preflight['status'] != PANEL_STATUS:
        raise RuntimeError('R7 panel preflight not passed')
    if textutil.sha256_file(out / 'panels.json') != preflight['panel_sha256']:
        raise RuntimeError('R7 panel drift')
    for name, expected in preflight['source_hashes'].items():
        if textutil.sha256_file(HERE.parent / name) != expected:
            raise RuntimeError('R7 panel source drift: ' + name)
    panel = json.loads((out / 'panels.json').read_bytes())
    validate(panel['rows'])
    return panel, preflight


def screen_rows(panel):
    return [row for row in panel['rows'] if row['screen']]
