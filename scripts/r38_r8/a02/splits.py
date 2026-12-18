"""R38-R8 A02: fit, cal and dev_probe for the A01 v1 dataset. CPU, standard library only.

The 600 rows (300 pairs) of the dataset are grouped by connected component. Two rows are
linked when they are the two directions of one pair, belong to one semantic family (the ALT
article), are near duplicates (character trigram Jaccard >= 0.80, either language) or share a
substantive prefix of PREFIX_CHARS normalized characters, in the source or in the target. The
chat template that wraps every prompt is never compared: only the sentence inside it is. A
component goes wholly to one group, so every position of a row and both directions of a pair
share a group.

The R7 reading gave the 256 captured rows a fit or a validation role (rows sorted by
token-record hash inside each direction alternate). That role is kept: a component that holds
an R7 fit row cannot be dev_probe, and a component whose R7 validation rows lose their role
because such a row joined it goes to cal rather than fit.

Rule fixed on 2026-12-18 before any gradient or fit of R8:
  dev_probe  components without an R7 fit row, those holding captured validation rows first,
             until DEV_PROBE_PAIRS pairs;
  cal        the remaining components, those holding captured rows first, until CAL_PAIRS;
  fit        everything else.
The build is a pure function of the dataset and the position table: the GPU probe rebuilds it
and refuses to run on another assignment than the published one.
"""
import argparse
import datetime
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'a01', HERE.parents[1] / 'r38_r7', HERE.parents[1] / 'r38_r7' / 'a01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import textutil  # noqa: E402  the R7 near-duplicate rule, unchanged

GROUPS = ('fit', 'cal', 'dev_probe')
DEV_PROBE_PAIRS, CAL_PAIRS = 90, 60          # 30 and 20 percent of the 300 pairs
PREFIX_CHARS = 8
JACCARD = textutil.NEAR_DUPLICATE_JACCARD
SEED = 20261218
OPENERS = {'将以下文本翻译为 `': '：\n\n`', 'Translate the following text into `': ':\n\n`'}
RULE = {
    'link': 'one pair, one semantic family, near duplicate (%s trigram Jaccard either language) or a shared '
            'prefix of %d normalized characters in the source or the target' % (JACCARD, PREFIX_CHARS),
    'template': 'the chat template is not compared; only the source and the target sentence of a row are',
    'positions': 'a row is one unit: every position of a row and both directions of a pair share the group',
    'r7_roles': 'a component with an R7 fit captured row is never dev_probe; R7 validation rows that lose '
                'their role to such a row send their component to cal',
    'dev_probe': 'eligible components, those with captured validation rows first, up to %d pairs' % DEV_PROBE_PAIRS,
    'cal': 'remaining components, those with captured rows first, up to %d pairs' % CAL_PAIRS,
    'fit': 'the rest'}


class Union:
    def __init__(self):
        self.parent = {}

    def find(self, key):
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def pair_of(row):
    """The two directions of one sentence pair carry one sample id."""
    return row.get('sample_id') or row['token_record_sha256']


def strip_template(prompt):
    """The sentence inside a chat prompt of this model. The wrapper is the fixed instruction
    of the model card (Chinese or English); the sentence is what stands between the last pair
    of backticks."""
    for opener, separator in OPENERS.items():
        if prompt.startswith(opener):
            _, found, tail = prompt.partition(separator)
            if not found or not tail.endswith('`'):
                break
            return tail[:-1]
    raise ValueError('not a prompt of this model: %r' % prompt[:40])


def r7_roles(meta):
    """The fit or validation role of every captured row, as the R7 reading assigned it: rows
    sorted by token-record hash inside each direction alternate between fit and validation."""
    by_direction = defaultdict(set)
    for row in meta['rows']:
        by_direction[row['direction']].add(row['row'])
    roles = {}
    for direction in sorted(by_direction):
        for rank, key in enumerate(sorted(by_direction[direction])):
            roles[key] = 'fit' if rank % 2 == 0 else 'validation'
    return roles


def link(rows):
    """The connected components of the dataset (lists of rows), the links of every kind and
    the two indexes the audit reads again."""
    union, links = Union(), Counter()
    by_family, by_prefix = defaultdict(list), defaultdict(list)
    for row in rows:
        union.join(pair_of(row), row['token_record_sha256'])
        links['pair'] += 1
        by_family[row['semantic_family_id']].append(row['token_record_sha256'])
        for text in (row['source'], row['target']):
            normalized = textutil.normalize(text)
            if len(normalized) >= PREFIX_CHARS:
                by_prefix[normalized[:PREFIX_CHARS]].append(row['token_record_sha256'])
    for members in by_family.values():
        for other in members[1:]:
            union.join(members[0], other)
            links['family'] += 1
    for members in by_prefix.values():
        for other in members[1:]:
            union.join(members[0], other)
            links['shared_prefix'] += 1
    texts = sorted({(row['token_record_sha256'], textutil.normalize(text))
                    for row in rows for text in (row['source'], row['target'])})
    index = textutil.NearDuplicates(texts)
    seen = set()
    for label, normalized in texts:
        for other in index.matches(normalized):
            edge = (min(label, other), max(label, other))
            if other != label and edge not in seen:
                seen.add(edge)
                union.join(label, other)
                links['near_duplicate'] += 1
    components = defaultdict(list)
    for row in rows:
        components[union.find(row['token_record_sha256'])].append(row)
    return list(components.values()), dict(links), index, by_prefix


def component_facts(component, number, roles):
    pairs = {pair_of(row) for row in component}
    fit_rows = sum(roles.get(row['token_record_sha256']) == 'fit' for row in component)
    validation_rows = sum(roles.get(row['token_record_sha256']) == 'validation' for row in component)
    return {'number': number, 'pairs': len(pairs), 'key': min(pairs), 'r7_fit_rows': fit_rows,
            'r7_validation_rows': validation_rows, 'captured_rows': fit_rows + validation_rows,
            'demoted': validation_rows if fit_rows else 0}


def seeded(key):
    return int(hashlib.blake2b((str(SEED) + key).encode(), digest_size=8).hexdigest(), 16)


def assign(facts):
    """The group of every component under the fixed rule: {component number: group}."""
    groups, placed = {}, Counter()
    eligible = [f for f in facts if not f['r7_fit_rows']]
    for fact in sorted(eligible, key=lambda f: (-f['r7_validation_rows'], -f['pairs'], f['key'])):
        if placed['dev_probe'] + fact['pairs'] <= DEV_PROBE_PAIRS:
            groups[fact['number']] = 'dev_probe'
            placed['dev_probe'] += fact['pairs']
    rest = [f for f in facts if f['number'] not in groups]
    order = sorted(rest, key=lambda f: (not f['demoted'], -f['captured_rows'], seeded(f['key'])))
    for fact in order:
        if placed['cal'] + fact['pairs'] <= CAL_PAIRS:
            groups[fact['number']] = 'cal'
            placed['cal'] += fact['pairs']
    for fact in rest:
        groups.setdefault(fact['number'], 'fit')
    return groups


def audit(rows, row_group, index, by_prefix):
    """No link may cross groups: every shared prefix, every near-duplicate pair, every family,
    every pair and every row is whole."""
    violations = Counter()
    for members in by_prefix.values():
        if len({row_group[h] for h in members}) > 1:
            violations['shared_prefix'] += 1
    for row in rows:
        own = row_group[row['token_record_sha256']]
        for text in (row['source'], row['target']):
            for other in index.matches(textutil.normalize(text)):
                if row_group[other] != own:
                    violations['near_duplicate'] += 1
    families = defaultdict(set)
    pairs = defaultdict(set)
    for row in rows:
        families[row['semantic_family_id']].add(row_group[row['token_record_sha256']])
        pairs[pair_of(row)].add(row_group[row['token_record_sha256']])
    violations['family'] += sum(len(groups) > 1 for groups in families.values())
    violations['pair'] += sum(len(groups) > 1 for groups in pairs.values())
    return {name: count for name, count in violations.items() if count}


def build(rows, meta, roles=None):
    """The complete split: the group of every row, the components, the links and the audit."""
    if len(rows) != 600 or len({pair_of(row) for row in rows}) != 300:
        raise ValueError('A01 v1 has 600 rows in 300 pairs, not %d rows in %d pairs' % (
            len(rows), len({pair_of(row) for row in rows})))
    if len({row['token_record_sha256'] for row in rows}) != len(rows):
        raise ValueError('a token record is in the dataset twice')
    roles = r7_roles(meta) if roles is None else roles
    if not {row['row'] for row in meta['rows']} <= {row['token_record_sha256'] for row in rows}:
        raise ValueError('a captured row is not in the dataset')
    components, links, index, by_prefix = link(rows)
    facts = [component_facts(component, number, roles) for number, component in enumerate(components)]
    groups = assign(facts)
    row_group = {row['token_record_sha256']: groups[number] for number, component in enumerate(components)
                 for row in component}
    violations = audit(rows, row_group, index, by_prefix)
    promoted = sum(row_group[row['token_record_sha256']] == 'dev_probe' for row in rows
                   if roles.get(row['token_record_sha256']) == 'fit')
    if promoted:
        violations['r7_fit_row_in_dev_probe'] = promoted
    captured = {row['row']: len(row['positions']) for row in meta['rows']}
    table = {row['token_record_sha256']: {
        'group': row_group[row['token_record_sha256']], 'component': number, 'sample_id': pair_of(row),
        'direction': row['direction'], 'pool': row['capability'], 'family': row['semantic_family_id'],
        'captured': row['token_record_sha256'] in captured,
        'r7_split': roles.get(row['token_record_sha256']),
        'positions': captured.get(row['token_record_sha256'], 0),
        'response_tokens': len(row['response_ids'])}
        for number, component in enumerate(components) for row in component}
    return {'rows': table, 'components': facts, 'links': links, 'violations': violations, 'rules': RULE}


def digest(split):
    """The identity of an assignment: sha256 over (token record, group) in token-record order."""
    canonical = json.dumps(sorted((key, row['group']) for key, row in split['rows'].items()), separators=(',', ':'))
    return hashlib.sha256(canonical.encode()).hexdigest()


def summarize(split, rows):
    table = split['rows']
    out = {}
    for group in GROUPS:
        members = [row for row in rows if table[row['token_record_sha256']]['group'] == group]
        facts = [table[row['token_record_sha256']] for row in members]
        out[group] = {
            'rows': len(members), 'pairs': len({pair_of(row) for row in members}),
            'components': len({f['component'] for f in facts}),
            'rows_by_direction': {d: sum(row['direction'] == d for row in members) for d in ('my-zh', 'zh-my')},
            'supervised_tokens': {d: sum(len(row['response_ids']) for row in members if row['direction'] == d)
                                  for d in ('my-zh', 'zh-my')},
            'by_pool': dict(sorted(Counter(row['capability'] for row in members).items())),
            'families': len({row['semantic_family_id'] for row in members}),
            'captured_rows': sum(f['captured'] for f in facts),
            'captured_r7_fit_rows': sum(f['r7_split'] == 'fit' for f in facts),
            'captured_r7_validation_rows': sum(f['r7_split'] == 'validation' for f in facts)}
    return out


def document(split, rows, manifest, meta, position_sha256):
    table = split['rows']
    return {
        'schema': 'R38-R8-A02-SPLITS-v1', 'node': 'A02',
        'written_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'splits_sha256': digest(split), 'rules': split['rules'],
        'dataset': {'batch': 'r38-r7-a01-dataset-v1', 'train_sha256': manifest['train_sha256'], 'rows': len(rows),
                    'pairs': len({pair_of(row) for row in rows}),
                    'families': len({row['semantic_family_id'] for row in rows}),
                    'supervised_tokens': {d: sum(len(row['response_ids']) for row in rows if row['direction'] == d)
                                          for d in ('my-zh', 'zh-my')}},
        'capture': {'batch': 'r38-r7-b01-same-state-v1', 'rows': len(meta['rows']), 'position_sha256': position_sha256},
        'groups': summarize(split, rows),
        'components': {'count': len(split['components']),
                       'pairs_histogram': {str(k): v for k, v in sorted(Counter(f['pairs'] for f in split['components']).items())},
                       'largest': [{k: f[k] for k in ('number', 'pairs', 'key', 'r7_fit_rows', 'r7_validation_rows')}
                                   for f in sorted(split['components'], key=lambda f: (-f['pairs'], f['key']))[:8]]},
        'links': split['links'],
        'dedup_audit': dict(split['violations'], cross_group_links_total=sum(
            v for k, v in split['violations'].items() if k != 'r7_fit_row_in_dev_probe')),
        'rows': table, 'promotion_eligible': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--output', required=True, help='a new JSON file')
    args = parser.parse_args()
    import dataset_factory  # noqa: E402  the R7 loader: the dataset is verified against its manifest
    rows, manifest = dataset_factory.load_dataset(1)
    meta = json.loads((dataset_factory.textutil.ROOT / 'r38-r7-b01-same-state-v1/positions.json').read_bytes())
    split = build(rows, meta)
    result = document(split, rows, manifest, meta, dataset_factory.textutil.sha(dataset_factory.textutil.canon(
        [[r['row'], r['direction'], r['pool'], r['positions']] for r in meta['rows']])))
    with Path(args.output).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'splits_sha256': result['splits_sha256'], 'groups': result['groups'],
                      'audit': result['dedup_audit'], 'links': result['links']}, sort_keys=True, indent=1))
    return 0 if not sum(split['violations'].values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
