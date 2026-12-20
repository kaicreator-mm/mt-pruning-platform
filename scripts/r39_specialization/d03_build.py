"""D03: build the unified dataset of the batch from what D01 and D02 accepted. CPU; the tokenizer step
needs transformers (the venv of P02).

  python -I -B scripts/r39_specialization/d03_build.py --data-root DIR [--out NAME] [--snapshot NAME]

The structural candidates of D01 and D02 are pooled by the use the plan
gives them (SFT, Loop, Engram), grouped (one group never crosses fit, cal and dev_probe),
deduplicated and split by group. A group joins what belongs together: a record or sense family, a
unified lineage group of the reviews, the entity lineage of the E4 dictionary, the same entity, the
two directions of one pair, the same source text, a near-duplicate under the rule of R7 (normalized
character trigram Jaccard >= 0.80).

Old evaluation roles are protected: every text of the dataset is compared with the 600 rows of
the R7 training archive (which R8 split into fit, cal and dev_probe) and with the 192 rows of the
registered development panel dev192; a group that matches any of them is taken out whole. The
ALT-derived rows of R7 are not merged into a pool: the data README excludes them by the Owner
decision. An independent evaluation set is not built here.

Then every pair, gating case and document is rebuilt with the actual tokenizer and chat template of
each model (the prompt as the user turn with add_generation_prompt, the translation as the assistant
turn), and the tokens are counted per kind, track, role and direction. The assistant turn is what the
model produces up to its end token; what a template appends after it is recorded apart. Length is
counted against a reference budget for each model and applied by the training node, not here: the
two tokenizers do not spend the same tokens on Burmese.

Raw text and token ids stay in DATA_ROOT/<snapshot>; the receipt holds hashes and counts.
"""
import argparse
import json
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
for _p in (HERE, REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import d01_recover as d01  # noqa: E402

NODE = 'D03'
OPERATOR = {'actor_role': 'builder', 'operator_kind': 'other', 'operator_id': 'zcode:builder-i152',
            'session_ref': 'zcode-local-sess-f8835396-20261220', 'transport_actor': 'kaicreator-mm', 'task': '#152'}
POOLS = {'SFT': ('FT', 'B2', 'B6'), 'LOOP': ('L', 'B5'), 'ENGRAM': ('E1', 'E2', 'B1', 'B3', 'E3', 'B4')}
POOL_OF = {track: pool for pool, tracks in POOLS.items() for track in tracks}
SEED = 'R39-DENSE-R1-D03-v1'
SPLIT = (800, 900)                 # of 1000 by hash of the group: fit below 800, cal below 900, dev_probe above
ROLES = ('fit', 'cal', 'dev_probe')
REFERENCE_MAX_SEQUENCE = 1024   # a budget to count against; each training node applies its own
MODELS = {'hy-mt3-1.8b': '/home/cc/.cache/mt-pruning/r39-r1-hf/hy-mt3-1.8b',
          'hy-mt3-7b': '/home/cc/.cache/mt-pruning/r39-r1-hf/hy-mt3-7b'}
R7_ARCHIVE = {'name': 'r38-r7-a01-a03-a02-v1-raw.tar.gz', 'bytes': 768335,
              'sha256': '0d92571e2a7acde0bdf32a4d9156e9af38848e1990a3b25fc29a5da8fe3e2449',
              'drive': 'MT-Pruning/R38-R7/A01-A03-A02-v1/'}
R7_FILES = {'train': 'r38-r7-a01-dataset-v1/train.json', 'panels': 'r38-r7-a03-panels-v1/panels.json'}
R7_FILE_SHA256 = {'train': None, 'panels': '9fe3ca0e0f3f4ea874bd3058023f9597d157ab1ba8cbba7788a56352f8a0091a'}
# what a later node reads from the item the row was made of
CARRIED = ('sense_id', 'source_span', 'target_span', 'sense_candidates', 'alignments', 'entity_id', 'variant_id',
           'label', 'source_lexeme', 'target_equivalents', 'invariants', 'changed_fact', 'expected_relation',
           'contrast_type', 'canonical_sense', 'candidate_sense_id', 'expected_action', 'visible_source_prefix',
           'full_source', 'affected_spans')
STATES = ('IN_DATASET', 'DUPLICATE_REMOVED', 'ISOLATED_EVALUATION_OVERLAP')
normalize = common.textutil.normalize


class Groups:
    """Union-find over item ids; the label of a group is the smallest id in it, so it does not depend on order."""

    def __init__(self):
        self.parent = {}

    def find(self, key):
        self.parent.setdefault(key, key)
        root = key
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[key] != root:
            self.parent[key], key = root, self.parent[key]
        return root

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)
        return min(a, b)


def role_of(group, seed=SEED):
    """The split of a group from the hash of its label: a group is always in the same split."""
    draw = int(common.sha('%s:%s' % (seed, group))[:12], 16) % 1000
    return 'fit' if draw < SPLIT[0] else 'cal' if draw < SPLIT[1] else 'dev_probe'


def pair_row(item, origin):
    row = {'id': item['id'], 'track': item['track'], 'origin': origin, 'kind': 'pair', 'direction': item['direction'],
           'source': item['source'], 'target': item['target'],
           'family': item.get('family_id') or item.get('group') or item['id'],
           'unified_group': item.get('unified_group'), 'chain': item.get('chain') or [],
           'category': item.get('category')}
    for key in CARRIED:
        if item.get(key) not in (None, [], {}):
            row[key] = item[key]
    return row


def to_row(item, track, origin):
    """A dataset row, or None when the item is not one the pools take."""
    state = item.get('state')
    if track == 'E1':
        if state != 'QUALIFIED_CANDIDATE':
            return None
        return {'id': item['id'], 'track': track, 'origin': origin, 'kind': 'doc', 'direction': None, 'source': None,
                'target': None, 'text': item['text'], 'spans': item['spans'], 'family': item['group'],
                'unified_group': item.get('unified_group'), 'category': None}
    if track in ('E3', 'B4') and state in ('GATING_CASE_WITHOUT_TARGET', 'GATING_CASE'):
        row = pair_row(item, origin)
        row.update(kind='gating', target=item.get('target') or None)
        return row
    if state != 'QUALIFIED_CANDIDATE':
        return None
    return pair_row(item, origin)


def side_texts(row):
    """The texts of a row by language."""
    if row['kind'] == 'doc':
        return {'my': [row['text']]}
    first, second = (row['source'], row['target']) if row['direction'] == 'zh-my' else (row['target'], row['source'])
    return {'zh': [first] if first else [], 'my': [second] if second else []}


def pair_key(row):
    """What makes two pair rows the same pair: track, direction and the two normalized texts."""
    zh, my = ((normalize(row['source']), normalize(row['target'])) if row['direction'] == 'zh-my'
              else (normalize(row['target']), normalize(row['source'])))
    return (row['track'], row['direction'], zh, my)


def build(items, protected_entries, lineage=None):
    """Group, deduplicate, split and isolate the rows.

    `items`: (track, origin, item) triples in a fixed order. `protected_entries`: (label, normalized
    text) pairs of the old evaluation and training roles. `lineage`: entity id -> lineage group of the
    E4 dictionary. Returns the rows and what was removed.
    """
    rows = [row for track, origin, item in items for row in [to_row(item, track, origin)] if row]
    groups, same, normalized = Groups(), defaultdict(list), defaultdict(list)
    for row in rows:
        groups.find(row['id'])
        same[('family', row['track'], row['family'])].append(row['id'])
        if row.get('unified_group'):
            same[('unified', row['unified_group'])].append(row['id'])
        if row.get('entity_id'):
            group = (lineage or {}).get(row['entity_id'])
            same[('lineage', group) if group else ('entity', row['entity_id'])].append(row['id'])
        if row['kind'] == 'pair' and row['source'] and row['target']:
            same[('mirror',) + pair_key(row)[2:]].append(row['id'])
        for language, texts in side_texts(row).items():
            for text in texts:
                normalized[(language, normalize(text))].append(row['id'])
    for members in list(same.values()) + list(normalized.values()):
        for other in members[1:]:
            groups.union(members[0], other)
    # near-duplicates, language by language, over all the texts of the dataset
    links = Counter()
    for language in ('zh', 'my'):
        index = common.NearIndex((row['id'], normalize(text))
                                 for row in rows for text in side_texts(row).get(language, []))
        for row in rows:
            for text in side_texts(row).get(language, []):
                for other in index.matches(normalize(text)):
                    if other != row['id']:
                        links[language] += 1
                        groups.union(row['id'], other)
    for row in rows:
        row['group'] = groups.find(row['id'])
    # the same pair twice in one track and direction: the smallest id stays
    seen, duplicates = {}, []
    for row in sorted(rows, key=lambda r: r['id']):
        if row['kind'] == 'pair' and row['source'] and row['target']:
            key = pair_key(row)
            if key in seen:
                row['state'] = 'DUPLICATE_REMOVED'
                duplicates.append([seen[key], row['id']])
            else:
                seen[key] = row['id']
    # isolation from the old roles: a group with a text that matches any of them is taken out whole
    protected = common.NearIndex(protected_entries)
    hits = defaultdict(list)
    for row in rows:
        for language, texts in side_texts(row).items():
            for text in texts:
                for label in protected.matches(normalize(text)):
                    hits[row['group']].append([row['id'], language, label])
    for row in rows:
        row['state'] = 'ISOLATED_EVALUATION_OVERLAP' if row['group'] in hits else row.get('state', 'IN_DATASET')
        row['role'] = role_of(row['group'])
    # a positive control of the index: a protected text with one character changed must still be found
    control = {'queries': 0, 'found': 0}
    for label, text in sorted(protected_entries):
        if len(text) >= 30:
            control['queries'] += 1
            control['found'] += label in protected.matches(text[:len(text) // 2] + 'x' + text[len(text) // 2 + 1:])
    sizes = Counter(r['group'] for r in rows)
    return rows, {'near_duplicate_links': dict(links), 'duplicates': duplicates, 'groups': len(sizes),
                  'isolation_control': control,
                  'largest_groups': [[g, n] for g, n in sizes.most_common(8)],
                  'group_size_histogram': dict(sorted(Counter(sizes.values()).items())),
                  'evaluation_overlap_groups': len(hits),
                  'evaluation_overlap_examples': [[g, v[:4]] for g, v in sorted(hits.items())[:8]]}


def summarize(rows):
    """Rows by pool: their state, their groups, and the rows in the dataset by track, role and direction."""
    out = {}
    for row in rows:
        pool = out.setdefault(POOL_OF[row['track']], {'rows': 0, 'states': Counter(), 'groups': set(), 'inside': defaultdict(lambda: defaultdict(Counter))})
        pool['rows'] += 1
        pool['states'][row['state']] += 1
        pool['groups'].add(row['group'])
        if row['state'] == 'IN_DATASET':
            pool['inside']['%s %s' % (row['track'], row['kind'])][row['role']][row['direction'] or 'text'] += 1
    return {pool: {'rows': p['rows'], 'states': dict(sorted(p['states'].items())), 'groups': len(p['groups']),
                   'in_dataset': {key: {role: dict(sorted(counts.items())) for role, counts in sorted(roles.items())}
                                  for key, roles in sorted(p['inside'].items())}}
            for pool, p in out.items()}


# ---- the protected texts and the inputs -----------------------------------------------------------------------

def protected_texts(root):
    """Normalized texts of the R7 training archive and of dev192, read from the archive the inventory recorded."""
    archive = Path(root) / 'r7' / R7_ARCHIVE['name']
    if common.sha256_file(archive) != R7_ARCHIVE['sha256'] or archive.stat().st_size != R7_ARCHIVE['bytes']:
        raise RuntimeError('the R7 archive is not the file the inventory recorded')
    with tarfile.open(archive, 'r:gz') as tar:
        blobs = {name: tar.extractfile(path).read() for name, path in R7_FILES.items()}
    for name, expected in R7_FILE_SHA256.items():
        if expected and common.sha(blobs[name]) != expected:
            raise RuntimeError('%s inside the R7 archive is not the file R39-D01 recorded' % name)
    train, panels = (json.loads(blobs[name].decode('utf-8')) for name in ('train', 'panels'))
    entries = []

    def add(prefix, row, zh, my):
        label = '%s:%s:%s' % (prefix, row['direction'], row['token_record_sha256'][:12])
        entries.extend([(label + ':zh', normalize(zh)), (label + ':my', normalize(my))])

    for row in train['rows']:
        add('r7-train', row, row['target'] if row['direction'] == 'my-zh' else row['source'],
            row['source'] if row['direction'] == 'my-zh' else row['target'])
    for row in panels['rows']:
        add('dev192', row, row['reference'] if row['direction'] == 'my-zh' else row['source'],
            row['source'] if row['direction'] == 'my-zh' else row['reference'])
    facts = {'archive': R7_ARCHIVE, 'files': {name: {'sha256': common.sha(blobs[name])} for name in blobs},
             'r7_train_rows': len(train['rows']), 'dev192_rows': len(panels['rows']),
             'dev192_screen_rows': sum(1 for r in panels['rows'] if r['screen']), 'protected_texts': len(entries)}
    return entries, facts


def load_inputs(root, d01_directory='d01-v2', d02_directory='d02'):
    """The rows D01 and D02 wrote, each file checked against the sha256 its receipt recorded."""
    items, dictionary, facts = [], [], {}
    for node, directory in (('D01', d01_directory), ('D02', d02_directory)):
        receipt = common.read_json(common.RESULTS / node / 'receipt.json')
        recorded = receipt['snapshot'] if node == 'D01' else receipt['snapshot_output']
        for name, expected in sorted(recorded.items()):
            path = Path(root) / directory / name
            digest = common.sha256_file(path)
            if digest != expected['sha256']:
                raise RuntimeError('%s output changed since its receipt: %s' % (node, name))
            facts['%s/%s' % (node, name)] = digest
            if name.startswith('items-'):
                items += [(name.split('-')[-1].split('.')[0], node, item) for item in common.read_jsonl(path)]
            elif name == 'docs-E1.jsonl':
                items += [('E1', node, item) for item in common.read_jsonl(path)]
            elif name == 'dictionary-E4.jsonl':
                dictionary = common.read_jsonl(path)
    return sorted(items, key=lambda triple: triple[2]['id']), dictionary, facts


def entity_lineage(dictionary):
    """Entity id -> lineage group, for the entities the E4 dictionary holds."""
    return {row['entity_id']: row['lineage_group_id'] for row in dictionary if row.get('lineage_group_id')}


# ---- the tokenizer step ----------------------------------------------------------------------------------------

def load_tokenizers():
    from transformers import AutoTokenizer
    return {name: AutoTokenizer.from_pretrained(path) for name, path in MODELS.items()}


def render(tokenizer, messages, generate):
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=generate, tokenize=True)
    if not isinstance(ids, list):
        ids = ids['input_ids']
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(x) for x in ids]


def user_messages(row):
    """The user turn: the translation prompt of the model card for a pair, the visible prefix for a gating case."""
    if row['kind'] == 'gating':
        return [{'role': 'user', 'content': row['source']}]
    from mtpruning.corpus import build_prompt
    first, second = row['direction'].split('-')
    return [{'role': 'user', 'content': build_prompt(first, second, row['source'])[0]}]


def tokenize_rows(rows, tokenizers, max_sequence=REFERENCE_MAX_SEQUENCE):
    """Prompt and response ids of every row that is in the dataset, for each model with its own chat template."""
    tokens, facts = {}, {}
    for name, tokenizer in tokenizers.items():
        eos, stats, out = tokenizer.eos_token_id, Counter(), {}
        differs, longest, tails = 0, 0, Counter()
        for row in rows:
            if row['state'] != 'IN_DATASET':
                continue
            if row['kind'] == 'doc':
                ids = [int(x) for x in tokenizer(row['text'], add_special_tokens=False)['input_ids']]
                out[row['id']] = {'ids': ids}
                stats['doc|%s|%s|rows' % (row['track'], row['role'])] += 1
                stats['doc|%s|%s|tokens' % (row['track'], row['role'])] += len(ids)
                key, full = None, ids
            else:
                user = user_messages(row)
                prompt = render(tokenizer, user, True)
                if not row['target']:
                    out[row['id']] = {'prompt_ids': prompt}
                    stats['gating|%s|%s|%s|prompt_only_rows' % (row['track'], row['role'], row['direction'])] += 1
                    key, full = None, prompt
                else:
                    full = render(tokenizer, user + [{'role': 'assistant', 'content': row['target']}], False)
                    if full[:len(prompt)] != prompt:
                        raise RuntimeError('the prompt is not a prefix of the conversation: %s' % row['id'])
                    response = full[len(prompt):]
                    # the turn is what the model produces up to its end token; a template may append after it
                    turn = response.index(eos) + 1 if eos in response else len(response)
                    parts = [int(x) for x in tokenizer(row['target'], add_special_tokens=False)['input_ids']] + [eos]
                    differs += response[:turn] != parts
                    if eos not in response:
                        stats['rows_without_an_end_token_in_the_turn'] += 1
                    if response[turn:]:
                        tails[common.canonical(response[turn:]).decode('ascii')] += 1
                    out[row['id']] = {'prompt_ids': prompt, 'response_ids': response[:turn], 'tail_ids': response[turn:]}
                    key = '%s|%s|%s|%s|' % (row['kind'], row['track'], row['role'], row['direction'])
                    stats[key + 'rows'] += 1
                    stats[key + 'prompt_tokens'] += len(prompt)
                    stats[key + 'supervised_tokens'] += turn
            if key:
                stats[key + 'rows_within_max_sequence'] += len(full) <= max_sequence
            longest = max(longest, len(full))
            if len(full) > max_sequence:
                stats['rows_over_max_sequence|%s' % row['track']] += 1
        tokens[name] = out
        facts[name] = {'class': type(tokenizer).__name__, 'length': len(tokenizer), 'eos_token_id': eos,
                       'bos_token_id': tokenizer.bos_token_id,
                       'rows_with_a_target': sum(v for k, v in stats.items() if k.endswith('|rows') and not k.startswith('doc|')),
                       'assistant_turn_is_target_then_eos': differs == 0,
                       'rows_where_the_turn_differs_from_target_then_eos': differs,
                       'template_after_the_end_token': dict(tails),
                       'longest_sequence': longest, 'max_sequence': max_sequence,
                       'rows_over_max_sequence': sum(v for k, v in stats.items() if k.startswith('rows_over_max_sequence|')),
                       'tokens': dict(sorted(stats.items()))}
    return tokens, facts


def fit_table(facts, summary):
    """The SFT fit pairs of each direction and their tokens under each tokenizer."""
    table = {}
    for direction in common.DIRECTIONS:
        entry = {'pairs': sum(roles.get('fit', {}).get(direction, 0)
                              for key, roles in summary.get('SFT', {}).get('in_dataset', {}).items()
                              if key.endswith(' pair'))}
        for name, fact in facts.items():
            entry[name] = {field: sum(fact['tokens'].get('pair|%s|fit|%s|%s' % (track, direction, field), 0)
                                      for track in POOLS['SFT'])
                           for field in ('prompt_tokens', 'supervised_tokens', 'rows_within_max_sequence')}
        table[direction] = entry
    return table


def run(data_root, out_name, snapshot_name):
    root, out = Path(data_root), Path(data_root) / snapshot_name
    items, dictionary, inputs = load_inputs(root)
    protected, protection = protected_texts(root)
    rows, removals = build(items, protected, entity_lineage(dictionary))
    tokens, facts = tokenize_rows(rows, load_tokenizers())
    summary = summarize(rows)
    # by construction: a group has one role, and a text lies in one group
    roles, texts, faults = {}, {}, []
    for row in rows:
        if roles.setdefault(row['group'], row['role']) != row['role']:
            faults.append(['role', row['id']])
        for language, values in side_texts(row).items():
            for text in values:
                if texts.setdefault((language, normalize(text)), row['group']) != row['group']:
                    faults.append(['text', row['id']])
    outputs = {}
    for name, table in sorted(tokens.items()):
        data = b''.join(common.canonical({'id': key, **value}) + b'\n' for key, value in sorted(table.items()))
        path = out / ('tokens-%s.jsonl' % name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as handle:
            handle.write(data)
        outputs[path.name] = {'sha256': common.sha(data), 'rows': len(table)}
    digest, count = d01.write_jsonl_new(out / 'rows.jsonl', rows)
    outputs['rows.jsonl'] = {'sha256': digest, 'rows': count}
    fit = fit_table(facts, summary)
    control = removals['isolation_control']
    passed = all(fit[d]['pairs'] > 0 for d in common.DIRECTIONS) and not faults \
        and control['queries'] > 0 and control['found'] == control['queries'] \
        and all(f['assistant_turn_is_target_then_eos'] for f in facts.values())
    receipt = {
        'node': NODE, 'title': common.node(NODE)['title'], 'status': 'BLOCKED' if passed else 'FAILED_TECHNICAL',
        'structure_passed': passed, 'semantic_review': 'PENDING',
        'resume_point': 'use admission.py to verify a purpose-specific semantic review',
        'recorded_at': common.now(), 'operator': OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(['common.py', 'd01_recover.py', 'd03_build.py']), 'host': common.host_facts(),
        'data_root': str(data_root), 'inputs': inputs, 'protection': protection,
        'pools': {pool: list(tracks) for pool, tracks in POOLS.items()}, 'seed': SEED, 'split_of_1000': list(SPLIT),
        'roles': {'fit': 'candidate for review, no training admission', 'cal': 'chooses the checkpoint and the settings',
                  'dev_probe': 'the dev split of this dataset, frozen here; not the registered panel dev192'},
        'near_duplicate_rule': 'normalized character trigram Jaccard >= %.2f, the rule of R7 (textutil)' % common.NEAR_DUPLICATE_JACCARD,
        'summary': summary, 'removals': removals, 'sft_fit': fit, 'self_checks': {'faults': faults},
        'max_sequence': REFERENCE_MAX_SEQUENCE, 'tokenizers': facts, 'snapshot': outputs,
        'length': 'counted against the reference budget per model and applied by the training node; no row is taken '
                  'out for length here',
        'gating_prompt': 'the visible prefix as the user message, no translation template; the format F02 uses is decided there',
        'not_merged': ['the 600 ALT-derived rows of the R7 training archive: the data README excludes ALT110 by the '
                       'Owner decision and lists it under what does not flow back; the rows are in the isolation '
                       'index, so their cal and dev_probe roles stay protected'],
        'not_proven': [
            'Fidelity of any row: only structural candidates enter the pools.',
            'Semantic grouping beyond the recorded families, lineage groups, entities and the near-duplicate rule.',
            'No independent evaluation set was built: Q01 has none until one is constructed, isolated and sealed.',
        ],
        'scope': 'R39_DENSE_R1_D03_DATASET_NOT_TRAINING_ADMISSION_NOT_AN_EVALUATION_ASSET',
    }
    digest = common.write_new(common.RESULTS / NODE / out_name, receipt)
    return receipt, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    parser.add_argument('--out', default='receipt.json')
    parser.add_argument('--snapshot-dir', default='d03')
    args = parser.parse_args()
    receipt, digest = run(args.data_root, args.out, args.snapshot_dir)
    print(json.dumps({'node': NODE, 'status': receipt['status'], 'summary': receipt['summary'],
                      'sft_fit': receipt['sft_fit'], 'receipt_sha256': digest}, ensure_ascii=False))
    return 0 if receipt['status'] == 'PASS' else 3


if __name__ == '__main__':
    raise SystemExit(main())
