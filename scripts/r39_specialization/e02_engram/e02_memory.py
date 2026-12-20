"""E02: the trainable memory of the 1.8B, addressed by the keys of the index E01 verified.

  python -I -B scripts/r39_specialization/e02_engram/e02_memory.py address [--raw DIR]

The address: every key of the cells E01 verified on dev_probe (my-zh grapheme was closed on cal and is
not an address), matched in a source the way R8 N01 matched them: token keys of one to three model
tokens, one grapheme cluster, phrases of two to four units; where families overlap in a source the
longer and better supported match is kept. A hit is written at the last prompt token of the matched
key, so it never lies after the source. Keys with a second supported sense are refused: no hit.

The memory: one trainable vector a key (it starts as the mean input embedding of the tokens of the
sense the index stored), a context gate read from the hidden state at the hit, and an output projection
that starts at zero. So the base with the memory as it starts is the base (zero injection); a request
without a match is the base (miss equivalence); the hits of a request come from its own prompt and
nothing is kept between requests (isolation); a hit lies in the prompt, before the answer (the future
is not read). Raw keys and senses stay on the V100; results hold counts and hashes.
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
SCRIPTS = NODES.parent
for _p in (HERE, NODES, NODES / 'p01_baseline', NODES / 'e01_memory', NODES / 'f01_sft', NODES / 'p02_smoke', SCRIPTS.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import e01_coverage  # noqa: E402
import p01_budget  # noqa: E402

NODE = 'E02'
MODEL = 'hy-mt3-1.8b'
ARM = 'hf18-fp16'
HIDDEN, DIM = 2048, 2048
SEED = 20261218                        # the seed of the family bootstrap of R8, for the derangement
MARKER = '__R39_E02_SOURCE_5C1D__'
EMBEDDING = 'model.embed_tokens'       # where the memory writes: the input of the first of the 32 layers
ADAPTER = {'modules': ('q_proj',), 'r': 38, 'lora_alpha': 76, 'lora_dropout': 0.0}
FUNCTIONAL = ('zero_injection', 'miss_equivalence', 'future_isolation', 'request_isolation', 'conflict_refusal',
              'learnable', 'reload')


def module():
    return e01_coverage.r8()


def address(fit, raw):
    """The keys of the verified cells from their frozen tables: one numbered entry a key, and the tables as
    the selection of R8 reads them."""
    reading, raw = module(), Path(raw)
    keys, tables = [], {}
    for direction in common.DIRECTIONS:
        tables[direction] = {}
        for kind in reading.KEY_TYPES:
            cell = fit['cal'][direction][kind]
            if cell['closed_on_cal']:
                continue
            chosen = cell['chosen']
            path = raw / reading.table_name(direction, kind, chosen['support'], chosen['dominance'], chosen['occurrence'])
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != chosen['sha256']:
                raise RuntimeError('%s is not the frozen table of fit.json' % path.name)
            table = {}
            for item in json.loads(data):
                key = tuple(item['key'])
                table[key] = dict(item, key=key, index=len(keys))
                keys.append({'index': len(keys), 'direction': direction, 'family': kind, 'key': list(key),
                             'sense': item['target_candidates'][0], 'support': item['support'],
                             'dominance': item['dominance'], 'collision': bool(item['collision'])})
            tables[direction][kind] = table
    return keys, tables


def address_facts(keys):
    """The address in counts and hashes; no key, no sense."""
    out = {'keys': len(keys), 'sha256': hashlib.sha256(common.canonical(keys)).hexdigest(), 'by_direction': {}}
    for direction in common.DIRECTIONS:
        mine = [k for k in keys if k['direction'] == direction]
        out['by_direction'][direction] = {
            'keys': len(mine), 'with_a_second_sense': sum(k['collision'] for k in mine),
            'by_family': {kind: sum(k['family'] == kind for k in mine) for kind in sorted({k['family'] for k in mine})}}
    return out


def matches(source, direction, tables, segment):
    """The matches of one source over its families with their character spans: longest and best supported
    first, not overlapping; a refused match (a key with a second sense) keeps its place."""
    spans = module().gm.grapheme_spans(source)
    found = []
    for kind, table in tables[direction].items():
        for match in module().select(kind, source, table, segment):
            if kind == 'token':
                tokens = segment.tokens(source)
                first, last = tokens[match['start']], tokens[match['start'] + match['length'] - 1]
                low, high = spans[first[0]][1], spans[last[1] - 1][2]
            else:
                low, high = spans[match['start']][1], spans[match['start'] + match['length'] - 1][2]
            found.append({'family': kind, 'key': match['key'], 'low': low, 'high': high, 'support': match['support'],
                          'dominance': match['dominance'], 'collision': bool(match['collision'])})
    found.sort(key=lambda m: (-(m['high'] - m['low']), -m['support'], -m['dominance'], m['low'], m['family']))
    used, kept = [], []
    for match in found:
        if any(match['low'] < high and low < match['high'] for low, high in used):
            continue
        used.append((match['low'], match['high']))
        kept.append(match)
    return kept


def prompt(tokenizer, direction, source):
    """The prompt of a row as P01 builds it: the user text, the rendered text and the ids."""
    from mtpruning.corpus import build_prompt
    first, second = direction.split('-')
    user, _ = build_prompt(first, second, source)
    messages = [{'role': 'user', 'content': user}]
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    return user, text, [int(x) for x in (ids if isinstance(ids, list) else ids['input_ids'])]


def source_span(text, direction, tokenizer):
    """Where the source lies in the rendered prompt: between the prefix and the suffix of a prompt of the same
    form around a marker."""
    from mtpruning.corpus import build_prompt
    first, second = direction.split('-')
    marked, _ = build_prompt(first, second, MARKER)
    rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': marked}], add_generation_prompt=True,
                                             tokenize=False)
    if rendered.count(MARKER) != 1:
        raise RuntimeError('the source marker is not unique in the prompt')
    prefix, suffix = rendered.split(MARKER)
    if not text.startswith(prefix) or not text.endswith(suffix):
        raise RuntimeError('the prompt is not of the form the marker shows')
    return len(prefix), len(text) - len(suffix) if suffix else len(text)


def hits(text, ids, source, direction, tables, segment, tokenizer):
    """The hits of one request: the last prompt token of every match, with its key; the matches on refused keys
    are counted apart. The ids must be the tokenization of the text and the source must be in the prompt once."""
    low, high = source_span(text, direction, tokenizer)
    if text[low:high] != source:
        raise RuntimeError('the source is not where the marked prompt puts it')
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if [int(x) for x in encoded['input_ids']] != [int(x) for x in ids]:
        raise RuntimeError('the prompt ids are not the tokenization of the prompt text')
    offsets = encoded['offset_mapping']
    out, refused = [], 0
    for match in matches(source, direction, tables, segment):
        inside = [n for n, (a, b) in enumerate(offsets) if a < low + match['high'] and b > low + match['low'] and b > a]
        if not inside:
            continue
        if match['collision']:
            refused += 1
            continue
        out.append({'position': max(inside), 'index': tables[direction][match['family']][match['key']]['index'],
                    'family': match['family'], 'support': match['support'], 'length': match['high'] - match['low']})
    return out, refused


def pairs(row):
    """The hits of a row in the form the memory reads: (position, number of the key)."""
    return [(h['position'], h['index']) for h in row.get('hits', ())]


def training_rows(rows, keys, tables, segment, tokenizer, sources=None):
    """The rows of D03 with their hits, from the prompt of each row; the answer is never looked at."""
    sources = sources or {r['id']: r['source'] for r in e01_coverage.d03_rows()[0]}
    facts = {'rows': 0, 'rows_with_a_hit': {d: 0 for d in common.DIRECTIONS}, 'hits': 0, 'refused': 0,
             'keys': len(keys), 'max_position_before_the_answer': True}
    for row in rows:
        _, text, ids = prompt(tokenizer, row['direction'], sources[row['id']])
        answer = sum(label == -100 for label in row['labels'])        # the prompt is the unsupervised part
        if ids != row['input_ids'][:answer]:
            raise RuntimeError('the prompt of row %s is not rebuilt as D03 tokenized it' % row['id'])
        row['hits'], refused = hits(text, ids, sources[row['id']], row['direction'], tables, segment, tokenizer)
        facts['rows'] += 1
        facts['rows_with_a_hit'][row['direction']] += bool(row['hits'])
        facts['hits'] += len(row['hits'])
        facts['refused'] += refused
        facts['max_position_before_the_answer'] &= all(h['position'] < answer for h in row['hits'])
    return facts


def hint_of(row, keys, decode=None, max_hints=8, max_bytes=2048):
    """The retrieval data of a row for the prompt-side control, in the form of R6.1: the matched keys with
    the sense the index stored, capped in count and bytes. A key of model tokens is written as text through
    `decode`, one token at a time, and is left out when there is no decode. The reference is never an input."""
    selected = []
    for hit in row.get('hits', ()):
        key = keys[hit['index']]
        if key['family'] == 'token' and decode is None:
            continue
        selected.append({'source_pattern': key['key'] if key['family'] != 'token' else [decode(t) for t in key['key']],
                         'target_candidates': [key['sense']], 'support': hit['support']})
    selected = selected[:max_hints]
    omitted = max(0, len(row.get('hits', ())) - len(selected))
    while True:
        text = json.dumps({'translation_memory': selected, 'omitted': omitted}, ensure_ascii=False, sort_keys=True)
        if len(text.encode('utf-8')) <= max_bytes or not selected:
            return text, len(selected), omitted
        omitted += 1
        selected.pop()


def sense_vectors(keys, tokenizer, embedding):
    """The starting vector of every key: the mean input embedding of the tokens of its stored sense, or zeros
    when the sense has no token."""
    import torch
    vectors = torch.zeros(len(keys), embedding.shape[1], device=embedding.device)
    for key in keys:
        tokens = tokenizer(''.join(key['sense']), add_special_tokens=False)['input_ids']
        if tokens:
            vectors[key['index']] = embedding[torch.tensor(tokens)].float().mean(0)
    return vectors


def shuffled(memory, seed=SEED):
    """The same memory with its vectors passed along among the keys: a derangement, so no key keeps its own
    vector. Memory that cannot be right by content."""
    import torch
    count = memory.table.shape[0]
    order, rng = None, random.Random(seed)
    while order is None or any(a == b for a, b in enumerate(order)):
        order = list(range(count))
        rng.shuffle(order)
    memory.table.data = memory.table.data[torch.tensor(order)].clone()
    return memory


def memory_of(base, keys, tokenizer, hidden=HIDDEN, dim=DIM):
    """A new memory over the address, starting from the input embeddings of the base."""
    import torch
    from e02_torch import Memory
    torch.manual_seed(0)
    return Memory(len(keys), hidden, dim, vectors=sense_vectors(keys, tokenizer, base.get_input_embeddings().weight))


def load_memory(path, count, hidden=HIDDEN, dim=DIM):
    """A saved memory over the same number of keys."""
    import torch
    from e02_torch import Memory
    memory = Memory(count, hidden, dim)
    memory.load_state_dict(torch.load(str(path), map_location='cpu', weights_only=True))
    memory.eval()
    return memory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['address'])
    parser.add_argument('--raw', default='/home/cc/.cache/mt-pruning/r39-r1-e01-raw')
    args = parser.parse_args()
    fit = common.read_json(common.RESULTS / 'E01' / 'fit.json')
    keys, tables = address(fit, args.raw)
    print(json.dumps({'node': NODE, **address_facts(keys)}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
