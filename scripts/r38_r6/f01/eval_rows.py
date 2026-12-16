"""R38-R6 F01: the rows of the final comparison, rebuilt from the research contract.

F01 compares the original K128, the original K64, the R5 best checkpoint and the R6 best
checkpoint on evaluation-only groups that no R5 or R6 batch trained, probed or selected on:
the 64 fresh rows and the 32 retention rows of the R38-R1 research contract
(`INTERNAL_NONTRAINING_RESEARCH_EVALUATION`, `train_allowed` false). Every row is rebuilt
on the V100 from the pinned public sources and checked against the contract before anything
is generated: the source and the reference by sha256, the prompt text, the prompt token ids
and the native request by their hashes, exactly as `prepare_inputs.py` bound the calibration
and selection rows. Of the TICO19 candidates only the ten rows the contract binds are read.
The Final sets (native200, FINAL_NEW, #13) are not read here.

Torch-free; the prompt builder and the tokenizer are injected, so the binding is testable.
"""
import csv
import hashlib
import io
import json

DIRECTIONS = ('my-zh', 'zh-my')
ROLES = ('fresh', 'retention')
CORPORA = ('OmniL2L', 'TICO19')
EXPECTED = {  # rows per role, direction and corpus
    ('fresh', 'my-zh', 'OmniL2L'): 32, ('fresh', 'zh-my', 'OmniL2L'): 32,
    ('retention', 'my-zh', 'OmniL2L'): 10, ('retention', 'my-zh', 'TICO19'): 6,
    ('retention', 'zh-my', 'OmniL2L'): 12, ('retention', 'zh-my', 'TICO19'): 4}
ALLOWED_USE = 'INTERNAL_NONTRAINING_RESEARCH_EVALUATION'
CONTRACT = ('docs/research/r38-r1/a01/final-research-contract.json',
            'd21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0')
CSV = ('r38-r1-a01-data-v1/burmese-chinese.csv',
       '4947fa6b539b5979a0f6dea47707a3c93468080e25b8af3e0940cd1c83153f82')
SPEC = ('r38-r1-a01-quota-v1/request-spec.json',
        'd7ada97740674b58aac9aaa75709915e66df156ebd7af16c32cdf0957921e2e4')
PROJECTION = 'r38-r1-a01-quota-v1/quota-public-projection.json'
COLUMN = {'my': 'burmese', 'zh': 'chinese'}
EOS = 120025
# The generation cap of the final comparison: the headroom rule of the development panel
# (reference + 48, at least 64) with a wider ceiling, because these rows are longer.
MIN_CAP, HEADROOM, MAX_CAP = 64, 48, 384
NATIVE_CONTEXT = 2048
KEYS = ('group', 'role', 'corpus', 'direction', 'ids', 'start', 'reference', 'reference_tokens',
        'generation_cap', 'token_record_sha256', 'request_sha256', 'source_sha256', 'reference_sha256',
        'prompt_token_sha256')


def sha(value):
    data = value if isinstance(value, bytes) else value.encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def canon(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def generation_cap(reference_tokens):
    return min(MAX_CAP, max(MIN_CAP, reference_tokens + HEADROOM))


def order(row):
    """The fixed order of the comparison rows: direction, role, corpus, then the group.
    Contract rows and built rows both carry these four fields."""
    return (DIRECTIONS.index(row['direction']), ROLES.index(row['role']),
            CORPORA.index(row.get('corpus', row.get('source_corpus'))), row['group'])


def select(contract):
    """The fresh and the retention rows of the contract, in a fixed order. Any other row,
    and any bound row that is not evaluation-only, is an error rather than silently skipped."""
    chosen = []
    for row in contract['rows']:
        if row['role'] not in ROLES:
            continue
        if (row['allowed_use'] != ALLOWED_USE or row['train_allowed'] or row['protected']
                or row['source_corpus'] not in CORPORA or row['direction'] not in DIRECTIONS):
            raise ValueError('a bound evaluation row is not evaluation-only: %s' % row['group'])
        chosen.append(row)
    counts = {}
    for row in chosen:
        key = (row['role'], row['direction'], row['source_corpus'])
        counts[key] = counts.get(key, 0) + 1
    if counts != EXPECTED:
        raise ValueError('the fresh and retention rows are not the 96 bound rows: %s' % sorted(counts.items()))
    if len({row['group'] for row in chosen}) != len(chosen):
        raise ValueError('a group is bound twice')
    return sorted(chosen, key=order)


def csv_lines(raw):
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))


def texts(entry, lines, projection):
    """(source, reference) of one bound row from its pinned public source, checked by sha256."""
    if entry['source_corpus'] == 'OmniL2L':
        number = int(entry['id'])  # the contract id is the 1-based line of the CSV
        if not 1 <= number <= len(lines):
            raise ValueError('CSV line outside the file: %s' % entry['group'])
        line = lines[number - 1]
        if 'id' in line and line['id'] != entry['id']:
            raise ValueError('the CSV id column disagrees with the line number: %s' % entry['group'])
        first, second = entry['direction'].split('-')
        source, reference = line[COLUMN[first]], line[COLUMN[second]]
    else:
        bound = [item for item in projection if item.get('group') == entry['group']]
        if len(bound) != 1:
            raise ValueError('the bound TICO19 row is not in the public projection: %s' % entry['group'])
        source, reference = bound[0]['source'], bound[0]['reference']
    source, reference = source.strip(), reference.strip()
    if sha(source) != entry['source_sha256'] or sha(reference) != entry['reference_sha256']:
        raise ValueError('source or reference does not match the contract: %s' % entry['group'])
    return source, reference


def build(contract, csv_raw, projection, spec, *, build_prompt, prompt_ids, tokenize):
    """The 96 evaluation rows. `prompt_ids(prompt)` applies the chat template to the prompt
    of the pinned prompt builder; `tokenize(text)` gives the ids of a text without special
    tokens (the reference length only). Both as in R38-R1."""
    lines, rows = csv_lines(csv_raw), []
    for entry in select(contract):
        source, reference = texts(entry, lines, projection)
        first, second = entry['direction'].split('-')
        prompt, _ = build_prompt(first, second, source)
        ids = list(prompt_ids(prompt))
        if (sha(prompt) != entry['prompt_text_sha256'] or sha(canon(ids)) != entry['prompt_token_sha256']
                or sha(canon(dict(spec, prompt=ids))) != entry['request_sha256']
                or len(ids) != entry['prompt_tokens']):
            raise ValueError('prompt, token ids or request do not match the contract: %s' % entry['group'])
        reference_ids = list(tokenize(reference)) + [EOS]
        rows.append({
            'group': entry['group'], 'role': entry['role'], 'corpus': entry['source_corpus'],
            'direction': entry['direction'], 'ids': ids, 'start': len(ids), 'reference': reference,
            'reference_tokens': len(reference_ids), 'generation_cap': generation_cap(len(reference_ids)),
            'token_record_sha256': sha(canon(ids)), 'request_sha256': entry['request_sha256'],
            'source_sha256': entry['source_sha256'], 'reference_sha256': entry['reference_sha256'],
            'prompt_token_sha256': entry['prompt_token_sha256']})
    return rows


def validate(rows, known_groups=()):
    """Structural check of a built or loaded panel: the bound rows and nothing else, every
    row shaped for generation, no row shared with a panel any training or selection read."""
    if not rows:
        raise ValueError('no rows')
    counts = {}
    for row in rows:
        if tuple(sorted(row)) != tuple(sorted(KEYS)):
            raise ValueError('a row does not carry exactly the panel keys: %s' % row.get('group'))
        if (row['role'] not in ROLES or row['corpus'] not in CORPORA or row['direction'] not in DIRECTIONS
                or not row['ids'] or row['start'] != len(row['ids']) or not row['reference']):
            raise ValueError('a malformed row: %s' % row['group'])
        key = (row['role'], row['direction'], row['corpus'])
        counts[key] = counts.get(key, 0) + 1
        if (row['token_record_sha256'] != sha(canon(row['ids']))
                or row['generation_cap'] != generation_cap(row['reference_tokens'])
                or row['start'] + row['generation_cap'] > NATIVE_CONTEXT
                or row['group'] in known_groups):
            raise ValueError('a row fails its own checks: %s' % row['group'])
    if counts != EXPECTED:
        raise ValueError('not the 96 bound rows: %s' % sorted(counts.items()))
    groups = [row['group'] for row in rows]
    if len(set(groups)) != len(groups):
        raise ValueError('a group is in the panel twice')
    if rows != sorted(rows, key=order):
        raise ValueError('the rows are not in the fixed order')


def summarize(rows):
    """Counts and lengths of a built panel: no text."""
    summary = {'rows': len(rows), 'per_group': {}, 'caps': {}}
    for role, direction, corpus in sorted(EXPECTED):
        subset = [r for r in rows if (r['role'], r['direction'], r['corpus']) == (role, direction, corpus)]
        summary['per_group']['%s:%s:%s' % (role, direction, corpus)] = {
            'rows': len(subset), 'prompt_tokens_max': max(r['start'] for r in subset),
            'reference_tokens_max': max(r['reference_tokens'] for r in subset)}
    for row in rows:
        summary['caps'][str(row['generation_cap'])] = summary['caps'].get(str(row['generation_cap']), 0) + 1
    summary['caps'] = dict(sorted(summary['caps'].items(), key=lambda item: int(item[0])))
    summary['prompt_plus_cap_max'] = max(r['start'] + r['generation_cap'] for r in rows)
    return summary
