"""P01: the generation budget of a row, registered before any generation. CPU; needs transformers.

  python -I -B scripts/r39_specialization/p01_baseline/p01_budget.py [--data-root DIR] [--out NAME]

The cap of R39-D01 came from the tokens of the reference translation (plus 48, at most 384), and the
7B hit it on 27 of the 96 zh-my rows of dev192. The budget here is a function of the source alone:
the tokens of the source text under the tokenizer of the model, a base, and a slope per model and
direction. The slope is twice the largest ratio of translation tokens to source tokens over the SFT
fit pairs of D03 (training rows; no reference of an evaluation row is read), rounded up and at least
1: every fit pair lies inside its budget and a translation has twice the longest ratio to end by
itself.

    max_new_tokens = min(1536, 64 + slope x source_tokens)

and never more than the context leaves after the prompt. The R39-D01 cap of each development row is
computed for comparison only. Raw text and token ids stay in DATA_ROOT; the file written here holds
counts and hashes.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
SCRIPTS = NODES.parent
REPO = SCRIPTS.parent
for _p in (NODES, SCRIPTS / 'r39_dense', SCRIPTS / 'r38_r4' / 'l02', REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import dense_plan as plan  # noqa: E402  the cap rule and the panel identity of R39-D01

NODE = 'P01'
PART = 'generation_budget'
OPERATOR = {'actor_role': 'builder', 'operator_kind': 'other', 'operator_id': 'zcode:builder-i152',
            'session_ref': 'zcode-local-sess-f8835396-20261220', 'transport_actor': 'kaicreator-mm', 'task': '#152'}
MODELS = {'hy-mt3-1.8b': 'Hy-MT3-1.8B', 'hy-mt3-7b': 'Hy-MT3-7B'}
HF = {'hy-mt3-1.8b': '/home/cc/.cache/mt-pruning/r39-r1-hf/hy-mt3-1.8b',
      'hy-mt3-7b': '/home/cc/.cache/mt-pruning/r39-r1-hf/hy-mt3-7b'}
SFT_TRACKS = ('FT', 'B2', 'B6')
BASE, CEILING, CONTEXT, SLOPE_FACTOR = 64, 1536, 2048, 2.0
RULE = ('max_new_tokens = min(%d, %d + slope x source_tokens), and never more than the %d of the context '
        'left after the prompt' % (CEILING, BASE, CONTEXT))
PANEL = 'r7/r38-r7-a03-panels-v1/panels.json'


def quantile(values, share):
    """The nearest-rank quantile of a list."""
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, max(0, math.ceil(share * len(values)) - 1))]


def slope(source_tokens, target_tokens):
    """Twice the largest target-to-source ratio of the fit pairs, rounded up, at least 1."""
    largest = max((t / max(1, s) for s, t in zip(source_tokens, target_tokens)), default=0.0)
    return max(1, math.ceil(SLOPE_FACTOR * largest)), largest


def budget(source_tokens, slope_):
    return int(min(CEILING, BASE + slope_ * max(0, source_tokens)))


def source_tokens(tokenizer, text):
    return len(tokenizer(text, add_special_tokens=False)['input_ids'])


def d03_inputs(root, model):
    """The fit pairs of the SFT pool with their token counts under one model, the D03 files verified."""
    receipt = common.read_json(common.RESULTS / 'D03' / 'receipt.json')
    facts = {}
    for name in ('rows.jsonl', 'tokens-%s.jsonl' % model):
        digest = common.sha256_file(Path(root) / 'd03-v2' / name)
        if digest != receipt['snapshot'][name]['sha256']:
            raise RuntimeError('D03 output changed since its receipt: %s' % name)
        facts[name] = digest
    tokens = {}
    for line in common.read_jsonl(Path(root) / 'd03-v2' / ('tokens-%s.jsonl' % model)):
        tokens[line['id']] = line
    pairs = []
    for row in common.read_jsonl(Path(root) / 'd03-v2' / 'rows.jsonl'):
        if row['kind'] == 'pair' and row['track'] in SFT_TRACKS and row['role'] == 'fit':
            pairs.append((row['direction'], row['source'], len(tokens[row['id']]['response_ids']) - 1))
    return pairs, facts


def dev192(root):
    """The development rows of dev192 from the archive D03 verified (the identity R39-D01 recorded)."""
    path = Path(root) / PANEL
    expected = plan.PANEL_FILES['dev192'][1]
    if common.sha256_file(path) != expected:
        raise RuntimeError('dev192 is not the panel file R39-D01 recorded')
    return common.read_json(path)['rows'], expected


def register(data_root, out_name='budget.json'):
    """The slopes from the fit pairs and the budget of every development row, written once."""
    from transformers import AutoTokenizer
    from mtpruning.corpus import build_prompt
    rows, panel_sha = dev192(data_root)
    models, inputs = {}, {}
    for model in MODELS:
        tokenizer = AutoTokenizer.from_pretrained(HF[model])
        pairs, facts = d03_inputs(data_root, model)
        inputs.update({'D03/%s' % name: digest for name, digest in sorted(facts.items())})
        dev = {}
        for row in rows:
            first, second = row['direction'].split('-')
            messages = [{'role': 'user', 'content': build_prompt(first, second, row['source'])[0]}]
            ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
            ids = ids if isinstance(ids, list) else ids['input_ids']
            dev[row['token_record_sha256']] = (row['direction'], source_tokens(tokenizer, row['source']), len(ids),
                                               plan.dense_cap(row['generation_cap'], source_tokens(tokenizer, row['reference']), len(ids)))
        entry = {}
        for direction in common.DIRECTIONS:
            source = [source_tokens(tokenizer, text) for d, text, _ in pairs if d == direction]
            target = [tokens for d, _, tokens in pairs if d == direction]
            k, largest = slope(source, target)
            ratios = sorted(t / max(1, s) for s, t in zip(source, target))
            own = [v for v in dev.values() if v[0] == direction]
            new = [min(budget(src, k), CONTEXT - prompt) for _, src, prompt, _ in own]
            entry[direction] = {
                'slope': k, 'fit_pairs': len(source), 'largest_fit_ratio': largest,
                'fit_ratio_p50': quantile(ratios, 0.5), 'fit_ratio_p99': quantile(ratios, 0.99),
                'fit_pairs_inside_the_budget': sum(t <= budget(s, k) for s, t in zip(source, target)),
                'dev192_source_tokens': {'min': min(v[1] for v in own), 'p50': quantile([v[1] for v in own], 0.5),
                                         'max': max(v[1] for v in own)},
                'dev192_budget': {'min': min(new), 'p50': quantile(new, 0.5), 'max': max(new),
                                  'rows_wider_than_the_r39_d01_cap': sum(a > v[3] for a, v in zip(new, own)),
                                  'r39_d01_cap_max': max(v[3] for v in own)}}
        models[model] = entry
    value = {
        'node': NODE, 'part': PART, 'status': 'REGISTERED_BEFORE_GENERATION', 'recorded_at': common.now(),
        'operator': OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(['p01_baseline/p01_budget.py']), 'host': common.host_facts(),
        'rule': RULE, 'base': BASE, 'ceiling': CEILING, 'context': CONTEXT, 'slope_factor': SLOPE_FACTOR,
        'slope_derivation': 'twice the largest ratio of translation tokens to source tokens over the SFT fit pairs '
                            'of D03 (FT, B2, B6 with the role fit), rounded up and at least 1; source tokens are '
                            'counted on the source text alone',
        'not_derived_from': 'the reference translation of any row. The cap of R39-D01 (the reference in the dense '
                            'tokenizer plus 48, at most 384) is computed on the same rows for comparison only',
        'models': models, 'inputs': inputs, 'dev192': {'rows': len(rows), 'panels_sha256': panel_sha},
        'meaning': 'a budget and nothing else: no threshold of the development gate is set here',
        'scope': 'R39_DENSE_R1_P01_GENERATION_BUDGET_REGISTERED_BEFORE_GENERATION',
    }
    return value, common.write_new(common.RESULTS / NODE / out_name, value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    parser.add_argument('--out', default='budget.json')
    args = parser.parse_args()
    value, digest = register(args.data_root, args.out)
    print(json.dumps({'node': NODE, 'part': PART, 'status': value['status'],
                      'slopes': {m: {d: v['slope'] for d, v in e.items()} for m, e in value['models'].items()},
                      'dev192_budget': {m: {d: v['dev192_budget'] for d, v in e.items()} for m, e in value['models'].items()},
                      'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
