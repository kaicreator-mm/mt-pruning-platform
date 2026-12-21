"""F01: the development gate of a candidate against its base, paired row by row. Torch-free.

  python -I -B scripts/r39_specialization/f01_sft/f01_gate.py --base RECORDS --candidate RECORDS --out GATE.json

Both record files come from p01_hf.py on the same runtime and budget: the base from P01, the
candidate from the same script with the saved adapters. For the SCREEN-64 rows and for all of dev192,
by direction: the sentence-mean chrF++ of each arm and their paired difference with a bootstrap over
semantic families, the corpus-level chrF++ and its paired bootstrap over rows, the rows improved,
worsened and the same, how the rows ended, and the flags.

The mechanical step of the gate is decided here; the classes correct, minor and major are read by an
author only for a candidate that passes it. Raw text stays in the record files on the V100.

A candidate that carries a block after the user text of some rows (the hint arm of E02) is gated with
--appended: reconstruct every token and budget from the registered index and panel. Then
the gate writes what the blocks did under `pairing`. The readings are the same.
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import p01_scores  # noqa: E402

FAMILY_RESAMPLES, ROW_RESAMPLES, SEED = 1000, 2000, 42
FLAGS = ('digit_multiset_diff', 'wrapped_in_backticks', 'stuck_words')


def mean(values):
    return sum(values) / len(values) if values else None


def interval(values):
    values = sorted(values)
    return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]]


def records(path):
    """A record file of p01_hf.py: one JSON list."""
    value = common.read_json(path)
    if not isinstance(value, list):
        raise RuntimeError('%s is not the list p01_hf.py writes' % path)
    return value


def paired(base, candidate):
    """Rows by key present in both files, and the keys that are not."""
    left = {row['key']: row for row in base}
    right = {row['key']: row for row in candidate}
    if len(left) != len(base) or len(right) != len(candidate):
        raise RuntimeError('duplicate record key')
    common_keys = sorted(set(left) & set(right))
    return [(left[k], right[k]) for k in common_keys], sorted(set(left) ^ set(right))


def family_bootstrap(pairs, resamples=FAMILY_RESAMPLES, seed=SEED):
    """The 95% interval of the sentence-mean difference, resampling semantic families."""
    families = {}
    for base, candidate in pairs:
        families.setdefault(base['family'], []).append(candidate['chrfpp'] - base['chrfpp'])
    groups = list(families.values())
    if len(groups) < 2:
        return None
    rng, out = random.Random(seed), []
    for _ in range(resamples):
        picked = [rng.choice(groups) for _ in groups]
        out.append(mean([value for group in picked for value in group]))
    return interval(out)


def row_bootstrap(pairs, resamples=ROW_RESAMPLES, seed=SEED):
    """The 95% interval of the corpus-level difference, resampling rows in pairs."""
    if len(pairs) < 2:
        return None
    statistics = [(p01_scores.segment_statistics(b['text'], b['text_reference']),
                   p01_scores.segment_statistics(c['text'], c['text_reference'])) for b, c in pairs]
    rng, out = random.Random(seed), []
    for _ in range(resamples):
        picked = [rng.choice(statistics) for _ in statistics]
        out.append(p01_scores.corpus_chrfpp([c for _, c in picked]) - p01_scores.corpus_chrfpp([b for b, _ in picked]))
    return interval(out)


def report(pairs):
    """One set of paired rows of one direction."""
    if not pairs:
        return {'rows': 0}
    deltas = [c['chrfpp'] - b['chrfpp'] for b, c in pairs]
    out = {
        'rows': len(pairs), 'families': len({b['family'] for b, _ in pairs}),
        'chrfpp_sentence_mean': {'base': mean([b['chrfpp'] for b, _ in pairs]), 'candidate': mean([c['chrfpp'] for _, c in pairs]),
                                 'difference': mean(deltas),
                                 'family_bootstrap_95': family_bootstrap(pairs)},
        'chrfpp_corpus': {
            'base': p01_scores.corpus_chrfpp([p01_scores.segment_statistics(b['text'], b['text_reference']) for b, _ in pairs]),
            'candidate': p01_scores.corpus_chrfpp([p01_scores.segment_statistics(c['text'], c['text_reference']) for _, c in pairs])},
        'rows_improved': sum(d > 0 for d in deltas), 'rows_worsened': sum(d < 0 for d in deltas), 'rows_same': sum(d == 0 for d in deltas),
        'rows_with_another_text': sum(b['text_sha256'] != c['text_sha256'] for b, c in pairs),
        'base': arm_facts([b for b, _ in pairs]), 'candidate': arm_facts([c for _, c in pairs]),
    }
    out['chrfpp_corpus']['difference'] = out['chrfpp_corpus']['candidate'] - out['chrfpp_corpus']['base']
    out['chrfpp_corpus']['row_bootstrap_95'] = row_bootstrap(pairs)
    return out


def arm_facts(rows):
    return {'hit_the_budget': sum(r['finish'] == 'budget' for r in rows), 'ended_by_the_end_token': sum(r['finish'] == 'eos' for r in rows),
            'empty_answers': sum(not r['text'].strip() for r in rows),
        'within_a_tenth_of_the_budget': sum(r['finish'] != 'budget' and r['new_tokens'] >= 0.9 * r['budget'] for r in rows),
            **{flag: sum(bool(r[flag]) for r in rows) for flag in FLAGS},
            'new_tokens': sum(r['new_tokens'] for r in rows)}


def prompt_digest(ids):
    """The sha256 of the prompt of a row as p01_hf.py holds it: the list of its token ids."""
    return hashlib.sha256(json.dumps([int(x) for x in ids], separators=(',', ':')).encode()).hexdigest()


def rebuilt_hints(data_root):
    """Rebuild from the pinned dev panel, address and template, never from candidate hits."""
    sys.path.insert(0, str(NODES / 'e02_engram'))
    from e02_candidate import e02_memory, e01_coverage, p01_hf, p01_budget
    from transformers import AutoTokenizer

    plan = common.read_json(common.RESULTS / 'E02' / 'plan.json')
    fit = common.read_json(common.RESULTS / 'E01' / 'fit.json')
    keys, tables = e02_memory.address(fit, plan['index']['raw_dir'])
    if e02_memory.address_facts(keys)['sha256'] != plan['index']['address']['sha256']:
        raise RuntimeError('wrong E01 address')
    panel, _ = p01_budget.dev192(data_root)
    model = e02_memory.MODEL
    tokenizer = AutoTokenizer.from_pretrained(p01_budget.HF[model], local_files_only=True)
    prepared, sha, _ = p01_hf.prompts(tokenizer, panel, model)
    if sha != plan['base']['baseline_budget_sha256']:
        raise RuntimeError('wrong budget')
    segment, expected = e01_coverage.dense(), {}
    for row, original in zip(prepared, panel, strict=True):
        source = original['source']
        user, text, ids = e02_memory.prompt(tokenizer, row['direction'], source)
        if ids != row['prompt_ids']:
            raise RuntimeError('base template mismatch')
        row['hits'], _ = e02_memory.hits(text, ids, source, row['direction'], tables, segment, tokenizer)
        hint = None
        if row['hits']:
            block, count, omitted = e02_memory.hint_of(row, keys, decode=lambda t: tokenizer.decode([int(t)]).strip())
            content = user + '\n\n<retrieval_data>\n' + block + '\n</retrieval_data>'
            out = tokenizer.apply_chat_template([{'role': 'user', 'content': content}],
                                                add_generation_prompt=True, tokenize=True)
            ids = out if isinstance(out, list) else out['input_ids']
            hint = {'base_prompt_sha256': prompt_digest(row['prompt_ids']), 'hints': count, 'omitted': omitted,
                    'appended_tokens': len(ids) - len(row['prompt_ids']), 'budget_before': row['budget']}
        expected[row['key']] = (row['prompt_ids'], row['budget'], ids,
                                min(row['budget'], p01_budget.CONTEXT - len(ids)), hint)
    return expected


def same_decoding(base, candidate, appended=False, *, expected=None):
    keys = {row['key']: row for row in candidate}
    if len(keys) != len(candidate) or len(keys) != len(base) or set(keys) != {r['key'] for r in base}:
        return False
    if appended and (not expected or set(expected) != set(keys)):
        return False
    for row in base:
        other = keys[row['key']]
        if any(row.get(k) != other.get(k) for k in ('direction', 'family', 'source_sha256', 'text_reference', 'screen')):
            return False
        want = (row['prompt_ids'], row['budget'], row['prompt_ids'], row['budget'], None)
        got = (row['prompt_ids'], row['budget'], other['prompt_ids'], other['budget'], other.get('hint'))
        if got != (expected[row['key']] if appended else want) or other['budget'] <= 0:
            return False
    return True


def appended_facts(base, candidate):
    """What the appended blocks of a candidate did to the prompts and the budgets of the rows."""
    keys = {row['key']: row for row in candidate}
    hinted = [(row, keys[row['key']]) for row in base if row['key'] in keys and keys[row['key']].get('hint')]
    return {'rule': 'a row with a block after the user text names the digest of the base prompt and the tokens the block added',
            'rows_with_a_block': len(hinted), 'tokens_added': sum(len(c['prompt_ids']) - len(b['prompt_ids']) for b, c in hinted),
            'budgets_lowered': sum(c['budget'] < b['budget'] for b, c in hinted),
            'hints': sum(c['hint'].get('hints', 0) for _, c in hinted)}


def mechanical(sets):
    """The mechanical step: the screen set first, then the whole panel; a set passes when every
    direction is not lower on both readings and ends no more rows at the budget."""
    def passed(table):
        rows = [table[d] for d in common.DIRECTIONS if table.get(d, {}).get('rows')]
        return bool(rows) and len(rows) == len(common.DIRECTIONS) and all(
            r['chrfpp_sentence_mean']['difference'] >= 0 and r['chrfpp_corpus']['difference'] >= 0
            and r['candidate']['hit_the_budget'] <= r['base']['hit_the_budget'] for r in rows)
    return {'screen_64': passed(sets['screen']), 'full_dev192': passed(sets['all'])}


def failed(sets):
    """What kept a set from passing the mechanical step, named by reading, direction and value."""
    out = []
    for name in ('screen_64', 'full_dev192'):
        table = sets['screen' if name == 'screen_64' else 'all']
        for d in common.DIRECTIONS:
            if not table.get(d, {}).get('rows'):
                out.append({'set': name, 'direction': d, 'reading': 'rows', 'value': 0})
                continue
            r = table[d]
            for reading, value, sign in (('chrfpp_sentence_mean', r['chrfpp_sentence_mean']['difference'], -1),
                                         ('chrfpp_corpus', r['chrfpp_corpus']['difference'], -1),
                                         ('hit_the_budget', r['candidate']['hit_the_budget'] - r['base']['hit_the_budget'], 1)):
                if value * sign > 0:
                    out.append({'set': name, 'direction': d, 'reading': reading, 'value': value})
    return out


def gate(base_records, candidate_records, appended=False, *, data_root=None):
    pairs, unpaired = paired(base_records, candidate_records)
    expected = rebuilt_hints(data_root) if appended and data_root else None
    if unpaired or not same_decoding(base_records, candidate_records, appended, expected=expected):
        raise RuntimeError('the two runs do not cover the same rows, prompts and budgets: %d unpaired' % len(unpaired))
    sets = {}
    for name, chosen in (('screen', [p for p in pairs if p[0]['screen']]), ('all', pairs)):
        sets[name] = {d: report([p for p in chosen if p[0]['direction'] == d]) for d in common.DIRECTIONS}
    value = {'rows': len(pairs), 'sets': sets, 'mechanical': mechanical(sets), 'failed_readings': failed(sets),
             'semantic_reading_required_for': [name for name in ('screen_64', 'full_dev192') if mechanical(sets)[name]],
             'bootstrap': 'families resampled %d times for the sentence mean, rows in pairs %d times for the corpus score, seed %d'
                          % (FAMILY_RESAMPLES, ROW_RESAMPLES, SEED)}
    if appended:
        value['pairing'] = appended_facts(base_records, candidate_records)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--appended', action='store_true', help='rebuild the E02 hint control from the frozen index')
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    args = parser.parse_args()
    if args.appended:
        worker = common.read_json(Path(args.candidate).with_name('worker_receipt.json'))
        if worker.get('variant') != 'e02-hint' or worker['records']['sha256'] != common.sha256_file(args.candidate):
            raise RuntimeError('appended mode requires an E02 hint worker')
    value = gate(records(args.base), records(args.candidate), args.appended, data_root=args.data_root)
    for name in ('base', 'candidate'):
        value[name] = {'file': Path(getattr(args, name)).name, 'sha256': common.sha256_file(getattr(args, name))}
    digest = common.write_new(args.out, value)
    print(digest)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
