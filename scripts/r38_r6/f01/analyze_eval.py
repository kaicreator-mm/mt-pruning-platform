"""R38-R6 F01: derive the mechanical results of the final comparison.

Usage: analyze_eval.py OUT_DIR PANEL_VERSION K128_VERSION R5_GENERATION [R6_GENERATION]

Systems: the original K128 (the pinned native server), the original K64 (the BASE arm of
the R5 generation batch), the R5 best checkpoint and the R6 best checkpoint (the same
outputs as R5 when no R6 arm replaced it: pass `=`). Every number is reported by direction,
and by group within a direction: role (fresh, retention), corpus, and the long subset (per
direction the twelve longest prompts). Scores: chrF++ against the single reference,
termination, number fidelity (the digit multiset of the output equals the reference's) and
entity fidelity (my-zh only: every Latin-script word of the reference is in the output).
Paired: every system against every other, row by row; "decisive" needs the per-step margins
of both systems and is reported only between the student systems. Raw text, token ids and
margins are written only to texts-v100-only.json; the output directory must not exist.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'b01', HERE.parents[1] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_run
import eval_rows
import eval_worker
import l02_worker

SYSTEMS = ('K128', 'K64', 'R5', 'R6')
NATIVE = 'K128'
# (the system compared against, the candidate); named `<candidate>-vs-<other>`
PAIRS = (('K64', 'R5'), ('K64', 'R6'), ('R5', 'R6'), ('K64', 'K128'), ('R5', 'K128'), ('R6', 'K128'))
DIRECTIONS = eval_rows.DIRECTIONS
LONG_PER_DIRECTION = 12
LATIN = re.compile(r"[A-Za-z][A-Za-z0-9'\-]+")
DIGIT = re.compile(r'[0-9\u1040-\u1049]')
MODEL_SHA = 'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'


def load(path):
    return analyze_run.load(path)


def latin_words(text):
    return {word.lower() for word in LATIN.findall(text)}


def native_record(record):
    """A row of the native K128 run in the common shape (no per-step margins)."""
    return {'system': NATIVE, 'text': record['text'], 'text_sha256': record['hypothesis_sha256'],
            'reference_sha256': record['reference_sha256'], 'chrfpp': record['chrfpp'],
            'digit_diff': record['digit_multiset_diff'], 'tokens': record['generated_tokens'],
            'eos': record['finish'] == 'eos', 'capped': record['finish'] == 'length',
            'min_top2_margin': None, 'ids': list(record['tokens']), 'top2_margins': None,
            'seconds': record['predicted_ms'] / 1000.0}


def student_record(record, system):
    """A row of a cached-decoder run in the common shape."""
    return {'system': system, 'text': record['hypothesis'], 'text_sha256': record['hypothesis_sha256'],
            'reference_sha256': record['reference_sha256'], 'chrfpp': record['chrfpp'],
            'digit_diff': record['digit_multiset_diff'], 'tokens': record['generated_tokens'],
            'eos': record['eos'], 'capped': record['capped'],
            'min_top2_margin': record['min_top2_margin'], 'ids': list(record['generated_ids']),
            'top2_margins': record['top2_margins'], 'seconds': record['elapsed_seconds']}


def difference(first, second):
    """Where two outputs first differ and how decisive that step was. A system without
    per-step margins (the native one) leaves the decision unknown, never robust."""
    limit = min(len(first['ids']), len(second['ids']))
    for step in range(limit):
        if first['ids'][step] != second['ids'][step]:
            break
    else:
        if len(first['ids']) == len(second['ids']):
            return None
        step = limit  # one output stopped (EOS) while the other continued
    margins = [arm['top2_margins'][step] for arm in (first, second)
               if arm['top2_margins'] is not None and step < len(arm['top2_margins'])]
    known = len(margins) == 2
    return {'step': step, 'first_margin': margins[0] if known else None,
            'second_margin': margins[-1] if known else None,
            'decision_margin': min(margins) if known else None,
            'robust': min(margins) > analyze_run.TIE_EPSILON if known else None}


def long_groups(rows):
    """Per direction, the twelve rows with the longest prompts."""
    chosen = set()
    for direction in DIRECTIONS:
        subset = sorted((r for r in rows if r['direction'] == direction),
                        key=lambda r: (-r['start'], r['group']))
        chosen.update(row['group'] for row in subset[:LONG_PER_DIRECTION])
    return chosen


def groups_of(row, long):
    keys = ['%s:%s:%s' % (row['role'], row['direction'], row['corpus']),
            '%s:%s' % (row['role'], row['direction']), 'all:%s' % row['direction']]
    if row['group'] in long:
        keys.append('long:%s' % row['direction'])
    return keys


def complete(record):
    return record['eos'] and not record['capped']


def facts(row):
    """What a row's reference asks the output to keep: its digits, and (my-zh) its Latin words."""
    return {'numbers': bool(DIGIT.search(row['reference'])),
            'latin': sorted(latin_words(row['reference'])) if row['direction'] == 'my-zh' else []}


def entity_ok(record, wanted):
    return not (set(wanted) - latin_words(record['text']))


def score(records, wanted):
    """One system on a group of rows: chrF++, termination, fidelity and speed. No text.
    `records[index]` is the output of a row and `wanted[index]` the facts of that row."""
    if not records:
        return None
    outputs = list(records.values())
    tokens = sum(r['tokens'] for r in outputs)
    seconds = sum(r['seconds'] for r in outputs)
    numbers = [i for i, entry in wanted.items() if entry['numbers']]
    latin = [i for i, entry in wanted.items() if entry['latin']]
    return {
        'rows': len(outputs), 'eos': sum(r['eos'] for r in outputs), 'capped': sum(r['capped'] for r in outputs),
        'complete': sum(complete(r) for r in outputs),
        'chrfpp_mean': sum(r['chrfpp'] for r in outputs) / len(outputs),
        'rows_with_numbers': len(numbers),
        'number_errors': sum(records[i]['digit_diff'] > 0 for i in numbers),
        'entity_rows': len(latin),
        'entity_errors': sum(not entity_ok(records[i], wanted[i]['latin']) for i in latin),
        'tokens_mean': tokens / len(outputs),
        'seconds': seconds, 'tokens_per_second': tokens / seconds if seconds else None,
        'rows_below_tie_epsilon': sum(r['min_top2_margin'] is not None
                                      and r['min_top2_margin'] < analyze_run.TIE_EPSILON for r in outputs)}


def paired(before, after, wanted):
    """The system in `after` against the one in `before`, on a group of rows."""
    if not before:
        return None
    rows = []
    for index, first in before.items():
        second = after[index]
        changed = difference(first, second)
        robust = bool(changed and changed['robust'])
        rows.append({
            'index': index, 'complete_pair': complete(first) and complete(second),
            'delta': second['chrfpp'] - first['chrfpp'], 'same_output': changed is None,
            'first_difference': changed, 'robust': robust,
            'tie_level': changed is not None and changed['robust'] is False,
            'number_fixed': wanted[index]['numbers'] and first['digit_diff'] > 0 and second['digit_diff'] == 0,
            'number_lost': wanted[index]['numbers'] and first['digit_diff'] == 0 and second['digit_diff'] > 0,
            'entity_fixed': bool(wanted[index]['latin']) and not entity_ok(first, wanted[index]['latin'])
            and entity_ok(second, wanted[index]['latin']),
            'entity_lost': bool(wanted[index]['latin']) and entity_ok(first, wanted[index]['latin'])
            and not entity_ok(second, wanted[index]['latin'])})
    eligible = [r for r in rows if r['complete_pair']]
    known = all(record['top2_margins'] is not None
                for record in list(before.values()) + list(after.values()))
    return {
        'pairs': len(rows), 'complete_pairs': len(eligible),
        'mean_paired_delta': sum(r['delta'] for r in eligible) / len(eligible) if eligible else None,
        'improved': sum(r['complete_pair'] and r['delta'] > 0 for r in rows),
        'worsened': sum(r['complete_pair'] and r['delta'] < 0 for r in rows),
        'unchanged': sum(r['complete_pair'] and r['delta'] == 0 for r in rows),
        'same_output': sum(r['same_output'] for r in rows),
        'tie_level_differences': sum(r['tie_level'] for r in rows),
        'robust_differences': sum(r['robust'] for r in rows),
        # Decisive: a complete pair, a delta, and a first decision above the tie epsilon on
        # both systems. Unknown (None) where a system has no margins.
        'decisive': None if not known else {
            'improvements': sum(r['complete_pair'] and r['delta'] > 0 and r['robust'] for r in rows),
            'losses': sum(r['complete_pair'] and r['delta'] < 0 and r['robust'] for r in rows)},
        'number_errors_fixed': sum(r['number_fixed'] for r in rows),
        'number_errors_added': sum(r['number_lost'] for r in rows),
        'entity_errors_fixed': sum(r['entity_fixed'] for r in rows),
        'entity_errors_added': sum(r['entity_lost'] for r in rows)}


def derive(rows, outputs):
    """The mechanical result: `outputs[system]` is a list of records in panel order."""
    long = long_groups(rows)
    wanted = {index: facts(row) for index, row in enumerate(rows)}
    keys = sorted({key for row in rows for key in groups_of(row, long)})
    members_of = {key: [i for i, row in enumerate(rows) if key in groups_of(row, long)] for key in keys}
    scores, pairs = {system: {} for system in outputs}, {}
    for system, records in outputs.items():
        if len(records) != len(rows):
            raise ValueError('%s: another number of outputs than rows' % system)
        for index, (row, record) in enumerate(zip(rows, records)):
            if record['reference_sha256'] != row['reference_sha256']:
                raise ValueError('%s scored row %d against another reference' % (system, index))
        for key in keys:
            members = members_of[key]
            scores[system][key] = score({i: records[i] for i in members}, {i: wanted[i] for i in members})
    for first, second in PAIRS:
        if first not in outputs or second not in outputs:
            continue
        name = '%s-vs-%s' % (second, first)
        pairs[name] = {}
        for key in keys:
            members = members_of[key]
            pairs[name][key] = paired({i: outputs[first][i] for i in members},
                                      {i: outputs[second][i] for i in members},
                                      {i: wanted[i] for i in members})
    table = []
    for index, row in enumerate(rows):
        entry = {k: row[k] for k in ('group', 'role', 'corpus', 'direction', 'start', 'reference_tokens',
                                     'token_record_sha256', 'reference_sha256', 'generation_cap')}
        entry.update(index=index, long=row['group'] in long, systems={})
        for system, records in outputs.items():
            record = records[index]
            entry['systems'][system] = {
                k: record[k] for k in ('text_sha256', 'chrfpp', 'tokens', 'eos', 'capped', 'digit_diff',
                                       'min_top2_margin')}
            entry['systems'][system]['entity_ok'] = (
                entity_ok(record, wanted[index]['latin']) if wanted[index]['latin'] else None)
        table.append(entry)
    return {'long_groups': sorted(long), 'row_count': len(rows),
            'long_rule': 'per direction the %d longest prompts' % LONG_PER_DIRECTION,
            'scores': scores, 'paired': pairs, 'rows': table}


def chain_of(batch):
    """A finished no-replay batch and the hash of its worker receipt."""
    source = ROOT / batch
    chain = load(source.with_name(source.name + '.chain_receipt.json'))
    if chain.get('status') != 'CHAIN_TERMINAL':
        raise ValueError('%s is not a finished chain' % batch)
    digest = analyze_run.sha(source / 'worker_receipt.json')
    if chain.get('worker_receipt_sha256') != digest:
        raise ValueError('%s: its receipt changed after the chain ended' % batch)
    return load(source / 'worker_receipt.json'), {'batch': batch, 'chain_status': chain['status'],
                                                  'worker_receipt_sha256': digest}


def generation_of(name, rows, panel_sha256):
    """The BASE and the adapter outputs of one finished generation batch, by row identity."""
    receipt, chain = chain_of(name)
    if (receipt.get('phase') != 'generate' or receipt['panel_sha256'] != panel_sha256
            or receipt['rows'] != len(rows) or receipt.get('decoder') != 'kv_cache'):
        raise SystemExit('%s is not a cached generation of this panel' % name)
    arms = {arm: [load(ROOT / name / arm / ('gen-%02d.result.json' % i)) for i in range(len(rows))]
            for arm in ('BASE', 'B01')}
    for index, row in enumerate(rows):
        for arm in arms.values():
            record = arm[index]
            if not (record['token_record_sha256'] == row['token_record_sha256']
                    and record['reference_sha256'] == row['reference_sha256']):
                raise SystemExit('generation row identity mismatch: %s %d' % (name, index))
    return receipt, chain, arms


def main():
    if len(sys.argv) not in (5, 6):
        raise SystemExit(__doc__)
    out_name, panel_version, k128_version, r5_name = sys.argv[1:5]
    r6_name = sys.argv[5] if len(sys.argv) == 6 else '='
    out = Path(ROOT / out_name)
    if out.exists():
        raise SystemExit('output exists; no replay')
    if l02_worker.MODEL_SHA256 != MODEL_SHA:
        raise SystemExit('another K64 model than the pinned one')
    panel, preflight = eval_worker.load_panel(int(panel_version))
    rows = panel['rows']
    native, native_chain = chain_of(eval_worker.K128_BATCH % int(k128_version))
    raw = ROOT / native_chain['batch'] / 'k128-panel-v100-only.json'
    if (native['panel_sha256'] != preflight['panel_sha256']
            or native['raw_sha256'] != analyze_run.sha(raw)):
        raise SystemExit('the native run is not bound to this panel')
    native_rows = load(raw)['records']
    if [r['token_record_sha256'] for r in native_rows] != [r['token_record_sha256'] for r in rows]:
        raise SystemExit('the native run answered other rows')
    runtime = 'Python cached decoder, validated on this panel'
    outputs = {NATIVE: [native_record(r) for r in native_rows]}
    systems = {NATIVE: {
        'batch': native_chain['batch'], 'runtime': 'native llama.cpp, greedy (temp 0, top-k 1)',
        'model': native['system'], 'seconds': native['seconds'], 'chain': native_chain,
        'summary': native['summary'], 'memory': None}}
    receipt, chain, arms = generation_of(r5_name, rows, preflight['panel_sha256'])
    outputs['K64'] = [student_record(r, 'K64') for r in arms['BASE']]
    systems['K64'] = {
        'batch': chain['batch'], 'runtime': runtime,
        'model': {'path': str(l02_worker.MODEL), 'sha256': MODEL_SHA, 'bytes': l02_worker.MODEL.stat().st_size},
        'seconds': receipt['seconds'].get('BASE'), 'chain': chain, 'memory': receipt['memory'],
        'decoder': receipt['decoder'], 'kv_generate_sha256': receipt['kv_generate_sha256'],
        'kvcheck_version': receipt['kvcheck_version'], 'summary': receipt['arms']['BASE']}
    outputs['R5'] = [student_record(r, 'R5') for r in arms['B01']]
    systems['R5'] = {
        'batch': chain['batch'], 'runtime': runtime, 'checkpoint': {k: receipt[k] for k in (
            'checkpoint_batch', 'checkpoint_step', 'checkpoint_sha256', 'checkpoint_bytes',
            'adapter_identity')}, 'base_sha256': MODEL_SHA,
        'seconds': receipt['seconds'].get('B01'), 'chain': chain, 'memory': receipt['memory'],
        'decoder': receipt['decoder'], 'kv_generate_sha256': receipt['kv_generate_sha256'],
        'kvcheck_version': receipt['kvcheck_version'], 'summary': receipt['arms']['B01']}
    if r6_name == '=':
        outputs['R6'], systems['R6'] = outputs['R5'], {'same_checkpoint_as': 'R5', 'batch': systems['R5']['batch']}
    else:
        receipt, chain, arms = generation_of(r6_name, rows, preflight['panel_sha256'])
        if [student_record(r, 'K64') for r in arms['BASE']] != outputs['K64']:
            raise SystemExit('the two generation batches disagree on the BASE outputs')
        outputs['R6'] = [student_record(r, 'R6') for r in arms['B01']]
        systems['R6'] = {
            'batch': chain['batch'], 'runtime': runtime, 'checkpoint': {k: receipt[k] for k in (
                'checkpoint_batch', 'checkpoint_step', 'checkpoint_sha256', 'checkpoint_bytes',
                'adapter_identity')}, 'base_sha256': MODEL_SHA,
            'seconds': receipt['seconds'].get('B01'), 'chain': chain, 'memory': receipt['memory'],
            'decoder': receipt['decoder'], 'kv_generate_sha256': receipt['kv_generate_sha256'],
            'kvcheck_version': receipt['kvcheck_version'], 'summary': receipt['arms']['B01']}
    result = derive(rows, outputs)
    result.update(
        status='F01_MECHANICAL_RESULT_SEE_BOUND_REVIEW', scope=eval_worker.SCOPE,
        panel_version=int(panel_version), panel_sha256=preflight['panel_sha256'],
        contract_sha256=eval_rows.CONTRACT[1], cap_rule=panel['f01']['cap_rule'],
        row_count=len(rows), roles=preflight['roles'], systems=systems,
        tie_epsilon=analyze_run.TIE_EPSILON,
        not_accessed=preflight['not_read'], promotion_eligible=False)
    out.mkdir(mode=0o700)
    analyze_run.dump(out, 'actual-results.json', result)
    analyze_run.dump(out, 'texts-v100-only.json', {
        'rows': [{'index': index, 'group': row['group'], 'direction': row['direction'], 'role': row['role'],
                  'corpus': row['corpus'], 'reference': row['reference'], 'prompt_ids': row['ids'],
                  'systems': {system: records[index]['text'] for system, records in outputs.items()}}
                 for index, row in enumerate(rows)]})
    headline = [key for key in ('all:my-zh', 'all:zh-my', 'fresh:my-zh', 'fresh:zh-my',
                                'retention:my-zh', 'retention:zh-my', 'long:my-zh', 'long:zh-my')]
    print(json.dumps({
        'chrfpp': {system: {key: groups[key]['chrfpp_mean'] for key in headline}
                   for system, groups in result['scores'].items()},
        'paired': {name: {key: groups[key]['mean_paired_delta'] for key in headline}
                   for name, groups in result['paired'].items()}}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
