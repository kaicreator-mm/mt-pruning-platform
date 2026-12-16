"""R38-R6.1: mechanical paired analysis of N01/N02 real generations.

Usage: analyze_memory.py OUT_DIR EXPERIMENT PANEL_VERSION GENERATION_BATCH

Raw text is written only to texts-v100-only.json. The result contains hashes, metrics and
English gate reasons. N01 reports transfer and interaction; N02 screening eligibility is a
mechanical research gate only, never semantic adoption or independent qualification.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_run
import dev_panel
import memory_worker

DIRECTIONS = dev_panel.DIRECTIONS


def load(path):
    return analyze_run.load(path)


def family(row):
    if row.get('family') is not None:
        return row['family']
    if row['panel'] == 'dev-c':
        return row['semantic_family']
    return row['diagnosis']['category']


def keys(row):
    direction = row['direction']
    return ['all:' + direction, 'panel:%s:%s' % (row['panel'], direction),
            'family:%s:%s' % (family(row), direction)]


def summary(records):
    if not records:
        return None
    return {'rows': len(records), 'complete': sum(r['eos'] and not r['capped'] for r in records),
            'eos': sum(r['eos'] for r in records), 'capped': sum(r['capped'] for r in records),
            'chrfpp_mean': sum(r['chrfpp'] for r in records) / len(records),
            'digit_errors': sum(r['digit_multiset_diff'] > 0 for r in records),
            'memory_positions': sum((r.get('decoder_stats') or {}).get('memory_residual_positions', 0)
                                    for r in records)}


def paired(before, after):
    """Candidate `after` against `before`, with decisive first-difference counts."""
    if not before:
        return None
    rows = []
    for index in sorted(before):
        first, second = before[index], after[index]
        difference = analyze_run.first_difference(first, second)
        complete = all(r['eos'] and not r['capped'] for r in (first, second))
        rows.append({'index': index, 'complete_pair': complete,
                     'delta': second['chrfpp'] - first['chrfpp'], 'same_output': difference is None,
                     'robust': bool(difference and difference['robust']),
                     'tie_level': bool(difference and not difference['robust']),
                     'first_difference': difference})
    eligible = [row for row in rows if row['complete_pair']]
    return {'pairs': len(rows), 'complete_pairs': len(eligible),
            'mean_paired_delta': sum(r['delta'] for r in eligible) / len(eligible) if eligible else None,
            'improved': sum(r['complete_pair'] and r['delta'] > 0 for r in rows),
            'worsened': sum(r['complete_pair'] and r['delta'] < 0 for r in rows),
            'same_output': sum(r['same_output'] for r in rows),
            'tie_level_differences': sum(r['tie_level'] for r in rows),
            'robust_differences': sum(r['robust'] for r in rows),
            'decisive_improvements': sum(r['complete_pair'] and r['delta'] > 0 and r['robust'] for r in rows),
            'decisive_losses': sum(r['complete_pair'] and r['delta'] < 0 and r['robust'] for r in rows)}


def derive(rows, outputs, experiment, decisions):
    groups = sorted({key for row in rows for key in keys(row)})
    members = {key: [i for i, row in enumerate(rows) if key in keys(row)] for key in groups}
    scores = {arm: {key: summary([records[i] for i in members[key]]) for key in groups}
              for arm, records in outputs.items()}
    if experiment == 'n01':
        names = (('N2', 'N0'), ('N3', 'N1'), ('N1', 'N0'), ('N3', 'N2'))
    elif experiment == 'n02':
        names = (('N1', 'N0'), ('N2', 'N0'), ('N3', 'N0'), ('N4', 'N0'),
                 ('N2', 'N1'), ('N3', 'N2'), ('N4', 'N3'))
    else:
        names = (('N1', 'N0'),)
    pairs = {}
    for candidate, other in names:
        name = '%s-vs-%s' % (candidate, other)
        pairs[name] = {key: paired({i: outputs[other][i] for i in members[key]},
                                   {i: outputs[candidate][i] for i in members[key]}) for key in groups}
    interaction = {}
    if experiment == 'n01':
        for key in groups:
            base = pairs['N2-vs-N0'][key]['mean_paired_delta']
            recovered = pairs['N3-vs-N1'][key]['mean_paired_delta']
            interaction[key] = None if base is None or recovered is None else recovered - base
    gate = {}
    for arm, row_decisions in decisions.items():
        gate[arm] = {}
        for direction in DIRECTIONS:
            selected = [row_decisions[row['token_record_sha256']] for row in rows if row['direction'] == direction]
            gate[arm][direction] = {
                'rows': len(selected), 'enabled': sum(d['enabled'] for d in selected),
                'fallback': sum(not d['enabled'] for d in selected),
                'reasons': {reason: sum(d['reason'] == reason for d in selected)
                            for reason in sorted({d['reason'] for d in selected})}}
    table = []
    for index, row in enumerate(rows):
        entry = {key: row[key] for key in ('group', 'panel', 'direction', 'semantic_family',
                                           'token_record_sha256', 'reference_sha256', 'source_span')}
        entry['family'] = family(row)
        entry['systems'] = {arm: {k: record[k] for k in ('chrfpp', 'generated_tokens', 'eos', 'capped',
                                                         'digit_multiset_diff', 'generated_ids_sha256',
                                                         'min_top2_margin', 'hypothesis_sha256')}
                            for arm, record in ((arm, outputs[arm][index]) for arm in outputs)}
        table.append(entry)
    eligibility = {}
    if experiment in ('n02', 'n03'):
        for arm in (('N1', 'N2', 'N3', 'N4') if experiment == 'n02' else ('N1',)):
            name = '%s-vs-N0' % arm
            per = pairs[name]
            if any('all:' + direction not in per for direction in DIRECTIONS):
                eligibility[arm] = {'mechanical_expansion_eligible': False,
                                    'semantic_review_required': True, 'adopted': False,
                                    'basis': 'both directions are required'}
                continue
            if arm in ('N3', 'N4'):
                # Direction-limited candidates must be exact OFF in my-zh and improve zh-my.
                eligible = (per['all:my-zh']['same_output'] == per['all:my-zh']['pairs']
                            and (per['all:zh-my']['mean_paired_delta'] or 0) > 0
                            and per['all:zh-my']['decisive_improvements'] >= 1
                            and per['all:zh-my']['decisive_losses'] == 0)
            else:
                deltas = [per['all:' + d]['mean_paired_delta'] for d in DIRECTIONS]
                eligible = (all(delta is not None and delta >= 0 for delta in deltas)
                            and sum(deltas) / 2 > 0
                            and sum(per['all:' + d]['decisive_improvements'] for d in DIRECTIONS) >= 1
                            and sum(per['all:' + d]['decisive_losses'] for d in DIRECTIONS) == 0)
            eligibility[arm] = {'mechanical_expansion_eligible': bool(eligible),
                                'semantic_review_required': True, 'adopted': False,
                                'basis': {d: per['all:' + d] for d in DIRECTIONS}}
    return {'scores': scores, 'paired': pairs, 'n01_interaction': interaction or None,
            'gate': gate, 'screening_eligibility': eligibility, 'row_count': len(rows), 'rows': table}


def main():
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    out_name, experiment, panel_version, batch = sys.argv[1:]
    out = ROOT / out_name
    if out.exists():
        raise SystemExit('output exists; no replay')
    panel, panel_report = memory_worker.load_panel(int(panel_version))
    source = ROOT / batch
    chain = load(source.with_name(source.name + '.chain_receipt.json'))
    receipt = load(source / 'worker_receipt.json')
    if (chain.get('status') != 'CHAIN_TERMINAL'
            or chain.get('worker_receipt_sha256') != analyze_run.sha(source / 'worker_receipt.json')
            or receipt['experiment'] != experiment or receipt['panel_sha256'] != panel_report['panel_sha256']):
        raise SystemExit('not a finished generation of this experiment and panel')
    rows = panel['rows'] if experiment == 'n01' else [row for row in panel['rows'] if row['screen']]
    if receipt['rows'] != len(rows):
        raise SystemExit('the generation used another row set')
    arms = (memory_worker.N01_ARMS if experiment == 'n01' else
            memory_worker.N02_ARMS if experiment == 'n02' else memory_worker.N03_ARMS)
    outputs = {}
    for arm in arms:
        records = [load(source / arm / ('gen-%02d.result.json' % i)) for i in range(len(rows))]
        for index, (row, record) in enumerate(zip(rows, records)):
            if (record['token_record_sha256'] != row['token_record_sha256']
                    or record['reference_sha256'] != row['reference_sha256']):
                raise SystemExit('generation row identity mismatch: %s %d' % (arm, index))
        outputs[arm] = records
    decision_path = source / 'decisions.json'
    if analyze_run.sha(decision_path) != receipt['decisions_sha256']:
        raise SystemExit('generation decisions drift')
    decision_data = load(decision_path)
    result = derive(rows, outputs, experiment, decision_data['arms'])
    result.update(status='R38_R6_1_MECHANICAL_DEVELOPMENT_RESULT_SEE_SEMANTIC_REVIEW',
                  scope=memory_worker.SCOPE, experiment=experiment,
                  panel_sha256=panel_report['panel_sha256'], generation_batch=batch,
                  generation_receipt_sha256=chain['worker_receipt_sha256'],
                  start_checkpoint=receipt['start_checkpoint'], ngram_sha256=receipt['ngram_sha256'],
                  runtime_check=receipt['runtime_check'], row_count=len(rows),
                  optimizer_updates=0, promotion_eligible=False)
    out.mkdir(mode=0o700)
    analyze_run.dump(out, 'actual-results.json', result)
    analyze_run.dump(out, 'texts-v100-only.json', {
        'rows': [{'index': i, 'group': row['group'], 'direction': row['direction'],
                  'reference': row['reference'], 'ids': row['ids'],
                  'systems': {arm: outputs[arm][i]['hypothesis'] for arm in arms}}
                 for i, row in enumerate(rows)]})
    print(json.dumps({'paired': {name: {key: values for key, values in groups.items()
                                        if key.startswith('all:')}
                                 for name, groups in result['paired'].items()},
                      'interaction': result['n01_interaction'],
                      'eligibility': result['screening_eligibility']}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
