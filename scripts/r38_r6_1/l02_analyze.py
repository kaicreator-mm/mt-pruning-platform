"""R38-R6.1 L02 mechanical analysis and pre-registered recurrent adoption gate."""
import json
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_memory
import analyze_run
import memory_worker

PAIRS = (('recurrent', 'direct'), ('recurrent', 'r5'), ('direct', 'r5'))


def normalize_record(row, record):
    record = dict(record)
    record.setdefault('prompt_tokens', len(row['ids']))
    return record


def derive(rows, outputs):
    groups = sorted({key for row in rows for key in analyze_memory.keys(row)})
    members = {key: [i for i, row in enumerate(rows) if key in analyze_memory.keys(row)]
               for key in groups}
    scores = {arm: {key: analyze_memory.summary([records[i] for i in members[key]])
                    for key in groups} for arm, records in outputs.items()}
    pairs = {}
    for candidate, other in PAIRS:
        name = '%s-vs-%s' % (candidate, other)
        pairs[name] = {key: analyze_memory.paired({i: outputs[other][i] for i in members[key]},
                                                  {i: outputs[candidate][i] for i in members[key]})
                       for key in groups}
    table = []
    for index, row in enumerate(rows):
        entry = {key: row[key] for key in ('group', 'panel', 'direction', 'semantic_family',
                                           'token_record_sha256', 'reference_sha256', 'source_span')}
        entry['family'] = analyze_memory.family(row)
        entry['systems'] = {arm: {k: record[k] for k in (
            'chrfpp', 'generated_tokens', 'eos', 'capped', 'digit_multiset_diff',
            'generated_ids_sha256', 'min_top2_margin', 'hypothesis_sha256')}
            for arm, record in ((arm, outputs[arm][index]) for arm in outputs)}
        table.append(entry)
    gate = {}
    for name in ('recurrent-vs-direct', 'recurrent-vs-r5'):
        per = pairs[name]
        deltas = [per['all:' + direction]['mean_paired_delta']
                  for direction in analyze_memory.DIRECTIONS]
        eligible = (all(delta is not None and delta >= 0 for delta in deltas)
                    and sum(deltas) / 2 > 0
                    and sum(per['all:' + direction]['decisive_improvements']
                            for direction in analyze_memory.DIRECTIONS) >= 1
                    and sum(per['all:' + direction]['decisive_losses']
                            for direction in analyze_memory.DIRECTIONS) == 0)
        gate[name] = {'eligible': bool(eligible), 'basis': {
            direction: per['all:' + direction] for direction in analyze_memory.DIRECTIONS}}
    eligible = all(item['eligible'] for item in gate.values())
    return {'scores': scores, 'paired': pairs, 'row_count': len(rows), 'rows': table,
            'mechanical_gate': {'eligible': eligible, 'comparisons': gate,
                                'semantic_review_required': True, 'adopted': False}}


def main():
    if len(sys.argv) != 4:
        raise SystemExit('Usage: l02_analyze.py OUT_DIR PANEL_VERSION GENERATION_BATCH')
    out_name, panel_version, batch = sys.argv[1:]
    out = ROOT / out_name
    if out.exists():
        raise SystemExit('output exists; no replay')
    panel, panel_report = memory_worker.load_panel(int(panel_version))
    source = ROOT / batch
    chain = analyze_run.load(source.with_name(source.name + '.chain_receipt.json'))
    receipt = analyze_run.load(source / 'worker_receipt.json')
    if (chain.get('status') != 'CHAIN_TERMINAL'
            or chain.get('worker_receipt_sha256') != analyze_run.sha(source / 'worker_receipt.json')
            or receipt['panel_sha256'] != panel_report['panel_sha256']
            or receipt['status'] != 'L02_GENERATION_COMPLETE'):
        raise SystemExit('not a terminal L02 generation')
    rows = [row for row in panel['rows'] if row['screen']]
    if receipt['rows'] != len(rows):
        raise SystemExit('L02 generation row count mismatch')
    outputs = {}
    for arm in ('r5', 'direct', 'recurrent'):
        records = [normalize_record(row, analyze_run.load(source / arm / ('gen-%02d.result.json' % i)))
                   for i, row in enumerate(rows)]
        for index, (row, record) in enumerate(zip(rows, records)):
            if (record['token_record_sha256'] != row['token_record_sha256']
                    or record['reference_sha256'] != row['reference_sha256']):
                raise SystemExit('L02 generation row identity mismatch')
        outputs[arm] = records
    result = derive(rows, outputs)
    result.update(status='R38_R6_1_L02_MECHANICAL_RESULT_SEE_SEMANTIC_REVIEW',
                  scope=memory_worker.SCOPE, experiment='l02',
                  panel_sha256=panel_report['panel_sha256'], generation_batch=batch,
                  generation_receipt_sha256=chain['worker_receipt_sha256'],
                  start_checkpoint=receipt['start_checkpoint'],
                  config_sha256=receipt['config_sha256'], row_count=len(rows),
                  optimizer_updates_per_arm=32, promotion_eligible=False)
    out.mkdir(mode=0o700)
    analyze_run.dump(out, 'actual-results.json', result)
    analyze_run.dump(out, 'texts-v100-only.json', {
        'rows': [{'index': i, 'group': row['group'], 'direction': row['direction'],
                  'reference': row['reference'], 'ids': row['ids'],
                  'systems': {arm: outputs[arm][i]['hypothesis'] for arm in outputs}}
                 for i, row in enumerate(rows)]})
    print(json.dumps({'mechanical_gate': result['mechanical_gate'],
                      'paired': {name: {key: value for key, value in groups.items()
                                        if key.startswith('all:')}
                                 for name, groups in result['paired'].items()}}, sort_keys=True))


if __name__ == '__main__':
    main()
