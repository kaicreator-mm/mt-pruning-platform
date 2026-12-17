"""R38-R7 N01/N02: mechanical paired analysis of the full-prefix generations.

Usage: analyze_full_prefix.py OUT_NAME VERSION PANEL_VERSION

The rule is the R6.1 registration, unchanged: `analyze_memory.derive` over the same arms,
gates and tie epsilon. Only the runtime differs (one full-prefix realization for every arm)
and the row set is the 32 screening rows for both experiments. Raw text is written only to
texts-v100-only.json; the result holds hashes, metrics and English gate reasons.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parents[1] / 'r38_r6_1'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_memory
import analyze_run
import memory_worker as mw
from full_prefix_worker import (ARMS, ARM_MEANING, BATCH, DECODER, N02_NAMES, PARTS, screened_rows)

ROOT = mw.ROOT
STATUS = 'R38_R7_N01_N02_FULL_PREFIX_MECHANICAL_RESULT_SEE_SEMANTIC_REVIEW'


def batch_name(part, version):
    return BATCH % (part, version)


def load_part(part, version, panel_sha256, source_commit=None):
    """A finished lease part: chain receipt, worker receipt and its decision record."""
    batch = batch_name(part, version)
    source = ROOT / batch
    chain = analyze_run.load(source.with_name(source.name + '.chain_receipt.json'))
    receipt = analyze_run.load(source / 'worker_receipt.json')
    if (chain.get('status') != 'CHAIN_TERMINAL'
            or chain.get('worker_receipt_sha256') != analyze_run.sha(source / 'worker_receipt.json')
            or receipt['panel_sha256'] != panel_sha256 or receipt['decoder'] != DECODER
            or receipt['experiment'] != 'n01n02-fullprefix' or receipt['part'] != part):
        raise SystemExit('not a finished full-prefix generation of this experiment and panel: ' + batch)
    if source_commit is not None and receipt['source_commit'] != source_commit:
        raise SystemExit('the lease parts come from different source commits: ' + batch)
    decisions = source / 'decisions.json'
    if analyze_run.sha(decisions) != receipt['decisions_sha256']:
        raise SystemExit('generation decisions drift: ' + batch)
    return batch, receipt, analyze_run.load(decisions), source


def outputs(rows, arms, sources):
    """Per-arm records in panel order, each checked against its row identity."""
    result = {}
    for arm in arms:
        records = []
        for index, row in enumerate(rows):
            record = analyze_run.load(sources[arm] / arm / ('gen-%02d.result.json' % index))
            if (record['token_record_sha256'] != row['token_record_sha256']
                    or record['reference_sha256'] != row['reference_sha256']
                    or record['row_index'] != index or record['arm'] != arm):
                raise SystemExit('generation row identity mismatch: %s %d' % (arm, index))
            records.append(record)
        result[arm] = records
    return result


def derive(version, panel_version, source_commit=None):
    panel, panel_report = mw.load_panel(panel_version)
    rows = screened_rows(panel)
    parts = {part: load_part(part, version, panel_report['panel_sha256'], source_commit)
             for part in sorted(PARTS)}
    sources = {arm: parts[part][3] for part in sorted(PARTS) for arm in PARTS[part]}
    receipts = {part: parts[part][1] for part in sorted(PARTS)}
    decisions = {}
    for part in sorted(PARTS):
        decisions.update(parts[part][2]['arms'])
    n01 = outputs(rows, ('N0', 'N1', 'N2', 'N3'), sources)
    n02 = {name: outputs(rows, (arm,), sources)[arm] for name, arm in N02_NAMES.items()}
    n02_decisions = {name: decisions[arm] for name, arm in N02_NAMES.items()}
    result_n01 = analyze_memory.derive(rows, n01, 'n01', decisions)
    result_n02 = analyze_memory.derive(rows, n02, 'n02', n02_decisions)
    runtime = {'decoder': DECODER,
               'arms': {arm: {'uses_r5_adapter': ARMS[arm][0], 'memory_arm': ARMS[arm][1],
                              'meaning': ARM_MEANING[arm]} for arm in ARMS},
               'lease_parts': {part: receipts[part]['batch'] for part in sorted(PARTS)},
               'runtime_check': receipts['a']['runtime_check']}
    for result, experiment in ((result_n01, 'n01'), (result_n02, 'n02')):
        result.update(status=STATUS, scope=mw.SCOPE, experiment=experiment,
                      row_set='R6.1 screening rows', panel_sha256=panel_report['panel_sha256'],
                      start_checkpoint=receipts['a']['start_checkpoint'],
                      ngram_sha256=receipts['a']['ngram_sha256'], runtime=runtime,
                      optimizer_updates=0, promotion_eligible=False)
    return rows, panel_report, receipts, n01, n02, result_n01, result_n02


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    out_name, version, panel_version = sys.argv[1:4]
    source_commit = sys.argv[4] if len(sys.argv) == 5 else None
    out = ROOT / out_name
    if out.exists():
        raise SystemExit('output exists; no replay')
    rows, _, _, n01, n02, result_n01, result_n02 = derive(int(version), int(panel_version), source_commit)
    out.mkdir(mode=0o700)
    analyze_run.dump(out, 'actual-results.json', {'n01': result_n01, 'n02': result_n02})
    analyze_run.dump(out, 'texts-v100-only.json', {
        'rows': [{'index': index, 'group': row['group'], 'direction': row['direction'],
                  'reference': row['reference'], 'ids': row['ids'],
                  'systems': {arm: records[index]['hypothesis'] for arm, records in n01.items()},
                  'n02_systems': {arm: records[index]['hypothesis'] for arm, records in n02.items()}}
                 for index, row in enumerate(rows)]})

    def brief(result):
        return {name: {key: {k: values[k] for k in ('pairs', 'mean_paired_delta', 'improved',
                                                    'worsened', 'same_output', 'decisive_improvements',
                                                    'decisive_losses')}
                       for key, values in groups.items() if key.startswith('all:')}
                for name, groups in result['paired'].items()}

    print(json.dumps({'n01': brief(result_n01), 'n01_interaction': result_n01['n01_interaction'],
                      'n02': brief(result_n02), 'eligibility': result_n02['screening_eligibility'],
                      'gate': result_n02['gate']}, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
