"""R38-R7 B03/B04: mechanical analysis of the native candidate screen.

Usage: candidate_analyze.py OUT_NAME VERSION PANEL_VERSION BASELINE_VERSION [SOURCE_COMMIT]

Paired chrF++ on the SCREEN-64 rows of every built candidate against its control N0 (the
S0 file under the same native runtime), of N0 against the torch full-prefix S0 (how far the
research path sits from the deployment runtime on the same rows) and of every arm against
the native T0 and T1 of the A03 baselines. The mechanical part of the R7-GATE-v1 screen is
a paired chrF++ delta that is not negative in either direction; the semantic classes need
the authored review (b02/review_screen.py bind). Raw text is written only to
texts-v100-only.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parent / 'a03', HERE.parent / 'b02',
           HERE.parents[1] / 'r38_r6_1',
           HERE.parents[1] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_baselines
import analyze_run
import panels
import b02_analyze
from baseline_worker import torch_batch
from candidate_worker import BATCHES, CONTROL

ROOT = panels.ROOT
STATUS = 'R38_R7_B03_SCREEN_MECHANICAL_RESULT_SEE_SEMANTIC_REVIEW'
BASELINES = ('T0', 'T1')
CONTEXT = (('N0', 'S0'), ('N0', 'T0'), ('N0', 'T1'), ('T1', 'T0'), ('S0', 'T0'))


def native_records(batch, arm, preflight, source_commit):
    """Row key -> record of one native arm, read from its own batch."""
    source, receipt = analyze_baselines.load_chain(batch)
    analyze_baselines.belongs(receipt, batch, preflight['panel_sha256'], source_commit)
    records = analyze_run.load(source / arm / 'records.json')
    texts = [item['text'] for item in analyze_run.load(source / arm / 'raw-v100-only.json')]
    if len(records) != len(texts) or len({r['token_record_sha256'] for r in records}) != len(records):
        raise SystemExit('the native records and texts of %s do not match: %s' % (arm, batch))
    return {record['token_record_sha256']: {
        'chrfpp': record['chrfpp'], 'capped': record['finish'] == 'length',
        'generated_ids_sha256': record['generated_ids_sha256'],
        'generated_tokens': record['generated_tokens'], 'hypothesis': text}
        for record, text in zip(records, texts)}


def load(version, panel_version, baseline_version, source_commit):
    """The SCREEN-64 rows with every native arm, in panel order."""
    panel, preflight = panels.load_panels(panel_version)
    rows = [row for row in panel['rows'] if row['screen']]
    batch = BATCHES['native'] % version
    if not (ROOT / batch).with_name(batch + '.chain_receipt.json').is_file():
        raise SystemExit('the native candidate screen is missing: ' + batch)
    source, receipt = analyze_baselines.load_chain(batch)
    analyze_baselines.belongs(receipt, batch, preflight['panel_sha256'], source_commit)
    if receipt['row_keys'] != [row['token_record_sha256'] for row in rows] or CONTROL not in receipt['arms']:
        raise SystemExit('not a native screen of the SCREEN-64 rows with its control: ' + batch)
    by_key = {arm: native_records(batch, arm, preflight, source_commit) for arm in receipt['arms']}
    batches = {arm: batch for arm in receipt['arms']}
    # The A03 native baselines belong to their own commit; only the panel must match.
    for arm in BASELINES:
        batches[arm], source, _ = analyze_baselines.native_source(baseline_version, arm,
                                                                  preflight['panel_sha256'], None)
        by_key[arm] = native_records(batches[arm], arm, preflight, None)
    # S0 is the research path on the same rows: the torch full-prefix batch of the A03 stage.
    s0 = torch_batch('S0', 'screen', baseline_version)
    records = b02_analyze.batch_rows(s0, 'S0', rows, preflight, None)
    if records is None:
        raise SystemExit('the torch S0 screen batch is missing: ' + s0)
    by_key['S0'] = {row['token_record_sha256']: record for row, record in zip(rows, records)}
    batches['S0'] = s0
    for arm, found in by_key.items():
        missing = [row['token_record_sha256'][:12] for row in rows if row['token_record_sha256'] not in found]
        if missing:
            raise SystemExit('%s is missing %d screen rows' % (arm, len(missing)))
    return rows, by_key, preflight, batches


def derive(version, panel_version, baseline_version, source_commit=None):
    rows, by_key, preflight, batches = load(version, panel_version, baseline_version, source_commit)
    keys = [row['token_record_sha256'] for row in rows]
    found = {arm: [by_key[arm][key] for key in keys] for arm in by_key}
    result = {}
    for arm in sorted(found):
        if arm == CONTROL or arm in BASELINES or arm == 'S0':
            continue
        groups = analyze_baselines.paired(rows, found[arm], found[CONTROL])
        deltas = [groups['all:%s' % d]['mean_paired_delta'] for d in panels.DIRECTIONS]
        result[arm] = {'control': CONTROL, 'paired': groups,
                       'screen_chrf_not_negative': all(v >= 0 for v in deltas),
                       'against': {name: analyze_baselines.paired(rows, found[arm], found[name])
                                   for name in BASELINES + ('S0',)}}
    context = {'%s_minus_%s' % (a, b): analyze_baselines.paired(rows, found[a], found[b])
               for a, b in CONTEXT}
    return {'status': STATUS, 'stage': 'B03', 'scope': panels.SCOPE,
            'panel_sha256': preflight['panel_sha256'], 'screen_rows': len(rows),
            'arms': sorted(found), 'batches': batches, 'results': result, 'context': context,
            'bootstrap': {'resamples': analyze_baselines.RESAMPLES, 'seed': analyze_baselines.SEED,
                          'unit': 'semantic family'},
            'optimizer_updates': 0, 'promotion_eligible': False,
            'note': 'N0, the candidates, T0 and T1 are native-runtime outputs; S0 is the torch '
                    'full-prefix path. The candidate screen is candidate against N0 under the '
                    'same runtime; the others are context, never a screen.'}, rows, found


def main():
    if len(sys.argv) not in (5, 6):
        raise SystemExit(__doc__)
    out_name, version, panel_version, baseline_version = sys.argv[1:5]
    out = ROOT / out_name
    if out.exists():
        raise SystemExit('output exists; no replay')
    result, rows, found = derive(int(version), int(panel_version), int(baseline_version),
                                 sys.argv[5] if len(sys.argv) == 6 else None)
    out.mkdir(mode=0o700)
    analyze_run.dump(out, 'actual-results.json', result)
    analyze_run.dump(out, 'texts-v100-only.json', {
        'rows': [{'index': i, 'group': row['group'], 'panel': row['panel'], 'direction': row['direction'],
                  'reference': row['reference'],
                  'systems': {arm: found[arm][i]['hypothesis'] for arm in sorted(found)}}
                 for i, row in enumerate(rows)]})
    print(json.dumps({name: {'control': r['control'], 'screen': r['screen_chrf_not_negative'],
                             'all': {k: v for k, v in r['paired'].items() if k.startswith('all:')}}
                      for name, r in result['results'].items()}, sort_keys=True, indent=1))


if __name__ == '__main__':
    sys.exit(main())
