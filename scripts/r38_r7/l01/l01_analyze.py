"""R38-R7 L01: mechanical screen analysis of the gated loop on the my-zh screen rows.

Usage: l01_analyze.py OUT_NAME VERSION PANEL_VERSION [SOURCE_COMMIT]

Paired chrF++ of every trained arm (L3 and L4 at 32 and 64 updates) against L0 (the base of
the same full-prefix runtime), against L1 (the bare loop) and, for L4, against L3 at the
same checkpoint (the matched direct adapter), on the 32 my-zh rows of SCREEN-64, by panel,
with the family bootstrap of the baseline analysis. The mechanical screen is a paired
delta against every control that is not negative; the semantic classes need the authored
review. Raw text is written only to texts-v100-only.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parent / 'a03', HERE.parents[1] / 'r38_r6_1',
           HERE.parents[1] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_baselines
import panels
from l01_worker import BATCHES, DIRECTION, GENERATED, parse_arm
from b02_worker import terminal

ROOT = panels.ROOT
STATUS = 'R38_R7_L01_SCREEN_MECHANICAL_RESULT_SEE_SEMANTIC_REVIEW'


def controls(arm, step):
    """The controls of one trained arm: the base, the bare loop, and for the loop its direct twin."""
    return ('L0', 'L1', 'L3@%d' % step) if arm == 'L4' else ('L0', 'L1')


def derive(version, panel_version, source_commit=None):
    panel, preflight = panels.load_panels(panel_version)
    rows = [row for row in panel['rows'] if row['screen'] and row['direction'] == DIRECTION]
    source, receipt = terminal(BATCHES['generate'] % version)
    if receipt['panel_sha256'] != preflight['panel_sha256'] or (
            source_commit is not None and receipt['source_commit'] != source_commit):
        raise SystemExit('the generation batch belongs to another panel or commit')
    if tuple(sorted(receipt['arms'])) != tuple(sorted(GENERATED)):
        raise SystemExit('the generation batch does not hold exactly the registered arms')
    arms = {}
    for name in GENERATED:
        records = [json.loads((source / name / ('gen-%02d.result.json' % i)).read_bytes()) for i in range(len(rows))]
        for index, (row, record) in enumerate(zip(rows, records)):
            if record['token_record_sha256'] != row['token_record_sha256'] or record['index'] != index:
                raise SystemExit('generation row identity mismatch: %s %d' % (name, index))
        arms[name] = [{'chrfpp': r['chrfpp'], 'capped': bool(r['capped']),
                       'generated_ids_sha256': r['generated_ids_sha256'], 'hypothesis': r.get('hypothesis')}
                      for r in records]
    results = {}
    for name in sorted(arms):
        arm, step = parse_arm(name)
        if arm in ('L0', 'L1'):
            continue
        paired = {control: analyze_baselines.paired(rows, arms[name], arms[control]) for control in controls(arm, step)}
        deltas = {control: paired[control]['all:%s' % DIRECTION]['mean_paired_delta'] for control in paired}
        results[name] = {'control': 'L0', 'controls': list(paired), 'paired': paired['L0'], 'against': paired,
                         'mean_paired_delta': deltas['L0'], 'mean_paired_delta_by_control': deltas,
                         'screen_chrf_not_negative': all(v >= 0 for v in deltas.values())}
    return {'status': STATUS, 'stage': 'L01', 'scope': panels.SCOPE, 'panel_sha256': preflight['panel_sha256'],
            'rows': len(rows), 'direction': DIRECTION, 'arms': list(GENERATED), 'results': results,
            'bootstrap': {'resamples': analyze_baselines.RESAMPLES, 'seed': analyze_baselines.SEED,
                          'unit': 'semantic family'},
            'optimizer_updates': 64, 'promotion_eligible': False,
            'note': 'L0, L1, L3 and L4 are all full-prefix outputs of the loop runtime; zh-my is '
                    'not admitted for this window. L4 is read against the base, the bare loop and '
                    'the matched direct adapter L3 at the same checkpoint.'}, rows, arms


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    out_name, version, panel_version = sys.argv[1:4]
    out = ROOT / out_name
    if out.exists():
        raise SystemExit('output exists; no replay')
    result, rows, arms = derive(int(version), int(panel_version), sys.argv[4] if len(sys.argv) == 5 else None)
    out.mkdir(mode=0o700)
    analyze_baselines.analyze_run.dump(out, 'actual-results.json', result)
    analyze_baselines.analyze_run.dump(out, 'texts-v100-only.json', {
        'rows': [{'index': i, 'group': row['group'], 'panel': row['panel'], 'direction': row['direction'],
                  'reference': row['reference'], 'systems': {arm: arms[arm][i]['hypothesis'] for arm in GENERATED}}
                 for i, row in enumerate(rows)]})
    print(json.dumps({name: {'deltas': r['mean_paired_delta_by_control'], 'screen': r['screen_chrf_not_negative'],
                             'all': r['paired'].get('all:%s' % DIRECTION)}
                      for name, r in result['results'].items()}, sort_keys=True, indent=1))


if __name__ == '__main__':
    sys.exit(main())
