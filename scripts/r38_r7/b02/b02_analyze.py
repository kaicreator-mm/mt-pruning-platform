"""R38-R7 B02: mechanical screen analysis on SCREEN-64.

Usage: analyze_b02.py OUT_NAME VERSION PANEL_VERSION BASELINE_VERSION [SOURCE_COMMIT]

Paired chrF++ of every trained arm against its matched control (F3 and F4 against F0, the
zero adapter on the same cached runtime; F2 against the A03 baseline S0 on the standard
cached decoder), plus the cross-runtime comparison with F2, by direction, with the family
bootstrap of the baseline analysis. The mechanical part of the R7-GATE-v1 screen is a
paired chrF++ delta that is not negative in either direction; the semantic classes need
the authored review. Raw text is written only to texts-v100-only.json.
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
from b02_worker import ACCEPTED, BATCHES, TRAIN_ARMS, parse_arm, terminal

ROOT = panels.ROOT
STATUS = 'R38_R7_B02_SCREEN_MECHANICAL_RESULT_SEE_SEMANTIC_REVIEW'
PAIRS = {'F3': 'F0', 'F4': 'F0', 'F2': 'S0'}
CROSS = 'F2@64'


def found(records):
    return [{'chrfpp': r['chrfpp'], 'capped': bool(r['capped']),
             'generated_ids_sha256': r['generated_ids_sha256'], 'hypothesis': r.get('hypothesis')}
            for r in records]


def load_screen(version, panel_version, baseline_version, source_commit):
    """The screen rows with every generated arm and the S0 baseline, in panel order."""
    panel, preflight = panels.load_panels(panel_version)
    rows = panel['rows']
    screen = [i for i, row in enumerate(rows) if row['screen']]
    source, receipt = terminal(BATCHES['generate'] % version)
    if receipt['panel_sha256'] != preflight['panel_sha256'] or (
            source_commit is not None and receipt['source_commit'] != source_commit):
        raise SystemExit('the generation batch belongs to another panel or commit')
    arms = {}
    for name in receipt['arms']:
        if name.startswith(('F3', 'F4')):          # a trained expert adapter needs its own admission
            check = source / name / 'kvcheck.json'
            if not check.is_file() or json.loads(check.read_bytes())['status'] not in ACCEPTED:
                raise SystemExit('an arm was generated without an admitted decoder: ' + name)
        records = [json.loads((source / name / ('gen-%02d.result.json' % i)).read_bytes())
                   for i in range(len(screen))]
        for index, (row, record) in enumerate(zip([rows[i] for i in screen], records)):
            if record['token_record_sha256'] != row['token_record_sha256'] or record['index'] != index:
                raise SystemExit('generation row identity mismatch: %s %d' % (name, index))
        arms[name] = found(records)
    base, base_receipt = terminal('r38-r7-a03-torch-v%d' % baseline_version)
    if base_receipt['panel_sha256'] != preflight['panel_sha256']:
        raise SystemExit('the S0 baseline belongs to another panel')
    records = [json.loads((base / 'S0' / ('gen-%02d.result.json' % i)).read_bytes()) for i in screen]
    for index, (row, record) in enumerate(zip([rows[i] for i in screen], records)):
        if record['token_record_sha256'] != row['token_record_sha256']:
            raise SystemExit('the S0 baseline row identity mismatches: %d' % index)
    arms['S0'] = found(records)
    return [rows[i] for i in screen], arms, preflight


def derive(version, panel_version, baseline_version, source_commit=None):
    rows, arms, preflight = load_screen(version, panel_version, baseline_version, source_commit)
    result = {}
    for name in sorted(arms):
        arm, step = parse_arm(name)
        if arm == 'F0':
            continue
        control = 'S0' if arm == 'F2' else 'F0'
        if control not in arms:
            raise SystemExit('the control of %s was not generated: %s' % (name, control))
        groups = analyze_baselines.paired(rows, arms[name], arms[control])
        deltas = [groups['all:%s' % d]['mean_paired_delta'] for d in panels.DIRECTIONS]
        result[name] = {'control': control, 'paired': groups,
                        'screen_chrf_not_negative': all(v >= 0 for v in deltas)}
        if arm in ('F3', 'F4') and step == 64 and CROSS in arms:
            result[name]['cross_runtime_vs_%s' % CROSS] = analyze_baselines.paired(rows, arms[name], arms[CROSS])
    return {'status': STATUS, 'scope': panels.SCOPE, 'panel_sha256': preflight['panel_sha256'],
            'screen_rows': len(rows), 'arms': sorted(arms), 'results': result,
            'bootstrap': {'resamples': analyze_baselines.RESAMPLES, 'seed': analyze_baselines.SEED,
                          'unit': 'semantic family'},
            'optimizer_updates': 64, 'promotion_eligible': False,
            'note': 'F3 and F4 share the composite cached runtime with F0; F2 shares the standard cached '
                    'runtime with S0. The F3/F4 against F2 comparison crosses the two runtimes.'}, rows, arms


def main():
    if len(sys.argv) not in (5, 6):
        raise SystemExit(__doc__)
    out_name, version, panel_version, baseline_version = sys.argv[1:5]
    out = ROOT / out_name
    if out.exists():
        raise SystemExit('output exists; no replay')
    result, rows, arms = derive(int(version), int(panel_version), int(baseline_version),
                                sys.argv[5] if len(sys.argv) == 6 else None)
    out.mkdir(mode=0o700)
    analyze_baselines.analyze_run.dump(out, 'actual-results.json', result)
    analyze_baselines.analyze_run.dump(out, 'texts-v100-only.json', {
        'rows': [{'index': i, 'group': row['group'], 'panel': row['panel'], 'direction': row['direction'],
                  'reference': row['reference'], 'systems': {arm: arms[arm][i]['hypothesis'] for arm in sorted(arms)}}
                 for i, row in enumerate(rows)]})
    print(json.dumps({name: {'control': r['control'], 'screen': r['screen_chrf_not_negative'],
                             'all': {k: v for k, v in r['paired'].items() if k.startswith('all:')}}
                      for name, r in result['results'].items()}, sort_keys=True, indent=1))


if __name__ == '__main__':
    sys.exit(main())
