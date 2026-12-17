"""R38-R7 B02: mechanical screen analysis on SCREEN-64.

Usage: analyze_b02.py OUT_NAME VERSION PANEL_VERSION BASELINE_VERSION [SOURCE_COMMIT]

Paired chrF++ of every trained arm against its matched control (F3 and F4 against F0, the
zero adapter on the same composite path; F2 against the A03 baseline S0 on the standard
path), by direction, with the family bootstrap of the baseline analysis. Every arm is read
from its own full-prefix generation batch; the step-32 checkpoints are diagnostic and
optional. The mechanical part of the R7-GATE-v1 screen is a paired chrF++ delta that is not
negative in either direction; the semantic classes need the authored review. Raw text is
written only to texts-v100-only.json.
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
from baseline_worker import torch_batch
from b02_worker import parse_arm, terminal

ROOT = panels.ROOT
STATUS = 'R38_R7_B02_SCREEN_MECHANICAL_RESULT_SEE_SEMANTIC_REVIEW'
PAIRS = {'F3': 'F0', 'F4': 'F0', 'F2': 'S0'}
CROSS = 'F2@64'
REQUIRED = ('F0', 'F2@64', 'F3@64', 'F4@64')
OPTIONAL = ('F2@32', 'F3@32', 'F4@32')


def generation_batch(name, version):
    return 'r38-r7-b02-generate-%s-v%d' % (name.lower().replace('@', '-'), version)


def found(records):
    return [{'chrfpp': r['chrfpp'], 'capped': bool(r['capped']),
             'generated_ids_sha256': r['generated_ids_sha256'], 'hypothesis': r.get('hypothesis')}
            for r in records]


def batch_rows(batch, name, rows, preflight, source_commit):
    """The records of one arm generated on `rows`, checked against the row identities."""
    path = ROOT / batch
    if not path.with_name(batch + '.chain_receipt.json').is_file():
        return None
    source, receipt = terminal(batch)
    if receipt['panel_sha256'] != preflight['panel_sha256'] or (
            source_commit is not None and receipt['source_commit'] != source_commit):
        raise SystemExit('a generation batch belongs to another panel or commit: ' + batch)
    if receipt['decoder'] != 'full_prefix' or receipt['row_keys'] != [row['token_record_sha256'] for row in rows]:
        raise SystemExit('not a full-prefix batch of these rows: ' + batch)
    records = [json.loads((source / name / ('gen-%02d.result.json' % i)).read_bytes()) for i in range(len(rows))]
    for index, (row, record) in enumerate(zip(rows, records)):
        if record['token_record_sha256'] != row['token_record_sha256']:
            raise SystemExit('generation row identity mismatch: %s %d' % (name, index))
    return records


def load_screen(version, panel_version, baseline_version, source_commit):
    """The screen rows with every generated arm and the S0 baseline, in panel order."""
    panel, preflight = panels.load_panels(panel_version)
    screen = [row for row in panel['rows'] if row['screen']]
    arms, batches, missing = {}, {}, []
    for name in REQUIRED + OPTIONAL:
        records = batch_rows(generation_batch(name, version), name, screen, preflight, source_commit)
        if records is None:
            missing.append(name)
            continue
        arms[name] = found(records)
        batches[name] = generation_batch(name, version)
    base = torch_batch('S0', 'screen', baseline_version)
    records = batch_rows(base, 'S0', screen, preflight, source_commit)
    if records is None:
        missing.append('S0')
    else:
        arms['S0'] = found(records)
        batches['S0'] = base
    required = [name for name in REQUIRED + ('S0',) if name not in arms]
    if required:
        raise SystemExit('generation batches missing: ' + ', '.join(sorted(required)))
    return screen, arms, preflight, missing, batches


def derive(version, panel_version, baseline_version, source_commit=None):
    rows, arms, preflight, missing, batches = load_screen(version, panel_version, baseline_version,
                                                          source_commit)
    result = {}
    for name in sorted(arms):
        arm, step = parse_arm(name)
        if arm == 'F0':
            continue
        control = 'S0' if arm == 'F2' else 'F0'
        groups = analyze_baselines.paired(rows, arms[name], arms[control])
        deltas = [groups['all:%s' % d]['mean_paired_delta'] for d in panels.DIRECTIONS]
        result[name] = {'control': control, 'paired': groups,
                        'screen_chrf_not_negative': all(v >= 0 for v in deltas)}
        if arm in ('F3', 'F4') and CROSS in arms:
            result[name]['vs_%s' % CROSS.replace('@', '_at_')] = analyze_baselines.paired(
                rows, arms[name], arms[CROSS])
    return {'status': STATUS, 'scope': panels.SCOPE, 'panel_sha256': preflight['panel_sha256'],
            'screen_rows': len(rows), 'arms': sorted(arms), 'optional_arms_not_generated': missing,
            'batches': batches, 'results': result,
            'bootstrap': {'resamples': analyze_baselines.RESAMPLES, 'seed': analyze_baselines.SEED,
                          'unit': 'semantic family'},
            'optimizer_updates': 64, 'promotion_eligible': False,
            'note': 'Every arm is a full-prefix generation on the same panels: F3 and F4 share the '
                    'composite path with F0; F2 shares the standard path with the A03 baseline S0.'}, rows, arms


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
                  'reference': row['reference'],
                  'systems': {arm: arms[arm][i]['hypothesis'] for arm in sorted(arms)}}
                 for i, row in enumerate(rows)]})
    print(json.dumps({name: {'control': r['control'], 'screen': r['screen_chrf_not_negative'],
                             'all': {k: v for k, v in r['paired'].items() if k.startswith('all:')}}
                      for name, r in result['results'].items()}, sort_keys=True, indent=1))


if __name__ == '__main__':
    sys.exit(main())
