"""R38-R7 A03: mechanical analysis of the four baselines (T0, T1, S0, S1).

Usage: analyze_baselines.py OUT_NAME VERSION PANEL_VERSION [SOURCE_COMMIT]

Paired chrF++ of every ordered pair of systems on the same rows, by panel and direction,
with a 1,000-resample bootstrap over semantic families; exact-output identity between
systems; caps and truncations. No semantic class is assigned here: that needs the authored
review. Raw text is written only to texts-v100-only.json; the result holds numbers.
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parents[1] / 'r38_r6_1', HERE.parents[1] / 'r38_r5' / 'b01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_run
import panels
from baseline_worker import ARM_MEANING, BATCHES, NATIVE_ARMS, TORCH_ARMS

ROOT = panels.ROOT
STATUS = 'R38_R7_A03_BASELINES_MECHANICAL_RESULT_SEE_SEMANTIC_REVIEW'
RESAMPLES, SEED = 1000, 20261217
PAIRS = (('S1', 'S0'), ('S0', 'T1'), ('S1', 'T1'), ('S0', 'T0'), ('S1', 'T0'), ('T1', 'T0'))


def load_chain(batch):
    source = ROOT / batch
    chain = analyze_run.load(source.with_name(source.name + '.chain_receipt.json'))
    if chain.get('status') != 'CHAIN_TERMINAL':
        raise SystemExit('not a terminal chain: ' + batch)
    receipt = analyze_run.load(source / 'worker_receipt.json')
    if chain.get('worker_receipt_sha256') != analyze_run.sha(source / 'worker_receipt.json'):
        raise SystemExit('worker receipt does not match the chain receipt: ' + batch)
    return source, receipt


def native_source(version, arm):
    """The native batch of one arm and its name: its own batch, or a batch that holds both arms."""
    for batch in ('r38-r7-a03-native-%s-v%d' % (arm.lower(), version), BATCHES['native'] % version):
        if (ROOT / batch).with_name(batch + '.chain_receipt.json').is_file():
            return batch, load_chain(batch)
    raise SystemExit('the native baseline of %s is missing' % arm)


def records(source, receipt, arm, rows):
    """Per-row records of one arm in panel order, each checked against its row identity."""
    if arm in TORCH_ARMS:
        found = [analyze_run.load(source / arm / ('gen-%02d.result.json' % index))
                 for index in range(len(rows))]
        text = [record.get('hypothesis') for record in found]
    else:
        found = analyze_run.load(source / arm / 'records.json')
        text = [item['text'] for item in analyze_run.load(source / arm / 'raw-v100-only.json')]
    result = []
    for index, (row, record, hypothesis) in enumerate(zip(rows, found, text)):
        if (record['token_record_sha256'] != row['token_record_sha256']
                or record['group'] != row['group'] or record['direction'] != row['direction']
                or (record.get('index', index) != index)):
            raise SystemExit('baseline row identity mismatch: %s %d' % (arm, index))
        capped = (record['finish'] == 'length') if arm in NATIVE_ARMS else record['capped']
        result.append({'chrfpp': record['chrfpp'], 'capped': bool(capped),
                       'generated_ids_sha256': record['generated_ids_sha256'],
                       'generated_tokens': record['generated_tokens'], 'hypothesis': hypothesis})
    return result


def paired(rows, first, second):
    """chrF++ of `first` minus `second` on the same rows, by panel and direction."""
    groups = {}
    names = ['all'] + ['%s' % p for p in panels.PANELS]
    for name in names:
        for direction in panels.DIRECTIONS:
            subset = [(i, row) for i, row in enumerate(rows)
                      if row['direction'] == direction and (name == 'all' or row['panel'] == name)]
            if not subset:
                continue
            deltas = [first[i]['chrfpp'] - second[i]['chrfpp'] for i, _ in subset]
            families = {}
            for (i, row), delta in zip(subset, deltas):
                families.setdefault(row['semantic_family'], []).append(delta)
            units = list(families.values())
            rng = random.Random(SEED)
            means = []
            for _ in range(RESAMPLES):
                sample = [delta for unit in (rng.choice(units) for _ in units) for delta in unit]
                means.append(sum(sample) / len(sample))
            means.sort()
            groups['%s:%s' % (name, direction)] = {
                'pairs': len(deltas), 'mean_paired_delta': sum(deltas) / len(deltas),
                'bootstrap_95': [means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]],
                'improved': sum(d > 0 for d in deltas), 'worsened': sum(d < 0 for d in deltas),
                'same_score': sum(d == 0 for d in deltas), 'families': len(units),
                'identical_outputs': sum(first[i]['generated_ids_sha256'] == second[i]['generated_ids_sha256']
                                         for i, _ in subset),
                'first_capped': sum(first[i]['capped'] for i, _ in subset),
                'second_capped': sum(second[i]['capped'] for i, _ in subset)}
    return groups


def system_summary(rows, found):
    groups = {}
    for panel in panels.PANELS:
        for direction in panels.DIRECTIONS:
            subset = [found[i] for i, row in enumerate(rows)
                      if row['panel'] == panel and row['direction'] == direction]
            groups['%s:%s' % (panel, direction)] = {
                'rows': len(subset), 'chrfpp_mean': sum(r['chrfpp'] for r in subset) / len(subset),
                'capped': sum(r['capped'] for r in subset),
                'mean_generated_tokens': sum(r['generated_tokens'] for r in subset) / len(subset)}
    return groups


def derive(version, panel_version, source_commit=None):
    panel, preflight = panels.load_panels(panel_version)
    rows = panel['rows']
    source, receipt = load_chain(BATCHES['torch'] % version)
    if (receipt['panel_sha256'] != preflight['panel_sha256']
            or (source_commit is not None and receipt['source_commit'] != source_commit)):
        raise SystemExit('the torch baseline batch belongs to another panel or commit')
    batches = {arm: BATCHES['torch'] % version for arm in TORCH_ARMS}
    found = {arm: records(source, receipt, arm, rows) for arm in TORCH_ARMS}
    for arm in NATIVE_ARMS:
        batches[arm], (native, native_receipt) = native_source(version, arm)
        if (native_receipt['panel_sha256'] != preflight['panel_sha256']
                or (source_commit is not None and native_receipt['source_commit'] != source_commit)):
            raise SystemExit('a native baseline batch belongs to another panel or commit: ' + arm)
        if (native / arm / 'records.json').is_file():
            found[arm] = records(native, native_receipt, arm, rows)
    if set(found) != set(TORCH_ARMS) | set(NATIVE_ARMS):
        raise SystemExit('a baseline arm is missing: %s' % sorted(set(TORCH_ARMS + NATIVE_ARMS) - set(found)))
    result = {
        'status': STATUS, 'scope': preflight.get('scope', panels.SCOPE),
        'panel_sha256': preflight['panel_sha256'], 'rows': len(rows),
        'screen_rows': sum(r['screen'] for r in rows),
        'arms': {arm: {'meaning': ARM_MEANING[arm], 'groups': system_summary(rows, found[arm]),
                       'batch': batches[arm]}
                 for arm in sorted(found)},
        'paired': {'%s_minus_%s' % (a, b): paired(rows, found[a], found[b]) for a, b in PAIRS},
        'bootstrap': {'resamples': RESAMPLES, 'seed': SEED, 'unit': 'semantic family'},
        'optimizer_updates': 0, 'promotion_eligible': False,
        'note': 'T0 and T1 are native-runtime outputs; S0 and S1 are torch outputs of the cached '
                'decoder. Speed is never compared across the two runtimes.'}
    return rows, found, result


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    out_name, version, panel_version = sys.argv[1:4]
    out = ROOT / out_name
    if out.exists():
        raise SystemExit('output exists; no replay')
    rows, found, result = derive(int(version), int(panel_version), sys.argv[4] if len(sys.argv) == 5 else None)
    out.mkdir(mode=0o700)
    analyze_run.dump(out, 'actual-results.json', result)
    analyze_run.dump(out, 'texts-v100-only.json', {
        'rows': [{'index': i, 'group': row['group'], 'panel': row['panel'], 'direction': row['direction'],
                  'reference': row['reference'],
                  'systems': {arm: found[arm][i]['hypothesis'] for arm in sorted(found)}}
                 for i, row in enumerate(rows)]})
    print(json.dumps({name: {k: v for k, v in groups.items() if k.startswith('all:')}
                      for name, groups in result['paired'].items()}, sort_keys=True, indent=1))


if __name__ == '__main__':
    sys.exit(main())
