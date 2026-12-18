"""R38-R7 A03: mechanical analysis of the four baselines (T0, T1, S0, S1).

Usage: analyze_baselines.py OUT_NAME VERSION PANEL_VERSION [SOURCE_COMMIT]

Paired chrF++ of every ordered pair of systems on the same rows, by panel and direction,
with a 1,000-resample bootstrap over semantic families; exact-output identity between
systems; caps and truncations. No semantic class is assigned here: that needs the authored
review. Raw text is written only to texts-v100-only.json; the result holds numbers.

Every arm is read from its own batches: the native arms from one batch each, the torch arms
from their full-prefix row-set batches (SCREEN-64 first, then the two halves of the other
rows). A row is compared when every arm holds it; rows still missing are listed.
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
from baseline_worker import (ARM_MEANING, BATCHES, NATIVE_ARMS, ROW_SETS, TORCH_ARMS, row_set,
                             torch_batch)

ROOT = panels.ROOT
STATUS = 'R38_R7_A03_BASELINES_MECHANICAL_RESULT_SEE_SEMANTIC_REVIEW'
RESAMPLES, SEED = 1000, 20261217
PAIRS = (('S1', 'S0'), ('S0', 'T1'), ('S1', 'T1'), ('S0', 'T0'), ('S1', 'T0'), ('T1', 'T0'))
TORCH_PARTS = tuple(part for part in ROW_SETS if part != 'all')


def load_chain(batch):
    source = ROOT / batch
    chain = analyze_run.load(source.with_name(source.name + '.chain_receipt.json'))
    if chain.get('status') != 'CHAIN_TERMINAL':
        raise SystemExit('not a terminal chain: ' + batch)
    receipt = analyze_run.load(source / 'worker_receipt.json')
    if chain.get('worker_receipt_sha256') != analyze_run.sha(source / 'worker_receipt.json'):
        raise SystemExit('worker receipt does not match the chain receipt: ' + batch)
    return source, receipt


def belongs(receipt, batch, panel_sha256, source_commit):
    if receipt['panel_sha256'] != panel_sha256 or (
            source_commit is not None and receipt['source_commit'] != source_commit):
        raise SystemExit('a baseline batch belongs to another panel or commit: ' + batch)


def native_source(version, arm, panel_sha256, source_commit):
    """The native batch of one arm and its name: its own batch, or a batch that holds both arms."""
    for batch in ('r38-r7-a03-native-%s-v%d' % (arm.lower(), version), BATCHES['native'] % version):
        if (ROOT / batch).with_name(batch + '.chain_receipt.json').is_file():
            source, receipt = load_chain(batch)
            belongs(receipt, batch, panel_sha256, source_commit)
            return batch, source, receipt
    raise SystemExit('the native baseline of %s is missing' % arm)


def mark(record):
    return {'chrfpp': record['chrfpp'], 'capped': bool(record['capped']),
            'generated_ids_sha256': record['generated_ids_sha256'],
            'generated_tokens': record['generated_tokens'], 'hypothesis': record.get('hypothesis')}


def arm_records(version, arm, panel_sha256, source_commit):
    """Row key -> record of one arm from its batches, and the batches read."""
    found, batches = {}, []
    if arm in NATIVE_ARMS:
        batch, source, receipt = native_source(version, arm, panel_sha256, source_commit)
        records = analyze_run.load(source / arm / 'records.json')
        text = [item['text'] for item in analyze_run.load(source / arm / 'raw-v100-only.json')]
        for record, hypothesis in zip(records, text):
            capped = record['finish'] == 'length'
            found[record['token_record_sha256']] = {
                'chrfpp': record['chrfpp'], 'capped': bool(capped),
                'generated_ids_sha256': record['generated_ids_sha256'],
                'generated_tokens': record['generated_tokens'], 'hypothesis': hypothesis}
        batches.append(batch)
        return found, batches
    for part in TORCH_PARTS:
        batch = torch_batch(arm, part, version)
        if not (ROOT / batch).with_name(batch + '.chain_receipt.json').is_file():
            continue
        source, receipt = load_chain(batch)
        belongs(receipt, batch, panel_sha256, source_commit)
        rows = analyze_run.load(source / arm / 'rows.json')
        keys = [row['token_record_sha256'] for row in rows]
        if receipt['decoder'] != 'full_prefix' or receipt['row_keys'] != keys:
            raise SystemExit('a torch batch is not a full-prefix batch of its row list: ' + batch)
        for index, key in enumerate(keys):
            record = analyze_run.load(source / arm / ('gen-%02d.result.json' % index))
            if record['token_record_sha256'] != key:
                raise SystemExit('baseline row identity mismatch: %s %d' % (arm, index))
            found[key] = mark(record)
        batches.append(batch)
    return found, batches


def kvcheck_report(version, panel_sha256):
    """The decoder check of these panels: its status decides which path the arms may use."""
    batch = BATCHES['kvcheck'] % version
    if not (ROOT / batch).with_name(batch + '.chain_receipt.json').is_file():
        return {'batch': batch, 'status': 'NOT_AVAILABLE'}
    source, receipt = load_chain(batch)
    belongs(receipt, batch, panel_sha256, None)
    report = analyze_run.load(source / 'kvcheck.json')
    if receipt['kvcheck_sha256'] != analyze_run.sha(source / 'kvcheck.json'):
        raise SystemExit('the kvcheck report does not match its receipt')
    return {'batch': batch, 'status': report['status'],
            'identical_rows': {arm: item['identical_rows'] for arm, item in report['arms'].items()},
            'check_rows': next(iter(report['arms'].values()))['rows'],
            'divergences': len(report['divergences']),
            'kvcheck_sha256': receipt['kvcheck_sha256']}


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
            if not subset:            # a panel and direction without a compared row has no group
                continue
            groups['%s:%s' % (panel, direction)] = {
                'rows': len(subset), 'chrfpp_mean': sum(r['chrfpp'] for r in subset) / len(subset),
                'capped': sum(r['capped'] for r in subset),
                'mean_generated_tokens': sum(r['generated_tokens'] for r in subset) / len(subset)}
    return groups


def derive(version, panel_version, source_commit=None):
    panel, preflight = panels.load_panels(panel_version)
    rows = panel['rows']
    by_key, batches = {}, {}
    for arm in TORCH_ARMS + NATIVE_ARMS:
        by_key[arm], batches[arm] = arm_records(version, arm, preflight['panel_sha256'], source_commit)
        if not by_key[arm]:
            raise SystemExit('no batch of %s was generated' % arm)
    complete = [i for i, row in enumerate(rows)
                if all(row['token_record_sha256'] in by_key[arm] for arm in by_key)]
    if not complete:
        raise SystemExit('no row holds every baseline arm')
    compared = [rows[i] for i in complete]
    found = {arm: [by_key[arm][row['token_record_sha256']] for row in compared] for arm in by_key}
    result = {
        'status': STATUS, 'scope': preflight.get('scope', panels.SCOPE),
        'panel_sha256': preflight['panel_sha256'], 'rows': len(rows), 'rows_compared': len(compared),
        'complete_panel': len(compared) == len(rows),
        'screen_rows_compared': sum(row['screen'] for row in compared),
        'missing_row_indices': [] if len(compared) == len(rows) else [
            i for i in range(len(rows)) if i not in set(complete)],
        'arms': {arm: {'meaning': ARM_MEANING[arm], 'groups': system_summary(compared, found[arm]),
                       'batches': batches[arm],
                       'runtime': 'native' if arm in NATIVE_ARMS else 'torch_full_prefix'}
                 for arm in sorted(found)},
        'kvcheck': kvcheck_report(version, preflight['panel_sha256']),
        'paired': {'%s_minus_%s' % (a, b): paired(compared, found[a], found[b]) for a, b in PAIRS},
        'bootstrap': {'resamples': RESAMPLES, 'seed': SEED, 'unit': 'semantic family'},
        'optimizer_updates': 0, 'promotion_eligible': False,
        'note': 'T0 and T1 are native-runtime outputs; S0 and S1 are torch outputs of the full-prefix '
                'path, the cached decoder having failed its check on these panels. Speed is never '
                'compared across the two runtimes.'}
    return complete, compared, found, result


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    out_name, version, panel_version = sys.argv[1:4]
    out = ROOT / out_name
    if out.exists():
        raise SystemExit('output exists; no replay')
    indices, rows, found, result = derive(int(version), int(panel_version),
                                          sys.argv[4] if len(sys.argv) == 5 else None)
    out.mkdir(mode=0o700)
    analyze_run.dump(out, 'actual-results.json', result)
    analyze_run.dump(out, 'texts-v100-only.json', {
        'rows': [{'index': index, 'group': row['group'], 'panel': row['panel'], 'direction': row['direction'],
                  'reference': row['reference'],
                  'systems': {arm: found[arm][i]['hypothesis'] for arm in sorted(found)}}
                 for i, (index, row) in enumerate(zip(indices, rows))]})
    print(json.dumps({'rows_compared': result['rows_compared'], 'complete_panel': result['complete_panel'],
                      'kvcheck': result['kvcheck']['status'],
                      'paired': {name: {k: v for k, v in groups.items() if k.startswith('all:')}
                                 for name, groups in result['paired'].items()}}, sort_keys=True, indent=1))


if __name__ == '__main__':
    sys.exit(main())
