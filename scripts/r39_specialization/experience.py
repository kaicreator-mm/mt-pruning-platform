"""R39-DENSE-R1: the experience record of a node, in the seventeen fields every batch of the project
keeps, written from the receipts so that no number is copied by hand.

  python -I -B scripts/r39_specialization/experience.py NODE

Writes docs/research/r39-specialization/results/NODE/experience/<id>.yaml, once.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402

FIELDS = ('experiment_id', 'hypothesis', 'historical_basis', 'code_commit', 'model_identity', 'data_identity',
          'actual_training_updates', 'actual_training_tokens', 'checkpoint_identity', 'actual_generation',
          'positive_findings', 'negative_findings', 'root_cause', 'remaining_uncertainty', 'resource_usage',
          'reuse_value', 'next_action')
BASIS = ('Owner pointer-only invocation of 2026-12-20 (complete Issue #152); R39-DENSE-R1 under ADS 4.19.0 '
         'with the A1 manual claim (issue 152 comment 7884402743); the plan, the Task DAG and the data contract '
         'at the planning commit 6df1fa212649d793ca30db6ca56ddadeb218a556')


def pair(counts):
    return ' and '.join('%s %d' % (d, counts[d]) for d in common.DIRECTIONS if counts.get(d))


def files_of(receipt, key):
    return '; '.join('%s %s' % (name, facts['sha256'][:12]) for name, facts in sorted(receipt[key].items()))


def r00(receipt, attempts):
    checks = receipt['checks']
    gaps = [p.split('.')[0] for p in receipt['pending'][:2]]
    return {
        'experiment_id': 'r39-r1-r00-binding-20261220',
        'hypothesis': 'The handoff of Issue #152 binds to what it names: the planning commit on the integration '
                      'branch, the Task Pack files at that commit, the pinned standard, the DAG check, and a V100 '
                      'that is free to be used under the #27 lease',
        'historical_basis': BASIS,
        'code_commit': receipt['code_commit'],
        'model_identity': 'no model loaded; read on the V100: %s' % '; '.join(
            '%s %s' % (name, 'GGUF ' + ', '.join('%s %d bytes' % (f, b) for f, b in spec['gguf_on_v100'].items())
                       if spec.get('gguf_on_v100') else ('HF weights present' if spec.get('hf_weights_on_v100') else 'historical control, stored outputs reused'))
            for name, spec in receipt['models'].items() if isinstance(spec, dict)),
        'data_identity': 'no data text read: file names, sizes and hashes on the V100 only',
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none', 'actual_generation': 'none',
        'positive_findings': ['%d of %d checks true: %s' % (sum(checks.values()), len(checks), ', '.join(sorted(checks)))],
        'negative_findings': [
            'attempt 1 is kept as %s: the probe stopped on the memory figure of /proc/meminfo and GitHub reset one ls-remote'
            % attempts[0]] + [
            'attempt 2 is kept as %s: every reading held except that the node counted its own two preparation units '
            'as a conflicting wave' % attempts[1],
            'two environment gaps at claim time: %s' % '; '.join(gaps)],
        'root_cause': 'not a failure of the binding: the two earlier attempts stopped on defects of the probe itself, '
                      'each repaired before the third run',
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': 'CPU only, seconds on the V100 and in the worktree; no GPU and no lease held',
        'reuse_value': 'scripts/r39_specialization/r00_bind.py binds a batch to its planning commit, its Task Pack, '
                       'the DAG check, the pinned standard and the readings of the host; its probe reads a memory '
                       'figure with its unit and does not count the preparation units of its own batch',
        'next_action': 'D01, D02 and P01 start from this binding; the two environment gaps are closed by P02',
        'scope': receipt['scope'],
    }


def d01(receipt, attempts):
    identity, states = receipt['identity'], receipt['states']
    qualified = receipt['qualified_candidates']
    flags = receipt['flags']
    return {
        'experiment_id': 'r39-r1-d01-recovery-20261220',
        'hypothesis': 'The historical zh-my data the inventory names is on the Drive under the listed ids and hashes, '
                      'and once the review chains are applied by id it yields candidates whose structure is sound',
        'historical_basis': BASIS + '; docs/research/r39-data/inventory.json at 69e668c2',
        'code_commit': receipt['code_commit'],
        'model_identity': 'none',
        'data_identity': 'inventory of %d listings (%d verified, %d verified under another name, %d reconstructed '
                         'from split parts, %d mismatch, %d missing); effective records %s'
                         % (identity['listings'], identity['files']['VERIFIED'], identity['files']['VERIFIED_UNDER_ANOTHER_NAME'],
                            identity['files']['RECONSTRUCTED_FROM_SPLIT_PARTS'], identity['files']['MISMATCH'],
                            identity['files']['MISSING'], files_of(receipt, 'snapshot')),
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none', 'actual_generation': 'none',
        'positive_findings': [
            'every FT, E1, E2, E3, L and review file is verified by the sha256 the inventory recorded and by its Drive id',
            'qualified candidates %d: %s' % (qualified['total'], '; '.join(
                '%s %s' % (track, pair(qualified[track])) for track in ('FT', 'E2', 'E3', 'L'))),
            'E1 documents %d with %d of %d candidate spans found in their text and no Zawgyi marker'
            % (receipt['e1_documents']['state']['QUALIFIED_CANDIDATE'], receipt['e1_documents']['spans']['spans_in_text'],
               receipt['e1_documents']['spans']['spans']),
            'E4 dictionary: %d entities with unique ids and both names' % receipt['e4_dictionary']['rows'],
            'review chains applied by id over %d rows; %d unified lineage groups over %d items; the E3 label agrees '
            'with the disposition on %d of %d cases'
            % (sum(receipt['reviews']['rows'].values()), receipt['lineage']['unified_groups'], receipt['lineage']['items'],
               receipt['reviews']['v3_e3_label_agrees_with_disposition'].get('True', 0), receipt['e3_cases'].get('rows', 0))],
        'negative_findings': [
            'identity not established for %s' % ', '.join(identity['not_established']),
            '%s kept as written: it read the %d E3 cases without a translation as failed pairs'
            % (attempts[0], states['E3']['GATING_CASE_WITHOUT_TARGET']['zh-my'] + states['E3']['GATING_CASE_WITHOUT_TARGET']['my-zh']),
            'isolated and not in the qualified set: FT %s uncertain and %s for digits or script on the wrong side; '
            'E2 %s uncertain' % (pair(states['FT']['ISOLATED_UNCERTAIN']), pair(states['FT']['ISOLATED_MECHANICAL_REVIEW']),
                                 pair(states['E2']['ISOLATED_UNCERTAIN'])),
            'digits on one side only in %d FT, %d E2 and %d L pairs (a flag, not a fail)'
            % (flags['FT'].get('digits_on_one_side_only', 0), flags['E2'].get('digits_on_one_side_only', 0),
               flags['L'].get('digits_on_one_side_only', 0)),
            'the three review manifests record training_admission_claimed false: the reviews are generated'],
        'root_cause': 'not established for the two E4 files whose identity is open; the misclassification of the '
                      'first run was a reading of the plan, a gating case carrying no translation by design',
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': 'CPU on the V100; every Drive directory listed by id through rclone; raw text kept under '
                          '/home/cc/.cache/mt-pruning/r39-r1-data; no GPU, no lease',
        'reuse_value': 'scripts/r39_specialization/d01_recover.py reads the historical batches by id, applies the '
                       'review chains, classifies each item and records identity by content hash; the item files are '
                       'what D03 pools',
        'next_action': 'D03 pools the qualified candidates; a bounded authored review of a pilot subset stays the '
                       'open option before any training admission is claimed',
        'scope': receipt['scope'],
    }


def d02(receipt, attempts):
    totals, tracks, identity = receipt['totals'], receipt['tracks'], receipt['identity']
    return {
        'experiment_id': 'r39-r1-d02-import-20261220',
        'hypothesis': 'The first Wave01 supplement snapshot is what its manifest says: each shard identified by hash, '
                      'bytes and rows, its records sound in structure, with trainable pairs and gating cases apart',
        'historical_basis': BASIS + '; docs/research/r39-specialization/wave01-snapshot.json',
        'code_commit': receipt['code_commit'],
        'model_identity': 'none',
        'data_identity': '%d shards verified (%s); items %s'
                         % (identity['files']['VERIFIED'], receipt['shards'].get('sha256', receipt['shards'].get('snapshot_sha256', ''))[:12] if isinstance(receipt['shards'], dict) else '',
                            files_of(receipt, 'snapshot_output')),
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none', 'actual_generation': 'none',
        'positive_findings': [
            'no row problem and no family problem over %d candidates: %d trainable pairs, %d gating cases, %d uncertain'
            % (totals['candidates'], totals['trainable_pairs'], totals['gating_cases'], totals['uncertain']),
            'trainable pairs by track: %s' % ', '.join('%s %d' % (t, tracks[t]['actual']['trainable_pairs'])
                                                       for t in ('B1', 'B2', 'B3', 'B5', 'B6')),
            'every declared count agrees with the rows read: records, families, directions and uncertain flags'],
        'negative_findings': [
            '%d later files with %d rows are on the Drive and not in the snapshot' % (
                len(receipt['later_files_not_in_this_snapshot']), sum(f['rows'] for f in receipt['later_files_not_in_this_snapshot'])),
            'B4 is gating data: %d cases, none a training pair here' % totals['gating_cases'],
            'fidelity and the truth of the sense and gating labels are not established: the check is structure and spans'],
        'root_cause': 'not a failure',
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': 'CPU on the V100; the supplement folder listed by id through rclone; raw text kept under '
                          '/home/cc/.cache/mt-pruning/r39-r1-data; no GPU, no lease',
        'reuse_value': 'scripts/r39_specialization/d02_import.py validates a snapshot shard by shard and leaves each '
                       'record in one state; a later snapshot is frozen and checked the same way',
        'next_action': 'D03 pools the trainable pairs and the gating cases; the later files wait for a new snapshot',
        'scope': receipt['scope'],
    }


def d03(receipt, attempts):
    summary, fit, removals = receipt['summary'], receipt['sft_fit'], receipt['removals']
    receipts = tuple(common.sha256_file(common.RESULTS / n / 'receipt.json')[:12] for n in ('D01', 'D02'))
    sft, loop = summary['SFT'], summary['LOOP']
    one, seven = receipt['tokenizers']['hy-mt3-1.8b'], receipt['tokenizers']['hy-mt3-7b']
    return {
        'experiment_id': 'r39-r1-d03-dataset-20261220',
        'hypothesis': 'The qualified candidates of D01 and the trainable records of D02 form one dataset that can be '
                      'split by group without leakage, keeps the old evaluation roles apart, and is rebuilt with the '
                      'tokenizer of each model',
        'historical_basis': BASIS + '; the D01 receipt %s and the D02 receipt %s' % receipts,
        'code_commit': receipt['code_commit'],
        'model_identity': 'none loaded; the tokenizers of Hy-MT3-1.8B and Hy-MT3-7B at their pinned revisions',
        'data_identity': 'D01 and D02 outputs read back against their receipts (%d files); dev192 %s; R7 archive %s'
                         % (len(receipt['inputs']), receipt['protection']['files']['panels']['sha256'][:12],
                            receipt['protection']['archive']['sha256'][:12]),
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none', 'actual_generation': 'none',
        'positive_findings': [
            '%d rows: SFT %d, Loop %d, Engram %d' % (
                sum(p['rows'] for p in summary.values()), sft['rows'], loop['rows'], summary['ENGRAM']['rows']),
            'SFT fit pairs %s with supervised tokens under the 1.8B %s and under the 7B %s' % (
                pair({d: fit[d]['pairs'] for d in common.DIRECTIONS}),
                pair({d: fit[d]['hy-mt3-1.8b']['supervised_tokens'] for d in common.DIRECTIONS}),
                pair({d: fit[d]['hy-mt3-7b']['supervised_tokens'] for d in common.DIRECTIONS})),
            'the assistant turn is the translation and the end token on all %d rows with a target under both tokenizers'
            % one['rows_with_a_target'],
            'the isolation index finds every one of %d protected texts with one character changed; no group matches '
            'a protected text' % removals['isolation_control']['queries'],
            'no group crosses a role and no text lies in two groups; %d groups, the largest of %d rows'
            % (removals['groups'], removals['largest_groups'][0][1])],
        'negative_findings': [
            '%s kept as written: it read the template tail of the 1.8B as a differing turn, took %d rows out for length '
            'and counted tokens over rows it had taken out' % (attempts[0], seven['rows_over_max_sequence']),
            'no row is a duplicate inside its track and direction and no row overlaps the protected texts, so no '
            'removal was exercised on real data',
            'the 7B tokenizer leaves %d rows over 1024 tokens (%d E1 documents, %d FT pairs); the length budget is '
            'left to the training nodes' % (seven['rows_over_max_sequence'], seven['tokens'].get('rows_over_max_sequence|E1', 0),
                                           seven['tokens'].get('rows_over_max_sequence|FT', 0))],
        'root_cause': 'not a failure; the first run measured a template tail as part of the turn',
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': 'CPU on the V100, about 2.5 minutes with both tokenizers; raw text and token ids kept under '
                          '/home/cc/.cache/mt-pruning/r39-r1-data/d03-v2; no GPU, no lease',
        'reuse_value': 'scripts/r39_specialization/d03_build.py pools, groups, splits and isolates by rule and rebuilds '
                       'every row with the tokenizer and chat template of each model; common.NearIndex answers the '
                       'R7 near-duplicate rule on a set the size of the batch',
        'next_action': 'F01, F02, L01 and the Engram nodes read the fit, cal and dev_probe rows from this dataset; '
                       'Q01 still has no independent set',
        'scope': receipt['scope'],
    }


RECORDS = {'R00': r00, 'D01': d01, 'D02': d02, 'D03': d03}
ATTEMPTS = {
    'R00': ['attempt-1-blocked-90117549.json', 'attempt-2-blocked-5886dbdf.json'],
    'D01': ['attempt-1-e3-cases-misclassified-f9bec121.json'],
    'D02': [], 'D03': ['attempt-1-turn-check-and-length-removal-38c3e235.json'],
}


def missing(record):
    return [field for field in FIELDS + ('scope',) if field not in record or record[field] in (None, '')]


def emit(record):
    """The record as YAML: a double-quoted scalar per field, lists of scalars."""
    if missing(record):
        raise ValueError('the record misses %s' % missing(record))
    lines = []
    for field in FIELDS + ('scope',):
        value = record[field]
        if isinstance(value, list):
            lines.append('%s:' % field)
            lines += ['  - %s' % json.dumps(item, ensure_ascii=False) for item in value]
        elif isinstance(value, int):
            lines.append('%s: %d' % (field, value))
        else:
            lines.append('%s: %s' % (field, json.dumps(value, ensure_ascii=False)))
    return '\n'.join(lines) + '\n'


def write(node_id):
    receipt = common.read_json(common.RESULTS / node_id / 'receipt.json')
    record = RECORDS[node_id](receipt, ATTEMPTS[node_id])
    path = common.RESULTS / node_id / 'experience' / (record['experiment_id'] + '.yaml')
    return record, path, common.write_new(path, emit(record).encode('utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('node')
    args = parser.parse_args()
    record, path, digest = write(args.node)
    print('%s %s %s' % (args.node, path.name, digest))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
