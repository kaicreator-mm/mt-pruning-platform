"""R39-DENSE-R1: the experience record of a node, in the seventeen fields every batch of the project
keeps, written from the receipts so that no number is copied by hand.

  python -I -B scripts/r39_specialization/r39_experience.py NODE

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


def p01(receipt, attempts):
    models = receipt['models']

    def read(name):
        """What one HF arm read on dev192, beside the native arm R39-D01 published."""
        report = models[name]
        if not report['hf_runs']:
            return '%s: no HF run (%s)' % (name, ', '.join(report['failed_checks']))
        arm, run = next(iter(report['hf_runs'].items()))
        table, control, speed = run['tables']['all'], report['truncation_control'][arm], run['speed']
        return ('%s (%s): zh-my sentence mean %.3f and corpus %.3f, the native arm %.3f; my-zh %.3f and %.3f, native %.3f; '
                'rows at the budget %d and %d against %d and %d at the native cap; %.1f minutes, %d MiB peak'
                % (name, arm, table['zh-my']['chrfpp_sentence_mean'], table['zh-my']['chrfpp_corpus'],
                   control['zh-my']['native_r39_d01']['chrfpp_sentence_mean'],
                   table['my-zh']['chrfpp_sentence_mean'], table['my-zh']['chrfpp_corpus'],
                   control['my-zh']['native_r39_d01']['chrfpp_sentence_mean'],
                   control['zh-my']['hf_registered_budget']['hit_the_budget'], control['my-zh']['hf_registered_budget']['hit_the_budget'],
                   control['zh-my']['native_r39_d01']['hit_the_cap'], control['my-zh']['native_r39_d01']['hit_the_cap'],
                   speed['wall_seconds'] / 60, speed['peak_allocated_mib']))

    return {
        'experiment_id': 'r39-r1-p01-baseline-20261220',
        'hypothesis': 'The two dense models load from the HF weights under the runtime of this batch and read dev192 under '
                      'a budget registered from the length of the source before any generation, near what R39-D01 '
                      'published for the native arms',
        'historical_basis': BASIS + '; the dev192 numbers R39-D01 published, analysis-v2-20261220.json %s'
                            % receipt['native_published']['sha256'][:12],
        'code_commit': receipt['code_commit'],
        'model_identity': '; '.join('%s: weights %s (%d bytes), tokenizer files %s and %s against the tokenizer R39-D01 '
                                   'used; GGUF %s' % (name, r['identity']['weights_status'], r['identity']['weights_bytes'],
                                                      r['identity']['tokenizer_files_status'], r['tokenizer_against_r39_d01'],
                                                      ', '.join('%s %s' % (a, v) for a, v in r['gguf'].items()))
                                   for name, r in sorted(models.items())),
        'data_identity': 'dev192, the panel file D03 verified; the stored rows of the arms %s'
                         % '; '.join('%s %s' % (a, v['records_sha256'][:12]) for a, v in sorted(receipt['arms'].items())),
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none',
        'actual_generation': '; '.join('%s: %d rows of dev192, greedy, no penalty' % (a, v['rows'])
                                       for a, v in sorted(receipt['arms'].items())),
        'positive_findings': ['qualified models: %s' % (', '.join(receipt['qualified_models']) or 'none')]
                             + [read(name) for name in sorted(models) if models[name]['hf_runs']],
        'negative_findings': ['%s failed: %s' % (name, ', '.join(models[name]['failed_checks']))
                              for name in sorted(models) if not models[name]['qualified']] + [
            '%s kept as written: it expected of each capacity the files of both' % attempts[0],
            'the HF arms and the native arms are different runtimes and, for the 7B, different precisions: the '
            'differences are read, not paired'],
        'root_cause': 'not a failure; the first reading of the identity asked each capacity for the files of the other',
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': 'GPU on the V100 under the #27 lease, one arm at a time; raw outputs stay in the cache of the host',
        'reuse_value': 'scripts/r39_specialization/p01_baseline/ registers a generation budget from the source length, '
                       'reads dev192 from the HF weights of either model, and pairs every reading with the published '
                       'native numbers',
        'next_action': 'F01 and F02 pair their candidates with these records on the same runtime and budget',
        'scope': receipt['scope'],
    }


def p02(receipt, attempts):
    models = receipt['models']
    ready = next(m for m in models.values() if m.get('ready'))
    seven = models['hy-mt3-7b']
    inputs = next(((m.get('data') or {}).get('inputs') for m in models.values() if m.get('ready') and (m.get('data') or {}).get('inputs')), {})

    def read(name):
        m = models[name]
        if not m.get('ready'):
            return '%s (%s): not ready, %s' % (name, m['arm'], m['reason'])
        env, steps = m['environment'], m['steps']
        return ('%s (%s): ready; %d steps over %d rows, loss %s, gradient norms %s, %d trainable parameters on %d '
                'modules, %d MiB peak; adapters at zero, off and reloaded equal to the base token for token; on, %d of '
                '%d argmax positions changed; frozen weights unchanged'
                % (name, m['arm'], len(steps), 2 * m['recipe']['rows_per_direction'],
                   ' then '.join('%.3f' % x['loss'] for x in steps), ', '.join('%.2f' % x['gradient_norm'] for x in steps),
                   m['recipe']['trainable_parameters'], env['attention_modules_wrapped'], env['peak_allocated_mib'],
                   m['on']['positions'] - m['on']['same_argmax'], m['on']['positions']))

    return {
        'experiment_id': 'r39-r1-p02-smoke-20261220',
        'hypothesis': 'A real fine-tuning step can be taken on each dense model on the V100 under the runtime of this '
                      'batch: adapters that move, frozen weights that stay, OFF equal to the base, a saved adapter that '
                      'reloads',
        'historical_basis': BASIS + '; the HF weights whose identity P01 established before this node ran',
        'code_commit': receipt['code_commit'],
        'model_identity': '; '.join('%s: %s' % (name, m.get('meaning', m['arm'] + ': no run')) for name, m in sorted(models.items())),
        'data_identity': ('eight fit rows of D03, four per direction, the first by id among those that fit 384 tokens of '
                          'the model; the inputs of the arm that records them: ' + '; '.join('%s %s' % (n, v[:12]) for n, v in sorted(inputs.items()))
                          if inputs else 'the fit rows of D03 as its receipt names their files (rows.jsonl and the tokens of each model)'),
        'actual_training_updates': sum(m.get('actual_training_updates', 0) for m in models.values()),
        'actual_training_tokens': sum(m.get('actual_training_tokens', 0) for m in models.values()),
        'checkpoint_identity': 'the adapters of the smoke runs stay in the cache of the host beside their receipts',
        'actual_generation': 'none: two probe rows of two directions, logits compared position by position',
        'positive_findings': [read(name) for name in sorted(models) if models[name].get('ready')],
        'negative_findings': [read(name) for name in sorted(models) if not models[name].get('ready')] + [
            '%s kept as written: it recorded the 7B as not run while its weights were still downloading'
            % (attempts[0] if attempts else 'the first receipt'),
            'the first smoke of the 7B is kept as hf7-nf4.attempt-1-reload-compared-across-preparations.worker_receipt.json: '
            'eight checks of nine, because the reloaded adapters were compared on a base loaded for inference, whose '
            'layer norms run in float16 while the trained ones ran in float32 (largest logit difference %.2f, %d of %d '
            'argmax positions equal); under the preparation it was trained in the reload is exact'
            % ((seven.get('reload_under_the_inference_preparation') or {}).get('max_abs', 0.0),
               (seven.get('reload_under_the_inference_preparation') or {}).get('same_argmax', 0),
               (seven.get('reload_under_the_inference_preparation') or {}).get('positions', 0)),
            'bitsandbytes 0.45.5 was older than the transformers of the runtime asks (0.46.1): the first runs of the '
            'two 7B arms stopped on that import; 0.46.1 was installed into the venv of the batch, the only package '
            'changed (pip freeze before and after kept on the host under /home/cc/mt-ops/r39-r1)',
            'three smoke runs of the 1.8B before the fourth wrote a receipt: a dimension test that missed every '
            'two-dimensional weight, a comparison of a GPU tensor with a CPU copy, and a probe read where a comparison '
            'was expected'],
        'root_cause': 'not a failure of the path; the first receipt was written before the 7B weights were on the '
                      'host, and the first 7B smoke compared a reload across two preparations of the base',
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': 'GPU on the V100 under the #27 lease: seconds of training and a model load per arm; no lease '
                          'held after',
        'reuse_value': 'scripts/r39_specialization/p02_smoke/p02_path.py proves a fine-tuning path of either model with '
                       'one device-neutral exercise, and is the loader, the wrapper and the comparison of the nodes after',
        'next_action': 'F01 and F02 train on this path',
        'scope': receipt['scope'],
    }


def sft(receipt, node, capacity, precision, why, cause, action):
    """The record of an SFT node (F01, F02) from its receipt: one finding per candidate."""
    candidates = receipt['candidates']
    chosen = receipt['usable_start']['candidate']

    def finding(c):
        t, whole, screen = c['training'], c['gate']['sets']['all'], c['gate']['sets']['screen']
        first, selected = t['cal_readings'][0], t['selected']
        bound = lambda d: whole[d]['chrfpp_sentence_mean']['family_bootstrap_95'] or [0.0, 0.0]   # noqa: E731
        read = (c['semantic']['sets'] or {}).get('all')
        classes = ('; classes read blind: ' + '; '.join(
            '%s base %d correct, %d minor, %d major; candidate %d, %d, %d; repaired %d, broken %d, new major %d'
            % (d, v['base']['correct'], v['base']['minor'], v['base']['major'], v['candidate']['correct'],
               v['candidate']['minor'], v['candidate']['major'], v['repaired'], v['broken'], v['new_major'])
            for d, v in read.items())) if read else '; classes not read'
        return (
            '%s under %s: %d updates over %d supervised tokens in %.0f wall seconds, %d trainable parameters on %d '
            'modules; step %d of %d selected on cal (%.4f from %.4f); dev192 sentence-mean chrF++ against the base '
            'zh-my %+.3f (families %+.3f to %+.3f) and my-zh %+.3f (%+.3f to %+.3f), corpus-level %+.3f and %+.3f; '
            'rows improved, worsened, the same: zh-my %d, %d, %d; my-zh %d, %d, %d; SCREEN-64 %+.3f and %+.3f; '
            'mechanical step screen %s, full %s%s; %s'
            % (c['name'], c['plan']['file'], t['actual_training_updates'], t['actual_training_tokens'], t['wall_seconds'],
               t['trainable_parameters'], t['modules_wrapped'], selected['step'], t['data']['steps'],
               selected.get('selection_reading', selected['cal_cross_entropy']),
               first.get('selection_reading', first['cal_cross_entropy']),
               whole['zh-my']['chrfpp_sentence_mean']['difference'], bound('zh-my')[0], bound('zh-my')[1],
               whole['my-zh']['chrfpp_sentence_mean']['difference'], bound('my-zh')[0], bound('my-zh')[1],
               whole['zh-my']['chrfpp_corpus']['difference'], whole['my-zh']['chrfpp_corpus']['difference'],
               whole['zh-my']['rows_improved'], whole['zh-my']['rows_worsened'], whole['zh-my']['rows_same'],
               whole['my-zh']['rows_improved'], whole['my-zh']['rows_worsened'], whole['my-zh']['rows_same'],
               screen['zh-my']['chrfpp_sentence_mean']['difference'], screen['my-zh']['chrfpp_sentence_mean']['difference'],
               c['gate']['steps']['screen_mechanical'], c['gate']['steps']['full_mechanical'], classes,
               ', '.join('%s %s %s %+.3f' % (f['set'], f['direction'], f['reading'], f['value'])
                         for f in (c['gate']['failed_readings'] or [])) or 'no reading failed'))

    def failed(c):
        steps = c['gate']['steps']
        how = []
        if not steps['screen_mechanical']:
            how.append('the mechanical step of SCREEN-64')
        if steps['screen_mechanical'] and steps['screen_semantic'] is False:
            how.append('the semantic step of SCREEN-64')
        if steps['full_mechanical'] is False:
            how.append('the mechanical step of dev192')
        if steps['full_mechanical'] and steps['full_semantic'] is False:
            how.append('the semantic step of dev192')
        return '%s is %s on %s' % (c['name'], c['status'], ' and '.join(how) or 'nothing read')

    return {
        'experiment_id': 'r39-r1-%s-sft-20261220' % node.lower(),
        'hypothesis': 'LoRA on the attention projections of the %s over the SFT fit pairs of D03 gives translations that '
                      'pass the development gate against the base in both directions' % capacity,
        'historical_basis': BASIS + '; the baseline of P01 (receipt %s); the dataset of D03 (receipt %s)' % (
            common.sha256_file(common.RESULTS / 'P01' / 'receipt.json')[:12],
            common.sha256_file(common.RESULTS / 'D03' / 'receipt.json')[:12]),
        'code_commit': receipt['code_commit'],
        'model_identity': '%s, %s, with LoRA of rank 16 and alpha 32 on q, k, v and o; the adapters of the candidates: %s'
                          % (capacity, precision, '; '.join('%s %s' % (c['name'], c['candidate_run']['adapter']['files']['adapter_model.safetensors'][:12])
                                                            for c in candidates)),
        'data_identity': 'D03 pool SFT: %d rows trained on, %d cal rows, inputs %s' % (
            candidates[0]['training']['data']['rows_trained_on'], candidates[0]['training']['data']['cal_rows'],
            '; '.join('%s %s' % (n, v[:12]) for n, v in sorted(candidates[0]['training']['data']['inputs'].items()))),
        'actual_training_updates': sum(c['training']['actual_training_updates'] for c in candidates),
        'actual_training_tokens': sum(c['training']['actual_training_tokens'] for c in candidates),
        'checkpoint_identity': '; '.join('step %d of %d under %s' % (c['training']['selected']['step'], c['training']['data']['steps'], c['plan']['file'])
                                         for c in candidates),
        'actual_generation': '; '.join('%s: %d rows of dev192 in %.0f wall seconds' % (
            c['name'], c['candidate_run']['records']['rows'], c['candidate_run']['speed']['wall_seconds']) for c in candidates),
        'positive_findings': [finding(c) for c in candidates] + (
            ['%s passed both steps on both sets: its adapters are the usable start of this capacity' % chosen] if chosen else []),
        'negative_findings': [failed(c) for c in candidates if c['status'] != 'PASS'] + [
            '%s' % text for text in receipt['runs_without_a_candidate']] + [why],
        'root_cause': cause,
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': 'GPU on the V100 under the #27 lease: %s' % '; '.join(
            '%s %.0f wall minutes' % (c['name'], (c['training']['wall_seconds'] + c['candidate_run']['speed']['wall_seconds']) / 60)
            for c in candidates),
        'reuse_value': 'scripts/r39_specialization/f01_sft/ plans, trains, gates and reads a candidate of either capacity: '
                       'a plan registered before training, micro-batches that fit the card, a cal selection that follows '
                       'the weighting of the loss, a paired gate with bootstrap intervals, and a sheet that readers '
                       'classify blind',
        'next_action': action,
        'scope': receipt['scope'],
    }


def f02(receipt, attempts):
    seconds = sum(c['training']['training_quality']['seconds_per_step'] for c in receipt['candidates']) / max(1, len(receipt['candidates']))
    passed = receipt['usable_start']['candidate']
    read = (receipt['candidates'][0]['semantic'].get('sets') or {}).get('all') or {}
    return sft(receipt, 'F02', 'Hy-MT3-7B', 'NF4 base with float16 compute',
               why='the first registered plan (plan-attention-direction.json, three epochs, 519 steps) could not end inside '
                   'the 180 minutes one lease batch holds: the step of the 7B at one row a micro-batch took 31.5 seconds on '
                   'the V100 and a cal reading about 6.5 minutes; it was stopped after its first checkpoint, 38 minutes into '
                   'its lease, and wrote no receipt. The lease history shows that batch as rc 0 because a stopped unit '
                   'reads as exited; the chain then asked for the candidate batch, which ended in 9 seconds on rc 1 with no '
                   'candidate. The second plan (one epoch, 173 steps) was registered with its reason and trained',
               cause=('the one-epoch adapters raise chrF++ on dev192 in both directions and still make major errors the '
                      'base did not make: %s; the gate asks for no new major error and for a correct share not lower than '
                      'the base' % '; '.join(
                          '%s new major %d, correct %d from %d, repaired %d, broken %d'
                          % (d, v['new_major'], v['candidate']['correct'], v['base']['correct'], v['repaired'], v['broken'])
                          for d, v in read.items())
                     if not passed else 'not a failure: a candidate passed both steps on both sets'),
               action=('the LoRA SFT of the attention projections of the 7B over the SFT pool is closed for this round after '
                       'one completed plan; the usable start of the 7B is the original model; three epochs are %.1f hours of '
                       'steps alone at the %.1f seconds a step of the one-epoch run, more than one lease batch holds, so a '
                       'longer plan needs a training that resumes across batches; another plan of the 7B needs fit pairs of a '
                       'known fidelity, which is the teacher set K01 could not produce in this round'
                       % (519 * seconds / 3600, seconds)) if not passed else
                      'the adapters of %s are the usable start of the 7B; X01 reads whether they pass as a new candidate' % passed)


def e02(receipt, attempts):
    by_arm = {c['arm']: c for c in receipt['candidates']}
    training, readings = receipt['training'], receipt['readings']
    adapter = common.read_json(common.RESULTS / 'E02' / 'plan.json')['controls']['adapter']
    trained = {arm: t for arm, t in training.items() if arm not in ('shuffled', 'hint')}   # the shuffled arm is the memory
    whole = lambda arm: (by_arm[arm]['gate']['sets'] or {}).get('all') or {}   # noqa: E731

    def line(arm):
        c, r = by_arm[arm], readings.get(arm, {})
        pairing = c['gate'].get('pairing')
        return ('%s (%s) is %s: dev192 sentence-mean chrF++ %s; corpus %s; rows improved, worsened, with another text %s; '
                'new major %s%s; %s' % (
            arm, c['name'], c['status'],
            ', '.join('%s %+.3f' % (d, v['sentence_mean_chrfpp_difference']) for d, v in r.items()) or 'not read',
            ', '.join('%s %+.3f' % (d, v['corpus_chrfpp_difference']) for d, v in r.items()) or 'not read',
            ', '.join('%s %d, %d, %d' % (d, t['rows_improved'], t['rows_worsened'], t['rows_with_another_text'])
                      for d, t in whole(arm).items()),
            ', '.join('%s %s' % (d, v['new_major']) for d, v in r.items())
            if any(v['new_major'] is not None for v in r.values()) else 'not read',
            ('; the block of the hints on %d rows adds %d tokens' % (pairing['rows_with_a_block'], pairing['tokens_added']))
            if pairing else '',
            ', '.join('%s %s %s %+.3f' % (f['set'], f['direction'], f['reading'], f['value'])
                      for f in (c['gate']['failed_readings'] or [])) or 'no reading failed'))

    gates = receipt['functional_gates']
    real = receipt['real_memory']
    qualified = receipt['functional_qualified']
    if not qualified:
        root = 'the memory did not pass its functional gates: %s' % ', '.join(g['name'] for g in gates if not g['ok'])
    elif real['full_dev192_passed']:
        root = 'not a failure: the real memory passed its functional gates and the development gate'
    else:
        t = whole('memory')
        root = ('the real memory passed its functional gates and did not pass the development gate: %s. On dev192 it '
                'changes the text of %s, and over the rows it changes the better and the worse are close (%s)' % (
                    'the mechanical step' if not by_arm['memory']['gate']['steps']['full_mechanical'] else 'the blind semantic step',
                    ', '.join('%d of %d rows in %s' % (v['rows_with_another_text'], v['rows'], d) for d, v in t.items()),
                    ', '.join('%d better and %d worse in %s' % (v['rows_improved'], v['rows_worsened'], d) for d, v in t.items())))
    minutes = lambda seconds: '%.1f wall minutes' % (seconds / 60)   # noqa: E731
    return {
        'experiment_id': 'r39-r1-e02-engram-20261220',
        'hypothesis': 'A trainable memory addressed by the keys E01 verified, written at the matched key in the prompt '
                      'through a context gate and a zero output, passes its functional gates and the development gate '
                      'against the 1.8B base in both directions',
        'historical_basis': BASIS + '; E01 (receipt %s); the plan of E02 (sha256 %s, registered before training)' % (
            common.sha256_file(common.RESULTS / 'E01' / 'receipt.json')[:12], receipt['plan']['sha256'][:12]),
        'code_commit': receipt['code_commit'],
        'model_identity': 'Hy-MT3-1.8B in float16 with the memory: %d keys, %s trainable parameters (%s), written at %s; '
                          'the adapter of equal count: LoRA r%d, alpha %d on the query projections of %d layers, %d parameters'
                          % (receipt['memory']['keys'], receipt['memory']['trainable_parameters'],
                             ', '.join('%s %d' % kv for kv in sorted(receipt['memory']['parameters'].items())),
                             receipt['memory']['written_at'], adapter['r'], adapter['lora_alpha'], adapter['layers'],
                             by_arm['adapter']['training']['trainable_parameters'] if 'adapter' in by_arm
                             else adapter['trainable_parameters']),
        'data_identity': 'D03 pool SFT as F01; the hits of the training rows come from the prompts: %s' % json.dumps(
            receipt['hits_on_the_training_rows'], sort_keys=True),
        'actual_training_updates': sum(t['actual_training_updates'] or 0 for t in trained.values()),
        'actual_training_tokens': sum(t['actual_training_tokens'] or 0 for t in trained.values()),
        'checkpoint_identity': '; '.join('%s: step %s of %s' % (arm, (t.get('selected') or {}).get('step'), (t.get('data') or {}).get('steps'))
                                         for arm, t in trained.items())
                               + '; shuffled: the memory of the memory arm with its vectors passed along among the keys'
                               + ('; hint: not trained' if 'hint' in by_arm else ''),
        'actual_generation': '; '.join('%s: %d rows of dev192 in %s' % (
            arm, c['candidate_run']['records']['rows'], minutes(c['candidate_run']['speed']['wall_seconds']))
            for arm, c in by_arm.items()),
        'positive_findings': ['%s: %s' % (g['name'], 'ok' if g['ok'] else 'NOT OK') for g in gates]
                            + [line(arm) for arm in ('memory', 'shuffled', 'adapter', 'hint') if arm in by_arm],
        'negative_findings': ['%s did not pass: %s' % (g['name'], json.dumps(g['detail'])) for g in gates if not g['ok']]
                             + ['%s is %s' % (arm, by_arm[arm]['status']) for arm in by_arm if by_arm[arm]['status'] != 'PASS']
                             + list(attempts),
        'root_cause': root,
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': 'GPU on the V100 under the #27 lease: the trainings ' + '; '.join(
            '%s %s' % (arm, minutes(t['wall_seconds'])) for arm, t in trained.items() if t.get('wall_seconds'))
            + '; the candidates on dev192 ' + '; '.join(
                '%s %s' % (arm, minutes(c['candidate_run']['speed']['wall_seconds'])) for arm, c in by_arm.items()),
        'reuse_value': 'scripts/r39_specialization/e02_engram/ builds the address from a verified index, trains a memory '
                       'and an adapter of equal count on the same steps, reads seven functional gates on the real model, '
                       'and runs four candidates through the paired gate',
        'next_action': ('the memory of %s is a new candidate of the 1.8B; X01 reads it against the controls (those reaching '
                       'the full gate: %s)' % (real['name'], receipt['controls_reaching_the_full_gate'] or 'none'))
                      if real['full_dev192_passed'] else
                      ('the trainable memory over the index of E01 is closed for this round: the real memory did not pass '
                       'the %s of the development gate; the usable start of the 1.8B is the original model; the index '
                       'would need more verified keys before a larger table, and a gain would have to show against the '
                       'shuffled memory, the adapter and the hints'
                       % ('blind semantic step' if by_arm['memory']['gate']['steps']['full_mechanical'] else 'mechanical step')
                       if qualified else
                       'the memory is not qualified before any generation is read again: %s' % root),
        'scope': receipt['scope'],
    }


def f01(receipt, attempts):
    zh_my = [c['gate']['sets']['all']['zh-my']['chrfpp_sentence_mean']['difference'] for c in receipt['candidates']]
    return sft(receipt, 'F01', 'Hy-MT3-1.8B', 'HF weights in float16',
               why='the training receipt of r39-r1-f01-attention-candidate-v2 names the commit and the trainer hash read '
                   'at the end of its run: the worktree had been advanced while it trained, by commits that only gave the '
                   'trainer its model and node parameters; the trainer that ran is the one committed in b85255b3 '
                   '(f01_train.py 4d704438), and the receipts after it name the code they started with',
               cause='the SFT fit pairs raise the zh-my score of the 1.8B (sentence-mean chrF++ %+.3f to %+.3f on dev192 '
                    'over the candidates) and do not raise my-zh; the one candidate that passed the mechanical step on '
                    'both sets added major errors under a blind reading, so a higher chrF++ was not a higher fidelity; '
                    'the milder plan kept zh-my and lost my-zh at the corpus level. Which property of the fit pairs does '
                    'this is not established here' % (min(zh_my), max(zh_my)),
               action='the LoRA SFT of the attention projections of the 1.8B over the SFT pool is closed for this round '
                      'after three registered plans; the usable start of the 1.8B is the original model; F02 reads the 7B '
                      'on the same data; another SFT plan of the 1.8B needs fit pairs of a known fidelity, which is the '
                      'teacher set K01 could not produce in this round')


def e01(receipt, attempts):
    cells, index, rows, fit = receipt['cells'], receipt['index'], receipt['index']['rows'], receipt['index']['fit']

    def cell(direction, kind):
        c = cells[direction][kind]
        interval = c['interval']
        return ('%s %s: %d entries (support %d, dominance %.2f, occurrence %.2f), %.1f percent of the source units, '
                'occurrence %.3f against %.3f from an unrelated source and %.3f from a shuffled memory, advantage '
                '%+.3f in [%+.3f, %+.3f], %d of %d dev_probe rows with a match' % (
                    direction, kind, c['entries'], c['support'], c['dominance'], c['occurrence'], 100 * c['source_coverage'],
                    c['occurrence_rate'], c['unrelated_rate'], c['shuffled_rate'], c['advantage'], interval['lower'],
                    interval['upper'], c['sentences_with_candidates'], rows[direction]['dev_probe']))

    verified = ['%s %s' % (d, k) for d in common.DIRECTIONS for k in cells[d] if cells[d][k]['verdict'] == 'E01_GAIN_VERIFIED']
    conflict = []
    for direction, kinds in sorted(receipt['conflict_rejection'].items()):
        for kind, read in kinds.items():
            if read['collision_candidates']:
                conflict.append('%s %s: %d of the %d matches on the pairs of B3 are keys with a second sense; they hit '
                                 '%.3f, the others %.3f (%s)' % (
                                     direction, kind, read['collision_candidates'], read['candidates'],
                                     read['collision_occurrence_rate'], read['clean_occurrence_rate'],
                                     'lower' if read['collision_occurrence_rate'] < read['clean_occurrence_rate'] else 'not lower'))
    lower = sum(1 for direction, kinds in receipt['conflict_rejection'].items() for read in kinds.values()
                if read['collision_candidates'] and read['collision_occurrence_rate'] < read['clean_occurrence_rate'])
    with_collisions = sum(1 for kinds in receipt['conflict_rejection'].values() for r in kinds.values() if r['collision_candidates'])
    return {
        'experiment_id': 'r39-r1-e01-memory-20261220',
        'hypothesis': 'An index built from the fit pairs of D03 on the tracks B1, E2, E3 and B6 retrieves a phrase the '
                      'reference contains, on unseen families, more often than an unrelated source does, in at least one '
                      'key family and direction, over the coverage line of 5 percent that R8 N01 inherited',
        'historical_basis': BASIS + '; the reading of R8 N01: fit 088a48c4ff46, coverage fb00a6335b9b, no gain, every '
                            'open cell under the coverage line, the memory branch closed there with a larger fit corpus '
                            'as its condition',
        'code_commit': receipt['code_commit'],
        'model_identity': 'no model run; the model tokens are those of the tokenizer of Hy-MT3-1.8B (tokenizer.json %s)'
                          % index['tokenizer']['tokenizer_json_sha256'][:12],
        'data_identity': 'D03 rows %s; fit %s, cal %s, '
                         'dev_probe %s; the disambiguation pairs of B3, 60 a direction, read apart'
                         % (index['rows_sha256'][:12], pair({d: rows[d]['fit'] for d in common.DIRECTIONS}),
                            pair({d: rows[d]['cal'] for d in common.DIRECTIONS}), pair({d: rows[d]['dev_probe'] for d in common.DIRECTIONS})),
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none trained; the frozen tables of the six cells by their hashes in fit.json %s; the raw '
                               'tables stay on the V100 under %s and are not in the repository'
                               % (fit['sha256'][:12], index['raw_dir']),
        'actual_generation': 'none',
        'positive_findings': [cell(v.split(' ')[0], v.split(' ')[1]) for v in verified] + [
            'the grid point of each cell was frozen on the cal rows and committed (%s) before any dev_probe row was read; '
            'the reading rebuilt the frozen tables from the fit rows and matched their hashes'
            % fit['code_commit'][:8],
            'the coverage is counted over the source units of every dev_probe row, not over the rows with a match: '
            '%s percent' % ', '.join('%.1f %s' % (100 * cells[d][k]['source_coverage'], v) for v in verified
                                    for d, k in [v.split(' ')])],
        'negative_findings': [
            'my-zh grapheme closed on cal: 2 entries, %.2f percent of the source units, %d rows with a match'
            % (100 * cells['my-zh']['grapheme']['source_coverage'], cells['my-zh']['grapheme']['sentences_with_candidates'])]
            + conflict + [
            'keys with a second supported sense hit lower than single-sense keys in %d of the %d cells with such keys on '
            'the pairs of B3: this reading does not show that a collision marks the unreliable match, so refusing every '
            'collision would not be a rejection of the wrong matches' % (lower, with_collisions),
            'coverage.json lists the verified cells under open_directions (the first probe wrote them there); the receipt '
            'derives the directions from the cells and the reading was not repeated'],
        'root_cause': 'not a failure; the first probe wrote the names of the cells where the receipt wants the directions',
        'remaining_uncertainty': '; '.join(receipt['not_proven'] + receipt['deviations_from_r8']),
        'resource_usage': 'CPU on the V100: the fit phase about 20 seconds, the reading about 10 seconds; no GPU, no lease; '
                          'raw keys and phrases stay on the V100',
        'reuse_value': 'scripts/r39_specialization/e01_memory/e01_coverage.py builds an index from the pairs of D03 with the '
                       'reading of R8 N01 unchanged, freezes one grid point a cell on cal, and reads dev_probe once against '
                       'the committed tables',
        'next_action': 'both directions are open to a trainable memory (E02); the pairs of B3 give E02 its reading of '
                       'conflicts, and the fit corpus of 1761 and 1783 pairs is what a larger table would be sized from',
        'scope': receipt['scope'],
    }


def k01(receipt, attempts):
    return k01_resume(receipt, attempts) if 'per_direction' in receipt else k01_first_round(receipt, attempts)


def k01_first_round(receipt, attempts):
    teachers, sources = receipt['teachers'], receipt['fit_sources']
    historical = teachers['historical_four_teacher']
    return {
        'experiment_id': 'r39-r1-k01-teachers-20261220',
        'hypothesis': common.node('K01')['work'],
        'historical_basis': BASIS + '; docs/research/r39-data/inventory.json %s, its distillation section'
                            % historical['inventory']['sha256'][:12],
        'code_commit': receipt['code_commit'],
        'model_identity': 'K128: GGUF %s (%d bytes); the dense 7B: the runtime P01 qualified; nothing was run'
                          % (teachers['k128']['gguf_sha256'][:12], teachers['k128']['bytes']),
        'data_identity': 'the inventory only: %d train and %d dev candidates over %d and %d train source rows '
                         '(zh-my and my-zh); no candidate text and no source sentence was opened'
                         % (historical['candidates']['train'], historical['candidates']['dev'],
                            historical['source_rows']['train']['zh-my'], historical['source_rows']['train']['my-zh']),
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none', 'actual_generation': 'none',
        'positive_findings': [
            'the teachers are identified from the records: the four-teacher acceptance of Wave01 (folder %s), the '
            'original K128, the dense 7B' % historical['folder'],
            'the speeds are known: K128 %.1f seconds a row over 192 rows, the 7B %.2f seconds a row over 192 rows'
            % (teachers['k128']['speed']['seconds_a_row'], teachers['dense_7b']['speed']['seconds_a_row'])],
        'negative_findings': [
            'the historical candidates are %s: %s' % (historical['status'], historical['verdict']),
            'the hold R00 bound: %s' % historical['hold'],
            'no teacher set was generated: about %.1f hours with the 7B or %.1f hours with K128 for the %d fit sources'
            % (teachers['dense_7b']['hours_for_the_fit_sources'], teachers['k128']['hours_for_the_fit_sources'], sources['rows']),
            'the filtering with the reference facts and the unified score, and the same-source control, were not built'],
        'root_cause': receipt['missing_condition'],
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': 'CPU only; no GPU, no lease',
        'reuse_value': 'scripts/r39_specialization/k01_teacher/k01_node.py reads the teacher candidates, the holds and '
                       'the speeds from what the repository records, without opening a candidate',
        'next_action': receipt['resume_point'],
        'scope': receipt['scope'],
    }


def k01_resume(receipt, attempts):
    """K01 of the resume: the teacher set the readers bound, read from the receipt k01_resume.py wrote."""
    per, sets = receipt['per_direction'], receipt['sets']
    teacher = receipt['teacher']
    return {
        'experiment_id': 'r39-r1-k01-teacher-set-20261221',
        'hypothesis': receipt['work'],
        'historical_basis': BASIS + '; the resume of Issue #152 (correction receipt #152/7893405830): the original 7B '
                            'as the teacher and its candidates filtered by reading; the receipt of the first round is '
                            'kept as results/K01/receipt.json (%s, %s)' % (receipt['historical']['receipt.json'],
                                                                          receipt['historical']['sha256'][:12]),
        'code_commit': receipt['code_commit'],
        'model_identity': '%s under %s (%s), revision %s, weights %s; the failed adapter of F02 was not a teacher'
                          % (teacher['model'], teacher['runtime_arm'], teacher['meaning'], teacher['revision'],
                             ', '.join('%s %s' % (n, d[:12]) for n, d in sorted(teacher['weights'].items()))),
        'data_identity': 'the teacher_source manifest of the reviewed waves %s; %d accepted candidates over %d sets, %s'
                         % (receipt['source_sentences']['review_manifest']['sha256'][:12],
                            receipt['usable_training_set']['rows'], len(sets),
                            ' and '.join('%s %d' % (d, n) for d, n in receipt['usable_training_set']['by_direction'].items())),
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none', 'actual_generation': '%s; %d candidates over %d plans' % (
            teacher['generation'], sum(item['units'] for item in sets), len(sets)),
        'positive_findings': [
            '%s: %d accepted of %d candidates (%.3f), the reference at %s, %s, mean chrF++ against the reference %.1f'
            % (d, per[d]['accepted'], per[d]['candidates'], per[d]['acceptance_rate'], per[d]['reference']['rate'],
               per[d]['standing'], per[d]['mean_chrfpp_against_reference']) for d in common.DIRECTIONS] + [
            'both directions hold a usable set: K01 passes and the distillation line opens',
            'the readers stood the teacher against the reference on %d verdicts: %s' % (
                sum(receipt['readers_standing'].values()),
                ', '.join('%s %d' % (k, v) for k, v in sorted(receipt['readers_standing'].items()))),
            'every rejection keeps its reason: %s' % '; '.join(
                '%s %s' % (d, ', '.join('%s %d' % (k, v) for k, v in sorted(per[d]['rejection_reasons'].items())))
                for d in common.DIRECTIONS)],
        'negative_findings': [
            'the teacher is the weaker translation in both directions by acceptance rate: %s' % '; '.join(
                '%s %.3f against %.3f' % (d, per[d]['acceptance_rate'], per[d]['reference']['rate']) for d in common.DIRECTIONS),
            'the acceptance rate of a wave is not that of the one before: %s' % '; '.join(
                'set %d: %s' % (n + 1, ', '.join('%s %.3f' % (d, item['by_direction'][d]['acceptance_rate'])
                                                  for d in common.DIRECTIONS))
                for n, item in enumerate(sets))] + list(receipt['failures_and_resume_points'][:1]),
        'root_cause': 'not a failure of the node: K01 passes on the sets the readers bound; the standing of the teacher '
                      'against the reference is read from the acceptance rates and named as it comes',
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': '%s; lease batches %s' % (
            receipt['resources']['throughput'],
            ', '.join('%s (%d minutes at most)' % (b['batch'], b['max_minutes']) for b in receipt['resources']['lease_batches'])),
        'reuse_value': 'scripts/r39_specialization/k01_teacher/k01_review.py (the rule, the sheets, the binding of a set), '
                       'rerun.py K01 (generation that resumes candidate by candidate under the lease), '
                       'k01_resume.py (the receipt of the node from the sets)',
        'next_action': receipt['failures_and_resume_points'][-1],
        'scope': receipt['scope'],
    }


def l01(receipt, attempts):
    """L01 of the resume: the structure qualification, read from the receipt l01_node.py wrote."""
    checks, readings = receipt['checks'], receipt['readings']
    cost, learn = readings['cost'], readings['learn']
    window = receipt['window']['chosen']
    arms = ('direct', 'equal_compute_nonloop', 'loop')
    last = str(learn['loop']['actual_updates'])
    return {
        'experiment_id': 'r39-r1-l01-loop-structure-20261221',
        'hypothesis': receipt['work'],
        'historical_basis': BASIS + '; the resume of Issue #152 (correction receipt #152/7893405830): the Loop line '
                            'with its OFF, direct and equal-parameter equal-compute controls, registered before anything ran',
        'code_commit': receipt['run_code']['code_commit'],
        'model_identity': 'Hy-MT3-1.8B HF weights in float16 on the %s; nothing of the base moves; the trainable state '
                          'is two square matrices of %d parameters in a block' % (receipt['environment']['device'],
                                                                                cost['analytic']['trainable_parameters']),
        'data_identity': 'D03 rows %s, tokens %s; the admitted loop fit rows of the reviewed manifest %s: %d rows'
                         % (receipt['data']['inputs']['rows.jsonl'][:12], receipt['data']['inputs']['tokens-hy-mt3-1.8b.jsonl'][:12],
                            receipt['data']['inputs']['loop_review_sha256'][:12], receipt['data']['rows']),
        'actual_training_updates': sum(learn[a]['actual_updates'] for a in arms),
        'actual_training_tokens': sum(learn[a]['actual_supervised_tokens'] for a in arms),
        'checkpoint_identity': 'the states of the three trainable arms under %s, a structural reading and not a candidate'
                               % receipt['raw_evidence']['qualification'],
        'actual_generation': 'token by token against the whole prefix on %d positions over %d rows an arm; the cost reading '
                             'decoded %d tokens a row' % (readings['paths']['loop']['trained_state']['positions'],
                                                          readings['paths']['loop']['trained_state']['rows'],
                                                          cost['measured']['loop']['decode']['steps']),
        'positive_findings': [
            '%d of %d registered checks hold: %s' % (sum(checks.values()), len(checks), ', '.join(sorted(checks))),
            'the window by the registered rule: layers %s (score %.3f); the state signal beside it would take the window '
            'at layer %d and chooses nothing' % (window['layers'], window['score'], receipt['window']['by_state_signal']['start']),
            'every arm answers the base before its first update, with and without a cache (difference 0.0); the base again '
            'after the arms (difference %.1f)' % readings['cost']['base_again_after_the_arms']['max_abs'],
            'the second visit holds %d cache entries against %d of the base, its keys and values as the hand recomputes them '
            '(%.1f) and apart from the first visit; the incremental path equals the whole prefix on every position outside a near tie'
            % (readings['visits']['loop']['entries'], readings['visits']['direct']['entries'],
               readings['visits']['loop']['second'][0]['keys_against_the_hand']),
            'the state learns: the loss of the first step %.3f, the mean of the last ten %.3f; the probe cross-entropy %.3f to %.3f'
            % (learn['loop']['loss_first_step'], learn['loop']['loss_mean_last_10'],
               learn['loop']['probe_cross_entropy']['0'], learn['loop']['probe_cross_entropy'][last]),
            'the cost is bounded: decode %.3f, prefill %.3f and training memory %.3f times the base and the direct adapter'
            % (cost['ratios_to_the_base']['loop']['decode'], cost['ratios_to_the_base']['loop']['prefill'],
               cost['ratios_to_the_base']['loop']['training_memory']),
            'save and reload reproduce the trained answers (difference %.1f)' % readings['reload']['loop']['max_abs']],
        'negative_findings': [
            'no translation quality was read: nothing ran on dev192 and the node makes no candidate',
            'the first plan could not run and was registered again as v2 with the reason recorded; the first file stays',
            'the tiny-model tests found two defects of the block before any GPU run: a shallow copy moved the attention index '
            'of the physical layer, and the direct arm ran its layers twice'] + list(receipt['failures_and_resume_points'][:2]),
        'root_cause': 'not a failure: the structure qualifies on the window the registered rule took; whether a second visit '
                      'there helps a translation is the question of L02',
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': '%.0f seconds on the V100 under the #27 lease for the qualification, peak %d MiB allocated; the '
                          'selection batch ran before it' % (receipt['wall_seconds'], receipt['environment']['peak_allocated_mib']),
        'reuse_value': 'scripts/r39_specialization/l01_loop/: l01_model.py installs the block (a second visit under the index '
                       'of its layer plus the number of the layers, twins that share the weights), l01_qualify.py reads the '
                       'six registered checks; L02 trains the same arms on the same window',
        'next_action': receipt['failures_and_resume_points'][-1],
        'scope': receipt['scope'],
    }


def distillation(node):
    """The record of a distillation node: K02 (k02_node.py) and the K02A to K02E of the multi-teacher increment
    (k02_multi.py), or the node the route skipped."""
    def build(receipt, attempts):
        if 'arms' not in receipt:
            return routed(node, 'a teacher set admitted for training, then the 1.8B against its reference SFT on the same '
                                'sources and updates')(receipt, attempts)
        return k02_distillation(receipt, attempts) if node == 'K02' else multi_distillation(receipt, attempts, node)
    return build


TEACHER_SLUG = {'K02A': 'gemini', 'K02B': 'k128', 'K02C': 'multi-teacher', 'K02D': 'reference-sft', 'K02E': 'hy-mt3-7b'}


def multi_distillation(receipt, attempts, node):
    """K02A to K02E of the multi-teacher increment: one teacher of it against the references of the same common sources
    under the same steps (K02D: the reference arm alone, the control the other nodes share), read from the receipt."""
    arms, status, teacher = receipt['arms'], receipt['status'], receipt['teacher']
    distill, reference = arms.get('distill'), arms.get('reference')
    comparison = receipt['comparison'] or {}
    against, weak = comparison.get('distill_against_reference', {}), comparison.get('not_weaker')
    trained = [c['training'] for c in arms.values()]
    failed = {arm: [step for step, passed in c['gate']['mechanical'].items() if passed is False] for arm, c in arms.items()}
    changed = receipt['code_against_the_plan']['changed']
    control = receipt['control']
    interim = receipt.get('interim_without_gemini')
    difference = '; '.join('%s %+.3f over %d rows' % (d, v['chrfpp_sentence_mean']['difference'], v['rows'])
                           for d, v in sorted(against.items()))

    def classes(c):
        sets = c['semantic']['sets']
        if not sets:
            return 'not read'
        return '; '.join('%s rows: %s' % (name, ', '.join(
            '%s correct %d against %d, new major %d, net repairs %+d' % (
                d, v['candidate']['correct'], v['base']['correct'], v['new_major'], v['net_repairs'])
            for d, v in table.items())) for name, table in sets.items() if name in ('screen', 'all'))

    what = TEACHER_SLUG[node]
    if distill is None:
        if status == 'PASS':
            cause = ('not a failure: the reference arm over the common sources passed the frozen gate; it is the '
                     'same-source control of the teacher nodes and the candidate of K02D, no qualification')
            action = ('K02A, K02B, K02C and K02E read their distillation arm against this run, trained on the same steps')
        elif status == 'BLOCKED':
            cause = 'blocked: a gate reading or the classes of the reference arm are missing, and the node decides nothing'
            action = ('the classes of the reference arm are read on its pairs by two readers and adjudicated (f01_read.py '
                      'bind); k02_multi.py then decides the node')
        else:
            cause = 'the reference arm failed the mechanical step of the frozen gate (%s)' % ', '.join(failed['reference'])
            action = ('the same-source SFT over the common sources is closed under this recipe; the teacher nodes still '
                      'read their arms against the run, which stays their control')
    elif status == 'PASS':
        cause = ('not a failure: the arm trained on the sequences of %s passed the frozen gate and was not weaker than '
                 'the same-source reference control on dev192, which is development and no qualification' % teacher['model'])
        action = ('X01 selects among the candidates by receipt; L02B reads the Loop on the data of the best teacher; '
                  'nothing is adopted here')
    elif status == 'BLOCKED':
        cause = 'blocked: a gate reading or the classes of an arm are missing, and the node decides nothing'
        action = ('the classes of the distillation arm, and of the reference control where they are not read, are read '
                  'on their pairs by two readers and adjudicated (f01_read.py bind); k02_multi.py then decides the node')
    elif failed['distill']:
        cause = 'the distillation arm failed the mechanical step of the frozen gate (%s)' % ', '.join(failed['distill'])
        action = ('the distillation of %s on the 1.8B is closed for this recipe%s; the other teachers are read on the '
                  'same sources and steps' % (teacher['model'], ' over these common sources' if interim else ''))
    elif distill['status'] != 'PASS':
        cause = 'the distillation arm passed the mechanical step and failed the classes of the frozen gate on the %s rows' % (
            'SCREEN-64' if not distill['screen_passed'] else 'dev192')
        action = ('the distillation of %s on the 1.8B is closed for this recipe; the other teachers are read on the '
                  'same sources and steps' % teacher['model'])
    else:
        turned = weak['rows_turned_major_against_the_base']
        cause = 'the distillation arm passed the frozen gate but was weaker than the same-source control: %s' % (
            'its sentence-mean chrF++ is lower in a direction' if not weak['chrfpp_not_lower_in_each_direction'] else
            'it turned more rows major against the base (%s against %s)' % (turned['distill'], turned['reference']))
        action = ('a higher chrF++ or fewer major errors than the same-source control is not shown by the sequences of '
                  '%s; the distillation of this teacher is closed for this recipe' % teacher['model'])
    per_direction = teacher.get('per_direction') or {}
    readings = ('; '.join('%s %d of %d candidates accepted (%.3f) over the pack, %d common' % (
        d, v.get('accepted', 0), v.get('candidates', 0), v.get('acceptance_rate') or 0, v.get('common', 0))
        for d, v in per_direction.items())) if per_direction else 'not a teacher'
    # a supplementary receipt (a second plan of the node, read beside the first) gets the name of its plan in its id
    beside = '' if receipt.get('primary') is not False else '-' + receipt['plan']['file'].replace('plan-', '').replace('.json', '')
    return {
        'experiment_id': 'r39-r1-%s-%s-distillation-%s%s' % (node.lower(), what, receipt['recorded_at'][:10].replace('-', ''), beside),
        'hypothesis': common.node(node)['work'],
        'historical_basis': BASIS + '; the multi-teacher increment of the continuation of Issue #152 (task-dag-delta-'
                            'multi-teacher.json): the K01E selection %s (%s) over %d common sources, the teachers %s%s'
                            % (receipt['common']['file'], receipt['common']['sha256'][:12], receipt['common']['common_rows'],
                               ', '.join(receipt['common']['teachers_compared']), '; interim, without Gemini' if interim else ''),
        'code_commit': receipt['code_commit'],
        'model_identity': 'Hy-MT3-1.8B HF weights in float16 with LoRA (r %s, alpha %s) on the attention projections '
                          'of every layer, %s trainable parameters an arm; the teacher: %s%s'
                          % (receipt['plan']['recipe']['lora']['r'], receipt['plan']['recipe']['lora']['lora_alpha'],
                             trained[0]['trainable_parameters'], teacher['model'],
                             ' (%s)' % '; '.join('%s %s' % (t['node'], t['file']) for t in [teacher['admitted_by']] if 'admitted_by' in teacher)
                             if 'admitted_by' in teacher else ''),
        'data_identity': '%d rows an arm over the common sources of the K01E selection, the same steps in every arm and '
                         'in every node over these sources (sha256 %s); supervised tokens %s; the cal cross-entropy '
                         'against the references, a diagnosis only: %s'
                         % (trained[0]['data']['rows_trained_on'], receipt['plan']['steps']['sha256_by_arm']['reference'][:12],
                            '; '.join('%s %s' % (arm, ' '.join('%s %d' % (d, n) for d, n in sorted(v.items())))
                                      for arm, v in receipt['supervised_tokens'].items()),
                            '; '.join('%s %.3f to %.3f' % (arm, c['training']['cal_readings'][0]['selection_reading'],
                                                          c['training']['cal_readings'][-1]['selection_reading'])
                                      for arm, c in arms.items())),
        'actual_training_updates': sum(t['actual_training_updates'] for t in trained),
        'actual_training_tokens': sum(t['actual_training_tokens'] for t in trained),
        'checkpoint_identity': 'the LoRA adapters of each arm at the last step, no checkpoint selected: %s' % '; '.join(
            '%s %s' % (arm, ', '.join('%s %s' % (n, d[:12]) for n, d in sorted(c['candidate_run']['adapter']['files'].items())
                                      if n.startswith('adapter_'))) for arm, c in arms.items()),
        'actual_generation': 'dev192 beside the base of P01, %s wall seconds a run (%d MiB peak allocated at most)%s' % (
            ' and '.join('%.0f' % c['candidate_run']['speed']['wall_seconds'] for c in arms.values()),
            max(c['candidate_run']['speed']['peak_allocated_mib'] for c in arms.values()),
            '; the texts of the two arms differ on %s rows' % ' and '.join('%d %s' % (v['rows_with_another_text'], d)
                                                                          for d, v in sorted(against.items())) if against else ''),
        'positive_findings': [
            'the teacher: %s; %s' % (teacher['model'], readings),
        ] + ([
            'the distillation arm against the reference control, sentence-mean chrF++ by direction: %s' % difference,
            'under the frozen gate: distillation %s, reference %s' % (distill['status'], reference['status']),
            'the classes on the marked pairs: distillation %s; reference %s' % (classes(distill), classes(reference)),
            'the rule against the control: chrF++ not lower in each direction %s; rows turned major against the base %s'
            % (weak['chrfpp_not_lower_in_each_direction'], weak['rows_turned_major_against_the_base']),
        ] if distill else [
            'the reference arm under the frozen gate: %s; the classes on the marked pairs: %s' % (reference['status'], classes(reference)),
        ]) + [
            'the state learns in each arm: the loss of the first step %s, the mean of the last ten %s, over %s steps'
            % (', '.join('%.3f' % t['training_quality']['loss_first_step'] for t in trained),
               ', '.join('%.3f' % t['training_quality']['loss_mean_last_10'] for t in trained),
               ', '.join('%d' % t['actual_training_updates'] for t in trained)),
            'with the trained state off the base answers token for token, and the saved adapters reproduce the trained '
            'answers: %s' % '; '.join('%s %s' % (arm, all(c['training']['checks'].values())) for arm, c in arms.items()),
            'the control: %s, %s' % ('the reference arm trained by %s over the same steps' % control['trained_by'],
                                     'shared by the other nodes' if control['shared_from_another_node'] or node == 'K02D'
                                     else 'trained in this node'),
        ],
        'negative_findings': [
            'the standing of a teacher is read from acceptance rates and two readers over the pack, never from its size',
            'the arms that failed the mechanical step of the frozen gate: %s' % (
                ', '.join('%s (%s)' % (arm, ', '.join(steps)) for arm, steps in failed.items() if steps) or 'none'),
            'the classes were read on %s' % (', '.join(arm for arm, c in arms.items() if c['semantic']['read']) or 'no arm'),
        ] + (['the selection is interim without Gemini: nothing here says the comparison would hold with it'] if interim else [])           + (['the code changed against the plan in %s' % ', '.join(changed)] if changed else [])           + list(receipt['failures_and_resume_points'][:2]),
        'root_cause': cause,
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': '%d steps and %d supervised tokens over %d arm(s) in %.0f training seconds; %d run(s) on dev192; '
                          'lease batches %s' % (
                              sum(t['actual_training_updates'] for t in trained), sum(t['actual_training_tokens'] for t in trained),
                              len(trained), sum(t['wall_seconds'] for t in trained), len(arms),
                              ', '.join('%s (%d minutes at most)' % (b['batch'], b['max_minutes'])
                                        for b in receipt['resources']['lease_batches']) or 'none'),
        'reuse_value': 'scripts/r39_specialization/k02_distill/k02_multi.py: plan, train and node for the K02A to K02E over '
                       'the common sources of K01E, the steps drawn over the reference rows so that the control of K02D is '
                       'one training every teacher arm faces',
        'next_action': action,
        'scope': receipt['scope'],
    }


k02 = distillation('K02')


def k02_distillation(receipt, attempts):
    """K02 of the resume: sequence distillation against the references of the same rows, read from the receipt."""
    distill, reference = receipt['arms']['distill'], receipt['arms']['reference']
    against, weak = receipt['comparison']['distill_against_reference'], receipt['comparison']['not_weaker']
    teacher, status = receipt['teacher'], receipt['status']
    trained = [c['training'] for c in receipt['arms'].values()]
    failed = {arm: [step for step, passed in c['gate']['mechanical'].items() if passed is False]
              for arm, c in receipt['arms'].items()}
    changed = receipt['code_against_the_plan']['changed']
    difference = '; '.join('%s %+.3f over %d rows' % (d, v['chrfpp_sentence_mean']['difference'], v['rows'])
                           for d, v in sorted(against.items()))

    def classes(c):
        sets = c['semantic']['sets']
        if not sets:
            return 'not read'
        return '; '.join('%s rows: %s' % (name, ', '.join(
            '%s correct %d against %d, new major %d, net repairs %+d' % (
                d, v['candidate']['correct'], v['base']['correct'], v['new_major'], v['net_repairs'])
            for d, v in table.items())) for name, table in sets.items() if name in ('screen', 'all'))

    if status == 'PASS':
        cause = ('not a failure: the arm trained on the accepted teacher sequences passed the frozen gate and was not '
                 'weaker than its same-source control on dev192, which is development and no qualification')
        action = ('X01 selects among the candidates by receipt; the matched distillation pair of L02 is read on the '
                  'loop rows beside it')
    elif status == 'BLOCKED':
        cause = 'blocked: a gate reading or the classes of an arm are missing, and the node decides nothing'
        action = ('the classes of both arms are read on their pairs by two readers and adjudicated (f01_read.py bind); '
                  'k02_node.py then decides the node')
    elif failed['distill']:
        cause = 'the distillation arm failed the mechanical step of the frozen gate (%s)' % ', '.join(failed['distill'])
        action = ('the sequence distillation of the candidates of the 7B on the 1.8B is closed for this teacher: the '
                  'teacher is the weaker translation by acceptance rate (K01); L02 reads the Loop with its controls; '
                  'a stronger teacher or another hypothesis is a new registration')
    elif distill['status'] != 'PASS':
        cause = 'the distillation arm passed the mechanical step and failed the classes of the frozen gate on the %s rows' % (
            'SCREEN-64' if not distill['screen_passed'] else 'dev192')
        action = ('the sequence distillation of the candidates of the 7B on the 1.8B is closed for this teacher under '
                  'this recipe; L02 reads the Loop with its controls; a stronger teacher is a new registration')
    else:
        turned = weak['rows_turned_major_against_the_base']
        cause = 'the distillation arm passed the frozen gate but was weaker than its same-source control: %s' % (
            'its sentence-mean chrF++ is lower in a direction' if not weak['chrfpp_not_lower_in_each_direction'] else
            'it turned more rows major against the base (%s against %s)' % (turned['distill'], turned['reference']))
        action = ('a higher chrF++ or fewer major errors than the same-source control is not shown by the teacher '
                  'sequences; the distillation of this teacher is closed for this recipe and L02 reads the Loop')
    return {
        'experiment_id': 'r39-r1-k02-sequence-distillation-20261221',
        'hypothesis': common.node('K02')['work'],
        'historical_basis': BASIS + '; the resume of Issue #152 (correction receipt #152/7893405830): the original 7B '
                            'as the teacher and its candidates filtered by reading (K01 receipt %s, %s); the first '
                            'round skipped the node by route and its receipt is kept as results/K02/receipt.json'
                            % (teacher['k01_receipt']['file'], teacher['k01_receipt']['sha256'][:12]),
        'code_commit': receipt['code_commit'],
        'model_identity': 'Hy-MT3-1.8B HF weights in float16 with LoRA (r %d, alpha %d) on the attention projections '
                          'of every layer, %d trainable parameters an arm; the teacher: %s'
                          % (distill['training']['recipe']['lora']['r'], distill['training']['recipe']['lora']['lora_alpha'],
                             distill['training']['trainable_parameters'], teacher['meaning']),
        'data_identity': 'the accepted teacher candidates of K01 over %d sets (%s) and the references of the same '
                         'rows, %d rows an arm; the steps are %s in both arms; the cal cross-entropy against the '
                         'references, a diagnosis only: distillation %.3f to %.3f, reference %.3f to %.3f'
                         % (len(teacher['sets']),
                            ' and '.join('%s %d of %d accepted (%.3f), the teacher %s' % (
                                d, v['accepted'], v['candidates'], v['acceptance_rate'], v['standing'])
                                for d, v in teacher['per_direction'].items()),
                            distill['training']['data']['rows_trained_on'],
                            'the same' if receipt['same_steps_in_both_arms'] else 'not the same',
                            trained[0]['cal_readings'][0]['selection_reading'], trained[0]['cal_readings'][-1]['selection_reading'],
                            trained[1]['cal_readings'][0]['selection_reading'], trained[1]['cal_readings'][-1]['selection_reading']),
        'actual_training_updates': sum(t['actual_training_updates'] for t in trained),
        'actual_training_tokens': sum(t['actual_training_tokens'] for t in trained),
        'checkpoint_identity': 'the LoRA adapters of both arms at the last step, no checkpoint selected: %s' % '; '.join(
            '%s %s' % (arm, ', '.join('%s %s' % (n, d[:12]) for n, d in sorted(c['candidate_run']['adapter']['files'].items())
                                      if n.startswith('adapter_'))) for arm, c in receipt['arms'].items()),
        'actual_generation': 'dev192 beside the base of P01, %s wall seconds a run (%d MiB peak allocated at most); the '
                             'texts of the two arms differ on %s rows' % (
                                 ' and '.join('%.0f' % c['candidate_run']['speed']['wall_seconds'] for c in receipt['arms'].values()),
                                 max(c['candidate_run']['speed']['peak_allocated_mib'] for c in receipt['arms'].values()),
                                 ' and '.join('%d %s' % (v['rows_with_another_text'], d) for d, v in sorted(against.items()))),
        'positive_findings': [
            'the distillation arm against the reference control, sentence-mean chrF++ by direction: %s' % difference,
            'under the frozen gate: distillation %s, reference %s' % (distill['status'], reference['status']),
            'the classes on the marked pairs: distillation %s; reference %s' % (classes(distill), classes(reference)),
            'the rule against the control: chrF++ not lower in each direction %s; rows turned major against the base %s'
            % (weak['chrfpp_not_lower_in_each_direction'], weak['rows_turned_major_against_the_base']),
            'the state learns in both arms: the loss of the first step %.3f and %.3f, the mean of the last ten %.3f and '
            '%.3f over %d and %d steps' % (
                trained[0]['training_quality']['loss_first_step'], trained[1]['training_quality']['loss_first_step'],
                trained[0]['training_quality']['loss_mean_last_10'], trained[1]['training_quality']['loss_mean_last_10'],
                trained[0]['actual_training_updates'], trained[1]['actual_training_updates']),
            'with the trained state off the base answers token for token, and the saved adapters reproduce the trained '
            'answers: %s' % '; '.join('%s %s' % (arm, all(c['training']['checks'].values()))
                                      for arm, c in receipt['arms'].items()),
        ],
        'negative_findings': [
            'the teacher is the weaker translation in both directions by acceptance rate (the standing of K01); what '
            'the distillation arm learns from it is read here against the references, not assumed',
            'the arms that failed the mechanical step of the frozen gate: %s' % (
                ', '.join('%s (%s)' % (arm, ', '.join(steps)) for arm, steps in failed.items() if steps) or 'none'),
            'the classes were read on %s' % (', '.join(arm for arm, c in receipt['arms'].items() if c['semantic']['read'])
                                             or 'no arm'),
        ] + (['the code changed against the plan in %s' % ', '.join(changed)] if changed else []) \
          + list(receipt['failures_and_resume_points'][:2]),
        'root_cause': cause,
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': '%d steps and %d supervised tokens over both arms in %.0f training seconds; two runs on dev192; '
                          'lease batches %s' % (
                              sum(t['actual_training_updates'] for t in trained), sum(t['actual_training_tokens'] for t in trained),
                              sum(t['wall_seconds'] for t in trained),
                              ', '.join('%s (%d minutes at most)' % (b['batch'], b['max_minutes'])
                                        for b in receipt['resources']['lease_batches']) or 'none'),
        'reuse_value': 'scripts/r39_specialization/k02_distill/: k02_rows.py builds the arms from the accepted rows and '
                       'tokenizes the references as D03 does, k02_plan.py registers the plan before training, '
                       'k02_train.py trains an arm (resumable, with the off and reload checks), k02_node.py reads the two '
                       'arms against each other with the families resampled; L02 reads its distillation pair the same way',
        'next_action': action,
        'scope': receipt['scope'],
    }


def k01c(receipt, attempts):
    """K01C: the K128 teacher (the original Hy-MT3-30B-A3B) translated the pack; the record reads its receipt."""
    read = receipt['readings']
    pilot, pack = read['pilot'], read['pack']
    seven = receipt['against_the_7b']

    def share(table):
        return ' and '.join('%s %d of %d accepted (%s)' % (d, v['accepted'], v['candidates'],
                                                           '%.3f' % v['acceptance_rate'] if v['acceptance_rate'] is not None else 'no rows')
                            for d, v in table.items())

    direction = {name: share(table['by_direction']) for name, table in (('pilot', pilot), ('pack', pack)) if table['rows']}
    admitted = receipt['status'] == 'PASS'
    return {
        'experiment_id': 'r39-r1-k01c-k128-teacher-%s' % receipt['recorded_at'][:10].replace('-', ''),
        'hypothesis': receipt['work'],
        'historical_basis': BASIS + '; the multi-teacher increment of the continuation of Issue #152: the pack of K01A '
                            '(manifest %s, %d rows) translated by the K128 teacher of R38 under the #27 lease'
                            % (receipt['plan']['pack_manifest_sha256'][:12], receipt['plan']['rows']),
        'code_commit': receipt['code_commit'],
        'model_identity': '%s; sha256 %s, architecture %s, quantization version %s (%s)'
                          % (receipt['teacher']['model'], receipt['teacher']['identity']['model']['sha256'],
                             receipt['teacher']['identity']['architecture'], receipt['teacher']['identity']['quantization_version'],
                             ' '.join('%s %d' % kv for kv in sorted((receipt['teacher']['identity']['tensor_types'] or {}).items()))),
        'data_identity': 'the pack of K01A (%d rows, %d pilot), the source of a row alone as the prompt; the bound set %s (%s), '
                         'two readers and the adjudication; no frozen teacher data of #95'
                         % (receipt['plan']['rows'], receipt['plan']['pilot'], Path(receipt['teacher_set']['file']).name,
                            receipt['teacher_set']['sha256'][:12]),
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none: the weights were read, not changed; this node is not the pruning of the 30B',
        'actual_generation': '%d rows for the pack over %d lease batch(es), %.0f s (%.2f s a row), %d rows failed, %s MiB of GPU '
                             'memory at the peak, startup %s s' % (
                                 read['time']['rows'], read['resumability']['batches'], read['time']['seconds'], read['time']['seconds_a_row'],
                                 read['resumability']['rows_failed'], read['vram']['gpu_memory_peak_mib'],
                                 ' and '.join('%.1f' % s for s in read['time']['startup_seconds'])),
        'positive_findings': [
            'the identity of the teacher verified: the model, the server binary and the protocol at the hashes R38 pinned; %s'
            % receipt['teacher']['identity']['gpu'],
            'the pilot (64 a direction): %s' % direction.get('pilot', 'no rows'),
            'the pack: %s' % direction.get('pack', 'no rows'),
            'the standing against the reference, pack: %s' % '; '.join('%s %s' % (d, v) for d, v in pack['standing_against_the_reference'].items()),
            'the control teacher (Hy-MT3-7B) on the rows both translated (%d): %s%s' % (
                seven.get('rows_both_translated', 0),
                share(seven.get('hy-mt3-7b', {})) if seven.get('read') else 'not read',
                '; both accepted on %d' % seven['both_accepted'] if seven.get('read') else ''),
        ],
        'negative_findings': [
            'cut at the budget, pack: %s' % '; '.join('%s %d (%d of them accepted)' % (d, v['candidates_cut_at_the_budget'], v['accepted_among_them'])
                                                      for d, v in pack['unfinished'].items()),
            'the failed checks among the rejected candidates, pack: %s' % '; '.join(
                '%s %s' % (d, v['by_failed_check_among_the_rejected']) for d, v in pack['severe_errors'].items()),
            'the difference of the directions, acceptance zh-my less my-zh: %s' % read['direction_difference']['acceptance_zh-my_less_my-zh'],
            '%d disputes left, %d undecided' % (len(receipt['disputes_left']), receipt['undecided']),
        ] + list(receipt['failures_and_resume_points'][:3]),
        'root_cause': ('not a failure: %d candidates accepted and admitted for the selection of K01E; the teacher is qualified '
                       'by what the readers accepted, not by its size' % receipt['accepted']) if admitted else (
            'blocked: the set holds disputes or undecided rows' if receipt['status'] == 'BLOCKED' else
            'no candidate was accepted: the K128 teacher is not a teacher for this data'),
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': 'GPU under the #27 lease: %d rows in %.0f s, %s MiB at the peak; lease batches %s' % (
            read['time']['rows'], read['time']['seconds'], read['vram']['gpu_memory_peak_mib'],
            ', '.join('%s (%d minutes at most)' % (b['batch'], b['max_minutes']) for b in receipt['resources']['lease_batches']) or 'none'),
        'reuse_value': 'scripts/r39_specialization/k01_teacher/: k01c_identity.py verifies the pins of a GGUF teacher, '
                       'k01c_generate.py translates a pack under a lease (resumable, a receipt a batch), k01_review.py binds '
                       'the reading, k01c_node.py reads the seven readings of the pilot',
        'next_action': ('K01E compares this set with the others over the common sources; K02B trains the 1.8B on what it keeps'
                        if admitted else 'read the disputes with an adjudication, then bind again'),
        'scope': receipt['scope'],
    }


def share(table):
    """'zh-my 12 of 20 accepted (0.600)' for every direction of a table of the nodes K01B and K01C."""
    return ' and '.join('%s %d of %d accepted (%s)' % (d, v['accepted'], v['candidates'],
                                                        '%.3f' % v['acceptance_rate'] if v['acceptance_rate'] is not None else 'no rows')
                        for d, v in table.items())


def teacher_node(node, slug, model, extra):
    """The record of a teacher node whose candidates came from outside (K01B: Gemini) or from a generation (K01C):
    what the readers accepted and why they rejected, read from the receipt of the node."""
    def build(receipt, attempts):
        read = receipt['readings']
        pack = read['pack']
        admitted = receipt['status'] == 'PASS'
        return {
            'experiment_id': 'r39-r1-%s-%s-%s' % (node.lower(), slug, receipt['recorded_at'][:10].replace('-', '')),
            'hypothesis': receipt['work'],
            'historical_basis': BASIS + '; the multi-teacher increment of the continuation of Issue #152: the pack of K01A '
                                '(manifest %s, %d rows) %s' % (receipt['plan']['pack_manifest_sha256'][:12], receipt['plan']['rows'], extra['basis']),
            'code_commit': receipt['code_commit'],
            'model_identity': model,
            'data_identity': 'the pack of K01A (%d rows, %d pilot), the source of a row alone as the prompt; the bound set %s (%s), '
                             'two readers and the adjudication; no frozen teacher data of #95'
                             % (receipt['plan']['rows'], receipt['plan']['pilot'], Path(receipt['teacher_set']['file']).name,
                                receipt['teacher_set']['sha256'][:12]),
            'actual_training_updates': 0, 'actual_training_tokens': 0,
            'checkpoint_identity': 'none: no weight of a teacher was changed',
            'actual_generation': extra['generation'](receipt, read),
            'positive_findings': extra['findings'](receipt, read) + [
                'the standing against the reference, pack: %s' % '; '.join('%s %s' % (d, v) for d, v in pack['standing_against_the_reference'].items()),
            ],
            'negative_findings': [
                'the failed checks among the rejected candidates, pack: %s' % '; '.join('%s %s' % (d, v['by_failed_check_among_the_rejected'])
                                                                                      for d, v in pack['severe_errors'].items()),
                'the difference of the directions, acceptance zh-my less my-zh: %s' % read['direction_difference']['acceptance_zh-my_less_my-zh'],
                '%d disputes left, %d undecided' % (len(receipt['disputes_left']), receipt['undecided']),
            ] + extra['negatives'](receipt) + list(receipt['failures_and_resume_points'][:3]),
            'root_cause': ('not a failure: %d candidates accepted and admitted for the comparison of K01E; a teacher is qualified by '
                           'what the readers accepted, not by its size or its name' % receipt['accepted']) if admitted else (
                'blocked: the set holds disputes or undecided rows' if receipt['status'] == 'BLOCKED' else
                'no candidate was accepted: not a teacher for this data'),
            'remaining_uncertainty': '; '.join(receipt['not_proven']),
            'resource_usage': extra['resources'](receipt),
            'reuse_value': extra['reuse'],
            'next_action': ('K01E compares this set with the others over the common sources; a K02 arm trains the 1.8B on what it keeps'
                            if admitted else 'read the disputes with an adjudication, then bind again'),
            'scope': receipt['scope'],
        }
    return build


def k01b(receipt, attempts):
    delivery = receipt['delivery']
    return teacher_node('K01B', 'gemini', 'Gemini at its provider (the Owner arranged the wave): the candidates name %s'
                        % ', '.join('%s (%d)' % kv for kv in receipt['teacher']['models_the_candidates_name'].items()), {
        'basis': 'translated by Gemini from the delivery on the Drive, imported incrementally; nothing ran on the GPU',
        'generation': lambda receipt, read: '%d rows imported over %d import runs (%d records the same again, %d conflicts); %d same-source '
                                           'shards, %d shards of other tracks listed and hashed only, %d shards with issues'
                                           % (delivery['imported'], delivery['imports'], delivery['skipped_same'], delivery['conflicts'],
                                              delivery['same_source_shards'], delivery['other_tracks_listed'], delivery['shards_with_issues']),
        'findings': lambda receipt, read: ['the pack: %s' % share(read['pack']['by_direction']),
                                           'the pilot (64 a direction): %s' % share(read['pilot']['by_direction'])],
        'negatives': lambda receipt: ['the self-check of the teacher against the decision of the readers: %s' % receipt['self_claims']['rows']],
        'resources': lambda receipt: 'CPU only: no GPU, no lease, no paid API; the teacher ran at its provider',
        'reuse': 'scripts/r39_specialization/k01_teacher/: k01b_import.py verifies and imports a delivery incrementally with a ledger, '
                 'k01_review.py binds the reading, k01b_node.py reads the receipt',
    })(receipt, attempts)


def k01e(receipt, attempts):
    """K01E: the teachers compared over their common sources and the selection the registered rule makes."""
    read = receipt['readings']
    interim = receipt.get('interim_without_gemini')
    compared = ', '.join(receipt['teachers_compared'])
    lines = ['%s: %s; standing %s; kept out of the selection in %s' % (
        name, share(read['teachers'][name]), {d: v['standing'] for d, v in read['teachers'][name].items()},
        ', '.join(read['kept_out_of_the_selection'][name]) or 'no direction') for name in sorted(read['teachers'])]
    bias = read['selection_bias']
    return {
        'experiment_id': 'r39-r1-k01e-teacher-selection-%s' % receipt['recorded_at'][:10].replace('-', ''),
        'hypothesis': receipt['work'],
        'historical_basis': BASIS + '; the multi-teacher increment of the continuation of Issue #152: the rule %s (%s) registered before '
                            'any Gemini or 30B candidate was read' % (receipt['rule']['file'], receipt['rule']['sha256'][:12]),
        'code_commit': receipt['code_commit'],
        'model_identity': 'the teachers compared: %s%s' % (compared, '; the K128 (Hy-MT3-30B-A3B) and Gemini beside the 7B' if not interim
                                                          else '; interim, without Gemini'),
        'data_identity': 'the pack of K01A (%d rows), the common sources with a qualified candidate of every teacher compared: %d rows '
                         '(coverage %.3f; %s); the selection %s (%s)'
                         % (read['pack_rows'], read['common_rows'], read['coverage_of_the_pack'],
                            ' and '.join('%s %s' % (k, v) for k, v in bias['label'].items()), receipt['selection']['file'],
                            receipt['selection']['sha256'][:12]),
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none: a selection over texts, no weight changed',
        'actual_generation': 'none: the candidates are those of K01B, K01C and K01D; two readers and the adjudication each',
        'positive_findings': [
            'over the common sources: %s' % '; '.join(lines),
            'the best teacher by direction: %s' % receipt['best_teacher'],
            'the selection by teacher: %s' % ', '.join('%s %d' % kv for kv in sorted(read['selected_by_teacher'].items())),
            'the reference acceptance over the reviewed units: %s' % receipt['readings'].get('reference_acceptance'),
            'the supervised tokens of the qualified candidates over the common sources: %s' % ', '.join(
                '%s %d' % (name, v['common']) for name, v in receipt['supervised_tokens'].items()),
        ],
        'negative_findings': [
            'the common sources are %.1f%% of the pack: the coverage and the bias are reported, not repaired' % (100 * read['coverage_of_the_pack']),
            'the source-length quartiles, pack %s against common %s' % (bias['source_length_quartiles']['pack'], bias['source_length_quartiles']['common']),
        ] + (['interim without Gemini: this selection stands until the delivery of Gemini is read, and trains nothing of K02A'] if interim else []),
        'root_cause': ('not a failure: the rule selected row by row among the teachers compared; the reference stays the choice of a row '
                       'unless a candidate stands teacher_better with both readers') if read['common_rows'] else 'no common sources',
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': 'CPU only: the tokenizer of the 1.8B counted the supervised tokens; no GPU, no lease',
        'reuse_value': 'scripts/r39_specialization/k01_teacher/k01e_rule.py registers a selection rule before any reading; k01e_node.py '
                       'reads every bound set, compares the teachers on their common sources and writes the selection with its reason a row',
        'next_action': ('K02D trains the references of the common sources; K02A, K02B and K02E train their teacher on the same rows and steps; '
                        'K02C trains the selection; L02B reads the Loop on the data of the best teacher' if read['common_rows'] else
                        'no training over these teachers: the pack or the teachers change, never the rule'),
        'scope': receipt['scope'],
    }


def loop_training(node):
    """The record of a Loop training node: L02 (the CE-only arms and the control-teacher arms) and L02B of the
    multi-teacher increment (the Loop on the data of the best teacher), or the node the route skipped."""
    def build(receipt, attempts):
        if 'arms' not in receipt:
            return routed(node, 'L01 first: the structure qualification of the looped window, with its controls registered;'
                                ' for L02B also L02 and the selection of K01E')(receipt, attempts)
        return l02_training(receipt, attempts) if node == 'L02' else l02b_training(receipt, attempts)
    return build


def l02b_training(receipt, attempts):
    """L02B: the Loop on the data of the best teacher beside its equal-compute control, the plain 1.8B of the same
    rows and the CE-only Loop, read from the receipt l02_multi.py wrote."""
    arms, status, teacher = receipt['arms'], receipt['status'], receipt['teacher']
    attribution, window = receipt['attribution'], receipt['structure']['window']
    trained = {arm: c['training'] for arm, c in arms.items()}
    passed = next((a for a in receipt['attempts'] if a['passed']), None)
    failed = {arm: [step for step, ok in c['gate']['mechanical'].items() if ok is False] for arm, c in arms.items()}
    attempt = receipt['attempts'][0] if receipt['attempts'] else None
    gain, loop = attribution.get('teacher_gain'), attribution.get('ce_only_loop')
    structure_line = 'not read'
    if attempt:
        structure_line = '; '.join('%s %+.3f over %d rows' % (d, v['chrfpp_sentence_mean']['difference'], v['rows'])
                                   for d, v in sorted(attempt['distillation_against_control'].items()))
    plain = attribution.get('loop_on_the_teacher_data_against_the_plain_1_8b_on_the_same_rows')
    if status == 'PASS':
        cause = ('not a failure: the Loop on the data of %s passed the frozen gate, was not weaker than its equal-compute control '
                 'and repaired a relation error of the base; development, no qualification' % teacher['teacher_node'])
        action = 'X01 selects among the candidates by receipt; the gains are attributed as the receipt reads them'
    elif status == 'BLOCKED':
        cause = 'blocked: the classes or the kinds the rule reads are missing, and the node decides nothing'
        action = ('the classes and the kinds are read on the pairs of the arms that passed the mechanical step by two readers '
                  'and adjudicated; l02_multi.py then decides the node')
    else:
        cause = 'the Loop on the data of %s did not pass above its equal-compute control with a repaired relation error: %s' % (
            teacher['teacher_node'], '; '.join('%s %s (%s)' % (a['loop'], a['status'], (
                'failed the mechanical step (%s)' % ', '.join(failed[a['loop']]) if failed[a['loop']] else
                'weaker than its control' if a['not_weaker']['complete'] and not a['not_weaker']['holds'] else
                'not weaker, net relation repairs %+d' % a['relation_errors']['net'] if a['relation_errors'] else
                'its kinds were not read')) for a in receipt['attempts']) or 'no attempt was read')
        action = ('the Loop on the data of this teacher is closed for this recipe: the gains are attributed as the receipt '
                  'reads them, and another teacher or another window is a new registration')
    return {
        'experiment_id': 'r39-r1-l02b-loop-training-%s' % receipt['recorded_at'][:10].replace('-', ''),
        'hypothesis': common.node('L02B')['work'],
        'historical_basis': BASIS + '; the multi-teacher increment of the continuation of Issue #152: the rows and the steps '
                            'of the distillation arm of %s (%s) over the selection %s of K01E%s'
                            % (teacher['teacher_node'], teacher['teacher_plan']['file'], teacher['common']['file'],
                               '; interim, without Gemini' if teacher.get('interim_without_gemini') else ''),
        'code_commit': receipt['code_commit'],
        'model_identity': 'Hy-MT3-1.8B HF weights in float16 with the Loop of L01 on the window (%s, %s layers) for loop_distill and '
                          'its equal-compute control (two square matrices of the hidden size each: %s parameters an arm); the '
                          'supervised text: %s' % (window['start'], window['layers'], sum(receipt['structure']['trainable_parameters'].values()) // 2,
                                                   teacher['model']),
        'data_identity': '%d rows an arm, the rows and the steps of the distillation arm of %s (steps sha256 %s); the cal '
                         'cross-entropy against the references, a diagnosis only: %s'
                         % (next(iter(trained.values()))['data']['rows_trained_on'], teacher['teacher_node'],
                            receipt['plans'][0]['steps']['distill']['sha256'][:12],
                            '; '.join('%s %.3f to %.3f' % (arm, t['cal_readings'][0]['selection_reading'], t['cal_readings'][-1]['selection_reading'])
                                      for arm, t in trained.items())),
        'actual_training_updates': sum(t['actual_training_updates'] for t in trained.values()),
        'actual_training_tokens': sum(t['actual_training_tokens'] for t in trained.values()),
        'checkpoint_identity': 'the Loop state and the state of the control at the last step, no checkpoint selected: %s' % '; '.join(
            '%s %s' % (arm, ', '.join('%s %s' % (n, d[:12]) for n, d in sorted(c['training']['state']['files'].items()))) for arm, c in arms.items()),
        'actual_generation': 'dev192 beside the base of P01, %s wall seconds a run' % ' and '.join(
            '%.0f' % c['candidate_run']['speed']['wall_seconds'] for c in arms.values()),
        'positive_findings': [
            'the structure gain on this data, the Loop against its equal-compute control, sentence-mean chrF++ by direction: %s' % structure_line,
            'the Loop on the data of the teacher against the plain 1.8B on the same rows and steps: %s' % (
                '; '.join('%s %+.3f over %d rows' % (d, v['chrfpp_sentence_mean_difference'], v['rows']) for d, v in sorted(plain.items()))
                if plain else 'not read'),
            'the teacher gain from the receipt of %s: %s%s' % (
                attribution['teacher_node'],
                '; '.join('%s %+.3f' % (d, v) for d, v in sorted(gain['distill_against_reference'].items())) if gain else 'not read',
                ' (%s, not weaker: %s)' % (gain['status'], gain['not_weaker']['holds']) if gain else ''),
            'the CE-only Loop of L02 beside: %s' % ('; '.join('%s %s' % (a['loop'], a['status']) for a in loop['attempts']) if loop else 'not read'),
            'under the frozen gate: %s' % '; '.join('%s %s' % (arm, c['status']) for arm, c in arms.items()),
        ],
        'negative_findings': [
            'the arms that failed the mechanical step of the frozen gate: %s' % (
                ', '.join('%s (%s)' % (arm, ', '.join(steps)) for arm, steps in failed.items() if steps) or 'none'),
            'the relation errors of the base the Loop repairs, less those it breaks: %s' % (
                attempt['relation_errors'] if attempt and attempt['relation_errors'] is not None else 'not read'),
            'the classes were read on %s' % (', '.join(arm for arm, c in arms.items() if c['semantic']['read']) or 'no arm'),
        ] + list(receipt['failures_and_resume_points'][:2]),
        'root_cause': cause,
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': '%d steps and %d supervised tokens over %d arms in %.0f training seconds; %d runs on dev192; lease batches %s' % (
            sum(t['actual_training_updates'] for t in trained.values()), sum(t['actual_training_tokens'] for t in trained.values()),
            len(trained), sum(t['wall_seconds'] for t in trained.values()), len(arms),
            ', '.join('%s (%d minutes at most)' % (b['batch'], b['max_minutes']) for b in receipt['resources']['lease_batches']) or 'none'),
        'reuse_value': 'scripts/r39_specialization/l02_loop/l02_multi.py: the Loop and its equal-compute control on the rows and '
                       'the steps of an arm of K02, with the gains attributed beside the CE-only Loop of L02',
        'next_action': action,
        'scope': receipt['scope'],
    }


l02 = loop_training('L02')


def l02_training(receipt, attempts):
    """L02 of the resume: the Loop trained on the original 1.8B beside its controls, read from the receipt."""
    arms, status = receipt['arms'], receipt['status']
    structure, teacher = receipt['structure'], receipt.get('teacher')
    window, counts = structure['window'], structure['trainable_parameters']
    trained = {arm: c['training'] for arm, c in arms.items()}
    passed = next((a for a in receipt['attempts'] if a['passed']), None)
    failed = {arm: [step for step, ok in c['gate']['mechanical'].items() if ok is False] for arm, c in arms.items()}
    read = [a for a in receipt['attempts'] if a['relation_errors'] is not None]
    changed = [c['plan'] for c in receipt['code_against_the_plans'] if c['changed']]
    group_of = {arm: 'distill' if arm.endswith('_distill') else 'ce' for arm in arms}        # as l02_common names them
    rows = {group: next(t['data']['rows_trained_on'] for arm, t in trained.items() if group_of[arm] == group)
            for group in set(group_of.values())}
    if status == 'PASS':
        cause = ('not a failure: the loop arm %s passed the frozen gate, was not weaker than its equal-compute control '
                 'and repaired at least one relation error of the base, on dev192, which is development and no '
                 'qualification' % passed['loop'])
        action = 'X01 selects among the candidates by receipt'
    elif status == 'BLOCKED':
        cause = 'blocked: a gate reading, the classes or the kinds of an arm are missing, and the node decides nothing'
        action = ('the classes and the kinds are read on the pairs of the arms that passed the mechanical step by two '
                  'readers and adjudicated; l02_node.py then decides the node')
    else:
        cause = 'no loop arm passed the frozen gate above its equal-compute control with a repaired relation error: %s' % (
            '; '.join('%s %s (%s)' % (a['loop'], a['status'], (
                'failed the mechanical step (%s)' % ', '.join(failed[a['loop']]) if failed[a['loop']] else
                'weaker than its control' if a['not_weaker']['complete'] and not a['not_weaker']['holds'] else
                'not weaker, net relation repairs %+d' % a['relation_errors']['net'] if a['relation_errors'] else
                'its kinds were not read')) for a in receipt['attempts']) or 'no attempt was read')
        action = ('two valid screen failures close the Loop strategy of this capacity (one is read here); a second '
                  'attempt is registered with its reason, or the usable start of the 1.8B stays the original model')
    return {
        'experiment_id': 'r39-r1-l02-loop-training-20261221',
        'hypothesis': common.node('L02')['work'],
        'historical_basis': BASIS + '; the resume of Issue #152 (correction receipt #152/7893405830): L01 qualified '
                            'the window (receipt %s, %s); the first round skipped the node by route and its receipt is '
                            'kept as results/L02/receipt.json' % (structure['l01_receipt']['file'],
                                                                 structure['l01_receipt']['sha256'][:12]),
        'code_commit': receipt['code_commit'],
        'model_identity': 'Hy-MT3-1.8B HF weights in float16; off: LoRA (r %d, alpha %d) on the attention projections, '
                          '%d parameters; the structural arms: two square matrices on layers %s, %d parameters each'
                          % (trained['off']['recipe']['lora']['r'] if 'off' in trained else 16,
                             trained['off']['recipe']['lora']['lora_alpha'] if 'off' in trained else 32,
                             counts['off'], window['layers'], counts['loop']),
        'data_identity': 'plans %s; the admitted loop fit rows: %s; %s' % (
            ' and '.join('%s (%s)' % (p['file'], p['sha256'][:12]) for p in receipt['plans']),
            ', '.join('%s arms %d rows' % (group, n) for group, n in sorted(rows.items())),
            'the teacher set of the same rows over %d sets: %s' % (len(teacher['sets']), pair(teacher['rows'])) if teacher
            else 'no teacher set: the CE arms only'),
        'actual_training_updates': sum(t['actual_training_updates'] for t in trained.values()),
        'actual_training_tokens': sum(t['actual_training_tokens'] for t in trained.values()),
        'checkpoint_identity': 'the state of the last step of each arm, no checkpoint selected: %s' % '; '.join(
            '%s %s' % (arm, t['selected']['path'].rsplit('/', 1)[-1] and t['selected']['path'].rsplit('/', 2)[-2])
            for arm, t in trained.items()),
        'actual_generation': 'dev192 beside the base of P01 for %d arms, %s wall seconds each (%d MiB peak allocated at most)'
                             % (len(arms), ', '.join('%.0f' % c['candidate_run']['speed']['wall_seconds'] for c in arms.values()),
                                max(c['candidate_run']['speed']['peak_allocated_mib'] for c in arms.values())),
        'positive_findings': [
            'the arms under the frozen gate: %s' % '; '.join('%s %s' % (arm, c['status']) for arm, c in arms.items()),
            'the loop arms against their equal-compute controls, sentence-mean chrF++ by direction: %s' % '; '.join(
                '%s: %s' % (a['loop'], ', '.join('%s %+.3f' % (d, v['chrfpp_sentence_mean']['difference'])
                                                for d, v in sorted(a['distillation_against_control'].items())))
                for a in receipt['attempts']) or 'no attempt was read',
            'the relation errors against the base: %s' % '; '.join(
                '%s repaired %d, broke %d, net %+d' % (a['loop'], a['relation_errors']['repaired'], a['relation_errors']['broken'],
                                                      a['relation_errors']['net']) for a in read) or 'not read',
            'the loop arm and its control hold the same parameters: %s' % ', '.join(
                '%s %d' % (arm, n) for arm, n in sorted(counts.items())),
            'the state learns in every arm: %s' % '; '.join(
                '%s %.3f to %.3f over %d steps' % (arm, t['training_quality']['loss_first_step'],
                                                  t['training_quality']['loss_mean_last_10'], t['actual_training_updates'])
                for arm, t in trained.items()),
            'with the trained state off the base answers token for token and the saved state reproduces the trained '
            'answers: %s' % '; '.join('%s %s' % (arm, all(t['checks'].values())) for arm, t in trained.items()),
        ],
        'negative_findings': [
            'the arms that failed the mechanical step of the frozen gate: %s' % (
                ', '.join('%s (%s)' % (arm, ', '.join(steps)) for arm, steps in failed.items() if steps) or 'none'),
            'the classes were read on %s; the kinds on %s' % (
                ', '.join(arm for arm, c in arms.items() if c['semantic']['read']) or 'no arm',
                ', '.join(a['loop'] for a in read) or 'no arm'),
            'the window is where L01 took it by the perturbation signal of the fit rows; whether a second visit there '
            'helps a translation is what the arms read here, and nothing else',
        ] + (['the code changed against %s' % ', '.join(changed)] if changed else []) \
          + list(receipt['failures_and_resume_points'][:2]),
        'root_cause': cause,
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': '%d steps and %d supervised tokens over %d arms in %.0f training seconds; %d runs on dev192; '
                          'lease batches %s' % (
                              sum(t['actual_training_updates'] for t in trained.values()),
                              sum(t['actual_training_tokens'] for t in trained.values()), len(trained),
                              sum(t['wall_seconds'] for t in trained.values()), len(arms),
                              ', '.join('%s (%d minutes at most)' % (b['batch'], b['max_minutes'])
                                        for b in receipt['resources']['lease_batches']) or 'none'),
        'reuse_value': 'scripts/r39_specialization/l02_loop/: l02_plan.py registers the arms of a plan under the receipt '
                       'of L01 (the window, the parameters of an arm as the base is shaped), l02_train.py trains a LoRA '
                       'or a structural arm from the same steps, l02_read.py merges two readers and binds the kinds of '
                       'the errors, l02_node.py reads every attempt of a loop arm against its control',
        'next_action': action,
        'scope': receipt['scope'],
    }


def day(receipt):
    """The day a receipt was recorded: the records of the nodes the route wrote end their id with it, so that a
    route taken again (the resume) writes another record and never covers the one of the round."""
    return receipt['recorded_at'][:10].replace('-', '')


def routed(node, action):
    """The record of a node the route did not open."""
    def build(receipt, attempts):
        dependencies = '; '.join('%s %s' % (name, d['status']) for name, d in receipt['dependencies'].items())
        return {
            'experiment_id': 'r39-r1-%s-skipped-%s' % (node.lower(), day(receipt)),
            'hypothesis': receipt['work'],
            'historical_basis': BASIS,
            'code_commit': receipt['code_commit'],
            'model_identity': 'none run', 'data_identity': 'none read',
            'actual_training_updates': 0, 'actual_training_tokens': 0,
            'checkpoint_identity': 'none', 'actual_generation': 'none',
            'positive_findings': ['the route is recorded as it was: %s (dependencies: %s)' % (receipt['condition'], dependencies)],
            'negative_findings': ['%s did not run: %s' % (node, receipt['detail'])],
            'root_cause': '%s did not pass' % receipt['failed_on'],
            'remaining_uncertainty': receipt['acceptance'],
            'resource_usage': 'no GPU, no lease',
            'reuse_value': 'scripts/r39_specialization/r39_route.py writes the receipt of a node its route skipped, '
                           'with the dependency it failed on',
            'next_action': action,
            'scope': receipt['scope'],
        }
    return build


def q01(receipt, attempts):
    blocked = receipt['status'] == 'BLOCKED'
    return {
        'experiment_id': 'r39-r1-q01-independent-%s' % day(receipt),
        'hypothesis': receipt['work'],
        'historical_basis': BASIS,
        'code_commit': receipt['code_commit'],
        'model_identity': 'none run', 'data_identity': 'none read; the holdout was not opened',
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none', 'actual_generation': 'none',
        'positive_findings': ['the route is recorded as it was: %s (X01 %s)'
                              % (receipt['condition'], receipt['dependencies']['X01']['status'])],
        'negative_findings': [receipt['detail']],
        'root_cause': receipt.get('missing_condition') or 'X01 did not pass',
        'remaining_uncertainty': receipt['acceptance'],
        'resource_usage': 'no GPU, no lease',
        'reuse_value': 'scripts/r39_specialization/r39_route.py keeps Q01 from the holdout: without an admitted '
                       'independent set the node is blocked and nothing is read' if blocked else
                       'scripts/r39_specialization/r39_route.py writes the receipt of a node its route skipped',
        'next_action': ('an independent two-way research set that was never exposed has to be admitted before Q01 '
                        'can run' if blocked else 'X01 passes a new candidate first'),
        'scope': receipt['scope'],
    }


def x01(receipt, attempts):
    found = receipt['candidates']
    lines = ['%s %s%s' % (name, c['status'], ' (a new candidate)' if c['new_candidate'] else '') for name, c in found.items()]
    passed = bool(receipt['passed'])
    return {
        'experiment_id': 'r39-r1-x01-selection-%s' % day(receipt),
        'hypothesis': receipt['work'],
        'historical_basis': BASIS,
        'code_commit': receipt['code_commit'],
        'model_identity': 'the bases of P01; the candidates as their receipts name them',
        'data_identity': 'none read beyond the receipts of the candidate nodes',
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none new', 'actual_generation': 'none',
        'positive_findings': ['the candidates as their receipts end: %s' % '; '.join(lines)],
        'negative_findings': [] if passed else ['no new candidate passed the full development gate: the bases stay and '
                                                'the later qualification is closed'],
        'root_cause': 'not a failure; the selection reads the receipts of the candidate nodes' if passed else
                      'no candidate passed both steps of the development gate on dev192',
        'remaining_uncertainty': receipt['acceptance'],
        'resource_usage': 'CPU only; no GPU, no lease',
        'reuse_value': 'scripts/r39_specialization/r39_route.py selects among the candidate nodes by receipt and '
                       'never on a cross-entropy or a proxy',
        'next_action': receipt['selection'],
        'scope': receipt['scope'],
    }


def z01(receipt, attempts):
    counts, lease = receipt['counts'], receipt['resources']['lease'] or {}
    return {
        'experiment_id': 'r39-r1-z01-closing-%s' % day(receipt),
        'hypothesis': common.node('Z01')['work'],
        'historical_basis': BASIS,
        'code_commit': receipt['code_commit'],
        'model_identity': 'P01 receipt %s; identity %s; qualified %s' % (
            receipt['models']['p01_receipt_sha256'][:12], receipt['models']['identity_sha256'][:12],
            ', '.join(receipt['models']['qualified'])),
        'data_identity': 'D03 receipt %s; %s' % (receipt['data']['d03_receipt_sha256'][:12],
                                                   '; '.join('%s %d rows' % (p, n) for p, n in receipt['data']['summary'].items())),
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none new; the candidates as their receipts name them', 'actual_generation': 'none',
        'positive_findings': ['%d nodes: PASS %s; COMPLETE_NEGATIVE %s; BLOCKED %s; SKIPPED_BY_ROUTE %s; FAILED_TECHNICAL %s; '
                             'not reached %s' % (counts['nodes'], counts['pass'], counts['complete_negative'],
                                                 counts['blocked'], counts['skipped_by_route'], counts['failed_technical'],
                                                 counts['not_run'])]
                            + (['waiting on a route that opened after the receipt the route wrote, not run: %s'
                                % '; '.join('%s (%s)' % (n, receipt['reopened_routes'][n]) for n in counts['waiting_on_route'])]
                               if counts.get('waiting_on_route') else []),
        'negative_findings': ['%s: %s' % (name, json.dumps(facts, ensure_ascii=False)[:300])
                              for name, facts in receipt['negative_results'].items()],
        'root_cause': ('the round does not close: %s wait on a route that opened since the receipt the route wrote'
                       % ', '.join(counts['waiting_on_route'])) if counts.get('waiting_on_route') else \
            'the round closes on what was reached; a blocked node is not counted as passed',
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': '%s hours under the #27 lease over %d batches (%s); %d batches were released under five seconds, '
                          'units that did not start among them, and are listed apart; %d acquisitions waited on a busy lease; '
                          'lease released at the close: %s' % (
            lease.get('hours_under_the_lease'), len(lease.get('batches', [])),
            '; '.join('%s %d batches, %.1f minutes' % (node, v['batches'], v['wall_ms'] / 60000)
                      for node, v in sorted(lease.get('by_node', {}).items())),
            (lease.get('under_five_seconds') or {}).get('count', 0), lease.get('acquire_refused', 0),
            receipt['resources']['lease_27_released']),
        'reuse_value': 'scripts/r39_specialization/z01_close/z01_node.py closes the round from the receipts and the '
                       'lease history, node by node, and lists what was not reached',
        'next_action': '; '.join('%s: %s' % (name, text) for name, text in receipt['next_round'].items()),
        'scope': receipt['scope'],
    }


def k01d(receipt, attempts):
    """K01D: the 7B as a control teacher, from the receipt that registers its admitted sets."""
    standing = receipt['standing_of_the_four_waves']
    accepted = lambda s: s['by_direction'] if 'K01L' in s['name'] else {d: v['accepted'] for d, v in s['by_direction'].items()}  # noqa: E731
    return {
        'experiment_id': 'r39-r1-k01d-control-teacher-20261221',
        'hypothesis': receipt['work'],
        'historical_basis': BASIS,
        'code_commit': receipt['code_commit'],
        'model_identity': 'the original Hy-MT3-7B, %s, revision %s' % (receipt['teacher'].get('runtime_arm'), receipt['teacher'].get('revision')),
        'data_identity': '; '.join('%s %s' % (s['name'], s['sha256'][:12]) for s in receipt['sets']),
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none new', 'actual_generation': 'none: the sets are those K01 and K01L-01 generated and the readers admitted',
        'positive_findings': ['the admitted sets of the 7B as they stand: %s' % '; '.join('%s %s' % (s['name'], pair(accepted(s))) for s in receipt['sets'])],
        'negative_findings': [
            'the 7B stands %s: the acceptance of its candidates is %s against %s of the references on the same units' % (
                ' and '.join(standing[d]['standing'] for d in common.DIRECTIONS),
                ', '.join('%s %.3f' % (d, standing[d]['acceptance_rate']) for d in common.DIRECTIONS),
                ', '.join('%s %.3f' % (d, standing[d]['reference']['rate']) for d in common.DIRECTIONS)),
            'the readers put its candidates %s against the references' % ', '.join('%s %s' % (k, v) for k, v in sorted(receipt['readers_standing'].items()))],
        'root_cause': 'not a failure: a registration; the teacher is a control from here and nothing more is generated',
        'remaining_uncertainty': '; '.join(receipt['not_proven']),
        'resource_usage': 'CPU only: nothing generated, no GPU, no lease',
        'reuse_value': 'scripts/r39_specialization/k01_teacher/k01d_node.py registers a teacher set from the receipts that hold it',
        'next_action': receipt['generation_stops'],
        'scope': receipt['scope'],
    }


def k01a(receipt, attempts):
    """K01A: the same-source teacher source pack and the identity reading of the 30B teacher, from the receipt."""
    data, pilot, leak, k128 = receipt['data'], receipt['pilot'], receipt['leak_check'], receipt.get('k128') or {}
    model = k128.get('model') or {}
    gguf = k128.get('gguf') or {}
    return {
        'experiment_id': 'r39-r1-k01a-source-pack-20261221',
        'hypothesis': receipt['work'],
        'historical_basis': BASIS,
        'code_commit': receipt['code_commit'],
        'model_identity': ('none run; the 30B teacher read: %d bytes, sha256 %s, architecture %s, tensors %s; the server '
                           'binary and the completion protocol of R38 match their pins: %s' % (
                               model.get('bytes') or 0, (model.get('sha256') or '')[:16], gguf.get('metadata', {}).get('general.architecture'),
                               json.dumps(gguf.get('tensor_types')), k128.get('verified'))) if k128 else 'none run',
        'data_identity': 'D03 snapshot %s; teacher_source review %s; %d rows admitted, %d packed, %d held' % (
            data['snapshot_sha256'][:16], data['review_sha256'][:16], data['admitted_rows'], data['pack_rows'], data['held_rows']),
        'actual_training_updates': 0, 'actual_training_tokens': 0,
        'checkpoint_identity': 'none', 'actual_generation': 'none',
        'positive_findings': [
            'the pack %s holds %d rows (%s) and the pilot holds %d rows a direction, drawn by %s; manifest %s' % (
                receipt['pack'], data['pack_rows'], pair(data['by_direction']), pilot['rows_a_direction'], pilot['rule'],
                receipt['manifest_sha256'][:16]),
            'the leak reading found %d texts of the target side beside the sources over %d rows checked' % (
                len(leak['texts_of_the_target_side_beside_the_sources']), leak['rows_admitted']),
            'the files of the pack on the Drive are the ones the manifest hashed: %s' % '; '.join(
                '%s %d rows %s' % (f['path'], f.get('rows') or 0, f['sha256'][:12]) for f in receipt['files'])],
        'negative_findings': [
            '%d admitted rows are not in the pack: their sources carry a text of the target side of another row (the ids '
            'and the reason are in the manifest)' % data['held_rows'],
            'the pack is the size of the admission (%d rows): a fit row enters it only once its two-reader review is bound' % data['admitted_rows']],
        'root_cause': 'not a failure; a pack over what is admitted, with the rows that would expose a reference left out',
        'remaining_uncertainty': receipt['acceptance'],
        'resource_usage': 'CPU only: no GPU, no lease; the 18 GB of the teacher hashed on the host',
        'reuse_value': 'scripts/r39_specialization/k01_teacher/k01_pack.py builds a pack from any bound teacher_source review '
                       'with the pilot rule inside; k01c_identity.py reads the pins of the teacher runs of R38 from their module',
        'next_action': 'Gemini delivers the pilot rows first (T01 and T02), then the pool; K01C translates the same sources '
                       'with the 30B teacher under the lease; the pack grows as more fit rows are reviewed',
        'scope': receipt['scope'],
    }


RECORDS = {'R00': r00, 'D01': d01, 'D02': d02, 'D03': d03, 'P01': p01, 'P02': p02, 'F01': f01, 'E01': e01,
           'K01A': k01a, 'K01B': k01b, 'K01C': k01c, 'K01D': k01d, 'K01E': k01e,
           'K01': k01, 'L01': l01, 'K02': k02,
           'K03': routed('K03', 'a teacher set admitted for training (the resume point of K01), then the 7B under the '
                                  'development gate'),
           'L02': l02,
           'F02': f02, 'E02': e02, 'X01': x01, 'Q01': q01,
           # the multi-teacher increment (task-dag-delta-multi-teacher.json); K01A to K01E are read by the modules of the nodes
           'K02A': distillation('K02A'), 'K02B': distillation('K02B'), 'K02C': distillation('K02C'),
           'K02D': distillation('K02D'), 'K02E': distillation('K02E'), 'L02B': loop_training('L02B'),
           'Q02': routed('Q02', 'Q01 first; then the export of the frozen candidate to Q4 and Q8 GGUF, with the merge, the '
                                  'sidecar and the logical loop listed apart'),
           'Z01': z01}
ATTEMPTS = {
    'R00': ['attempt-1-blocked-90117549.json', 'attempt-2-blocked-5886dbdf.json'],
    'D01': ['attempt-1-e3-cases-misclassified-f9bec121.json'],
    'D02': [], 'D03': ['attempt-1-turn-check-and-length-removal-38c3e235.json'],
    'P01': ['attempt-1-union-of-both-capacities-4ac1a54ff1a7.json'],
    'P02': ['attempt-1-7b-not-run-5d0acf293aa0.json'], 'F01': [], 'E01': [], 'K01': [], 'L01': [], 'K02': [], 'K03': [], 'L02': [],
    'F02': [],
    'E02': [
        'the first two chains handed their command to the lease wrapper with the separator twice: every step ended in '
        'LEASE_UNIT_START_FAILED and nothing ran, and the lease history holds those starts as batches of this node with rc 0 '
        'and 25 to 1052 milliseconds (12 from each chain and 2 probes of the fault, one of them at -660 ms); Z01 lists '
        'them apart and they hold no run',
        'the first smoke on the real model (r39-r1-e02-smoke-v1-memory and r39-r1-e02-smoke-v1-adapter, two steps each, '
        'not evidence) read request_isolation as false: the gate compared a request generated alone with the same request '
        'inside a padded float16 batch, and the two differ by up to 0.16 with 171 of 173 argmax equal. The gate reads '
        'what the plan registers since (commit 4c9b259a): a request without hits after one with hits equals the base, and '
        'the neighbour of a request with hits is the same with and without those hits; the batch numerics are written '
        'apart and not gated',
        'the same smoke computed the hits of every row of the pool, dev_probe included, where the plan says dev_probe is '
        'not read by this node: the sources of the dev_probe rows were matched against the keys and nothing else (nothing '
        'was trained, selected or generated from them); since 4c9b259a the hits are computed for the fit and cal rows '
        'only, before any real run',
        'the second smoke (r39-r1-e02-smoke-v2-memory, r39-r1-e02-smoke-v2-adapter and the four candidates: two steps and '
        'eight rows each) ended with rc 0 on every step and is not evidence',
        'the gate refused the first run of the hint arm (r39-r1-e02-hint-candidate-v1: 192 rows in 566 wall seconds, 143 rows '
        'with a block): its prompts carry the retrieval block, and the gate pairs a row by its prompt. A hinted row names '
        'the digest of the base prompt and the tokens the block added since, the gate pairs such a row by those (--appended) '
        'and never lets the block raise a budget, and the arm was generated again as r39-r1-e02-hint-candidate-v2; the first '
        'run stays on the V100 with no gate',
    ],
    'X01': [], 'Q01': [], 'Q02': [], 'Z01': [],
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


def write(node_id, receipt_name=None):
    """The record over the receipt named, or over the one of the node that counts (the first round wrote receipt.json
    and a node that ran again wrote another name beside it)."""
    receipt = (common.read_json(common.RESULTS / node_id / receipt_name) if receipt_name else None) or \
        common.current_receipt(node_id)[0]
    record = RECORDS[node_id](receipt, ATTEMPTS.get(node_id) or sorted(
        p.name for p in (common.RESULTS / node_id).glob('attempt-*.json')))
    path = common.RESULTS / node_id / 'experience' / (record['experiment_id'] + '.yaml')
    return record, path, common.write_new(path, emit(record).encode('utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('node')
    parser.add_argument('--receipt', help='the receipt file of the node to read (default: the one that counts)')
    args = parser.parse_args()
    record, path, digest = write(args.node, args.receipt)
    print('%s %s %s' % (args.node, path.name, digest))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
