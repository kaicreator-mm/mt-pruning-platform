"""R38-R8 A02: read the direction-gradient probe and close the split of the round. CPU.

  /home/cc/venvs/mt-pruning-cuda/bin/python -I -B scripts/r38_r8/a02/gradient_analyze.py --output DIR --code-commit SHA

Reads the two terminal probe batches on the V100 (the fit rows and the cal rows of the capture),
verifies their identities against the published split and the pinned model, applies the rule of
the direction weights, and writes the split document of A02: the lists of the three groups, the
de-duplication audit and the gradient record. The standard library suffices except for one
check that reads the raw gradient files with numpy; they stay on the V100.

Rule of the direction weights, written into this file before any direction norm was read (the
between-direction cosines of the finished fit state had been printed by the worker):

* the loss of the round is a direction-balanced token-mean cross entropy: each direction has
  weight 0.5 and its response tokens are averaged inside the direction (the R8 README);
* the share of my-zh in the gradient norm, s = |G_my-zh| / (|G_my-zh| + |G_zh-my|), is reported
  for the token-summed and the row-summed gradient, on fit and on cal, at both states;
  0.25 <= s <= 0.75 reads BALANCED. With a balanced fit reading a plain token-mean arm is
  admissible beside the balanced one; outside the band the token-mean form is recorded as
  dominated by one direction and no arm of the round uses it;
* the sentence-mean form is reported and never chosen: it weights a two-token answer like a
  forty-token one;
* the cosine between the two direction gradients is the conflict reading; a negative cosine at
  the zero_up state is a conflict of the directions and is passed to D04;
* the reading is taken on the zero_up state, where the model is S0 exactly; the seeded state is
  the robustness read, and a band reading that changes between the states is reported.
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'a01', HERE.parents[1] / 'r38_r7', HERE.parents[1] / 'r38_r7' / 'a01',
           HERE.parents[1] / 'r38_r6_1', HERE.parents[1] / 'r38_r6/b01', HERE.parents[1] / 'r38_r5/b01',
           HERE.parents[1] / 'r38_r4/l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

STATUS = 'R38_R8_A02_SPLIT_AND_DIRECTION_WEIGHTS_FIXED'
EXPERIMENT = 'r38-r8-a02-split-gradient-20261218'
BATCHES = {'fit': 'r38-r8-a02-gradient-v1', 'cal': 'r38-r8-a02-calgradient-v1'}
GROUP_OF_PHASE = {'gradient': 'fit', 'cal_gradient': 'cal'}
STATES = ('zero_up', 'seeded')
FORMS = (('token_mean', 'token_sum_norm'), ('sentence_mean', 'row_sum_norm'))
DIRECTIONS = r8_common.DIRECTIONS
LOW, HIGH = 0.25, 0.75
LOSS = ('direction-balanced token-mean cross entropy: each direction has weight 0.5 and its '
        'response tokens are averaged inside the direction')
PARAMETERS = {'module': 'PostMoELowRank', 'rank': 8, 'layers': [3, 8, 15, 31], 'count': 131072,
              'states': list(STATES), 'seed': 42}


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail):
        self.items.append({'name': name, 'ok': bool(ok), 'detail': detail})
        return bool(ok)

    def failed(self):
        return [item['name'] for item in self.items if not item['ok']]


def band(share):
    if share is None:
        return 'NO_GRADIENT'
    return 'BALANCED' if LOW <= share <= HIGH else ('MY_ZH_DOMINANT' if share > HIGH else 'ZH_MY_DOMINANT')


def share(metrics):
    """The my-zh share of the gradient norm under both loss forms, with the conflict cosines."""
    out = {}
    for form, key in FORMS:
        norms = {d: metrics['by_direction'][d][key] for d in DIRECTIONS}
        total = sum(norms.values())
        value = norms['my-zh'] / total if total else None
        out[form] = {'norm': norms, 'share_my_zh': value, 'band': band(value),
                     'supervised_tokens': {d: metrics['by_direction'][d]['supervised_tokens'] for d in DIRECTIONS},
                     'mean_pairwise_row_cosine': {d: metrics['by_direction'][d]['mean_pairwise_row_cosine']
                                                  for d in DIRECTIONS}}
    between = metrics['between_directions']
    return {'forms': out, 'conflict_cosine': {'token_mean': between['cos_token_sum'], 'sentence_mean': between['cos_row_sum']},
            'rows': metrics['rows'], 'pairs': len(metrics['paired_rows']),
            'mean_pair_cosine_within_a_pair': (
                sum(p['cosine'] for p in metrics['paired_rows']) / len(metrics['paired_rows'])
                if metrics['paired_rows'] else None)}


def decide(states):
    """The reading of the zero_up state over both probe groups; seeded is the robustness read."""
    reading = {state: {group: share(states[state][group]) for group in BATCHES} for state in STATES}
    base, robust = reading['zero_up'], reading['seeded']
    changes = ['%s:seeded:%s' % (group, form) for group in BATCHES for form, _ in FORMS
               if robust[group]['forms'][form]['band'] != base[group]['forms'][form]['band']]
    balanced = {group: base[group]['forms']['token_mean']['band'] == 'BALANCED' for group in BATCHES}
    conflict = {group: base[group]['conflict_cosine']['token_mean'] < 0 for group in BATCHES}
    if all(balanced.values()):
        arm = 'ADMISSIBLE beside the balanced arm (both readings are inside the band)'
    elif balanced['fit']:
        arm = 'ADMISSIBLE on fit; the cal reading is outside the band and is reported'
    else:
        arm = 'NOT_USED: the fit reading is outside the balanced band'
    return {
        'loss_of_the_round': LOSS, 'direction_weights': {'my-zh': 0.5, 'zh-my': 0.5},
        'token_mean_arm': arm,
        'conflict_between_directions': {group: 'YES (negative cosine)' if c else 'no (cosine >= 0)'
                                        for group, c in conflict.items()},
        'sentence_mean': 'reported, not chosen',
        'reading_state': 'zero_up (the model is S0 exactly); seeded is the robustness read',
        'band_changes_between_states': changes,
        'gradient_blocks': {
            'note': 'the worker receipt slices the summed gradient by parameter order; the order is the down '
                    'projections of layers 3, 8, 15, 31 and then the up projections of 3, 8, 15, 31, so its '
                    'per-layer names 3, 8, 15, 31 are the blocks named here; verified on the raw files',
            'zero_up': {group: {d: {'down_at_3_and_8': states['zero_up'][group]['by_direction'][d]['per_layer_gradient_norm']['3'],
                                    'down_at_15_and_31': states['zero_up'][group]['by_direction'][d]['per_layer_gradient_norm']['8'],
                                    'up_at_3_and_8': states['zero_up'][group]['by_direction'][d]['per_layer_gradient_norm']['15'],
                                    'up_at_15_and_31': states['zero_up'][group]['by_direction'][d]['per_layer_gradient_norm']['31']}
                                for d in DIRECTIONS} for group in BATCHES},
            'seeded': {group: {d: {'down_at_3_and_8': states['seeded'][group]['by_direction'][d]['per_layer_gradient_norm']['3'],
                                   'down_at_15_and_31': states['seeded'][group]['by_direction'][d]['per_layer_gradient_norm']['8'],
                                   'up_at_3_and_8': states['seeded'][group]['by_direction'][d]['per_layer_gradient_norm']['15'],
                                   'up_at_15_and_31': states['seeded'][group]['by_direction'][d]['per_layer_gradient_norm']['31']}
                               for d in DIRECTIONS} for group in BATCHES}},
        'reading': reading}


def layout(sources, receipts):
    """The parameter order of the raw gradient files, read with numpy: at zero_up every down
    projection has no gradient (the up projections are zero there) and every up projection has
    one; at seeded both halves move. Returns the facts and whether they hold."""
    import numpy as np
    facts, ok = {}, True
    for group, receipt in receipts.items():
        facts[group] = {}
        for state in STATES:
            G = np.load(sources[group] / receipt['states'][state]['gradients_file'], mmap_mode='r')
            down, up = np.asarray(G[:, :65536]), np.asarray(G[:, 65536:])
            moved = [bool(np.abs(down).max() > 0), bool(np.abs(up).max() > 0)]
            blocks = {}
            for d in DIRECTIONS:
                rows = [i for i, key in enumerate(receipt['probe']['row_keys']) if receipt['states'][state]['losses'][i]['direction'] == d]
                summed = np.asarray(G[rows]).sum(0).astype(np.float64)
                norms = [float(np.linalg.norm(summed[a:a + 32768])) for a in (0, 32768, 65536, 98304)]
                recorded = receipt['states'][state]['by_direction'][d]['per_layer_gradient_norm']
                blocks[d] = all(abs(norms[i] - recorded[str(layer)]) <= 1e-3 * max(1.0, norms[i])
                                for i, layer in enumerate((3, 8, 15, 31)))
            expected = [False, True] if state == 'zero_up' else [True, True]
            facts[group][state] = {'down_moves': moved[0], 'up_moves': moved[1], 'receipt_blocks_reproduced': blocks,
                                   'as_expected': moved == expected and all(blocks.values())}
            ok = ok and facts[group][state]['as_expected']
    return facts, ok


def identity_problems(receipts, split, digest, model_sha256):
    """Every way the two probe batches could fail to be the registered probes of this split."""
    problems, seen = [], set()
    for group, receipt in receipts.items():
        where = '%s (%s rows)' % (receipt.get('batch'), group)
        if receipt.get('status') != 'GRADIENT_PROBE_COMPLETE':
            problems.append(where + ' is not a complete probe')
        # the fit batch ran the first worker, which named its group by its phase alone
        if (receipt.get('probe', {}).get('group') or GROUP_OF_PHASE.get(receipt.get('phase'))) != group:
            problems.append(where + ' probed another group')
        if receipt.get('splits_sha256') != digest:
            problems.append(where + ' ran on another split')
        if receipt.get('model_sha256') != model_sha256:
            problems.append(where + ' ran on another model')
        if not (receipt.get('path_without_compensation_equals_pinned') and receipt.get('zero_compensation_equals_base')):
            problems.append(where + ' did not prove the zero compensation')
        expected = sorted(k for k, f in split['rows'].items() if f['group'] == group and f['captured'])
        keys = receipt.get('probe', {}).get('row_keys', [])
        if sorted(keys) != expected or not keys:
            problems.append(where + ' did not probe exactly the captured rows of its group')
        if seen & set(keys):
            problems.append(where + ' shares rows with the other probe')
        seen |= set(keys)
        if {k: receipt.get('parameters', {}).get(k) for k in PARAMETERS} != PARAMETERS:
            problems.append(where + ' probed other parameters')
        if sorted(receipt.get('states', {})) != sorted(STATES):
            problems.append(where + ' lacks a state')
    return problems


def gradient_block(receipts, sources):
    out = {'batches': {}, 'parameters': PARAMETERS,
           'scope': 'R38_R8_TRAINING_DIAGNOSIS_NOT_A_QUALITY_RESULT'}
    for group, receipt in receipts.items():
        out['batches'][group] = {
            'batch': receipt['batch'], 'source_commit': receipt['source_commit'],
            'chain': {k: v for k, v in (r8_common.chain(receipt['batch']) or {}).items()
                      if k in ('status', 'label', 'phase', 'source_commit', 'return_code', 'release')},
            'probe': {k: v for k, v in receipt['probe'].items() if k != 'row_keys'},
            'checks_on_the_model': {'path_without_compensation_equals_pinned': receipt['path_without_compensation_equals_pinned'],
                                    'zero_compensation_equals_base': receipt['zero_compensation_equals_base']},
            'states': {}, 'mean_response_ce': {}, 'raw_gradients_on_the_host': {}}
        for state in STATES:
            facts = receipt['states'][state]
            out['batches'][group]['states'][state] = {k: v for k, v in facts.items() if k != 'losses'}
            out['batches'][group]['mean_response_ce'][state] = facts['losses']
            path = sources[group] / facts['gradients_file']
            out['batches'][group]['raw_gradients_on_the_host'][state] = {
                'file': facts['gradients_file'], 'sha256': facts['gradients_sha256'], 'shape': facts['gradients_shape'],
                'present': path.is_file() and r8_common.sha256_file(path) == facts['gradients_sha256']}
        out['batches'][group]['memory_peak_mib'] = receipt['memory']
    return out


def experience_record(result, code_commit):
    base = result['direction_gradient']['decision']['reading']['zero_up']
    fit, cal = base['fit']['forms']['token_mean'], base['cal']['forms']['token_mean']
    conflict = result['direction_gradient']['decision']['conflict_between_directions']
    decision = result['direction_gradient']['decision']
    blocks = decision['gradient_blocks']['zero_up']['fit']
    probe = result['direction_gradient']['batches']['fit']['probe']
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'The rows of the three groups can be kept apart by family, near duplicate and shared '
                      'prefix, and the two directions of the response loss do not pull the post-MoE '
                      'compensation against each other',
        'historical_basis': 'A01 v1 (600 rows, 300 pairs), the R7 capture of 256 rows with its fit and '
                            'validation roles, and the direction-balanced CE the R8 README prescribes for D04',
        'code_commit': code_commit,
        'model_identity': 'K64 Fusion S0, sha256 %s; the probe parameters are a rank-8 post-MoE compensation '
                          'of 131,072 numbers at layers 3, 8, 15 and 31' % r8_common.MODEL_SHA256,
        'data_identity': 'A01 v1 train_sha256 %s; assignment %s' % (result['dataset']['train_sha256'],
                                                                   result['splits_sha256']),
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none (gradients were measured, no parameter was updated)',
        'actual_generation': 'none',
        'positive_findings': [
            'fit %d rows, cal %d rows, dev_probe %d rows; %d linked components; no link crosses groups' % (
                result['groups']['fit']['rows'], result['groups']['cal']['rows'], result['groups']['dev_probe']['rows'],
                result['components']['count']),
            'no R7 fit row is in dev_probe and cross-group links total %d' % result['dedup_audit']['cross_group_links_total'],
            'my-zh share of the token-mean gradient norm on the zero_up state: fit %.4f, cal %.4f'
            % (fit['share_my_zh'], cal['share_my_zh']),
            'cosine between the two direction gradients on the zero_up state: fit %.4f, cal %.4f'
            % (base['fit']['conflict_cosine']['token_mean'], base['cal']['conflict_cosine']['token_mean']),
            'at the zero start every probed site receives a gradient on its up projection (norm of the summed '
            'blocks on fit: my-zh %.2f at layers 3 and 8 and %.2f at 15 and 31, zh-my %.2f and %.2f); the down '
            'projections have none there, as a zero up projection implies'
            % (blocks['my-zh']['up_at_3_and_8'], blocks['my-zh']['up_at_15_and_31'],
               blocks['zh-my']['up_at_3_and_8'], blocks['zh-my']['up_at_15_and_31'])],
        'negative_findings': [
            'sentence-mean reading: my-zh share fit %.3f, cal %.3f (reported, not chosen)' % (
                base['fit']['forms']['sentence_mean']['share_my_zh'], base['cal']['forms']['sentence_mean']['share_my_zh']),
            'conflict between the directions: fit %s, cal %s' % (conflict['fit'], conflict['cal']),
            'band changes between the zero_up and the seeded state: %s' % (
                ', '.join(decision['band_changes_between_states']) or 'none'),
            'plain token-mean arm: %s' % decision['token_mean_arm'],
            'zh-my rows carry %.1f times the supervised tokens of my-zh rows on the fit probe (%d against %d): '
            'a token mean leans towards zh-my and a sentence mean towards my-zh'
            % (probe['supervised_tokens']['zh-my'] / probe['supervised_tokens']['my-zh'],
               probe['supervised_tokens']['zh-my'], probe['supervised_tokens']['my-zh']),
            'the receipt of the first worker names its gradient blocks by layer under an order of the parameters '
            'that does not hold; the blocks are re-read here and verified on the raw files',
            'the dev_probe rows were not probed (they are held out from every training decision)'] + (
            ['checks not passed: %s' % result['checks_failed']] if result['checks_failed'] else []),
        'root_cause': 'not a failure' if not result['checks_failed'] else 'see checks_failed',
        'remaining_uncertainty': 'the gradients are those of one parameterization (rank 8, four layers) at the '
                                 'start; a trained compensation can change the balance, so D04 reports the '
                                 'direction shares of its own gradients',
        'resource_usage': 'two GPU batches under the shared lease: fit probe %s s, cal probe %s s of worker time; '
                          'this reading %s s on the CPU' % (
                              round(sum(s['seconds'] for s in result['direction_gradient']['batches']['fit']['states'].values())),
                              round(sum(s['seconds'] for s in result['direction_gradient']['batches']['cal']['states'].values())),
                              round(result['seconds'], 1)),
        'reuse_value': 'docs/research/r38-r8/results/A02/splits.json is the assignment every later node cites; '
                       'the loss form is ' + LOSS,
        'next_action': 'B01 on the GPU; D01 to D03 fit on the captured fit rows with ' + LOSS,
        'scope': 'R38_R8_TRAINING_DIAGNOSIS_NOT_A_QUALITY_RESULT'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--output', required=True, help='a new directory for splits.json and the experience')
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    started = time.monotonic()
    import dataset_factory  # noqa: E402
    import splits as split_module  # noqa: E402
    checks = Checks()
    sources, receipts = {}, {}
    for group, name in BATCHES.items():
        sources[group], receipts[group] = r8_common.terminal(name)
    rows, manifest = dataset_factory.load_dataset(1)
    meta = json.loads((dataset_factory.textutil.ROOT / 'r38-r7-b01-same-state-v1/positions.json').read_bytes())
    split = split_module.build(rows, meta)
    digest = split_module.digest(split)
    problems = identity_problems(receipts, split, digest, r8_common.MODEL_SHA256)
    checks.add('probe_identity', not problems,
               'both probes are terminal on the pinned model and the published split %s and probed exactly the '
               'captured fit and cal rows' % digest[:16] + ('' if not problems else '; ' + '; '.join(problems)))
    document = split_module.document(split, rows, manifest, meta, dataset_factory.textutil.sha(
        dataset_factory.textutil.canon([[r['row'], r['direction'], r['pool'], r['positions']] for r in meta['rows']])))
    gradient = gradient_block(receipts, sources)
    gradient['decision'] = decide({state: {group: receipts[group]['states'][state] for group in BATCHES}
                                   for state in STATES})
    raw_present = all(v['present'] for g in gradient['batches'].values() for v in g['raw_gradients_on_the_host'].values())
    checks.add('raw_gradients_on_the_host', raw_present, 'the eight gradient files equal the hashes of their receipts')
    layout_facts, layout_ok = layout(sources, receipts)
    gradient['layout'] = layout_facts
    checks.add('gradient_layout', layout_ok, 'on the raw files the first half of the parameters (the down '
               'projections) has no gradient at zero_up and the second half (the up projections) has one, both '
               'move at the seeded state, and the four blocks of the receipts are reproduced')
    failed = checks.failed()
    result = dict(document, status=STATUS if not failed else 'R38_R8_A02_REFUSED', node='A02',
                  schema='R38-R8-A02-SPLITS-v1', code_commit=args.code_commit,
                  written_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                  direction_gradient=gradient, checks=checks.items, checks_failed=failed,
                  seconds=time.monotonic() - started, promotion_eligible=False)
    out = Path(args.output)
    out.mkdir(mode=0o700, exist_ok=False)
    with (out / 'splits.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / (EXPERIMENT + '.yaml'), experience_record(result, args.code_commit))
    print(json.dumps({'status': result['status'], 'splits_sha256': digest, 'checks_failed': failed,
                      'decision': {k: v for k, v in gradient['decision'].items() if k != 'reading'},
                      'zero_up': {g: {f: base['forms'][f]['share_my_zh'] for f, _ in FORMS}
                                  for g, base in gradient['decision']['reading']['zero_up'].items()}},
                     sort_keys=True, indent=1))
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
