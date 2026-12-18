"""R38-R8 D03: the per-expert coefficient map against its shuffled-ID and unconditional controls.
CPU, numpy.

  python -I -B scripts/r38_r8/d03/experts.py fit   --output DIR --code-commit SHA --d01-fit DIR
  python -I -B scripts/r38_r8/d03/experts.py probe --output DIR --code-commit SHA --d01-fit DIR --fit FIT_DIR

The rank-8 map of D01 is frozen (the ridge ratio D01 chose per layer) and its eight channels are
gated by the actual Top8 of the S0 routing:

    U ((sum over the Top8 of w_j c_j) * (V x)),   c_j = 1 + a_j

with one coefficient vector a_j (8 numbers) for each of the 64 physical experts, fitted on the
fit rows in closed form while U and V stay frozen. Two controls stand beside it: the
unconditional map of D01 (equal parameters up to 512 numbers) and the same coefficients read
with the expert ids permuted, with three seeds (a permutation applied at the fit as well would
only rename the coefficients). The node reports the effective sample of every expert on the
fit rows, the rare experts, and what happens on dev_probe positions whose routing was never or
rarely seen on the fit rows.

The fit phase never touches a dev_probe position; the probe phase reads them once. The
registration below was fixed before any dev_probe value of this node was read.
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'd01', HERE.parents[0] / 'd02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import conditioned  # noqa: E402
import offline  # noqa: E402
import proxy as d01  # noqa: E402
import r8_common  # noqa: E402

STATUS = 'R38_R8_D03_EXPERT_COEFFICIENT_MAP_READ'
EXPERIMENT = 'r38-r8-d03-expert-coefficients-20261218'
DIRECTIONS = offline.DIRECTIONS
RANK = d01.PRIMARY
SEEDS = (20261218, 20261219, 20261220)
SHUFFLED = ['shuffled-%d' % seed for seed in SEEDS]
EXPERTS = 'experts'
RARE_SHARE = 0.01                # an expert with less than this share of the fit routing weight
KEEP = ('later_response:my-zh', 'later_response:zh-my')
REGISTRATION = {
    'target': d01.REGISTRATION['target'],
    'features': 'the normalized S0 routing weights of the actual Top8 of the position over the 64 physical '
                'experts of K64; no teacher mask, no answer, no future token',
    'layers': list(offline.LAYERS),
    'map': 'U ((sum over the Top8 of w_j c_j) * (V x)) with the rank-8 map of D01 frozen at the ridge ratio '
           'D01 chose for the layer and c_j = 1 + a_j, one vector of 8 numbers per physical expert (512), '
           'fitted on the fit rows in closed form',
    'ridge_ratios': list(conditioned.RIDGE_RATIOS),
    'fit_positions': 'all eight positions of every captured fit row',
    'choice': 'the ridge ratio with the lowest mean over the two directions of the family-mean error ratio of '
              'the expert map on the cal response positions; a tie goes to the larger ratio',
    'controls': {'unconditional': 'the rank-8 map of D01: 32,768 parameters against 33,280 (+1.6 percent)',
                 'shuffled_ids': 'the same coefficients read with the expert ids permuted at the reading, so that '
                                 'a position takes the coefficients of other experts; three seeds %s' % list(SEEDS)},
    'anchors': d01.REGISTRATION['anchors'],
    'error': d01.REGISTRATION['error'],
    'interval': offline.BOOTSTRAP,
    'later_response': d01.REGISTRATION['later_response'],
    'min_families': offline.MIN_FAMILIES,
    'tolerance': d01.REGISTRATION['tolerance'],
    'rare_expert': 'an expert below %g of the summed routing weight of the fit positions' % RARE_SHARE,
    'pass': 'per layer, on the dev_probe later-response positions of unseen families: in each direction the '
            'expert map beats the zero compensation, the constant, the unconditional map and every shuffled-id '
            'arm by at least the gain tolerance with the family interval of each paired difference below zero; '
            'the prompt positions and the near-zero positions are protected as in D01; on the positions whose '
            'Top8 holds an expert never selected or rare on the fit rows the expert map is not worse than the '
            'unconditional map by more than the tolerance',
    'falsified': 'a shuffled-id arm reaches the gain of the expert map over the unconditional map within the '
                 'tolerance, or the rare and unseen routings are hurt while the frequent ones gain',
    'storage': 'the D01 sidecar plus 512 coefficients per layer',
    'no_scan': 'no ratio beyond the registered set and no other conditioning is tried'}


def shuffled(weights, seed):
    """The routing weights with the expert ids permuted."""
    return np.ascontiguousarray(weights[:, np.random.default_rng(seed).permutation(weights.shape[1])])


def fit_map(x, dr, weights, facts, ratio, d01_ratio):
    """Everything the node fits at one layer: the frozen base and the coefficients of every arm."""
    fit = offline.select(facts, 'fit')
    w, gram, lam, constant, reduced = d01.maps(x, dr, fit, d01_ratio)
    down, up = reduced[RANK]
    base = offline.predict(x, down, up)
    feats = weights.astype(np.float64)
    d, e = (x @ down.T).astype(np.float64), (dr - base).astype(np.float64)
    fitted, _ = conditioned.gate_ridge(d[fit], e[fit], up, feats[fit], ratio)      # with the true expert ids
    arms = {EXPERTS: feats, **{name: shuffled(feats, seed) for name, seed in zip(SHUFFLED, SEEDS)}}
    predictions = d01.predictions_of(x, dr, w, constant, reduced)
    predictions['unconditional'] = predictions.pop('low_rank_%d' % RANK)
    gates_fit = {}
    for name, F in arms.items():
        gates_fit[name] = conditioned.gates(F[fit], fitted)
        predictions[name] = conditioned.gated(x, down, up, conditioned.gates(F, fitted))
    return {'w': w, 'constant': constant, 'down': down, 'up': up, 'arms': arms, 'coefficients': fitted,
            'gates_fit': gates_fit, 'predictions': predictions}


def arm_record(fitted):
    out = {}
    for name, g in fitted['gates_fit'].items():
        out[name] = {'coefficients_sha256': offline.sha256_array(fitted['coefficients']),
                     'norm': float(np.linalg.norm(fitted['coefficients'])),
                     'gate_on_fit': {'mean': g.mean(0).tolist(), 'std': g.std(0).tolist(), 'min': float(g.min()),
                                     'max': float(g.max())}}
    return out


def expert_table(weights, fit):
    """The effective sample of every expert on the fit rows."""
    share = weights[fit].astype(np.float64).sum(0)
    total = float(share.sum())
    selected = (weights[fit] > 0).sum(0)
    return {'weight_share': (share / total).tolist(), 'selected_positions': selected.tolist(),
            'never_selected_on_fit': [int(j) for j in range(weights.shape[1]) if selected[j] == 0],
            'rare_experts': [int(j) for j in range(weights.shape[1]) if share[j] < RARE_SHARE * total],
            'experts_with_at_least_one_percent': int((share >= 0.01 * total).sum()),
            'top8_weight_of_the_rare_experts': float(sum(share[j] for j in range(weights.shape[1])
                                                         if share[j] < RARE_SHARE * total) / total)}


def rare_positions(weights, facts, table, group, cls, direction):
    """The positions of one subset whose Top8 holds an expert never selected or rare on the fit rows."""
    flagged = set(table['never_selected_on_fit']) | set(table['rare_experts'])
    idx = offline.select(facts, group, cls, direction)
    inside = [int(i) for i in idx if any(weights[i, j] > 0 for j in sorted(flagged))]
    return np.asarray(inside, dtype=np.int64), len(flagged)


def choice_value(facts, dr, predictions):
    return float(np.mean([offline.scores(dr, predictions, d01.response_positions(facts, 'cal', d), facts)
                          ['predictors'][EXPERTS]['family_mean_ratio'] for d in DIRECTIONS]))


def fit_layer(layer, facts, d01_record):
    data = offline.load(layer, facts)
    x, dr, weights = data['x'], data['dr'], data['weights']
    fit = offline.select(facts, 'fit')
    result = {'layer': int(layer), 'd01_ratio': d01_record['chosen_ratio'],
              'fit': offline.facts_summary(facts, 'fit'), 'cal': offline.facts_summary(facts, 'cal'),
              'experts_on_fit': expert_table(weights, fit), 'ratios': {}}
    for ratio in conditioned.RIDGE_RATIOS:
        fitted = fit_map(x, dr, weights, facts, ratio, d01_record['chosen_ratio'])
        result['ratios'][str(ratio)] = {
            'choice_value': choice_value(facts, dr, fitted['predictions']),
            'cal_response': {d: offline.scores(dr, fitted['predictions'], d01.response_positions(facts, 'cal', d), facts,
                                               ('zero', 'constant', 'unconditional') + tuple(SHUFFLED)) for d in DIRECTIONS},
            'fit_later_response': {d: offline.scores(dr, fitted['predictions'], offline.select(facts, 'fit', 'later_response', d),
                                                     facts, ('zero', 'constant', 'unconditional') + tuple(SHUFFLED))
                                   for d in DIRECTIONS},
            'arms': arm_record(fitted)}
    result['chosen_ratio'] = min(conditioned.RIDGE_RATIOS,
                                 key=lambda r: (round(result['ratios'][str(r)]['choice_value'], 12), -r))
    return result


def probe_layer(layer, facts, d01_record, record, out):
    data = offline.load(layer, facts)
    x, dr, student, weights = data['x'], data['dr'], data['student'], data['weights']
    fitted = fit_map(x, dr, weights, facts, record['chosen_ratio'], record['d01_ratio'])
    arms = arm_record(fitted)
    recorded = record.get('ratios', {}).get(str(record['chosen_ratio']), {}).get('arms')
    if recorded is None or {k: v['coefficients_sha256'] for k, v in arms.items()} != {
            k: v['coefficients_sha256'] for k, v in recorded.items()}:
        raise RuntimeError('the coefficients refitted in the probe are not the registered ones at layer %d' % layer)
    references = ('zero', 'constant', 'unconditional') + tuple(SHUFFLED)
    predictions = fitted['predictions']
    name = 'layer-%02d-coefficients-fp16.npz' % layer
    np.savez(out / name, coefficients=fitted['coefficients'].astype(np.float16))
    result = {'layer': int(layer), 'ridge_ratio': record['chosen_ratio'], 'd01_ratio': record['d01_ratio'],
              'arms': arms, 'choice_value': choice_value(facts, dr, predictions),
              'experts_on_fit': expert_table(weights, offline.select(facts, 'fit')),
              'sidecar': {'file': name, 'sha256': r8_common.sha256_file(out / name), 'numbers': 512},
              'dev_probe': offline.by_subset(dr, predictions, facts, 'dev_probe', references=references),
              'fit': {k: v for k, v in offline.by_subset(dr, predictions, facts, 'fit', references=references).items()
                      if k in KEEP},
              'cal': {k: v for k, v in offline.by_subset(dr, predictions, facts, 'cal', references=references).items()
                      if k in KEEP},
              'dev_probe_positions': offline.facts_summary(facts, 'dev_probe'), 'near_zero': {}, 'rare_routings': {}}
    quiet = offline.near_zero(dr, student)
    for d in DIRECTIONS:
        idx = offline.select(facts, 'dev_probe', 'later_response', d)
        inside = idx[quiet[idx]]
        result['near_zero']['later_response:%s' % d] = {
            'positions': int(len(inside)),
            ** {name: offline.perturbation(predictions[name], student, inside)
               for name in (EXPERTS, 'unconditional', 'constant')}}
        rare, flagged = rare_positions(weights, facts, record['experts_on_fit'], 'dev_probe', 'later_response', d)
        result['rare_routings']['later_response:%s' % d] = {
            'flagged_experts': flagged, 'positions': int(len(rare)),
            'families': int(len(set(facts['family'][rare].tolist()))),
            ** offline.scores(dr, predictions, rare, facts, ('unconditional',))}
    result['verdict'] = verdict(result)
    return result


def verdict(result):
    """The registered pass rule, direction by direction, then the status of the layer."""
    tol = REGISTRATION['tolerance']
    out = {'by_direction': {}}
    for d in DIRECTIONS:
        later = result['dev_probe']['later_response:%s' % d]
        p = later['predictors']
        row = {'families': later['families'], 'positions': later['positions']}
        if later.get('families_averaged', later['families']) < offline.MIN_FAMILIES:
            row['status'] = 'INSUFFICIENT_EVIDENCE'
        else:
            gain = {name: p[name]['family_mean_ratio'] - p[EXPERTS]['family_mean_ratio'] for name in p}

            def beats(name):
                return gain[name] >= tol['gain_min'] and p[EXPERTS]['minus_' + name]['interval'][1] < 0
            quiet = result['near_zero']['later_response:%s' % d]
            rare = result['rare_routings']['later_response:%s' % d]
            rare_hurt = (rare['predictors'][EXPERTS]['family_mean_ratio']
                         - rare['predictors']['unconditional']['family_mean_ratio']) if rare['families'] >= 3 else 0.0
            checks = {'beats_zero': beats('zero'), 'beats_constant': beats('constant'),
                      'beats_unconditional': beats('unconditional'),
                      'beats_every_shuffled': all(beats(name) for name in SHUFFLED),
                      'prompt_protected': result['dev_probe']['prompt:%s' % d]['predictors'][EXPERTS]
                      ['family_mean_ratio'] - 1.0 <= tol['prompt_worse_than_zero_max'],
                      'near_zero_protected': quiet['positions'] == 0
                      or quiet[EXPERTS]['mean'] <= tol['near_zero_perturbation_max'],
                      'rare_routings_protected': rare_hurt <= tol['gain_min']}
            fit_gain = result['fit']['later_response:%s' % d]['predictors']['unconditional']['family_mean_ratio'] - \
                result['fit']['later_response:%s' % d]['predictors'][EXPERTS]['family_mean_ratio']
            shuffled_gain = {name: gain['unconditional'] - gain[name] for name in SHUFFLED}
            row.update(status='PASSES' if all(checks.values()) else 'FAILS', checks=checks,
                       gain_vs_zero=1.0 - p[EXPERTS]['family_mean_ratio'],
                       gain_vs_unconditional=gain['unconditional'],
                       gain_of_the_shuffled_arms_vs_unconditional=shuffled_gain,
                       gain_vs_unconditional_on_fit=fit_gain, rare_routings_minus_unconditional=rare_hurt,
                       falsifying_signal=any(value >= gain['unconditional'] - tol['gain_min']
                                             for value in shuffled_gain.values()) or rare_hurt > tol['gain_min'])
        out['by_direction'][d] = row
    states = [r['status'] for r in out['by_direction'].values()]
    out['layer'] = ('GENERALIZES' if all(s == 'PASSES' for s in states) else
                    'FAILS' if 'FAILS' in states else 'INSUFFICIENT_EVIDENCE')
    return out


def summaries(layers):
    positive, negative = [], []
    for l in layers:
        for d in DIRECTIONS:
            p = l['dev_probe']['later_response:%s' % d]['predictors']
            row = l['verdict']['by_direction'][d]
            rare = l['rare_routings']['later_response:%s' % d]
            if rare['positions']:
                on_rare = ('there experts %.4f against unconditional %.4f'
                           % (rare['predictors'][EXPERTS]['family_mean_ratio'],
                              rare['predictors']['unconditional']['family_mean_ratio']))
            else:
                on_rare = 'there every expert is a frequent one'
            positive.append('layer %d %s later response on dev_probe, family-mean error ratio: experts %.4f, '
                            'unconditional %.4f, %s; %d families; %d of %d positions hold a rare or never-selected '
                            'expert, %s'
                            % (l['layer'], d, p[EXPERTS]['family_mean_ratio'], p['unconditional']['family_mean_ratio'],
                               ', '.join('%s %.4f' % (s, p[s]['family_mean_ratio']) for s in SHUFFLED),
                               l['dev_probe']['later_response:%s' % d]['families'], rare['positions'],
                               l['dev_probe']['later_response:%s' % d]['positions'], on_rare))
            negative.append('layer %d %s: %s; gain vs unconditional %.4f, on fit %.4f, shuffled arms %s, rare '
                            'routings %.4f%s'
                            % (l['layer'], d, row['status'], row.get('gain_vs_unconditional', float('nan')),
                               row.get('gain_vs_unconditional_on_fit', float('nan')),
                               {s: round(v, 4) for s, v in row.get('gain_of_the_shuffled_arms_vs_unconditional', {}).items()},
                               row.get('rare_routings_minus_unconditional', float('nan')),
                               '; falsifying signal' if row.get('falsifying_signal') else ''))
        table = l['experts_on_fit']
        negative.append('layer %d fit rows: %d experts never selected, %d rare below %g of the routing weight '
                        '(together %.4f of it), %d experts above one percent'
                        % (l['layer'], len(table['never_selected_on_fit']), len(table['rare_experts']), RARE_SHARE,
                           table['top8_weight_of_the_rare_experts'], table['experts_with_at_least_one_percent']))
    return positive, negative


def experience_record(result, code_commit):
    failed = result['checks_failed']
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'One coefficient vector per physical expert, weighted by the actual Top8 of the S0 routing, '
                      'predicts the routed difference on unseen families at the later response positions beyond '
                      'the unconditional map, and more than the same fit on permuted expert ids',
        'historical_basis': 'D01 and D02 on the same rows, layers and anchors; the R7 expert-level adapters F2 to '
                            'F4 failed their screen',
        'code_commit': code_commit,
        'model_identity': 'K64 Fusion S0 and K128 T0 through the R7 same-state capture %s; no model was loaded'
                          % offline.capture.BATCH,
        'data_identity': 'A01 v1 and the A02 assignment %s; fit, cal and dev_probe rows of the capture' % result['splits_sha256'],
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none (closed-form coefficients; listed by sha256 in the result)',
        'actual_generation': 'none',
        'positive_findings': result['positive_findings'] if not failed else ['checks not passed: %s' % failed],
        'negative_findings': result['negative_findings'] + (['checks not passed: %s' % failed] if failed else []),
        'root_cause': result['root_cause'],
        'remaining_uncertainty': 'the coefficients sit on a frozen base map and are linear in the routing weights; '
                                 'a jointly fitted map is not excluded by this reading',
        'resource_usage': 'CPU only on the V100 with numpy: fit %s s, probe %s s; no GPU, no lease'
                          % (round(result['fit_seconds'], 1), round(result['seconds'], 1)),
        'reuse_value': 'scripts/r38_r8/d02/conditioned.py fitted the per-expert coefficients unchanged',
        'next_action': result['next_action'],
        'scope': 'R38_R8_OFFLINE_PROXY_ERROR_NOT_A_QUALITY_RESULT'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='phase', required=True)
    for name in ('fit', 'probe'):
        p = sub.add_parser(name)
        p.add_argument('--output', required=True, help='a new directory')
        p.add_argument('--code-commit', required=True)
        p.add_argument('--d01-fit', required=True, help='the directory of the D01 fit phase')
        if name == 'probe':
            p.add_argument('--fit', required=True, help='the directory of the fit phase of this node')
    args = parser.parse_args()
    started = time.monotonic()
    meta, split, rows = offline.split_of()
    facts = offline.position_facts(meta, split, rows)
    problems = offline.groups_are_disjoint(facts)
    checks = [{'name': 'groups_disjoint', 'ok': not problems, 'detail': 'no semantic family and no row in two '
               'fit groups (%d problems)' % len(problems)}]
    d01_result = json.loads((Path(args.d01_fit) / 'fit.json').read_bytes())
    if d01_result['registration'] != json.loads(json.dumps(offline.clear(d01.REGISTRATION))):
        raise RuntimeError('the D01 fit result was made under another registration')
    out = Path(args.output)
    out.mkdir(mode=0o700, exist_ok=False)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    if args.phase == 'fit':
        layers = [fit_layer(layer, facts, d01_record) for layer, d01_record in zip(offline.LAYERS, d01_result['layers'])]
        result = {'schema': 'R38-R8-D03-FIT-v1', 'node': 'D03', 'phase': 'fit', 'code_commit': args.code_commit,
                  'written_at_utc': stamp, 'splits_sha256': offline.PUBLISHED_SPLITS_SHA256, 'registration': REGISTRATION,
                  'd01_fit_code_commit': d01_result['code_commit'], 'checks': checks, 'layers': layers,
                  'chosen': {str(l['layer']): l['chosen_ratio'] for l in layers},
                  'seconds': time.monotonic() - started, 'promotion_eligible': False}
        (out / 'fit.json').write_text(offline.dump(result), encoding='utf-8', newline='\n')
        print(offline.dump({'chosen': result['chosen'], 'seconds': result['seconds']}))
        return 0 if not problems else 1
    fit_result = json.loads((Path(args.fit) / 'fit.json').read_bytes())
    if fit_result['registration'] != json.loads(json.dumps(offline.clear(REGISTRATION))):
        raise RuntimeError('the fit result was made under another registration')
    layers = [probe_layer(layer, facts, d01_record, record, out)
              for layer, d01_record, record in zip(offline.LAYERS, d01_result['layers'], fit_result['layers'])]
    same = all(abs(record['choice_value'] - fit_result['layers'][i]['ratios'][str(record['ridge_ratio'])]['choice_value'])
               < 1e-9 for i, record in enumerate(layers))
    checks.append({'name': 'probe_equals_registration', 'ok': same, 'detail': 'every coefficient of the probe equals '
                   'the sha256 of its fit record, the registration is the committed one and the cal selection value '
                   'was recomputed' + ('' if same else ' differently')})
    failed = [c['name'] for c in checks if not c['ok']]
    good = [str(l['layer']) for l in layers if l['verdict']['layer'] == 'GENERALIZES']
    positive, negative = summaries(layers)
    result = {'schema': 'R38-R8-D03-PROXY-v1', 'node': 'D03', 'phase': 'probe', 'status': STATUS,
              'code_commit': args.code_commit, 'fit_code_commit': fit_result['code_commit'], 'written_at_utc': stamp,
              'splits_sha256': offline.PUBLISHED_SPLITS_SHA256, 'registration': REGISTRATION, 'checks': checks,
              'checks_failed': failed, 'chosen': fit_result['chosen'],
              'positions': {g: offline.facts_summary(facts, g) for g in offline.GROUPS},
              'layers': layers, 'generalizes': good, 'fit_seconds': fit_result['seconds'],
              'seconds': time.monotonic() - started, 'positive_findings': positive, 'negative_findings': negative,
              'root_cause': ('not a failure: the expert map beats its controls on the later response positions of '
                             'unseen families at layers %s' % ', '.join(good)) if good else
                            'the per-expert coefficients do not add to the unconditional map on unseen families at '
                            'the later response positions, or the shuffled-id arms reach the same gain',
              'next_action': ('layers %s carry an expert-conditioned compensation to the compatible-arm record of B02'
                              % ', '.join(good)) if good else
                             'no D scheme passes its offline reading; D04 has no scheme to train (README D01-D04, rule 2)',
              'promotion_eligible': False}
    (out / 'proxy.json').write_text(offline.dump(result), encoding='utf-8', newline='\n')
    r8_common.write_experience(out / (EXPERIMENT + '.yaml'), experience_record(result, args.code_commit))
    print(offline.dump({'status': STATUS, 'generalizes': good, 'checks_failed': failed,
                        'verdicts': {str(l['layer']): l['verdict']['layer'] for l in layers}, 'seconds': result['seconds']}))
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
