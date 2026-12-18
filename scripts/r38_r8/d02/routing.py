"""R38-R8 D02: the routing-conditioned low-rank map against its shuffled and unconditional controls.
CPU, numpy.

  python -I -B scripts/r38_r8/d02/routing.py fit   --output DIR --code-commit SHA --d01-fit DIR
  python -I -B scripts/r38_r8/d02/routing.py probe --output DIR --code-commit SHA --d01-fit DIR --fit FIT_DIR

The rank-8 map of D01 is frozen (the ridge ratio D01 chose per layer) and its eight channels are
gated by a linear read-out of six summary features of the S0 routing weights (concentration,
entropy, the top weight, two weight gaps and a log ratio). The gates are fitted on the fit rows
in closed form. Two controls stand beside the conditional map: the unconditional map of D01
(equal parameters up to 56 numbers) and the same gates fitted and read on features permuted
within each fit group, with three seeds. A shuffled arm that reaches the gain of the conditional
map shows that the routing information adds nothing.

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
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'd01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import conditioned  # noqa: E402
import offline  # noqa: E402
import proxy as d01  # noqa: E402
import r8_common  # noqa: E402

STATUS = 'R38_R8_D02_ROUTING_CONDITIONED_MAP_READ'
EXPERIMENT = 'r38-r8-d02-routing-conditioned-20261218'
DIRECTIONS = offline.DIRECTIONS
RANK = d01.PRIMARY
SEEDS = (20261218, 20261219, 20261220)
SHUFFLED = ['shuffled-%d' % seed for seed in SEEDS]
CONDITIONAL = 'conditional'
REGISTRATION = {
    'target': d01.REGISTRATION['target'],
    'features': 'six standardized summary features of the S0 routing weights of the position (%s); no teacher '
                'information, no answer, no future token' % ', '.join(conditioned.FEATURES),
    'layers': list(offline.LAYERS),
    'map': 'U (g * (V x)) with the rank-8 map of D01 frozen at the ridge ratio D01 chose for the layer and '
           'channel gates g = 1 + F A^T; A (8 x 6) by ridge regression on the fit rows, closed form',
    'ridge_ratios': list(conditioned.RIDGE_RATIOS),
    'fit_positions': 'all eight positions of every captured fit row',
    'choice': 'the ridge ratio with the lowest mean over the two directions of the family-mean error ratio of '
              'the conditional map on the cal response positions; a tie goes to the larger ratio',
    'controls': {'unconditional': 'the rank-8 map of D01: 32,768 parameters against 32,824 (+0.17 percent)',
                 'shuffled': 'the same gates fitted and read on features permuted within each fit group, '
                             'three seeds %s' % list(SEEDS)},
    'anchors': d01.REGISTRATION['anchors'],
    'error': d01.REGISTRATION['error'],
    'interval': offline.BOOTSTRAP,
    'later_response': d01.REGISTRATION['later_response'],
    'min_families': offline.MIN_FAMILIES,
    'tolerance': d01.REGISTRATION['tolerance'],
    'pass': 'per layer, on the dev_probe later-response positions of unseen families: in each direction the '
            'conditional map beats the zero compensation, the constant, the unconditional map and every '
            'shuffled arm by at least the gain tolerance with the family interval of each paired difference '
            'below zero; prompt and near-zero protection as in D01',
    'falsified': 'a shuffled arm reaches the gain of the conditional map over the unconditional map within '
                 'the tolerance, or the conditional map does not beat the unconditional map',
    'storage': 'the D01 sidecar plus 48 gate coefficients and 12 standardization numbers per layer',
    'no_scan': 'no ratio beyond the registered set and no other feature set is tried'}


def fit_map(x, dr, weights, facts, ratio, d01_ratio):
    """Everything the node fits at one layer: the frozen base and the gates of every arm."""
    fit = offline.select(facts, 'fit')
    w, gram, lam, constant, reduced = d01.maps(x, dr, fit, d01_ratio)
    down, up = reduced[RANK]
    base = offline.predict(x, down, up)
    feats = conditioned.standardize(conditioned.routing_features(weights), fit)
    d, e = (x @ down.T).astype(np.float64), (dr - base).astype(np.float64)
    arms = {CONDITIONAL: feats, **{name: conditioned.permuted(feats, facts, seed) for name, seed in zip(SHUFFLED, SEEDS)}}
    coefficients, gates_fit = {}, {}
    for name, F in arms.items():
        coefficients[name], _ = conditioned.gate_ridge(d[fit], e[fit], up, F[fit], ratio)
        gates_fit[name] = conditioned.gates(F[fit], coefficients[name])
    predictions = d01.predictions_of(x, dr, w, constant, reduced)
    predictions['unconditional'] = predictions.pop('low_rank_%d' % RANK)
    for name, F in arms.items():
        predictions[name] = conditioned.gated(x, down, up, conditioned.gates(F, coefficients[name]))
    return {'w': w, 'constant': constant, 'down': down, 'up': up, 'feats': feats, 'arms': arms,
            'coefficients': coefficients, 'gates_fit': gates_fit, 'predictions': predictions, 'base': base}


def arm_record(fitted):
    out = {}
    for name, A in fitted['coefficients'].items():
        g = fitted['gates_fit'][name]
        out[name] = {'coefficients_sha256': offline.sha256_array(A), 'norm': float(np.linalg.norm(A)),
                     'gate_on_fit': {'mean': g.mean(0).tolist(), 'std': g.std(0).tolist(), 'min': float(g.min()),
                                     'max': float(g.max())}}
    return out


def choice_value(facts, dr, predictions):
    return float(np.mean([offline.scores(dr, predictions, d01.response_positions(facts, 'cal', d), facts)
                          ['predictors'][CONDITIONAL]['family_mean_ratio'] for d in DIRECTIONS]))


def fit_layer(layer, facts, d01_record):
    data = offline.load(layer, facts)
    x, dr, weights = data['x'], data['dr'], data['weights']
    fit = offline.select(facts, 'fit')
    result = {'layer': int(layer), 'd01_ratio': d01_record['chosen_ratio'],
              'fit': offline.facts_summary(facts, 'fit'), 'cal': offline.facts_summary(facts, 'cal'),
              'features_on_fit': {'mean': conditioned.routing_features(weights[fit]).mean(0).tolist(),
                                  'std': conditioned.routing_features(weights[fit]).std(0).tolist()},
              'ratios': {}}
    for ratio in conditioned.RIDGE_RATIOS:
        fitted = fit_map(x, dr, weights, facts, ratio, d01_record['chosen_ratio'])
        result['ratios'][str(ratio)] = {
            'choice_value': choice_value(facts, dr, fitted['predictions']),
            'cal_response': {d: offline.scores(dr, fitted['predictions'], d01.response_positions(facts, 'cal', d), facts,
                                               ('zero', 'constant', 'unconditional') + tuple(SHUFFLED)) for d in DIRECTIONS},
            'fit_all': offline.scores(dr, fitted['predictions'], fit, facts, ('zero', 'constant', 'unconditional')),
            'arms': arm_record(fitted)}
    result['chosen_ratio'] = min(conditioned.RIDGE_RATIOS,
                                 key=lambda r: (round(result['ratios'][str(r)]['choice_value'], 12), -r))
    return result


def probe_layer(layer, facts, d01_record, record, out):
    data = offline.load(layer, facts)
    x, dr, student = data['x'], data['dr'], data['student']
    fitted = fit_map(x, dr, data['weights'], facts, record['chosen_ratio'], record['d01_ratio'])
    arms = arm_record(fitted)
    recorded = record.get('ratios', {}).get(str(record['chosen_ratio']), {}).get('arms')
    if recorded is None or {k: v['coefficients_sha256'] for k, v in arms.items()} != {
            k: v['coefficients_sha256'] for k, v in recorded.items()}:
        raise RuntimeError('the gates refitted in the probe are not the registered ones at layer %d' % layer)
    references = ('zero', 'constant', 'unconditional') + tuple(SHUFFLED)
    predictions = fitted['predictions']
    result = {'layer': int(layer), 'ridge_ratio': record['chosen_ratio'], 'd01_ratio': record['d01_ratio'],
              'arms': arms, 'choice_value': choice_value(facts, dr, predictions),
              'dev_probe': offline.by_subset(dr, predictions, facts, 'dev_probe', references=references),
              'fit': offline.by_subset(dr, predictions, facts, 'fit', references=references),
              'cal': offline.by_subset(dr, predictions, facts, 'cal', references=references),
              'dev_probe_positions': offline.facts_summary(facts, 'dev_probe'), 'near_zero': {}}
    quiet = offline.near_zero(dr, student)
    for d in DIRECTIONS:
        idx = offline.select(facts, 'dev_probe', 'later_response', d)
        inside = idx[quiet[idx]]
        result['near_zero']['later_response:%s' % d] = {
            'positions': int(len(inside)),
            ** {name: offline.perturbation(predictions[name], student, inside)
               for name in (CONDITIONAL, 'unconditional', 'constant')}}
    result['verdict'] = verdict(result)
    return result


def verdict(result):
    """The registered pass rule, direction by direction, then the status of the layer."""
    tol = REGISTRATION['tolerance']
    out = {'by_direction': {}}
    for d in DIRECTIONS:
        later = result['dev_probe']['later_response:%s' % d]
        p = later['predictors']
        averaged = later.get('families_averaged', later['families'])
        row = {'families': later['families'], 'families_averaged': averaged, 'positions': later['positions']}
        if averaged < offline.MIN_FAMILIES:
            row['status'] = 'INSUFFICIENT_EVIDENCE'
        else:
            gain = {name: p[name]['family_mean_ratio'] - p[CONDITIONAL]['family_mean_ratio'] for name in p}

            def beats(name):
                return gain[name] >= tol['gain_min'] and p[CONDITIONAL]['minus_' + name]['interval'][1] < 0
            quiet = result['near_zero']['later_response:%s' % d]
            checks = {'beats_zero': beats('zero'), 'beats_constant': beats('constant'),
                      'beats_unconditional': beats('unconditional'),
                      'beats_every_shuffled': all(beats(name) for name in SHUFFLED),
                      'prompt_protected': result['dev_probe']['prompt:%s' % d]['predictors'][CONDITIONAL]
                      ['family_mean_ratio'] - 1.0 <= tol['prompt_worse_than_zero_max'],
                      'near_zero_protected': quiet['positions'] == 0
                      or quiet[CONDITIONAL]['mean'] <= tol['near_zero_perturbation_max']}
            fit_gain = result['fit']['later_response:%s' % d]['predictors']['unconditional']['family_mean_ratio'] - \
                result['fit']['later_response:%s' % d]['predictors'][CONDITIONAL]['family_mean_ratio']
            shuffled_gain = {name: gain['unconditional'] - gain[name] for name in SHUFFLED}
            row.update(status='PASSES' if all(checks.values()) else 'FAILS', checks=checks,
                       gain_vs_zero=1.0 - p[CONDITIONAL]['family_mean_ratio'],
                       gain_vs_unconditional=gain['unconditional'],
                       gain_of_the_shuffled_arms_vs_unconditional=shuffled_gain,
                       gain_vs_unconditional_on_fit=fit_gain,
                       falsifying_signal=any(value >= gain['unconditional'] - tol['gain_min']
                                             for value in shuffled_gain.values()))
        out['by_direction'][d] = row
    states = [r['status'] for r in out['by_direction'].values()]
    out['layer'] = ('GENERALIZES' if all(s == 'PASSES' for s in states) else
                    'FAILS' if 'FAILS' in states else 'INSUFFICIENT_EVIDENCE')
    return out


def experience_record(result, code_commit):
    failed = result['checks_failed']
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'Gating the channels of the rank-8 map by summary features of the S0 routing lowers the '
                      'error on unseen families at the later response positions beyond what the unconditional '
                      'map reaches, and more than the same gates on shuffled features',
        'historical_basis': 'D01 on the same rows, layers and anchors; the R7 finding that expert-level adapters '
                            'did not pass the screen',
        'code_commit': code_commit,
        'model_identity': 'K64 Fusion S0 and K128 T0 through the R7 same-state capture %s; no model was loaded'
                          % offline.capture.BATCH,
        'data_identity': 'A01 v1 and the A02 assignment %s; fit, cal and dev_probe rows of the capture' % result['splits_sha256'],
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none (closed-form gates; listed by sha256 in the result)',
        'actual_generation': 'none',
        'positive_findings': result['positive_findings'] if not failed else ['checks not passed: %s' % failed],
        'negative_findings': result['negative_findings'] + (['checks not passed: %s' % failed] if failed else []),
        'root_cause': result['root_cause'],
        'remaining_uncertainty': 'the gates are linear in six summary features and sit on a frozen base; a nonlinear '
                                 'or jointly fitted condition is not excluded by this reading',
        'resource_usage': 'CPU only on the V100 with numpy: fit %s s, probe %s s; no GPU, no lease'
                          % (round(result['fit_seconds'], 1), round(result['seconds'], 1)),
        'reuse_value': 'scripts/r38_r8/d02/conditioned.py is the closed-form gate fit of D03 as well',
        'next_action': result['next_action'],
        'scope': 'R38_R8_OFFLINE_PROXY_ERROR_NOT_A_QUALITY_RESULT'}


def summaries(layers):
    positive, negative = [], []
    for l in layers:
        for d in DIRECTIONS:
            p = l['dev_probe']['later_response:%s' % d]['predictors']
            row = l['verdict']['by_direction'][d]
            positive.append('layer %d %s later response on dev_probe, family-mean error ratio: conditional %.4f, '
                            'unconditional %.4f, %s; %d families'
                            % (l['layer'], d, p[CONDITIONAL]['family_mean_ratio'], p['unconditional']['family_mean_ratio'],
                               ', '.join('%s %.4f' % (s, p[s]['family_mean_ratio']) for s in SHUFFLED),
                               l['dev_probe']['later_response:%s' % d]['families']))
            negative.append('layer %d %s: %s; gain vs unconditional %.4f, on fit %.4f, shuffled arms %s%s'
                            % (l['layer'], d, row['status'], row.get('gain_vs_unconditional', float('nan')),
                               row.get('gain_vs_unconditional_on_fit', float('nan')),
                               {s: round(v, 4) for s, v in row.get('gain_of_the_shuffled_arms_vs_unconditional', {}).items()},
                               '; falsifying signal' if row.get('falsifying_signal') else ''))
    return positive, negative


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
        result = {'schema': 'R38-R8-D02-FIT-v1', 'node': 'D02', 'phase': 'fit', 'code_commit': args.code_commit,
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
    checks.append({'name': 'probe_equals_registration', 'ok': same, 'detail': 'every gate of the probe equals the '
                   'sha256 of its fit record, the registration is the committed one and the cal selection value '
                   'was recomputed' + ('' if same else ' differently')})
    failed = [c['name'] for c in checks if not c['ok']]
    good = [str(l['layer']) for l in layers if l['verdict']['layer'] == 'GENERALIZES']
    positive, negative = summaries(layers)
    result = {'schema': 'R38-R8-D02-PROXY-v1', 'node': 'D02', 'phase': 'probe', 'status': STATUS,
              'code_commit': args.code_commit, 'fit_code_commit': fit_result['code_commit'], 'written_at_utc': stamp,
              'splits_sha256': offline.PUBLISHED_SPLITS_SHA256, 'registration': REGISTRATION, 'checks': checks,
              'checks_failed': failed, 'chosen': fit_result['chosen'],
              'positions': {g: offline.facts_summary(facts, g) for g in offline.GROUPS},
              'layers': layers, 'generalizes': good, 'fit_seconds': fit_result['seconds'],
              'seconds': time.monotonic() - started, 'positive_findings': positive, 'negative_findings': negative,
              'root_cause': ('not a failure: the conditional map beats its controls on the later response positions '
                             'of unseen families at layers %s' % ', '.join(good)) if good else
                            'the routing features do not add to the unconditional map on unseen families at the '
                            'later response positions, or the shuffled arms reach the same gain',
              'next_action': ('layers %s carry a conditioned compensation to the compatible-arm record of B02'
                              % ', '.join(good)) if good else
                             'D02 passes no layer to D04; D03 tests the per-expert coefficient map on the same rows',
              'promotion_eligible': False}
    (out / 'proxy.json').write_text(offline.dump(result), encoding='utf-8', newline='\n')
    r8_common.write_experience(out / (EXPERIMENT + '.yaml'), experience_record(result, args.code_commit))
    print(offline.dump({'status': STATUS, 'generalizes': good, 'checks_failed': failed,
                        'verdicts': {str(l['layer']): l['verdict']['layer'] for l in layers}, 'seconds': result['seconds']}))
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
