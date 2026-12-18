"""R38-R8 D01: the shared low-rank map of the routed difference against three anchors. CPU, numpy.

  python -I -B scripts/r38_r8/d01/proxy.py fit   --output DIR --code-commit SHA
  python -I -B scripts/r38_r8/d01/proxy.py probe --output DIR --code-commit SHA --fit FIT_DIR

On the fit rows of the A02 split a rank-8 map U(Vx) of the state x to the routed difference
routed_T0(x) - routed_S0(x) is fitted at layers 3, 8, 15 and 31 by reduced-rank ridge regression.
Three anchors stand beside it: the zero compensation, a constant (the mean difference of the fit
positions) and the full linear ridge map of R32 I16. The ridge ratio is chosen on the cal rows.
The fit phase never touches a dev_probe position; the probe phase reads them once, after the fit
result exists, and judges every layer there.

The registration below was fixed before any dev_probe value was read (README D01-D04, rule 1).

The probe was read twice. The first output (sha256 f92d5590ad5b8762c89a9e327f08c1327be5165a73df892d2e230cb7b6826619,
kept on the host as r8-d01-probe-first) held ill-conditioned family ratios in cells where a
family's only position has a zero target (the first-response cells of dev_probe): the ratio of a
family is residual over target and that target was zero. A family floor was added (offline
.FAMILY_FLOOR) and the probe was read again with the same maps, chosen before both reads. The
judged later-response cells are the same in both outputs; the note is repeated in the result.
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import offline  # noqa: E402
import r8_common  # noqa: E402

STATUS = 'R38_R8_D01_SHARED_LOW_RANK_MAP_READ'
EXPERIMENT = 'r38-r8-d01-shared-low-rank-20261218'
DIRECTIONS = offline.DIRECTIONS
RANKS = (4, 8, 16)
RATIOS = (1e-4, 1e-3, 1e-2)
PRIMARY = 8
REGISTRATION = {
    'target': 'dr(x) = routed_T0(x) - routed_S0(x) on the S0 state x of the same layer; the shared-expert '
              'difference is accounted apart and is not fitted',
    'features': 'x only; no teacher mask, no answer, no future token',
    'layers': list(offline.LAYERS),
    'map': 'U (V x), V 2048 -> r and U r -> 2048, without an intercept, fitted by reduced-rank ridge regression',
    'candidate_rank': PRIMARY,
    'neighbour_ranks': [r for r in RANKS if r != PRIMARY],
    'neighbour_rule': 'reported at the chosen ratio on every subset; never selected',
    'ridge_ratios': list(RATIOS),
    'fit_positions': 'all eight positions of every captured fit row',
    'choice': 'the ridge ratio with the lowest mean over the two directions of the family-mean error ratio of '
              'the rank-8 map on the cal response positions; a tie goes to the larger ratio',
    'anchors': {'zero': 'no compensation: error ratio 1 by construction',
                'constant': 'the mean difference of the fit positions, added at every position',
                'linear': 'the full ridge map of the chosen ratio (R32 I16: a ridge-fit linear update on '
                          'identical student states)'},
    'error': 'sum of squared residuals over sum of squared targets of a subset; the family mean is the '
             'unweighted mean of that ratio over semantic families',
    'interval': offline.BOOTSTRAP,
    'later_response': 'the three response-predicting positions after the first one; a layer is judged there',
    'min_families': offline.MIN_FAMILIES,
    'tolerance': {'gain_min': 1e-3,
                  'prompt_worse_than_zero_max': 1e-2,
                  'near_zero_perturbation_max': 1e-2,
                  'near_zero_rule': 'a target norm below %g of the student routed norm' % offline.NEAR_ZERO,
                  'capture_noise_ratio': offline.CAPTURE_NOISE},
    'pass': 'per layer, on the dev_probe later-response positions of unseen families: in each direction the '
            'family-mean error ratio of the rank-8 map is below that of the zero compensation and of the '
            'constant by at least the gain tolerance, the family interval of each paired difference lying '
            'below zero, with at least the minimum number of families; the prompt positions are at most '
            '1 percent worse than zero; the mean perturbation of the near-zero positions is at most 1 percent',
    'falsified': 'a gain on the fit rows or at the prompt positions that is absent on the later response '
                 'positions of a direction, or a loss there',
    'storage': 'float16: 2 x 2048 x r x 2 bytes per layer; rank 8 is 65,536 bytes a layer, 262,144 for four',
    'history': 'R32 I16: a ridge-fit linear update left 9.89 and 10.14 percent error on its fit sources and '
               '97.28 and 100.74 percent on its holdout sources; a fit gain means nothing without holdout '
               'families and a causal prefix dedup. The A02 split keeps every linked row in one group.',
    'no_scan': 'no rank or ratio beyond the registered sets is tried'}
NOTE = ('the dev_probe rows were read twice: the first output (sha256 f92d5590ad5b8762c89a9e327f08c1327be5165a73df892d2e230cb7b6826619, '
        'kept on the host) held ill-conditioned family ratios where a family has a single position of zero target; '
        'a family floor (%g of the energy of one mean position) was added and the rows were read again with the '
        'same registered maps' % offline.FAMILY_FLOOR)


def response_positions(facts, group, direction):
    mask = (facts['group'] == group) & (facts['direction'] == direction) & (facts['cls'] != 'prompt')
    return np.nonzero(mask)[0]


def maps(x, dr, fit, ratio):
    """The ridge map of one ratio and its rank-r reductions, fitted on the fit positions."""
    xf, yf = x[fit].astype(np.float64), dr[fit].astype(np.float64)
    w, gram, lam = offline.ridge(xf, yf, ratio)
    basis = offline.reduced_basis(w, gram, lam)
    return w, gram, lam, yf.mean(0), {rank: offline.truncate(*basis, rank) for rank in RANKS}


def predictions_of(x, dr, w, constant, reduced):
    out = {'zero': None, 'constant': np.broadcast_to(constant, dr.shape).astype(np.float32),
           'linear': (x @ w.T).astype(np.float32)}
    for rank, (down, up) in reduced.items():
        out['low_rank_%d' % rank] = offline.predict(x, down, up).astype(np.float32)
    return out


def choice_value(facts, dr, predictions):
    """The registered selection value on the cal response positions."""
    return float(np.mean([offline.scores(dr, predictions, response_positions(facts, 'cal', d), facts)
                          ['predictors']['low_rank_%d' % PRIMARY]['family_mean_ratio'] for d in DIRECTIONS]))


def fit_layer(layer, facts):
    data = offline.load(layer, facts)
    x, dr = data['x'], data['dr']
    fit = offline.select(facts, 'fit')
    yf = dr[fit].astype(np.float64)
    energy = np.linalg.svd(yf, compute_uv=False) ** 2
    result = {'layer': int(layer), 'fit': offline.facts_summary(facts, 'fit'), 'cal': offline.facts_summary(facts, 'cal'),
              'target_on_fit': {'positions': int(len(fit)), 'norm2_mean': float(energy.sum() / len(fit)),
                                'effective_rank': float(np.exp(-(energy / energy.sum() * np.log(energy / energy.sum())).sum())),
                                'energy_of_the_top_r_singular_directions': {str(r): float(energy[:r].sum() / energy.sum())
                                                                            for r in (1, 2, 4, 8, 16, 32, 64)}},
              'ratios': {}}
    for ratio in RATIOS:
        w, gram, lam, constant, reduced = maps(x, dr, fit, ratio)
        predictions = predictions_of(x, dr, w, constant, reduced)
        result['ratios'][str(ratio)] = {
            'lambda': lam, 'choice_value': choice_value(facts, dr, predictions),
            'constant_share_of_target_energy': float(len(fit) * (constant ** 2).sum() / energy.sum()),
            'cal_response': {d: offline.scores(dr, predictions, response_positions(facts, 'cal', d), facts) for d in DIRECTIONS},
            'fit_all': offline.scores(dr, predictions, fit, facts),
            'map_effective_rank': {'linear': offline.effective_rank(w),
                                   ** {'low_rank_%d' % rank: offline.effective_rank(up @ down)
                                       for rank, (down, up) in reduced.items()}},
            'weights_sha256': {'low_rank_%d' % rank: {'down': offline.sha256_array(down), 'up': offline.sha256_array(up)}
                               for rank, (down, up) in reduced.items()}}
    chosen = min(RATIOS, key=lambda r: (round(result['ratios'][str(r)]['choice_value'], 12), -r))
    result['chosen_ratio'] = chosen
    return result


def probe_layer(layer, facts, record, out):
    data = offline.load(layer, facts)
    x, dr, student = data['x'], data['dr'], data['student']
    fit = offline.select(facts, 'fit')
    ratio = record['chosen_ratio']
    w, gram, lam, constant, reduced = maps(x, dr, fit, ratio)
    weights = {'low_rank_%d' % rank: {'down': offline.sha256_array(down), 'up': offline.sha256_array(up)}
               for rank, (down, up) in reduced.items()}
    if weights != record['ratios'].get(str(ratio), {}).get('weights_sha256'):
        raise RuntimeError('the map refitted in the probe is not the registered one at layer %d' % layer)
    predictions = predictions_of(x, dr, w, constant, reduced)
    name = 'layer-%02d-rank%d-fp16.npz' % (layer, PRIMARY)
    down, up = reduced[PRIMARY]
    np.savez(out / name, down=down.astype(np.float16), up=up.astype(np.float16))
    result = {'layer': int(layer), 'ridge_ratio': ratio, 'lambda': lam, 'weights_sha256': weights,
              'choice_value': choice_value(facts, dr, predictions),
              'sidecar': {'file': name, 'sha256': r8_common.sha256_file(out / name),
                          'bytes': 2 * offline.WIDTH * PRIMARY * 2,
                          'roundtrip_relative_difference': float(np.abs(
                              (up.astype(np.float16).astype(np.float64) @ down.astype(np.float16).astype(np.float64))
                              - up @ down).max() / np.abs(up @ down).max())},
              'dev_probe': offline.by_subset(dr, predictions, facts, 'dev_probe'),
              'fit': offline.by_subset(dr, predictions, facts, 'fit'),
              'cal': offline.by_subset(dr, predictions, facts, 'cal'),
              'dev_probe_positions': offline.facts_summary(facts, 'dev_probe'),
              'near_zero': {}}
    quiet = offline.near_zero(dr, student)
    for cls in offline.CLASSES:
        for d in DIRECTIONS:
            idx = offline.select(facts, 'dev_probe', cls, d)
            inside = idx[quiet[idx]]
            result['near_zero']['%s:%s' % (cls, d)] = {
                'positions': int(len(inside)),
                ** {name: offline.perturbation(predictions[name], student, inside)
                   for name in ('low_rank_%d' % PRIMARY, 'constant', 'linear')}}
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
            gain_zero = 1.0 - p['low_rank_%d' % PRIMARY]['family_mean_ratio']
            gain_constant = p['constant']['family_mean_ratio'] - p['low_rank_%d' % PRIMARY]['family_mean_ratio']
            quiet = result['near_zero']['later_response:%s' % d]
            checks = {
                'beats_zero': gain_zero >= tol['gain_min'] and p['low_rank_%d' % PRIMARY]['minus_zero']['interval'][1] < 0,
                'beats_constant': gain_constant >= tol['gain_min']
                and p['low_rank_%d' % PRIMARY]['minus_constant']['interval'][1] < 0,
                'prompt_protected': result['dev_probe']['prompt:%s' % d]['predictors']['low_rank_%d' % PRIMARY]
                ['family_mean_ratio'] - 1.0 <= tol['prompt_worse_than_zero_max'],
                'near_zero_protected': quiet['positions'] == 0
                or quiet['low_rank_%d' % PRIMARY]['mean'] <= tol['near_zero_perturbation_max']}
            fit_gain = 1.0 - result['fit']['later_response:%s' % d]['predictors']['low_rank_%d' % PRIMARY]['family_mean_ratio']
            prompt_gain = 1.0 - result['dev_probe']['prompt:%s' % d]['predictors']['low_rank_%d' % PRIMARY]['family_mean_ratio']
            row.update(status='PASSES' if all(checks.values()) else 'FAILS', checks=checks,
                       gain_vs_zero=gain_zero, gain_vs_constant=gain_constant, gain_on_fit_later_response=fit_gain,
                       gain_on_dev_probe_prompt=prompt_gain,
                       falsifying_signal=gain_zero < tol['gain_min'] and (
                           fit_gain >= tol['gain_min'] or prompt_gain >= tol['gain_min']))
        out['by_direction'][d] = row
    states = [r['status'] for r in out['by_direction'].values()]
    out['layer'] = ('GENERALIZES' if all(s == 'PASSES' for s in states) else
                    'FAILS' if 'FAILS' in states else 'INSUFFICIENT_EVIDENCE')
    return out


def experience_record(result, code_commit):
    failed = result['checks_failed']
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'A rank-8 map of the MoE input state predicts the routed difference of the two models '
                      'on semantic families it was not fitted on, at the later response positions, in both directions',
        'historical_basis': 'R32 I16 (a ridge-fit linear update held 97 to 100 percent error on holdout sources) '
                            'and the same-state capture of R7 audited by A01',
        'code_commit': code_commit,
        'model_identity': 'K64 Fusion S0 and K128 T0 through the R7 same-state capture %s; no model was loaded'
                          % offline.capture.BATCH,
        'data_identity': 'A01 v1 and the A02 assignment %s; fit, cal and dev_probe rows of the capture' % result['splits_sha256'],
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': 'none (closed-form maps; the rank-8 sidecars are listed by sha256 in the result)',
        'actual_generation': 'none',
        'positive_findings': result['positive_findings'] if not failed else ['checks not passed: %s' % failed],
        'negative_findings': result['negative_findings'] + (['checks not passed: %s' % failed] if failed else []),
        'root_cause': result['root_cause'],
        'remaining_uncertainty': 'one state per layer, the S0 state: a compensation at an early layer changes the '
                                 'later states, and D04 refits the teacher targets there; an offline error is not a '
                                 'translation gain',
        'resource_usage': 'CPU only on the V100 with numpy: fit %s s, probe %s s; no GPU, no lease'
                          % (round(result['fit_seconds'], 1), round(result['seconds'], 1)),
        'reuse_value': 'scripts/r38_r8/d01/offline.py is the harness of D02 and D03 (same rows, layers, loss, budget and anchors)',
        'next_action': result['next_action'],
        'scope': 'R38_R8_OFFLINE_PROXY_ERROR_NOT_A_QUALITY_RESULT'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='phase', required=True)
    for name in ('fit', 'probe'):
        p = sub.add_parser(name)
        p.add_argument('--output', required=True, help='a new directory')
        p.add_argument('--code-commit', required=True)
        if name == 'probe':
            p.add_argument('--fit', required=True, help='the directory of the fit phase')
    args = parser.parse_args()
    started = time.monotonic()
    meta, split, rows = offline.split_of()
    facts = offline.position_facts(meta, split, rows)
    problems = offline.groups_are_disjoint(facts)
    checks = [{'name': 'groups_disjoint', 'ok': not problems, 'detail': 'no semantic family and no row in two '
               'fit groups (%d problems)' % len(problems)}]
    out = Path(args.output)
    out.mkdir(mode=0o700, exist_ok=False)
    if args.phase == 'fit':
        layers = [fit_layer(layer, facts) for layer in offline.LAYERS]
        result = {'schema': 'R38-R8-D01-FIT-v1', 'node': 'D01', 'phase': 'fit', 'code_commit': args.code_commit,
                  'written_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                  'splits_sha256': offline.PUBLISHED_SPLITS_SHA256, 'registration': REGISTRATION, 'checks': checks,
                  'positions': {g: offline.facts_summary(facts, g) for g in offline.GROUPS}, 'layers': layers,
                  'chosen': {str(l['layer']): l['chosen_ratio'] for l in layers},
                  'seconds': time.monotonic() - started, 'promotion_eligible': False}
        (out / 'fit.json').write_text(offline.dump(result), encoding='utf-8', newline='\n')
        print(offline.dump({'chosen': result['chosen'], 'seconds': result['seconds'],
                            'target': {str(l['layer']): l['target_on_fit'] for l in layers}}))
        return 0 if not problems else 1
    fit_result = json.loads((Path(args.fit) / 'fit.json').read_bytes())
    if fit_result['registration'] != json.loads(json.dumps(offline.clear(REGISTRATION))):
        raise RuntimeError('the fit result was made under another registration')
    layers = [probe_layer(layer, facts, record, out) for layer, record in zip(offline.LAYERS, fit_result['layers'])]
    same = all(abs(record['choice_value'] - fit_result['layers'][i]['ratios'][str(record['ridge_ratio'])]['choice_value'])
               < 1e-9 for i, record in enumerate(layers))
    checks.append({'name': 'probe_equals_registration', 'ok': same, 'detail': 'every map of the probe equals the '
                   'sha256 of its fit record, the registration is the committed one and the cal selection value '
                   'was recomputed' + ('' if same else ' differently')})
    later = {(l['layer'], d): l['dev_probe']['later_response:%s' % d]['predictors'] for l in layers for d in DIRECTIONS}
    positive, negative = [], []
    for l in layers:
        for d in DIRECTIONS:
            p = later[(l['layer'], d)]
            positive.append('layer %d %s later response on dev_probe: family-mean error ratio %.4f for rank 8 '
                            '(zero 1, constant %.4f, linear %.4f); %d families'
                            % (l['layer'], d, p['low_rank_8']['family_mean_ratio'], p['constant']['family_mean_ratio'],
                               p['linear']['family_mean_ratio'], l['dev_probe']['later_response:%s' % d]['families']))
            negative.append('layer %d %s: %s; gain vs zero %.4f, gain on fit %.4f, gain at prompt %.4f'
                            % (l['layer'], d, l['verdict']['by_direction'][d]['status'],
                               l['verdict']['by_direction'][d].get('gain_vs_zero', float('nan')),
                               l['verdict']['by_direction'][d].get('gain_on_fit_later_response', float('nan')),
                               l['verdict']['by_direction'][d].get('gain_on_dev_probe_prompt', float('nan'))))
    negative.append(NOTE)
    failed = [c['name'] for c in checks if not c['ok']]
    good = [str(l['layer']) for l in layers if l['verdict']['layer'] == 'GENERALIZES']
    result = {'schema': 'R38-R8-D01-PROXY-v1', 'node': 'D01', 'phase': 'probe', 'status': STATUS,
              'code_commit': args.code_commit, 'fit_code_commit': fit_result['code_commit'],
              'written_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
              'splits_sha256': offline.PUBLISHED_SPLITS_SHA256, 'registration': REGISTRATION, 'checks': checks,
              'checks_failed': failed, 'chosen': fit_result['chosen'],
              'positions': {g: offline.facts_summary(facts, g) for g in offline.GROUPS},
              'layers': layers, 'generalizes': good, 'note': NOTE,
              'fit_seconds': fit_result['seconds'], 'seconds': time.monotonic() - started,
              'positive_findings': positive, 'negative_findings': negative,
              'root_cause': ('not a failure: the rank-8 map beats the zero compensation and the constant on the '
                             'later response positions of unseen families at layers %s' % ', '.join(good)) if good else
                            'the rank-8 map of x does not predict the routed difference on unseen families at the '
                            'later response positions; a fit gain is not a gain',
              'next_action': ('layers %s enter the compatible-arm record of B02; D04 trains the compensation there'
                              % ', '.join(good)) if good else
                             'no layer enters D04 from D01; D02 and D03 test the conditional maps on the same rows',
              'promotion_eligible': False}
    (out / 'proxy.json').write_text(offline.dump(result), encoding='utf-8', newline='\n')
    r8_common.write_experience(out / (EXPERIMENT + '.yaml'), experience_record(result, args.code_commit))
    print(offline.dump({'status': STATUS, 'generalizes': good, 'checks_failed': failed,
                        'verdicts': {str(l['layer']): l['verdict']['layer'] for l in layers}, 'seconds': result['seconds']}))
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
