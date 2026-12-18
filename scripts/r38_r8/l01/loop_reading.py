"""R38-R8 L01: the reading of the loop gate. CPU, standard library only.

Reads the terminal check batch and the six terminal training batches of L01 and applies the
registered selection: per module, the checkpoint with the lowest mean cross entropy of the cal
rows; a module whose cal loss does not fall below its start is not carried on. The change is
read row by row against the start of the same module, with a family bootstrap. The loop through
the shared path is compared with the direct correction and with the control L5 of equal
computation on the same cal rows. The development gate of A03 and the OFF pairing are a separate
generation step for a module that is carried on; nothing here is kept.

  python -I -B scripts/r38_r8/l01/loop_reading.py --check-version N --train-version N --output DIR --code-commit SHA
"""
import argparse
import datetime
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'a01', HERE.parents[0] / 'a02', HERE.parents[1],
           HERE.parents[1] / 'r38_r7', HERE.parents[1] / 'r38_r7' / 'a01'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

import loop_gate_worker as loop_worker  # noqa: E402

DIRECTIONS = r8_common.DIRECTIONS
MODULES = [loop_worker.name_of(arm, gate) for arm in loop_worker.ARMS for gate in loop_worker.GATES]
CARRIED, NONE = 'L01_MODULES_CARRY_ON', 'L01_NO_MODULE_IMPROVES_CAL'
EXPERIMENT = 'r38-r8-l01-loop-20261219'
BOOTSTRAP = {'resamples': 1000, 'seed': 20261218, 'unit': 'semantic family', 'level': 0.95}


def interval(values, families, spec=BOOTSTRAP):
    """The family bootstrap of a mean: families are drawn with replacement."""
    by_family = {}
    for value, family in zip(values, families):
        by_family.setdefault(family, []).append(value)
    names = sorted(by_family)
    rng, drawn = random.Random(spec['seed']), []
    for _ in range(spec['resamples']):
        pooled = [v for _ in names for v in by_family[rng.choice(names)]]
        drawn.append(sum(pooled) / len(pooled))
    drawn.sort()
    tail = (1 - spec['level']) / 2
    pick = lambda share: drawn[min(len(drawn) - 1, int(share * len(drawn)))]  # noqa: E731
    return {'lower': pick(tail), 'upper': pick(1 - tail)}


def paired(before, after, rows, families):
    """The row-paired change of the cal loss and its family bootstrap, by direction too."""
    change = [a - b for a, b in zip(after, before)]
    out = {'mean': sum(change) / len(change), 'interval': interval(change, families)}
    for d in DIRECTIONS:
        side = [c for c, row in zip(change, rows) if row['direction'] == d]
        out[d] = sum(side) / len(side) if side else 0.0
    return out


def chosen(probes):
    """The registered choice: among the checkpoints, the one with the lowest mean cal loss."""
    checkpoints = [p for p in probes if p['step'] in loop_worker.CHECKPOINTS]
    if not checkpoints:
        raise RuntimeError('no checkpoint probe')
    return min(checkpoints, key=lambda p: p['cal_loss'])


def module_record(name, receipt, rows, families):
    """One trained module: its gradient rule, its chosen checkpoint and its paired change."""
    start, best = receipt['probes'][0], chosen(receipt['probes'])
    change = paired(start['cal_row_losses'], best['cal_row_losses'], rows, families)
    return {'module': name, 'status': receipt['status'], 'bound': receipt['bound'],
            'gradient_rule': receipt['gradient_rule'], 'seconds': receipt['seconds'],
            'training_loss': {'first': receipt['history'][0]['loss'], 'last': receipt['history'][-1]['loss']},
            'checkpoints': [{'step': p['step'], 'cal_loss': p['cal_loss'], 'fit_probe_loss': p['fit_probe_loss'],
                             'cal_loss_by_direction': p['cal_loss_by_direction'],
                             'residual_rms_over_h1_rms': p['residual_rms_over_h1_rms'],
                             'mean_gate_on_response': p['mean_gate_on_response'],
                             'parameter_change': p['parameter_change']} for p in receipt['probes']],
            'chosen_step': best['step'], 'cal_change': change,
            'residual_rms_over_h1_rms': best['residual_rms_over_h1_rms'],
            'mean_gate_on_response': best['mean_gate_on_response'],
            'carried_on': change['mean'] < 0 and change['interval']['upper'] < 0,
            'identity': next(c['identity'] for c in receipt['checkpoints'] if c['step'] == best['step'])}


def between(first, second, rows, families):
    """The cal loss of the second module against the first at their chosen checkpoints."""
    a, b = chosen(first['probes']), chosen(second['probes'])
    return paired(a['cal_row_losses'], b['cal_row_losses'], rows, families)


def read(check_version, train_version, rows, families):
    """The check batch and every training batch, each through its terminal chain."""
    source, checked = r8_common.terminal(loop_worker.BATCHES['check'] % check_version)
    del source
    if checked['status'] != loop_worker.CHECK_STATUS:
        raise RuntimeError('the check batch did not complete')
    trained, problems = {}, []
    for name in MODULES:
        source, receipt = r8_common.terminal(loop_worker.BATCHES['train'] % (name, train_version))
        if receipt['status'] != loop_worker.TRAIN_STATUS or receipt['module'] != name:
            problems.append('%s did not complete' % name)
            continue
        if receipt['check_batch'] != loop_worker.BATCHES['check'] % check_version:
            problems.append('%s ran on another check batch' % name)
        if receipt['rows']['cal'] != [row['token_record_sha256'] for row in rows]:
            problems.append('%s read other cal rows' % name)
        trained[name] = module_record(name, receipt, rows, families)
    return checked, trained, problems


def summary(trained, receipts, rows, families):
    """What the modules say against each other: the loop against the direct correction and L5."""
    out = {'carried_on': sorted(name for name, record in trained.items() if record['carried_on'])}
    comparisons = {}
    for gate in loop_worker.GATES:
        for first, second in (('L5', 'shared'), ('direct', 'shared'), ('direct', 'L5')):
            a, b = loop_worker.name_of(first, gate), loop_worker.name_of(second, gate)
            if a in receipts and b in receipts:
                comparisons['%s_minus_%s_%s' % (second, first, gate)] = dict(
                    between(receipts[a], receipts[b], rows, families), **{'cal_loss': {
                        a: chosen(receipts[a]['probes'])['cal_loss'], b: chosen(receipts[b]['probes'])['cal_loss']}})
    out['cal_loss_second_minus_first'] = comparisons
    out['loop_adds_over_L5'] = {
        gate: comparisons['shared_minus_L5_%s' % gate]['mean'] < 0 and comparisons['shared_minus_L5_%s' % gate][
            'interval']['upper'] < 0 for gate in loop_worker.GATES if 'shared_minus_L5_%s' % gate in comparisons}
    return out


def findings(record):
    """The findings of the loop gate from its numbers."""
    check, modules, overview = record['check'], record['modules'], record['summary']
    positive = ['a fresh module of every arm and gate equals the base bitwise, and the base of the runtime is the '
                'plain path',
                'the gradient behaved as registered in %d of %d modules' % (
                    sum(m['gradient_rule']['gate_moves_from_step_2'] and m['gradient_rule']['adapter_at_step_1']
                        for m in modules.values()), len(modules))]
    negative = []
    for name, m in sorted(modules.items()):
        c = m['cal_change']
        negative.append('%s: chosen step %d, cal loss %+.4f against the start, family bootstrap [%+.4f, %+.4f], '
                        'my-zh %+.4f, zh-my %+.4f, residual %.4f of h1, gate %.3f, %s' % (
                            name, m['chosen_step'], c['mean'], c['interval']['lower'], c['interval']['upper'],
                            c['my-zh'], c['zh-my'], m['residual_rms_over_h1_rms'], m['mean_gate_on_response'],
                            'carried on' if m['carried_on'] else 'not carried on'))
    comparisons = overview['cal_loss_second_minus_first']
    negative += ['%s: %+.4f, family bootstrap [%+.4f, %+.4f]' % (
        name, c['mean'], c['interval']['lower'], c['interval']['upper']) for name, c in sorted(comparisons.items())]
    negative.append('seconds per row: %s' % json.dumps({k: round(v, 3) for k, v in check['seconds_per_row'].items()}))
    if overview['carried_on']:
        root = 'a gated correction at W15_16 lowers the cal loss of rows it was not trained on: %s' % (
            ', '.join(overview['carried_on']))
        action = ('the generation step runs for %s under the development gate of A03 with the OFF pairing; nothing '
                  'is kept before it' % ', '.join(overview['carried_on']))
    else:
        root = ('no gated correction at W15_16 lowers the cal loss of the cal rows by a family bootstrap below '
                'zero: the loop through the shared path, the direct correction and the control L5 alike')
        action = ('no module is carried on: the generation step does not run, L02 has no effective loop, and the '
                  'loop branch of this round ends here')
    return {'positive_findings': positive, 'negative_findings': negative, 'root_cause': root,
            'next_action': action}


def experience_record(record, code_commit):
    failed = record['checks_failed']
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': record['registration']['hypothesis'],
        'historical_basis': record['registration']['historical_difference'] + '. Rule: ' + record['registration'][
            'selection'],
        'code_commit': code_commit,
        'model_identity': 'K64 %s with a correction of at most %d trainable parameters at the blocks 15 and 16' % (
            record['model_sha256'][:16], record['check']['parameters']['trainable']),
        'data_identity': 'the A02 assignment %s: %d captured fit rows per direction to train, %d as the fit probe, '
                         '%d cal rows as the diagnostic group; no dev_probe row' % (
                             record['splits_sha256'], loop_worker.TRAIN_PER_DIRECTION, loop_worker.PROBE_PER_DIRECTION,
                             record['rows']['cal']),
        'actual_training_updates': loop_worker.UPDATES * len(record['modules']),
        'actual_training_tokens': record['training_tokens'] * max(1, len(record['modules'])),
        'checkpoint_identity': {name: m['identity'] for name, m in record['modules'].items()},
        'actual_generation': 'the smoke generation of the check batch only (8 tokens on one row)',
        'positive_findings': record['positive_findings'] if not failed else ['checks not passed: %s' % failed],
        'negative_findings': record['negative_findings'] + (['checks not passed: %s' % failed] if failed else []),
        'root_cause': record['root_cause'],
        'remaining_uncertainty': 'the window W15_16 and 32 updates only; the development gate of A03 and the OFF '
                                 'pairing are not run, so no module is kept or rejected on generation',
        'resource_usage': 'the check batch %d s and %d training batches (%d s in all) on the shared lease' % (
            record['check']['seconds'], len(record['modules']),
            sum(m['seconds'] for m in record['modules'].values())),
        'reuse_value': 'docs/research/r38-r8/results/L01/candidate.json holds every module with its checkpoints, '
                       'its paired change and the comparisons of the loop against L5',
        'next_action': record['next_action'],
        'scope': 'R38_R8_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY'}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--check-version', type=int, default=2)
    parser.add_argument('--train-version', type=int, default=1)
    parser.add_argument('--output', default=str(r8_common.RESULTS / 'L01'))
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    training, probed, cal, manifest = loop_worker.rows_of(1)
    del probed
    families = [row['semantic_family_id'] for row in cal]
    checked, trained, problems = read(args.check_version, args.train_version, cal, families)
    receipts = {}
    for name in MODULES:
        if name in trained:
            _, receipts[name] = r8_common.terminal(loop_worker.BATCHES['train'] % (name, args.train_version))
    checks = [{'name': 'six_terminal_batches', 'ok': not problems, 'detail': '; '.join(problems) or
               'the check batch and the six training batches are terminal on the registered plan'},
              {'name': 'fresh_module_equals_base', 'ok': all(checked['zero_module_equals_base'].values())
               and checked['base_equals_plain_path'], 'detail': 'every fresh module equals the base bitwise'},
              {'name': 'bound_shared', 'ok': all(m['bound'] == checked['residual_bound'] for m in trained.values()),
               'detail': 'every module trained with the bound of its check batch %g' % checked['residual_bound']}]
    failed = [c['name'] for c in checks if not c['ok']]
    overview = summary(trained, receipts, cal, families)
    record = {'schema': 'R38-R8-L01-CANDIDATE-v1', 'node': 'L01', 'written_at_utc':
              datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
              'code_commit': args.code_commit, 'status': CARRIED if overview['carried_on'] else NONE,
              'check_batch': loop_worker.BATCHES['check'] % args.check_version,
              'check': {k: checked[k] for k in ('zero_module_equals_base', 'base_equals_plain_path', 'state_statistics',
                                                 'residual_bound', 'two_updates', 'seconds_per_row',
                                                 'smoke_generation', 'seconds', 'parameters')},
              'modules': trained, 'summary': overview, 'registration': checked['registration'],
              'model_sha256': checked['model_sha256'], 'splits_sha256': loop_worker.PUBLISHED_SPLITS_SHA256,
              'dataset_sha256': manifest['train_sha256'],
              'rows': {'cal': len(cal), 'cal_families': len(set(families))},
              'training_tokens': sum(len(row['response_ids']) for row in training),
              'checks': checks, 'checks_failed': failed, 'promotion_eligible': False}
    record.update(findings(record))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'candidate.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(record, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / 'experience' / (EXPERIMENT + '.yaml'), experience_record(record, args.code_commit))
    print(json.dumps({'status': record['status'], 'carried_on': overview['carried_on'], 'checks_failed': failed,
                      'cal_change': {name: [round(m['cal_change']['mean'], 4), m['chosen_step']]
                                     for name, m in trained.items()},
                      'loop_adds_over_L5': overview['loop_adds_over_L5']}, indent=1))
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
