"""R38-R8 L01: the reading of the generation step. CPU, standard library only.

Reads the smoke and the terminal shards of every pass of the registered plan (screen_worker.PLAN)
and applies what was registered before the first shard ran:

  the OFF pairing of every arm reproduces the base generation of each row token for token, in
    the reverse order; where it does not, the screens are a technical failure and are not read;
  a module that generates the tokens of the base on all 64 rows has no effect on the generation
    and is no candidate;
  a module that changes tokens is read against the base: the paired chrF++ of every direction
    with its family bootstrap. The mechanical step of R7-GATE-v1 asks that neither direction is
    negative; a module that passes it goes to the authored semantic review, which is not this
    script.

Nothing is kept here, and no row of the screen is an independent evaluation.

  python -I -B scripts/r38_r8/l01/screen_reading.py [--train-version N] [--version N] [--smoke-version N]
          [--shard PHASE:MODULE:INDEX=VERSION ...] [--output DIR] --code-commit SHA
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'a01', HERE.parents[0] / 'a02', HERE.parents[1],
           HERE.parents[1] / 'r38_r7'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

import loop_gate_worker as loop_worker  # noqa: E402
import loop_reading  # noqa: E402
import screen_worker as screen  # noqa: E402

NODE = 'L01'
EXPERIMENT = 'r38-r8-l01-screen-20261219'
SCREEN, OFF, SMOKE = screen.SCREEN, screen.OFF, screen.SMOKE
FAILED = 'L01_SCREEN_OFF_PAIRING_FAILED'
NO_CHANGE = 'L01_NO_MODULE_CHANGES_GENERATION'
NO_PASS = 'L01_NO_MODULE_PASSES_SCREEN_MECHANICAL'
REVIEW = 'L01_MODULES_TO_SEMANTIC_REVIEW'
STATUSES = (FAILED, NO_CHANGE, NO_PASS, REVIEW)
SCOPES = {FAILED: 'R38_R8_TECHNICAL_FAILURE_NOT_A_NEGATIVE_RESULT'}
DIRECTIONS = r8_common.DIRECTIONS
ARTIFACT = 'screen.json'


def shard_name(phase, module, index, version, overrides):
    """The identity of a shard: the version of the plan, or the one named for this shard."""
    return screen.batch_name(phase, module, index, overrides.get('%s:%s:%d' % (phase, module, index), version))


def problems(receipt, phase, module, index, name, training, base):
    """What a shard receipt must say to belong to the plan; empty when it does."""
    out = []
    if (receipt.get('batch'), receipt.get('phase'), receipt.get('shard'), receipt.get('shards')) != (
            name, phase, index, screen.SHARDS):
        out.append('identity')
    if receipt.get('status') != screen.STATUS[phase]:
        out.append('status')
    if receipt.get('order') != ('reverse' if phase == OFF else 'panel'):
        out.append('order')
    if phase == SCREEN and receipt.get('module') != module:
        out.append('module')
    if phase == OFF and (receipt.get('pairing_of') != module or receipt.get('module') is not None):
        out.append('pairing')
    if receipt.get('decoder') != 'full_prefix' or receipt.get('grouped_experts') is not True:
        out.append('decoder')
    if receipt.get('model_sha256') != r8_common.MODEL_SHA256:
        out.append('model')
    if receipt.get('panel_sha256') != base['panel_sha256'] or (receipt.get('base') or {}).get(
            'receipt_sha256') != base['receipt_sha256']:
        out.append('base')
    identity = receipt.get('module_identity') or {}
    if (identity.get('train_batch'), identity.get('checkpoint_sha256'), identity.get('identity')) != (
            training['batch'], training['checkpoint_sha256'], training['identity']):
        out.append('checkpoint')
    if phase == OFF and (identity.get('off') or {}).get('output_projection') != 'zero':
        out.append('off')
    lines = receipt.get('rows') or []
    if receipt.get('row_keys') != [line['token_record_sha256'] for line in lines]:
        out.append('row_keys')
    if any(line['identical_to_base'] != (line['generated_ids_sha256'] == line['base_generated_ids_sha256'])
           for line in lines):
        out.append('identical')
    if receipt.get('identical') != sum(line['identical_to_base'] for line in lines) or receipt.get(
            'changed') != len(lines) - sum(line['identical_to_base'] for line in lines):
        out.append('counts')
    return out


def assemble(shards, phase, base_keys):
    """The 64 lines of a pass in the order of its rows: the screen rows exactly once, reversed for the pairing."""
    lines = [line for shard in shards for line in shard['rows']]
    expected = list(base_keys) if phase == SCREEN else list(base_keys)[::-1]
    if [line['token_record_sha256'] for line in lines] != expected:
        raise RuntimeError('the shards of the pass do not hold the screen rows in their order')
    return lines


def side(lines, deltas):
    """The paired chrF++ of a subset of the rows with its family bootstrap."""
    return {'rows': len(lines), 'changed': sum(not line['identical_to_base'] for line in lines),
            'mean_paired_delta': sum(deltas) / len(deltas),
            'interval': loop_reading.interval(deltas, [line['family'] for line in lines]),
            'improved': sum(value > 0 for value in deltas), 'worsened': sum(value < 0 for value in deltas),
            'same_score': sum(value == 0 for value in deltas)}


def read_module(lines):
    """A module against the base on its 64 rows: the rows whose tokens change and the paired chrF++."""
    deltas = [line['chrfpp'] - line['base_chrfpp'] for line in lines]
    changed = [line for line in lines if not line['identical_to_base']]

    def where(test):
        return side([line for line in lines if test(line)], [v for line, v in zip(lines, deltas) if test(line)])

    by_direction = {d: where(lambda line, d=d: line['direction'] == d) for d in DIRECTIONS}
    return {'rows': len(lines), 'identical': len(lines) - len(changed), 'changed': len(changed),
            'changed_rows': [line['token_record_sha256'] for line in changed],
            'changed_by_direction': {d: item['changed'] for d, item in by_direction.items()},
            'eos': sum(line['eos'] for line in lines), 'capped': sum(line['capped'] for line in lines),
            'generated_tokens': sum(line['generated_tokens'] for line in lines),
            'mean_paired_delta': sum(deltas) / len(deltas),
            'interval': loop_reading.interval(deltas, [line['family'] for line in lines]),
            'by_direction': by_direction,
            'by_panel': {name: where(lambda line, name=name: line['panel'] == name)
                         for name in sorted({line['panel'] for line in lines})},
            'no_effect': not changed,
            'mechanical_pass': bool(changed) and all(item['mean_paired_delta'] >= 0
                                                     for item in by_direction.values())}


def decide(modules, pairing):
    """The registered reading. A failed pairing comes first: the screens are not read after it."""
    if not all(item['holds'] for item in pairing.values()):
        return FAILED
    if all(item['no_effect'] for item in modules.values()):
        return NO_CHANGE
    if not any(item['mechanical_pass'] for item in modules.values()):
        return NO_PASS
    return REVIEW


def collect(version, overrides, train_version, smoke_version):
    """The smoke, the base, the training batches and every shard of the plan, each through its terminal chain."""
    source, base = r8_common.terminal(screen.BASE)
    base = {'batch': screen.BASE, 'receipt_sha256': r8_common.sha256_file(source / 'worker_receipt.json'),
            'source_commit': base['source_commit'], 'panel_sha256': base['panel_sha256'],
            'row_keys': base['row_keys'], 'model_sha256': base['model_sha256']}
    del source
    if base['model_sha256'] != r8_common.MODEL_SHA256:
        raise RuntimeError('the base batch ran another model')
    _, smoke = r8_common.terminal(screen.batch_name(SMOKE, screen.SCREENED[0], 0, smoke_version))
    if smoke['status'] != screen.STATUS[SMOKE] or smoke['off_equals_base'] is not True:
        raise RuntimeError('the smoke batch did not end with the OFF of every arm equal to the base')
    candidate = json.loads((r8_common.RESULTS / NODE / 'candidate.json').read_bytes())
    training = {}
    for module in screen.SCREENED:
        _, receipt = r8_common.terminal(loop_worker.BATCHES['train'] % (module, train_version))
        kept = [item for item in receipt['checkpoints'] if item['step'] == candidate['modules'][module]['chosen_step']]
        if len(kept) != 1:
            raise RuntimeError('%s: the training batch does not hold the chosen checkpoint' % module)
        training[module] = {'batch': receipt['batch'], 'checkpoint_sha256': kept[0]['sha256'],
                            'identity': kept[0]['identity']}
    passes, modules, modules_rows, pairing = {}, {}, {}, {}
    for phase, module in screen.PLAN:
        shards, names = [], []
        for index in range(screen.SHARDS):
            name = shard_name(phase, module, index, version, overrides)
            chain = r8_common.chain(name) or {}
            _, receipt = r8_common.terminal(name)
            found = problems(receipt, phase, module, index, name, training[module], base)
            if found:
                raise RuntimeError('%s: the receipt fails its checks %s' % (name, sorted(set(found))))
            shards.append(receipt)
            names.append({'batch': name, 'worker_receipt_sha256': chain.get('worker_receipt_sha256'),
                          'source_commit': receipt['source_commit'], 'seconds': receipt['seconds'],
                          'memory': receipt['memory'], 'cal_change': receipt['module_identity'].get('cal_change')})
        lines = assemble(shards, phase, base['row_keys'])
        key = module if phase == SCREEN else loop_worker.parse(module)[0]
        passes[key + ':' + phase] = {'module': module, 'phase': phase, 'order': shards[0]['order'],
                                     'rows': len(lines), 'shards': names,
                                     'seconds': sum(item['seconds'] for item in names)}
        if phase == SCREEN:
            modules_rows[module] = lines
            modules[module] = dict(read_module(lines), arm=loop_worker.parse(module)[0],
                                   identity=training[module]['identity'],
                                   cal_change=candidate['modules'][module]['cal_change']['mean'])
        else:
            pairing[key] = {'pairs': [m for m in screen.SCREENED if loop_worker.parse(m)[0] == key],
                            'rows': len(lines), 'identical': sum(line['identical_to_base'] for line in lines),
                            'changed_rows': [line['token_record_sha256'] for line in lines
                                             if not line['identical_to_base']],
                            'seconds': sum(item['seconds'] for item in names)}
            pairing[key]['holds'] = pairing[key]['identical'] == len(lines)
    screened = [module for phase, module in screen.PLAN if phase == SCREEN]
    return {'smoke': {'batch': smoke['batch'], 'off_equals_base': smoke['off_equals_base'],
                      'on_equals_base': {name: item['on_equals_base'] for name, item in smoke['modules'].items()}},
            'base': base, 'training': training, 'passes': passes, 'modules': modules, 'off_pairing': pairing,
            'families': len({line['family'] for line in modules_rows[screened[0]]}),
            'registration': screen.REGISTRATION}


def findings(record):
    """The findings of the generation step from its numbers."""
    modules, pairing, status = record['modules'], record['off_pairing'], record['status']
    positive = []
    negative = []
    held = sorted(arm for arm, item in pairing.items() if item['holds'])
    if held:
        positive.append('the OFF pairing of the arms %s reproduces the base generation of the %d screen rows token '
                        'for token, in the reverse order' % (', '.join(held), screen.SCREEN_ROWS))
    for arm, item in sorted(pairing.items()):
        if not item['holds']:
            negative.append('the OFF pairing of the arm %s differs from the base on %d rows: %s' % (
                arm, len(item['changed_rows']), ', '.join(item['changed_rows'])))
    for name, item in sorted(modules.items()):
        by = item['by_direction']
        negative.append('%s: %d of %d rows change their tokens (my-zh %d, zh-my %d), paired chrF++ %+.4f [%+.4f, '
                        '%+.4f], my-zh %+.4f, zh-my %+.4f, improved %d, worsened %d, mechanical step %s' % (
                            name, item['changed'], item['rows'], item['changed_by_direction']['my-zh'],
                            item['changed_by_direction']['zh-my'], item['mean_paired_delta'],
                            item['interval']['lower'], item['interval']['upper'],
                            by['my-zh']['mean_paired_delta'], by['zh-my']['mean_paired_delta'],
                            sum(p['improved'] for p in item['by_panel'].values()),
                            sum(p['worsened'] for p in item['by_panel'].values()),
                            'passed' if item['mechanical_pass'] else 'not passed'))
    if status == FAILED:
        root = ('the OFF pairing of an arm does not reproduce the base generation: the path with a mounted module '
                'is not the base path, or the rows are not independent of their order')
        action = ('the screens of this chain are not read; find the cause on the changed rows and run the pairing '
                  'again under new identities')
    elif status == NO_CHANGE:
        root = ('the %d modules lower the cal loss of rows they were not trained on and change no greedy token of '
                'SCREEN-64: a residual of less than 0.005 of h1 does not reach the generation' % len(modules))
        action = ('L01 ends as a negative result: nothing is kept and X01 receives no candidate from L01')
    elif status == NO_PASS:
        root = ('the modules that change tokens lose chrF++ in a direction of SCREEN-64: no module passes the '
                'mechanical step of R7-GATE-v1')
        action = 'L01 ends as a negative result: nothing is kept and X01 receives no candidate from L01'
    else:
        passed = sorted(name for name, item in modules.items() if item['mechanical_pass'])
        root = 'the modules %s change tokens and pass the mechanical step of R7-GATE-v1 in both directions' % (
            ', '.join(passed))
        action = ('the authored semantic review of %s against the base on SCREEN-64 decides the gate; nothing is '
                  'kept before it' % ', '.join(passed))
    if status in (NO_CHANGE, NO_PASS):
        negative.append('with R7 L01 (the full block as its loop: a valid screen on my-zh with zero repairs) this '
                        'is the second consecutive valid screen failure of the loop strategy; the README of the '
                        'round stops the strategy here')
    if status != FAILED:
        negative.append('the screen is a development reading on 64 rows with greedy decoding: it is not an '
                        'independent evaluation and says nothing about translation quality')
    return {'positive_findings': positive or ['no pairing holds: nothing positive was read'],
            'negative_findings': negative or ['every module generates the tokens of the base'],
            'root_cause': root, 'next_action': action}


def experience_record(record, code_commit):
    failed = record['status'] == FAILED
    shards = [item for item in record['passes'].values() for item in item['shards']]
    return {
        'experiment_id': EXPERIMENT,
        'hypothesis': 'a gated correction at W15_16 that lowers the cal loss changes the greedy generation of '
                      'SCREEN-64 without a loss of chrF++ in either direction',
        'historical_basis': record['registration']['gate'] + '. ' + record['registration']['off_pairing'],
        'code_commit': code_commit,
        'model_identity': 'K64 %s with the checkpointed corrections of L01 at the blocks 15 and 16; the base is S0 '
                          'of %s' % (record['model_sha256'][:16], record['base']['batch']),
        'data_identity': 'the %d screen rows of the R7 development panel %s in %d families; no dev_probe, holdout '
                         'or independent row' % (screen.SCREEN_ROWS, record['base']['panel_sha256'],
                                                 record['rows']['families']),
        'actual_training_updates': 0,
        'actual_training_tokens': 0,
        'checkpoint_identity': {name: item['identity'] for name, item in record['modules'].items()},
        'actual_generation': ('the smoke at %d tokens on 2 rows; %d shards of 32 rows by the full-prefix path '
                              '(%d rows in all)' % (screen.SMOKE_TOKENS, len(shards), screen.SHARD_ROWS * len(shards))),
        'positive_findings': record['positive_findings'] if not failed else ['checks not passed: the OFF pairing'],
        'negative_findings': record['negative_findings'] + (['checks not passed: the OFF pairing'] if failed else []),
        'root_cause': record['root_cause'],
        'remaining_uncertainty': 'SCREEN-64 only, greedy decoding, one checkpoint per module, full-prefix path: '
                                 'another panel, another decoder or another checkpoint has its own screen',
        'resource_usage': 'the smoke and %d shards, %.0f s of generation in all, on the shared lease' % (
            len(shards), sum(item['seconds'] for item in shards)),
        'reuse_value': 'docs/research/r38-r8/results/L01/screen.json holds every module with its changed rows, its '
                       'paired chrF++ by direction and by panel, and the pairing of its arm',
        'next_action': record['next_action'],
        'scope': SCOPES.get(record['status'], 'R38_R8_DEVELOPMENT_ONLY_NOT_INDEPENDENT_QUALITY')}


def record_of(collected, code_commit):
    """The record of the generation step: the status follows from the modules and the pairings,
    and the findings from the status."""
    modules, pairing = collected['modules'], collected['off_pairing']
    if sorted(modules) != sorted(screen.SCREENED) or sorted(pairing) != sorted(loop_worker.ARMS):
        raise RuntimeError('the plan was not read in full')
    record = {'schema': 'R38-R8-L01-SCREEN-v1', 'node': NODE, 'status': decide(modules, pairing),
              'code_commit': code_commit, 'smoke': collected['smoke'], 'base': collected['base'],
              'model_sha256': collected['base']['model_sha256'], 'passes': collected['passes'],
              'off_pairing': pairing, 'modules': modules, 'training': collected['training'],
              'rows': {'screen': screen.SCREEN_ROWS, 'shard': screen.SHARD_ROWS, 'families': collected['families']},
              'registration': collected['registration'], 'promotion_eligible': False}
    record.update(findings(record))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--train-version', type=int, default=1)
    parser.add_argument('--version', type=int, default=1)
    parser.add_argument('--smoke-version', type=int, default=1)
    parser.add_argument('--shard', action='append', default=[], help='PHASE:MODULE:INDEX=VERSION')
    parser.add_argument('--output', default=str(r8_common.RESULTS / NODE))
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    overrides = {}
    for item in args.shard:
        key, _, version = item.rpartition('=')
        overrides[key] = int(version)
    record = record_of(collect(args.version, overrides, args.train_version, args.smoke_version), args.code_commit)
    record['written_at_utc'] = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    status, modules, pairing = record['status'], record['modules'], record['off_pairing']
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ARTIFACT).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(record, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write('\n')
    r8_common.write_experience(out / 'experience' / (EXPERIMENT + '.yaml'), experience_record(record, args.code_commit))
    print(json.dumps({'status': status, 'off_pairing': {arm: item['holds'] for arm, item in pairing.items()},
                      'changed': {name: item['changed'] for name, item in sorted(modules.items())},
                      'mechanical_pass': sorted(name for name, item in modules.items() if item['mechanical_pass'])},
                     indent=1))
    return 0 if status != FAILED else 1


if __name__ == '__main__':
    raise SystemExit(main())
