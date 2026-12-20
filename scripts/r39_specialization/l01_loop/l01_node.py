"""L01: the receipt of the structural qualification, read from what the qualification run wrote. CPU, torch-free.

  python -I -B scripts/r39_specialization/l01_loop/l01_node.py --qualification DIR --signals DIR --name NAME

Every check of the plan is decided here from the numbers of qualification.json, with its readings beside it, and the
receipt is written once under results/L01/. PASS qualifies the structure and nothing more: it says that the Loop can
be trained, saved, reloaded and served at a bounded cost, not that a Looped model translates better.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import l01_common  # noqa: E402
import p01_budget  # noqa: E402

CODE = ['l01_loop/l01_common.py', 'l01_loop/l01_node.py']


def exact(facts):
    return facts['max_abs'] == 0.0 and facts['same_argmax'] == facts['positions']


def decided(arms, plan):
    """Every check of the plan: true or false, with the readings it was decided on."""
    limit = plan['thresholds']
    structural = [arm for arm in l01_model_arms() if arm in arms]
    start = {arm: exact(arms[arm]['start']) and exact(arms[arm]['start_with_a_cache']) for arm in structural}
    layers, begin, size = 32, plan['window']['start'], plan['window']['size']
    kv = {}
    for arm in structural:
        fact = arms[arm]['visits']
        second = fact['second']
        if arm in ('loop', 'equal_compute_nonloop'):
            kv[arm] = (fact['entries'] == layers + begin + size and set(fact['lengths']) <= {0, fact['tokens']}
                       and fact['tokens'] in fact['lengths'] and fact['first_visit_equals_the_base'] and len(second) == size
                       and all(entry['keys_against_the_hand'] <= limit['kv_tolerance']
                               and entry['values_against_the_hand'] <= limit['kv_tolerance']
                               and entry['keys_against_the_first_visit'] > 0 for entry in second))
        else:
            kv[arm] = fact['entries'] == layers and fact['first_visit_equals_the_base'] and not second
    path = {arm: all(arms[arm][which]['mismatches_outside_near_ties'] == 0
                     for which in ('paths_test_state', 'paths_trained_state')) for arm in structural}
    learn, learn_read = {}, {}
    for arm in structural:
        facts = arms[arm]['steps']
        log, stream = facts['log'], facts['stream']
        first_re = log[0]['gradient_reentry']
        later = [entry['gradient_reentry'] for entry in log[1:]]
        moved = facts['frozen_before'] == facts['frozen_after']
        conditions = [log[0]['gradient_output'] > 0, moved,
                      (first_re == 0 and all(value > 0 for value in later)) if arm != 'direct' else first_re > 0,
                      stream[-1]['output_matrix_norm'] > 0, stream[-1]['output'] > 0,
                      statistics.mean(entry['loss'] for entry in log[-10:]) < log[0]['loss']]
        learn[arm] = all(conditions)
        learn_read[arm] = {'gradient_output_first_step': log[0]['gradient_output'],
                           'gradient_reentry_first_step': first_re,
                           'gradient_reentry_min_after': min(later) if later else None,
                           'loss_first_step': log[0]['loss'], 'loss_mean_last_10': statistics.mean(entry['loss'] for entry in log[-10:]),
                           'loss_min': min(entry['loss'] for entry in log), 'loss_max': max(entry['loss'] for entry in log),
                           'probe_cross_entropy': {str(point['step']): point['probe_cross_entropy'] for point in stream},
                           'stream': {str(point['step']): {key: value for key, value in point.items()
                                                           if key in ('reentry', 'output', 'first_visit_update', 'second_visit_update')}
                                      for point in stream},
                           'output_matrix_norm': stream[-1]['output_matrix_norm'], 'reentry_matrix_norm': stream[-1]['reentry_matrix_norm'],
                           'frozen_weights_unchanged': moved, 'actual_updates': facts['actual_updates'],
                           'actual_supervised_tokens': facts['actual_supervised_tokens'], 'rows_trained_on': facts['rows_trained_on']}
    reload = {arm: arms[arm]['reload']['max_abs'] <= limit['reload_tolerance'] and arms[arm]['reload']['same_argmax'] == arms[arm]['reload']['positions']
              for arm in structural}
    off = arms['off']['cost']
    ratios = {arm: {'decode': arms[arm]['cost']['decode']['seconds_a_token'] / off['decode']['seconds_a_token'],
                    'prefill': arms[arm]['cost']['prefill']['seconds'] / off['prefill']['seconds'],
                    'training_memory': arms[arm]['steps']['peak_allocated_mib'] / arms['direct']['steps']['peak_allocated_mib'],
                    'training_time': arms[arm]['steps']['seconds_a_step'] / arms['direct']['steps']['seconds_a_step']} for arm in structural}
    cost = {'loop': ratios['loop']['decode'] <= limit['decoder_cost'] and ratios['loop']['prefill'] <= limit['prefill_cost']
            and ratios['loop']['training_memory'] <= limit['memory_cost']}
    checks = {'init_equals_the_base': all(start.values()), 'kv_of_each_logical_visit': all(kv.values()),
              'incremental_equals_full_prefix': all(path.values()), 'non_zero_learnable_state': all(learn.values()),
              'reload_reproduces': all(reload.values()), 'cost_is_bounded': cost['loop']}
    readings = {'start': start, 'kv': kv, 'paths': path, 'learn': learn, 'reload': reload, 'cost': cost}
    detail = {'start': {arm: {'without_a_cache': arms[arm]['start'], 'with_a_cache': arms[arm]['start_with_a_cache']} for arm in structural},
              'visits': {arm: arms[arm]['visits'] for arm in structural},
              'paths': {arm: {'test_state': arms[arm]['paths_test_state'], 'trained_state': arms[arm]['paths_trained_state'],
                              'trained_against_the_base': arms[arm]['trained_against_the_base']} for arm in structural},
              'base_paths': arms['off']['paths'], 'learn': learn_read,
              'reload': {arm: arms[arm]['reload'] for arm in structural},
              'cost': {'ratios_to_the_base': ratios, 'analytic': {'extra_layer_passes': '%d of %d layers a second time' % (size, layers),
                                                                  'share_of_the_layer_compute': size / layers,
                                                                  'kv_entries': '%d of %d' % (layers + begin + size, layers),
                                                                  'trainable_parameters': arms['loop']['trainable_parameters']},
                       'measured': {arm: arms[arm]['cost'] for arm in arms}, 'base_again_after_the_arms': None}}
    return checks, readings, detail


def l01_model_arms():
    import l01_model
    return l01_model.STRUCTURAL


def build(qualification, signals, name='qualification'):
    directory, signal_dir = Path(qualification), Path(signals)
    value = common.read_json(directory / 'qualification.json')
    if value.get('status') != 'READ' or value.get('node') != l01_common.NODE:
        raise RuntimeError('not a reading of %s: %s' % (l01_common.NODE, directory))
    selection = common.read_json(signal_dir / 'signals.json')
    plan = common.read_json(value['plan']['file']) if Path(value['plan']['file']).is_file() else None
    if plan is None or common.sha256_file(value['plan']['file']) != value['plan']['sha256']:
        raise RuntimeError('the plan of the reading is not the plan on disk')
    checks, readings, detail = decided(value['arms'], plan)
    detail['cost']['base_again_after_the_arms'] = value['base_again_after_the_arms']
    failed = sorted(key for key, done in checks.items() if not done)
    evidence = {str(path): common.sha256_file(path) for path in sorted(Path(directory).rglob('*')) if path.is_file()}
    return {
        'node': l01_common.NODE, 'title': common.node(l01_common.NODE)['title'], 'status': 'PASS' if not failed else 'FAILED_TECHNICAL',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(),
        'run_code': {'code_commit': value['code_commit'], 'code_sha256': value['code_sha256']},
        'work': common.node(l01_common.NODE)['work'], 'acceptance': common.node(l01_common.NODE)['acceptance'],
        'plan': dict(value['plan'], name=plan['name'], registered_at=plan['recorded_at'], registered_after=plan.get('registered_after')),
        'window': dict(layers=plan['window']['layers'], start=plan['window']['start'], size=plan['window']['size'],
                      from_file=str(signal_dir / 'signals.json'),
                       from_sha256=common.sha256_file(signal_dir / 'signals.json'),
                       chosen=selection['windows']['chosen'], near_the_best=selection['windows']['near_the_best'][:5],
                       by_state_signal=selection['windows']['by_state_signal'], note=plan['window'].get('note')),
        'model': {'model': value['model'], 'runtime_arm': value['runtime_arm'], 'revision': value['revision'], 'weights': value['weights']},
        'arms': {arm: {'formula': plan['arms'][arm]['formula'], 'extra_visits': plan['arms'][arm]['extra_visits'],
                       'trainable_parameters': plan['arms'][arm]['trainable_parameters']} for arm in plan['arms']},
        'init': plan['init'], 'recipe': plan['recipe'], 'steps_planned': plan['steps'],
        'data': {'dataset': plan['data']['dataset'], 'inputs': value['data']['inputs'], 'rows': value['data']['rows'],
                 'probe_rows': value['data']['probe_rows'], 'row_ids': plan['data']['row_ids']},
        'checks': checks, 'failed_checks': failed, 'decided_on': readings, 'readings': detail,
        'environment': value['environment'], 'wall_seconds': value['wall_seconds'],
        'usable_start': None, 'new_candidate': False,
        'meaning': ('the structure is qualified: the Loop can be trained, saved, reloaded and served at a bounded cost; '
                    'nothing here says a Looped model translates better, L02 asks that' if not failed else
                    'the structure did not qualify: %s' % ', '.join(failed)),
        'commands': ['l01_loop/l01_select.py --out DIR (lease r39-r1-l01-select)',
                     'l01_loop/l01_plan.py --signals DIR --base DIR/plan.json',
                     'l01_loop/l01_qualify.py --plan results/L01/plan-%s.json --out DIR (lease r39-r1-l01-qualify)' % plan['name'],
                     'l01_loop/l01_node.py --qualification DIR --signals DIR'],
        'raw_evidence': {'qualification': str(directory), 'signals': str(signal_dir), 'files': evidence,
                         'holds': 'numbers and hashes; the states are safetensors of the two matrices; no text, no token'},
        'failures_and_resume_points': [
            'plan-qualification.json was registered with a qualification script that could not run (it read the output of '
            'the base where it needed its cache); corrected and rehearsed with four steps; nothing was trained under it',
            'the rehearsals (rehearsal-*.log, REHEARSAL outputs) are not readings and no receipt reads them',
            'next entry: L02 on this window and these arms when the route opens it'],
        'not_proven': ['that the window the perturbation signal takes is the window where a second visit helps: the '
                       'signal of the last layer is far above the others because its output reaches the logits through '
                       'the final norm only',
                       'any translation quality of a Looped model'],
        'scope': 'R39_DENSE_R1_L01_STRUCTURE_QUALIFICATION_NOT_A_QUALITY_RESULT',
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--qualification', required=True, type=Path)
    cli.add_argument('--signals', required=True, type=Path)
    cli.add_argument('--name', default='qualification')
    cli.add_argument('--out', help='the name of the receipt file (default receipt.json, the first of the node)')
    args = cli.parse_args()
    value = build(args.qualification, args.signals, args.name)
    digest = common.write_new(common.RESULTS / l01_common.NODE / (args.out or 'receipt.json'), value)
    print(json.dumps({'node': value['node'], 'status': value['status'], 'checks': value['checks'], 'failed_checks': value['failed_checks'],
                      'sha256': digest}, ensure_ascii=False))
    return 0 if value['status'] == 'PASS' else 3


if __name__ == '__main__':
    raise SystemExit(main())
