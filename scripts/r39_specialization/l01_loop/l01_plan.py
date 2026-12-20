"""L01: the structure plan of the qualification, fixed after the window was read and before anything is trained.
CPU, torch-free.

  python -I -B scripts/r39_specialization/l01_loop/l01_plan.py --signals DIR [--base PLAN] [--data-root DIR]

Writes results/L01/plan-qualification.json once: the model and its weights, the window with the file it was read
from, the admitted loop fit rows, the arms with their start, the recipe of the structural steps, and the checks the
qualification must pass with their thresholds. The arms are read back from the plan rerun.py wrote at the handoff
(--base): the names there are the names here.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import l01_common  # noqa: E402
import l01_model  # noqa: E402
import p01_budget  # noqa: E402

CODE = ['l01_loop/l01_common.py', 'l01_loop/l01_plan.py']
FORMULAS = {
    'off': 'h_out = W(h_in)',
    'loop': 'h0 = W(h_in);  h_out = h0 + O(W(h0 + R(h0)))',
    'equal_compute_nonloop': 'h0 = W(h_in);  h_out = h0 + O(W(h_in + R(h_in)))',
    'direct': 'v = W(h_in + R(h_in));  h_out = v + O(v)',
}


def build(signals, data_root, base=None, name='qualification', after=None):
    directory = Path(signals)
    value = common.read_json(directory / 'signals.json')
    if value.get('status') != 'SELECTED' or value.get('node') != l01_common.NODE:
        raise RuntimeError('not a selection of %s: %s' % (l01_common.NODE, directory))
    rows, facts = l01_common.loop_rows(data_root)
    if facts != value['data']['inputs']:
        raise RuntimeError('the admitted set is not the one the signal was read on')
    chosen = value['windows']['chosen']
    if chosen['size'] not in l01_common.SIZES or chosen['start'] < 0 or chosen['start'] + chosen['size'] > value['layers']:
        raise RuntimeError('the chosen window is not a window of the rule')
    identity = common.read_json(common.RESULTS / 'P01' / 'identity.json')['models'][l01_common.MODEL]
    hidden = identity['config']['hf_config']['hidden_size']
    handoff = None
    if base is not None:
        plan = common.read_json(base)
        if (plan.get('node') != 'L01' or sorted(plan['controls']) != sorted(arm for arm in l01_model.ARMS if arm != 'loop')
                or plan['window_sizes'] != list(l01_common.SIZES)
                or plan['extra_visits'] != 1 or plan['layers'] != value['layers'] or plan['hidden_size'] != hidden):
            raise RuntimeError('the handoff plan names other arms, sizes, layers or visits')
        handoff = {'file': str(base), 'sha256': common.sha256_file(base), 'review_sha256': plan['review_sha256'],
                   'selection': plan['selection']}
    per_direction = min(l01_common.RECIPE['rows_per_direction_per_step'],
                        min(sum(row['direction'] == d and row['length'] <= l01_common.RECIPE['max_sequence'] for row in rows)
                            for d in common.DIRECTIONS))
    recipe = dict(l01_common.RECIPE, rows_per_direction_per_step=per_direction, loss_weighting='direction',
                  precision='float16 base, float32 re-entry and output',
                  loss='the mean over the two directions of the token-mean cross-entropy of the direction over the '
                       'translation and the end token; every step holds both directions in equal numbers')
    return {
        'node': l01_common.NODE, 'part': 'structure_plan', 'name': name, 'status': 'REGISTERED_BEFORE_TRAINING',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(l01_common.CODE), 'host': common.host_facts(),
        'model': l01_common.MODEL, 'runtime_arm': l01_common.ARM, 'revision': value['revision'],
        'hf_directory': p01_budget.HF[l01_common.MODEL], 'weights': value['weights'],
        'layers': value['layers'], 'hidden_size': hidden,
        'window': dict(chosen, from_file=str(directory / 'signals.json'),
                       from_sha256=common.sha256_file(directory / 'signals.json'),
                       rule=value['method']['rule'], signal=value['method']['perturbation'],
                       note=('the perturbation signal of the last layer is far above that of the others: its output '
                             'reaches the logits through the final norm only. The rule was fixed before the signal was '
                             'read and is applied as it stands; the window the state signal would take is recorded '
                             'beside it and chooses nothing'),
                       by_state_signal=value['windows']['by_state_signal']),
        'data': {'dataset': value['data']['dataset'], 'inputs': facts, 'rows': len(rows), 'pairs': value['data']['pairs'],
                 'rows_by_direction': value['data']['rows_by_direction'], 'row_ids': value['data']['row_ids'],
                 'length': value['data']['length']},
        'arms': {arm: {'formula': FORMULAS[arm], 'trainable_parameters': 2 * hidden * hidden,
                       'extra_visits': 1 if arm in l01_model.SECOND_PASS else 0,
                       'second_pass': arm in l01_model.SECOND_PASS} for arm in l01_model.ARMS},
        'init': l01_model.INIT, 'seed': l01_common.SEED,
        'recipe': recipe,
        'steps': {'total': recipe['steps'], 'warmup': max(1, int(recipe['warmup_share'] * recipe['steps'])),
                  'per_epoch': min(sum(row['direction'] == d and row['length'] <= recipe['max_sequence'] for row in rows)
                                  for d in common.DIRECTIONS) // per_direction,
                  'watch_at': list(recipe['watch_at'])},
        'checks': l01_common.CHECKS,
        'thresholds': {'reload_tolerance': l01_common.RELOAD_TOLERANCE, 'kv_tolerance': l01_common.KV_TOLERANCE,
                       'near_tie_margin': l01_common.MARGIN, 'decoder_cost': l01_common.DECODER_COST,
                       'prefill_cost': l01_common.PREFILL_COST, 'memory_cost': l01_common.MEMORY_COST},
        'handoff_plan': handoff,
        'registered_after': after,
        'meaning': 'PASS qualifies the structure: nothing here says a Looped model translates better; L02 asks that',
        'scope': 'R39_DENSE_R1_L01_STRUCTURE_PLAN_REGISTERED_BEFORE_TRAINING',
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--signals', required=True, type=Path)
    cli.add_argument('--base', type=Path, help='the plan rerun.py L01 wrote at the handoff')
    cli.add_argument('--name', default='qualification', help='the name of the plan file')
    cli.add_argument('--after', help='why this plan was registered after the ones before it')
    cli.add_argument('--data-root', type=Path, default='/home/cc/.cache/mt-pruning/r39-r1-data')
    args = cli.parse_args()
    value = build(args.signals, args.data_root, args.base, args.name, args.after)
    digest = common.write_new(common.RESULTS / l01_common.NODE / ('plan-%s.json' % value['name']), value)
    print(json.dumps({'node': value['node'], 'status': value['status'], 'window': value['window']['layers'],
                      'rows': value['data']['rows'], 'steps': value['steps'], 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
