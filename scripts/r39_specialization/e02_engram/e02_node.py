"""E02: the receipt of the node over the memory, its controls and their runs on dev192. Torch-free.

  python -I -B scripts/r39_specialization/e02_engram/e02_node.py --memory-train DIR --adapter-train DIR
      --run memory=DIR --run shuffled=DIR --run adapter=DIR --run hint=DIR [--marks NAME=FILE ...]

Every arm is read with the builder of F01 (training receipt, run on dev192 beside the base of P01,
gate in two steps, the classes read blind where the mechanical step passed). The node passes when the
real memory passes its seven functional gates and the development gate on dev192. Whether a gain is
the gain of the memory is read from the controls and written as it is.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (HERE, NODES, NODES / 'p01_baseline', NODES / 'f01_sft', NODES / 'e01_memory'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import e02_memory  # noqa: E402
import f01_node  # noqa: E402
import p01_budget  # noqa: E402

NODE = 'E02'
ARMS = ('memory', 'shuffled', 'adapter', 'hint')
CODE = f01_node.CODE + ['e02_engram/e02_memory.py', 'e02_engram/e02_torch.py', 'e02_engram/e02_plan.py',
                        'e02_engram/e02_train.py', 'e02_engram/e02_candidate.py', 'e02_engram/e02_node.py']


def reading(candidate):
    """What an arm did on dev192 in few numbers: the chrF++ differences by direction, the classes where read."""
    out = {}
    for direction, table in (candidate['gate']['sets'].get('all') or {}).items():
        classes = ((candidate['semantic']['sets'] or {}).get('all') or {}).get(direction) or {}
        out[direction] = {
            'sentence_mean_chrfpp_difference': table['chrfpp_sentence_mean']['difference'],
            'corpus_chrfpp_difference': table['chrfpp_corpus']['difference'],
            'hit_the_budget': {'base': table['base']['hit_the_budget'], 'candidate': table['candidate']['hit_the_budget']},
            'new_major': classes.get('new_major'), 'net_repairs': classes.get('net_repairs')}
    return out


def attribution(by_arm):
    # A failed or unread control is not evidence that memory repairs more translations.
    if set(by_arm) != set(ARMS) or any(not c['semantic']['read'] or c.get('status') in ('BLOCKED', 'FAILED_TECHNICAL')
                                       for c in by_arm.values()):
        return None
    if len({c['gate']['base']['sha256'] for c in by_arm.values()}) != 1:
        raise RuntimeError('different E02 control bases')
    real = by_arm['memory']['semantic']['sets']['all']
    for name in ('shuffled', 'adapter', 'hint'):
        other = by_arm[name]['semantic']['sets']['all']
        if (any(real[d]['candidate']['correct'] < other[d]['candidate']['correct']
                or real[d]['candidate']['major'] > other[d]['candidate']['major']
                for d in common.DIRECTIONS)
                or sum(real[d]['net_repairs'] - other[d]['net_repairs'] for d in common.DIRECTIONS) <= 0):
            return False
    return True


def run(memory_train, adapter_train, runs, marks=(), out_name='receipt.json'):
    plan = common.read_json(common.RESULTS / NODE / 'plan.json')
    written = dict(item.split('=', 1) for item in marks)
    trains = {'memory': memory_train, 'shuffled': memory_train, 'adapter': adapter_train, 'hint': None}
    results = []
    for arm in ARMS:
        if arm in runs:
            run_dir = runs[arm]
            candidate = f01_node.candidate(run_dir, trains[arm] or run_dir, written.get(Path(run_dir).name), NODE, variant=arm)
            results.append(dict(candidate, arm=arm))
    for c in results:
        # an arm that passed both mechanical steps and was not read is not negative: its classes are missing. An arm that
        # failed a mechanical step is negative whatever a reading would say
        steps = c['gate']['steps']
        if not c['semantic']['read'] and steps['screen_mechanical'] and steps['full_mechanical']:
            c['status'], c['classes_not_read'] = 'BLOCKED', True
    if not any(c['arm'] == 'memory' for c in results):
        raise RuntimeError('the run of the real memory is missing')
    training = common.read_json(Path(memory_train) / 'train_receipt.json')
    gates = training['functional_gates']
    qualified = sorted(g['name'] for g in gates) == sorted(e02_memory.FUNCTIONAL) and all(g['ok'] is True for g in gates) and not training['functional_failed'] \
        and training['checks']['reload_reproduces_the_trained_answers'] and training['checks']['base_not_moved']
    real = next(c for c in results if c['arm'] == 'memory')
    by_arm = {c['arm']: c for c in results}
    reached = [arm for arm in ('shuffled', 'adapter', 'hint') if arm in by_arm and by_arm[arm]['full_dev192_passed']]
    gain = attribution(by_arm) if qualified and real['status'] == 'PASS' else None
    status = real['status'] if qualified else 'FAILED_TECHNICAL'
    if status == 'PASS' and gain is not True:
        status = 'BLOCKED' if gain is None else 'COMPLETE_NEGATIVE'
    value = {
        'node': NODE, 'title': common.node(NODE)['title'], 'status': status,
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(),
        'base': dict(plan['base'], records=real['gate']['base']),
        'plan': {'file': 'plan.json', 'sha256': training['plan']['sha256'], 'rule': plan['rule'],
                 'functional_gates': plan['functional_gates']},
        'memory': {k: plan['memory'][k] for k in ('keys', 'by_direction', 'trainable_parameters', 'parameters', 'written_at',
                                                  'initialisation', 'gate', 'refusal', 'scale_not_registered')},
        'address': plan['index']['address'], 'index_verified': plan['index']['verified'],
        'hits_on_the_training_rows': training['hits'],
        'functional_gates': gates, 'functional_qualified': qualified,
        'training': {arm: {k: by_arm[arm]['training'][k] for k in f01_node.TRAINING} for arm in ARMS if arm in by_arm},
        'candidates': results,
        'readings': {arm: reading(by_arm[arm]) for arm in ARMS if arm in by_arm},
        'real_memory': {'name': real['name'], 'status': real['status'], 'screen_passed': real['screen_passed'],
                        'full_dev192_passed': real['full_dev192_passed']},
        'controls_reaching_the_full_gate': reached,
        'memory_development_status': real['status'],
        'gain_attributed_to_the_memory': gain,
        'unread_or_missing_controls': [n for n in ARMS[1:] if n not in by_arm or not by_arm[n]['semantic']['read']],
        'usable_start': {'model': 'Hy-MT3-1.8B', 'candidate': real['name'] if status == 'PASS' else None,
                         'meaning': ('the memory of %s on the HF weights' % real['name']) if status == 'PASS' else
                                    'the original Hy-MT3-1.8B: %s' % (
                                        'the memory did not pass its functional gates' if not qualified else
                                        'the classes of the real memory were not read' if real['status'] == 'BLOCKED' else
                                        'memory has no established gain against all controls' if real['status'] == 'PASS' else
                                        'the real memory did not pass the development gate; every arm is kept as evidence')},
        'usable18': True, 'new_candidate': status == 'PASS',
        'not_proven': [
            'anything as an independent qualification: dev192 is exposed development and SCREEN-64 is inside it',
            'anything of a larger table: 16M and 32M were not registered, the table holds one vector a verified key',
        ] + ['%s: it passed both mechanical steps and its classes were not read, so its semantic step is not read and its '
             'state rests on that' % c['name'] for c in results
            if c.get('classes_not_read')]
          + ['that the classes read here would be the classes of an author independent of the builder']
          * int(any(c['semantic']['read'] for c in results))
          + ['the cal cross-entropy of a model that writes better translations: it selects a checkpoint and nothing else',
             'the memory, shuffled and hint arms read the source of every row of dev192 against the keys before they '
             'generate it: a hit addressed from the source of the row is their treatment'],
        'scope': 'R39_DENSE_R1_E02_ENGRAM_DEVELOPMENT_GATE_NOT_AN_INDEPENDENT_QUALIFICATION',
    }
    return value, common.write_new(common.RESULTS / NODE / out_name, value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--memory-train', required=True)
    parser.add_argument('--adapter-train', required=True)
    parser.add_argument('--run', action='append', default=[], metavar='ARM=DIR',
                        help='the run directory of an arm on dev192: memory, shuffled, adapter, hint')
    parser.add_argument('--marks', nargs='*', default=[], help='NAME=FILE: the classes an author wrote for a candidate')
    parser.add_argument('--out', default='receipt.json')
    args = parser.parse_args()
    runs = dict(item.split('=', 1) for item in args.run)
    value, digest = run(args.memory_train, args.adapter_train, runs, args.marks, args.out)
    print(json.dumps({'node': NODE, 'status': value['status'], 'functional_qualified': value['functional_qualified'],
                      'real_memory': value['real_memory'], 'gain_attributed_to_the_memory': value['gain_attributed_to_the_memory'],
                      'arms': [{'arm': c['arm'], 'status': c['status'], 'steps': c['gate']['steps']} for c in value['candidates']],
                      'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
