"""L02: the receipt of the node from the plans, the trainings, the runs on dev192, the gates, the marks and the kinds
of the errors. CPU, torch-free.

  python -I -B scripts/r39_specialization/l02_loop/l02_node.py --plan NAME [--plan NAME] --run ARM=DIR [--run ARM=DIR]
                        [--marks ARM=FILE ..] [--kinds ARM=FILE ..] [--batch NAME=MINUTES ..] [--note TEXT ..] --out NAME

Every arm that ran on dev192 is read the way F01 reads a candidate (f01_node.candidate): its training, its run beside
the base of P01, the mechanical step of the frozen gate and, where the readers gave them, the classes. Each attempt
of the rule is a loop arm against its equal-compute control: the node takes the first attempt that passes the frozen
gate, is not weaker than its control and repairs at least one relation error of the base (RULE of l02_common).
Writes results/L02/receipt-<name>.json once.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', NODES / 'p02_smoke', NODES / 'f01_sft', NODES / 'k02_distill', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_gate  # noqa: E402
import f01_node  # noqa: E402
import k02_node  # noqa: E402
import l02_common  # noqa: E402
import p01_budget  # noqa: E402

NODE = l02_common.NODE
CAPACITY = dict(f01_node.CAPACITY)


def relation(kinds):
    """The relation errors of a pair: those the candidate repairs against the base, those it breaks, the net."""
    if kinds is None:
        return None
    repaired = sum(row['base'] == 'relation' and row['candidate'] != 'relation' for row in kinds)
    broken = sum(row['candidate'] == 'relation' and row['base'] != 'relation' for row in kinds)
    return {'rows_read': len(kinds), 'repaired': repaired, 'broken': broken, 'net': repaired - broken,
            'base_rows_with_a_relation_error': sum(row['base'] == 'relation' for row in kinds),
            'candidate_rows_with_a_relation_error': sum(row['candidate'] == 'relation' for row in kinds),
            'by_arm': {arm: {kind: sum(row[arm] == kind for row in kinds) for kind in l02_common.KINDS} for arm in ('base', 'candidate')}}


def decided(loop, weak, errors):
    """(status, new candidate) of one attempt from the gate of the loop arm, its standing against the control and
    the relation errors it repairs."""
    if loop['status'] == 'BLOCKED':
        return 'BLOCKED', False
    if loop['status'] != 'PASS':
        return 'COMPLETE_NEGATIVE', False
    if not weak['complete'] or errors is None:
        return 'BLOCKED', False                    # the classes or the kinds the rule reads are not there yet
    return ('PASS' if weak['holds'] and errors['net'] >= 1 else 'COMPLETE_NEGATIVE'), weak['holds'] and errors['net'] >= 1


def build(plan_names, runs, marks, kinds, batches=(), notes=(), out_name='receipt', node=NODE, attribution=None):
    """The receipt of the node; `node` is L02B for the Loop on the data of the best teacher (l02_multi.py), where
    `attribution` names the teacher gain and the structure gain beside the CE-only Loop of L02."""
    code = sorted(set(l02_common.CODE) | ({'l02_loop/l02_multi.py'} if node != NODE else set()))
    plans = {name: common.read_json(common.RESULTS / node / ('plan-%s.json' % name)) for name in plan_names}
    arms_of = {arm: name for name, plan in plans.items() for arm in plan['arms']}
    unknown = [arm for arm in runs if arm not in arms_of]
    if unknown:
        raise RuntimeError('arms outside the plans: %s' % ', '.join(unknown))
    trained = {arm: common.read_json(Path(runs[arm]) / 'train_receipt.json')['node'] for arm in runs}
    results = {arm: f01_node.candidate(runs[arm], runs[arm], marks.get(arm), node=node, plan_node=trained[arm]) for arm in runs}
    read = lambda path: common.read_json(path)['rows'] if path else None  # noqa: E731
    marks_of = lambda path: common.read_json(path)['marks'] if path else []  # noqa: E731
    records = {arm: f01_gate.records(Path(runs[arm]) / 'records.json') for arm in runs}
    attempts, order = [], []
    for plan in plans.values():
        for pair in plan['attempts']:
            if pair not in order:
                order.append(pair)
    for loop_arm, control in order:
        if loop_arm not in results or control not in results:
            continue
        comparison = k02_node.against(records[loop_arm], records[control])
        weak = k02_node.not_weaker(comparison, marks_of(marks.get(loop_arm)), marks_of(marks.get(control)))
        errors = relation(read(kinds.get(loop_arm)))
        status, new = decided(results[loop_arm], weak, errors)
        attempts.append({'loop': loop_arm, 'control': control, 'status': status, 'passed': new,
                         'gate': {'mechanical': results[loop_arm]['gate']['mechanical'], 'steps': results[loop_arm]['gate']['steps']},
                         'not_weaker': weak, 'distillation_against_control': comparison, 'relation_errors': errors})
    passed = next((a for a in attempts if a['passed']), None)
    blocked = any(results[arm]['status'] == 'BLOCKED' for arm in runs) or any(a['status'] == 'BLOCKED' for a in attempts)
    status = 'PASS' if passed else 'BLOCKED' if blocked else 'COMPLETE_NEGATIVE'
    now = common.code_sha256(code)
    steps = {arm: common.read_json(Path(runs[arm]) / 'train_receipt.json')['data']['steps_sha256'] for arm in runs}
    groups = {arm: arms_of[arm] and plans[arms_of[arm]]['arms'][arm]['group'] for arm in runs}
    same = all(len({steps[a] for a in runs if groups[a] == group}) == 1 for group in set(groups.values()))
    first = plans[plan_names[0]]
    value = {
        'node': node, 'title': common.node(node)['title'], 'status': status,
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': now, 'host': common.host_facts(),
        'plans': [{'file': 'plan-%s.json' % name, 'sha256': common.sha256_file(common.RESULTS / node / ('plan-%s.json' % name)),
                   'arms': sorted(plan['arms']), 'steps': plan['steps'], 'registered_after': plan.get('registered_after')}
                  for name, plan in plans.items()],
        'code_against_the_plans': [{'plan': name, 'changed': sorted(k for k in plan['code_sha256'] if plan['code_sha256'].get(k) != now.get(k))}
                                   for name, plan in plans.items()],
        'rule': first['rule'], 'gate': first['gate'],
        'base': {'arm': l02_common.ARM, 'meaning': 'Hy-MT3-1.8B HF weights in float16, the baseline of P01',
                 'records': next(iter(results.values()))['gate']['base']},
        'structure': first['structure'],
        'teacher': next((plan.get('teacher') for plan in plans.values() if plan.get('teacher')), None),
        'arms': results, 'attempts': attempts, 'attribution': attribution,
        'same_steps_within_a_group': same,
        'usable_start': {'model': CAPACITY['name'], 'candidate': passed['loop'] if passed else None,
                         'loop_state': common.read_json(Path(runs[passed['loop']]) / 'worker_receipt.json')['loop'] if passed else None,
                         'meaning': ('the Loop state of %s on the HF weights' % passed['loop']) if passed else
                                    'the original %s: no loop arm passed the frozen gate above its equal-compute control with a '
                                    'repaired relation error; the states of every arm are kept as evidence only' % CAPACITY['name']},
        CAPACITY['usable_key']: True,
        'new_candidate': bool(passed),
        'controls_passed_the_gate': sorted(arm for arm, c in results.items()
                                          if c['status'] == 'PASS' and arm not in {pair[0] for pair in order}),
        'readings': f01_node.separate(list(results.values())),
        'resources': {'lease_batches': [{'batch': name, 'max_minutes': minutes} for name, minutes in batches]},
        'failures_and_resume_points': list(notes),
        'not_proven': [
            'anything as an independent qualification: dev192 is exposed development and SCREEN-64 is inside it',
            'that the classes and the kinds read here would be those of an author independent of the builder',
            'that the window is where a second visit helps: L01 took it by the perturbation signal of the fit rows',
            'that another budget, another learning rate or another window would do otherwise: one recipe, one budget and '
            'one state an arm were registered and run',
        ] + ['%s: its classes were not read' % arm for arm, c in results.items() if not c['semantic']['read']],
        'scope': 'R39_DENSE_R1_%s_LOOP_TRAINING_DEVELOPMENT_GATE_NOT_AN_INDEPENDENT_QUALIFICATION' % node,
    }
    return value, common.write_new(common.RESULTS / node / ('receipt-%s.json' % out_name), value)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--plan', action='append', required=True)
    cli.add_argument('--run', action='append', default=[], metavar='ARM=DIR', help='the run of an arm on dev192')
    cli.add_argument('--marks', action='append', default=[], metavar='ARM=FILE', help='the marks file of an arm (results/L02/)')
    cli.add_argument('--kinds', action='append', default=[], metavar='ARM=FILE', help='the kinds file of an arm (results/L02/)')
    cli.add_argument('--batch', action='append', default=[], metavar='NAME=MINUTES')
    cli.add_argument('--note', action='append', default=[], help='a failure or a resume point to record')
    cli.add_argument('--out', default='receipt', help='the receipt is results/L02/receipt-<out>.json')
    args = cli.parse_args()
    split = lambda items: dict(item.split('=', 1) for item in items)  # noqa: E731
    bound = lambda items: {arm: common.RESULTS / NODE / name for arm, name in split(items).items()}  # noqa: E731
    batches = [(item.split('=', 1)[0], int(item.split('=', 1)[1])) for item in args.batch]
    value, digest = build(args.plan, split(args.run), bound(args.marks), bound(args.kinds), batches, args.note, args.out)
    print(json.dumps({'node': NODE, 'status': value['status'], 'new_candidate': value['new_candidate'],
                      'arms': {arm: c['status'] for arm, c in value['arms'].items()},
                      'attempts': [{'loop': a['loop'], 'status': a['status'],
                                    'relation_net': (a['relation_errors'] or {}).get('net')} for a in value['attempts']],
                      'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
