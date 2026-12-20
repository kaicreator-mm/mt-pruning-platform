"""K02: the receipt of the node from the plan, the two trainings, the two runs on dev192, their gates and, where
read, the marks. CPU, torch-free.

  python -I -B scripts/r39_specialization/k02_distill/k02_node.py --plan NAME --run ARM=DIR [--run ARM=DIR]
                                        [--marks ARM=FILE ..] [--batch NAME=MINUTES ..] [--note TEXT ..] --out NAME

Each arm is read the way F01 reads a candidate (f01_node.candidate): its training, its run on dev192 beside the
base of P01, the mechanical step of the frozen gate and, where a reader gave them, the classes. The distillation
arm is the candidate of the node; the reference arm is the control. The node passes when the candidate passes
both steps of the gate on SCREEN-64 and on dev192 and is not weaker than the control (RULE of k02_common).
Writes results/K02/receipt-<name>.json once; an earlier receipt stays as it is.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', NODES / 'p02_smoke', NODES / 'f01_sft', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_gate  # noqa: E402
import f01_node  # noqa: E402
import k02_common  # noqa: E402
import p01_budget  # noqa: E402

NODE = k02_common.NODE
CAPACITY = dict(f01_node.CAPACITY)


def mean(values):
    return sum(values) / len(values) if values else None


def against(distill, reference):
    """The distillation arm against the reference arm on the same rows of dev192, by direction: every difference
    is distillation minus reference."""
    pairs, unpaired = f01_gate.paired(distill, reference)
    if unpaired or not f01_gate.same_decoding(distill, reference):
        raise RuntimeError('the two arms do not cover the same rows, prompts and budgets: %d unpaired' % len(unpaired))
    out = {}
    for direction in common.DIRECTIONS:
        chosen = [p for p in pairs if p[0]['direction'] == direction]
        left, right = [b for b, _ in chosen], [c for _, c in chosen]          # the distillation rows, the reference rows
        deltas = [b['chrfpp'] - c['chrfpp'] for b, c in chosen]
        corpus = f01_gate.report([(c, b) for b, c in chosen])['chrfpp_corpus']   # paired (reference, distill)
        out[direction] = {
            'rows': len(chosen),
            'chrfpp_sentence_mean': {'distill': mean([b['chrfpp'] for b in left]), 'reference': mean([c['chrfpp'] for c in right]),
                                     'difference': mean(deltas),
                                     'family_bootstrap_95': f01_gate.family_bootstrap([(c, b) for b, c in chosen])},
            'chrfpp_corpus': {'distill': corpus['candidate'], 'reference': corpus['base'],
                              'difference': corpus['difference']},
            'rows_distill_better': sum(d > 0 for d in deltas), 'rows_distill_worse': sum(d < 0 for d in deltas),
            'rows_with_another_text': sum(b['text_sha256'] != c['text_sha256'] for b, c in chosen),
            'distill': f01_gate.arm_facts(left), 'reference': f01_gate.arm_facts(right)}
    return out


def not_weaker(comparison, distill_marks, reference_marks):
    """The rule of the node beside the gate: chrF++ not lower in each direction, and no more rows turned major."""
    score = all(v['chrfpp_sentence_mean']['difference'] >= 0 for v in comparison.values())
    turned = {'distill': f01_node.counts(distill_marks)['new_major'] if distill_marks else None,
              'reference': f01_node.counts(reference_marks)['new_major'] if reference_marks else None}
    counted = turned['distill'] is not None and turned['reference'] is not None
    majors = counted and turned['distill'] <= turned['reference']
    return {'chrfpp_not_lower_in_each_direction': score,
            'rows_turned_major_against_the_base': dict(turned, complete=counted),
            'no_more_rows_turned_major': majors if counted else None,
            'complete': not score or counted, 'holds': bool(score and majors)}


def decided(distill, reference, weak):
    """(status, new candidate) of the node from the gate of the candidate and its standing against the control."""
    if distill['status'] == 'BLOCKED':
        return 'BLOCKED', False
    if distill['status'] == 'PASS':
        if not weak['complete']:
            return 'BLOCKED', False
        return ('PASS' if weak['holds'] else 'COMPLETE_NEGATIVE'), weak['holds']
    return 'COMPLETE_NEGATIVE', False


def build(plan_name, runs, marks, batches=(), notes=(), out_name='receipt'):
    plan_path = common.RESULTS / NODE / ('plan-%s.json' % plan_name)
    plan = common.read_json(plan_path)
    missing = [arm for arm in k02_common.ARMS if arm not in runs]
    if missing:
        raise RuntimeError('arms without a run on dev192: %s' % ', '.join(missing))
    results = {arm: f01_node.candidate(runs[arm], runs[arm], marks.get(arm), node=NODE) for arm in k02_common.ARMS}
    distill, reference = results['distill'], results['reference']
    now = common.code_sha256(k02_common.CODE)
    steps = {arm: common.read_json(Path(runs[arm]) / 'train_receipt.json')['data']['steps_sha256'] for arm in k02_common.ARMS}
    comparison = against(f01_gate.records(Path(runs['distill']) / 'records.json'), f01_gate.records(Path(runs['reference']) / 'records.json'))
    # candidate() above has bound every marks file to its pair; here the classes are only counted
    weak = not_weaker(comparison, common.read_json(marks['distill'])['marks'] if 'distill' in marks else [],
                      common.read_json(marks['reference'])['marks'] if 'reference' in marks else [])
    status, new = decided(distill, reference, weak)
    value = {
        'node': NODE, 'title': common.node(NODE)['title'], 'status': status,
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': now, 'host': common.host_facts(),
        'plan': {'file': plan_path.name, 'sha256': common.sha256_file(plan_path), 'rule': plan['rule'], 'gate': plan['gate'],
                 'recipe': plan['recipe'], 'steps': plan['steps'], 'registered_after': plan.get('registered_after')},
        'code_against_the_plan': {'at_the_plan': plan['code_sha256'], 'now': now,
                                  'changed': sorted(name for name in plan['code_sha256'] if plan['code_sha256'].get(name) != now.get(name))},
        'base': {'arm': k02_common.ARM, 'meaning': 'Hy-MT3-1.8B HF weights in float16, the baseline of P01',
                 'records': distill['gate']['base']},
        'teacher': plan['teacher'],
        'arms': results,
        'same_steps_in_both_arms': steps['distill'] == steps['reference'],
        'comparison': {'distill_against_reference': comparison, 'not_weaker': weak,
                       'bootstrap': 'families resampled as the gate does; the two arms, not an arm against the base'},
        'usable_start': {'model': CAPACITY['name'], 'candidate': distill['name'] if new else None,
                         'adapter': distill['candidate_run']['adapter'] if new else None,
                         'meaning': ('the LoRA adapters of %s on the HF weights' % distill['name']) if new else
                                    'the original %s: the distillation arm did not pass the frozen gate above its '
                                    'same-source control; the adapters of both arms are kept as evidence only' % CAPACITY['name']},
        CAPACITY['usable_key']: True,
        'new_candidate': new,
        'control_passed_the_gate': reference['status'] == 'PASS',
        'readings': f01_node.separate(list(results.values())),
        'resources': {'lease_batches': [{'batch': name, 'max_minutes': minutes} for name, minutes in batches]},
        'failures_and_resume_points': list(notes),
        'not_proven': [
            'anything as an independent qualification: dev192 is exposed development and SCREEN-64 is inside it',
            'that the classes read here would be the classes of an author independent of the builder',
            'that the teacher translates better than the references: the standing of K01 is read from acceptance rates',
            'that a longer training, another window of the learning rate or token-level distillation would do otherwise: '
            'one recipe, one budget and one checkpoint an arm were registered and run',
        ] + ['%s: its classes were not read' % arm for arm, c in results.items() if not c['semantic']['read']],
        'scope': 'R39_DENSE_R1_%s_DISTILLATION_DEVELOPMENT_GATE_NOT_AN_INDEPENDENT_QUALIFICATION' % NODE,
    }
    return value, common.write_new(common.RESULTS / NODE / ('receipt-%s.json' % out_name), value)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--plan', required=True)
    cli.add_argument('--run', action='append', default=[], metavar='ARM=DIR', help='the run of an arm on dev192')
    cli.add_argument('--marks', action='append', default=[], metavar='ARM=FILE', help='the marks file of an arm (results/K02/)')
    cli.add_argument('--batch', action='append', default=[], metavar='NAME=MINUTES')
    cli.add_argument('--note', action='append', default=[], help='a failure or a resume point to record')
    cli.add_argument('--out', default='receipt', help='the receipt is results/K02/receipt-<out>.json')
    args = cli.parse_args()
    split = lambda items: dict(item.split('=', 1) for item in items)  # noqa: E731
    marks = {arm: common.RESULTS / NODE / name for arm, name in split(args.marks).items()}
    batches = [(item.split('=', 1)[0], int(item.split('=', 1)[1])) for item in args.batch]
    value, digest = build(args.plan, split(args.run), marks, batches, args.note, args.out)
    print(json.dumps({'node': NODE, 'status': value['status'], 'new_candidate': value['new_candidate'],
                      'arms': {arm: {'status': c['status'], 'steps': c['gate']['steps']} for arm, c in value['arms'].items()},
                      'not_weaker': value['comparison']['not_weaker'],
                      'against': {d: round(v['chrfpp_sentence_mean']['difference'], 4) for d, v in value['comparison']['distill_against_reference'].items()},
                      'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
