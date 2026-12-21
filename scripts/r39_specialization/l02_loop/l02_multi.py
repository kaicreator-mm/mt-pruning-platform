"""L02B: the Loop trained on the data of the best teacher, beside the plain 1.8B that trained on the same rows in the
same steps and the CE-only Loop of L02. CPU, torch-free (the tokenizer step and the training need the venv of the V100).

  python -I -B scripts/r39_specialization/l02_loop/l02_multi.py plan  --name NAME --teacher-node K02B --teacher-plan NAME
                                                 [--recipe KEY=VALUE ..] [--after TEXT]
  python -I -B scripts/r39_specialization/l02_loop/l02_multi.py train --plan NAME --out DIR [--arm ARM]
  python -I -B scripts/r39_specialization/l02_loop/l02_multi.py node  --plan NAME --run ARM=DIR [--run ARM=DIR]
                                    --teacher-run DIR [--marks ARM=FILE ..] [--kinds ARM=FILE ..]
                                    [--batch NAME=MINUTES ..] [--note TEXT ..] --out NAME

The rows and the steps are those of the distillation arm of a plan of K02B, K02C or K02E, read by hash through the
selection of K01E (k02_multi.rebuild): the Loop arm (loop_distill) and its equal-compute control
(equal_compute_nonloop_distill) train on exactly what the plain 1.8B of that arm trained on. The recipe is that of L02
(l02_common), the gate the one of F01, word for word; the number of steps is the number of the arm of K02, so that the
gains separate: the structure gain is loop_distill against equal_compute_nonloop_distill (the attempt of the node), the
teacher gain is the distillation arm of K02 against its reference control (the receipt of that node), and the CE-only
Loop of L02 is read beside. The node passes as L02 does (RULE of l02_common). Resumable across leases.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', NODES / 'p02_smoke', NODES / 'f01_sft', NODES / 'k01_teacher', NODES / 'k02_distill',
           NODES / 'l01_loop', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_gate  # noqa: E402
import f01_node  # noqa: E402
import f01_plan  # noqa: E402
import k02_multi  # noqa: E402
import k02_node  # noqa: E402
import k02_rows  # noqa: E402
import k02_train  # noqa: E402
import l02_common  # noqa: E402
import l02_node  # noqa: E402
import l02_plan  # noqa: E402
import l02_train  # noqa: E402
import p01_budget  # noqa: E402

NODE = 'L02B'
TEACHER_NODES = ('K02B', 'K02C', 'K02E')
CODE = sorted(set(l02_common.CODE) | {'l02_loop/l02_multi.py', 'k02_distill/k02_multi.py', 'k02_distill/k02_rows.py'})


def structure():
    """The window of L01 by its receipt and the shape of the attention of the base, as l02_plan.build reads them."""
    l01, l01_path, l01_digest = common.current_receipt('L01')
    if not l01 or l01['status'] != 'PASS':
        raise RuntimeError('L01 has not passed: no window is qualified')
    window = l01['window']['chosen']
    l01_plan = common.read_json(common.RESULTS / 'L01' / Path(l01['plan']['file']).name)
    hidden, layers = l01_plan['hidden_size'], l01_plan['layers']
    config = common.read_json(Path(p01_budget.HF[l02_common.MODEL]) / 'config.json')
    heads = config['num_attention_heads']
    attention = {'heads': heads, 'key_value_heads': config.get('num_key_value_heads') or heads,
                 'head_dim': config.get('head_dim') or hidden // heads}
    return {'l01_receipt': {'file': l01_path.name, 'sha256': l01_digest},
            'window': {'start': window['start'], 'size': window['size'], 'layers': window['layers'], 'score': window['score']},
            'hidden_size': hidden, 'layers': layers, 'attention': attention}


def build_plan(name, teacher_node, teacher_plan, data_root=k02_rows.DATA_ROOT, changes=None, after=None):
    """The plan of L02B over the distillation arm of a plan of a teacher node, written once under results/L02B/."""
    if teacher_node not in TEACHER_NODES:
        raise ValueError('%s is not a teacher arm of the multi-teacher increment' % teacher_node)
    plan_path = common.RESULTS / teacher_node / ('plan-%s.json' % teacher_plan)
    plan = common.read_json(plan_path)
    if plan.get('node') != teacher_node or 'distill' not in plan.get('arms', {}):
        raise RuntimeError('not a distillation plan of %s' % teacher_node)
    steps, arms, cal = k02_multi.rebuild(teacher_node, plan, data_root)
    digest = k02_train.steps_digest(steps['distill'])
    rows = arms['distill']
    base = common.read_json(common.RESULTS / 'P01' / (l02_common.ARM + '.worker_receipt.json'))
    recipe = dict(l02_common.RECIPE)
    recipe.update({k: f01_plan.number(v) for k, v in (changes or {}).items()})
    members = {arm: dict(l02_common.ARMS[arm], group='distill') for arm in l02_common.DISTILL_ARMS}
    by_direction = {d: sum(r['direction'] == d for r in rows) for d in common.DIRECTIONS}
    if min(by_direction.values()) < recipe['rows_per_direction_per_step']:
        raise RuntimeError('a direction has fewer rows than one step holds')
    total = len(steps['distill'])
    shape = structure()
    value = {
        'node': NODE, 'part': 'loop_training_plan', 'status': 'REGISTERED_BEFORE_TRAINING', 'name': name,
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(CODE), 'host': common.host_facts(),
        'model': l02_common.MODEL, 'runtime_arm': l02_common.ARM,
        'base': {'arm': l02_common.ARM, 'meaning': 'Hy-MT3-1.8B HF weights in float16, the baseline of P01',
                 'hf_directory': p01_budget.HF[l02_common.MODEL],
                 'baseline_records': base['records']['location'] + '/records.json',
                 'baseline_records_sha256': base['records']['sha256'], 'baseline_budget_sha256': base['budget']['sha256']},
        'structure': dict(shape, trainable_parameters={
            arm: l02_common.trainable_count(spec['kind'], shape['hidden_size'], shape['layers'], recipe, shape['attention'])
            for arm, spec in members.items()}),
        'arms': members, 'attempts': [list(l02_common.ATTEMPTS[1])],
        'teacher': dict(plan['teacher'], teacher_node=teacher_node,
                        teacher_plan={'file': plan_path.name, 'sha256': common.sha256_file(plan_path)},
                        common=plan['common'], interim_without_gemini=plan['interim_without_gemini'],
                        meaning='the sequences the plain 1.8B of %s trained on, rows and steps alike' % teacher_node),
        'data': {'dataset': 'the rows and the steps of the distillation arm of %s (%s): the %d sequences of the teacher over the '
                            'common sources of the K01E selection; the cal rows of the SFT pool are read for diagnosis only'
                            % (teacher_node, plan_path.name, len(rows)),
                 'inputs': dict(plan['data']['inputs'], steps_sha256=digest),
                 'cal_rows': {d: sum(r['direction'] == d for r in cal) for d in common.DIRECTIONS},
                 'rows': by_direction, 'supervised_tokens': plan['data']['supervised_tokens']['distill'],
                 'max_sequence': recipe['max_sequence']},
        'recipe': recipe,
        'steps': {'distill': {'per_epoch': plan['steps']['per_epoch'], 'epochs': plan['recipe']['epochs'], 'total': total,
                              'warmup': max(1, int(recipe['warmup_share'] * total)), 'checkpoints': [total], 'sha256': digest,
                              'drawn_by': 'the plan %s of %s, not again here' % (plan_path.name, teacher_node)}},
        'selection': l02_common.RULE['selection'], 'rule': l02_common.RULE,
        'gate': dict(l02_common.GATE, **l02_plan.READINGS),
        'registered_after': after or 'the first plan of the node: the Loop on the data of the best teacher as the K02 arms stand',
        'scope': 'R39_DENSE_R1_L02B_LOOP_TRAINING_PLAN_REGISTERED_BEFORE_TRAINING',
    }
    return value, common.write_new(common.RESULTS / NODE / ('plan-%s.json' % name), value)


def rebuild(plan, data_root=k02_rows.DATA_ROOT):
    """The rows, the steps and the cal rows of a registered plan, built again and checked against what it registered."""
    teacher = plan['teacher']
    plan_path = common.RESULTS / teacher['teacher_node'] / teacher['teacher_plan']['file']
    if common.sha256_file(plan_path) != teacher['teacher_plan']['sha256']:
        raise RuntimeError('the plan of the teacher arm changed since the plan of L02B was registered')
    steps, arms, cal = k02_multi.rebuild(teacher['teacher_node'], common.read_json(plan_path), data_root)
    if k02_train.steps_digest(steps['distill']) != plan['steps']['distill']['sha256']:
        raise RuntimeError('the steps are not those of the plan')
    return steps['distill'], arms['distill'], cal


def train(name, out, data_root=k02_rows.DATA_ROOT, wanted=(), device=None):
    """The arms of the plan that have no training receipt yet, each on the rows and the steps of the arm of K02."""
    plan = common.read_json(common.RESULTS / NODE / ('plan-%s.json' % name))
    if plan['status'] != 'REGISTERED_BEFORE_TRAINING' or plan['node'] != NODE:
        raise RuntimeError('the plan is not registered for %s' % NODE)
    if common.code_sha256(CODE) != plan['code_sha256']:
        raise RuntimeError('the code changed since the plan was registered: register another plan with its reason')
    steps, rows, cal = rebuild(plan, data_root)
    window = (plan['structure']['window']['start'], plan['structure']['window']['size'])
    for arm in wanted or list(plan['arms']):
        if (Path(out) / arm / 'train_receipt.json').is_file():
            print(json.dumps({'node': NODE, 'arm': arm, 'status': 'TRAINED_ALREADY', 'at': common.now()}), flush=True)
            continue
        value = l02_train.train(arm, rows, steps, cal, plan, Path(out) / arm, window, device=device, node=NODE)
        print(json.dumps({'node': NODE, 'arm': arm, 'status': value['status'], 'checks': value['checks'],
                          'training_quality': value['training_quality'], 'actual_training_tokens': value['actual_training_tokens'],
                          'wall_seconds': value['wall_seconds']}), flush=True)
    return 0


def attribution(plan, runs, teacher_run):
    """The gains apart: the teacher gain from the receipt of the node of the arm, the structure gain from the attempt
    of this node, and the Loop on the data of the teacher against the plain 1.8B on the same rows and steps."""
    node = plan['teacher']['teacher_node']
    receipt, path, digest = common.current_receipt(node)
    out = {'teacher_node': node, 'teacher_gain': None, 'ce_only_loop': None}
    if receipt and receipt.get('comparison'):
        out['teacher_gain'] = {'receipt': {'file': path.name, 'sha256': digest}, 'status': receipt['status'],
                               'distill_against_reference': {d: v['chrfpp_sentence_mean']['difference']
                                                             for d, v in receipt['comparison']['distill_against_reference'].items()},
                               'not_weaker': receipt['comparison']['not_weaker']}
    l02, l02_path, l02_digest = common.current_receipt('L02')
    if l02:
        out['ce_only_loop'] = {'receipt': {'file': l02_path.name, 'sha256': l02_digest}, 'status': l02['status'],
                               'attempts': [{'loop': a['loop'], 'status': a['status']} for a in l02.get('attempts', [])]}
    if teacher_run and 'loop_distill' in runs:
        against = k02_node.against(f01_gate.records(Path(runs['loop_distill']) / 'records.json'),
                                   f01_gate.records(Path(teacher_run) / 'records.json'))
        out['loop_on_the_teacher_data_against_the_plain_1_8b_on_the_same_rows'] = {
            d: {'rows': v['rows'], 'chrfpp_sentence_mean_difference': v['chrfpp_sentence_mean']['difference'],
                'family_bootstrap_95': v['chrfpp_sentence_mean']['family_bootstrap_95']} for d, v in against.items()}
        out['teacher_run'] = str(teacher_run)
    return out


def build_receipt(plan_name, runs, marks, kinds, batches=(), notes=(), out_name='receipt', teacher_run=None):
    plan = common.read_json(common.RESULTS / NODE / ('plan-%s.json' % plan_name))
    return l02_node.build([plan_name], runs, marks, kinds, batches, notes, out_name, node=NODE,
                          attribution=attribution(plan, runs, teacher_run))


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = cli.add_subparsers(dest='step', required=True)
    p = action.add_parser('plan')
    p.add_argument('--name', required=True)
    p.add_argument('--teacher-node', choices=TEACHER_NODES, required=True)
    p.add_argument('--teacher-plan', required=True)
    p.add_argument('--data-root', default=k02_rows.DATA_ROOT)
    p.add_argument('--recipe', action='append', default=[], metavar='KEY=VALUE')
    p.add_argument('--after')
    p = action.add_parser('train')
    p.add_argument('--plan', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--arm', action='append', choices=l02_common.DISTILL_ARMS)
    p.add_argument('--data-root', default=k02_rows.DATA_ROOT)
    p.add_argument('--device')
    p = action.add_parser('node')
    p.add_argument('--plan', required=True)
    p.add_argument('--run', action='append', default=[], metavar='ARM=DIR')
    p.add_argument('--teacher-run', help='the run of the distillation arm of K02 on dev192')
    p.add_argument('--marks', action='append', default=[], metavar='ARM=FILE')
    p.add_argument('--kinds', action='append', default=[], metavar='ARM=FILE')
    p.add_argument('--batch', action='append', default=[], metavar='NAME=MINUTES')
    p.add_argument('--note', action='append', default=[])
    p.add_argument('--out', default='receipt')
    args = cli.parse_args()
    split = lambda items: dict(item.split('=', 1) for item in items)  # noqa: E731
    if args.step == 'plan':
        changes = dict(f01_plan.changes(list(args.recipe), args.after))
        value, digest = build_plan(args.name, args.teacher_node, args.teacher_plan, args.data_root, changes, args.after)
        print(json.dumps({'node': NODE, 'plan': args.name, 'steps': value['steps'], 'rows': value['data']['rows'],
                          'sha256': digest}, ensure_ascii=False))
        return 0
    if args.step == 'train':
        return train(args.plan, args.out, args.data_root, args.arm, args.device)
    batches = [(item.split('=', 1)[0], int(item.split('=', 1)[1])) for item in args.batch]
    bound = lambda items: {arm: common.RESULTS / name for arm, name in split(items).items()}  # noqa: E731
    value, digest = build_receipt(args.plan, split(args.run), bound(args.marks), bound(args.kinds), batches, args.note, args.out,
                                  args.teacher_run)
    print(json.dumps({'node': NODE, 'status': value['status'], 'new_candidate': value['new_candidate'],
                      'arms': {arm: c['status'] for arm, c in value['arms'].items()},
                      'attempts': [{'loop': a['loop'], 'status': a['status']} for a in value['attempts']],
                      'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
