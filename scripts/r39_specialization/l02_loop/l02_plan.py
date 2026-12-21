"""L02: the plan of the arms, fixed before any training. CPU; the tokenizer step needs transformers (the V100).

  python -I -B scripts/r39_specialization/l02_loop/l02_plan.py --name NAME [--set FILE ..] [--epochs N]
                                                [--recipe KEY=VALUE ..] [--after TEXT]

Without teacher sets the plan holds the four CE arms; with them the two distillation arms beside. Writes
results/L02/plan-<name>.json once: the window of L01 by its receipt, the rows of each group of arms by direction,
the parameters of an arm, every number of the recipe, the steps, the rule of the node and the gate of F01 word
for word. Nothing here lowers or raises the gate.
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
import f01_plan  # noqa: E402
import f01_train  # noqa: E402
import k01_review  # noqa: E402
import k02_plan  # noqa: E402
import l02_common  # noqa: E402
import l02_rows  # noqa: E402
import p01_budget  # noqa: E402

NODE = l02_common.NODE
READINGS = dict(k02_plan.READINGS, relation_errors=l02_common.RULE['relation_errors'])


def build(name, data_root=l02_rows.DATA_ROOT, sets=(), changes=None, after=None):
    """The plan over the admitted loop rows under the L01 receipt recorded last; a replaced number of the recipe
    needs its reason in `after`. With teacher sets the distillation arms join, under the K01 qualification."""
    l01, l01_path, l01_digest = common.current_receipt('L01')
    if not l01 or l01['status'] != 'PASS':
        raise RuntimeError('L01 has not passed: no window is qualified')
    window = l01['window']['chosen']
    l01_plan = common.read_json(common.RESULTS / 'L01' / Path(l01['plan']['file']).name)
    hidden, layers = l01_plan['hidden_size'], l01_plan['layers']
    config = common.read_json(Path(p01_budget.HF[l02_common.MODEL]) / 'config.json')     # the shape of the attention
    heads = config['num_attention_heads']                                                 # of the base, as its weights state it
    attention = {'heads': heads, 'key_value_heads': config.get('num_key_value_heads') or heads,
                 'head_dim': config.get('head_dim') or hidden // heads}
    groups, _, facts = l02_rows.build(data_root, sets)
    base = common.read_json(common.RESULTS / 'P01' / (l02_common.ARM + '.worker_receipt.json'))
    recipe = dict(l02_common.RECIPE)
    recipe.update({k: f01_plan.number(v) for k, v in f01_plan.changes(['%s=%s' % item for item in sorted((changes or {}).items())], after).items()})
    size = recipe['rows_per_direction_per_step']
    members = dict(l02_common.ARMS) if sets else {arm: l02_common.ARMS[arm] for arm in l02_common.CE_ARMS}
    counts = {'ce': facts['fit_rows']}
    if sets:
        counts['distill'] = facts['distill']['rows']
        k01, _, k01_digest = common.current_receipt('K01')
        if not k01 or k01['status'] != 'PASS':
            raise RuntimeError('K01 has not passed: no teacher set is admitted for training')
        for d in common.DIRECTIONS:
            if counts['distill'][d] < k01_review.MINIMUM:
                raise RuntimeError('the teacher set of the loop rows has fewer than %d accepted candidates in %s' % (k01_review.MINIMUM, d))
    steps = {}
    for group, rows in counts.items():
        if min(rows.values()) < size:
            raise RuntimeError('a direction of the %s rows has fewer rows than one step holds' % group)
        per_epoch = min(rows.values()) // size
        total = per_epoch * recipe['epochs']
        if total < 1:
            raise RuntimeError('no step to train the %s arms' % group)
        steps[group] = {'per_epoch': per_epoch, 'total': total, 'warmup': max(1, int(recipe['warmup_share'] * total)), 'checkpoints': [total]}
    value = {
        'node': NODE, 'part': 'loop_training_plan', 'status': 'REGISTERED_BEFORE_TRAINING', 'name': name,
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(l02_common.CODE), 'host': common.host_facts(),
        'model': l02_common.MODEL, 'runtime_arm': l02_common.ARM,
        'base': {'arm': l02_common.ARM, 'meaning': 'Hy-MT3-1.8B HF weights in float16, the baseline of P01',
                 'hf_directory': p01_budget.HF[l02_common.MODEL],
                 'baseline_records': base['records']['location'] + '/records.json',
                 'baseline_records_sha256': base['records']['sha256'], 'baseline_budget_sha256': base['budget']['sha256']},
        'structure': {'l01_receipt': {'file': l01_path.name, 'sha256': l01_digest},
                      'window': {'start': window['start'], 'size': window['size'], 'layers': window['layers'], 'score': window['score']},
                      'hidden_size': hidden, 'layers': layers, 'attention': attention, 'trainable_parameters': {
                          arm: l02_common.trainable_count(spec['kind'], hidden, layers, recipe, attention)
                          for arm, spec in members.items()}},
        'arms': {arm: dict(spec, group=('distill' if spec.get('targets') == 'teacher' else 'ce')) for arm, spec in members.items()},
        'attempts': [list(pair) for pair in l02_common.ATTEMPTS if all(arm in members for arm in pair)],
        'data': {'dataset': 'the complete control groups of the loop pool (L and B5) the readers admitted, role fit; the '
                            'distillation arms: those rows whose teacher candidate the readers accepted; the cal rows of the '
                            'SFT pool are read for diagnosis only and dev_probe by nobody',
                 'inputs': {k: facts[k] for k in ('rows.jsonl', 'tokens-%s.jsonl' % l02_common.MODEL, 'loop_review_sha256', 'fit_rows')},
                 'cal_rows': facts['cal_rows'], 'max_sequence': recipe['max_sequence']},
        'recipe': recipe, 'steps': steps,
        'selection': l02_common.RULE['selection'], 'rule': l02_common.RULE,
        'gate': dict(l02_common.GATE, **READINGS),
        'registered_after': after or 'the first plan of the node: the four CE arms on the admitted loop rows',
        'scope': 'R39_DENSE_R1_%s_LOOP_TRAINING_PLAN_REGISTERED_BEFORE_TRAINING' % NODE,
    }
    if sets:
        value['teacher'] = {'k01_receipt': {'file': common.current_receipt('K01')[1].name, 'sha256': k01_digest},
                            'sets': facts['distill']['sets'], 'rows': facts['distill']['rows'],
                            'rows_excluded_over_max_sequence': facts['distill']['rows_excluded_over_max_sequence'],
                            'token_sha256': facts['distill']['token_sha256'],
                            'meaning': 'sequence distillation with hard targets, the teacher sequences of the same rows; '
                                       'no token-level KL across the two models'}
    return value


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--name', required=True)
    cli.add_argument('--set', action='append', default=[], type=Path, help='a teacher set of the loop rows; with them come the distillation arms')
    cli.add_argument('--data-root', default=l02_rows.DATA_ROOT)
    cli.add_argument('--epochs', type=int, help='passes over the admitted rows (default %d); needs --after' % l02_common.EPOCHS)
    cli.add_argument('--recipe', action='append', default=[], metavar='KEY=VALUE')
    cli.add_argument('--after', help='why this plan was registered after the ones before it')
    args = cli.parse_args()
    changes = dict(item.split('=', 1) for item in f01_plan.changes(
        list(args.recipe) + (['epochs=%d' % args.epochs] if args.epochs else []), args.after))
    value = build(args.name, args.data_root, args.set, changes, args.after)
    digest = common.write_new(common.RESULTS / NODE / ('plan-%s.json' % value['name']), value)
    print(json.dumps({'node': NODE, 'plan': value['name'], 'arms': sorted(value['arms']), 'steps': value['steps'],
                      'rows': value['data']['inputs']['fit_rows'], 'distill_rows': (value.get('teacher') or {}).get('rows'),
                      'trainable_parameters': value['structure']['trainable_parameters'], 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
