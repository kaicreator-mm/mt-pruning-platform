"""F01 and F02: the fine-tuning of one capacity on the SFT fit pairs of D03, fixed before any training. CPU.

  python -I -B scripts/r39_specialization/f01_sft/f01_plan.py [--arm NAME] [--name NAME] [--weighting direction]
  python -I -B scripts/r39_specialization/f02_sft/f02_plan.py --arm NAME --name NAME [--weighting direction]

Writes results/<node>/plan-<name>.json once: the data and its identity, every number of the recipe, the
steps, the rule that selects the checkpoint and the thresholds of the development gate. The gate is
the one the plan README states; nothing here lowers it.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES_DIR = HERE.parent
for _p in (HERE, NODES_DIR, NODES_DIR / 'p01_baseline', NODES_DIR / 'p02_smoke'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import p01_budget  # noqa: E402
import common  # noqa: E402
import f01_train  # noqa: E402

NODE = 'F01'
WEIGHTINGS = ('tokens', 'direction')
GATE = {
    'screen_64': 'paired with the base on the same runtime (HF float16, greedy, no penalty, the budget registered '
                 'in P01): the sentence-mean chrF++ difference of each direction is not negative, and at most one '
                 'row becomes major',
    'full_dev192': 'both directions: sentence-mean chrF++ and corpus-level chrF++ not lower than the base, the '
                   'correct share not lower, no row becomes major, at least one net repair, and no more rows ending '
                   'at the budget',
    'classes': 'correct, minor and major as R7 defined them, read by one author on the pairs of a row; the '
               'mechanical step comes first and the classes are read only for a candidate that passes it',
    'negative': 'a candidate that does not pass keeps the original model as the usable start of this capacity',
}
# What differs between the two capacities: the model, the runtime arm its base was read on in P01, the
# micro-batch that fits the card, and the readings the Task DAG asks of the node beside the gate
CAPACITIES = {
    'F01': {'model': 'hy-mt3-1.8b', 'base_arm': 'hf18-fp16',
            'base_meaning': 'Hy-MT3-1.8B HF weights in float16', 'readings': {}},
    'F02': {'model': 'hy-mt3-7b', 'base_arm': 'hf7-nf4',
            'base_meaning': 'Hy-MT3-7B HF weights in NF4 with float16 compute', 'microbatch_rows': 1,
            'precision': 'NF4 base with float16 compute, float32 adapters',
            'readings': {
                'truncation': 'read on its own for each arm and direction: the rows that end at the registered budget '
                               'and those that stop within a tenth of it',
                'naturalness': 'the Burmese fluency of each zh-my answer, natural, awkward or broken, read by the '
                               'author of the classes',
                'severe_errors': 'the major class of each answer on its own: wrong meaning, a changed key fact, an '
                                 'omitted main clause, or unintelligible'}},
}


# Why a plan other than the first of a node was registered, read from the receipts that came before it
REGISTERED_AFTER = {
    'F01': {'tokens': None,
            'direction': 'plan-attention-micro4.json: its candidate kept zh-my on dev192 and lost my-zh; the first '
                         'plan of the node weighed the supervised tokens, zh-my about ten to one'},
    'F02': {'tokens': None,
            'direction': 'F01: the candidate weighed by tokens lost my-zh on dev192 and the one weighed per direction '
                         'passed the mechanical step of the gate; the supervised tokens of the 7B are zh-my about '
                         'sixteen to one'},
}


def number(text):
    """A recipe value as it is written on the command line: an integer when it reads as one."""
    return int(text) if text.isdigit() else float(text)


def build(arm, name=None, data_root='/home/cc/.cache/mt-pruning/r39-r1-data', weighting='tokens', node=NODE, base_receipt=None,
          changes=None, after=None):
    """The plan of one arm of one capacity; the weighting `direction` is registered after the first candidate of F01
    kept zh-my and lost a little of my-zh on the development panel: its steps weigh both directions alike. `changes`
    replaces numbers of the recipe and `after` says why, read from the receipts that came before."""
    name = name or arm
    if weighting not in WEIGHTINGS:
        raise ValueError('unknown loss weighting %r' % weighting)
    capacity = CAPACITIES[node]
    model = capacity['model']
    rows, facts = f01_train.sft_rows(data_root, model)
    base = base_receipt or common.read_json(common.RESULTS / 'P01' / (capacity['base_arm'] + '.worker_receipt.json'))
    recipe = dict(f01_train.RECIPE, modules=list(f01_train.MODULES[arm]), lora=f01_train.LORA, loss_weighting=weighting,
                  microbatch_rows=capacity.get('microbatch_rows', f01_train.RECIPE['microbatch_rows']),
                  precision=capacity.get('precision', f01_train.RECIPE['precision']))
    recipe.update({k: number(v) for k, v in (changes or {}).items()})
    if weighting == 'direction':
        recipe['loss'] = ('the mean over the two directions of the token-mean cross-entropy of the direction over '
                          'the translation and the end token; every step holds both directions in equal numbers')
    per_epoch = min(sum(r['role'] == 'fit' and r['direction'] == d and r['length'] <= recipe['max_sequence'] for r in rows)
                    for d in common.DIRECTIONS) // recipe['rows_per_direction_per_step']
    total = per_epoch * recipe['epochs']
    counts = {role: {d: sum(r['role'] == role and r['direction'] == d for r in rows) for d in common.DIRECTIONS}
              for role in ('fit', 'cal', 'dev_probe')}
    value = {
        'node': node, 'part': 'sft_plan', 'arm': arm, 'name': name, 'status': 'REGISTERED_BEFORE_TRAINING',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(['f01_sft/f01_plan.py', 'f01_sft/f01_train.py']), 'host': common.host_facts(),
        'model': model, 'runtime_arm': f01_train.MODELS[model],
        'base': {'arm': capacity['base_arm'], 'meaning': capacity['base_meaning'], 'hf_directory': p01_budget.HF[model],
                 'baseline_records': base['records']['location'] + '/records.json',
                 'baseline_records_sha256': base['records']['sha256'], 'baseline_budget_sha256': base['budget']['sha256']},
        'data': {'dataset': 'D03, pool SFT (FT, B2, B6), the rows with the role fit are trained on, cal selects, '
                            'dev_probe is not read by this node; the tokens are those of the tokenizer of this model',
                 'inputs': facts, 'rows': counts,
                 'max_sequence': recipe['max_sequence'],
                 'rows_over_max_sequence': sum(r['length'] > recipe['max_sequence'] for r in rows),
                 'fit_rows_over_max_sequence': {d: sum(r['role'] == 'fit' and r['direction'] == d
                                                       and r['length'] > recipe['max_sequence'] for r in rows)
                                                for d in common.DIRECTIONS}},
        'recipe': recipe, 'steps': {'per_epoch': per_epoch, 'total': total,
                                    'warmup': max(1, int(recipe['warmup_share'] * total)),
                                    'checkpoints': sorted({n for n in range(recipe['cal_every'], total + 1, recipe['cal_every'])} | {total})},
        'selection': ('the checkpoint with the lowest token-mean cross-entropy on the cal rows; ties go to the later step'
                      if weighting == 'tokens' else
                      'the checkpoint with the lowest mean over the two directions of the token-mean cross-entropy '
                      'on the cal rows; ties go to the later step'),
        'registered_after': after or REGISTERED_AFTER[node][weighting],
        'gate': dict(GATE, **capacity['readings']),
        'scope': 'R39_DENSE_R1_%s_SFT_PLAN_REGISTERED_BEFORE_TRAINING' % node,
    }
    return value


def arguments(parser):
    """The options both plan commands share."""
    parser.add_argument('--arm', choices=sorted(f01_train.MODULES), default='attention')
    parser.add_argument('--name', help='the name of the plan file (default: the arm)')
    parser.add_argument('--weighting', choices=WEIGHTINGS, default='tokens')
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    parser.add_argument('--recipe', action='append', default=[], metavar='KEY=VALUE',
                        help='a number of the recipe replaced, as epochs=1 or lr=5e-5; each needs its reason in --after')
    parser.add_argument('--after', help='why this plan was registered after the ones before it')
    return parser


def changes(items, after=None):
    """The recipe numbers replaced on the command line; a replaced number needs its reason."""
    out = {}
    for item in items:
        key, value = item.split('=', 1)
        if key not in f01_train.RECIPE or key in ('loss', 'loss_weighting', 'precision', 'decay', 'optimizer'):
            raise ValueError('%s is not a number of the recipe that a plan may replace' % key)
        out[key] = value
    if out and not after:
        raise ValueError('a changed recipe needs its reason in --after')
    return out


def write(value, node):
    """The plan into the results of its node, once."""
    return common.write_new(common.RESULTS / node / ('plan-%s.json' % value['name']), value)


def main():
    args = arguments(argparse.ArgumentParser()).parse_args()
    value = build(args.arm, args.name, args.data_root, args.weighting, changes=changes(args.recipe, args.after), after=args.after)
    digest = write(value, NODE)
    print(json.dumps({'node': NODE, 'arm': args.arm, 'model': value['model'], 'steps': value['steps'],
                      'rows': value['data']['rows'], 'over': value['data']['rows_over_max_sequence'],
                      'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
