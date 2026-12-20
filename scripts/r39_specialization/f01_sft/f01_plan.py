"""F01: the fine-tuning of the 1.8B on the SFT fit pairs of D03, fixed before any training. CPU.

  python -I -B scripts/r39_specialization/f01_sft/f01_plan.py [--arm NAME]

Writes results/F01/plan-<arm>.json once: the data and its identity, every number of the recipe, the
steps, the rule that selects the checkpoint and the thresholds of the development gate. The gate is
the one the plan README states; nothing here lowers it.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (HERE, NODES, NODES / 'p01_baseline', NODES / 'p02_smoke'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import p01_budget  # noqa: E402
import common  # noqa: E402
import f01_train  # noqa: E402

NODE = 'F01'
GATE = {
    'screen_64': 'paired with the base on the same runtime (HF float16, greedy, no penalty, the budget registered '
                 'in P01): the sentence-mean chrF++ difference of each direction is not negative, and at most one '
                 'row becomes major',
    'full_dev192': 'both directions: sentence-mean chrF++ and corpus-level chrF++ not lower than the base, the '
                   'correct share not lower, no row becomes major, at least one net repair, and no more rows ending '
                   'at the budget',
    'classes': 'correct, minor and major as R7 defined them, read by one author on the pairs of a row; the '
               'mechanical step comes first and the classes are read only for a candidate that passes it',
    'negative': 'a candidate that does not pass keeps the original 1.8B as the usable start of this capacity',
}


WEIGHTINGS = ('tokens', 'direction')


def build(arm, name=None, data_root='/home/cc/.cache/mt-pruning/r39-r1-data', weighting='tokens'):
    """The plan of one arm; the weighting `direction` is registered after the first candidate of the node
    kept zh-my and lost a little of my-zh on the development panel: its steps weigh both directions alike."""
    name = name or arm
    if weighting not in WEIGHTINGS:
        raise ValueError('unknown loss weighting %r' % weighting)
    rows, facts = f01_train.sft_rows(data_root)
    base = common.read_json(common.RESULTS / 'P01' / 'hf18-fp16.worker_receipt.json')
    recipe = dict(f01_train.RECIPE, modules=list(f01_train.MODULES[arm]), lora=f01_train.LORA, loss_weighting=weighting)
    if weighting == 'direction':
        recipe['loss'] = ('the mean over the two directions of the token-mean cross-entropy of the direction over '
                          'the translation and the end token; every step holds both directions in equal numbers')
    per_epoch = min(sum(r['role'] == 'fit' and r['direction'] == d for r in rows) for d in common.DIRECTIONS) \
        // recipe['rows_per_direction_per_step']
    total = per_epoch * recipe['epochs']
    counts = {role: {d: sum(r['role'] == role and r['direction'] == d for r in rows) for d in common.DIRECTIONS}
              for role in ('fit', 'cal', 'dev_probe')}
    value = {
        'node': NODE, 'part': 'sft_plan', 'arm': arm, 'name': name, 'status': 'REGISTERED_BEFORE_TRAINING',
        'recorded_at': common.now(), 'operator': p01_budget.OPERATOR, 'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(['f01_sft/f01_plan.py', 'f01_sft/f01_train.py']), 'host': common.host_facts(),
        'base': {'arm': 'hf18-fp16', 'meaning': 'Hy-MT3-1.8B HF weights in float16', 'hf_directory': p01_budget.HF['hy-mt3-1.8b'],
                 'baseline_records': base['records']['location'] + '/records.json',
                 'baseline_records_sha256': base['records']['sha256'], 'baseline_budget_sha256': base['budget']['sha256']},
        'data': {'dataset': 'D03, pool SFT (FT, B2, B6), the rows with the role fit are trained on, cal selects, '
                            'dev_probe is not read by this node', 'inputs': facts, 'rows': counts,
                 'max_sequence': recipe['max_sequence'],
                 'rows_over_max_sequence': sum(r['length'] > recipe['max_sequence'] for r in rows)},
        'recipe': recipe, 'steps': {'per_epoch': per_epoch, 'total': total,
                                    'warmup': max(1, int(recipe['warmup_share'] * total)),
                                    'checkpoints': sorted({n for n in range(recipe['cal_every'], total + 1, recipe['cal_every'])} | {total})},
        'selection': ('the checkpoint with the lowest token-mean cross-entropy on the cal rows; ties go to the later step'
                      if weighting == 'tokens' else
                      'the checkpoint with the lowest mean over the two directions of the token-mean cross-entropy '
                      'on the cal rows; ties go to the later step'),
        'registered_after': (None if weighting == 'tokens' else
                             'plan-attention-micro4.json: its candidate kept zh-my on dev192 and lost my-zh; the '
                             'first plan of the node measured its supervised tokens zh-my about ten to one'),
        'gate': GATE,
        'scope': 'R39_DENSE_R1_F01_SFT_PLAN_REGISTERED_BEFORE_TRAINING',
    }
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=sorted(f01_train.MODULES), default='attention')
    parser.add_argument('--name', help='the name of the plan file (default: the arm)')
    parser.add_argument('--weighting', choices=WEIGHTINGS, default='tokens')
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    args = parser.parse_args()
    value = build(args.arm, args.name, args.data_root, args.weighting)
    digest = common.write_new(common.RESULTS / NODE / ('plan-%s.json' % value['name']), value)
    print(json.dumps({'node': NODE, 'arm': args.arm, 'steps': value['steps'], 'rows': value['data']['rows'],
                      'over': value['data']['rows_over_max_sequence'], 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
