"""F02: the plan of the 7B fine-tuning, written with the builder F01 uses. CPU.

  python -I -B scripts/r39_specialization/f02_sft/f02_plan.py --arm NAME --name NAME [--weighting direction]

Writes results/F02/plan-<name>.json once: the data and its identity under the tokenizer of the 7B, every
number of the recipe, the steps, the rule that selects the checkpoint and the thresholds of the
development gate, with the readings the Task DAG asks of this node beside it: truncation, naturalness
and severe errors, each read on its own.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES_DIR = HERE.parent
for _p in (NODES_DIR, NODES_DIR / 'f01_sft', NODES_DIR / 'p01_baseline', NODES_DIR / 'p02_smoke'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_plan  # noqa: E402
import f01_train  # noqa: E402

NODE = 'F02'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=sorted(f01_train.MODULES), default='attention')
    parser.add_argument('--name', help='the name of the plan file (default: the arm)')
    parser.add_argument('--weighting', choices=f01_plan.WEIGHTINGS, default='tokens')
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    args = parser.parse_args()
    value = f01_plan.build(args.arm, args.name, args.data_root, args.weighting, NODE)
    digest = f01_plan.write(value, NODE)
    print(json.dumps({'node': NODE, 'arm': args.arm, 'model': value['model'], 'steps': value['steps'],
                      'rows': value['data']['rows'], 'over': value['data']['rows_over_max_sequence'],
                      'fit_over': value['data']['fit_rows_over_max_sequence'], 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
