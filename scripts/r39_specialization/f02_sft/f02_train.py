"""F02: the 7B fine-tuned on the SFT fit pairs of D03, with the checkpoint chosen on the cal rows.
GPU, under the #27 lease, after f02_plan.py has registered the arm.

  python -I -B scripts/r39_specialization/f02_sft/f02_train.py --arm attention --plan NAME --out DIR

The training is the one of F01 (f01_train.py) on the 7B: QLoRA, adapters in float32 on a base in NF4
with float16 compute, the tokens of the tokenizer of the 7B, the same steps, schedule and selection.
A step is run as micro-batches of one row. Raw text and token ids stay on the V100.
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
import f01_train  # noqa: E402

NODE = 'F02'
MODEL = 'hy-mt3-7b'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=sorted(f01_train.MODULES), default='attention')
    parser.add_argument('--plan', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--data-root', default='/home/cc/.cache/mt-pruning/r39-r1-data')
    args = parser.parse_args()
    plan = common.read_json(common.RESULTS / NODE / ('plan-%s.json' % args.plan))
    if plan['status'] != 'REGISTERED_BEFORE_TRAINING' or plan['model'] != MODEL:
        raise SystemExit('the plan is not a registered plan of the 7B')
    value = f01_train.train(args.arm, args.out, plan, args.data_root, model=MODEL, node=NODE)
    print(json.dumps({k: value[k] for k in ('arm', 'model', 'status', 'checks', 'selected', 'training_quality',
                                            'actual_training_tokens', 'wall_seconds')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
