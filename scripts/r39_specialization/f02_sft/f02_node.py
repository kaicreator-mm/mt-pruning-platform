"""F02: the receipt of the node over its candidates, written with the builder F01 uses. Torch-free.

  python -I -B scripts/r39_specialization/f02_sft/f02_node.py --run RUN_DIR ... --train TRAIN_DIR ... [--marks NAME=FILE ...]

Each candidate is the 7B with one trained adapter set and its run on dev192 beside the 7B base of P01
(NF4, the same runtime and budget), paired row by row by f01_gate.py. The gate is the one of F01; the
readings the Task DAG asks of this node, truncation, naturalness and severe errors, stand beside it.
The first candidate that passes is the usable start of this capacity; when none does, the original 7B
stays the usable start.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES_DIR = HERE.parent
for _p in (NODES_DIR, NODES_DIR / 'f01_sft', NODES_DIR / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import f01_node  # noqa: E402

NODE = 'F02'
CAPACITY = {'name': 'Hy-MT3-7B', 'arm': 'hf7-nf4', 'meaning': 'Hy-MT3-7B HF weights in NF4 with float16 compute',
            'usable_key': 'usable7'}
CODE = f01_node.CODE + ['f02_sft/f02_plan.py', 'f02_sft/f02_train.py', 'f02_sft/f02_node.py']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', nargs='+', action='extend', required=True,
                        help='the candidate run directories, in the order tried; the option may be repeated')
    parser.add_argument('--train', nargs='+', action='extend', required=True,
                        help='their training directories, in the same order; the option may be repeated')
    parser.add_argument('--marks', nargs='*', default=[], help='NAME=FILE: the classes an author wrote for a candidate')
    parser.add_argument('--runs-without-a-candidate', nargs='*', default=[],
                        help='what each run that produced no candidate ended on, in the order tried')
    parser.add_argument('--out', default='receipt.json')
    args = parser.parse_args()
    value, digest = f01_node.run(args.run, args.train, args.marks, args.out, NODE, CAPACITY, args.runs_without_a_candidate, CODE)
    print(json.dumps({'node': NODE, 'status': value['status'], 'usable_start': value['usable_start']['candidate'],
                      'candidates': [{'name': c['name'], 'status': c['status'], 'steps': c['gate']['steps']} for c in value['candidates']],
                      'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
