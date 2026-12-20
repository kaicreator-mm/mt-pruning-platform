"""P02: the receipt of the node from the arm receipts. A model is ready when its arm is USABLE; the
node passes when at least one model is, and names the state of the other.

  python -I -B scripts/r39_specialization/p02_smoke/p02_node.py [--out NAME] [--reason MODEL TEXT]

--reason records why an arm that has no receipt was not run, with its resume point.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import p01_budget  # noqa: E402
import common  # noqa: E402

NODE = 'P02'
ARMS_OF = {'hy-mt3-1.8b': 'hf18-fp16', 'hy-mt3-7b': 'hf7-nf4'}
KEYS = ('status', 'failed_checks', 'checks', 'recipe', 'environment', 'steps', 'at_zero', 'off', 'on', 'reload',
        'reload_under_the_inference_preparation', 'bitsandbytes', 'loss_after_on_the_training_batch', 'actual_training_updates', 'actual_training_tokens', 'wall_seconds',
        'frozen_before', 'frozen_after')


def bf16_hardware():
    """Whether the GPU runs BF16 in hardware (torch answers true for emulation unless asked otherwise)."""
    try:
        import torch
        if torch.cuda.is_available():
            return {'bf16_in_hardware': bool(torch.cuda.is_bf16_supported(including_emulation=False)),
                    'device': torch.cuda.get_device_name(0), 'torch': torch.__version__}
    except Exception as error:
        return {'error': type(error).__name__}
    return None


def gpu_of(models):
    """The GPU facts from the receipt of a ready arm, read under the lease while its smoke ran; the live probe,
    which starts CUDA, only when no arm is ready."""
    for facts in models.values():
        environment = facts.get('environment') or {}
        if facts.get('ready') and 'bf16_in_hardware' in environment:
            return {'bf16_in_hardware': environment['bf16_in_hardware'], 'torch': environment['torch'],
                    'cuda': environment.get('cuda'), 'read': 'in the receipt of the arm, under the lease'}
    return bf16_hardware()


def assemble(reasons=None):
    models = {}
    for model, arm in ARMS_OF.items():
        path = common.RESULTS / NODE / ('%s.worker_receipt.json' % arm)
        if path.is_file():
            receipt = common.read_json(path)
            models[model] = dict({key: receipt[key] for key in KEYS if key in receipt}, arm=arm, meaning=receipt['meaning'],
                                 ready=receipt['status'] == 'USABLE', data=receipt.get('data'),
                                 worker_receipt={'file': path.name, 'sha256': common.sha256_file(path)})
        else:
            models[model] = {'arm': arm, 'status': 'NOT_RUN', 'ready': False,
                             'reason': (reasons or {}).get(model, 'not run in this attempt')}
    ready = {model: facts['ready'] for model, facts in models.items()}
    return {
        'node': NODE, 'title': common.node(NODE)['title'],
        'status': 'PASS' if any(ready.values()) else ('BLOCKED' if all(f['status'] == 'NOT_RUN' for f in models.values())
                                                     else 'FAILED_TECHNICAL'),
        'recorded_at': common.now(),
        'operator': p01_budget.OPERATOR,
        'code_commit': common.git('rev-parse', 'HEAD'),
        'code_sha256': common.code_sha256(['p02_smoke/p02_path.py', 'p02_smoke/p02_node.py']), 'host': common.host_facts(),
        'model18_ready': ready['hy-mt3-1.8b'], 'model7_ready': ready['hy-mt3-7b'], 'models': models,
        'gpu': gpu_of(models),
        'basis_of_ready': 'a real optimizer step with gradients, moved adapters and unchanged frozen weights, OFF '
                          'equal to the base token for token, ON changing the probe, and a reloaded adapter reproducing '
                          'the trained answers: a path, not a quality result',
        'not_proven': [
            'that a fine-tuned model translates better: no gate is read here',
            'stability over a long run: three steps over eight rows',
        ],
        'scope': 'R39_DENSE_R1_P02_TRAINING_PATH_SMOKE_NOT_A_QUALITY_RESULT',
    }


def run(out_name='receipt.json', reasons=None):
    value = assemble(reasons)
    return value, common.write_new(common.RESULTS / NODE / out_name, value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='receipt.json')
    parser.add_argument('--reason', action='append', default=[], help='MODEL: text, for an arm without a receipt')
    args = parser.parse_args()
    reasons = dict((item.split(':', 1)[0], item.split(':', 1)[1]) for item in args.reason)
    value, digest = run(args.out, reasons)
    print(json.dumps({'node': NODE, 'status': value['status'], 'model18_ready': value['model18_ready'],
                      'model7_ready': value['model7_ready'], 'gpu': value['gpu'], 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
