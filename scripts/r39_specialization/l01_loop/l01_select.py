"""L01: the window of the Loop, read from the admitted loop fit rows before anything is trained.

  python -I -B scripts/r39_specialization/l01_loop/l01_select.py --out DIR [--data-root DIR]

GPU, under the #27 lease, with R39_LOOP_REVIEW pointing at the reviewed manifest of the complete fit control groups.
Every layer of the base, on every admitted row (both variants of every pair, both directions): the perturbation
signal and the state signal of l01_common, each averaged over the rows of a direction and then over the directions.
The window follows the rule of l01_common and nothing else. DIR/signals.json holds numbers: no text, no token.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODES = HERE.parent
for _p in (NODES, NODES / 'p01_baseline', HERE):            # -I does not add the directory of the script
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import l01_common  # noqa: E402
import p01_budget  # noqa: E402
import p01_hf  # noqa: E402

CODE = ['l01_loop/l01_common.py', 'l01_loop/l01_select.py']


def identity(model):
    """The model is the one P01 qualified: its HF config and the hashes of its weights are read and checked."""
    results = common.RESULTS
    p01 = common.read_json(results / 'P01' / 'receipt.json')
    if p01['status'] != 'PASS' or model not in p01['qualified_models']:
        raise RuntimeError('unqualified model')
    facts = common.read_json(results / 'P01' / 'identity.json')['models'][model]
    hf = Path(p01_budget.HF[model])
    config = common.read_json(hf / 'config.json')
    if any(config.get(k) != v for k, v in facts['config']['hf_config'].items()):
        raise RuntimeError('HF config drift')
    for filename, info in facts['weights'].items():
        if common.sha256_file(hf / filename) != info['sha256']:
            raise RuntimeError('model weights changed: %s' % filename)
    return facts


def read(model, rows):
    """The two signals of every layer, by direction and over the directions; one row at a time, no padding."""
    import torch
    layers = model.model.layers
    count = len(layers)
    sums = {name: {d: [0.0] * count for d in common.DIRECTIONS} for name in ('perturbation', 'state')}
    seen = {d: 0 for d in common.DIRECTIONS}
    with torch.inference_mode():
        for index, row in enumerate(rows):
            ids = torch.tensor([row['input_ids']], device='cuda', dtype=torch.long)
            target = torch.tensor([[n for n, label in enumerate(row['labels'][1:]) if label != -100]], device='cuda')
            base = model(ids, output_hidden_states=True)
            hidden = base.hidden_states
            reference = torch.log_softmax(base.logits[0].float()[target[0]], -1)
            direction = row['direction']
            seen[direction] += 1
            for layer in range(count):
                moved = (hidden[layer + 1] - hidden[layer]).float().norm(dim=-1)
                left = hidden[layer + 1].float().norm(dim=-1).clamp_min(1e-12)
                sums['state'][direction][layer] += float((moved / left).mean())
                generator = torch.Generator(device='cuda').manual_seed(1000 * layer + index)
                noise = torch.randn(hidden[layer + 1].shape, generator=generator, device='cuda', dtype=torch.float32)
                noise = (noise / math.sqrt(noise.shape[-1]) * (l01_common.EPSILON * left.unsqueeze(-1))).to(hidden[layer + 1].dtype)
                handle = layers[layer].register_forward_hook(lambda module, args, output, noise=noise: output + noise)
                perturbed = model(ids).logits
                handle.remove()
                other = torch.log_softmax(perturbed[0].float()[target[0]], -1)
                sums['perturbation'][direction][layer] += float((reference.exp() * (reference - other)).sum(-1).mean())
    by_direction = {name: {d: [round(value / seen[d], 6) for value in sums[name][d]] for d in common.DIRECTIONS}
                    for name in sums}
    over = {name: [round(sum(by_direction[name][d][layer] for d in common.DIRECTIONS) / len(common.DIRECTIONS), 6)
                   for layer in range(count)] for name in sums}
    return by_direction, over


def run(out, data_root='/home/cc/.cache/mt-pruning/r39-r1-data'):
    import torch
    from transformers import AutoTokenizer
    out = Path(out)
    if out.exists():
        raise SystemExit('output directory exists; not repeated: %s' % out)
    code = {'code_commit': common.git('rev-parse', 'HEAD'),        # read before anything runs: what the receipt names is what ran
            'code_sha256': common.code_sha256(CODE)}
    rows, facts = l01_common.loop_rows(data_root)
    started = time.perf_counter()
    torch.manual_seed(l01_common.SEED)
    model = p01_hf.load(l01_common.ARM)
    model.config.use_cache = False
    facts_of_model = identity(l01_common.MODEL)
    by_direction, over = read(model, rows)
    layers = len(over['perturbation'])
    candidates = l01_common.windows(over['perturbation'])
    chosen = l01_common.choose(candidates)
    best = max(candidate['score'] for candidate in candidates)
    near = [candidate for candidate in candidates if candidate['score'] >= l01_common.NEAR * best]
    by_state = l01_common.choose(l01_common.windows(over['state']))
    lengths = sorted(row['length'] for row in rows)
    value = {
        'node': l01_common.NODE, 'part': 'window_selection', 'status': 'SELECTED', 'recorded_at': common.now(),
        'operator': p01_budget.OPERATOR, 'code_commit': code['code_commit'], 'code_sha256': code['code_sha256'],
        'host': common.host_facts(),
        'model': l01_common.MODEL, 'runtime_arm': l01_common.ARM, 'revision': facts_of_model['revision'],
        'weights': {name: info['sha256'] for name, info in facts_of_model['weights'].items()},
        'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(0),
                        'peak_allocated_mib': torch.cuda.max_memory_allocated() >> 20},
        'data': {'dataset': 'D03, tracks L and B5, the rows role fit of the complete control groups of the reviewed manifest',
                 'inputs': facts, 'rows': len(rows), 'pairs': len({row['family'] for row in rows}),
                 'rows_by_direction': {d: sum(row['direction'] == d for row in rows) for d in common.DIRECTIONS},
                 'row_ids': [row['id'] for row in rows],
                 'length': {'min': lengths[0], 'p50': lengths[len(lengths) // 2], 'max': lengths[-1]}},
        'method': {'perturbation': 'KL(base || perturbed) at the target positions of a row, the stream after the layer '
                                   'carrying Gaussian noise of %g of its norm at every token; averaged over the '
                                   'positions, the rows of a direction, the directions' % l01_common.EPSILON,
                   'state': 'mean over the tokens of |h_l - h_{l-1}| / |h_l|, averaged the same way; recorded, chooses nothing',
                   'noise_seed': '1000 x layer + index of the row, in the order of row_ids', 'seed': l01_common.SEED,
                   'sizes': list(l01_common.SIZES), 'near': l01_common.NEAR,
                   'rule': 'the highest mean perturbation signal; a window within %g of the best is preferred when it '
                           'is smaller; among equals the earlier' % l01_common.NEAR},
        'layers': layers,
        'perturbation': {'by_direction': by_direction['perturbation'], 'mean': over['perturbation']},
        'state': {'by_direction': by_direction['state'], 'mean': over['state']},
        'windows': {'count': len(candidates),
                    'best_of_each_size': [max((c for c in candidates if c['size'] == size), key=lambda c: c['score'])
                                          for size in l01_common.SIZES],
                    'near_the_best': sorted(near, key=lambda c: (-c['score'], c['start'])),
                    'chosen': dict(chosen, layers=list(range(chosen['start'], chosen['start'] + chosen['size']))),
                    'by_state_signal': by_state},
        'wall_seconds': time.perf_counter() - started,
        'scope': 'R39_DENSE_R1_L01_WINDOW_FROM_FIT_SIGNAL_ONLY_NOT_A_QUALITY_RESULT',
    }
    out.mkdir(mode=0o700, parents=True)
    digest = common.write_new(out / 'signals.json', value)
    return value, digest


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--data-root', type=Path, default='/home/cc/.cache/mt-pruning/r39-r1-data')
    args = cli.parse_args()
    value, digest = run(args.out, args.data_root)
    print(json.dumps({'node': value['node'], 'status': value['status'], 'rows': value['data']['rows'],
                      'chosen': value['windows']['chosen'], 'best_of_each_size': value['windows']['best_of_each_size'],
                      'wall_seconds': round(value['wall_seconds'], 1), 'sha256': digest}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
