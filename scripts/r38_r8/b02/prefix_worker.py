"""R38-R8 B02, step 2: the fixed-prefix interventions. One no-replay GPU batch.

On the cal rows of the registered selection the student runs teacher-forced over its own row
(the fixed prefix). In one pass the forward is plain (zero); in the others the MoE output of one
layer is shifted, at the four response positions of each row, by an oracle taken from the
captured pairs of B01: the routed difference, the shared difference, or both. The logits of the
response positions are read against the reference token: cross entropy, argmax hit, and the
change from the zero pass. Nothing is fitted and no reference is an input of a forward. The
free generation of B02 runs only for a cell that passes here (step 3).

  prefix_worker.py controller|worker --source-commit SHA --phase prefix --version N
                             [--dataset-version 1] [--selection-version 1] [--grouped]
"""
import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'a01', HERE.parents[0] / 'b01', HERE.parents[1],
           HERE.parents[1] / 'r38_r7', HERE.parents[1] / 'r38_r7' / 'a01', HERE.parents[1] / 'r38_r7' / 'a03',
           HERE.parents[1] / 'r38_r7' / 'b02', HERE.parents[1] / 'r38_r7' / 'b01', HERE.parents[1] / 'r38_r6_1',
           HERE.parents[1] / 'r38_r6/b01', HERE.parents[1] / 'r38_r5/b01', HERE.parents[1] / 'r38_r4/l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

import b02_schedule  # noqa: E402
import b02_worker  # noqa: E402

common = r8_common.r7
LABEL = 'MT_PRUNING_R38_R8_B02_FIXED_PREFIX'
SCOPE = 'R38_R8_DEVELOPMENT_DIAGNOSIS_NOT_A_QUALITY_RESULT'
PHASE = 'prefix'
BATCHES = {PHASE: 'r38-r8-b02-prefix-v%d'}
LEASE = (45, 2700)
FORWARDED = ('selection_version', 'dataset_version')
DEFAULTS = {'selection_version': 1, 'dataset_version': 1}
ARMS = ('routed', 'shared', 'combined')
ZERO, CHECK = 'zero', 'hook-check'
CHECK_ROWS = 8                     # a zero pad goes through the hook for this many rows
CHECK_TOLERANCE = 1e-4
CLASSES = ('first_response', 'later_response')
PAIR_ARRAYS = ('target', 'arm_student', 'shared_teacher', 'shared_student')


def resolve_batch(args):
    return BATCHES[args.phase] % args.version


def pad_of(delta, positions, length, width):
    """A dense (1, length, width) pad: the delta at the positions, zero everywhere else."""
    import numpy as np
    pad = np.zeros((1, length, width), dtype=np.float32)
    pad[0, positions] = delta
    return pad


def deltas(pairs, base, offsets):
    """The three oracles of one row at its response offsets inside the capture of B01."""
    import numpy as np
    at = [base + offset for offset in offsets]
    routed = pairs['target'][at] - pairs['arm_student'][at]
    shared = pairs['shared_teacher'][at].astype(np.float32) - pairs['shared_student'][at].astype(np.float32)
    return {'routed': routed, 'shared': shared, 'combined': routed + shared}


def response_offsets(item):
    """Where the positions that predict a response token stand inside the capture of a row."""
    return [i for i, flag in enumerate(item['predicts_response']) if flag]


def experts_for(grouped, pad=None):
    """The expert callable of one block: the pinned grouped MoE, shifted by the pad when given."""
    def experts(mlp, value):
        out = grouped(mlp, value)
        return out if pad is None else out + pad.to(out.dtype)
    return experts


def measure(logits, reference):
    """Cross entropy of the reference token and whether the argmax is the reference, per position."""
    import torch
    logp = torch.log_softmax(logits.float(), dim=-1)
    target = torch.tensor(reference, device=logp.device)
    return (-logp[torch.arange(len(reference), device=logp.device), target]).tolist(), \
        (logits.argmax(-1) == target).tolist()


def relative_change(moved, base):
    """The norm of the logit change over the norm of the base logits, per position."""
    import torch
    a, b = moved.float(), base.float()
    return (a - b).norm(dim=-1) / b.norm(dim=-1).clamp(min=1e-6)


def selection_of(version):
    """The committed selection of one version; the caller checks what it cites."""
    name = 'selection.json' if version == 1 else 'selection-v%d.json' % version
    raw = (r8_common.RESULTS / 'B02' / name).read_bytes()
    return raw, json.loads(raw)


def worker_prefix(args, out):
    """GPU: the zero pass, the hook check, and one pass per layer and arm."""
    import numpy as np
    import torch
    import dataset_factory
    import fast_moe
    model, decode, kv, _, _ = b02_worker.parts(args)
    check = b02_worker.guard(args)
    selection_raw, selection = selection_of(args.selection_version)
    if hashlib.sha256((r8_common.RESULTS / 'B01/layer-map.json').read_bytes()).hexdigest() \
            != selection['layer_map_sha256']:
        raise RuntimeError('the layer map is not the one the selection cites')
    batch_dir, b01 = r8_common.terminal(selection['b01_batch'])
    rows, manifest = dataset_factory.load_dataset(args.dataset_version)
    if manifest['train_sha256'] != selection['dataset_sha256']:
        raise RuntimeError('the dataset is not the one the selection cites')
    by_key = {row['token_record_sha256']: row for row in rows}
    width, started = b02_schedule.WIDTH, time.monotonic()
    grouped = lambda mlp, value: fast_moe.grouped_moe(mlp, value, decode)  # noqa: E731

    def one(name, hook):
        """One pass over the rows. The hook returns (layer, pad) for a row, or None to skip it."""
        began, nll, hit, logits = time.monotonic(), [], [], []
        for index, item in enumerate(selection['rows']):
            site = hook(index, item)
            if site is None:
                continue
            check()
            row = by_key[item['key']]
            ids = torch.tensor(row['ids'], device='cuda')
            x = decode(model['model'].emb[ids.reshape(-1)].contiguous(), model['model'].emb_kind)
            x = x.reshape(1, -1, width)
            for number, block in enumerate(model['model'].blocks):
                pad = site[1] if site[0] == number else None
                x = kv.prefill_block(block, x, None, experts=experts_for(grouped, pad))[0]
            positions = [item['positions'][i] for i, flag in enumerate(item['predicts_response']) if flag]
            z = model['model'].logits(model['model'].norm(x[:, positions]))[0]
            value, correct = measure(z, [row['ids'][p + 1] for p in positions])
            nll.append(value)
            hit.append(correct)
            logits.append(z.to(torch.float16).cpu())
        print(json.dumps({'pass': name, 'rows': len(nll), 'seconds': round(time.monotonic() - began, 1)}),
              flush=True)
        return {'nll': np.asarray(nll, dtype=np.float32), 'hit': np.asarray(hit, dtype=bool),
                'logits': torch.stack(logits), 'rows': len(nll), 'seconds': time.monotonic() - began}

    def pad_of_row(item, delta):
        """The pad of one row: its oracle at its response positions, on the device."""
        row = by_key[item['key']]
        offsets = response_offsets(item)
        return torch.from_numpy(pad_of(delta, [item['positions'][i] for i in offsets], len(row['ids']), width)).to('cuda')

    def save(name, data):
        path = out / name
        np.savez(path, nll=data['nll'], hit=data['hit'])
        return {'file': path.name, 'sha256': common.mw.l02_worker.sha256_file(path),
                'bytes': path.stat().st_size, 'rows': data['rows'], 'seconds': data['seconds']}

    # the plain forward: a site that names no block, so no pad is ever added
    zero = one(ZERO, lambda index, item: (-1, None))
    zero_facts = save(ZERO + '.npz', zero)

    def zero_pad(index, item):
        if index >= CHECK_ROWS:
            return None
        return selection['layers'][0], pad_of_row(item, np.zeros((len(response_offsets(item)), width), np.float32))
    hooked = one(CHECK, zero_pad)
    relative = float(relative_change(hooked['logits'], zero['logits'][:hooked['rows']]).max())
    if relative > CHECK_TOLERANCE:
        raise RuntimeError('a zero pad through the hook changes the logits: %g' % relative)
    del hooked

    per_layer = {}
    for layer in selection['layers']:
        facts = selection['b01_pairs'][str(layer)]
        if facts != b01['layers'][str(layer)]['pairs'] or common.mw.l02_worker.sha256_file(
                batch_dir / facts['file']) != facts['sha256']:
            raise RuntimeError('the captured pairs of layer %d are not those of the B01 chain' % layer)
        with np.load(batch_dir / facts['file']) as handle:
            pairs = {name: handle[name] for name in PAIR_ARRAYS}

        readings, seconds = {}, {}

        def hook_of(index, item, arm):
            return layer, pad_of_row(item, deltas(pairs, item['base'], response_offsets(item))[arm])

        for arm in ARMS:
            readings[arm] = one('layer-%d-%s' % (layer, arm), lambda i, item, arm=arm: hook_of(i, item, arm))
            seconds[arm] = readings[arm]['seconds']
        change = np.asarray([relative_change(readings[arm]['logits'], zero['logits']).numpy()
                             for arm in ARMS], dtype=np.float32)
        path = out / ('layer-%02d.npz' % layer)
        np.savez(path, nll=np.stack([readings[arm]['nll'] for arm in ARMS]),
                 hit=np.stack([readings[arm]['hit'] for arm in ARMS]), change=change)
        del readings
        per_layer[str(layer)] = {'pairs': facts, 'file': path.name,
                                 'sha256': common.mw.l02_worker.sha256_file(path), 'bytes': path.stat().st_size,
                                 'seconds': seconds}
    return {'batch': args.batch, 'phase': PHASE, 'source_commit': args.source_commit,
            'status': 'B02_PREFIX_COMPLETE', 'selection_sha256': hashlib.sha256(selection_raw).hexdigest(),
            'layers': [str(layer) for layer in selection['layers']], 'arms': list(ARMS), 'classes': list(CLASSES),
            'rows': [{'key': item['key'], 'direction': item['direction']} for item in selection['rows']],
            'zero': zero_facts,
            'hook_check': {'rows': CHECK_ROWS, 'relative': relative, 'tolerance': CHECK_TOLERANCE},
            'per_layer': per_layer, 'b01_batch': selection['b01_batch'],
            'model_sha256': r8_common.MODEL_SHA256, 'dataset_sha256': manifest['train_sha256'],
            'seconds': time.monotonic() - started,
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20},
            'scope': SCOPE, 'promotion_eligible': False}


def worker(args):
    return common.worker_shell(args, worker_prefix, resolve_batch(args))


def forward(args):
    """The worker arguments after the source commit: phase and version first, so the worker
    resolves the batch the controller reserved."""
    return (['--phase', args.phase, '--version', str(args.version)]
            + [item for name in FORWARDED for item in ('--' + name.replace('_', '-'), str(getattr(args, name)))]
            + (['--grouped'] if args.grouped else []))


def build_parser():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('controller', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--source-commit', required=True)
        p.add_argument('--phase', choices=sorted(BATCHES), required=True)
        p.add_argument('--version', type=int, default=1)
        for field in FORWARDED:
            p.add_argument('--' + field.replace('_', '-'), type=int, default=DEFAULTS[field])
        p.add_argument('--grouped', action='store_true')
        if name == 'controller':
            p.add_argument('--max-minutes', type=int)
            p.add_argument('--timeout-s', type=int)
    return parser


def main():
    args = build_parser().parse_args()
    args.batch = resolve_batch(args)
    if args.mode == 'controller':
        args.max_minutes = args.max_minutes or LEASE[0]
        args.timeout_s = args.timeout_s or LEASE[1]
        raise SystemExit(common.controller(args, Path(__file__), LABEL, args.phase, forward))
    try:
        raise SystemExit(worker(args))
    except SystemExit:
        raise
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise SystemExit(4)


if __name__ == '__main__':
    main()
