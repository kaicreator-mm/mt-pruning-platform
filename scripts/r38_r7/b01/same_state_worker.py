"""R38-R7 B01: the same-state expert diagnosis on the real K64 and its K128 teacher.

For positions kept from the planned training rows (the B02 plan: prompt positions and
positions that predict a response token, evenly spaced) this batch records, at the selected
layers, the state X that K64 actually presents to its MoE and evaluates, on that same state:

  student routing  sigmoid(X W_s) + b_s over the 64 retained slots, and the output of every
                   retained expert of K64 on X;
  teacher routing  the K128 router applied to X (the same-student-state counterfactual), and
                   the output of every one of the 128 K128 experts on X;
  shared experts   the outputs of the K64 and the K128 shared experts on X.

The arrays are written once (fp16 and fp32) for a CPU analysis. Nothing is selected or
trained here and no text is written. The teacher's own trajectory is not recorded (K128
does not fit the V100 beside K64): every teacher quantity is the counterfactual on the
student state. The slot-to-expert identity of K64 is the retained-expert mask of its build
(mask-robust64, pinned by sha256); the retained experts of K64 were distilled and are not
byte-identical to the K128 experts of the same id.

  same_state_worker.py controller|worker --source-commit SHA [--version N] [--dataset-version 1]
                      --grouped
      the controller also takes --max-minutes and --timeout-s; one no-replay batch
      r38-r7-b01-same-state-vN under the shared lease.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent, HERE.parent / 'a01', HERE.parent / 'a03', HERE.parent / 'b02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import b02_schedule as schedule
import b02_worker
import common

GGUF_PY = Path('/home/cc/.cache/mt-pruning/r28-flex/llama.cpp/gguf-py')    # the gguf reader of the pinned build
if GGUF_PY.is_dir() and str(GGUF_PY) not in sys.path:
    sys.path.insert(0, str(GGUF_PY))

LABEL = 'MT_PRUNING_R38_R7_B01_SAME_STATE'
SCOPE = 'R38_R7_DEVELOPMENT_DIAGNOSIS_NOT_A_QUALITY_RESULT'
PHASE = 'same-state'
BATCHES = {PHASE: 'r38-r7-b01-same-state-v%d'}
LEASE = (75, 4200)
FORWARDED = ('dataset_version',)
DEFAULTS = {'dataset_version': 1}
LAYERS = (3, 8, 15, 31)
PER_ROW = (4, 4)                 # prompt positions and response-predicting positions kept per row
TOP_K, SCALE = 8, 2.826          # the pinned routing constants of fast_moe
EXPERT = {'gate': (768, 2048), 'up': (768, 2048), 'down': (2048, 768)}
SHARED = {'gate': (768, 2048), 'up': (768, 2048), 'down': (2048, 768)}
MASK = Path('/home/cc/.cache/mt-pruning/r28-mask-design/out/mask-robust64.json')
MASK_SHA256 = 'b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3'
TEACHER = Path('/home/cc/.cache/mt-pruning/r30-fast-teacher-v1/k128-q4_k_m.gguf')
TEACHER_SHA256 = '5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619'
TEACHER_TENSORS = 766


def resolve_batch(args):
    return BATCHES[args.phase] % args.version


class PackedBank:
    """A packed expert bank outside a module (the teacher's)."""

    def __init__(self, packed, kind):
        self.packed, self.kind = packed, kind


def positions(row, per_row=PER_ROW):
    """Position indices kept from a row: up to per_row[0] prompt positions and per_row[1]
    positions that predict a response token, evenly spaced. Returns the sorted indices and,
    for each, whether it predicts a response token."""
    prompt, total = int(row['start']), len(row['ids'])

    def spread(size, count):
        return list(range(size)) if size <= count else [size * (2 * i + 1) // (2 * count) for i in range(count)]

    taken = sorted(set(spread(prompt, per_row[0]) + [prompt - 1 + i for i in spread(total - prompt, per_row[1])]))
    return taken, [index >= prompt - 1 for index in taken]


def load_mask(path=MASK, sha256=MASK_SHA256):
    """The original K128 expert id of every slot of K64 at the selected layers."""
    if common.mw.l02_worker.sha256_file(path) != sha256:
        raise RuntimeError('retained-expert mask drift')
    mask = json.loads(Path(path).read_bytes())
    mask = mask.get('kept') or mask
    kept = {}
    for layer in LAYERS:
        ids = [int(e) for e in mask[str(layer)]]
        if len(ids) != 64 or len(set(ids)) != 64 or not all(0 <= e < 128 for e in ids):
            raise RuntimeError('the mask does not name 64 distinct experts of layer %d' % layer)
        kept[layer] = ids
    return kept


def expert(x, gate, up, down, index):
    """The output of expert `index` of a packed bank triple on x, as the pinned MoE computes it."""
    import torch.nn.functional as F
    from i60_gguf_linear import FrozenLinearFn
    linear = FrozenLinearFn.apply
    return linear(F.silu(linear(x, gate.packed[index], gate.kind)) * linear(x, up.packed[index], up.kind),
                  down.packed[index], down.kind)


def routing(probability, bias, top_k=TOP_K):
    """The pinned routing decision of sigmoid scores and a bias: expert indices and weights."""
    ids = (probability + bias).topk(top_k, dim=-1, sorted=False).indices
    weights = probability.gather(1, ids)
    return ids, weights / (weights.sum(-1, keepdim=True) + 1e-20) * SCALE


def combine(outputs, ids, weights):
    """The routed sum under one routing decision; outputs is (experts, positions, width)."""
    import torch
    # picked[k, n] is the output of the k-th selected expert at position n
    picked = outputs[ids.transpose(0, 1), torch.arange(ids.shape[0], device=ids.device)[None, :]]
    return (picked.float() * weights.transpose(0, 1)[:, :, None]).sum(0)


def teacher_shared(store, prefix):
    """The teacher's shared expert at one layer: (matrix, kind) for gate, up and down. The
    K64 keeps these matrices in F16; the K128 file keeps them packed, each in its own kind."""
    weights = {}
    for name, shape in SHARED.items():
        tensor_name = prefix + 'ffn_%s_shexp.weight' % name
        kind = next((k for k in ('F16', 'Q4_K', 'Q6_K')
                     if store.tensors[tensor_name].tensor_type.name == k), None)
        if kind is None:
            raise RuntimeError('%s is not F16, Q4_K or Q6_K' % tensor_name)
        weights[name] = (store.get(tensor_name, (kind,), shape)[0], kind)
    return weights


def dense(x, weights):
    """The output of a dense three-matrix MLP whose matrices may each be F16 or packed."""
    import torch.nn.functional as F
    from i60_gguf_linear import FrozenLinearFn

    def linear(value, name):
        matrix, kind = weights[name]
        return F.linear(value, matrix) if kind == 'F16' else FrozenLinearFn.apply(value, matrix, kind)
    return linear(F.silu(linear(x, 'gate')) * linear(x, 'up'), 'down')


def worker_capture(args, out):
    """GPU: the states, the routings and every expert output at the selected layers."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    import dataset_factory
    import fast_moe
    model, decode, kv, _, _ = b02_worker.parts(args)
    check = b02_worker.guard(args)
    mask = load_mask()
    if common.mw.l02_worker.sha256_file(TEACHER) != TEACHER_SHA256:
        raise RuntimeError('teacher pin drift')
    import gguf
    import i61_gguf_model
    tensors = {t.name: t for t in gguf.GGUFReader(str(TEACHER)).tensors}
    if len(tensors) != TEACHER_TENSORS:
        raise RuntimeError('teacher tensor count')
    rows, manifest = dataset_factory.load_dataset(args.dataset_version)
    order = schedule.plan(rows)
    captured = {layer: [] for layer in LAYERS}
    meta, current = [], {}

    def site(layer):
        def experts(mlp, value):
            if layer in captured:
                captured[layer].append(value[0, current['positions']].clone())
            return fast_moe.grouped_moe(mlp, value, decode)
        return experts

    started = time.monotonic()
    for row in order:
        check()
        taken, response = positions(row)
        current['positions'] = torch.tensor(taken, device='cuda')
        meta.append({'row': row['token_record_sha256'], 'direction': row['direction'], 'pool': row['capability'],
                     'positions': taken, 'predicts_response': response})
        with torch.no_grad():
            ids = torch.tensor(row['ids'], device='cuda')
            packed = model['model'].emb[ids.reshape(-1)].contiguous()
            x = decode(packed, model['model'].emb_kind).reshape(1, -1, schedule.WIDTH)
            for layer, block in enumerate(model['model'].blocks):
                x = kv.prefill_block(block, x, None, experts=site(layer))[0]
    forward_seconds = time.monotonic() - started
    total = sum(len(m['positions']) for m in meta)
    common.mw.write_new(out / 'positions.json', {'per_row': list(PER_ROW), 'rows': meta})
    layers = {}
    for layer in LAYERS:
        started_layer = time.monotonic()
        mlp = model['model'].blocks[layer].mlp
        X = torch.cat(captured[layer], dim=0)                # the normalized input the MoE saw
        if X.shape != (total, schedule.WIDTH):
            raise RuntimeError('the MoE of layer %d was not called once per row' % layer)
        prefix = 'blk.%d.' % layer
        store = i61_gguf_model.Store([t for name, t in tensors.items() if name.startswith(prefix)], device='cuda')
        teacher_router, _ = store.get(prefix + 'ffn_gate_inp.weight', ('F32',), (128, schedule.WIDTH))
        teacher_bias, _ = store.get(prefix + 'exp_probs_b', ('F32',), (128,))
        banks = {name: PackedBank(*store.get(prefix + 'ffn_%s_exps.weight' % name, ('Q4_K', 'Q6_K'), (128, *shape)))
                 for name, shape in EXPERT.items()}
        shared = teacher_shared(store, prefix)
        with torch.no_grad():
            state = X.float()
            p_student, p_teacher = torch.sigmoid(state @ mlp.router.T), torch.sigmoid(state @ teacher_router.T)
            ids_s, weights_s = routing(p_student, mlp.bias)
            ids_t, weights_t = routing(p_teacher, teacher_bias)
            out_student = torch.stack([expert(X, mlp.gate, mlp.up, mlp.down, e) for e in range(64)])
            out_teacher = torch.empty((128, total, schedule.WIDTH), dtype=torch.float16)
            for e in range(128):
                out_teacher[e] = expert(X, banks['gate'], banks['up'], banks['down'], e).cpu()
            shared_student = mlp.shared(X)
            shared_teacher = dense(X, shared)
            # the captured parts reproduce the pinned MoE of this layer
            rebuilt = combine(out_student, ids_s, weights_s).to(X.dtype) + shared_student
            pinned = fast_moe.grouped_moe(mlp, X, decode)
            gap = float((rebuilt.float() - pinned.float()).abs().mean() / pinned.float().abs().mean().clamp(min=1e-6))
            if gap > 1e-2:
                raise RuntimeError('the captured parts do not reproduce the MoE of layer %d: %g' % (layer, gap))
            finite = all(bool(torch.isfinite(t).all()) for t in (
                X, out_student, p_student, p_teacher, shared_student, shared_teacher)) and bool(
                    torch.isfinite(out_teacher.float()).all())
            if not finite:
                raise RuntimeError('a nonfinite array at layer %d' % layer)
            same_shared = (all(kind == 'F16' for _, kind in shared.values()) and torch.equal(
                torch.cat([mlp.shared.gate.weight, mlp.shared.up.weight, mlp.shared.down.weight]),
                torch.cat([matrix for matrix, _ in shared.values()])))
        arrays = {'X': X, 'Ps': p_student, 'Pt': p_teacher, 'Ys': out_student, 'Yt': out_teacher,
                  'shared_student': shared_student, 'shared_teacher': shared_teacher,
                  'Ws': mlp.router, 'bs': mlp.bias, 'Wt': teacher_router, 'bt': teacher_bias}
        files = {}
        for name, tensor in arrays.items():
            path = out / ('layer-%02d-%s.npy' % (layer, name))
            np.save(path, tensor.cpu().numpy())
            files[path.name] = {'sha256': common.mw.l02_worker.sha256_file(path), 'shape': list(tensor.shape),
                                'dtype': str(tensor.dtype).replace('torch.', '')}
        layers[str(layer)] = {'positions': total, 'mask': mask[layer], 'files': files,
                              'student_kinds': {name: getattr(mlp, name).kind for name in EXPERT},
                              'teacher_kinds': {name: banks[name].kind for name in EXPERT},
                              'teacher_shared_kinds': {name: kind for name, (_, kind) in shared.items()},
                              'shared_experts_identical': bool(same_shared),
                              'rebuilt_relative_gap': gap,
                              'seconds': time.monotonic() - started_layer}
        print(json.dumps({'layer': layer, 'positions': total, 'rebuilt_relative_gap': gap}), flush=True)
        del store, banks, out_teacher, out_student, X, rebuilt, pinned
        torch.cuda.empty_cache()
    return {'batch': args.batch, 'phase': PHASE, 'source_commit': args.source_commit, 'status': 'COMPLETE',
            'rows': len(order), 'positions': total, 'per_row': list(PER_ROW), 'layers': layers,
            'dataset_sha256': manifest['train_sha256'], 'mask_sha256': MASK_SHA256, 'teacher_sha256': TEACHER_SHA256,
            'model_sha256': common.mw.l02_worker.MODEL_SHA256,
            'positions_sha256': common.mw.l02_worker.sha256_file(out / 'positions.json'),
            'forward_seconds': forward_seconds, 'seconds': time.monotonic() - started,
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20},
            'scope': SCOPE, 'promotion_eligible': False}


def worker(args):
    return common.worker_shell(args, worker_capture, resolve_batch(args))


def forward(args):
    """The worker arguments after the source commit: phase and version first, so the worker
    resolves the batch the controller reserved."""
    return (['--phase', args.phase, '--version', str(args.version)]
            + [item for name in FORWARDED
               for item in ('--' + name.replace('_', '-'), str(getattr(args, name)))]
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
