"""R38-R8 B01: the same-state layer map over every MoE layer of K64. One no-replay GPU batch.

On the S0 state of every captured position (the 256 rows and the 2,048 positions of the R7
capture, in its order) the worker computes, at every MoE layer, the routing of both models, the
output of every expert of both models, the two shared experts, and the three reconstructions the
R7 reading compared: the K64 layer, the K64 routing with the K128 expert functions of the
retained ids, and the K128 routing restricted to the retained ids. It reports per layer, by R7
split, direction and position class (prompt, first response, later response): the relative
errors, the deleted mass, the selection overlap, the shared difference and the positions where
the routed outputs already agree. The four captured layers are measured again and must equal
the R7 reading; the compact pairs of every layer are kept on the host.

  layer_map.py controller|worker --source-commit SHA --phase layer-map --version N
                           [--dataset-version 1] [--grouped] [--max-minutes M --timeout-s S]
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[0], HERE.parents[0] / 'a01', HERE.parents[1], HERE.parents[1] / 'r38_r7',
           HERE.parents[1] / 'r38_r7' / 'a01', HERE.parents[1] / 'r38_r7' / 'a03', HERE.parents[1] / 'r38_r7' / 'b02',
           HERE.parents[1] / 'r38_r7' / 'b01', HERE.parents[1] / 'r38_r6_1', HERE.parents[1] / 'r38_r6/b01',
           HERE.parents[1] / 'r38_r5/b01', HERE.parents[1] / 'r38_r4/l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import r8_common  # noqa: E402

GGUF_PY = Path('/home/cc/.cache/mt-pruning/r28-flex/llama.cpp/gguf-py')    # the gguf reader of the pinned build
if GGUF_PY.is_dir() and str(GGUF_PY) not in sys.path:
    sys.path.insert(0, str(GGUF_PY))

import b02_schedule  # noqa: E402
import b02_worker  # noqa: E402
import same_state_worker as r7  # noqa: E402

common = r8_common.r7
LABEL = 'MT_PRUNING_R38_R8_B01_LAYER_MAP'
SCOPE = 'R38_R8_DEVELOPMENT_DIAGNOSIS_NOT_A_QUALITY_RESULT'
PHASE = 'layer-map'
BATCHES = {PHASE: 'r38-r8-b01-layermap-v%d'}
LEASE = (45, 2700)
FORWARDED = ('dataset_version',)
DEFAULTS = {'dataset_version': 1}
CAPTURED = (3, 8, 15, 31)
DIRECTIONS = r8_common.DIRECTIONS
SPLITS = ('fit', 'validation')
CLASSES = ('all', 'prompt', 'first_response', 'later_response')
ARMS = ('student', 'student_routing_teacher_functions', 'teacher_routing_retained')
REUSE_TOLERANCE = 1e-4
NEAR_ZERO = 1e-3


def resolve_batch(args):
    return BATCHES[args.phase] % args.version


def classes_of(meta):
    """The position class of every captured position, in capture order."""
    out = []
    for row in meta:
        seen_first = False
        for predicts in row['predicts_response']:
            if not predicts:
                out.append('prompt')
            elif seen_first:
                out.append('later_response')
            else:
                seen_first = True
                out.append('first_response')
    return out


def cells(split, direction, classes):
    """{split: {direction: {class: boolean positions}}} over numpy arrays of the position table."""
    import numpy as np
    cls = np.asarray(classes, dtype=object)
    out = {}
    for name in SPLITS + ('all',):
        out[name] = {}
        for d in DIRECTIONS + ('both',):
            take = (split == name) if name != 'all' else np.ones(len(split), bool)
            if d != 'both':
                take = take & (direction == d)
            out[name][d] = {c: take.copy() if c == 'all' else take & (cls == c) for c in CLASSES}
    return out


def compare_with_capture(measured, capture):
    """The largest difference between the errors measured here and the R7 reading of a captured layer."""
    worst = 0.0
    for name in SPLITS:
        for d in DIRECTIONS + ('both',):
            for arm in ARMS:
                mine = measured[name][d]['all']['E_' + arm]
                theirs = capture['by_split'][name][d]['E_' + arm]
                worst = max(worst, abs(mine - theirs))
    return worst


def worker_map(args, out):
    """GPU: the states and, layer by layer, the routings, the experts and the reconstructions."""
    import numpy as np
    import torch
    import dataset_factory
    import fast_moe
    import gguf                                                  # noqa: F401  found through the path set above
    import i61_gguf_model
    import capture as r8_capture
    from same_state_analyze import position_table
    model, decode, kv, _, _ = b02_worker.parts(args)
    check = b02_worker.guard(args)
    blocks = model['model'].blocks
    moe = [i for i, block in enumerate(blocks) if hasattr(block.mlp, 'router')]
    if common.mw.l02_worker.sha256_file(r7.TEACHER) != r7.TEACHER_SHA256:
        raise RuntimeError('teacher pin drift')
    if common.mw.l02_worker.sha256_file(r7.MASK) != r7.MASK_SHA256:
        raise RuntimeError('retained-expert mask drift')
    mask_file = json.loads(r7.MASK.read_bytes())
    mask_file = mask_file.get('kept') or mask_file
    kept = {int(layer): [int(e) for e in mask_file[str(layer)]] for layer in moe if str(layer) in mask_file}
    for layer, ids in kept.items():
        if len(ids) != 64 or len(set(ids)) != 64 or not all(0 <= e < 128 for e in ids):
            raise RuntimeError('the mask does not name 64 distinct K128 experts of layer %d' % layer)
    tensors = {t.name: t for t in gguf.GGUFReader(str(r7.TEACHER)).tensors}
    if len(tensors) != r7.TEACHER_TENSORS:
        raise RuntimeError('teacher tensor count')
    rows, manifest = dataset_factory.load_dataset(args.dataset_version)
    order = b02_schedule.plan(rows)
    captured = {layer: [] for layer in moe}
    meta, current = [], {}
    started = time.monotonic()
    for row in order:
        check()
        taken, response = r7.positions(row)
        current['positions'] = torch.tensor(taken, device='cuda')
        meta.append({'row': row['token_record_sha256'], 'direction': row['direction'], 'pool': row['capability'],
                     'positions': taken, 'predicts_response': response})

        def experts_of(layer):
            def experts(mlp, value, layer=layer):
                captured[layer].append(value[0, current['positions']].cpu())      # the states wait on the host
                return fast_moe.grouped_moe(mlp, value, decode)
            return experts
        with torch.no_grad():
            ids = torch.tensor(row['ids'], device='cuda')
            packed = model['model'].emb[ids.reshape(-1)].contiguous()
            x = decode(packed, model['model'].emb_kind).reshape(1, -1, b02_schedule.WIDTH)
            for layer, block in enumerate(blocks):
                x = kv.prefill_block(block, x, None, experts=experts_of(layer))[0]
    forward_seconds = time.monotonic() - started
    total = sum(len(m['positions']) for m in meta)
    if json.dumps(meta, sort_keys=True) != json.dumps(r8_capture.positions_meta()['rows'], sort_keys=True):
        raise RuntimeError('the positions are not those of the R7 capture')
    split, direction, _, response = position_table(meta)
    table = cells(split, direction, classes_of(meta))
    captured_reading = json.loads((r8_common.REPO / 'docs/research/r38-r8/results/A01/capture.json').read_bytes())
    layers, reuse = {}, {}
    layers, reuse = {}, {}

    def measure(layer, X):
        """The reading of one MoE layer on the captured states; every tensor of the layer is
        released when this returns."""
        started_layer = time.monotonic()
        mlp = blocks[layer].mlp
        reused = None
        prefix = 'blk.%d.' % layer
        store = i61_gguf_model.Store([t for name, t in tensors.items() if name.startswith(prefix)], device='cuda')
        teacher_router, _ = store.get(prefix + 'ffn_gate_inp.weight', ('F32',), (128, b02_schedule.WIDTH))
        teacher_bias, _ = store.get(prefix + 'exp_probs_b', ('F32',), (128,))
        banks = {name: r7.PackedBank(*store.get(prefix + 'ffn_%s_exps.weight' % name, ('Q4_K', 'Q6_K'),
                                                             (128, *shape))) for name, shape in r7.EXPERT.items()}
        shared = r7.teacher_shared(store, prefix)
        with torch.no_grad():
            state = X.float()
            p_student, p_teacher = torch.sigmoid(state @ mlp.router.T), torch.sigmoid(state @ teacher_router.T)
            ids_s, weights_s = r7.routing(p_student, mlp.bias)
            ids_t, weights_t = r7.routing(p_teacher, teacher_bias)
            # the student experts first, then the teacher's: both banks never sit on the device together
            out_student = torch.stack([r7.expert(X, mlp.gate, mlp.up, mlp.down, e) for e in range(64)])
            student = r7.combine(out_student, ids_s, weights_s)
            shared_student, shared_teacher = mlp.shared(X), r7.dense(X, shared)
            rebuilt = student.to(X.dtype) + shared_student
            pinned = fast_moe.grouped_moe(mlp, X, decode)
            gap = float((rebuilt.float() - pinned.float()).abs().mean() / pinned.float().abs().mean().clamp(min=1e-6))
            if gap > 1e-2:
                raise RuntimeError('the captured parts do not reproduce the MoE of layer %d: %g' % (layer, gap))
            del out_student, rebuilt, pinned
            out_teacher = torch.stack([r7.expert(X, banks['gate'], banks['up'], banks['down'], e) for e in range(128)])
            if layer in kept:
                slot_ids = torch.tensor(kept[layer], device='cuda')
                retained = torch.zeros(128, dtype=torch.bool, device='cuda').scatter(0, slot_ids, True)
                masked = torch.where(retained[None, :], p_teacher + teacher_bias[None, :],
                                     torch.full_like(p_teacher, float('-inf')))
                ids_r = masked.topk(8, dim=-1, sorted=False).indices
                w_r = p_teacher.gather(1, ids_r)
                w_r = w_r / (w_r.sum(-1, keepdim=True) + 1e-20) * r7.SCALE
                arms = {'student': student,
                        'student_routing_teacher_functions': r7.combine(out_teacher.index_select(0, slot_ids), ids_s, weights_s),
                        'teacher_routing_retained': r7.combine(out_teacher, ids_r, w_r)}
                target = r7.combine(out_teacher, ids_t, weights_t)
                dense_t = torch.zeros((total, 128), device='cuda').scatter_(1, ids_t, weights_t.float())
                chosen = torch.zeros((total, 128), dtype=torch.bool, device='cuda').scatter_(1, ids_t, True)
                same = torch.zeros((total, 128), dtype=torch.bool, device='cuda').scatter_(1, slot_ids[ids_s], True)
                full_t, full_s = target + shared_teacher.float(), arms['student'] + shared_student.float()
                full_gap = (full_t - full_s).norm(dim=1)
                quiet = (target - arms['student']).norm(dim=1) < NEAR_ZERO * arms['student'].norm(dim=1).clamp(min=1e-30)
                shared_gap = (shared_teacher.float() - shared_student.float()).norm(dim=1)
                measured = {}
                for name in table:
                    measured[name] = {}
                    for d, by_class in table[name].items():
                        measured[name][d] = {}
                        for c, take in by_class.items():
                            mask_t = torch.tensor(take, device='cuda')
                            count = int(mask_t.sum())
                            if not count:
                                continue
                            norm_t = target[mask_t].norm(dim=1).clamp(min=1e-30)
                            measured[name][d][c] = {
                                'positions': count,
                                'deleted_mass': float(dense_t[mask_t][:, ~retained].sum(1).mean() / r7.SCALE),
                                'selection_overlap': float((chosen[mask_t] & same[mask_t]).sum(1).float().mean() / 8),
                                **{'E_' + arm: float(((target[mask_t] - value[mask_t]).norm(dim=1) / norm_t).mean())
                                   for arm, value in arms.items()},
                                'shared_relative_difference': float((shared_gap[mask_t]
                                                                     / shared_teacher[mask_t].float().norm(dim=1).clamp(min=1e-30)).mean()),
                                'full_delta_relative': float((full_gap[mask_t]
                                                              / full_t[mask_t].norm(dim=1).clamp(min=1e-30)).mean()),
                                'shared_share_of_full_delta_squared': float((shared_gap[mask_t] ** 2
                                                                            / full_gap[mask_t].clamp(min=1e-30) ** 2).mean()),
                                'positions_without_routed_difference': int(quiet[mask_t].sum())}
                if layer in CAPTURED:
                    reused = compare_with_capture(measured, captured_reading['layers'][str(layer)])
                    if reused > REUSE_TOLERANCE:
                        raise RuntimeError('layer %d does not reproduce the R7 reading: %g' % (layer, reused))
                pairs = out / ('layer-%02d-pairs.npz' % layer)
                np.savez(pairs, X=X.cpu().numpy(), Ps=p_student.cpu().numpy(), Pt=p_teacher.cpu().numpy(),
                         Ws=mlp.router.cpu().numpy(), bs=mlp.bias.cpu().numpy(), Wt=teacher_router.cpu().numpy(),
                         bt=teacher_bias.cpu().numpy(), target=target.cpu().numpy(),
                         **{'arm_' + arm: value.cpu().numpy() for arm, value in arms.items()},
                         shared_student=shared_student.cpu().numpy(), shared_teacher=shared_teacher.cpu().numpy(),
                         student_ids=ids_s.cpu().numpy(), teacher_ids=ids_t.cpu().numpy())
        reading = {'positions': total, 'mask': kept[layer], 'measured': measured,
                                      'pairs': {'file': pairs.name, 'sha256': common.mw.l02_worker.sha256_file(pairs),
                                                'bytes': pairs.stat().st_size},
                                      'rebuilt_relative_gap': gap, 'seconds': time.monotonic() - started_layer}
        return reading, reused

    for layer in moe:
        if layer not in kept:
            layers[str(layer)] = {'positions': total, 'mask': None, 'measured': None,
                                  'reason': 'the retained-expert mask has no entry for this layer'}
            captured[layer] = None
            continue
        X = torch.cat(captured[layer], dim=0).to('cuda')
        captured[layer] = None
        if X.shape != (total, b02_schedule.WIDTH):
            raise RuntimeError('the MoE of layer %d was not called once per row' % layer)
        layers[str(layer)], reused = measure(layer, X)
        if reused is not None:
            reuse[str(layer)] = reused
        del X
        print(json.dumps({'layer': layer, 'positions': total,
                          'gap': layers[str(layer)]['rebuilt_relative_gap'],
                          'seconds': round(layers[str(layer)]['seconds'], 1)}), flush=True)
        torch.cuda.empty_cache()
    return {'batch': args.batch, 'phase': PHASE, 'source_commit': args.source_commit, 'status': 'LAYER_MAP_COMPLETE',
            'rows': len(order), 'positions': total, 'blocks': len(blocks), 'moe_layers': moe,
            'dense_layers': [i for i in range(len(blocks)) if i not in moe],
            'unmeasured_layers': [i for i in moe if i not in kept], 'layers': layers,
            'reuse_of_the_captured_layers': reuse, 'reuse_tolerance': REUSE_TOLERANCE,
            'dataset_sha256': manifest['train_sha256'], 'mask_sha256': r7.MASK_SHA256,
            'teacher_sha256': r7.TEACHER_SHA256, 'model_sha256': r8_common.MODEL_SHA256,
            'positions_sha256': common.mw.l02_worker.sha256_file(
                r8_capture.terminal(r8_capture.BATCH)[0] / 'positions.json'),
            'forward_seconds': forward_seconds, 'seconds': time.monotonic() - started,
            'memory': {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20},
            'scope': SCOPE, 'promotion_eligible': False}


def worker(args):
    return common.worker_shell(args, worker_map, resolve_batch(args))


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
