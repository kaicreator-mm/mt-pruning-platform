"""Bounded synthetic-input GPU technical check: the four matched L02 arms
(matched_arms.py) on the W1 exact target model (anchor Fusion GGUF).

Verifies per-arm logical visit counts and single adapter invocation, zero-init
bitwise equivalence per adapter arm against its structural baseline, adapter
gradients through the frozen quantized decode path, cross-length recompute
discrepancy against a zero-adapter control, and VRAM usage. Synthetic token
ids only; no fit data, panel, generation or training. Run only under the
shared V100 lease; frees the GPU before exit.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

MODEL = Path('/home/cc/.cache/mt-pruning/r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf')
MODEL_SHA256 = 'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'
GGUF_PY = Path('/home/cc/.cache/mt-pruning/r28-flex/llama.cpp/gguf-py')
QUANTS_SHA256 = 'f896726209ba8c91afd083dd87031c2d39dc4ef6a78e8a6c12763eeb8ed6ff84'
LAYER = 23
WIDTH = 2048
RANK = 4
SEQ = 8
PREFIX_LEN = 6


def sha256_file(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    t0 = time.monotonic()
    rec = {'label': 'MT_PRUNING_R38_R4_L02_TARGET_MATCHED_ARM_TECHNICAL_CHECK',
           'stage': 'gpu_synthetic_four_arm_check', 'layer': LAYER, 'rank': RANK, 'seq': SEQ}
    checks = {}

    def finish(ok):
        rec['checks'] = checks
        rec['wall_s'] = round(time.monotonic() - t0, 1)
        rec['status'] = 'GPU_FOUR_ARM_CHECK_TERMINAL' if ok else 'GPU_FOUR_ARM_CHECK_FAILED'
        rec['pass'] = bool(ok)
        out = json.dumps(rec, sort_keys=True)
        print(out, flush=True)
        if a.out:
            Path(a.out).write_text(out + '\n')
        raise SystemExit(0 if ok else 3)

    def need(cond, msg):
        if not cond:
            checks['blocked_' + msg] = False
            finish(False)

    try:
        import torch
        rec['torch'] = torch.__version__
        need(torch.cuda.is_available(), 'cuda_available')
        need(torch.cuda.get_device_capability() == (7, 0), 'sm70')
        torch.manual_seed(20261213)
        torch.cuda.manual_seed_all(20261213)
        torch.set_num_threads(2)
        free, _ = torch.cuda.mem_get_info()
        rec['gpu_free_mib_at_start'] = free >> 20
        need(free >= 14000 << 20, 'gpu_free_capacity')

        here = Path(__file__).resolve().parent
        for p in (str(here.parents[1] / 'r32-recovery'), str(here)):
            if p not in sys.path:
                sys.path.insert(0, p)
        import i60_gguf_linear
        import i61_gguf_model
        import matched_arms
        import output_adapter
        import full_prefix_output
        from i60_gguf_linear import decode

        def sha(p):
            return sha256_file(Path(p))

        need(sha(GGUF_PY / 'gguf/quants.py') == QUANTS_SHA256, 'gguf_py_pin')
        need(sha(Path(i60_gguf_linear.__file__)) == 'f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6', 'i60_pin')
        need(sha(Path(i61_gguf_model.__file__)) == 'a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35', 'i61_pin')
        need(sha(Path(output_adapter.__file__)) == '723d49fff6a634be044c2212153b436114d71b25f96b7d10aadd61091df7ced3', 'adapter_pin')
        need(sha(Path(full_prefix_output.__file__)) == 'a6bccc188b8f256c615db51958ee0ba6ffa30cc8e05f53ae8bfb29ccebb2eef9', 'full_prefix_pin')
        need(sha(Path(matched_arms.__file__)) == 'ba55b2c1fed73340fb214466b42e609292795ef63877d20bf0c988f46797048a', 'matched_arms_pin')
        need(sha(MODEL) == MODEL_SHA256, 'w1_target_model_pin')

        sys.path.insert(0, str(GGUF_PY))
        import gguf
        reader_tensors = gguf.GGUFReader(str(MODEL)).tensors
        need(len(reader_tensors) == 766, 'tensor_count')
        store = i61_gguf_model.Store(reader_tensors, device='cuda')
        model = i61_gguf_model.Model(store, adapt=False)
        rec['store_packed_bytes_mib'] = store.bytes >> 20
        vocab = int(model.emb.shape[0])
        rec['vocab'] = vocab
        blocks = model.blocks
        need(len(blocks) == 48, 'block_count')

        def rot(z, c, s):
            u, v = z.chunk(2, -1)
            return z * c + torch.cat((-v, u), -1) * s

        ids = torch.randint(0, vocab, (1, SEQ), device='cuda')  # synthetic ids only
        rec['ids_sha256'] = hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
        with torch.no_grad():
            packed = model.emb[ids.reshape(-1)].contiguous()
            x0 = decode(packed, model.emb_kind).reshape(*ids.shape, WIDTH)

        # 1) logical access verification: per-arm visit counts and single adapter
        # invocation on the real blocks, via the stateless execute path.
        arm_counts = {}
        for arm in matched_arms.ARMS:
            visits = {'n': 0}
            adapted_calls = {'n': 0}

            def counting_replay(fn, z, _v=visits):
                _v['n'] += 1
                return fn(z)

            def counting_adapted(b, z, ad, _a=adapted_calls):
                _a['n'] += 1
                return full_prefix_output.adapted_block(b, z, ad, rot)

            zero = output_adapter.OutputAdapter(WIDTH, RANK).cuda()
            with torch.no_grad():
                matched_arms.execute(blocks, x0, arm, LAYER, zero if arm in ('NONREPEAT_ADAPTER', 'REPEAT_ADAPTER') else None,
                                     adapted_forward=counting_adapted if arm in ('NONREPEAT_ADAPTER', 'REPEAT_ADAPTER') else None,
                                     replay=counting_replay)
            expected_visits = 49 if arm in ('BARE_REPEAT', 'REPEAT_ADAPTER') else 48
            expected_adapted = 1 if arm in ('NONREPEAT_ADAPTER', 'REPEAT_ADAPTER') else 0
            arm_counts[arm] = {'visits': visits['n'], 'adapter_calls': adapted_calls['n'],
                               'expected_visits': expected_visits, 'expected_adapter_calls': expected_adapted}
            checks['arm_%s_logical_access' % arm] = visits['n'] == expected_visits and adapted_calls['n'] == expected_adapted
        rec['arm_logical_access'] = arm_counts
        need(all(checks.get('arm_%s_logical_access' % arm) for arm in matched_arms.ARMS), 'logical_access')

        # 2) zero-init equivalence per adapter arm against its structural baseline.
        nonloop, _loop = output_adapter.matched_pair(WIDTH, RANK, 20261213)
        adapter = nonloop.cuda()
        # The adapter is passed into matched_arms standalone (no in-place wrapping);
        # the pinned bridge model itself must have zero trainable parameters.
        need(set(dict(model.named_parameters())) == set(), 'model_base_frozen_no_params')
        need(set(dict(adapter.named_parameters())) == {'down.weight', 'up.weight'}, 'adapter_only_trainable')

        with torch.no_grad():
            base_x = matched_arms.execute(blocks, x0, 'BASE', LAYER, None)
            base_norm = model.norm(base_x)
            pristine = model.hidden(ids, grad=False)
            bare_x = matched_arms.execute(blocks, x0, 'BARE_REPEAT', LAYER, None)
            bare_norm = model.norm(bare_x)
            nonrep_zero = model.norm(matched_arms.run_matched_arm(blocks, x0, 'NONREPEAT_ADAPTER', LAYER, adapter, rot))
            rep_zero = model.norm(matched_arms.run_matched_arm(blocks, x0, 'REPEAT_ADAPTER', LAYER, adapter, rot))
        checks['zero_init_base_equals_pristine'] = bool(torch.equal(base_norm, pristine))
        checks['zero_init_nonrepeat_equals_base'] = bool(torch.equal(nonrep_zero, base_norm))
        checks['zero_init_repeat_equals_bare'] = bool(torch.equal(rep_zero, bare_norm))
        rec['zero_init'] = {'base_vs_pristine_max_absdiff': float((base_norm - pristine).abs().max()),
                            'nonrepeat_vs_base_max_absdiff': float((nonrep_zero - base_norm).abs().max()),
                            'repeat_vs_bare_max_absdiff': float((rep_zero - bare_norm).abs().max())}
        need(checks['zero_init_base_equals_pristine'] and checks['zero_init_nonrepeat_equals_base'] and checks['zero_init_repeat_equals_bare'], 'zero_init_parity')

        # 3) cross-length recompute discrepancy, nonzero adapter vs zero control
        # (report + bounded criterion; the fp16 noise floor exists without the adapter).
        def prefix_noise(full_h, arm, ad):
            scale = float(full_h.abs().max())
            out = {}
            with torch.no_grad():
                pref = model.norm(matched_arms.run_matched_arm(blocks, x0[:, :PREFIX_LEN], arm, LAYER, ad, rot))
            diff = float((pref - full_h[:, :PREFIX_LEN]).abs().max())
            out['max_absdiff'] = diff
            out['exact'] = bool(torch.equal(pref, full_h[:, :PREFIX_LEN]))
            out['rel'] = diff / max(scale, 1e-9)
            out['hidden_absmax'] = scale
            return out

        with torch.no_grad():
            bare_full = model.norm(matched_arms.execute(blocks, x0, 'BARE_REPEAT', LAYER, None))
        control = prefix_noise(bare_full, 'REPEAT_ADAPTER', output_adapter.OutputAdapter(WIDTH, RANK).cuda())
        with torch.no_grad():
            adapter.up.weight.normal_(0, 0.01)
            rep_full = model.norm(matched_arms.run_matched_arm(blocks, x0, 'REPEAT_ADAPTER', LAYER, adapter, rot))
        adapted_n = prefix_noise(rep_full, 'REPEAT_ADAPTER', adapter)
        bound = max(4.0 * control['max_absdiff'], 0.002 * control['hidden_absmax'])
        rec['cross_length'] = {'prefix_len': PREFIX_LEN, 'control_zero_adapter': control,
                               'nonzero_adapter': adapted_n, 'bound': bound,
                               'within_bound': bool(adapted_n['max_absdiff'] <= bound)}
        checks['cross_length_within_noise'] = bool(adapted_n['max_absdiff'] <= bound)
        need(checks['cross_length_within_noise'], 'cross_length')

        # 4) adapter gradients through the frozen quantized decode path,
        # checkpointed full-sequence arm schedules (training=True).
        grads_by_arm = {}
        grad_ok = True
        for arm in ('NONREPEAT_ADAPTER', 'REPEAT_ADAPTER'):
            adapter.zero_grad(set_to_none=True)
            y = matched_arms.run_matched_arm(blocks, x0, arm, LAYER, adapter, rot, training=True)
            y.float().square().mean().backward()
            params = dict(adapter.named_parameters())
            if any(p.grad is None for p in params.values()):
                ok = False
                norms = {}
            else:
                norms = {n: float(p.grad.norm()) for n, p in params.items()}
                ok = all(torch.isfinite(p.grad).all() and float(p.grad.norm()) > 0 for p in params.values())
            grads_by_arm[arm] = {'norms': norms, 'finite_nonzero': ok}
            grad_ok = grad_ok and ok
            del y
        rec['gradients'] = grads_by_arm
        checks['gradient_finite_nonzero'] = grad_ok
        need(grad_ok, 'gradient')

        rec['memory'] = {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                         'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20}
        need(rec['memory']['reserved_peak_mib'] <= 15000, 'reserved_limit')

        blocks = None
        del model, store
        torch.cuda.empty_cache()
        free2, _ = torch.cuda.mem_get_info()
        rec['gpu_free_mib_after_free'] = free2 >> 20
        checks['gpu_freed_in_process'] = free2 >= 14000 << 20
        rec['host'] = 'cc-lan200-v100'
        rec['model_sha256'] = MODEL_SHA256
        finish(all(checks.values()))
    except SystemExit:
        raise
    except Exception as exc:
        rec['error_type'] = type(exc).__name__
        rec['error'] = str(exc)[:500]
        rec['checks'] = checks
        rec['status'] = 'GPU_FOUR_ARM_CHECK_ERROR'
        rec['pass'] = False
        out = json.dumps(rec, sort_keys=True)
        print(out, flush=True)
        if a.out:
            Path(a.out).write_text(out + '\n')
        raise SystemExit(4)


if __name__ == '__main__':
    main()
