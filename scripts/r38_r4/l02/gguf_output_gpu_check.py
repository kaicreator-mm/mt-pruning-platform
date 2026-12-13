"""Bounded synthetic-input GPU technical check: L02 attention-output adapter on
the pinned i61 GGUF bridge over the deployed Fusion GGUF.

Minimal local variant, run only under the shared V100 lease (--hold-akg-lock).
Synthetic token ids only: no fit data, no panel, no generation, no training.
Frees the GPU before exit; the lease wrapper releases the lease around the
process. No quality claim, no candidate promotion, no false readiness.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

MODEL = Path('/home/cc/.cache/mt-pruning/r32-capability-recovery-v2/i56-primary-transfer-v1/primary_fusion.gguf')
MODEL_SHA256 = '14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'
GGUF_PY = Path('/home/cc/.cache/mt-pruning/r28-flex/llama.cpp/gguf-py')
QUANTS_SHA256 = 'f896726209ba8c91afd083dd87031c2d39dc4ef6a78e8a6c12763eeb8ed6ff84'
LAYER = 23
WIDTH = 2048
RANK = 4
SEQ = 8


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
    rec = {'label': 'MT_PRUNING_R38_R4_L02_MINIMAL_LOCAL_INTEGRATION',
           'stage': 'gpu_synthetic_technical_check', 'layer': LAYER, 'rank': RANK, 'seq': SEQ}
    checks = {}

    def finish(ok):
        rec['checks'] = checks
        rec['wall_s'] = round(time.monotonic() - t0, 1)
        rec['status'] = 'GPU_SYNTHETIC_CHECK_TERMINAL' if ok else 'GPU_SYNTHETIC_CHECK_FAILED'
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
        free, _total = torch.cuda.mem_get_info()
        rec['gpu_free_mib_at_start'] = free >> 20
        need(free >= 14000 << 20, 'gpu_free_capacity')

        need(sha256_file(GGUF_PY / 'gguf/quants.py') == QUANTS_SHA256, 'gguf_py_pin')
        here = Path(__file__).resolve().parent
        for p in (str(here.parents[1] / 'r32-recovery'), str(here)):
            if p not in sys.path:
                sys.path.insert(0, p)
        import gguf_output_integration as gi
        import i60_gguf_linear
        import i61_gguf_model
        import output_adapter
        need(sha256_file(Path(i60_gguf_linear.__file__)) == gi.I60_SHA256, 'i60_pin')
        need(sha256_file(Path(i61_gguf_model.__file__)) == gi.I61_SHA256, 'i61_pin')
        need(sha256_file(Path(output_adapter.__file__)) == gi.ADAPTER_SHA256, 'adapter_pin')
        need(sha256_file(MODEL) == MODEL_SHA256, 'fusion_model_pin')

        sys.path.insert(0, str(GGUF_PY))
        import gguf
        reader_tensors = gguf.GGUFReader(str(MODEL)).tensors
        need(len(reader_tensors) == 766, 'tensor_count')
        store = i61_gguf_model.Store(reader_tensors, device='cuda')
        model = i61_gguf_model.Model(store, adapt=False)
        rec['store_packed_bytes_mib'] = store.bytes >> 20
        vocab = int(model.emb.shape[0])
        rec['vocab'] = vocab

        ids = torch.randint(0, vocab, (1, SEQ), device='cuda')  # synthetic ids only
        rec['ids_sha256'] = hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
        with torch.no_grad():
            base_hidden = model.hidden(ids, grad=False)
            base_logits = model.logits(base_hidden[:, -1:])

        nonloop, _loop = output_adapter.matched_pair(WIDTH, RANK, 20261213)
        adapter = nonloop.cuda()
        gi.wrap_attention_output(model.blocks[LAYER], adapter)
        named = set(dict(model.named_parameters()))
        need(named == {'blocks.%d.o.adapter.down.weight' % LAYER, 'blocks.%d.o.adapter.up.weight' % LAYER}, 'adapter_only_trainable')

        with torch.no_grad():
            wrapped_hidden = model.hidden(ids, grad=False)
            wrapped_logits = model.logits(wrapped_hidden[:, -1:])
        zero_exact = bool(torch.equal(base_hidden, wrapped_hidden) and torch.equal(base_logits, wrapped_logits))
        checks['zero_init_bitwise_parity'] = zero_exact
        rec['zero_init_max_absdiff'] = float((base_hidden - wrapped_hidden).abs().max())
        need(zero_exact, 'zero_init_parity')

        # Causality with a noise-floor control: prefix-vs-full recompute on fp16
        # has reduction-order noise (same phenomenon as the R3 cache split
        # precision discrepancy), so the nonzero-adapter run is compared against
        # the same-length zero-adapter control, plus a ULP-scaled bound.
        def prefix_noise(full_h, ids_arg):
            out = {}
            scale = float(full_h.abs().max())
            for k in range(3, SEQ + 1):
                with torch.no_grad():
                    pref = model.hidden(ids_arg[:, :k], grad=False)
                diff = float((pref - full_h[:, :k]).abs().max())
                out[str(k)] = {'exact': bool(torch.equal(pref, full_h[:, :k])), 'max_absdiff': diff,
                               'rel': diff / max(scale, 1e-9)}
            out['hidden_absmax'] = scale
            return out

        with torch.no_grad():
            full_zero = model.hidden(ids, grad=False)
        control = prefix_noise(full_zero, ids)
        with torch.no_grad():
            adapter.up.weight.normal_(0, 0.01)
            full = model.hidden(ids, grad=False)
        adapted = prefix_noise(full, ids)
        rec['causality_control_zero_adapter'] = control
        rec['causality_nonzero_adapter'] = adapted
        causal_ok = True
        for k in range(3, SEQ + 1):
            bound = max(4.0 * control[str(k)]['max_absdiff'], 0.002 * control['hidden_absmax'])
            causal_ok = causal_ok and adapted[str(k)]['max_absdiff'] <= bound
        checks['causality_prefix_invariance_within_noise'] = causal_ok
        rec['causality_bound_per_k'] = {str(k): max(4.0 * control[str(k)]['max_absdiff'], 0.002 * control['hidden_absmax']) for k in range(3, SEQ + 1)}
        need(causal_ok, 'causality')

        adapter.zero_grad(set_to_none=True)
        hidden = model.hidden(ids, grad=True)  # i61 default: per-block checkpoint
        hidden.float().square().mean().backward()
        grads = {n: p.grad for n, p in adapter.named_parameters()}
        grad_ok = all(g is not None and torch.isfinite(g).all() and float(g.norm()) > 0 for g in grads.values())
        checks['gradient_finite_nonzero'] = grad_ok
        rec['gradient_norms'] = {n: float(g.norm()) for n, g in grads.items()}
        need(grad_ok, 'gradient')
        g_ckpt = [p.grad.detach().clone() for p in adapter.parameters()]

        # Checkpoint recompute parity on the real bridge block, single-block scope:
        # full-model no-checkpoint backward would retain decoded expert weights and
        # exceed 16GiB; the pinned i61 training path checkpoints per block.
        from i60_gguf_linear import decode
        from torch.utils.checkpoint import checkpoint
        with torch.no_grad():
            packed = model.emb[ids.reshape(-1)].contiguous()
            x_in = decode(packed, model.emb_kind).reshape(*ids.shape, WIDTH)
        block = model.blocks[LAYER]
        adapter.zero_grad(set_to_none=True)
        y_direct = block(x_in)
        y_direct.float().square().mean().backward()
        g_direct = [p.grad.detach().clone() for p in adapter.parameters()]
        adapter.zero_grad(set_to_none=True)
        y_ckpt = checkpoint(block, x_in, use_reentrant=False)
        y_ckpt.float().square().mean().backward()
        g_ckpt_b = [p.grad.detach().clone() for p in adapter.parameters()]
        out_exact = bool(torch.equal(y_direct.detach(), y_ckpt.detach()))
        grad_exact = bool(all(torch.equal(x, y) for x, y in zip(g_direct, g_ckpt_b)))
        rec['checkpoint_recompute'] = {'output_bitwise_equal': out_exact,
                                       'grads_bitwise_equal': grad_exact,
                                       'output_max_absdiff': float((y_direct.detach() - y_ckpt.detach()).abs().max())}
        checks['checkpoint_recompute_parity'] = out_exact and grad_exact
        need(checks['checkpoint_recompute_parity'], 'checkpoint_recompute')

        rec['memory'] = {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                         'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20}
        need(rec['memory']['reserved_peak_mib'] <= 15000, 'reserved_limit')

        del model, store, hidden, full, y_direct, y_ckpt
        torch.cuda.empty_cache()
        free2, _ = torch.cuda.mem_get_info()
        rec['gpu_free_mib_after_free'] = free2 >> 20
        checks['gpu_freed_in_process'] = free2 >= 14000 << 20
        rec['host'] = 'cc-lan200-v100'
        finish(all(checks.values()))
    except SystemExit:
        raise
    except Exception as exc:  # bounded diagnosis: partial receipt, nonzero exit
        rec['error_type'] = type(exc).__name__
        rec['error'] = str(exc)[:500]
        rec['checks'] = checks
        rec['status'] = 'GPU_SYNTHETIC_CHECK_ERROR'
        rec['pass'] = False
        out = json.dumps(rec, sort_keys=True)
        print(out, flush=True)
        if a.out:
            Path(a.out).write_text(out + '\n')
        raise SystemExit(4)


if __name__ == '__main__':
    main()
