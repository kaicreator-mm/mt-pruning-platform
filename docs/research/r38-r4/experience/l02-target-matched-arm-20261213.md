# EXEC2 L02 matched four-arm exact target model technical check (2026-12-13)

Scope: OUTPUT_LABEL=MT_PRUNING_R38_R4_L02_TARGET_MATCHED_ARM_TECHNICAL_CHECK, dispatched HEAD 9dcfb26528833da9990e0f0563634423cc7c47e4 (matched_arms.py ba55b2c1fed73340fb214466b42e609292795ef63877d20bf0c988f46797048a, tests 04f7d6b2bc82fb9d3165ed5ed0771551227c58ad26779ad792862cd9609ff56c inherited unmodified; full L02 suite 48/48 OK in 12.9s on CPU torch 2.10.0+cpu after merging the design tip into task/r38r4-l02-integration). W1 exact target model verified by full streaming SHA under the lease: anchor Fusion GGUF `/home/cc/.cache/mt-pruning/r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf` = `a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170` (766 tensors, 10765 MiB packed on GPU). This is a different model from the prior Fusion receipt (14cc4dd4…); nothing was re-run or transferred. Synthetic token ids only (`ed2a57b07e0f500d76caad9b58da8e7760b696995c9a710a7dc77ccac67004b0`), layer 23, rank 4, seq 8. No fit data access; the prior fit-bind refusal stands.

## Lease

`v100_lease.sh run --hold-akg-lock`, batch `r38-r4-l02-target-matched-arm-v1`, holder `mt-r38r4-l02-local-integration`; run2 acquire 11:50:53Z → release 11:51:42Z rc=0 success, wall 61.4s; nvidia-smi 0 MiB after; GPU freed in process (15711 MiB free). Failed run1 (11:50Z, rc=3, 27.8s) retained: a copied assertion expected the previous turn's in-place-wrapping parameter names (`o.adapter.*`); matched_arms passes the adapter standalone, so the guard now asserts the bridge model has zero parameters and the standalone adapter exactly {down.weight, up.weight}. No other failures; the four-arm logical-access results were already exact in run1.

## Results (torch 2.5.1+cu121, r29 venv, V100-SXM2-16GB)

1. Four logical accesses on the real 48 pristine physical blocks (stateless `execute` with counting replay): BASE 48 visits / 0 adapter calls; BARE_REPEAT 49/0; NONREPEAT_ADAPTER 48/1 (visit0); REPEAT_ADAPTER 49/1 (visit1 only). All exact.
2. Zero-init equivalence, bitwise (max_absdiff 0.0 for all three): BASE vs the pinned bridge `model.hidden` pristine path; NONREPEAT_ADAPTER(zero) vs BASE; REPEAT_ADAPTER(zero) vs BARE_REPEAT — the stateless post-o `adapted_block` path is bitwise identical to the pinned i61 block arithmetic on this target model at zero init.
3. Gradients (nonzero adapter up ~ N(0,0.01), checkpointed full-sequence arm schedules, training=True): NONREPEAT_ADAPTER down 0.9645 / up 1.4236; REPEAT_ADAPTER down 0.6570 / up 1.3040 — finite and nonzero through the frozen quantized decode path; the bridge model has zero trainable parameters, the standalone adapter is the only trainable part.
4. Cross-length recompute discrepancy (prefix 6 vs full 8, REPEAT structure, report + bound): zero-adapter control max_absdiff 0.4336 (rel 1.47% at hidden absmax ~29.4), nonzero adapter 0.5078 (rel 1.72%), bound 1.734375 (max(4×control, 0.002×scale)) — within bound. The fp16 cross-length noise floor exists on this target model without the adapter and the adapter stays at the same order, not a causality violation.
5. VRAM: allocated peak 10853 MiB, reserved peak 10902 MiB (guard ≤ 15000). Script SHA256 committed with the receipt; GPU released immediately after the run.

## What was NOT proven

- No actual fit binding, training, panel, generation, quality or promotion claim; L02 arms remain a scoped mechanism candidate on synthetic inputs.
- No llama.cpp runtime parity; the pinned explicit-research bridge only.
- Single layer (23), one synthetic draw, no sweep; equal logical visits do not mean equal FLOPs; arm benefit isolation is a separate future matched experiment.
- CPU fixture outcomes and this technical check do not constitute model or loop-arm qualification; PR148 status unchanged by this check.
