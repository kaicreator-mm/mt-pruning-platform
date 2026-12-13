# L02 GGUF bridge minimal local integration and bounded synthetic GPU check (2026-12-13)

Scope: OUTPUT_LABEL=MT_PRUNING_R38_R4_L02_MINIMAL_LOCAL_INTEGRATION, branch `task/r38r4-l02-integration` off `research/r38-r4-design` @ aac3deb1a86849994fc6fe68dbbdbb08b085f19f, executed on CC-LAN200 (V100 host) per handoff `w1-actual-termination-replay-l02-local-integration-20261213.md`. Model-interface integration and synthetic-input technical verification only; the prior actual fit-binding tool safety refusal was not retried or bypassed; no training data, no panel, no generation, no new queue submission.

## What was built

- `scripts/r38_r4/l02/gguf_output_integration.py` — `wrap_attention_output` swaps `block.o` of the pinned i61 bridge Block with an `_AdaptedProjection` wrapper (post-o, pre-residual L02 OutputAdapter); the pinned `i60_gguf_linear.py` / `i61_gguf_model.py` / L02 `output_adapter.py` sources run unmodified (hash-pinned by tests). `SyntheticStore` replicates the `i61.Store.get` contract over fabricated Q4_K/Q6_K/F16/F32 payloads with per-block quant headers so decode stays finite without any stored model identity.
- `tests/r38_r4/l02/test_gguf_output_integration.py` — 10 synthetic CPU tests: pinned source hashes, payload determinism/finite decode, exact 16-tensor fixture consumption, zero-init bitwise parity, adapter-in-path effect, gradient through the frozen decode path (adapter params are the only leaves), causal prefix invariance of the MoE block, checkpoint recompute parity (output + adapter grads bitwise equal), matched-pair wrapped blocks, geometry/rank guards.
- `scripts/r38_r4/l02/gguf_output_gpu_check.py` — bounded synthetic-only GPU technical check, executed under the shared V100 lease (`v100_lease.sh run --hold-akg-lock`, batch `r38-r4-l02-minimal-local-integration-v1`).

CPU pins: integration module `162418931e742b405d5b549482887804ea3a2834b684ff070da36e481a7930a1` (unchanged since commit 3b11329), test `1751e04fa8713c9ff57c6cf56e74ba360b573bb81504826050cb7c9efb52f9f2`, GPU check script `be7d4d9af40de93bd9c6c4a0706874bcafa07b5f4d94b9d708345e5370e9ec8a` (final, includes the Store list fix and the control-based causality criterion), i60 `f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6`, i61 `a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35`, adapter `723d49fff6a634be044c2212153b436114d71b25f96b7d10aadd61091df7ced3` (matches `w1-l02-output-adapter-prep-20261213.md`).

## CPU results

Full L02 suite 38/38 OK in 11.9s (`python -B -m unittest discover`, CPU torch 2.10.0+cpu, numpy 2.5.5, mt-pruning-cuda venv) — 28 prior fixture tests unmodified and passing + 10 new integration tests.

## GPU results (Tesla V100-SXM2-16GB, torch 2.5.1+cu121, r29 venv, Python 3.10.20)

Lease: acquire 10:31:17Z → release 10:33:46Z rc=0 success, `--hold-akg-lock`; nvidia-smi 0 MiB after. Model pin asserted under lease: deployed Fusion GGUF SHA `14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e`, 766 tensors, packed bytes on GPU 10765 MiB. Synthetic token ids only (SHA `ed2a57b07e0f500d76caad9b58da8e7760b696995c9a710a7dc77ccac67004b0`), layer 23, rank 4, seq 8, wall 62.6s. Receipt: `l02-minimal-local-integration-20261213.json` (same directory).

1. Zero-init equivalence: adapter at matched-pair zero init on the real 48-block bridge path — hidden and last-position logits bitwise equal, max_absdiff 0.0.
2. Causality (nonzero adapter, up ~ N(0,0.01)): prefix-vs-full recompute noise compared against the same-length zero-adapter control. Control (no adapter contribution) noise floor is itself 0.67–0.75 abs (rel ≈ 2.1–2.4% at hidden absmax ≈ 31.8) for k=3..7, exact only at k=8; the nonzero-adapter run shows 0.031–0.296 abs (rel ≤ 0.93%) — at or below the control floor, all within the declared bound (max(4×control, 0.002×scale)). The adapter introduces no causality violation; the cross-length recompute noise reproduces the known fp16 reduction-order sensitivity (R3 cache-split precision discrepancy territory) and exists without the adapter.
3. Gradient: one checkpointed full-model backward on synthetic hidden loss — adapter grads finite and nonzero (down 0.0532, up 0.0486); adapter params are the only trainable leaves (base weights are frozen buffers; embedding input detached by the pinned bridge).
4. Checkpoint recompute: real bridge block 23, direct vs `checkpoint(use_reentrant=False)` — output and adapter grads bitwise equal, max_absdiff 0.0. Single-block scope: a full-model no-checkpoint backward would retain decoded expert weights (~9.4 MB per active-expert projection × ~40 experts × 48 blocks) and exceed 16 GiB; the pinned i61 training path checkpoints per block, so per-block parity is the contract that matters.
5. Resource: allocated peak 10925 MiB, reserved peak 11000 MiB (guard ≤ 15000), GPU freed in process (15461 MiB free after), lease released immediately after the run.

## Failed attempts (recorded, not hidden)

- Run 1 (10:30:21Z, rc=4, 29s): `i61.Store` requires the reader tensor list; passing a `{name: tensor}` dict iterated keys (`'str' object has no attribute 'name'`). Fixed by passing `GGUFReader(...).tensors`.
- Run 2 (10:31:59Z, rc=3, 42s): causality judged against a fixed 1e-3 absolute tolerance; failed at 0.03–0.30. The failure was a miscalibrated criterion, not an integration defect — the third run added the zero-adapter control and showed the model's own recompute noise floor is ~0.7 at this seq/precision.
- CPU round 1 (9 shape failures): two fixture bugs — k/v projection out-dim computed as HEADS//KV_HEADS×HEAD_DIM instead of KV_HEADS×HEAD_DIM (1024 vs 512), and quant header bytes written only to the first 144/210-byte block of each packed row (random bytes → random fp16 scales → NaN). Fixed per-block.

## What was NOT proven

- No actual fit binding, training, fine-tuning, quality or translation claim; L02 remains a scoped single-axis implementation candidate. The prior fit-binding safety refusal stands.
- Deployment runtime (llama.cpp) numeric parity is not exercised; this is the explicit-research bridge only. "Adapter alone is not proof of complete model causal/cache parity."
- GPU verification is single layer (23), seq 8, batch 1, one synthetic draw; no hyperparameter or layer sweep, no panel, no promoted candidate, no formal DAG closure.
- Causality is established as "within the model's own recompute noise floor", not bitwise, for cross-length recomputes on fp16 CUDA.

## Remaining questions

- Whether the fp16 cross-length recompute noise floor (~2.3% rel) interacts with the R3 cache-split precision discrepancy mechanism if L02 ever reaches an actual runtime path.
- Actual fit binding and role qualification remain separate unmet prerequisites per the handoff.
