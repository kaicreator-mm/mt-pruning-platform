# EXEC2 L02 final local integration: run entry, evaluator, attribution, checkpoint and queue interface (2026-12-13)

Scope: OUTPUT_LABEL=MT_PRUNING_R38_R4_L02_FINAL_LOCAL_INTEGRATION, dispatched HEAD 16c3e6bdc03a2f725ee66ab770d522eac8cee5cd merged into task/r38r4-l02-integration. Inherits R38-R4-EXEC2, the 73 cumulative CPU fixtures and the prior target-model GPU technical verifications; none of them were re-run as evidence. New files: `scripts/r38_r4/l02/l02_eval.py`, `scripts/r38_r4/l02/l02_worker.py`, `tests/r38_r4/l02/test_l02_worker.py`.

## What was built

1. **Run entry** (`l02_worker.py`): two-phase controller/worker. Controller checks the shared lease status (refuses GPU when busy unless explicitly allowed), starts the bounded worker under `v100_lease.sh run --hold-akg-lock` with a hard `/usr/bin/timeout`, scans the lease history for the release record and writes a chain receipt as a *sibling* of the run dir (the run dir belongs to the driver's exclusive evidence contract). Worker binds: the pinned W1 target model through the i61 bridge (`hidden` = matched four-arm schedule over the 48 pristine blocks + norm, `logits` = chunked frozen output head), matched zero-init adapter pair, synthetic 12/4/2 panel, evaluator, attribution and checkpoint manifest. A CPU toy binding (48 distinct frozen buffer-only blocks) exercises the identical chain without the GPU.
2. **Generation evaluator** (`l02_eval.py`): pure-Python chrF++ (char6 word2 beta2) with the same statistic path as sacrebleu 2.6 CHRF (punctuation split, clipped n-gram match statistics, effective-order F-beta), digit multiset difference, hypothesis/reference hashes. Pure Python is required because the pinned GPU worker environment carries no sacrebleu; CPU tests cross-check 45 synthetic pairs against sacrebleu to 1e-7.
3. **Quality attribution**: the existing `attribution.analyze` is wired over the four arms' generation results (paired comparisons BASE/BARE_REPEAT/NONREPEAT/REPEAT via q00 `compare_pair`, interaction term, digit-error flags); result written to `attribution.json` with `promotion_eligible=false`.
4. **Checkpoint management**: driver checkpoints every 4 updates; the worker adds `checkpoints.json` manifest with per-file SHA256 and `recovery: SAVED_NOT_AUTOMATIC` (no auto-recovery path exists).
5. **V100 queue interface**: lease status parsing (including the upstream legacy double-quote JSON repair used by the pinned live_entry), busy refusal, bounded lease run, release-record readback, and an in-run guard that re-validates lease.json batch/holder/deadline (using the same legacy repair) on every driver check.

## CPU verification

Full L02 suite **83/83 OK in 13.1s** on pinned CPU torch 2.10.0+cpu (73 inherited + 10 new chain tests: evaluator equivalence, synthetic panel shape/determinism/independence, full toy chain terminal with exact totals 24/24 updates 8/8 generations, per-arm artifacts and checkpoint layout, guard-trip FAILED_NO_REPLAY without attribution/manifest, independent-seed panel disjointness, lease status parse and legacy JSON repair).

## GPU chain verification (synthetic inputs, W1 exact target model)

Batch `r38-r4-l02-chain-integration-v1`, holder `mt-r38r4-l02-local-integration`, lease `--hold-akg-lock`: release 13:01:45Z rc=0 success, unit wall 422s, worker wall 419.7s, nvidia-smi 0 MiB after, GPU freed in process (15715 MiB free). Target identity asserted by full streaming SHA: `a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170`; synthetic token ids only, eos 120025 (config), layer 23, rank 4, generation cap 8, lr 0.001, seed 20261213.

Result: `terminal.json` status `DEVELOPMENT_TERMINAL`; totals 24 update attempts / 24 confirmed updates (12 per adapter arm), 8 generation attempts / 8 scored generations; 6 checkpoint files (3 per adapter arm) with manifest SHAs; attribution ran over all four arms in both directions — every synthetic generation capped at 8 tokens, so all pairs are `HOLD_INCOMPLETE` (`complete_rows=0`, interaction null), which is the correct Q00 semantics: capped decoding cannot count as a gain. VRAM: allocated peak 10938 MiB, reserved peak 11036 MiB (guard 15000). No fit data, no real corpus, no promotion.

## Failed attempts (all recorded)

- chain run 1: worker `ModuleNotFoundError: gguf` — the pinned gguf-py path was not inserted in the target-model binding; fixed.
- chain run 2: worker `ModuleNotFoundError: i60_gguf_linear` — bridge path used `HERE.parents[2]` (repo root) instead of `parents[1]`; fixed; controller receipt crashed writing into the non-existent run dir → receipt moved to a sibling path.
- chain run 3: correctly refused by the no-replay guard — run 2's controller had created the run dir as a receipt side effect; stale sibling receipt removed, controller receipt path fixed to sibling.
- chain run 4: `frozen_identity` used `block.gate`; the pinned i61 MoE keeps banks under `block.mlp.gate`; fixed.
- chain run 5: guard `json.loads` on the legacy-format lease.json (same upstream double-quote defect as status) → routed through the legacy repair.
- chain run 6: worker chain completed (`DEVELOPMENT_TERMINAL`); the controller then crashed writing its receipt onto the run-2 stale sibling (a dot-vs-slash rm path typo left it in place), so the committed `chain_receipt.json` is assembled post-hoc from the worker receipt and the lease history release record; worker evidence untouched.
- Six GPU attempts total; five failed fast or mid-setup, each with the traceback preserved; no data authority was touched at any point.

## Not yet satisfied execution conditions (unchanged)

- Actual fit binding: the prior platform tool refusal stands; not retried, rerouted or delegated. The synthetic panel carries no data authority.
- Real text evaluation: generation scoring uses a deterministic synthetic alphabet; binding the real tokenizer and real references is a qualification-stage step.
- No quality/promotion claim: capped synthetic generations are HOLD_INCOMPLETE by design; attribution is diagnostic only.
- Checkpoint recovery is deliberately absent (saved, not automatic); multi-segment runs and a queue-ready worker deployment remain unstarted.
- PR148 state unchanged; no Task DAG modification; no formal closure.
