# R38-R5 — Training-Driven Capability Recovery

Status: ACTIVE_RESEARCH. Parent issue #30; predecessor R38-R4 (`docs/research/r38-r4`).
Objective: recover zh-my / my-zh translation quality on the pruned K64 Fusion model
(`a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170`) through actual
fine-tuning, distillation and targeted mechanism work, with every candidate compared against
the same base model, data, budget and decoding.

## Task DAG

```text
R00 Historical asset reuse
A01 Training dataset construction      A02 Teacher output/state cache (later)
A03 Development and retention baseline B00 Training runtime optimization
B01 Multi-layer Adapter baseline  ->  B02 Adapter capacity/position optimization
C01 Translation knowledge distillation -> C02 Hidden-state distillation -> C03 Semantic fact recovery
D01 Trainable selective Loop        D02 Direction-aware N-gram/Engram
E01 Joint training and ablation     E02 Extended translation evaluation
F01 Quantization / GGUF / deployment   Z01 Research convergence and experience
```

## R00 / A01 / A03 — actual assets and data roles

- **Training**: the 110 ALT110 fit rows (55 my-zh / 55 zh-my, all `train_allowed`, max 253
  tokens). Owner authority "使用 ALT 数据微调" (2026-12-15) plus the R38-R5 D1 target of
  100-300 rows. B01 consumes one epoch plus 18 seeded repeats (9 per direction) = 128
  micro-samples, 9,911 supervised tokens (my-zh 1,058 / zh-my 8,853).
- **Fixed probe (32 rows)** and **generation panel (16 rows)**: the already approved OmniL2L
  calibration/selection evaluation groups (16 per direction), reused as a *revealed
  development* panel. They are never trained on. Generation uses the median-length 8 of 16
  per direction with `cap = min(192, max(64, reference + 48))`.
- **Excluded**: FT120 (HOLD), Native200 and #13 (protected), unadmitted synthetic candidates.
- **Runtime**: the R38-R4 real-fit driver stack (pinned i60/i61 GGUF bridge, chunked FP32
  response CE, AdamW, activation checkpointing, explicit final reload). Training and
  generation now run as separate bounded leases so a slow full-prefix evaluation cannot
  consume the training lease.

Panel preflight (`scripts/r38_r5/b01/panel.py`) authenticates the historical bundle,
builds the rows, applies the same validation the GPU worker uses, and records the source
hashes the worker verifies before touching the GPU.

## B01 — ordinary multi-layer Adapter baseline

Hypothesis: a four-layer rank-8 attention-output residual Adapter recovers pruned
translation ability that the single-layer rank-4 Adapter of R38-R4 could not.

| Item | Value |
|---|---|
| Layers | 3, 8, 15, 31 (evidence: routing gaps at 3/8, measured state drift at 15, largest unconfounded drift window at 31) |
| Adapter | `down` random, `up` zero; scale `alpha/rank = 2.0` |
| Trainable parameters | 131,072 |
| Optimizer | AdamW, lr 1e-4, weight decay 0.01, cosine schedule, 6 warmup steps |
| Batch | micro batch 1, gradient accumulation 4 → 128 optimizer steps over four epochs of the 128-sample set (epoch 0 keeps the rung-1 order, later epochs are seeded reshuffles) |
| Precision | FP32 adapter, loss and optimizer state; frozen quantized base |
| Probe | same 32 rows before training and at every checkpoint (teacher-forced response NLL) |
| Checkpoint | every 32 steps: `B01/{032,064,096,128}.pt` with adapter, optimizer, RNG state and totals, each verified by an explicit reload; a later run may start from a verified checkpoint of the same configuration |

Layer evidence sources: `docs/research/r38-r2/a01/fit26-layer-stability.md`,
`fit38-router-margin-diagnostic.md`, `final-fit110-layer-map.json`,
`docs/research/r37/d01/live-l15-intermediate.md`, `docs/research/r37/d03/`.

## B00 — cached decoding (2026-12-15)

Full-prefix generation costs about 4.47 s per token, so 32 generations took 2h15m.
`kv_generate.KVDecoder` processes the prompt with the pinned block math, keeps per-layer
keys and values, and lets each new token attend to that cache. `kvcheck-v2` compared it
with the full-prefix outputs of `r38-r5-b01-generate-v1` on all 16 rows of both arms:

- Speed 0.68–0.74 s per token (6.1–6.6× faster).
- The first generated token's logits are bit-identical on all four probed rows; all 48
  probed decode steps chose the same token, with the leading logit moving by at most 0.36.
- 25 of 32 rows are token-identical. The other 7 change at a near-tie: the two leading
  logits come within 0.0–0.14 at some step and the two paths resolve it differently.
  Half of all rows have a top-2 gap of at most 0.1 at their tightest step.

Conclusion: the cached decoder is numerically equivalent up to float16 rounding but not
token-identical, because greedy decoding under float16 is a coin flip at ties. Cached
generation therefore measures its own BASE control in the same lease, every generated token
records its leading-logit gap, and paired differences are split into decisive and tie-level
ones. `kvcheck-v3` was meant to add a step-by-step diagnosis of each divergent row.

`kvcheck-v3` failed after its 32 row comparisons (7 divergent rows): the diagnosis
stored its first located difference with `dict(summary, split, ...)`, which is not a
valid call, and wrote no report. The test had produced a "divergence" only through a
wrong reference digest, where both decoders in fact agree, so that branch had never run.
`kvcheck-v4` (commit `e6634210`) repeats the check; a test now forces a real divergence
and a failing diagnosis keeps the row evidence instead of losing it.

`fast_moe.grouped_moe` applies the same idea to training and prefill: the pinned MoE
arithmetic with each expert bank dequantized once per call. Toy tests show bitwise-equal
outputs, input gradients and adapter gradients through 48 checkpointed blocks, but only
for toy blocks wrapped in the tests' own four-argument lambdas. On the real model the
block forward is `kv_generate.prefill_block`, which takes the expert function by keyword
and returns `(x, keys, values)`; two launches failed on that signature before it was
fixed (`b01/failed-attempts.json`). `run_blocks` now follows it (commit `e66dbbc9`) and a
test calls the real function (commit `f24cbd5c`). The `moecheck` phase records the
comparison on the real model before any use; its result is reported under B01 once run.

Record: `experience/b00-cached-decoding-20261215.yaml`, evidence under `b00/`.

### Interrupted lease

The shared lease is limited to 180 minutes and the 128-step run takes about 150 minutes of
optimizer work plus probes and reloads, so a slow host can end the lease before the final
receipt exists. Nothing is then replayed or discarded:

- The driver saves each checkpoint and verifies it by an explicit reload before it trains
  on, so an interrupted chain leaves a reload record (`reload-NNN.json`) for every
  checkpoint it completed.
- The worker (`b01_worker.py`, commit `265d7ad7`/`d9076aac`) continues such a chain from
  its last completed checkpoint under a new batch identity (`--train-batch`). It accepts
  the checkpoint only if the reload record matches the file hash, the chain has ended with
  a failure, the adapter and model modules are byte-identical and the training part of the
  driver is unchanged (AST comparison without the generation function).
- `recover_and_queue.sh` arms this after the running chain and then runs the evaluation
  queue on the continued chain. It exits without action when the chain ended normally.

A host reboot is the harsher case: the controller dies with the worker, so the receipt
stays `CONTROLLER_RESERVED` and every transient waiter unit is gone. On 2026-12-15 the V100
went off the network at about 10:08Z, during the step-96 probe of `r38-r5-b01-train-v6`.

- `reconcile.py` closes such a chain from evidence only: one unreleased acquire in the
  lease history, a boot time later than the claim, an inactive unit. The chain becomes
  `CHAIN_FAILED_NO_REPLAY`; run files stay untouched.
- The lease script recovers a leftover `lease.json` by itself at the next acquire and logs
  it as `stale_lease_recovered`.
- The first continuation (`r38-r5-b01-train-v7`) was refused in the RESUME phase: the
  frozen model identity in a checkpoint carries object ids and data pointers, which differ
  from one process to the next. `resume_state` now compares the process-independent part
  (weight checksum, tensor names, order, version counters); a cross-process test covers it
  (commit `f9ae3ac4`). The chain continued as `r38-r5-b01-train-v8` from step 64, so steps
  65-96 were computed twice.
- Waiter and queue units must not be named `rNN-…`: the lease counts them as running MT
  work and refuses every later batch. The scripts exit at once under such a name.
- A lease request can also be refused after the claim was written. The lease refuses a
  request while the GPU is busy, an MT unit or process is active, a lock is held, the disk
  is low or the 1-minute host load is 6.0 or more. Right after the K128 teacher panel the
  load was 9.6, so `kvcheck-v4` and `moecheck-v3` were refused although neither worker had
  started, and their receipts said the chains had failed. `reconcile.py --release-refused`
  freed both identities from the lease history (a refusal each, no acquire, no run
  directory) and kept the receipts as `*.lease_refused.json`. The controllers now apply the
  lease's own admission rule before they claim, free a request the lease still refuses, and
  count only an acquire as a used identity (commit `288d08fa`).

### Evaluation queue

`queue.sh` runs each remaining job as its own no-replay controller run, waits for the
predecessor receipt, retries only while the GPU or the shared locks are busy, and stops at
the first failed chain. Cached generation is used only if `kvcheck-v4` reports every
divergence at a top-2 tie.

## B01 rung 1 — 32 steps (2026-12-15)

Batches `r38-r5-b01-train-v5` and `r38-r5-b01-generate-v1` (source `42e31fa5`), both
`CHAIN_TERMINAL`. 32 optimizer updates over 128 micro-samples (9,911 supervised tokens);
training lease 42.5 min of which 81.9% is optimizer work; peak 11,104 MiB reserved.

| Measure | my-zh | zh-my |
|---|---:|---:|
| Fixed probe NLL, BASE → B01 (32 rows) | 2.112220 → 2.109203 (−0.14%) | 0.631542 → 0.627867 (−0.58%) |
| Probe rows improved / worsened | 8 / 8 | 12 / 4 |
| Generation chrF++, BASE → B01 (8 pairs) | 16.043 → 15.897 (−0.146) | 27.768 → 28.582 (+0.814) |
| Pairs improved / worsened / unchanged | 0 / 1 / 7 | 3 / 1 / 4 |
| Semantic classes (BASE and B01) | 7 correct, 1 major | 3 correct, 2 minor, 3 major |

All 32 generations ended with EOS and none was capped; no digit errors. **No semantic
error was corrected** and one zh-my row regressed (a wrong body part). The zh-my metric
gain is mostly the output aligning with the reference wording. Verdict:
`INSUFFICIENT_ALONE_NO_SEMANTIC_ERROR_CORRECTION_NO_PROMOTION`. K128 was not measured on
this panel.

Remaining error types (see `b01/derived/semantic-review.json`): a loanword rendered as a
place name, a blended body-part term, a wrong anatomical term, a garbled loanword
transliteration, and two lexical role mismatches. These are lexical and knowledge gaps, not
fluency problems, which is the input for the targeted recovery nodes.

Records: `experience/b01-32step-actual-training-20261215.yaml`, `b01/` (redacted evidence
and the reloadable `run/B01/32.pt`), `actual-status-20261215.json`. Raw text stays on V100
and in `gdrive:MT-Pruning/R38-R5/B01-32step-v1/`.

### Continuation

The B01 baseline budget is 128 optimizer steps with checkpoints and probes every 32 steps;
256 and 512 steps require a positive generation signal in both directions.

The 32-step checkpoint inside the 128-step schedule is not the rung-1 model: the cosine
schedule now spans 128 steps, so its learning rate at step 32 is still near its peak. The
same micro-samples in the same order give a fixed-probe change of −0.70% (my-zh) and −1.76%
(zh-my) at that point, against −0.14% and −0.58% for rung 1 (24 of 32 rows improved, 8
worsened). Only generation can tell whether that is recovery or overfitting to 128 samples.

Selection rule, fixed on 2026-12-15 before any 64- or 128-step generation existed. A
checkpoint counts as a *positive candidate* only if, against BASE in the same lease and
decoder:

1. the paired chrF++ delta is not negative in either direction and its mean over both
   directions is positive;
2. the semantic review finds no new major or minor error in either direction;
3. at least one improved pair rests on a decisive difference (top-2 margin above 0.25 on
   both arms at the first differing token), not only on tie-level changes.

The 256/512 extension needs a positive candidate. Without one the result is reported as
insufficient and the R38-R6 error-diagnosis branch starts from the evidence, not from an
assumed gain.

- `r38-r5-b01-train-v6` (source `aed76802`) runs the 128-step budget in one lease.
- A sequential queue (`scripts/r38_r5/b01/queue.sh`) then runs, in order and each under its
  own no-replay lease: `kvcheck-v4` (final cached decoder with first-divergence
  diagnosis) and cached BASE+B01 generation for the 64- and 128-step checkpoints. It
  stops at the first failed chain and does not use the cache unless `kvcheck-v4` reports
  every divergence on a top-2 tie. `moecheck-v3` follows from a source with the fixed
  grouped-MoE path.
- If the training lease ends the chain early, `recover_and_queue.sh` (source `d9076aac`)
  continues it under a new batch identity from the last completed checkpoint and runs the
  same queue against the continued chain (64-step checkpoint from the interrupted chain,
  128-step checkpoint from the continuation).
- `analyze_run.py` takes the segments of a chain in order, so either outcome is analysed
  by one command.
- The original K128 teacher answers the same development prompts in
  `docs/research/r38-r6` (A02) once this queue has ended.

How the continuation went (2026-12-15, UTC):

- `r38-r5-b01-train-v6` was ended by the host reboot after step 96; `r38-r5-b01-train-v8`
  (source `f9ae3ac4`, lease from 12:22:04Z) continued it from step 64 and ended
  `CHAIN_TERMINAL` at 13:49:36Z. Steps 65-67, computed in both chains, agree bit for bit
  (loss, learning rate, gradient norm, adapter change norm, micro-samples).
- The continuation waiter then tried to start the evaluation queue directly from the raw
  git blob and failed with "Permission denied" (exit 126): deployed blobs carry no
  execute bit. The GPU stayed idle for 39 minutes (13:49:36Z-14:28:48Z) until a queue was
  armed by hand. Queue scripts are now started through `/usr/bin/bash`.
- `moecheck-v1` (source `f9ae3ac4`) and `moecheck-v2` (source `58b32a99`) each failed
  within seconds of the model being bound: the worker passed the binding dictionary where
  the raw model was expected, then the expert function into the RoPE theta. Neither
  produced a comparison. The evaluation queue that still carried the unfixed path is
  stopped before it can claim `moecheck-v3`; that batch runs from source `f24cbd5c`.
