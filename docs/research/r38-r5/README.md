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
  `docs/research/r38-r6` (A02).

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
  produced a comparison; `moecheck-v3` ran later from source `960c0632`.
- `kvcheck-v3` failed in its diagnosis step (see above under B00) and the lease requests
  that followed the K128 teacher panel were refused by the host-load rule (see
  "Interrupted lease"). The GPU stood idle for two more minutes (14:44-14:46Z) and for
  16 minutes (14:58-15:14Z) while the controllers were fixed; the K128 teacher panel ran
  in between (14:46-14:58Z) on the otherwise idle GPU.

## B01 rung 2 — 64 and 128 steps (2026-12-15)

Batches: training `r38-r5-b01-train-v6` (steps 1-96, interrupted by the host reboot) and
`r38-r5-b01-train-v8` (steps 65-128, continuation); evaluation `r38-r5-b01-kvcheck-v4`
(cached decoder against the full-prefix run), `r38-r5-b01-generate-v2-s064` and
`r38-r5-b01-generate-v2-s128` (source `960c0632`, cached decoder), `r38-r5-b01-moecheck-v3`.
All `CHAIN_TERMINAL` except the interrupted training chain, whose step-64 checkpoint is
authenticated by its reload record. Evidence: `b01-128/` (redacted), raw text on V100 and
in `gdrive:MT-Pruning/R38-R5/B01-128step-v1/`.

Training: 128 optimizer updates over 512 micro-samples (39,644 supervised tokens: four
passes over the same 128-sample list), 9,312 s of optimizer work (72.75 s per update),
peak 11,108 MiB reserved. Loss per 32-update block 0.9455 / 0.8825 / 0.8110 / 0.7794; the
gradient norm per block rose 0.271 / 0.677 / 0.940 / 1.012, so in the last block the
update was clipped at 1.0 on average.

| Checkpoint | Fixed probe NLL my-zh (BASE 2.112220) | Fixed probe NLL zh-my (BASE 0.631542) |
|---|---:|---:|
| 64 | 2.038044 (−3.51%), 14 rows better / 2 worse | 0.586608 (−7.11%), 15 / 1 |
| 128 | 1.985979 (−5.98%), 15 / 1 | 0.562399 (−10.95%), 15 / 1 |

Generation (16 rows, cached decoder, the batch's own BASE control in the same lease; the
BASE text is the same in both batches):

| Checkpoint | my-zh chrF++ BASE → B01 | zh-my chrF++ BASE → B01 |
|---|---|---|
| 64 | 13.922 → 15.895 (+1.97); 2 better / 1 worse / 4 same text; 0 of 4 differences decisive | 28.358 → 30.063 (+1.70); 4 / 2 / 2; 0 of 6 |
| 128 | 13.922 → 16.889 (+2.97); 4 / 0 / 4; 1 of 4 | 28.358 → 29.104 (+0.75); 4 / 2 / 2; 1 of 6 |

All 64 generations ended with EOS, none was capped, no digit errors. The rung-1 numbers
(BASE 16.043 / 27.768) come from the full-prefix decoder and are not comparable at tie
level: the same BASE model differs between decoders on tie-level decisions, which is why
every cached batch measures its own control.

Semantic review (the classes of the 32-step review; `b01-128/derived/semantic-review-*.json`):

| Classes, BASE → B01 | my-zh | zh-my |
|---|---|---|
| 64 steps | 7 correct, 1 major → the same | 2 correct, 2 minor, 4 major → 3 correct, 2 minor, 3 major |
| 128 steps | 7 correct, 1 major → the same | 2 correct, 2 minor, 4 major → the same |

At 64 steps one error was corrected (the sofa loanword of a zh-my row) and none was added;
the correction sits on a tie-level decision and is gone at 128 steps. At 128 steps no
error is corrected and none is added: every changed output is wording or register. The
errors that persist in both directions are lexical and knowledge gaps: the front-bumper
term taken for a place name, thigh rendered as forearm, the phallus museum rendered with
female terms, an invented transliteration of "burrito", the boss as a teacher, the
engagement as a marriage contract.

Selection rule, applied as fixed above:

- 64 steps: rule 1 yes (+1.97, +1.70), rule 2 yes, rule 3 no (no decisive improvement) —
  not a positive candidate.
- 128 steps: rule 1 yes (+2.97, +0.75, mean +1.86), rule 2 yes, rule 3 yes (one improved
  pair per direction on a decisive first decision: a neutral paraphrase in my-zh, +0.43;
  a register change in zh-my, +4.57) — **a positive candidate**.

What the positive signal is, and is not: chrF++ moved up in both directions and part of it
survives the tie test, with no semantic degradation. It is alignment to the reference's
wording and register; the model's semantic error set is unchanged from BASE (9 of 16 rows
correct), and the two decisive changes are not error corrections.

K128 teacher on the same 16 rows (`docs/research/r38-r6/a01`): chrF++ 19.539 (my-zh) and
30.437 (zh-my), above B01@128 by 2.65 and 1.33 and above it on 4 of 8 and 5 of 8 rows.
Semantically the gap is wider: the teacher is correct on 15 of 16 rows (its one error is
an invented transliteration of the same food name). chrF++ on these short rows follows
wording more than meaning: the student's faithful antique-shop sentence scores 14.2 against
the teacher's 28.6.

Decoder and expert path on the real model:

- `kvcheck-v4`: 25 of 32 rows token-identical to the full-prefix run; the 7 divergences
  all sit on top-2 ties (both margins at most 0.19). Over 48 probed steps the argmax always
  agrees while single logits differ by up to 1.21 (median 0.28). Cached decoding takes
  0.31 s per token; a 16-row two-arm batch takes about 10.6 minutes.
- `moecheck-v3`: the grouped expert path reproduces the pinned forward bit for bit (same
  loss, same adapter gradients, largest difference 0.0) on one zh-my row of 119 tokens and
  one my-zh row of 15 tokens, in 6.2-6.8 s against 16.4-17.1 s per micro-sample including
  the backward pass; 12.5 GB allocated against 11.0 GB.

Records: `experience/b01-128step-actual-training-20261215.yaml`, `actual-status-20261215-rung2.json`.

### Rung 3 — 256 steps (fixed on 2026-12-16 before any result)

The ladder goes on because the 128-step checkpoint is a positive candidate without a
semantic regression.

- Start: the verified 128-step checkpoint (sha256 `5306c37f…94603`) with its optimizer
  state; the loaded state must reproduce the checkpoint's own probe before it trains on.
- 128 more updates on the same 128-sample list: four more whole passes, each a seeded
  reshuffle by the rule the first 128 steps used (`b01_driver.train_schedule`: pass number
  n is drawn with seed 42 + n; steps 1-128 used passes 0-3, rung 3 uses passes 4-7); peak
  learning rate 1e-4, six warmup updates, a new cosine over the 128 updates: the same
  schedule as the first 128 steps, run again from this checkpoint.
- Fixed probe and a verified checkpoint every 32 updates (160, 192, 224, 256); generation
  on the same 16 rows with the cached decoder and the batch's own BASE control for all
  four checkpoints.
- The same three rules decide each checkpoint. The ladder goes to 512 only if a rung-3
  checkpoint is a positive candidate that also loses nothing against the 128-step
  candidate (paired chrF++ against B01@128 not negative in either direction and no new
  semantic error against it).
- Speed only: the grouped expert path may be used for training once a wider real-model
  check (eight rows) again shows bitwise equality; the path does not change the recipe.

### Rung 3 launch (2026-12-15)

- The wider check passed before training: moecheck-v4, the first eight training rows,
  loss and adapter gradients bitwise equal to the pinned forward on every row (largest
  difference 0.0); 17.2 s per micro-sample pinned, 6.8 s grouped.
- Rung 3 trains as the repeat arm of the R38-R6 stage code (`scripts/r38_r5/b01/rung3_queue.sh`,
  `scripts/r38_r6/b01/stage2_worker.py`), batch `r38-r5-b01-rung3-v1`, source `ae717012`,
  27.5 s per update.
- Two mismatches between that code and the real files were found by tracing the first
  lease and by a CPU preflight against the real files (`stage2_worker.arm_rows`,
  `scripts/r38_r6/b01/preflight.py`), before any GPU time was spent: the worker handed the
  driver the whole panel where the driver takes the roles, and the row validation refused
  the seeded repeats of the R5 sample list. The preflight now validates the roles, the
  schedule, the learning-rate schedule against `b01_driver.learning_rate` and the identity
  of the start checkpoint with the driver's own `load_start`, without a GPU.

### Rung 4 and the final candidate (fixed on 2026-12-16, before any rung-3 generation)

Rung 3 is training; no generation of a rung-3 checkpoint exists yet.

- **Incumbent.** B01@128 is the incumbent (the R5 candidate so far). The rung-3
  checkpoints are examined in step order (160, 192, 224, 256). A checkpoint becomes the
  incumbent when it is a positive candidate under the three rules against BASE and loses
  nothing against the current incumbent: paired chrF++ against it not negative in either
  direction, and no row where its semantic class is worse than the incumbent's. The
  incumbent after the last checkpoint examined is the R5 candidate, unless a later rung
  replaces it under the same rule.
- **Gate to 512.** As fixed above: at least one rung-3 checkpoint is a positive candidate
  that loses nothing against B01@128.
- **Rung 4** (only when the gate is open). Start: the verified 256-step checkpoint, the end
  of rung 3, with its optimizer state, reproducing its probe before it trains on. 256 more
  updates on the same 128-sample list: passes 8-15 by the same seeded rule. Peak learning
  rate 1e-4, six warmup updates, one new cosine over the 256 updates. Fixed probe and a
  verified checkpoint every 64 updates (320, 384, 448, 512); generation on the same 16
  rows with the cached decoder and the batch's own BASE control for all four checkpoints.
  The run is two segments of 128 updates so that each fits one lease. The same three rules
  against BASE decide each checkpoint; the incumbent rule decides which one is the R5
  candidate.
- **End of the ladder.** After rung 4 the ladder ends at 512 whatever the result. R38-R6
  then starts from the incumbent, whichever step it is.
- **Correction of the gate (2026-12-15 18:11Z, after the 256-step generation and before any
  other rung-3 generation was evaluated).** The task's rule is that the ladder widens only
  when the development evaluation shows a positive signal and no obvious semantic
  degradation. The gate above was written more loosely ("a rung-3 checkpoint"), which
  would let an intermediate checkpoint open a 512 rung that starts from the 256-step
  checkpoint even when that one has degraded. The gate is therefore read on the rung's
  end: rung 4 runs only if the 256-step checkpoint is itself a positive candidate that
  loses nothing against B01@128. The 256-step checkpoint is not: paired chrF++ is below
  BASE in both directions, one row gains a new major error (the direction of a gratitude
  reversed) and one generation degenerates into a repeated word and hits the length cap.
  The gate is closed. The incumbent rule above is unchanged and decides the R5 candidate
  among 128, 160, 192, 224 and 256.
- **Note on the starting incumbent.** B01@128 is the starting incumbent because it is the
  selection that was fixed and applied at rung 2 (a positive candidate by the three rules;
  the 64-step checkpoint failed rule 3). The incumbent rule was fixed afterwards and is not
  applied backwards. For the record, the pairwise comparison of the two rung-2
  checkpoints (candidate against candidate, `analyze_rung3.pairwise` on the existing
  batches) is my-zh +0.99 and zh-my −0.96 for 128 against 64, with no decisive difference
  in either direction.

## B01 rung 3 — 256 steps (2026-12-16)

Evidence: `docs/research/r38-r5/b01-rung3/` (redacted), `experience/b01-rung3-256step-actual-training-20261216.yaml`,
`actual-status-20261216-rung3.json`; raw text on V100 and `gdrive:MT-Pruning/R38-R5/B01-256step-v1/`.

### How it ran

- Training: batch `r38-r5-b01-rung3-v1`, source `ae717012`, one lease of 65 min 13 s for
  all 128 updates on the grouped expert path (27.5 to 28.4 s per update; rung 2 took 72.8 s
  on the pinned forward). Peak 13,150 MiB reserved. The loaded start reproduced the
  128-step probe exactly (largest absolute difference 0.0).
- Loss per block of 32 updates: 0.744, 0.657, 0.613, 0.600 (the last block of rung 2 was
  0.779). The gradient norm stays at 1.18 to 1.30; the clip at 1.0 is active in 19 to 24
  of 32 updates in every block. The adapter weight norm grows from 3.50 to 3.90.
- Four verified checkpoints (160, 192, 224, 256) in one segment; four generation batches
  of 10.7 to 11.0 min each.
- Fixed probe, 32 rows never trained on (token-weighted NLL against this lease's BASE
  control, which equals the earlier BASE probe): the change against BASE goes from
  −5.98% / −10.95% at 128 steps to −10.84% / −15.05% at 160, −13.26% / −15.96% at 192,
  −13.60% / −15.95% at 224 and −14.14% / −15.84% at 256. The teacher-forced loss on
  held-out rows improves at every checkpoint while free generation degrades (below).

### Generation (cached decoder, 16 rows, the batch's own BASE control)

The BASE text is identical to the rung-2 batch's BASE on all 16 rows (means 13.922 and
28.358). Paired deltas count complete pairs only; "decisive" means the first differing
decision has margins above 0.25 on both arms.

| Checkpoint | my-zh B01 | against BASE: delta, better / worse / same text, decisive / tie-level | zh-my B01 | against BASE | paired against B01@128 (my-zh / zh-my) | Rules |
|---|---|---|---|---|---|---|
| 128 | 16.889 | +2.97, 4 / 0 / 4, 1 / 3 | 29.104 | +0.75, 4 / 2 / 2, 1 / 5 | — | 1, 2, 3 met |
| 160 | 15.368 | +1.45, 4 / 1 / 3, 2 / 3 | 30.246 | +3.45, 4 / 1 / 1, 0 / 7 (6 complete pairs) | −1.52 / +3.73 | 1, 2, 3 met; loses to 128 in my-zh |
| 192 | 15.875 | +1.95, 4 / 1 / 2, 1 / 5 | 26.245 | −2.11, 4 / 4 / 0, 4 / 4 | −1.01 / −2.86 | rule 1 fails |
| 224 | 14.497 | +0.58, 4 / 2 / 1, 3 / 4 | 24.480 | −3.16, 4 / 3 / 0, 5 / 3 (7 complete pairs) | −2.39 / −3.36 | rules 1 and 2 fail |
| 256 | 13.758 | −0.16, 4 / 2 / 1, 3 / 4 | 24.531 | −3.10, 3 / 4 / 0, 5 / 3 (7 complete pairs) | −3.13 / −3.30 | rules 1 and 2 fail |

K128, the original model, on the same 16 rows: 19.539 and 30.437.

### Semantic review (bound in `b01-rung3/derived/semantic-review-s*.json`)

| Arm | my-zh correct / major | zh-my correct / minor / major | new errors against BASE | capped generations |
|---|---|---|---|---|
| BASE | 7 / 1 | 2 / 2 / 4 | — | 0 |
| B01@128 | 7 / 1 | 2 / 2 / 4 | 0 | 0 |
| B01@160 | 7 / 1 | 2 / 2 / 4 | 0 | 2 |
| B01@192 | 7 / 1 | 2 / 2 / 4 | 0 | 0 |
| B01@224 | 6 / 2 | 2 / 2 / 4 | 1 major | 1 |
| B01@256 | 6 / 2 | 2 / 2 / 4 | 1 major | 1 |

- No checkpoint corrects one of the seven semantic errors of BASE. The only class change
  is a new major error from 224 steps on: one my-zh row reverses the sense ("she should be
  grateful" becomes "she should have been thanked").
- From 160 steps on, one zh-my row degenerates: after a garbled city name the word for
  "man" repeats until the length cap (at 160, 224 and 256; at 192 the same row names
  another wrong museum), and at 160 a second row runs to the cap. These are the first
  capped generations of any arm. chrF++ still scores the truncated text, on rows that are
  wrong in every arm.
- The zh-my loss from 192 steps on is concentrated in register, not in meaning: the same
  two correct or persisting-error rows are re-rendered in formal Burmese where the single
  reference is colloquial, and lose 12.9 and 10.3 points on decisive decisions. The
  largest gain is also register: at 160 steps a colloquial to-do-list sentence reaches
  47.7 against 29.0 for BASE, a correct sentence either way.
- Reviewer: the same agent as for rungs 1 and 2, Chinese high and Burmese moderate
  confidence; classes are consistent with the earlier reviews.

### Verdict

- **B01@128 remains the R5 candidate.** 160 steps is a positive candidate by the three
  rules (gains in both directions, no new semantic error, one decisive improvement
  against BASE: a plainer camping sentence, +3.1) but does not displace 128: paired
  against it, my-zh loses 1.52. From 192 steps on, zh-my is below BASE.
  `select_incumbent.py` applies the rule fixed before any rung-3 generation: incumbent 128
  after every checkpoint (`b01-rung3/incumbent.json`).
- **The ladder ends at 256; 512 is not run.** The gate is read on the 256-step
  checkpoint (see the correction above): it is below BASE in both directions and adds a
  major semantic error.
- **Teacher-forced NLL on held-out rows does not select the checkpoint.** It improves
  monotonically to −14% / −16% against BASE while generation peaks at 128 to 160 steps and
  then degrades. Selection needs generation and a semantic review.
- **The gap to K128 is unchanged.** 19.54 against 16.89 and 30.44 against 29.10 for the
  R5 candidate; 15 of 16 rows semantically correct against 9.

### Rung-3 notes on the tooling

- Two analysis bugs cost no GPU time and were fixed after the chain: the stage analysis
  read the stage length from a receipt field that does not exist, and mixed integer and
  text keys in one JSON object. The analysis now runs end to end on one command
  (`rung3_analysis.sh mechanical|bound`).
- The first two R6 stage-A launches were refused by the no-replay guard before any lease
  was taken: the difficulty probe is versioned by the batch version, which the queue did
  not pass. `queue.sh` now passes it.
