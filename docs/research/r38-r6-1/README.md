# R38-R6.1 — Targeted Loop and N-gram Capability Research

Status: IMPLEMENTATION IN PROGRESS (2026-12-16), before any R6.1 GPU batch. B02/B03 and the
R6 F01 queue are not interrupted or duplicated. Parent issue #30; parent research R38-R6.

Objective: test whether direction-aware external memory and evidence-selected recurrent state
correction recover capabilities that ordinary Adapter, curriculum and distillation training
did not. The two lines are independent; either may end with a documented negative result.

## R00 — inherited evidence and frozen start

Read on 2026-12-16: R5 final result (#30/7746815658), R6 B01 result (#30/7751594327), R4
actual Loop training (#30/7708750327), expanded N-gram contrast (#30/7701718843), hard
contrast (#30/7702753140), direction generation (#30/7706029439), and robust state
experiment (#30/7703460032).

The current start is the R5 candidate B01@128 on K64 Fusion Q4MP (`a196d5a4…`), four-layer
rank-8 attention-output Adapter (`5306c37f…`, 131,072 parameters). If the B02/B03 selection
rules adopt a better checkpoint, the R6.1 launch command will name that checkpoint instead.
One start is then frozen for every R6.1 arm in the batch; it never changes mid-batch.

Historical boundaries retained:

- Bare or unconditional Loop is negative overall; the layer23/rank4 trainable configuration
  has no independent quality gain and is not repeated.
- Synthetic recurrent-state gains do not exceed a matched direct control and are not real
  model evidence.
- Historical NGRAM has only a small directional signal. One changed zh-my generation is not
  proof of exact semantic recovery; prompt-wrapper coverage is not source coverage.
- Existing teacher assets contain token ids and incomplete top-k probabilities, not aligned
  hidden states. Teacher state alignment is therefore NOT_MEASURED in L01.

## A01 — knowledge gaps versus computation gaps

`dev_panel.py` binds the existing bound semantic review to development rows. Knowledge-gap
categories include loanwords, terminology, anatomical terms and social roles. The R4 authored
contrast families provide computation hypotheses: time, negation, scope, numerical reasoning,
ordinal relations, subject/object relations and multi-clause composition. A family label is
not a recovery claim. Each diagnosis records what K128, the plain Adapter, memory and Loop
have actually established; unknown mechanisms remain NOT_ESTABLISHED.

No development reference answer is written into training data or memory. Fresh, retention,
native200, FINAL_NEW and issue-13 groups are not read.

## A02 — runtime reuse and equivalence

The implementation reuses the frozen K64 blocks, grouped MoE forward, R5 Adapter checkpoint,
cached decoder, lease and no-replay controller. `kv_generate.py` has a backward-compatible
post-block hook. The historical Memory residual remains after block 3; R5 attention Adapters
remain at their own post-o sites. There are no repeated layer visits and no Loop cache slots
in N01/N02.

`r38-r6-1-moecheck-v3` has proved the changed module's grouped MoE path bitwise against the
pinned forward on eight real-model rows (source d3db2bf9, final B01@128 checkpoint): losses
and gradients match exactly, with 13,264 MiB reserved at peak. The old hash report was not
reused. `r38-r6-1-memory-check-v1` then compared full-prefix and cached decoding on 28 real
configuration/row pairs. It proved `zero_adapter_equals_base = true` and found only accepted
ties outside `source_base`; one `source_base` my-zh row diverged at step 15 with
`kind = NOT_A_TIE` (cached margin 0.2421875, full-prefix 0.4140625). Its status is therefore
`MEMORY_KV_CHECK_FAILED` under the unchanged acceptance rule. N01/N02 did not run. This does
not disqualify the ordinary decoder used by N03's prompt-only hints or the independent L01
mechanism; those paths have separate evidence and identities.

## A03 — development panels and matched controls

Only revealed development assets are reused:

| Panel | Purpose | Actual design |
|---|---|---|
| DEV-K | lexical, terminology, entity knowledge | the fixed 16 R5/R6 generation rows |
| DEV-C | complex semantics and computation | 50 unique R4 authored contrast cases after exact deduplication |
| DEV-R | ordinary translation retention | the other 16 rows of the revealed 32-row probe |

The source span is located by rendered chat offset mapping and checked against direct chat
tokenization. R4 sources are read as literal data assignments without executing old drivers.
Development sources must not overlap ALT110. N02 uses all DEV-K plus 16 DEV-C rows selected
by deterministic direction/family round-robin (32 rows total). Results are reported by
direction, panel and semantic family, never only as a pooled average.

## N01 — unchanged memory transfer (no training)

Frozen asset: R4 M02 NGRAM `12.pt` (`baddfb04…`), seed 20261211, 3,147,776 parameters. The
module and address algorithm are checked by hash. Four arms run on every development row:

```text
N0 = K64_BASE
N1 = RECOVERED_K64
N2 = K64_BASE + EXISTING_NGRAM
N3 = RECOVERED_K64 + EXISTING_NGRAM
```

The analysis reports `NGRAM_GAIN_BASE = N2-N0`, `NGRAM_GAIN_RECOVERED = N3-N1`, and their
interaction separately by direction and family. N01 is transfer diagnosis, not adoption.

## N02 — source-span, direction and confidence gates

On the frozen recovered start and the fixed 32-row screening subset:

| Arm | Mechanism |
|---|---|
| N0 | Recovered start, memory OFF |
| N1 | Historical prompt memory |
| N2 | Source-span memory |
| N3 | Source span + direction gate |
| N4 | Source span + direction gate + confidence gate |

Prompt, source and target are separate causal segments. Target generation never retrieves
through the public wrapper or source suffix. The initial direction policy enables memory only
for zh-my; my-zh remains a separate research control and must be exact OFF for N3/N4.

The confidence features come only from source tokens: collision-safe coverage, longest match,
matched span, support, retrieval confidence and ambiguity. The fit-time HIER index is not
misused as NGRAM evidence: the twelve M02 training rows are recovered by token hash from the
authenticated R5 ALT110 rows, the HIER index must rebuild exactly, and only then is the NGRAM
2/2/3/3 index built. Fixed thresholds: coverage >= 0.20, confidence >= 0.20, longest match >=
3, at least two support>=2 positions, ambiguity <= 0.05. Failure is exact memory OFF.

Mechanical expansion eligibility is not semantic adoption. N1/N2 need non-negative paired
chrF++ in both directions, a positive mean and a decisive improvement without a decisive loss.
N3/N4 additionally require exact my-zh fallback and read the zh-my direction. Semantic review
is required before any larger evaluation or adoption.

## N03 — grapheme and lexical memory diagnosis (CPU first)

The 110 admitted ALT rows are recovered from the authenticated R5 panel and checked against
the contract. NFC normalization uses grapheme clusters with original offset mappings. The R32
IBM1/grow-diag implementation is reused with at most four units per phrase; candidate entries
need support >= 3, dominance >= 0.60 and source-occurrence coverage >= 0.25. Entries carry
source/target candidates, direction, provenance, confidence, ambiguity and embedding identity.

Development references are used only after the table is frozen. Matched-source occurrence is
compared with an unrelated-source control. Any later hint generation requires at least 20
matched candidates in at least 8 rows, occurrence rate >= 0.30, matched-minus-unrelated rate
>= 0.10 and source coverage >= 0.05 in at least one direction. Otherwise N03 ends as
NO_QUALIFIED_LEXICAL_MEMORY without GPU generation. No unapproved POI dictionary is used.
There is no validated Burmese syllable segmenter or trained syllable table, so the syllable
layer is not run. This occurrence diagnostic is not semantic quality evidence.

## L01 — two-window recurrent state diagnosis (no training)

Two windows are fixed from the R38-R2 layer map: [15,16] (historical comparator region, now
length two) and [30,31] (high my-zh prefill drift and routing evidence). Layer23/rank4 is not
repeated. On the 32 screening rows, both BASE and the frozen R5 Adapter measure `h0`, `h1`,
`h2`, one extra visit with the same frozen blocks/Adapter and RoPE positions, target logp and
margin changes, top-8 routing overlap, and actual block visits (81 and 66 total versus 48).

Teacher hidden-state alignment is NOT_MEASURED because no teacher hidden-state cache exists.
Raw states stay on the V100. Eligibility is read on the R5 arm; BASE is the matched control.
A window/direction becomes an L02 research candidate only with relative state delta >= 0.01,
positive mean target-logp delta, at least two margin recoveries, and harms no greater than
recoveries. The normal path is asserted elementwise equal to the existing full-prefix hidden
path. Only an eligible window/direction receives a further probe of at most four rows and 32
tokens per arm, normal versus recurrent, using full-prefix generation rather than an unverified
Loop KV cache. This teacher-forced gate selects a bounded experiment; it is not a quality
result. If no window qualifies, the Loop line stops with its full negative result and no probe.

## L01 actual diagnosis result (done 2026-12-16)

`r38-r6-1-l01-diagnose-v1` is `CHAIN_TERMINAL` after 509.877 s, with 128 diagnosis records,
13,466 MiB reserved and exact normal-path equivalence (all four max logit differences 0.0).
Teacher hidden-state alignment remains `NOT_MEASURED_NO_TEACHER_HIDDEN_STATE_CACHE`.

| Window | Direction | relative state delta | target logp delta | target margin delta | recoveries / harms | L02 gate |
|---|---|---:|---:|---:|---|---|
| W15_16 | my-zh | 0.368960 | +0.007602 | +0.103194 | 5 / 2 | eligible |
| W15_16 | zh-my | 0.376756 | -0.002540 | -0.164852 | 5 / 11 | no |
| W30_31 | my-zh | 0.438606 | +0.014946 | -0.386204 | 0 / 6 | no: zero recoveries and negative margin |
| W30_31 | zh-my | 0.480624 | +0.005940 | -1.028167 | 13 / 16 | no: harms exceed recoveries and margin is negative |

Only W15_16 my-zh received the bounded four-row full-prefix generation probe. The paired
chrF++ deltas are +8.587477, 0.000000, -3.628698 and +1.134749 (mean +1.523382). One row is
unchanged, one changed row has a robust negative decision, and two changed rows are non-robust.
This mixed four-row probe is not semantic adoption evidence. **W15_16 my-zh is an L02 research
candidate; no Loop is adopted and no L02 parameter training has run yet.**

## L02 approved bounded experiment (implementation committed, queued)

Source 4a471499 with worker, binding, zero-LR, checkpoint-width and generation-schema fixes through 3552e0dc implements the approved falsification experiment; it is not an adopted Loop.
Direct training corrects `h1` with `h1-h0` after one W15_16 visit, while recurrent training
corrects `h2` with `h2-h1` after the second visit. Both use the same frozen remainder and the
frozen R5 hooks at `b01_worker.LAYERS` on every visit. The residual is
`0.1 * tanh(up(down(delta)))`, with `up` zero-initialized and rank 4.

Each arm has 32 updates and 64 draws from the 55 admitted my-zh ALT rows (1,061 response
tokens), with response CE, LR 1e-5, four warmup updates and checkpoints 16/32. The last
checkpoint decides. The real-file preflight passes with zero development overlap. The
controller requires terminal L01 and a separate real-model zero-state check; checkpoints use
exclusive fsync writes and fresh-storage/optimizer/RNG/probe verification. Generation is
full-prefix only on all 32 screening rows, comparing R5-normal, direct and recurrent.
Recurrent must beat both direct and R5 mechanically and semantically before any adoption.
Twelve L02 tests plus all existing R6.1/KV tests pass. Train v5 completed both arms with 32
updates each in 651.251 s and verified checkpoints. Generation v5 failed at checkpoint-width
loading and v6 later failed on missing summary fields, so generation-only recovery uses check
v5, train v5 and generate v7 (3552e0dc). No adoption or quality result exists yet.

## L02 actual training and generation result (done 2026-12-16)

**Outcome: no Loop adoption.** Recurrent loses the fixed mechanical gate to both direct and R5,
although it recovers one zh-my semantic class and has 16/16 natural Burmese outputs. The mixed
mechanical and semantic evidence is retained; neither is used to hide the other.

### Training

| Arm | Updates / draws / tokens | trainable parameters | loss first / last | seconds | step-32 checkpoint |
|---|---|---:|---:|---:|---|
| Direct | 32 / 64 / 1,061 | 16,384 | 0.301410 / 1.207992 | 301.390 | `e817134e403d26115f5b8599fb0f6d96b9d33613802948bc489c577490c1f0a4` |
| Recurrent | 32 / 64 / 1,061 | 16,384 | 0.324264 / 1.175271 | 304.411 | `a85531a09d031975b0644159cb6e1f56a7e1fb54818ebc5fc0e61f9f72f581bf` |

Both chains are `CHAIN_TERMINAL`. Fresh storage, optimizer state, CPU/CUDA RNG and probe
reproduction all verify. The increased losses mean training completion is not a quality gain.
Direct reserved 13,162 MiB and recurrent 13,174 MiB at peak.

### Mechanical result

| Comparison | Direction | paired chrF++ delta | decisive wins / losses | improved / worsened / same output |
|---|---|---:|---:|---|
| Recurrent vs direct | my-zh | -2.874940 | 1 / 2 | 5 / 4 / 5 |
| Recurrent vs direct | zh-my | -1.417251 | 0 / 5 | 3 / 8 / 5 |
| Recurrent vs R5 | my-zh | -2.874940 | 1 / 2 | 5 / 4 / 5 |
| Recurrent vs R5 | zh-my | -2.325488 | 0 / 5 | 3 / 9 / 4 |
| Direct vs R5 | my-zh | +0.000000 | 0 / 0 | 0 / 0 / 16 |
| Direct vs R5 | zh-my | -0.908236 | 0 / 0 | 0 / 1 / 15 |

Mechanical eligibility is false in every recurrent comparison. Direct is exactly R5 in my-zh.

### Bound semantic review

All 54 unique outputs were reviewed (42 byte-identical links).

| Arm | Direction | correct / minor / major | natural / awkward / broken |
|---|---|---|---|
| R5 / direct | my-zh | 12 / 2 / 2 | not applicable |
| Recurrent | my-zh | 12 / 2 / 2 | not applicable |
| R5 / direct | zh-my | 10 / 2 / 4 | 14 / 2 / 0 |
| Recurrent | zh-my | 11 / 1 / 4 | 16 / 0 / 0 |

Recurrent recovers the sofa class and produces only natural Burmese outputs, introducing no new
semantic class. That isolated recovery does not outweigh its negative paired deltas and decisive
losses. Other persistent failures include thigh as upper arm, the phallus museum as a female or
relationship museum, burrito as chili, boss as teacher, and number contradictions (18 to 8 and
9 to 6). **No Loop is adopted and L03/L04/X01/X02 do not open.**

Generation v7 used 6,109.231 s and 13,086 MiB reserved. R5, direct and recurrent generated 1,362,
1,365 and 1,392 tokens at 0.684, 0.687 and 0.660 tokens/s respectively, all full-prefix.

### Attempts and evidence

- Train v1 failed on model identity binding; v2 was correctly rejected for reusing a check under
  another source commit; v3 exposed a stale worker signature; v4 failed at update 32 because zero
  LR was treated as an error. Fresh train v5 completed after all fixes, without blind continuation.
- Generation v5 failed at checkpoint-width loading; v6 completed all R5 outputs but omitted
  summary fields. V7 completed after schema fixes. Analysis v8 preserves prompt length and v9
  preserves row records for review (8744d4b4). No failed identity was replayed.
- GitHub: `docs/research/r38-r6-1/l02/` contains training steps, all failed chain receipts, strict
  checkpoints, mechanical results, the bound semantic review and source manifest.
- Google Drive: `MT-Pruning/R38-R6.1/L02-v7/r38-r6-1-l02-v7-raw.tar.gz`
  (2,579,597 bytes, sha256 `e968fe56ab96753fc9fe339749b664a76079f03cba6622d61825d042a71f7191`,
  md5 `221dd789a249ffdba1e4521a755ac31c`, verified). Raw text and hidden states remain on
  V100/Drive only. Experience: `experience/l02-state-delta-20261216.yaml`.

## Queue and conditional work

`queue.sh` waits for a terminal predecessor and runs CPU preflights, reuses the passing
grouped-MoE v3 check without replaying it, then runs the real memory KV check, N01 generation
and analysis, N02 generation and analysis, the conditional N03 hint generation and analysis,
and L01 diagnosis. N03's completed CPU lexical result is also reused. Every new GPU job has a
no-replay identity and its own lease; only a busy GPU/lock is retried. A failed chain stops the
queue. The same frozen start is passed to every job. CPU-only environment variables are scoped
to individual analysis commands and never leak into GPU jobs.

After F01, `r38-r6-1-memory-check-v1` stopped the original queue on the source-base failure
above. N01/N02 remain `NOT_RUN_SOURCE_MEMORY_DECODER_NOT_QUALIFIED`; there is no generation
metric to report for them. The two research lines were then separated rather than allowing
that failure to block everything:

- `loop-diagnosis.service` completed L01 terminally at 14:50:50Z with the unchanged d3db2bf9
  source and frozen start. L01 uses no N-gram decoder; its result and sole W15_16 my-zh L02
  research candidate are above.
- `n03-hint-queue.service` ran off-check v2 (receipt bug) and v3 (aborted invalid source
  identity) before v4 became `CHAIN_TERMINAL` at 16:50:07Z with all 12 off-only reports
  accepted. N03 prompt-hint generation is now running. The off scope is exactly `off_base`,
  `zero_adapter` and `off_recovered`, all accepted under the same tie rule. N03 calls
  `validated_off_check`; N01/N02 still require the full check and cannot reuse this pass.

No source-memory quality result is claimed and no failed identity was replayed. The recovery
source manifest is `/home/cc/mt-ops/r61-recovery-source.json`.

N04 trainable Engram and L02 state-delta Loop require positive N02/N03 or L01 evidence. They
must use zero output initialization, bounded residuals, matched parameter and compute controls,
and real generation. L03 requires a new, verified teacher-state capture and includes the S1
direct-Adapter state-distillation control. L04, X01 and X02 are conditional on earlier gains.
None is launched by the current queue.

## Code and checks before any R6.1 lease

`memory_policy.py`, `memory_runtime.py`, `dev_panel.py`, `memory_worker.py`,
`analyze_memory.py`, `grapheme_memory.py`, `loop_diagnosis.py`, `loop_worker.py`,
`loop_generation.py`, `review_memory.py`, `bind_memory_review.py` and `queue.sh` are in
`scripts/r38_r6_1/`. The 35 torch-free tests cover addressing, gates, panel identity, matched
arms, paired analysis, lexical offsets, semantic binding, window selection and eligibility.
Eight torch tests cover the cached/full-prefix memory path and the 48-block diagnosis and
conditional-generation paths; they run on the V100 CPU because the Windows host has no torch.
No R6.1 quality-generation result is claimed here; MoE v3 is an engineering equivalence check.

## Result reporting

After every actual batch: redacted evidence, an experience record, the result YAML, a Drive
archive and an Issue #30 comment. Raw bilingual text, token ids, hidden states and hypotheses
remain on the V100 and Google Drive. GitHub receives hashes, metrics and English descriptions.
The output label is `MT_PRUNING_R38_R6_1_ACTUAL_LOOP_NGRAM_RESULT`.

## Actual N03 occurrence result (2026-12-16, before any N03 generation)

The raw ALT binding passed all 110 SNT identities and contract hashes (including the 56
`LOCAL_K128_ALT_DISTILLATION` rows). The table has 12 entries: 4 my-zh and 8 zh-my. my-zh does
not qualify (one candidate in 40 rows, occurrence 0). zh-my has 32 candidates in 20 of 42 rows,
target occurrence rate 0.5625 against 0.34375 for the unrelated control (advantage 0.21875)
and source coverage 0.0568. It passes the fixed gate for a bounded source-hint generation
comparison. The real prompt check passes: my-zh has 16/16 exact fallbacks; zh-my has hints in
9 of the 16 screening rows (12 hint entries, at most 205 prompt tokens). Occurrence is not
semantic quality; no hint generation has run yet. Issue #30 comment `7758865917` records this
batch and its verified Drive archive.

## N03 actual source-hint result (done 2026-12-16)

**Outcome: no adoption and no N04.** The off-only decoder check is terminal, but the
ALT-derived prompt hints do not improve the recovered model. N01/N02 remain separately blocked
by the source-memory qualification failure.

| Direction | chrF++ N0 without hints | chrF++ N1 with hints | paired delta | improved / worsened / same output | decisive wins / losses |
|---|---:|---:|---:|---|---|
| my-zh | 31.278705 | 31.278705 | +0.000000 | 0 / 0 / 16 | 0 / 0 |
| zh-my | 43.512052 | 41.722437 | -1.789616 | 3 / 6 / 7 | 0 / 2 |

Mechanical expansion eligibility is false. The 16 my-zh outputs are byte-identical. In zh-my,
there are two robust losses and only three improved rows against six worsened rows.

The authored review of all 41 unique outputs (23 byte-identical links) gives:

| Arm | Direction | correct / minor / major | natural / awkward / broken | new worse classes |
|---|---|---|---|---|
| N0 without hints | my-zh | 13 / 1 / 2 | not applicable | 0 |
| N1 with hints | my-zh | 13 / 1 / 2 | not applicable | 0 |
| N0 without hints | zh-my | 11 / 1 / 4 | 15 / 1 / 0 | 0 |
| N1 with hints | zh-my | 10 / 2 / 4 | 13 / 2 / 1 | 1 |

The review recovers no error and introduces one worse zh-my class. Actual failures include a
sofa-loanword corruption, thigh as upper arm, the phallus museum as a female-body museum,
burrito as chili, boss as teacher, and number contradictions (18 to 8 and 9 to 6). These are
not semantic recovery and do not justify trainable Engram expansion. Occurrence eligibility was
only a generation gate, not a capability result.

Resources: off-check 633.355 s; generation 980.222 s, 13,120 MiB reserved, 1,380 no-hint and
1,375 hint-generated tokens, both about 2.877 tokens/s. Derived v1 overwrote row records with a
count; derived v2 preserves them with exactly the same mechanical scores (ea40f042). The
authored judgments are bound to `semantic-review.json`.

Raw evidence is in Google Drive `MT-Pruning/R38-R6.1/N03-hints-v1/r38-r6-1-n03-hints-v1-raw.tar.gz`
(776,602 bytes, sha256 `4fd13c5ccda2b694c11da0f8e55f8f2626934ba49b3f5c113edc8c57e4f36837`,
md5 `0e4ec526bd87ecda2708610a7c85c076`, verified against the Drive copy). Redacted reports,
decisions, actual results, semantic review and the failed off-check attempts are in this research
directory. Experience: `experience/n03-source-hints-20261216.yaml`.

## Attempts

| Batch or step | What happened | Resolution |
|---|---|---|
| `r38-r6-1-memory-check-v1` | The 28-row real check proved exact zero-adapter equality and accepted every prompt configuration, but `source_base` had a step-15 `NOT_A_TIE` divergence (cached margin 0.2421875, full-prefix 0.4140625). It wrote `MEMORY_KV_CHECK_FAILED` and stopped the original queue before N01/N02/N03/L01 | Do not relax the tie rule or replay v1. Keep N01/N02 blocked with no quality metric. Run L01 independently and use a separately identified off-only check for N03's no-residual prompt hints (e0b7b6a2) |
| `r38-r6-1-memory-off-check-v2` | All 12 off-only measurements passed, but the new branch still compared against the full-scope success string and raised `memory cached decoder is not qualified` | Report `MEMORY_OFF_KV_CHECK_PASS` but `CHAIN_FAILED_NO_REPLAY`; N03 generation did not start | Use the measured boolean for the terminal condition and test both scopes (6297b975). Run a new off-check identity; do not replay v2 |
| `r38-r6-1-memory-off-check-v3` | The launch accidentally concatenated the 6297b975 and e0b7b6a2 commit strings, producing an invalid source identity | The controller and worker were stopped and reconciled as `OPERATOR_ABORT_INVALID_SOURCE_COMMIT`; no result is used and the identity is never replayed | Off-check v4 uses the exact commit `6297b975af8f84a6e835ba45725b6cdb9da3e3a5`. The stale holder was later cleared only through the wrapper's logged `stale_lease_recovered` path |
| `r38-r6-1-moecheck-v1` | The first wrapper changed the batch only in its controller. The original worker then tried to create the old `r38-r5-b01-moecheck-v4` directory and failed before writing a new result | `CHAIN_FAILED_NO_REPLAY`; the wrapper now launches itself as the worker, and the new identity is `r38-r6-1-moecheck-v3` |
| `r38-r6-1-moecheck-v2` | The wrapper launched itself correctly, but the check used the default R5 v6 source, which has no verified 128-step reload record | Failed at checkpoint identity before any comparison. The check now explicitly uses the final `r38-r5-b01-train-v8` checkpoint at 128 and runs as v3 |
| N03 preparation, first tokenizer path | The R5 scoring tokenizer does not expose `apply_chat_template`; the first preparation stopped before alignment | Separated fast-id decoding from transformers rendering (9bf083a7) |
| N03 preparation, token-id text recovery | Some historical response token rows are truncated, so their decoded text cannot match the complete contract reference | Removed that recovery path. The raw ALT parallel file is bound by its receipt hash and each SNT id/direction/source/reference hash (e6d17464, 20c3d81f) |

## Z01 convergence and retained model

R6.1 closes with **frozen B01@128 retained**. N01/N02 are not run because of the real
source-memory divergence. N03 source hints fail mechanical and semantic gates, so N04 is not
justified. L02 trains direct and recurrent state-delta adapters but recurrent loses the
mechanical gate to both controls, so L03/L04/X01/X02 are not justified. L03 also lacks a
verified teacher hidden-state cache.

The final results are `n03/semantic-review.json` and `l02/derived/semantic-review.json`, with
verified raw archives and Issue #30 comments `7779848309` and `7785165600`. No failed identity
was replayed and no failed adapter was blindly continued. Future Loop work must first explain
the increased L02 loss and decisive losses rather than extending these weights.
