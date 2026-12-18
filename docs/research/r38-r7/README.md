# R38-R7 — Capability-Oriented Expert Recovery

```yaml
OUTPUT_LABEL: MT_PRUNING_R38_R7_CAPABILITY_ORIENTED_EXPERT_RECOVERY
PARENT_ISSUE: 30
PREDECESSOR: R38-R6.1
TARGET: Hy-MT3-30B-A3B, at most 64 physical experts, V100 16 GB
PRIMARY_OBJECTIVE: CHINESE_MYANMAR_TRANSLATION_QUALITY
STATUS: IN_PROGRESS
```

Research record of R38-R7. Every number here was measured on the real models; nothing is a
design estimate. Raw text, token ids and model states stay on the V100 and Google Drive;
this tree holds code identities, hashes, metrics and English descriptions.

## 1. Starting points and references

Two parallel student starts; neither is assumed to be the better one.

| id | model | identity |
|---|---|---|
| S0 | K64 Fusion Q4MP, 48 blocks, top-8 of 64 experts | GGUF sha256 `a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170`, 11,294,002,976 bytes |
| S1 | S0 + B01@128 four-layer rank-8 attention-output Adapter (131,072 parameters, layers 3/8/15/31) | checkpoint sha256 `5306c37f4dec84275e6d0a351d38747f3dcba15bc2b17396ad1369e9b7394603` |
| T0 | Original K128, frozen teacher and quality reference | GGUF sha256 `5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619`, 18,236,702,240 bytes |
| T1 | Existing K96 (swap8), intermediate-capacity diagnostic reference | `r28-candidates/swap8-96-q4_k_m.gguf`, sha256 `adfbede85ca07d13646a5abd835c8974e73a12e23ad07287bec3d3bcc053290d`, 13,933,995,680 bytes |

B01@128 is no longer the only admissible start. The F01 independent research evaluation
(`docs/research/r38-r6/f01`) showed that its development advantage did not carry to fresh
rows: fresh chrF++ K128 26.2224 / 38.9554, K64 25.4796 / 35.5205, B01@128 24.5963 / 37.2728
(my-zh / zh-my); all-96 semantic accuracy 84 / 70 / 68 rows correct. Every later R7 candidate
keeps a real comparison with un-tuned K64.

F01 rows, outputs and judgments are history only. No F01 sample, answer or feedback enters
training, memory construction or candidate selection.

## 2. Task DAG

```text
R00  Historical Evidence Reconciliation                      done
 |
 +--> A01  Specialized Dataset Factory      -+               built (v1, 600 rows)
 |     |                                     |
 |     +--> A03  New Development Panels     -+               built (v1)
 |                                           |
 +--> A02  Memory and Teacher Runtime Recovery               closed: not repairable
 |                                           |
 +--> B01  Expert Function and Capacity Diagnosis           map v1 measured; same-state readings done: E1, B4 and (zh-my) E2 proposed
 |                                           |
A01 + A03 + B01                             |
 |                                          |
 +--> B02  Expert-level FFN Adaptation      |               closed negative at screen: F2, F3 and F4 all fail; strategy closed (rule 5)
 |     +--> B03  Fixed-capacity Expert Substitution      |     closed negative at screen: E1 (v2) and E2 (v3) both fail in zh-my
 |     +--> B04  Router Calibration                       |     closed negative at screen (B4, v2)
 |
A02 + A03                                   |
 +--> N01  Existing N-gram Transfer         |               closed negative (full-prefix path)
 |     +--> N02  Directional Source-aware Memory            closed negative (full-prefix path)
 |
A01 + A03 + N01 + N02                       |
 +--> N03  Semantic Memory and Trainable Engram            not started: its precondition is not met
 |
A02 + A03 + B01                             |
 +--> L01  Baseline-preserving Residual Loop          |     closed for this round: no arm moves the output measurably; L4@32 met the screen criterion as a copy of its control and was not advanced
       +--> L02  Teacher-guided State Distillation
       +--> L03  Adaptive Computation Controller

B02/B03/B04 + N03 + L03 --> X01 Qualified Component Ablation
                          --> X02 Conditional Joint Training and Compression
                          --> Q01 Independent Research Evaluation
                          --> Q02 Native Runtime and Resource Qualification
                          --> Z01 Research Convergence
```

The B, N and L lines run independently. A line may end `COMPLETE_NEGATIVE` without blocking the
others. X01 combines only components that each passed the adoption rule of section 5 on their own.

## 3. Paths that are not repeated

Sufficient negative evidence exists for: longer ALT110 attention-adapter training, uniform
sampling and curriculum schedules on the same rows, distillation from incomplete teacher
probabilities, the existing margin and DPO recipes, the R37.1 donor-withdrawal configuration,
the fixed single-layer rank-4/layer-23 loop, the R6.1 h2-based recurrent correction,
unconditional N-gram/HIER strength sweeps, the twelve ALT-derived lexical hints, and expert
replacement by activation correlation alone. Their controls and parameters are reused as
history (`r00/history-index.yaml`); a new experiment must carry a different falsifiable
hypothesis.

## 4. Runtime note: the cached decoder and full-prefix are different fp16 realizations

A02 localized the R6.1 `source_base NOT_A_TIE` failure (`a02/`). On real rows, the first
difference between the cached decode step and the full-prefix pass is in the **first linear
projection of block 0** for every configuration, memory on or off: computed alone, the same
input row through the same fp16 weight reproduces the cached value bitwise and differs from the
batched value in 10–16 of 2048 elements by one ULP. A full-prefix pass also changes its own
prompt rows from the first MoE block onward as the batch grows. Memory addresses agree exactly
(82 rows, 1,425 continuation tokens, zero mismatches in both modes). Disabling fp16
reduced-precision reductions or ordering expert accumulation changes nothing (maximum logit
difference stays 0.2–1.1). The cached decoder therefore stays a validated research runtime only
under the existing rule (divergence at top-2 ties of at most 0.25 in both paths), and the
memory arms are not granted that qualification by a wider tolerance. Every product of the model
also depends on the number of rows in its call (`a02/exact-check-v2.json`, blocks 1/3/15/31/47,
2 to 256 rows against one row): with the default flags q differs from the one-row result in up
to 1,919 elements, o by up to 3.9e-03 and the routed experts by up to 2.0e-03; without fp16
reduced-precision reductions q becomes invariant for two or more rows but every product still
differs from the one-row result and the routed experts stay shape dependent.

**Decision.** A padded decode step does not close the gap: in 24 comparisons on the same rows
no comparison is exact and the logit difference stays 0.27–1.05; with padding the ordinary
`off_base` configuration itself diverges. The tie rule was not widened, no padded runtime was
adopted, and the original cached KV path is **not qualified for any memory arm**. N01/N02 run on
a separate full-prefix research path where every arm, controls included, is produced by one
arithmetic realization (`scripts/r38_r7/n01/full_prefix_worker.py`); a cached-decoder output is
never paired with a full-prefix output. The cached decoder remains the research runtime for the
non-memory arms under its existing rule. Measured figures, the failed attempts and the lessons:
`experience/a02-cached-full-prefix-rounding-20261217.yaml`.

**The same check on the R7 panels (2026-12-17).** On four rows of the new A03 panels the
check ended `KV_CACHE_DIVERGENCE_DO_NOT_USE` (`a03/kvcheck-v2.json`, batch
`r38-r7-a03-kvcheck-v2`): for un-tuned K64 (S0) the cached decoder and the full-prefix path
choose different tokens at step 35 of a my-zh row where the full-prefix margin is 0.6875 (cached
0.234375). That is not a tie. S0 is token-identical on 3 of 4 rows, S1 on 4 of 4. The tie rule
was not widened. **The cached decoder is therefore not admitted for any torch-side output of
R7, with or without memory.** S0, S1, F0, F2, F3, F4, L0 and L1 are generated with the
full-prefix path, one arm and at most one row set per lease (about 0.66 tokens per second,
about 72 minutes for SCREEN-64). The native baselines T0 and T1 are not affected. The chain of
that batch ended `CHAIN_FAILED_NO_REPLAY` only because its receipt file was not written; the
measurement stands (`experience/queue-chain-failures-20261217.yaml`).

## 5. Evaluation rules frozen on 2026-12-17, before any R7 quality measurement

**Panels (A03).** 192 development rows, 96 per direction, built only from evaluation-only
OmniL2L candidates that no earlier batch trained, probed or selected on: DEV_KNOWLEDGE 64,
DEV_COMPUTATION 64, DEV_LONG_CONTEXT 32, DEV_RETENTION 32. A row whose reference is judged
questionable or wrong is not admitted. Groups are distinct inside a panel, and no panel row
shares a semantic family or near-duplicate group with any R7 training row. SCREEN-64 is the
first eight rows of each panel and direction in `source_sha256` order.

**Baselines.** T0 (native) and T1 (native) are generated once on all 192 rows. S0 and S1 are
generated with the full-prefix path, first on SCREEN-64; their remaining rows are generated
only when a comparison needs them. A candidate is compared with baselines produced by the same
runtime as the candidate; native and torch runtimes are never mixed in one paired comparison
of speed, and a cached-decoder output is never paired with a full-prefix output.

**Measures per arm and direction.** Paired chrF++ against the reference; an authored semantic
class per row (`correct`, `minor`, `major`; `major` means wrong meaning, a changed key fact
such as a number, negation, entity or role, an omitted main clause, or unintelligible output);
severe error rate (`major` share); recovered and new errors by class transition against the
control; Burmese naturalness for zh-my (`natural`, `awkward`, `broken`); repetition,
truncation and cap rates; and 1,000-resample bootstrap intervals over semantic families for
the paired chrF++ delta and the class transitions. No single chrF++ or NLL value substitutes
for the semantic classes.

**Adoption rule R7-GATE-v1, candidate against its matched control** (same start, data,
schedule and runtime):

1. Screen on SCREEN-64: paired chrF++ not negative in either direction and at most one new
   `major` class. Otherwise the candidate is closed as negative at screen.
2. Full panel, all of: paired chrF++ delta ≥ 0 in both directions; `correct` share not below
   the control in either direction; zero new `major` classes and at least one net recovery
   (`recovered` minus `new`, both non-major and major classes counted); no direction with more
   capped or truncated outputs.
3. A candidate that fails any item is recorded `COMPLETE_NEGATIVE` with its numbers.
4. The gap to T0 (chrF++ and `correct` share, both directions) is reported for every candidate
   whether or not it is adopted; the goal is recovery towards K128, not a win over B01@128.
5. Two consecutive screen failures of one training strategy close that strategy (D02). The
   best checkpoint is never overwritten by a later one.
6. N01/N02 keep the R6.1 rule they were registered under (`scripts/r38_r6_1/analyze_memory.py`).

No threshold is changed after a result is seen. A change requires a new dated rule version and
applies only to experiments registered after it.

**Same-state expert reading (B01, frozen on 2026-12-18 before batch
`r38-r7-b01-same-state-v1` ran).** On the state X that K64 presents to its MoE at layers 3, 8, 15
and 31, with the retained slots mapped to their K128 ids by the build mask: the teacher target T
is the K128 router and the K128 experts applied to X (the same-student-state counterfactual);
the teacher's own trajectory is not recorded. Rows are sorted by token-record hash inside each
direction and alternate between a fit and a validation split. The error of a reconstruction R is
the mean of `|T - R| / |T|` over the positions of one split and direction.

1. Reported, per layer, split and direction: the deleted share of the teacher routing weight on
   X; the overlap between the student selection and the teacher selection in K128 ids; the
   error of the K64 layer (student routing, K64 experts); the same under the teacher routing
   restricted to retained ids with K128 expert functions; and the restoration gain of every
   deleted expert, the error fall when it is added to the retained ids under the teacher routing.
2. A replacement candidate (B03) is a swap of one K64 slot for one deleted K128 expert,
   simulated with the router row and the expert function the swapped model would hold. Swaps
   are ranked on the fit split; at most one swap per layer and two per model are proposed, and
   only if the validation error falls by at least 2 percent of the K64 error in each direction
   and rises in neither. One whole-model candidate may be built from validated swaps; its real
   test is paired native generation on SCREEN-64 against the native K64, under R7-GATE-v1.
3. A router calibration (B04) is a shift of one routing bias by +0.02 or -0.02, chosen greedily
   on the fit split in at most four steps per layer; it is proposed only if the validation error
   falls by at least 1 percent in each direction and rises in neither. Its real test is the same
   paired native generation.
4. The same-state error is a local proxy, not translation quality (R33 C01: a fit gain did not
   replicate). No candidate is adopted on it; a candidate that fails the paired screen is closed.

**Direction-specific swap reading (B01, registered on 2026-12-18 after the result of the frozen
reading above was seen and before any swap was evaluated for it).** The frozen rule needs a gain
in both directions and so cannot propose a swap whose benefit is specific to one direction; the
reading of `r38-r7-b01-same-state-v1` holds, in layer 31, deleted experts whose restoration is
specific to zh-my. A second reading of the same capture (`b01/same_state_direction.py`) searches,
for the target direction zh-my, every swap of one K64 slot for one deleted K128 expert, simulated
as in rule 2 and ranked by its fit gain in zh-my. A layer proposes the best-ranked swap whose
validation error falls by at least 5 percent in zh-my while the error of my-zh rises by at most
1 percent of its own value (where it is zero it may not rise); at most one swap per layer and
two per model form one candidate, E2. The thresholds were fixed after the restoration gains of
the first reading were seen and before any swap was evaluated for this rule. The test of E2 is
the paired native generation of rule 2 on SCREEN-64 against the native K64 under R7-GATE-v1,
unchanged; a failure closes E2.

**Training record.** Every training arm reports its actual trainable parameters, optimizer
updates, supervised tokens per direction, and for routed-expert adapters the tokens and
gradient norms each selected expert actually received.

## 6. Progress

| date | node | state |
|---|---|---|
| 2026-12-17 | R00 | `r00/history-index.yaml`: 71 indexed experiments, 15 reusable assets, 10 open hypotheses |
| 2026-12-17 | A02 | closed: cached and full-prefix are different fp16 realizations; no memory arm qualified on the cached KV path; N01/N02 moved to the full-prefix research path (`a02/`, `experience/a02-cached-full-prefix-rounding-20261217.yaml`) |
| 2026-12-17 | N01/N02 | closed negative on the full-prefix research path (batches `r38-r7-n01n02-fullprefix-a/b/c-v3`, the 32 R6.1 screening rows, seven arms, 206.5 lease minutes): the existing N-gram memory gains paired chrF++ on un-tuned K64 (my-zh +3.8587, zh-my +0.7741) but not on K64 with B01@128 (my-zh +1.0367, zh-my −0.7755; interaction −2.82 / −1.55); every memory-against-control difference is tie-level; the source-span memory and the direction gate lose 1.1026 on zh-my and the confidence gate never fires; semantic review (73 marks): no recovery without a new error; `research_candidate: false` for every arm, nothing adopted (`n01n02/`, `experience/n01-n02-full-prefix-20261217.yaml`) |
| 2026-12-17 | B01 | Expert Capability Map v1 measured on the 256 planned training rows (`b01/capability-map-v1.md`, profile `r38-r7-b02-profile-v3`): the heavy experts of the selected layers are flat across capability pools (spread at most 1.5 points); direction structure appears only at layer 31 (zh-my 2.2 to 3.0 times my-zh); F4 adapts experts 40/31, 19/63, 48/10 and 24/17 |
| 2026-12-17 | A03 | kvcheck on the new panels: `KV_CACHE_DIVERGENCE_DO_NOT_USE` (`a03/kvcheck-v2.json`); the cached decoder is not admitted for any R7 torch output and every torch-side arm moves to the full-prefix path, one arm and one row set per lease |
| 2026-12-17 | failures | technical failures, none replayed (`experience/queue-chain-failures-20261217.yaml`): `b02-profile-v1` (arguments forwarded without the phase), `b02-profile-v2` (import path under isolated mode), `a03-kvcheck-v1` (missing parent directory), `a03-kvcheck-v2` (receipt not written), `b02-check-v1` (CUDA out of memory in the cached-decoder validation, which is no longer run); a regression test covers each cause |
| 2026-12-17 | A03 | 384 OmniL2L evaluation-only candidates labelled (349 adequate, 33 questionable, 2 wrong references); panels v1 built, sha256 `9fe3ca0e0f3f4ea874bd3058023f9597d157ab1ba8cbba7788a56352f8a0091a`: 192 rows, SCREEN-64, 192 distinct families; no candidate is a near-duplicate of an ALT train sentence; a cache-wide scan found no earlier use (`a03/`) |
| 2026-12-17 | A01 | dataset v1 built, train sha256 `50144c07c7bb0253f6e624a2c913c45fab4634b7a3824afbcab846a67cf4c878`: 600 rows (300 ALT pairs, six pools of 50), 300 rows per direction, supervised tokens my-zh 8,837 / zh-my 76,785, 224 articles; 3,355 earlier ALT sentences and 33 near-duplicates of evaluation or earlier training rows excluded (`a01/manifest-v1.json`) |
| 2026-12-17 | L01 | registered (`scripts/r38_r7/l01/`): the h1-preserving gated residual loop `h_out = h1 + Gate(h1) * Bound(Adapter(Norm(h2 - h1)))` after one extra visit of blocks 15 and 16 (W15_16), my-zh only, with the controls of the specification: L0 the base, L1 the bare loop (`h2`), L3 the matched direct adapter (the same modules reading `Norm(h1 - h0)`, no second visit) and L4 the residual loop; rank 8 and a gate of rank 8, 67,584 parameters; the residual bound is one quarter of the RMS of h1 measured on the planned training rows; zero output keeps the base and is checked bitwise. L3 and L4 are trained separately on the same 128 my-zh rows of the B02 plan (64 updates of two rows) with a fixed fit probe, the size of the added residual and the parameter change at every checkpoint; full-prefix generation of L0, L1, L3@32, L3@64, L4@32 and L4@64 on the 32 my-zh screen rows. The first registration (one arm of 165,888 parameters against the base, without the direct control, the bare loop or the probe) was replaced on 2026-12-18 before anything of L01 ran |
| 2026-12-17 | Drive | `gdrive:MT-Pruning/R38-R7/A01-A03-A02-v1/r38-r7-a01-a03-a02-v1-raw.tar.gz` (768,335 bytes; sha256 `0d92571e2a7acde0bdf32a4d9156e9af38848e1990a3b25fc29a5da8fe3e2449`; md5 `23ab4c8e17aa359d2fd58d6f3ad1d92e` verified): the A02 batches, the panels with text and ids, the training dataset, the labels and annotations |
| 2026-12-17 | Drive | `gdrive:MT-Pruning/R38-R7/N01-N02-fullprefix-v3/r38-r7-n01n02-fullprefix-v3-raw.tar.gz` (2,131,038 bytes; sha256 `13d43b743da7cbd02566f01eeda927320c914d5241a15da67fa5c01767e66f03`; md5 `0752935efbc632442f306fde29a0465f` verified): the three generation batches with texts and token ids, the derived result and the chain receipts |
| 2026-12-17 | B02 | registered (`scripts/r38_r7/b02/`): F2 attention adapter control, F3 shared-expert residual, F4 residual on two routed experts per selected block; each 131,072 parameters, same 256 A01 rows, same order, AdamW 1e-4, 64 updates, checkpoints 32/64; controls F0 (zero adapter on the B02 runtime) and S0. Profile v3 complete. Check v1 failed (out of memory in a validation that is no longer run); the check was reworked at `e012174a` and passed as check v2 and, by a queue script that took the next free version, again as check v3 |
| 2026-12-17 | B02 | training complete for all three arms (`experience/b02-training-20261217.yaml`): F2, F3 and F4 each 64 updates over the same 256 rows (131,072 parameters; supervised tokens my-zh 3,864 / zh-my 34,118), checkpoints at 32 and 64 each verified by a fresh reload; lease minutes 32.7, 32.5 and 31.9; peak 12,685 MiB. Training losses do not move in 64 updates (mean of the last eight against the first eight: F2 2.0009 against 2.0493, F3 1.8194 against 1.8925, F4 1.9206 against 1.8948); F4 receives gradient norms about ten times smaller than the other arms. Not a quality result |
| 2026-12-17 | Drive | `gdrive:MT-Pruning/R38-R7/B02-train-v1/r38-r7-b02-train-v1-raw.tar.gz` (8,816,469 bytes; sha256 `f7671445a5200dd707c9dcd76092bbc835be2a03db8eb6cce75e991f63292749`; md5 `920a9c1720ee9863518f85db5f284b31` verified): the training batches with their checkpoints, profile v3, checks v2 and v3 |
| 2026-12-18 | A03 | S0 on SCREEN-64 (`r38-r7-a03-torch-s0-screen-v3`, 111 lease minutes) and native T0 on all 192 rows (`r38-r7-a03-native-t0-v3`, 110 lease minutes) are generated. Authored classes on the screening rows (`a03/review/`): S0 my-zh 25 correct / 4 minor / 3 major, zh-my 21 / 10 / 1; T0 my-zh 32 / 0 / 0, zh-my 26 / 6 / 0. Paired chrF++ S0 minus T0 from the batch records: my-zh +1.2353 (family bootstrap −3.06 to +6.41), zh-my −2.2187 (−4.67 to +0.20). The bound baseline analysis waits for S1 |
| 2026-12-18 | B02 | full-prefix generation of F0, F2@64, F3@64 and F4@64 on SCREEN-64 running (one arm per lease, about 117 minutes each); the mechanical screen follows |
| 2026-12-18 | A03 | native T1 (the existing K96 swap8) on all 192 rows (`r38-r7-a03-native-t1-v3`, 125 seconds under the lease with every expert layer on the GPU). T0 ran under the pinned teacher profile with 40 expert layers on the CPU because its 18.2 GB file does not fit the card, so its 6,579 seconds are not a speed measurement of K128; both batches hold the same protocol hash and the same request hash for every row. Authored classes on the screening rows (`a03/review/screen-t1-marks.txt`): my-zh 29 correct / 3 minor / 0 major, zh-my 20 / 12 / 0; twelve outputs are the text of T0 and keep its mark |
| 2026-12-18 | A03 | the analysis step of the base stage stopped before any result existed (`experience/a03-analysis-argument-order-20261218.yaml`): `analyze_baselines.py` at `455f9627` called the worker's batch-name helper with its arguments in the wrong order, and no test had read a torch batch through the analysis. A CPU step after every generation batch had ended; no batch identity was touched and no GPU time lost. Corrected at `06436af5` (a panel and direction without rows no longer divides by zero; the whole analysis runs on toy batches of the four arms in a test); the queue had moved on to the B02 redo |
| 2026-12-18 | A03 | **bound baselines on SCREEN-64** (`a03/baselines-v3-20261218.json`, analysis and bound review at `06436af5`; `a03/review/`, `experience/a03-baselines-20261218.yaml`). S1 (K64 with the R5 attention adapter B01@128) generated on 64 rows (`r38-r7-a03-torch-s1-screen-v3`, 108.5 lease minutes). Classes correct / minor / major: my-zh S0 25 / 4 / 3, S1 25 / 4 / 3, T0 32 / 0 / 0, T1 29 / 3 / 0; zh-my S0 21 / 10 / 1, S1 18 / 10 / 4, T0 26 / 6 / 0, T1 20 / 12 / 0. Paired chrF++: S1 minus S0 +0.0197 (my-zh) and -0.2167 (zh-my), tie-level; S0 minus T0 +1.2353 and -2.2187; S1 minus T0 +1.2550 and -2.4354. **B01@128 shows no advantage over the un-tuned K64 on these rows:** in my-zh the classes are the same on all 32 rows; in zh-my no row improves and five have a worse class (three new errors, three new major errors, none recovered). The adoption of R5 was decided on the R5 rows and is not re-decided here; every R7 candidate keeps its comparison with both. In my-zh chrF++ and the classes disagree in sign between K64 and both larger models, so chrF++ is not read alone on these rows. Nothing is adopted |
| 2026-12-18 | Drive | `gdrive:MT-Pruning/R38-R7/A03-base-stage-v3/r38-r7-base-stage-v3-raw.tar.gz` (10,881,825 bytes; sha256 `228713319223d89dbe8c2eb622a9bd4ca2630019e099a3675cff483bd9c8a830`; md5 `18e0150f316341e8def4d71badab307e` verified): the native T0 and T1 batches with texts and ids, the torch S0 and S1 screen batches, the decoder check, the derived baseline result with its bound review, and the mark database of the V100 |
| 2026-12-18 | B02 | check v4 passed at `0ca4d7b1` (`r38-r7-b02-check-v4`): the corrected composite path equals the plain path on every position of the four check rows, a zero adapter leaves every arm unchanged, and F0 generates on the composite path the same eight token ids as the plain path on the check row; F3 and F4 are trained from scratch as training v2 behind it |
| 2026-12-18 | B02 | training v2 of F3 and F4 from scratch on the corrected path (`experience/b02-redo-training-20261218.yaml`): 64 updates each over the same 256 rows (131,072 parameters; supervised tokens my-zh 3,864 / zh-my 34,118); the first batch loss of both arms is 2.3018, the loss of the plain-path control, where the first registration started at 2.1125 under the defective forward; first against last eight batches F3 2.0483 to 1.9451 and F4 2.0475 to 2.1098; mean gradient norm 0.785 against 0.098; checkpoints F3 d82eb1e89ecb / e949b3e53442 and F4 1da3d0b7f6a0 / bf39598b3fca (steps 32 / 64); lease minutes 31.3 and 31.0, peak 12,685 MiB. Not a quality result |
| 2026-12-18 | B02 | the analysis step at the end of the redo stage stopped on its deployed code before any result existed (`experience/b02-analysis-arm-parser-20261218.yaml`): the analysis handed the baseline S0 to the arm parser, which refuses it. Found and corrected at `71cca238` with end-to-end tests of the B02 and L01 analyses before the step ran; no batch identity was touched and no GPU time was lost, and the result was produced by hand from the terminal batches. Every analysis still queued (L01, same-state, B03) now has an end-to-end test on toy batches |
| 2026-12-18 | B02 | **F3@64 and F4@64 fail the R7-GATE-v1 screen step against F0 on SCREEN-64** (`b02/screen-20261218.json`, analysis and bound review at `71cca238`; 148 distinct outputs marked). F0 reproduces the 64 outputs of S0 token for token. F3@64, the shared-expert residual: paired chrF++ my-zh -1.0613 (7 improved, 9 worsened, 16 same; family bootstrap 95 percent -2.88 to +0.28), zh-my -1.4564 (9, 17, 6; -2.96 to -0.12); classes my-zh 25 / 4 / 3 as the control, zh-my 18 / 10 / 4 against 21 / 10 / 1; three new errors, all three major, none recovered (one phrase repeats until the length cap and the clause about the word processor is lost, a white hoodie becomes a yellow garment, sweaters become footwear). F4@64, the routed-expert residual: my-zh -0.2063 (4, 2, 26), zh-my -0.5278 (3, 7, 22); classes zh-my 19 / 11 / 2; two new minor errors and one new major error, none recovered. Gap to the native K128 in zh-my: F3 -3.6752 and F4 -2.7465 against -2.2187 for the control. With two consecutive screen failures of expert-level adapter training the strategy is closed under rule 5; no arm is trained longer or continued (`experience/b02-f3-shared-expert-screen-20261218.yaml`, `experience/b02-f4-routed-expert-screen-20261218.yaml`) |
| 2026-12-18 | L01 | check v2 passed on the real model (`r38-r7-l01-check-v2` at `0ca4d7b1`): the base of the loop runtime is the plain path on every position of two check rows and in a short generation, a zero module of L3 and L4 leaves the logits unchanged, the residual bound is 0.1459 (one quarter of the RMS of h1, 0.5837, over 128 planned rows) and the RMS of h2 - h1 is 0.0648. The L4 training v3 then ended `CHAIN_FAILED_NO_REPLAY` before its first update: its parameter-change probe compared a tensor moved to the CPU with the initial state left on the device, a mismatch that CPU-only toy tests cannot show (`experience/l01-training-device-mismatch-20261218.yaml`). Corrected in the worker at `8d125642` with a test that holds every moved tensor; re-registered as training v4 for L4 and L3, generation v2 and analysis v2 (`queue/fullprefix_queue_v6_l01.sh`), queued behind the B03 candidate stage. About one lease minute lost, no update run |
| 2026-12-18 | Drive | `gdrive:MT-Pruning/R38-R7/B02-stage-v1/r38-r7-b02-stage-v1-raw.tar.gz` (14,898,706 bytes; sha256 `222192c2667bc0050b15d398b655fad8fb5158a9423ff87c6befe381a5cf55af`; md5 `f3609ca6fb606a72ba8fb273335996b6` verified): every B02 check, profile, training and generation batch with texts and token ids, the derived screen result with its bound review, the chain receipts and the mark data; reported to Issue #30 in batch 5 |
| 2026-12-18 | Drive | `gdrive:MT-Pruning/R38-R7/B01-capture-v1/r38-r7-b01-capture-v1-raw.tar.zst` (6045514304 bytes; sha256 `4905cec659516611d000b922630cf7659a981f38289763adb2356301f8433ac0`; md5 `0333bec168bcd799cc721a7603d70479` verified): the same-state capture with its receipts: the routing probabilities and expert outputs of layers 3, 8, 15 and 31 on 2,048 positions, so a later reading can run on the CPU; the capture holds no text |
| 2026-12-18 | Drive | `gdrive:MT-Pruning/R38-R7/L01-B03-stage-v1/r38-r7-l01-b03-stage-v1-raw.tar.gz` (26,089,328 bytes; sha256 `915c783bcc9ca60beebc8a34a3f36076a53fb3e6a5d200c7db16b41146b7c26f`; md5 `0de782bd1552e5a6afb7c012d8e07367` verified): the L01 checks, trainings with checkpoints, generation and derived result with its bound review; the B03 native screens v2 and v3, the derived results with their bound reviews, the candidate build receipts (the candidate model files are byte copies of S0 and are rebuilt exactly by the build), both readings, the mark data and the queue logs |
| 2026-12-18 | R7 | **final result of the round**: `MT_PRUNING_R38_R7_ACTUAL_RESEARCH_RESULT.yaml` in this directory, posted as Issue #30 comment `issuecomment-7839975406`. No candidate is adopted; B02, B03, B04, N01, N02 and L01 are closed as negative at the screen or without effect; the frozen best model is unchanged and the gap to K128 is unchanged; every queue unit has ended and the GPU is released. Experience backfill of the same day: the five earliest experience files (the asset inventory, A02, the first B02 training, N01 and N02, the queue failures) were written in a series form and received the required top-level fields of section 23 from their own sections; the queue-failure note now counts five failed identities, the five attempts it lists |
| 2026-12-18 | B03/B04 | **native screen of candidate v2 on SCREEN-64** (`b03/screen-v2-20261218.json`, `b03/semantic-review-v2-20261218.json`, `b03/candidate-v2.json`; batch `r38-r7-b03-native-v2` at `f5177c4c`, 439 lease seconds for N0, E1 and B4; 43 new outputs marked, 197 marks inherited by text hash). The build changed 5,252,067 bytes in ten tensors for E1 and 11 bytes for B4, every other byte equal to S0. **E1 fails the screen:** paired chrF++ against N0 my-zh +0.6922 (6 improved, 1 worsened, 25 identical; family bootstrap +0.06 .. +1.60), zh-my -0.1448 (9, 8, 15; -0.85 .. +0.72); one new major error and one new minor error in zh-my, none recovered; classes my-zh 24 / 5 / 3 as the control, zh-my 18 / 12 / 2 against 19 / 12 / 1; the my-zh gain recovers no error. **B4 fails the screen:** my-zh -0.0012 (2, 1, 29), zh-my -0.4428 (6, 9, 17); four new errors in zh-my, two of them major, one recovery; classes zh-my 16 / 13 / 3. Gap to native T0: E1 +1.736 / -2.636, B4 +1.043 / -2.934 (N0 +1.044 / -2.491). The native control N0 sits slightly below the research path (against S0 -0.191 / -0.273). Nothing is adopted (`experience/b03-e1-expert-substitution-screen-20261218.yaml`, `b04-router-bias-screen-20261218.yaml`). A stop at the admission check before the first run of v2 is recorded in `experience/b03-queue-preflight-version-20261218.yaml` |
| 2026-12-18 | B03 | **native screen of candidate v3, E2** (`b03/screen-v3-20261218.json`, `b03/semantic-review-v3-20261218.json`, `b03/candidate-v3.json`; batch `r38-r7-b03-native-v3` at `f5177c4c`, 291 lease seconds; every changed output was a text marked in an earlier review, so no new mark was needed). E2 replaces expert 46 of layer 31 (slot 21) by deleted expert 48, the zh-my-specific restorer of the direction-specific reading: 2,626,629 bytes in five tensors, every other byte equal to S0. **E2 fails the screen in its own target direction:** paired chrF++ against N0 zh-my -0.1210 (4 improved, 5 worsened, 23 identical; family bootstrap -0.96 .. +0.72) with one new major error (the word processor row: a phrase repeats until the cap) and no recovery; my-zh +0.3125 (2, 1, 29); classes my-zh 24 / 5 / 3 as the control, zh-my 18 / 12 / 2 against 19 / 12 / 1. E1 and E2 replace the same slot by different deleted experts and show the same pattern: a my-zh chrF++ gain without a class change and a tie-level zh-my loss with one new major error. The B03 and B04 lines of this round are closed as negative at the screen (`experience/b03-e2-directional-swap-screen-20261218.yaml`) |
| 2026-12-18 | B02 | routed-token count of the eight experts F4 adapts (`b02/routed-tokens-v1.worker_receipt.json`, batch `r38-r7-b02-routed-tokens-v1` at `0ca4d7b1`, 483 s, peak 12,531 MiB; a record of the training data, not a quality result): on the 256 planned training rows in training order (84,803 positions, 37,982 response tokens) each adapted expert was routed on these positions (response positions in brackets): layer 3 expert 40 32,229 (16,362) and expert 31 16,435 (8,179); layer 8 expert 19 42,438 (21,657) and expert 63 33,422 (17,255); layer 15 expert 48 53,575 (28,055) and expert 10 45,213 (22,639); layer 31 expert 24 32,556 (21,162) and expert 17 32,642 (22,226). The routing selected again the experts the profile fixed |
| 2026-12-18 | B03/B04 | **technical failure before any GPU batch** (`experience/b03-bias-steps-overlap-20261218.yaml`): the candidate build `r38-r7-b03-candidate-v1` built E1 (5,252,067 bytes changed from S0) and stopped on B4. The reading moved the bias of layer 31 slot 14 twice; the build planned two rows over the same four bytes and its read-back refused overlapping rows. The queue stopped on the CPU; the native batch v1 was never started and no GPU time was lost. Corrected before anything was re-run: the steps on one slot share one row and are added in float32 one after the other as the reading added them, with a regression test. The failed directory is kept unused; the screen is re-registered as candidate, native and derived v2, and `queue/b03_queue.sh` takes VERSION, TARGET and READING_VERSION |
| 2026-12-18 | B01/B03 | the direction-specific swap reading for zh-my is registered (section 5) and queued as candidate v3 behind v2: a swap is proposed when the zh-my validation error falls by at least 5 percent and the my-zh error rises by at most 1 percent; at most two swaps form E2; its test is the unchanged paired native screen |
| 2026-12-18 | B01 | **direction-specific swap reading** (`b01/same-state-directional-v1-20261218.json`; the same capture, the rule registered at `f52b7e38`; 27 CPU minutes, no lease). Under the registered rule one swap passes, in layer 31: slot 21 (retained expert 46) for deleted expert 48, fit gain zh-my 0.0832 / my-zh 0.0099, validation gain zh-my 0.1051 / my-zh 0.0083. Layers 3, 8 and 15 propose nothing (best zh-my fit gain 0.0370, 0.0387, 0.0471). The slot is the one the frozen reading also gave up in layer 31 (there for expert 65); the same expert on slot 54 would raise the my-zh fit error by 0.0452. E2 is one expert of one layer of 48. Not a quality result (`experience/b01-directional-reading-20261218.yaml`); its screen is candidate v3 |
| 2026-12-18 | L01 | **training record of the loop arms** (batches `r38-r7-l01-train-l4-v4` and `r38-r7-l01-train-l3-v4` at `ed73536b`, both `CHAIN_TERMINAL`): 67,584 trainable parameters, 64 updates of two my-zh rows (128 rows, 3,864 supervised tokens) per arm, AdamW 1e-4 with 6 warmup updates and cosine decay, checkpoints at 32 and 64 verified by a fresh reload. The fit probe on 16 unused my-zh rows falls from 3.1374 to 3.1325 and 3.1239 (L4) and to 3.1280 and 3.1189 (L3); the mean gate on response positions stays at 0.018; the added residual is 0.16 and 0.28 percent of the RMS of h1 for L4 (bound 14.6 percent) and 0.23 and 0.38 percent for L3. 798 and 816 lease seconds, peak 12,680 MiB. Not a quality result |
| 2026-12-18 | L01 | **screen on the 32 my-zh rows of SCREEN-64** (`l01-mechanical-v2-20261218.json`, `l01-semantic-review-v2-20261218.json`; 26 new outputs marked, 40 marks inherited by text hash; L0 equals the A03 S0 outputs by hash on all 32 rows). Paired chrF++ against L0 (improved / worsened / same; family bootstrap 95 percent): L3@32 -0.0322 (3 / 3 / 26; -0.11 .. +0.02), L3@64 -0.0657 (4 / 4 / 24), L4@32 +0.0103 (2 / 3 / 27; -0.11 .. +0.15), L4@64 -0.3071 (2 / 3 / 27; -0.96 .. +0.03). Classes my-zh correct / minor / major: L0 25 / 4 / 3; L1, the bare loop, 22 / 7 / 3 with paired chrF++ -2.2652 against L0 on 21 changed rows; L3@32, L4@32 and L4@64 25 / 4 / 3; L3@64 25 / 5 / 2 (one major error becomes minor). No trained arm recovers an error of the base or adds one. L4 against its direct twin at the same checkpoint: +0.0426 (32, one changed pair) and -0.2414 (64). **Decision:** L4@32 meets the screen criterion of R7-GATE-v1 as a near-identical copy of its control (27 of 32 outputs the same, zero recoveries). The full panel is not run for it: step 2 needs a net recovery, the panel would cost about 11 GPU hours and a review of about 150 outputs for a candidate that differs from its control on 5 rows, zh-my is not admitted for this window, and the frozen L5 rule forbids adoption before a compute-matched control is registered. L01 is closed for this round with its numbers; nothing is adopted (`experience/l01-loop-screen-20261218.yaml`). The bound file carries the binder's default label B02 because the L01 result named no stage; corrected in the analysis at the next commit |
| 2026-12-18 | B01 | **same-state reading** (`b01/same-state-v1-20261218.json`; capture `r38-r7-b01-same-state-v1` at `0ca4d7b1`, 256 planned training rows, 2,048 positions, layers 3, 8, 15 and 31, 7.8 lease minutes). On the state K64 presents to its MoE, the routed sum differs from what K128 computes on the same state by 38 to 42 percent; K128 puts 21 to 27 percent of its routing mass on experts K64 lacks. The retained experts are the K128 originals and the routing of K64 is the routing of K128 restricted to them (three reconstructions agree within 6e-8), so the whole difference is the missing contribution of the deleted experts. That contribution is diffuse: one deleted expert restores at most 4.9 percent of its layer's error in my-zh. Under the frozen rule every layer proposes one validated swap (2.2 to 4.6 percent) and layer 31 one bias; the two best swaps form E1 (layer 31 slot 21: expert 46 for expert 65; layer 15 slot 40: expert 83 for expert 28). Layer 31 holds two deleted experts with a zh-my-specific function (expert 48 restores 10.7 percent of the zh-my error on validation against 1.0 percent of the my-zh error); the both-direction rule does not propose them. Not a quality result (`experience/b01-same-state-20261218.yaml`) |
| 2026-12-18 | B02 | correction of the training record: the per-site `tokens` of the training receipts (37,982 for every site) are the response tokens of the rows whose backward pass reached the site, not the tokens routed to the expert. The routed-token count of every adapted expert on the same 256 rows in the same order is queued as `r38-r7-b02-routed-tokens-v1` behind the post stage (`scripts/r38_r7/b02/routed_tokens.py` at `41164578`; it fails unless its routing selects again the experts F4 adapts) |
| 2026-12-18 | L01 | re-registered at `425cb7c1` before anything ran. The first registration compared one arm against a base path that skipped block 16 (its zero check compared two paths that both skipped it, so it would have passed); the specification asks for the matched direct adapter and the bare loop beside the loop. Now: L0 is the full base forward; the window W15_16 is the ordinary pass through blocks 15 and 16 (h1), visited once more for h2 |
| 2026-12-18 | B01 | the same-state capture is registered and queued (`scripts/r38_r7/b01/same_state_worker.py` at `3f5029ba`, batch `r38-r7-b01-same-state-v1`): on the state K64 presents to its MoE at layers 3, 8, 15 and 31, for 256 planned training rows and eight positions per row, the student and the K128 counterfactual routings and the output of every expert of both models; the reading that may propose a replacement or a router calibration is frozen in section 5. The routing-mass map above is a description of routing, not a causal measurement |
| 2026-12-18 | L01 | the defect of the first registration is recorded (`experience/l01-registration-defect-20261218.yaml`): its base path skipped block 16 and its zero check would have passed; no GPU batch identity was used |
| 2026-12-18 | L01 | the fifth control of the specification, L5 (a compute-matched nonrecurrent correction), is not registered: the specification names it without a structure, and any module built for it would be one reading of the name. Rule frozen before the stage ran: the bare loop L1 holds the extra visit without a learned correction and the direct adapter L3 holds the learned correction without the extra visit; if L4 passes its screen, nothing is adopted before a compute-matched control is defined, registered and run |
| 2026-12-18 | B03/B04 | the candidate path is prepared and queued behind the routed-token count (`scripts/r38_r7/b03/`, `queue/b03_queue.sh`, at `117349da`): a CPU build makes each candidate the frozen reading proposes as a byte copy of S0 (E1: the router row, the routing bias and the gate, up and down matrices of one deleted K128 expert over one K64 slot; B4: the named routing biases moved by 0.02) and reads it back against S0, byte for byte outside the planned rows; N0 (the S0 file unchanged) and the candidates then run under one native runtime (the flex runtime of T1) on SCREEN-64 in one batch, followed by the mechanical analysis against N0. On the real files the layout was checked read-only before anything was built: the expert tensors of S0 and K128 share kind and shape at layers 3, 8, 15 and 31, one expert is one contiguous block (884,736 bytes for gate and up; 1,290,240 for down at layers 3 and 8 and 884,736 at 15 and 31), and the bytes at the computed offsets equal the reader's view of the same expert. A reading that proposes nothing ends this queue before the GPU. No candidate is built yet |
| 2026-12-18 | B03/B04 | the defect of the first candidate build is recorded (`experience/b03-layout-dimension-order-20261218.yaml`): its row range took axis 0 of the gguf reader's shape for the experts; the pinned reader lists the fastest axis first, so the experts are the last axis. Caught on the V100 by a writer-reader test before any file was written; no GPU time |
| 2026-12-18 | B02 | F2@64, the attention adapter control on the plain path (valid; it is not touched by the output-norm defect), fails the R7-GATE-v1 screen step against S0 on SCREEN-64: paired chrF++ my-zh -0.6571 (7 improved, 9 worsened, 16 same; family bootstrap 95 percent -1.3755 to -0.0244), zh-my -1.9006 (6, 15, 11; -3.2129 to -0.6832); semantic: three new major errors (all in zh-my: a white hoodie becomes a yellow garment, sweaters become socks, one clause repeats a phrase until the cap), two new errors, none recovered; classes correct 44, minor 14, major 6 against 46, 14, 4 for S0; 26 of the 64 outputs are the text of S0. Gap to the native K128: zh-my -4.1193 where S0 is -2.2187 (`b02/f2-screen-20261218.json`, `experience/b02-f2-attention-control-screen-20261218.yaml`). F2 is closed as a negative control; no further attention-adapter arm is registered. The review tool `review_screen.py` read its derived directory from the last argument and could not run with a row range or a direction (`6fbf4f78`); the marks of S0, T0 and F2 are now kept by row key and text hash on the V100 |
| 2026-12-18 | B02 | **correction of the B02 record.** The composite path of F0, F3 and F4 returned the residual stream of block 48 without the output norm (`experience/b02-composite-path-norm-20261218.yaml`). F0 against S0 on SCREEN-64 measures what that costs: paired chrF++ my-zh -2.2143 (4 improved, 16 worsened, 12 same), zh-my -0.9887 (6, 15, 11). The check v3 receipt had recorded `composite_path_equals_plain_path` as false on all four check rows; the gate of that time required only that a zero adapter leave the composite path itself unchanged, and the field was not read before training. The F3 and F4 training of the first registration (64 updates each, 37,982 supervised tokens each) and its losses were measured under that forward and are not evidence about the adapters; the training table of the earlier row and of Issue 30 batch 3 stands as a record of what ran, not of adapter progress. F2 was trained and is generated on the plain path and stands. Corrected at `894abcf8`: the path closes with `model.norm` as the plain path does; the check compares both paths on every position of the check rows and in a short generation and stops otherwise; the gate before training and generation requires it. Re-registered with new identities: check v4, F3 and F4 from scratch as training v2, generation v2 of F0, F3@64 and F4@64; F2@64 v1 stands. Nothing of the first registration is continued |
| 2026-12-18 | L01 | the same omission was found in the loop runtime before the stage ran (`experience/l01-output-norm-defect-20261218.yaml`): `make_loop_hidden` returned the residual stream without the output norm and its check computed `base_equals_plain_path` for the record only. The stage unit was stopped while it was only waiting. It would also have been refused at its first controller: `r38-r7-l01-check-v1` had been used by the first registration and ended CHAIN_FAILED_NO_REPLAY. Corrected at `894abcf8` with the check as a gate; re-registered as check v2, training v3 for L4 and L3, generation v2, analysis `r38-r7-l01-derived-v2` |
| 2026-12-18 | queue | the chain was re-armed at `0ca4d7b1` (`r38-r7-source-fix-v3`): `fullprefix-b02b` runs F2@64 to its end and is then stopped inside its quiet minute by a watcher that acts only when the unit holds nothing but its bash and a sleep; then `fullprefix-base3` (native T1, S1 on SCREEN-64, baseline analysis), `b02-redo-queue` (`b02_redo_queue.sh`), `fullprefix-l01c` (`fullprefix_queue_v5_l01.sh`), `same-state-queue`, `routed-tokens-queue` and `b03-candidate-queue`. The admission step of `single_batch_queue.sh` was corrected: under isolated mode it looked for the controller module beside the worker and would have stopped the routed-token count before any lease |
| 2026-12-17 | queue | stage units on the V100 under the shared lease (`scripts/r38_r7/queue/`): pre (A03 kvcheck v3, S0 on SCREEN-64, native T0 on all 192 rows) finished; b02 (`fullprefix-b02b`: check v3, training, generation, B02 analysis) running; then base (`fullprefix-base3`, `fullprefix_queue_v4_base.sh`: native T1 on all 192 rows, S1 on SCREEN-64, baseline analysis), then L01 (`fullprefix-l01b`, `fullprefix_queue_v4_l01.sh`, at `425cb7c1`), the same-state expert capture with its frozen reading (`same-state-queue`, `fullprefix_queue_v4_b01.sh`, at `a4d88445`) the routed-token count (`routed-tokens-queue`, `single_batch_queue.sh`) and the B03/B04 candidate stage; this chain was superseded on 2026-12-18 by the row above. The first post stage (`fullprefix-post2`) was stopped on 2026-12-18 while it was only waiting: it would have run the first L01 registration, which compared one arm against a base path that skipped block 16 |
| 2026-12-17 | ops | 29 model files of closed experiments (R20 to R37) removed from the V100 at the user's instruction after a sha256 check of every file: 329.4 GiB, 40 GB free before and 369 GB after. Kept: S0, T0, T1, the K96 in Q4MP and the three inputs of the Fusion anchor (`ops/model-cleanup-20261217.md`, `ops/model-inventory-20261217.tsv`) |

Evidence and experience files are added under this directory as each node completes.
