# R38-R6 — Error-Driven Model Specialization and Evolution

Status: COMPLETE WITH NO ADOPTION (2026-12-17): A02, A03/B01, B02, B03, F01 and R6.1 are done; R6 remains B01@128 and is below K128 on F01. N03 is negative and L02 is not adopted. Parent issue #30; predecessor R38-R5 (`docs/research/r38-r5`).
Prerequisite from the task: R5 finishes first and no parallel R6 training task is started.
If R5 ends without a positive candidate, R6 does not assume its success and follows the
error-diagnosis and targeted-recovery branch.

Objective: take the best R5 model, locate the capability gaps that remain, and continue
training from what the actual errors show, with the original K128 as teacher where it is
right and corrective supervision where it is not.

## Task DAG

```text
R00 R5 result consolidation (model registry)
A01 Error taxonomy and capability-gap mapping
A02 Multi-teacher correction      A03 Error-driven curriculum
B01 Difficulty-aware continued training
B02 Selective multi-teacher distillation
B03 Contrastive preference optimization
C01 Functional adapters   C02 Expert function recovery   C03 Adaptive Loop   C04 Adaptive Engram
D01 Composition and self-distillation   D02 Iterative error-driven evolution
E01 Quality-constrained compression   E02 Native runtime and deployment
F01 Independent final evaluation (K128 / K64 / R5 best / R6 best / R6 compressed)
Z01 Convergence and experience
```

## Rules kept from the task

- No paid API as a required training dependency.
- No blind continuation from Adapter weights that already failed.
- No evaluation reference answers stored into a model; no final-evaluation results fed
  back into the current version's training.
- If R6 does not beat K128, report the real gap; the evaluation rule is not changed.
- R5 experiments are not repeated and R5 success is not assumed.

## State (2026-12-16)

- R00 waits for the R5 128-step result and its evaluation. The R5 chain was interrupted by
  a host reboot and continued as `r38-r5-b01-train-v8` (see the R5 README).
- A02 (original K128 teacher panel) ran on 2026-12-15 when the GPU stood idle after a
  failed R5 check: `CHAIN_TERMINAL` at 14:58:39Z after 12 min 15 s (142 rows). On the 32
  development rows the teacher reaches chrF++ 20.97 (my-zh) and 35.06 (zh-my); the student
  arms measured so far on this panel are near 16 and 28 (see A02 below).
- A01 tooling: `scripts/r38_r6/a01/teacher_compare.py` places the teacher outputs next to
  the student arms on the same rows, `review_sheet.py` prints every arm's text for review
  on V100 only, and `bind_review.py` binds the authored review to the redacted records.
  The error taxonomy itself is a review step that follows the teacher job.
- A03/B01 (continued fine-tuning) is coded and unit-tested, including the two-segment
  execution that the lease length forces (see below). The difficulty probe and the stage
  panel wait until the R5 evaluation has ended and the R5 start checkpoint is fixed.
- 2026-12-16: the R5 128-step checkpoint is a positive candidate and the R5 ladder goes on
  (rung 3 to 256 steps trains as the repeat arm of this code; see the R5 README). A first
  difficulty probe (`r38-r6-b01-difficulty-v1`, 25-minute lease) ran out of time with no
  output: every stage row under two states needs about 80 minutes with the pinned forward,
  a third of that with the grouped path validated on eight rows. It is not repeated until
  the R5 candidate is fixed, because the pools rank the rows under that checkpoint.
- Two mismatches between the stage code and the real files were found before any stage
  lease by a CPU preflight against the real files (`scripts/r38_r6/b01/preflight.py`):
  the worker handed the driver the whole panel where the driver takes the roles, and the
  row validation refused the seeded repeats of the R5 sample list.
- 2026-12-16, stage A done (source 03bcc24b): the difficulty probe
  `r38-r6-b01-difficulty-v2` ran on the grouped expert path from the R5 candidate B01@128:
  `CHAIN_TERMINAL` at 18:56:57Z after 10 min 18 s (599 s of GPU work, 172 rows, 13,082 MiB
  reserved). Against BASE, the start checkpoint lowers the teacher-forced NLL of the 110 ALT
  reference rows (my-zh −15.89%, zh-my −20.90%) and raises that of the 62 kept teacher-token
  rows (my-zh +6.59%, zh-my +15.16%): where the teacher disagrees with the reference, the R5
  adapter had moved toward the reference. 46 teacher outputs equal to their reference and 2
  truncated ones were skipped. Stage panel v1 (`bfffed9c…`, 172 training rows): pools my-zh
  normal 33 / persistent 22 / retention 12 / teacher-corrections 18, zh-my 33 / 20 / 14 / 20.
  Evidence in `b01-stage-a/`: hashes and metrics only; `panel.json` carries text and stays on
  the V100 until the stage-B archive.
- CPU preflight of both arms against the frozen panel (source 04938929, 18:59:51Z):
  `PREFLIGHT_PASS` for uniform (512 draws, no row more than 4 times, ALT 328 / teacher 184)
  and for curriculum (no row more than 5 times, ALT 288 / teacher 224; per direction
  persistent 90, teacher-corrections 64, normal 64, retention 38). A third mismatch was the
  preflight's own: it passed the stage panel's hash where the worker takes the R5 start's
  data manifest (commit 04938929).
- Stage B launched at 19:02:36Z from source 04938929 (panel v1, R5 batch
  `r38-r5-b01-train-v8`, step 128): A1 uniform as one segment on the grouped path, its
  generation at 256 and 192 steps, then A2 curriculum and its generation. A first launch at
  19:00:30Z was stopped by the queue's own guard before any job, because the launcher did not
  pass the panel version; no lease was taken.
- Stage B done (2026-12-16, source 04938929): both arms trained 128 updates in one lease each
  and were generated at 192 and 256 steps; neither improves on the R5 candidate (result
  below). The queue ended at 21:44:23Z; 34 s later the B02 preparation took the lease.
- B02 is complete (2026-12-16): four arms, 128 updates each from B01@128, with generation at
  192 and 256. No arm improves on S; S stays the R6 current model. B03 started its reference
  pass at 07:08:26Z after the gate confirmed that no B02 arm can improve on S.
- B03 is complete (2026-12-16): plain CE v3, contrastive margin and bounded DPO each trained
  128 updates from B01@128 and were generated at step 256. No arm improves on S;
  `improving_arms = []`, margin and DPO are not default components, and S stays the R6 current
  model. The reference pass, all three training chains, all three generation batches and the
  bound reviews are complete.
- B03 recovery: CE v1 failed before any update because the driver required a reference even
  for plain CE; CE v2 then hit the changed KV hash against the old grouped report. The fixes
  allow CE without a reference and bind the reference pass to the preference panel
  (c98ec8dc, 5df213a2). Preference panel v4 has the same content hash as v2 (`5bf84e52…`),
  and the completed CE v3 used the old validated KV runtime plus the fixed preference code
  (`b03-recovery-source.json`). Failed identities were not replayed.
- 2026-12-16: F01 is designed and coded while the B02 arms train (section F01 below): the
  fresh and retention rows of the research contract, K128 through the native server, K64 and
  the best checkpoints through the cached decoder, mechanical metrics and a bound review,
  under the rule fixed there. The rows were rebuilt once on the CPU: 96 bound.
- F01 execution and evaluation are complete. Kvcheck v4 is `CHAIN_TERMINAL` and token-identical
  on all check rows; K128 finished in 433.8 s and the shared R5/R6 generation finished in
  4,378.2 s. Derived v2 preserves all row records and the complete authored review is bound.
  R6 remains B01@128 and is below K128 on fresh rows: paired chrF++ -1.626071 my-zh and
  -1.112767 zh-my, with five fewer correct outputs per direction. Full results are below.
- R6.1 is complete with no adoption: source-base qualification keeps N01/N02 blocked, N03
  source hints are negative and N04 is closed, and L02 recurrent loses the mechanical gate to
  direct and R5 despite one semantic recovery. Verified archives and Issue #30 comments
  `7779848309` and `7785165600` are delivered. This does not change F01's K128 gap.

## A03 / B01 — continued fine-tuning of the R5 best model (done 2026-12-16)

`scripts/r38_r6/b01/stage2_driver.py`, `stage_rows.py`, `stage2_worker.py`, `queue.sh`.

Starting point: the R5 candidate (`--r5-batch`, `--r5-step`; step 128 unless a later rung
of the R5 ladder replaces it) with its optimizer state, checked by hash, training
configuration and R5 data manifest; the loaded state must reproduce the checkpoint's own
probe before the first update. New cosine schedule from 0.3 × the R5 peak
(3e-5) with six warmup updates, 128 updates, the fixed probe and a verified checkpoint
every 64 updates (start + 64 and start + 128).

Training rows: every unique ALT110 source gives its reference row and, when the K128
teacher answered the same prompt to EOS with other tokens, a teacher-token row (prompt,
teacher tokens, EOS). Development rows are never turned into training rows.

Pools, fixed per direction from the difficulty rank of the reference rows (teacher-forced
NLL under the start model, measured in one lease for every row under BASE and under the
start checkpoint):

| Band of the sources | Reference rows | Teacher-token rows | Draw share |
|---|---|---|---|
| hardest 20% | `persistent_errors` | `persistent_errors` | 0.35 |
| middle 60% | `normal_translation` | `teacher_corrections` | 0.25 each |
| easiest 20% | `retention` | — | 0.15 |

Arms: A1 `uniform` draws every row about equally often; A2 `curriculum` draws by the pool
shares above. Both train on the same rows from the same checkpoint and optimizer state
with the same number of updates; only the sampling differs. No row is drawn more than
eight times in a stage, so a small error pool is not memorised; its overflow flows to the
other pools.

Evaluation: BASE and the arm checkpoints 192 and 256 on the fixed 16-row panel in one
lease each (cached decoder after `kvcheck-v4`), paired against BASE and against the R5
best checkpoint (`analyze_stage.py`), then a semantic review of each arm against the R5
best checkpoint. The curriculum is adopted only if A2 shows a gain over A1.

Evaluation rule (fixed on 2026-12-16, before any arm ran; the checkpoints are those of
the arm's start, start + 64 and start + 128, and the arm's result is its last one):

- **Positive candidate** (against BASE, in the checkpoint's own lease): the three rules of
  the R5 selection, unchanged: paired chrF++ delta not negative in either direction with a
  positive mean, no new semantic error against BASE, and at least one improved pair on a
  decisive first decision (margins above 0.25 on both arms).
- **Improves on the R5 candidate A0**: a positive candidate that, against the generation of
  A0, has paired chrF++ not negative in either direction with a positive mean, no row with
  a worse semantic class than A0's, and at least one improved pair on a decisive decision.
- **Curriculum adopted over uniform**: A2 improves on A0 and, against A1 at the same
  update count, has paired chrF++ not negative in either direction, no row with a worse
  semantic class, and at least one improved pair on a decisive decision. Otherwise the
  uniform arm is reported if it improves on A0, and neither if none does.
- The K128 teacher rows on the same 16 rows are reported next to every arm; a result that
  does not reach the teacher is reported as the gap it is.
- When A0 is the 128-step checkpoint, the end checkpoint of R5 rung 3 (the same recipe
  continued for the same number of updates from the same start) is reported next to the
  arms as the plain-continuation reference.
- Clarified on 2026-12-15 at 19:22Z (V100 time), in writing before any arm checkpoint was
  generated (A1 was in its 43rd of 128 updates; no stage generation batch existed): "decisive" keeps the R5
  definition (a complete pair, a positive delta, a first decision with margins above 0.25 on
  both arms); the arm's result is its last checkpoint, and the middle one is evaluated and
  reported the same way without deciding. Where the uniform arm does not improve on A0 but
  the curriculum arm does, the curriculum arm is reported as improving on A0 and not adopted
  over uniform unless it also meets the comparison with uniform: the rule's last sentence
  ("neither if none does") speaks of arms that do not improve on A0, and an improvement that
  exists is reported as what it is.

The rule is applied by code, committed before any stage generation existed:
`scripts/r38_r6/b01/stage_pairs.py` (the curriculum arm against the uniform arm at every
common update count, each arm checkpoint against the plain continuation, the R5 rules
against BASE) and `select_stage.py` (`selection.json`: positive candidate, improves on A0,
curriculum over uniform, the reported arm, the plain-continuation reference). Rule 2 and the
class comparisons read the bound semantic review of each arm checkpoint. The review sheet
(`review_sheet.py A0_BATCH:A0 PLAIN_BATCH:PLAIN ARM_BATCH:LABEL ... --teacher --base-once
--reference A0`) prints BASE once and marks which arm texts equal A0's, whose judgement they
share.

Segments: the shared lease ends after 180 minutes. On the pinned forward the R5 chain took
73 s per update, so 128 updates need about 156 minutes of optimizer work on top of the
model load and the probes, more than one lease holds. With the grouped path (moecheck-v4:
eight rows bitwise equal, 27.5 s per update) an arm fits one lease. The two-segment
execution stays for the pinned forward and for a lease that ends early: updates 1-64
(`--stop-after 64 --version 1`), then updates 65-128 (`--version 2 --resume-from` the
first segment). The second segment continues from the verified checkpoint 192 only when
the reload record in the first segment's run directory matches the file, the first segment
has ended (at its planned stop or through the lease or the host), and the code is the same;
the driver then checks the stage panel, the arm, the stage configuration and the model; the loaded state must reproduce the checkpoint's own
probe before it trains on. The schedule and the learning rate depend on the update index
only, so on the CPU toy the two segments end in the same adapter as the uninterrupted
stage, bit for bit. A test also covers what a first lease would have hit: the frozen model
identity in a checkpoint is process-specific, so a stage start written by another process
is compared on its process-independent part.

**Stage B result (2026-12-16).** **Neither arm improves on the R5 candidate. The B01 result
model is the R5 candidate B01@128, unchanged; no checkpoint of either arm is retained.**
Evidence: `b01-stage/` (derived results, the four bound reviews, receipts and checkpoints).
Raw batches on V100 and in `gdrive:MT-Pruning/R38-R6/B01-stage-v1/` as
`r38-r6-b01-stage-v1-raw.tar.gz` (25 items, 13,278,475 bytes, sha256 `504a90e6…`, md5
`2c2f73fd…`, verified against the Drive copy).

Training, 128 updates each in one lease (grouped expert path, 26.5 s per update, 12,709 s and
12,699 s of training, 13,150 MiB reserved at peak; chain walls 3,576 s and 3,569 s):

| Arm | Loss by block of 32 updates | Probe NLL vs BASE at the start | at 192 | at 256 |
|---|---|---|---|---|
| A1 uniform | 0.5794, 0.6279, 0.5784, 0.6559 | -5.98% / -10.95% | -6.64% / -12.48% | -6.98% / -12.48% |
| A2 curriculum | 0.6428, 0.6346, 0.6320, 0.6985 | -5.98% / -10.95% | -6.93% / -12.39% | -7.20% / -12.39% |

Checkpoints (sha256): A1 192 `c589d4fd…`, 256 `3d86504e…`; A2 192 `a5e1f65f…`, 256 `cbd86ca2…`.

Generation on the fixed 16 rows, cached decoder, the batch's own BASE control (BASE text
identical on all 16 rows in every batch; paired chrF++, my-zh / zh-my):

| Checkpoint | chrF++ BASE | chrF++ arm | paired vs BASE | improved / worsened / same text vs BASE | paired vs A0 | improved / worsened / same text vs A0 | decisive vs A0 won / lost | classes correct / minor / major | new errors vs BASE | rules 1 / 2 / 3 | improves on A0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 uniform @192 | 13.922 / 28.358 | 15.054 / 27.381 | +1.132 / -0.223 | 6 / 2 / 7 | -1.834 / -0.423 | 1 / 3 / 11 | 0 / 0 | 9 / 2 / 5 | 0 | no / yes / yes | no |
| A1 uniform @256 | 13.922 / 28.358 | 15.355 / 28.500 | +1.433 / +0.142 | 8 / 2 / 6 | -1.534 / -0.604 | 2 / 5 / 9 | 0 / 0 | 10 / 2 / 4 | 0 | yes / yes / yes | no |
| A2 curriculum @192 | 13.922 / 28.358 | 16.889 / 28.928 | +2.967 / +0.570 | 8 / 1 / 7 | +0.000 / -0.176 | 2 / 4 / 10 | 0 / 0 | 9 / 2 / 5 | 0 | yes / yes / yes | no |
| A2 curriculum @256 | 13.922 / 28.358 | 16.291 / 27.997 | +2.369 / +0.481 | 6 / 1 / 8 | -0.598 / +0.281 | 1 / 4 / 10 | 0 / 0 | 9 / 2 / 5 | 0 | yes / yes / yes | no |

A0 is the R5 candidate at 128 steps (16.889 / 29.104 on these rows). Paired deltas are taken
over complete pairs, so the capped row of A2@256 (zh-my) is in no mean.

| Comparison | step | paired my-zh | paired zh-my | improved / worsened / same text | decisive won / lost | rows with a worse class | stands |
|---|---|---|---|---|---|---|---|
| A2 against A1 | 192 | +1.834 | +0.622 | 3 / 1 / 11 | 0 / 0 | 0 | no |
| A2 against A1 | 256 | +0.936 | +0.909 | 3 / 3 / 9 | 0 / 0 | 1 | no |
| A1 against the plain continuation @256 | 192 | +1.297 | +2.877 | 9 / 4 / 1 | 1 / 2 | 0 | - |
| A1 against the plain continuation @256 | 256 | +1.597 | +2.672 | 9 / 4 / 1 | 2 / 1 | 0 | - |
| A2 against the plain continuation @256 | 192 | +3.131 | +3.500 | 10 / 4 / 0 | 2 / 2 | 0 | - |
| A2 against the plain continuation @256 | 256 | +2.533 | +3.581 | 9 / 4 / 1 | 2 / 2 | 0 | - |

**Reviews** (the same agent as the R5 ladder; sixteen revealed development pairs, one
reference each; classes correct / minor / major):

- A1 @256, 10 / 2 / 4: fixes the garbled sofa loanword that BASE and every earlier checkpoint
  had (row 8), with no new error; four rows differ from A0 in wording only.
- A1 @192, 9 / 2 / 5: the text of BASE on the sofa row; one capped generation that repeats a
  word to the length cap (row 11).
- A2 @256, 9 / 2 / 5: the sofa error is back as the text of BASE; one capped generation that
  repeats a word for 'man' to the length cap (row 11); ten rows are identical to A0.
- A2 @192, 9 / 2 / 5: no capped generation; the text of BASE on the sofa row; ten rows are
  identical to A0.
- No checkpoint has a new semantic error against BASE, and none has a row with a worse class
  than A0. Six rows carry the same error in every arm as in BASE and A0 (front bumper, thigh
  rendered as the forearm, phallus museum, burrito, boss, engagement).

**Decision by the rule** (`selection.json`): `improves_on_a0` is false for both arms and the
curriculum is not adopted; no arm is reported. Against the generation of the R5 candidate the
paired chrF++ is negative in at least one direction for every checkpoint (A1@256 -1.534 /
-0.604, A2@256 -0.598 / +0.281, A2@192 +0.000 / -0.176, A1@192 -1.834 / -0.423), and A1@192 is
not a positive candidate (zh-my below BASE). A2 does not stand against A1: no decisive
improvement at either update count, and one row of a worse class at 256.

**Reading.**

- With the teacher-token rows and the gentler stage schedule, 128 more updates no longer pull
  the model down the way the plain continuation of the R5 recipe did: every checkpoint is
  above that continuation (+1.30 to +3.58 in both directions). They do not move it past the R5
  candidate either.
- The curriculum drew the hard pool 35% of the time and its loss barely moved (my-zh
  persistent errors 1.83 in the first half of the stage, 1.71 in the second; zh-my 0.50,
  0.55). More exposure to the hard training sources does not fix the errors on the evaluation
  rows. Those errors sit on content words (loanwords, a body part, a name), and the K128 gets
  them right: the teacher is above the arm on 9 or 10 of the 16 rows for every checkpoint.
- K128 on the same 16 rows: 19.539 / 30.437. The R5 candidate: 16.889 / 29.104 (gap -2.651 /
  -1.332). The arms at 256: A1 15.355 / 28.500, A2 16.291 / 27.997. R6 has not closed any of
  the gap to K128 at this node.

One correction before the analysis ran (commit 4edb49e3, while A2 was still training): the
committed `select_stage.py` read the versus files at the top of the derived directory where
`analyze_stage.py` writes them next to the arm's paired files. The path was corrected and the
unit-test layout with it; the rule is unchanged. A dry run of `analyze_stage.py` on the finished
A1 batches confirmed the layout before the real analysis.

What this means for R6: continued supervised training from the R5 candidate is exhausted at 128
updates under both samplings. B02 changes the supervision (the teacher's own output and its
distribution) rather than the sampling.

## B02 — selective multi-teacher distillation (designed 2026-12-15, before any run)

Written at 20:28Z on 2026-12-15 (V100 time), while A2 was in its 9th update: no B02 batch had
run and only the code named below existed.

**Starting point S**: the result model of B01 under the rule above — the R5 candidate B01@128
when no arm improves on it, otherwise the last checkpoint of the reported arm. No arm did:
**S is B01@128** (`r38-r5-b01-train-v8`, step 128, sha256 `5306c37f…`), and the arms train from
it with checkpoints at 192 and 256.

**Teachers.** Two, on the same 110 ALT110 training sources: the human reference (ALT), and the
original K128, whose greedy output for every training prompt is captured once together with
its distribution over the top-8 tokens (`scripts/r38_r6/b02/teacher_logprobs.py`, batch
`r38-r6-b02-teacher-logprobs-v3`, `CHAIN_TERMINAL` at 22:21:53Z on 2026-12-15 after 532 s; no
development row is requested). The teacher's tokens equal the teacher panel's on all 110
training prompts; 108 outputs end with EOS and 2 hit the length cap. The rows of the sources
where the teacher differs from the reference are the teacher-token rows of the frozen stage
panel v1 (the same 172 token records); a row that carries the teacher's tokens also carries
that distribution.

What the server can give, learned from the first capture (see Attempts): the pinned llama-server
lists a probability entry for a generated token only when the text is complete UTF-8 after it.
A Chinese or Burmese character built from byte fragments leaves its fragments out of
`completion_probabilities` while they stay in `tokens`. At those positions the teacher's token
is all that is known, and it stands alone with all the mass; at the others the target is the
teacher's top-8 distribution renormalized. The receipts and the panel count both kinds of
position. The probabilities are the pre-sampling ones (`post_sampling_probs` is off).

What the capture holds (distillation panel v1, sha256 `765fb6ac…`): 8,173 positions in the
108 complete teacher outputs, of which 4,497 (55%) have a distribution. The 55 my-zh outputs
are covered at every position (1,008); the 53 zh-my outputs only at 3,489 of 7,165, because
their Burmese text is built from byte fragments. Where the distribution is listed the teacher
is very confident: where it differs from the reference, the top-1 probability has median
0.99999 and mean 0.954 (mean entropy 0.124 nats); 13% of the positions are below 0.9 and 2%
below 0.5. Where it equals the reference the picture is the same (median 0.99998, mean 0.959).
The soft part of this distillation is therefore small, and K1 is read as "the teacher's
tokens, plus what its distribution adds", not as soft distillation in general.

**Supervision** (`scripts/r38_r6/b02/distill_driver.py`): a micro-sample is one forward pass with
one or two terms — `translation` (response cross-entropy on the reference) and `distillation`
(output distillation against the teacher's top-8 distribution on the teacher's own tokens,
temperature 1); a sample's coefficients sum to one. Every arm: 128 updates of four samples, two
per direction, every source about equally often, the B01 learning-rate schedule (0.3 × the R5
peak, six warmup updates, cosine), verified checkpoints at +64 and +128. The arms differ only
in what supervises a source's draw:

| Arm | Batch | Teacher equals the reference | Teacher differs from it |
|---|---|---|---|
| K1 `teacher`: the single teacher K128 | `r38-r6-b02-k1-teacher-v1` | distillation | distillation |
| R2 `reference`: the control without distillation | `r38-r6-b02-r2-reference-v1` | translation | translation |
| S3 `selected`: the teacher chosen by a sample attribute | `r38-r6-b02-s3-selected-v1` | distillation | translation when the source contains a digit, else distillation |
| M4 `mixed`: both teachers | `r38-r6-b02-m4-mixed-v1` | translation 0.5 + distillation 0.5 | translation and distillation on alternate draws |

The attribute of S3 is fixed here: a source with a digit takes the human reference, because a
number has to survive exactly and the reference is the authority for content. The two sources
without a complete teacher output are drawn only as reference rows in R2, S3 and M4, and not
at all in K1. R2 is not the uniform arm of B01 again: that arm also drew the hard teacher-token
rows (184 of its 512 samples); R2 has none.

**Hypotheses.** H-K1: output distillation from K128 on the training sources improves on S where
supervised training on the same sources (B01) did not. H-R2: the reference alone at the B01
schedule does not improve on S (the control). H-S3: choosing the teacher by the digit attribute
beats the single teacher. H-M4: mixing both teachers beats either.

**Evaluation rule** (the same three R5 rules and the same reading of "decisive" as B01):

- The last checkpoint of every arm (+128) is generated with BASE in its own lease (cached
  decoder, the batch's own BASE control). The middle checkpoint (+64) is generated and reported
  too, with its paired numbers; the decision reads the last one.
- **Improves on S**: a positive candidate against BASE that, against the generation of S, has
  paired chrF++ not negative in either direction with a positive mean, no row with a worse
  semantic class than S's, and an improved pair on a decisive decision.
- Each arm is reported on its own: the four comparisons of the task. An arm that improves on S is
  a retained component. When more than one improves on S, the R6 current model is the one with
  the largest mean of its two paired deltas against S, and the pairwise results among the
  improving arms are reported next to it. When none improves on S, S stays the R6 current model
  and that is reported as it is.
- The semantic review covers the last checkpoint of every arm against BASE and S, under the
  standards of the R5 ladder; the K128 teacher on the same rows is reported next to every arm.
- The selection is applied by code that is committed before any B02 generation exists.

**Code** (committed on 2026-12-15, before any B02 training batch ran):

- `distill_rows.py` builds the panel and the four schedules: the reference rows (a row carries
  the teacher's distribution where the teacher says the reference), the teacher-token rows
  of the frozen stage panel, `source_has_digit` on every row, and `supervision(arm, ...)` as
  in the table; `schedule` spreads every source about equally per direction (seeded).
- `distill_driver.py` trains one arm (`run_distillation`): the B01 loop with the two terms,
  per update `ce_loss` and `kd_loss` next to the B01 step record, checkpoints at +64 and
  +128 verified by an explicit reload.
- `distill_worker.py` is the run entry: a CPU controller outside the shared lease and a GPU
  worker inside (phases `panel`, `preflight`, `train`, `generate`). The start is a checkpoint
  of the R5 chain or of a B01 arm, checked by hash, training configuration and data manifest,
  and, for a B01 arm, by its arm; the loaded state must reproduce the checkpoint's own probe.
- `queue.sh` (launcher `b02_queue.sh` on the V100) runs the capture, the panel and then, per
  arm, one training segment and the generation of its last and middle checkpoint, each its own
  no-replay batch; `prep` runs the capture and the panel only, so the preparation can start
  while the B01 result model is still being judged.
- `analyze_distill.py` derives the arms (each checkpoint against BASE, against S and against
  every other arm at equal update counts) and `select_distillation.py` applies the rule above
  and reads the four hypotheses from the same facts (`selection.json`). Both were committed at
  4edb49e3, before any B02 generation existed.

Run log:
- The preparation queue (`b02-prep`) was armed at 20:48:14Z on 2026-12-15 (V100 time) to wait
  for the last generation batch of stage B, and re-armed twice while it waited, on corrected
  sources (5f85e478, 10164316, fb1cd21e). A CPU dry run on the real 172 stage rows found one
  more defect before the panel was frozen: a source's reference row and its teacher-token row
  can sit in different pools, which the pool lookup refused (fixed in fb1cd21e).
- Stage B's queue ended at 21:44:23Z; the capture took the lease at 21:44:57Z and failed at
  21:45:22Z on its first row (Attempts). The parser was corrected, checked on real responses
  of the pinned server on the CPU (16 rows, 1,424 positions), and the capture ran again as
  `r38-r6-b02-teacher-logprobs-v2` from 22:00:18Z (source ad9e2219); two launch attempts
  between them failed at start on a wrong working directory (no batch, no lease).
- v2 captured all 110 rows and wrote its cache, then failed writing its raw record file (a
  padding log-probability of -inf is not JSON-compliant) at 22:09:13Z. The 110 captures were
  rebuilt on the CPU with the corrected code: the rebuilt cache is identical to the one v2
  wrote, and the panel and the four schedules build on it. v3 ran from 22:13:01Z (source
  36d226fa) and is `CHAIN_TERMINAL` at 22:21:53Z (532 s). Distillation panel v1 was built on
  the CPU from the same source.
- The queue then stopped on an empty argument (the launcher passed the empty WAIT word on,
  and it was read as an arm name; argparse refused it before any claim, no batch, no lease).
  Fixed in 96020b99. The CPU preflight passed for all four arms against the real panel and
  the start B01@128 (`B02_PREFLIGHT_PASS`: 512 samples each, checkpoints 192 and 256, the
  loaded start reproduces its own probe).
- The arms were launched at 22:27:16Z from source 96020b99 with distillation panel v1
  (`b02-arms`: K1, R2, S3, M4; each one training segment, then the generation of its 256 and
  192 step checkpoint). K1 took the lease at once.
- Evidence of the preparation: `b02/capture/` (the three chain receipts, the worker receipt
  and the redacted record of the 110 teacher outputs: hashes, counts and the mass of the listed
  candidates per position) and `b02/panel/` (the panel preflight with the source hashes of the
  five files it is frozen with).

## B02 result — selective multi-teacher distillation (done 2026-12-16)

**Outcome: no arm improves on S. The R6 current model remains the R5 candidate B01@128
(`5306c37f…`), unchanged.** H-R2 (the reference-only control does not improve on S) is
supported. K1 output distillation, S3 teacher selection by the digit attribute and M4 mixing
both teachers do not improve on S. This is reported as measured; it is not a success against
K128.

### Training
| Arm | Batch | Samples (term sets) | Loss by block of 32 updates | Probe NLL vs BASE: start | at 192 | at 256 |
|---|---|---|---|---|---|---|
| K1 teacher | `r38-r6-b02-k1-teacher-v1` | 512 (distillation 512) | 0.3744, 0.3372, 0.3671, 0.3279 | -5.98% / -10.95% | -5.06% / -8.62% | -5.03% / -8.19% |
| R2 reference | `r38-r6-b02-r2-reference-v1+r38-r6-b02-r2-reference-v2` | 512 (translation 512) | 0.9248, 0.7303, 0.7005, 0.6596 | -5.98% / -10.95% | -8.34% / -14.57% | -8.88% / -14.90% |
| S3 selected | `r38-r6-b02-s3-selected-v1` | 512 (distillation 411, translation 101) | 0.5453, 0.5343, 0.4921, 0.4538 | -5.98% / -10.95% | -6.37% / -11.43% | -6.23% / -11.15% |
| M4 mixed | `r38-r6-b02-m4-mixed-v1` | 512 (distillation 124, distillation+translation 215, translation 173) | 0.6672, 0.5930, 0.5728, 0.5727 | -5.98% / -10.95% | -6.70% / -12.31% | -6.96% / -12.93% |
- K1 teacher: 12736 s of training, 13150 MiB reserved at peak, checkpoint sha256 192 ae8ab42c3805, 256 27745911a155
- R2 reference: 12849 s of training, 13150 MiB reserved at peak, checkpoint sha256 192 246c51890615, 256 fc1b50679796
- S3 selected: 12738 s of training, 13150 MiB reserved at peak, checkpoint sha256 192 b101e4855f4d, 256 981bd367d80b
- M4 mixed: 12938 s of training, 13150 MiB reserved at peak, checkpoint sha256 192 1ce5a9da402d, 256 dd18bc19ec55

### Generation on the fixed 16 rows (paired chrF++, my-zh / zh-my)
| Checkpoint | chrF++ BASE | chrF++ arm | paired vs BASE | improved / worsened / same text vs BASE | paired vs S | improved / worsened / same text vs S | decisive vs S won / lost | classes correct / minor / major | new errors vs BASE | rules 1 / 2 / 3 | improves on S |
|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 teacher @192 | 13.922 / 28.358 | 14.143 / 27.138 | +0.220 / -1.220 | 6 / 3 / 6 | -2.746 / -1.966 | 1 / 8 / 7 | 0 / 0 | - | - | - / - / - | - |
| K1 teacher @256 | 13.922 / 28.358 | 16.366 / 27.655 | +2.444 / -0.703 | 6 / 3 / 7 | -0.523 / -1.449 | 3 / 7 / 6 | 0 / 0 | 9 / 2 / 5 | 0 | no / yes / no | no |
| R2 reference @192 | 13.922 / 28.358 | 16.889 / 28.809 | +2.967 / +0.451 | 9 / 2 / 5 | +0.000 / -0.295 | 2 / 3 / 10 | 0 / 0 | - | - | - / - / - | - |
| R2 reference @256 | 13.922 / 28.358 | 16.811 / 28.894 | +2.889 / +0.535 | 8 / 3 / 5 | -0.078 / -0.211 | 3 / 4 / 9 | 0 / 1 | 9 / 2 / 5 | 0 | yes / yes / yes | no |
| S3 selected @192 | 13.922 / 28.358 | 16.889 / 27.545 | +2.967 / -0.077 | 6 / 2 / 7 | +0.000 / -0.277 | 1 / 3 / 11 | 0 / 0 | - | - | - / - / - | - |
| S3 selected @256 | 13.922 / 28.358 | 16.291 / 27.509 | +2.369 / -0.077 | 5 / 2 / 8 | -0.598 / -0.277 | 1 / 4 / 10 | 0 / 0 | 9 / 2 / 5 | 0 | no / yes / yes | no |
| M4 mixed @192 | 13.922 / 28.358 | 16.811 / 27.498 | +2.889 / -0.860 | 6 / 4 / 6 | -0.078 / -1.606 | 0 / 4 / 12 | 0 / 0 | - | - | - / - / - | - |
| M4 mixed @256 | 13.922 / 28.358 | 16.889 / 28.143 | +2.967 / -0.215 | 7 / 2 / 7 | +0.000 / -0.961 | 1 / 5 / 10 | 0 / 0 | 9 / 2 / 5 | 0 | no / yes / yes | no |

### Decision and reading

- `selection.json`: `improving_arms = []`, `retained_components = []`, `r6_current = S`.
  The last checkpoint of every arm has classes 9 correct / 2 minor / 5 major on the 16
  development rows, with no new semantic error against BASE and no row with a worse class
  than S. These classes do not mean recovery: the same errors persist.
- R2 is a positive candidate against BASE by all three R5 rules, but is below S in both
  directions and therefore cannot be adopted. K1@192 is much worse than its own 256 checkpoint;
  S3's museum row repeats one word to the length cap at both 192 and 256. M4 does not beat
  either single teacher.
- Distillation from the nearly one-hot teacher distribution and from the teacher's own tokens
  does not supply the missing content words. The reference-only arm moves teacher-forced NLL
  further down than the distillation arms, but that does not translate into generation gains.
- The analysis and selection code is `analyze_distill.py` / `select_distillation.py`; the rule
  is unchanged from the B02 design. The evidence is in `b02/arms/` (104 redacted files,
  including all four training chains, eight generation batches, pairwise comparisons, bound
  reviews and the four last-checkpoint checkpoints). Raw evidence is in the Drive archive below.

### Recovery record (host reboot and wrapper attempts)

- R2 v1 stopped after update 230 on the 2026-12-16 host reboot and was reconciled as
  `CHAIN_FAILED_NO_REPLAY` from the boot time and the unreleased lease acquire. R2 v2 resumed
  only the verified 192 checkpoint `246c5189…` and completed at 256 `fc1b5067…`. The analysis
  assembles them as one chain: 256 optimizer steps, 1,024 micro-steps, 79,072 supervised
  tokens, with both checkpoints and their segment identities. Its two generation identities
  are v3, after an earlier v1 grouped-source failure and a v2 controller-path failure; the
  generation-only wrapper (`865cd8fd`) reads normal receipts normally and a verified reload
  only when the interrupted segment has no final receipt. The wrapper's real CPU identity
  checks pass for both v1@192 and v2@256.
- `r38-r6-1-moecheck-v3` is `CHAIN_TERMINAL`: the changed decoder module's grouped MoE path
  is bitwise equal to the pinned forward on the real model. v1 used a controller-only wrapper
  whose worker fell back to the old v4 directory; v2 used a default checkpoint without reload
  evidence. v3 launches the wrapper itself and explicitly uses the final R5 checkpoint at 128.
- Analysis fixes found by real-data dry runs: infer the whole chain's start from the
  continuation receipt instead of zero, retain every verified checkpoint of an interrupted
  chain (d842296b), and accept the distillation panel field of the training receipt
  (00d186b5). The bound-analysis helpers were corrected for the actual `paired-generation-sNNN`
  and `semantic-review-sNNN` filenames; these are not evaluation-rule changes.
- B02 panel v2 was built to authenticate the changed generation worker and has exactly the
  same content hash as v1 (`765fb6ac…`). The final recovery uses the old validated B02 runtime
  and panel v1 plus the new generation-only wrapper, so no additional KV validation is needed.
- `r38-r6-b02-generation-recovery-source.json` records the recovery source: all files are
  byte-identical to the validated B02 source except `interrupted_generate.py`.

### Evidence and archive

- GitHub: `docs/research/r38-r6/b02/arms/` and `docs/research/r38-r6/a01/`; R6 result YAML and
  experience record are updated. Source commits: training 96020b99, analysis d842296b,
  generation wrapper 865cd8fd, MoE d3db2bf9, N03 research ba299a74.
- Google Drive: `MT-Pruning/R38-R6/B02-arms-v1/r38-r6-b02-arms-v1-raw.tar.gz`
  (36,243,335 bytes, sha256 `07295d76266ae7251b74af6238d91e66d88ec5fcf8130efec6ff7e6a13a80e6c`,
  md5 `7795e429d6a6a614bbb27c08fa8090da`, verified against the Drive copy).
- B03 started its reference pass at 07:08:26Z on 2026-12-16 from B01@128 after the gate found
  no arm that could still satisfy the chrF++ part of the improvement rule.

## B03 — translation preference and contrastive margin (designed 2026-12-16, before any run)

Written at 23:20Z on 2026-12-15 (V100 time), while the B02 arms were training: no B03 batch
had run; the code named below existed and its unit tests passed.

**Why now.** The task opens preference research only when plain supervised training and
semantic margin training have reached their benefit ceiling. Supervised training has: the
R5 ladder ended at 256 steps with the 128-step checkpoint as its best, and neither
continuation of the B01 stage moved past it. R5 built no semantic-contrast data (its C03 node
was not run; see `completed_nodes` of the R5 result), and the 120 synthetic candidates of R4
are unadmitted (`DATA_PREPARATION_ONLY_NO_TRAIN_NO_EVAL`). The contrast data therefore comes
from the only admitted training rows, the 110 ALT110 sources.

**Pairs (the preference panel).** One per training source. The chosen translation is the ALT
reference; the rejected one is the reference with one corruption applied by rule
(`scripts/r38_r6/b03/contrast_rows.py`), so that `semantic_difference` and `error_severity`
are known by construction. The rules take a unit or a number error where the text has one;
else one of a time word, an entity or a negation, drawn evenly; else a dropped clause or
particle; else the translation of another training row added as a sentence. The word lists
are a lexicon record that stays on V100 and Drive (sha256 `cb0ebd0d…`); every choice is
seeded from the row's token record, and building twice gives the same panel. Preference
panel v2 (sha256 `5bf84e52…`, built on the CPU from source 8c6c7b4a; v1 holds the same pairs
under the same panel hash, see Attempts) has one pair for each of the 110 sources:

| Category | my-zh | zh-my | The corruption |
|---|---|---|---|
| unit | 7 | 2 | the unit after a digit swapped (year and month, hour and minute, kilometre and metre, dollar and kyat) |
| number | 3 | 13 | the last digit of a number moved one step |
| time | 9 | 3 | a time word replaced (today and tomorrow, first and last, morning and afternoon) |
| entity | 7 | 2 | a role noun replaced (president and prime minister, doctor and nurse, father and mother, city and village) |
| negation | 10 | 26 | a negator removed, or a negation put on the final verb or on a modal |
| omission | 12 | 3 | a clause of the translation dropped |
| addition | 7 | 5 | another training row's translation appended as a sentence |
| grammar | 0 | 1 | a grammatical particle dropped (the only pair of minor severity) |

No model output and no development row is read: the 16 generation rows and the 32 probe rows
are never among the pairs.

**Arms.** All from the R6 current model S after B02, 128 updates (the initial research budget
of the task), the B01 schedule (0.3 × the R5 peak, six warmup updates, cosine), checkpoints
at S+64 and S+128, and 512 forward-and-backward passes each:

| Arm | Code | Training batch | One update | Objective of a sample |
|---|---|---|---|---|
| plain cross-entropy | c1 | `r38-r6-b03-c1-ce-v1` | 4 chosen rows | the mean response cross-entropy |
| contrastive margin | m2 | `r38-r6-b03-m2-margin-v1` | 2 pairs | `CE(chosen) + w · max(0, target − normalized_logP(chosen) + normalized_logP(rejected))`, the formula of the R5 task; `normalized_logP` is the mean token log-probability, `w = 1` |
| DPO | p3 | `r38-r6-b03-p3-dpo-v1` | 2 pairs | `−log σ(β · [(log π(chosen) − log π_ref(chosen)) − (log π(rejected) − log π_ref(rejected))])` with summed token log-probabilities, `β = 0.1` |

Every pair is drawn about equally often (four or five times by the cross-entropy arm, two or
three times by the pair arms, whose other passes go to the rejected twin). One GPU batch
before the arms, `r38-r6-b03-reference-v1`, measures the log-probability of every chosen and
rejected translation under the start model, once.

**Checked for DPO, as the task asks.** Objective: the sigmoid of the reference-relative
difference of the summed log-probabilities, as written above (Rafailov et al., 2023). Length
bias: none is corrected — the sums of translations of different lengths are compared as they
are; 83 of the 110 twins differ from their reference by a word and keep about its length,
and the 15 omission and 12 addition pairs differ in length by a clause or a sentence.
Reference model: the start model S; it is
no second set of weights (the base is frozen and shared) but one more forward pass per
translation, done once in the reference pass and kept as numbers, so a training lease carries
no reference model and no extra memory. The margin arm compares per-token means instead,
which for the omission and addition pairs favours the longer translation; its reading is
limited to the pairs of equal length. SimPO, the reference-free alternative, is not run: it
would save the reference pass (about 20 minutes, once) and add two hyper-parameters that the
budget of the task cannot tune.

**Margin target.** Per direction, the median gap of that direction's pairs under the start
model (the mean log-probability of the chosen translation minus that of its twin), measured
in the reference pass, so that the hinge starts active on half of the pairs of a direction.
The same pass records, per category, how often the start model already ranks the reference
above its corruption: the relative score of the correct and the wrong translation that the
R5 task asks to analyse.

**Evaluation rule (fixed here).** The last checkpoint (S+128) decides for every arm, on the
fixed 16 rows with the cached decoder and its own BASE control.

- An arm *improves on S* under the four parts of the B02 rule, against the generation of S.
- A contrastive arm *stands against the cross-entropy arm* when, at an equal update count, it
  is not negative in either direction with a positive mean, has no row of a worse semantic
  class, and has at least one improved pair on a decisive decision.
- When more than one arm improves on S, the R6 current model is the one with the largest mean
  of its two paired deltas against S; when none does, S stays.
- Reading, in the order the task prescribes. When the margin arm improves on S, the
  contrastive margin is a component of the R6 model (kept over plain cross-entropy only when
  it stands against it). When it does not, semantic margin training has reached its ceiling,
  and only then is the preference arm read: a component when it improves on S and stands
  against the cross-entropy arm; otherwise preference optimization is no default component,
  and the branch closes with that result.
- The last checkpoint of every arm gets the bound semantic review. A teacher-forced margin
  that improves is not a result in itself (R5 task).

**Expectation, written before the run.** Little transfer to the development rows: their
errors are content words that the K64 does not have (garbled loanwords, a wrong body part,
boss as teacher, engagement as contract), not a wrong ordering between a correct and an
incorrect translation that it can already write, and none of the eight categories above is
among them. The experiment decides; a null result closes B03 for this data.

**Code.** `scripts/r38_r6/b03/`: `contrast_rows.py` (the pairs), `pref_rows.py` (the panel
and the schedules), `pref_driver.py` (the reference pass, the objectives, and the training
loop on the skeleton of the B01 stage), `pref_worker.py` (panel, preflight, reference, train
and generate; the controller stays torch-free), `queue.sh`, `analyze_pref.py` (the arms, every
checkpoint against BASE, against S and against the other arms, plus the gaps of training) and
`select_pref.py` (the rule above). Tests in `tests/r38_r6/b03/` (42; the loop is exercised on
a toy model on the V100 CPU, since the Windows host has no torch). The analysis and the
selection were written before any B03 batch ran.

**Checks before any lease (2026-12-16).** Preference panel v2 and the three schedules: 512
passes per arm, every pair five times (cross-entropy) or three times (pair arms). The CPU
preflight of each arm against the real panel and the start B01@128 passes
(`B03_PREFLIGHT_PASS`: checkpoints 192 and 256, the loaded start reproduces its own probe).
The queue runs these preflights again before it asks for the lease.

## B03 result — contrastive margin and bounded DPO (done 2026-12-16)

**Outcome: no arm improves on S. The R6 current model remains the R5 candidate B01@128
(`5306c37f…`), unchanged.** The last-checkpoint rule gives `improving_arms = []`. Contrastive
margin is not a retained component and DPO is not a default component. The numerical zh-my
gain of the margin arm is reported below, but it has zero decisive improvements and is not
promoted by changing the fixed rule.

### Reference pass of the start model

| Batch | sha256 | pairs | margin target my-zh / zh-my (median normalized gap under the start) |
|---|---|---|---|
| `r38-r6-b03-reference-v1` | `c5762c4866b8…` | 110 | +0.9165 / +0.1450 |

Under S, the normalized mean log-probability already prefers the chosen translation on
109/110 pairs (55/55 my-zh, 54/55 zh-my); the summed log-probability prefers it on 105/110.
This leaves little ordering headroom on these constructed pairs and is a boundary of this
experiment, not evidence that the remaining development errors are solved.

### Training (128 updates each, from the same start)

| Arm | Batch | Loss by block of 32 updates | probe NLL vs BASE: before / at 192 / at 256 | pairs active (first half, second half) | mean gap first half / second half |
|---|---|---|---|---|---|---|
| CE plain cross-entropy | `r38-r6-b03-c1-ce-v3` | 0.9248, 0.7303, 0.7005, 0.6596 | -5.98% / -10.95% | -8.34% / -14.57% | -8.88% / -14.90% | n/a / n/a | n/a / n/a |
| M contrastive margin | `r38-r6-b03-m2-margin-v1` | 0.8656, 0.9179, 0.8336, 0.8272 | -5.98% / -10.95% | -6.61% / -12.52% | -6.57% / -13.12% | 49.2% / 49.2% | 0.8492 / 0.7654 |
| D DPO | `r38-r6-b03-p3-dpo-v1` | 0.6857, 0.6453, 0.6176, 0.6155 | -5.98% / -10.95% | -4.89% / -8.38% | -4.08% / -8.03% | 30.5% / 15.6% | 0.8668 / 0.8064 |

- CE: 12,890.01 s of training, 13,150 MiB reserved at peak, checkpoints 192
  `23854a9ffdaa9fe67693c1852c734f1e195f6796637c31c2a9fef88d37b3955b` and 256
  `156655468dc87b80c5f72e91fbbab25ad81cd418a9103bbbc96513883a17db96`.
- Margin: 12,759.88 s, 13,196 MiB, checkpoints 192
  `59e490d60cebb34e1136b9d25d01f3b55eadcdb4998b2c6f91d86ef81f092358` and 256
  `1ed9a74fae24652f70d81ef6665474dcd7a32e34b88a666ad1c3f6720bbc712f`.
- DPO: 12,740.82 s, 13,580 MiB, checkpoints 192
  `facc8bd09f6f0e079e2af3b702b11c3276455d3c8fc02ba208ba7891644df5e2` and 256
  `8e654a2377c5add3cd2de6ff1e98c0c37d37fcc8f5ebf8ac584fcef091c051c5`.

The three arms total 384 updates and 239,820 supervised tokens: 79,072 CE and 80,374 for
each pair arm, including rejected-twin tokens. There are 512 CE chosen-row draws and 256
pairs for each pair arm (1,536 translation passes including the rejected twins). All start
from the same checkpoint and retain 131,072 trainable parameters.

### Generation of the last checkpoint on the fixed 16 rows

Paired chrF++ values are my-zh / zh-my. Every generation batch includes its own BASE control;
the comparison with S uses `r38-r5-b01-generate-v2-s128` and the fixed tie epsilon 0.25.

| Arm | chrF++ BASE | chrF++ arm | paired vs BASE | improved / worsened / same text vs BASE | paired vs S | improved / worsened / same text vs S | decisive vs S won / lost | classes correct / minor / major | new errors vs BASE | improves on S |
|---|---|---|---|---|---|---|---|---|---|---|
| CE plain cross-entropy | 13.922 / 28.358 | 16.811 / 28.894 | +2.889 / +0.535 | 8 / 3 / 5 | -0.078 / -0.211 | 3 / 4 / 9 | 0 / 1 | 9 / 2 / 5 | 0 | no |
| M contrastive margin | 13.922 / 28.358 | 16.889 / 31.526 | +2.967 / +3.168 | 11 / 1 / 4 | +0.000 / +2.422 | 4 / 3 / 9 | 0 / 0 | 9 / 2 / 5 | 0 | no |
| D DPO | 13.922 / 28.358 | 15.068 / 29.306 | +1.146 / +0.948 | 9 / 2 / 5 | -1.821 / +0.202 | 4 / 3 / 9 | 0 / 0 | 9 / 2 / 5 | 0 | no |

### Decision and reading

- CE is positive against BASE but is below S in both directions. It cannot replace S.
- Margin is non-negative against S in both directions and has a positive mean, but its
  `decisive_improvements = 0`; the required decisive-pair condition fails. Against CE it has
  paired deltas +0.078 / +2.633, again with zero decisive improvements, so it does not stand
  against plain CE. Its 31.526 zh-my mean is therefore a development observation, not an
  adopted gain or independent quality claim.
- DPO is negative against S in my-zh (-1.821) and slightly positive in zh-my (+0.202), has no
  decisive improvement, and does not stand against CE (-1.743 / +0.413, zero decisive wins).
  Preference optimization is not a necessary or default component of the R6 model.
- Every last checkpoint has 9 correct / 2 minor / 5 major on the 16 revealed development rows,
  no new semantic error against BASE and no row with a worse class than S. These are persistent
  classes, not recovery of the seven targeted errors. The result is development-only and does
  not establish that R6 matches K128.

### Recovery and analysis record

- CE v1 failed before any update because `run_preference` unconditionally required the
  reference pass. CE v2 failed before any update on grouped-source validation. CE v3 used the
  old validated KV runtime plus the fixed preference driver/worker; it completed normally.
  Preference panel v4 has exactly the v2 content hash
  `5bf84e529706ca060d9c7976381f6551ef71d9be8d4749686d86bdabb58082e5`; no panel or batch
  identity was replayed.
- The first stage summary omitted the numeric preference fields from its redacted step records,
  so the first gap table showed no pair activity. The fields were restored from the V100 step
  records, the summaries recomputed, and `analyze_stage.py` now carries them with a regression
  test (07bc4e56). This changes no generation, semantic review or selection result.
- The table helper was corrected for the two actual comparison shapes: direction-keyed
  `versus_base` and the direct `mean_paired_delta` map of `versus_start`. CE's undefined pair
  gap is shown as `n/a`, not as a measured zero.

### Evidence and archive

- GitHub: `docs/research/r38-r6/b03/arms/` (58 redacted files: actual results, selection,
  bound semantic reviews, pairwise comparisons, training steps, receipts, reference pass,
  preflight and six checkpoints) and the three teacher comparisons in
  `docs/research/r38-r6/a01/`. Experience: `experience/b03-preference-20261216.yaml`.
- Code: fixed preference code 5df213a2 on validated runtime 00d186b5; analysis correction
  07bc4e56. The evidence/result commit is named in the Issue #30 result comment.
- Google Drive: `MT-Pruning/R38-R6/B03-arms-v1/r38-r6-b03-arms-v1-raw.tar.gz`
  (18,866,799 bytes, sha256 `57b0c6b9e873ee081073d27ffd932a83f10d7d4c2c58e65b580aa711c989f2a8`,
  md5 `216a78bca2b26ac8d5f2c0f73db07655`, verified against the Drive copy). It includes the
  actual CE v3 chain, both failed CE attempts, margin, DPO, all generations, the panel,
  reference pass, derived analyses, lexicon and recovery-source records.

## F01 — final comparison (designed 2026-12-16, before any run)

Written at 00:15Z on 2026-12-16 (V100 time), while the B02 arms were training: no F01 batch
had run; the code named below existed and its unit tests passed, and the evaluation rows had
been rebuilt once on the CPU to check the binding.

**Systems.** Original K128 (the Q4_K_M GGUF `5c19d11c…`, through the pinned native
`llama-server` with the frozen greedy protocol of A02); Original K64 (the Q4_K_M GGUF
`a196d5a4…` without adapter, Python cached decoder); R5 best (B01@128, checkpoint
`5306c37f…`, on the same K64); R6 best (whatever the B02 and B03 rules leave as the R6 current
model; the same checkpoint as R5 best when no arm replaced it, and then one generation covers
both). R6 Compressed is not compared because it does not exist: E01 opens only once R6 has
reached the quality gate, and no R6 arm has improved on the R5 candidate so far.

**Rows.** The evaluation-only groups of the R38-R1 research contract (`d21df01a…`) that no R5
or R6 batch trained, probed or selected on: 64 fresh rows and 32 retention rows (22 OmniL2L,
10 TICO19), 48 per direction, `INTERNAL_NONTRAINING_RESEARCH_EVALUATION`, `train_allowed`
false. Every row is rebuilt on the V100 from the pinned public sources and checked against the
contract before anything is generated: the source and the reference by sha256, the prompt
text, the prompt token ids and the native request by their hashes, as `prepare_inputs.py`
bound the calibration and selection rows. Of the TICO19 candidates only the ten bound rows
are read. The contract calls its references "independent LLM research references, not human
gold", tier `LIMITED_INTERNAL_RESEARCH_ONLY`, `formal_qualification: NOT_ESTABLISHED`; F01
inherits that scope and promotes nothing. Not read: native200, FINAL_NEW and #13 (they sit
behind the independent qualification authority) and the unbound TICO19 candidates.

**Generation.** Greedy everywhere. Cap `min(384, max(64, reference tokens + 48))`, the rule
of the development panel with a wider ceiling because the retention references reach 260
tokens; K128 gets the same prompts as token ids and the same cap. K64 and the adapters use
the cached decoder only after a check on this panel's own rows: the full-prefix decoder and
the cached one on the shortest and the longest prompt of each direction (64 steps, with the
adapter and without), admitted only when token-identical or diverging at top-2 ties only. A
generation batch measures BASE in the same lease. A cached run costs about 0.25 s per token,
the native one about 0.07 s.

**Mechanical metrics**, per direction and by group (role fresh or retention; corpus; and
"long", per direction the twelve longest prompts of the 96): chrF++ against the single
reference with the student's scorer for every system; termination (eos, capped); number
fidelity (the digit multiset of the output equals the reference's, among the rows whose
reference has digits); entity fidelity (my-zh only: every Latin-script word of the reference
is in the output, among the rows whose reference has such words); tokens per second. Paired,
every system against every other, row by row: the mean paired chrF++ delta over complete
pairs, improved, worsened, same output; "decisive" (a complete pair, a positive delta, a
first decision above the tie epsilon on both sides) is reported between the student systems
and is unknown against the native run, which has no per-step margins.

**Bound review**, after every system is generated and never before the models are frozen.
For every row and system: a class (correct; minor, meaning kept with wrong or missing
content; major, meaning changed or lost), whether the key facts of the source are kept
(numbers, names, negation, time), and for the Burmese outputs a fluency mark (natural,
awkward, broken). From these: semantic accuracy (the correct share), severe fact error rate
(the major share), key fact retention and Burmese naturalness. The reviewer is the same agent
that authored the reviews of the R5 ladder and keeps their classes; Chinese judgements are
high confidence, Burmese moderate. Every judgement is bound to the row key and to the hash
of the output it describes, and a system whose text is another system's is marked so.

**Domain adaptation** is read by corpus (TICO19 news and encyclopedia against OmniL2L), with
6 and 4 TICO19 rows per direction: a direction, not a statistic. **Model size, inference
memory and throughput** are reported as measured: file sizes of the GGUFs and of the adapter
checkpoint, the reserved memory of the Python path from its receipts, the server properties
of the native run, and tokens per second of both runtimes, which are different runtimes and
not a like-for-like benchmark. Long-document translation is not covered by the accessible
assets; the "long" group is the longest quarter of sentence-level rows.

**Reading.** F01 reports where R6 best stands against K64, K128 and R5 best on rows no
training saw. The goal of R6 (zh↔my matching or exceeding the original K128) is read on the
fresh rows, both directions. If R6 does not reach K128, the gap is reported as measured and
the evaluation rule is not changed. Nothing from F01 flows back into a training run.

**Code.** `scripts/r38_r6/f01/`: `eval_rows.py` (the rows and their binding), `eval_worker.py`
(panel, decoder check, native K128, generation; the controller stays torch-free), `queue.sh`,
`analyze_eval.py` (scores, pairs, model facts; writes one file with text, for the V100 only),
`review_sheet.py` (the sheet the reviewer reads) and `bind_eval_review.py` (binds the authored
review to the redacted records and derives the rates). Tests in `tests/r38_r6/f01/` (29).

**Checks before any lease (2026-12-16).** The panel was built on the CPU from a scratch copy
of the source into a dry-run directory (removed afterwards): 96 rows bound, every hash equal
to the contract, no group shared with a training or development panel. Caps from 64 (34 rows)
to 308; the longest prompt 273 tokens; the longest prompt plus cap 380 of the 2048 native
context. Estimated lease time: the decoder check about 45 minutes, K128 about 15, one
generation with BASE about 70.

## F01 result — independent research evaluation (done 2026-12-16)

**Outcome: R6 does not match or exceed the original K128 on the fresh rows in either
direction.** R6 best is exactly the R5 B01@128 checkpoint; all 96 outputs and all semantic
classes are identical. On fresh rows, K128 leads R6 by paired chrF++ 1.626071 my-zh and
1.112767 zh-my, and has five more correct outputs per direction (with no fresh row where R6
has the better semantic class). This is a measured failure to reach the goal, not a success
under a changed evaluation rule. R6 Compressed was not produced because E01's quality gate is
unmet.

The scope is `LIMITED_INTERNAL_RESEARCH_ONLY`: 64 fresh and 32 retention evaluation rows,
independent LLM research references rather than human gold, and an authored agent review
(Chinese high confidence, Burmese moderate). Formal qualification is not established.
Protected native200, FINAL_NEW and issue-13 assets and unbound TICO19 candidates were not read.

### Quality by direction and group

Values are my-zh / zh-my. Semantic accuracy is the correct share; severe error is the major
share. Burmese counts are natural / awkward / broken. R5 best and R6 best are the same system.

| System | Rows | chrF++ | semantic accuracy | key facts kept | severe error | Burmese natural / awkward / broken |
|---|---|---|---|---|---|---|
| Original K128 | fresh | 26.22 / 38.96 | 84.4% / 90.6% | 100% / 96.9% | 0.0% / 3.1% | 29 / 1 / 2 |
| Original K64 | fresh | 25.48 / 35.52 | 71.9% / 78.1% | 100% / 93.8% | 0.0% / 3.1% | 25 / 5 / 2 |
| R5 best = R6 best | fresh | 24.60 / 37.27 | 68.8% / 75.0% | 100% / 93.8% | 3.1% / 3.1% | 28 / 2 / 2 |
| Original K128 | all 96 | 26.57 / 39.87 | 83.3% / 91.7% | 97.9% / 97.9% | 2.1% / 2.1% | 44 / 2 / 2 |
| Original K64 | all 96 | 24.20 / 37.22 | 68.8% / 77.1% | 95.8% / 89.6% | 4.2% / 6.2% | 37 / 8 / 3 |
| R5 best = R6 best | all 96 | 24.45 / 37.84 | 66.7% / 75.0% | 97.9% / 89.6% | 6.2% / 8.3% | 40 / 5 / 3 |
| Original K128 | long | 26.52 / 41.84 | 91.7% / 100% | 100% / 100% | 0.0% / 0.0% | 12 / 0 / 0 |
| Original K64 | long | 20.90 / 38.38 | 50.0% / 50.0% | 91.7% / 66.7% | 8.3% / 16.7% | 8 / 4 / 0 |
| R5 best = R6 best | long | 23.77 / 37.27 | 50.0% / 50.0% | 100% / 66.7% | 16.7% / 25.0% | 8 / 4 / 0 |

Correct / minor / major on fresh rows is 27 / 5 / 0 my-zh and 29 / 2 / 1 zh-my for K128,
against 22 / 9 / 1 and 24 / 7 / 1 for R6. Across all 96 rows, K128 has 40 / 7 / 1 and
44 / 3 / 1, K64 has 33 / 13 / 2 and 37 / 8 / 3, and R6 has 32 / 13 / 3 and 36 / 8 / 4.
The long group is only the twelve longest sentence-level prompts per direction, not a
long-document evaluation.

### Retention and corpus/domain groups

| System | Role and corpus | Rows my-zh / zh-my | chrF++ my-zh / zh-my | semantic accuracy my-zh / zh-my | severe error my-zh / zh-my |
|---|---|---|---|---|---|
| Original K128 | retention OmniL2L | 10 / 12 | 22.64 / 40.23 | 80.0% / 91.7% | 10.0% / 0.0% |
| Original K64 | retention OmniL2L | 10 / 12 | 19.93 / 40.26 | 80.0% / 100% | 10.0% / 0.0% |
| R5 best = R6 best | retention OmniL2L | 10 / 12 | 20.16 / 38.83 | 80.0% / 100% | 10.0% / 0.0% |
| Original K128 | retention TICO19 | 6 / 4 | 35.00 / 46.09 | 83.3% / 100% | 0.0% / 0.0% |
| Original K64 | retention TICO19 | 6 / 4 | 24.51 / 41.71 | 33.3% / 0.0% | 16.7% / 50.0% |
| R5 best = R6 best | retention TICO19 | 6 / 4 | 30.81 / 39.36 | 33.3% / 0.0% | 16.7% / 75.0% |

The small TICO19 groups (six my-zh and four zh-my rows) show a direction and a domain
weakness, not a statistical estimate. R6's severe TICO19 errors include wrong years and
durations, a wrong curfew extent, and unintelligible medication names. The ordinary retention
OmniL2L classes are strong for both K64 and R6, but that does not close the fresh or TICO19 gap.

### Paired chrF++ and reviewed class comparisons

| Candidate against | Rows | paired chrF++ my-zh | paired chrF++ zh-my | improved / worsened / same output | decisive |
|---|---|---:|---:|---|---|
| K128 against R6 | fresh | +1.626071 | +1.112767 | 37 / 20 / 0 | unknown: native run has no per-step margins |
| K128 against R6 | long | +2.747550 | +4.567271 | 21 / 3 / 0 | unknown |
| R6 against K64 | fresh | -0.883258 | +2.326382 | 23 / 17 / 21 | my-zh 3 / 3, zh-my 7 / 4 won / lost |
| R6 against K64 | long | +2.869478 | -1.108586 | 8 / 10 / 6 | my-zh 2 / 1, zh-my 0 / 2 won / lost |
| R6 against R5 | all 96 | +0.000000 | +0.000000 | 0 / 0 / 96 | 0 / 0 |

K128 has a better reviewed class than R6 on 5 / 27 / 0 (better / same / worse) fresh my-zh
rows and 5 / 27 / 0 fresh zh-my rows. On long rows the comparisons are 5 / 7 / 0 and
6 / 6 / 0. K128 also wins the paired chrF++ comparison on long rows by 2.747550 my-zh and
4.567271 zh-my. R6's mechanical improvement over K64 in fresh zh-my does not become a win
against K128 and does not imply better semantic classes.

The bound review has 15 listed disagreements with mechanical digit facts. Four are correct
K128 TICO19 outputs whose digit script/format differs mechanically from the reference. The
others are major semantic errors even though digits happen to match; fruit, animal, organ,
and event errors are not made safe by correct numbers. Latin-entity flags likewise penalize
some correct Chinese name translations and are reported separately from reviewed entity
meaning. The complete disagreements are retained in `semantic-review.json`.

### Model size, memory, termination and throughput

| System | Size (bytes) | Runtime | Reserved memory | Seconds on 96 rows | tokens/s my-zh / zh-my |
|---|---|---|---|---:|---|
| Original K128 | 18,236,702,240 | pinned native llama.cpp, greedy | not measured by the Python receipt; server props retained | 400 | 24.12 / 24.24 |
| Original K64 | 11,294,002,976 | Python cached decoder, validated on panel v3 | 13,116 MiB | 2,198 | 2.51 / 3.03 |
| R5 best = R6 best | 11,294,002,976 + 1,632,560 | same K64 plus B01@128 | 13,116 MiB | 2,160 | 2.49 / 3.02 |

These runtimes are not a like-for-like speed benchmark. Kvcheck v4 separately used 13,108 MiB
and proved 4/4 token-identical rows for BASE and B01, with no divergences and 44 logit probes.
K128 had two capped zh-my outputs and K64/R5 three; no my-zh output was capped. The review
distinguishes semantically complete capped text from text truncated mid-word.

### Recovery and analysis record

- A stale waiter used a nonexistent DPO receipt name and never started a job. Kvcheck v1 failed
  on the missing `full/` parent (fixed in 1ef3dccf); v2 failed the grouped-source guard. V3's
  real check passed but its receipt lacked `kv_generate_sha256` (fixed in 29b3cbb0). V4 is the
  terminal check used here. No failed identity was replayed.
- Panel v1/v2/v3 have exactly the same 96-row content hash
  `fa7fc5983cdd2735e39afc3f1662764aeee47b6b44d5210a6e06f27eed32735f`; each new version only
  authenticates the corrected source. Recovery source v2 is the validated d8c8bf03 runtime plus
  the two F01 fixes, recorded in `f01-recovery-source-v2.json`.
- Derived v1 computed the mechanical scores but overwrote row records with their count. Derived
  v2 preserves the records and adds `row_count` (6cff1bde), with exactly the same scores. A
  review-sheet placeholder error was fixed in 6b5a2abe before any judgment was authored.
- All 32 F01 tests pass. The authored review covers all 256 unique outputs; 128 identical-output
  links (including R6=R5) were bound by text hash. No semantic class was inferred from a link.

### Evidence and archive

- GitHub: `docs/research/r38-r6/f01/` (12 redacted files): panel preflight, kvcheck report and
  receipts, K128 receipt and server props, student generation receipt, mechanical results,
  bound semantic review and recovery-source record. Experience:
  `experience/f01-independent-evaluation-20261216.yaml`.
- Google Drive: `MT-Pruning/R38-R6/F01-v1/r38-r6-f01-v1-raw.tar.gz`
  (4,833,788 bytes, sha256 `c0deb6f3a18aa5836c585f9099f2cf6907d8cc09e6eda3b18534c666e2dc799f`,
  md5 `316b38ea62307fc5e655c95a145dc918`, verified against the Drive copy). It includes all
  panel/check attempts, K128 and student generation, both derived versions, the authored
  judgments and mark chunks, and recovery manifests. Raw text and token-level records remain
  only in this V100/Drive evidence path.

## A02 — original K128 teacher panel (done 2026-12-15)

One no-replay batch, `r38-r6-a02-teacher-v1`, script `scripts/r38_r6/a02/teacher_panel.py`.

| Item | Value |
|---|---|
| Teacher | Original K128, Q4_K_M GGUF `5c19d11c…fab619` (the F16 K128 no longer exists) |
| Runtime | Pinned native `llama-server` `cf2b8861…86972f`, frozen greedy protocol `f1e766db…6be383b4` (token-id prompts, `cache_prompt` off, raw server-log token evidence) |
| Profile | `--n-gpu-layers 99 --n-cpu-moe 40 --ctx-size 2048 --batch-size 512 --threads 16 --parallel 1 --cache-type-k/v f16 --no-warmup --temp 0 --top-k 1 --top-p 1 --seed 0 --n-predict 640` |
| Rows | The 32 development probe prompts (the student's cap rule) and the 110 unique ALT110 training prompts (cap `min(640, reference + 64)`) |
| Outputs | `teacher-panel-v100-only.json` (tokens and text), `teacher-panel.json` (hashes and metrics only), per-request raw captures, `worker_receipt.json` |
| Scoring | Development rows only, with the student's chrF++ implementation; diagnostic, never trained on |
| Lease | `mt-r38r6-a02-local`, at most 120 minutes, released with the batch |

Training-row outputs are the K128 distillation material for B02. Development outputs are
diagnostic only. Raw text stays on V100 and in the Drive research space.

Preflight on V100 (2026-12-15): `A02_PREFLIGHT_PASS`, 32 development rows (16 per
direction), 110 training rows (55 per direction), longest prompt plus cap 317 of 2048.

`scripts/r38_r6/a02/run_teacher.sh` waits for the receipt of the R5 128-step generation
batch and then starts the controller, retrying only while the GPU or the shared locks are
busy. The waiter runs as the user unit `a02-teacher-waiter-v1`: the shared lease counts
every active unit named `rNN-…` as running MT work and refuses new batches while one is
active, so a waiter must not carry such a name. The first waiter (`r6-a02-teacher-waiter-v1`,
armed 08:58Z) did; it was stopped and re-armed at 09:38Z before any batch had asked for the
lease.

## Attempts

| Batch | Stage | Error | GPU use | Resolution |
|---|---|---|---|---|
| (no batch) | B02 analysis, dry run on the finished K1 arm (2026-12-16, CPU) | `KeyError: 'stage_panel_sha256'`: the arm summary read the stage's receipt field, and a distillation receipt names its panel `b02_panel_sha256` | none: CPU only; the dry-run directory was removed and built again | The field is a parameter of `analyze_stage.arm` (00d186b5); a toy batch on disk locks the three cases; the dry run then passed on the real K1 batches |
| `r38-r6-b03-c1-ce-v1` | First plain-CE training after the reference pass (2026-12-16, source 00d186b5) | `TypeError: 'NoneType' object is not subscriptable` because `run_preference` required the reference pass even for plain CE; no update ran | `CHAIN_FAILED_NO_REPLAY`, no checkpoint and no training output | CE is allowed to pass `reference=None` (c98ec8dc); pair objectives still require it. Preference panel v4 has the same content hash as v2, and CE v3 runs from S |
| `r38-r6-b03-c1-ce-v2` | CE after the first reference fix (2026-12-16, source 5df213a2) | `grouped expert path validation does not cover this source and model`: the new KV hash did not match the old grouped report, before any update | `CHAIN_FAILED_NO_REPLAY`, no checkpoint and no training output | CE v3 uses the old validated KV runtime and the fixed preference code (`b03-recovery-source.json`); panel v4's content hash is unchanged |
| `r38-r6-b02-teacher-logprobs-v1` | First capture of the K128 distributions (lease 21:44:57Z, source fb1cd21e) | `the server returned no probability for every generated token` on row 0 after 20 s of GPU work: the pinned llama-server keeps a generated token out of `completion_probabilities` when the text is incomplete UTF-8 after it (40 of the 82 tokens of that row); the capture required one entry per token. A CPU probe before the run had hit a row without such tokens | 20.7 s, no cache written, `CHAIN_FAILED_NO_REPLAY`; the identity is spent and its directory stays on V100 | Entries are aligned to token positions and a position the server leaves out carries the teacher's token alone (904baa9b); the parser was checked on 16 real rows on the CPU; rerun as `r38-r6-b02-teacher-logprobs-v2` |
| `r38-r6-b02-teacher-logprobs-v2` | Second capture of the K128 distributions (lease 22:00:18Z, source ad9e2219) | All 110 rows captured and the cache written; the batch then failed writing `teacher-logprobs-v100-only.json`: `Out of range float values are not JSON compliant: -inf` (the padding of positions without a distribution) | 532 s of lease, `CHAIN_FAILED_NO_REPLAY`; the identity is spent, its directory and the 110 captures stay on V100 | Padding is `None` (no mass); the per-row record and the cache with its summary are functions and were checked on the 110 saved captures on the CPU (36d226fa); rerun as `r38-r6-b02-teacher-logprobs-v3`, `CHAIN_TERMINAL` |
| (no batch) | Arms queue after the panel (22:22Z) | The launcher passed the empty WAIT argument on and the queue read it as an arm name: `distill_worker.py controller: error: argument --arm: expected one argument` | none: argparse stopped the controller before any claim | The launcher drops the WAIT from its tail, the queue skips empty words and refuses an unknown arm before any job (96020b99) |
| `r38-r6-b03-panel-v1` | Preference panel on the CPU, then the preflights of the three arms (2026-12-16, source 7b5d3cdf) | The panel built; its preflight crashed in the worker (`b01_driver` not imported in `preflight`, a `NameError`), caught by the real-data CPU check before any lease | none: CPU only | Import added (8c6c7b4a). The panel pins the hashes of its sources, so it was built again as v2: the same 110 pairs under the same panel hash; the preflights pass |
| `r38-r6-a02-teacher-v1` | CPU preflight before any lease (source `04d35a5d`) | The preflight mode fell through into the worker and created an empty batch directory before the lease guard stopped it (`shared lease held by another batch`) | none: no controller claim, no lease request, no lease-history record | Fixed in `d9076aac` (the preflight returns); the never-claimed directory was removed and its error log kept on V100 as `r38-r6-a02-teacher-v1.preflight-bug-20261215.worker_error.log` |
| (no batch) | F01 waiter after B03 (2026-12-16) | The waiter watched the nonexistent receipt `r38-r6-b03-generate-v1-p3-dpo-s256.chain_receipt.json`; the completed identity is `r38-r6-b03-generate-v1-p3-s256` | none: 8 h 42 min of waiting, no F01 preflight, claim or generation | Only the waiter was restarted with the completed receipt path; panel, source, checkpoint and stage identities were unchanged |
| `r38-r6-f01-kvcheck-v1` | First F01 decoder check (11:55:05Z, source d8c8bf03) | `generate_panel` could not create `full/BASE` because its parent `full/` did not exist | rc 4 after 19 s, `CHAIN_FAILED_NO_REPLAY`, no full-prefix or cached output | Create the parent explicitly, with a regression test (1ef3dccf); run a new v2 identity, never replay v1 |
| `r38-r6-f01-kvcheck-v2` | F01 decoder check on panel v2 (12:05:34Z, source 1ef3dccf) | `grouped expert path validation does not cover this source and model`: the newer source carries the changed R6.1 decoder, before any full-prefix generation | rc 4 after 18 s, `CHAIN_FAILED_NO_REPLAY`, no generation output | New v3 on `r38-r5-b01-source-f01-recovery-v1`: the validated d8c8bf03 runtime plus only the F01 fix and test from 1ef3dccf, recorded in `f01-recovery-source.json`; panel v2's source hashes and content are unchanged |
| `r38-r6-f01-kvcheck-v3` | F01 decoder check on the validated recovery runtime (12:08:22Z) | The real check passed (`KV_CACHE_TOKEN_IDENTICAL_ON_PANEL`, 4/4 rows for each arm, no divergences, 44 logit probes), then receipt construction raised `KeyError: 'kv_generate_sha256'`: the validator report did not contain that field | `CHAIN_FAILED_NO_REPLAY` after the measurements; `kvcheck.json` is preserved, but no worker receipt or terminal chain | Hash the validated module directly into the report and receipt, with a completion-path regression test (29b3cbb0). Recovery source v2 and panel v3 bind the fix with unchanged row content; run v4, never replay v3 |
| `r38-r6-f01-kvcheck-v4` | Corrected F01 decoder check on panel v3 (12:27:29Z, source 29b3cbb0) | None: `KV_CACHE_TOKEN_IDENTICAL_ON_PANEL`, 4/4 rows for BASE and B01, no divergences, 44 logit probes | `CHAIN_TERMINAL` at 12:39:45Z after 735.3 s; 13,108 MiB reserved; worker receipt `6c7f1803…`, report `682e9873…`, module `bd791fce…` | The corrected report and receipt bind one another and the validated module. K128 and the shared R5/R6 generation can now run |
| `r38-r6-f01-panel-v2` | Source authentication for the F01 fix (CPU) | The first new source archive had CRLF shell/text files: Bash rejected the queue, panel v1 rejected the changed source hashes and the contract pin rejected the JSON bytes. The first panel-v2 build then found the unpinned CUDA-venv tokenizer versions | none: no v2 controller claim or batch directory; panel builds stopped before creating their output | Normalize text files to LF, verify the unchanged row builder and contract against the validated source, and build with the existing voxcpm runtime (numpy 2.2.6, tokenizers 0.22.2, transformers 5.12.1). Panel v2 has exactly the v1 content hash `fa7fc598…` and binds the fixed eval-worker source |
| `r38-r6-f01-derived-v1` | First mechanical analysis on V100 CPU | Scores were computed, but `rows=len(rows)` overwrote the derived row-record list with an integer, so the review binder and skeleton could not consume it | CPU only; the malformed derived directory is preserved | Store `row_count` separately and preserve the list (6cff1bde). Derived v2 has exactly the same scores and is the analysis used for review |
| (no batch) | First F01 review-sheet call (CPU) | The header had one extra format placeholder and stopped before printing a row | none: no judgment had been authored | Factor and test `header()` (6b5a2abe); all 96 rows were then printed and all 256 unique outputs reviewed |
