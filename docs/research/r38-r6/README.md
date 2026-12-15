# R38-R6 — Error-Driven Model Specialization and Evolution

Status: PREPARING. Parent issue #30; predecessor R38-R5 (`docs/research/r38-r5`).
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

## State (2026-12-15)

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

## A03 / B01 — continued fine-tuning of the R5 best model (stage A done 2026-12-16, stage B running)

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

## B02 — selective multi-teacher distillation (designed 2026-12-15, before any run)

Written at 20:28Z on 2026-12-15 (V100 time), while A2 was in its 9th update: no B02 batch had
run and only the code named below existed.

**Starting point S**: the result model of B01 under the rule above — the R5 candidate B01@128
when no arm improves on it, otherwise the last checkpoint of the reported arm.

**Teachers.** Two, on the same 110 ALT110 training sources: the human reference (ALT), and the
original K128, whose greedy output for every training prompt is captured once together with
its distribution over the top-8 tokens at every position (`scripts/r38_r6/b02/teacher_logprobs.py`,
batch `r38-r6-b02-teacher-logprobs-v1`; no development row is requested). The rows of the
sources where the teacher differs from the reference are the teacher-token rows of the frozen
stage panel v1 (the same 172 token records); a row that carries the teacher's tokens also
carries that distribution.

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

Run log: the preparation queue (`b02-prep`) was armed at 20:48:14Z on 2026-12-15 (V100
time), waiting for the last generation batch of stage B; it takes the lease for the capture
from source 5f85e478 and then builds distillation panel v1 on the CPU.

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
| `r38-r6-a02-teacher-v1` | CPU preflight before any lease (source `04d35a5d`) | The preflight mode fell through into the worker and created an empty batch directory before the lease guard stopped it (`shared lease held by another batch`) | none: no controller claim, no lease request, no lease-history record | Fixed in `d9076aac` (the preflight returns); the never-claimed directory was removed and its error log kept on V100 as `r38-r6-a02-teacher-v1.preflight-bug-20261215.worker_error.log` |
