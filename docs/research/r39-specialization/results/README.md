# R39-DENSE-R1 results

One directory per node of the [Task DAG](../task-dag.json); `receipt.json` is the artifact the DAG names.
A receipt is written once and never overwritten: a node that runs again writes another file and the
earlier one stays, under a name that says what it was. Receipts hold hashes, counts and references
only; raw text, token ids and model weights stay in the cache of the host that produced them (the
V100, `cc@192.168.100.200`, unless a receipt says otherwise).

A status here is the state of one node under the rule of the DAG README: `PASS`, `COMPLETE_NEGATIVE`,
`BLOCKED`, `FAILED_TECHNICAL` or `SKIPPED_CONDITION`. A terminal state means the node is disposed of,
not that it succeeded. Nothing on this page is a model adoption, a gate of the pruning line or an
independent quality qualification.

The table and the sections below it are the first round as it closed on 2026-12-20. The resume of 2026-12-20/21 and
the multi-teacher increment follow them under **Resume**: the table that opens the resume is the state that counts
now (K03 and X01 wait on a route that opened on the resume, and the closing of the resume is `BLOCKED`).

| Node | Status | Artifact | Code commit | Run |
|---|---|---|---|---|
| R00 | PASS | [R00/receipt.json](R00/receipt.json) | `287c9469` | V100, 2026-12-20 10:18Z |
| D01 | PASS | [D01/receipt.json](D01/receipt.json) | `49ea1592` | V100, 2026-12-20 10:34Z |
| D02 | PASS | [D02/receipt.json](D02/receipt.json) | `03ee3bbf` | V100, 2026-12-20 10:42Z |
| D03 | PASS | [D03/receipt.json](D03/receipt.json) | `33deba4b` | V100, 2026-12-20 11:19Z |
| P01 | PASS | [P01/receipt.json](P01/receipt.json) | `b63f9164` | V100, 2026-12-20 14:07 |
| P02 | PASS | [P02/receipt.json](P02/receipt.json) | `09752858` | V100, 2026-12-20 14:14 |
| F01 | COMPLETE_NEGATIVE | [F01/receipt.json](F01/receipt.json) | `c0f68984` | V100, 2026-12-20 14:29 |
| F02 | COMPLETE_NEGATIVE | [F02/receipt.json](F02/receipt.json) | `16bec250` | V100, 2026-12-20 17:43 |
| K01 | BLOCKED | [K01/receipt.json](K01/receipt.json) | `b857a72f` | V100, 2026-12-20 17:51 |
| K02 | SKIPPED_CONDITION | [K02/receipt.json](K02/receipt.json) | `1c78ba18` | V100, 2026-12-20 17:49 |
| K03 | SKIPPED_CONDITION | [K03/receipt.json](K03/receipt.json) | `1c78ba18` | V100, 2026-12-20 17:49 |
| E01 | PASS | [E01/receipt.json](E01/receipt.json) | `c7808684` | V100, 2026-12-20 15:15 |
| E02 | COMPLETE_NEGATIVE | [E02/receipt.json](E02/receipt.json) | `af4e944b` | V100, 2026-12-20 18:45 |
| L01 | NOT_RUN | — | — | not reached in this round |
| L02 | SKIPPED_CONDITION | [L02/receipt.json](L02/receipt.json) | `1c78ba18` | V100, 2026-12-20 17:49 |
| X01 | COMPLETE_NEGATIVE | [X01/receipt.json](X01/receipt.json) | `af4e944b` | V100, 2026-12-20 18:45 |
| Q01 | SKIPPED_CONDITION | [Q01/receipt.json](Q01/receipt.json) | `af4e944b` | V100, 2026-12-20 18:45 |
| Q02 | SKIPPED_CONDITION | [Q02/receipt.json](Q02/receipt.json) | `af4e944b` | V100, 2026-12-20 18:45 |
| Z01 | PASS | [Z01/receipt.json](Z01/receipt.json) | `51d407c5` | V100, 2026-12-20 18:47 |

## R00 — binding

The receipt was read when the node ran: the remote tips (GitHub), the worktree, the five Task Pack
files against the planning commit, `check_dag.py`, the pinned standard against the published `main`
of the ADS repository, and the V100 in place (GPU, #27 lease, disk, memory, the three interpreters
that matter, the model files). What only a document states is cited by identity.

Two earlier attempts are kept as they were written, both `BLOCKED`:

- `attempt-1-blocked-90117549.json` — the probe stopped on the memory figure of `/proc/meminfo`
  (the value carries its `kB` unit) and GitHub reset the one `ls-remote`; neither the V100 nor the
  remote tips were read.
- `attempt-2-blocked-5886dbdf.json` — every reading held except one: the node counted its own two
  preparation units (weights and environment, no GPU and no lease) as a conflicting wave.

## D01 — recovery of the historical data

Every file the inventory lists was hashed where it was copied from its Drive directory (each
directory read by id) and compared with the sha256 the inventory recorded; the Drive id of the file
was compared with the id the inventory lists. Then the manifest of each batch was read against its
shards, the rows of each track were flattened to the items a later node addresses by id, the review
chains v2, v3 and v3.1 were applied by id, and the mechanical checks ran.

| | zh-my | my-zh | note |
|---|---:|---:|---|
| FT qualified candidates | 1660 | 1706 | 89 more stay isolated as uncertain (92 self-flagged, 3 lifted by a review); 45 are isolated because the two sides disagree on digits |
| E2 examples qualified | 1797 | 1800 | 3 stay uncertain by a v3 patch |
| E3 cases that are pairs | 200 | 200 | 400 more carry a gating label and no translation (181 ABSTAIN, 199 REJECT, 20 ACCEPT) |
| L variants qualified | 400 | 400 | 400 groups, each kept whole |
| E1 documents | 3500 | — | all 12195 candidate spans occur in their text |
| E4 dictionary | 1140 | — | the entities whose Chinese name is verified; 28860 unverified names are not in it |

Identity of the 145 listings: 136 verified, 6 verified under another name (the five E4-005 files
as they were fixed, one of them listed twice), 1 reconstructed from its two parts (E4-004
`aliases-004`, missing from the Drive as one file; the joined bytes hash to the listed sha256),
1 mismatch (`E4/aliases-003.jsonl`, 8006261 bytes listed against 7465667 on the Drive: identity
still unresolved, as the inventory said) and 1 missing (`E4/translation-examples-005.jsonl` as the
original manifest lists it). Every FT, E1, E2, E3, L and review file is verified. All three review
manifests record `training_admission_claimed: false`.

The effective records (with the text) are written once on the V100 under
`/home/cc/.cache/mt-pruning/r39-r1-data/d01-v2/`; the receipt holds their sha256 and row counts.

`attempt-1-e3-cases-misclassified-f9bec121.json` is the first run, kept as written: it read the
400 E3 cases without a translation as failed pairs.

What D01 does not establish: the fidelity of any pair. The reviews are generated; a qualified
candidate is structurally sound and carries no recorded doubt.

## D02 — import of the first Wave01 snapshot

The 14 shards of the frozen snapshot (`wave01-snapshot.json`, blob `f705a842`) were identified by
the sha256, the bytes and the row count their manifests declared; the Drive id of each file is the
id the snapshot lists. No row problem and no family problem: ids are unique over the snapshot, each
sense family has its three records, each gating family one ACCEPT, one REJECT and one ABSTAIN, each
minimal pair its variants A and B, and every aligned, affected or visible span occurs in its text.

| Track | Candidates | Trainable pairs | Other | Role in this batch |
|---|---:|---:|---|---|
| B1 aligned fragments | 250 | 248 | 2 uncertain | Engram spans |
| B2 targeted FT | 250 | 249 | 1 uncertain | SFT |
| B3 disambiguation | 120 (40 families) | 120 | — | disambiguation |
| B4 gating | 120 (40 families) | 0 | 120 gating cases | prefix gating |
| B5 minimal pairs | 128 (64 families) | 127 | 1 uncertain | Loop |
| B6 entity context | 120 | 120 | — | SFT, entity names |
| Total | 988 | 864 | 4 uncertain, 120 gating cases | |

Gemini kept generating after the snapshot: 11 more shard files (980 rows: B1 350, B2 650, B6 80)
are listed in the receipt as later files. They are not part of this snapshot, which is not
rewritten; a later snapshot would be frozen and checked the same way before any use.

The rows are written once on the V100 under `/home/cc/.cache/mt-pruning/r39-r1-data/d02/`; the
receipt holds their sha256 and row counts. Fidelity and the truth of the sense and gating labels
are not established here: the check is structure and spans.

## D03 — the unified dataset

Every file D01 and D02 wrote was read back and checked against the sha256 its receipt recorded.
The rows were pooled by the use the plan gives them, grouped, deduplicated and split by group
(`R39-DENSE-R1-D03-v1`, a hash of the group label: fit below 800 of 1000, cal below 900, dev_probe
above). A group joins a record or sense family, a unified lineage group of the reviews, an entity
lineage of the E4 dictionary, the same entity, the two directions of one pair, the same text and
near-duplicates under the rule of R7. The dev split of this dataset is frozen here; it is not the
registered panel dev192.

| Pool | Rows | fit zh-my | fit my-zh | cal | dev_probe | Groups |
|---|---:|---:|---:|---:|---:|---:|
| SFT (FT, B2, B6) | 3735 | 1461 | 1510 | 360 | 404 | 3669 |
| Loop (L, B5) | 927 | 388 | 359 | 98 | 82 | 464 |
| Engram (E1 documents) | 3500 | 2791 | — | 344 | 365 | |
| Engram (E2, B1, B3, E3 pairs) | 4365 | 1759 | 1780 | 387 | 439 | |
| Engram (E3 and B4 gating cases) | 520 | 214 | 210 | 41 | 55 | |

The SFT fit pairs come from FT (1303 and 1359), B2 (105 and 97) and B6 (53 and 54). No group
crosses a role and no text lies in two groups (checked on the result, no fault). 9341 groups in
all, the largest of 7 rows; 16 groups reach across tracks.

| Removal or control | Result |
|---|---|
| Exact duplicates inside a track and direction | 0 |
| Near-duplicate links inside the dataset | 494 on the Burmese side, 160 on the Chinese side |
| Groups matching a protected text (600 R7 training rows and 192 dev192 rows, 1584 texts) | 0 |
| Control of the isolation index: 1328 protected texts with one character changed | 1328 found |

The ALT-derived 600 rows of the R7 training archive are in the isolation index and in no pool.

The tokens of the SFT fit pairs, from the tokenizer and chat template of each model:

| | 1.8B zh-my | 1.8B my-zh | 7B zh-my | 7B my-zh |
|---|---:|---:|---:|---:|
| Prompt tokens | 71240 | 250937 | 78033 | 392222 |
| Supervised tokens (translation and end token) | 316033 | 30268 | 528231 | 32081 |
| Burmese tokens per character / Chinese tokens per character | 1.16 / 0.59 | | 1.94 / 0.63 | |
| Sequence length: median, p90, longest | 203, 533, 936 | 159, 314, 626 | 317, 839, 1488 | 238, 486, 947 |
| Rows over 1024 tokens | 0 | 0 | 75 | 0 |

- The assistant turn is the translation followed by the end token for all 9067 rows with a target
  under both tokenizers. The template of the 1.8B appends one holder token (120026) after the end
  token of a complete conversation; it is kept apart as `tail_ids` and is not supervised.
- Burmese costs about twice the tokens of Chinese per character, and the Burmese side of a pair is
  several times longer in characters. The 7B tokenizer spends about 1.7 times the tokens of the 1.8B
  on Burmese and about the same on Chinese.
- Length is counted against 1024 and applied by the training node; no row was taken out here.
  Over the whole dataset (13047 rows) the 7B has 430 rows over 1024 (326 E1 documents, 104 FT
  pairs) and the 1.8B one.

`attempt-1-turn-check-and-length-removal-38c3e235.json` is the first run, kept as written: it read
the 1.8B turn as differing on every row (the template tail), took 430 rows out of the dataset for
length under either tokenizer, 104 of them SFT pairs the 1.8B can train, and counted tokens over
rows it had taken out.

The dataset is written once on the V100 under `/home/cc/.cache/mt-pruning/r39-r1-data/d03-v2/`
(`rows.jsonl`, `tokens-hy-mt3-1.8b.jsonl`, `tokens-hy-mt3-7b.jsonl`); the receipt holds their sha256
and row counts.

What D03 does not establish: the fidelity of any row, a semantic grouping beyond what is recorded,
and any independent evaluation set (none exists until Q01 has one constructed, isolated and sealed).

## P01 — the dense baselines

Both dense models were loaded from their HF weights on the V100 and read dev192 under a generation
budget registered before any generation (`budget.json` `973a3ade`, commit `19a04c49`):
`max_new_tokens = min(1536, 64 + slope x source tokens)`, the slope twice the largest length ratio of
the D03 fit pairs, rounded up (1.8B: zh-my 32, my-zh 1; 7B: zh-my 48, my-zh 1). On dev192 the zh-my
budget is 256 to 960 tokens for the 1.8B and 352 to 1408 for the 7B. Both HF arms end no row at the
budget, where the native arms D18Q8, D7Q8 and D7Q4 end 10, 27 and 27 rows at their cap.

| Model and runtime | zh-my sentence mean / corpus chrF++ | native | my-zh sentence mean / corpus | native | Speed |
|---|---:|---:|---:|---:|---|
| Hy-MT3-1.8B, HF float16 | 32.710 / 32.632 | 32.536 | 21.294 / 20.453 | 21.304 | 28.9 tokens a second |
| Hy-MT3-7B, HF NF4 with float16 compute | 30.904 / 31.083 | 30.637 | 21.629 / 18.676 | 21.389 | about 16.5 tokens a second; 192 rows in 20.3 minutes |

The native numbers are those R39-D01 published; the HF arms and the native arms are different
runtimes and, for the 7B, different precisions, so the differences are read and not paired.

Identity: the weights of both models were verified file by file against the HF pinned revisions
(1.8B `model.safetensors` `60f9eeed`, 3,582,220,562 bytes; 7B four shards `329711b5`, `2efc09e6`,
`047b5334`, `9ce6de4c`, 15,009,178,048 bytes), the tokenizers are byte for byte those R39-D01 used,
and the three GGUF arms and the native runtime were checked against fixed hashes.

- `attempt-1-union-of-both-capacities-4ac1a54ff1a7.json` is the first reading of the identity, kept
  as written: it asked each capacity for the files of the other and marked them missing.
- The download of the 7B is recorded in the issue: the connection reset several times and the
  builder deleted one complete shard on a truncated directory listing and downloaded it again; the
  18 files were verified in the end.

What P01 does not establish: any quality beyond the exposed dev192, and any pairing with the native
arms.

## P02 — the fine-tuning paths

Three real optimizer steps on each capacity, then the adapters switched off and reloaded:

| Path | Loss over the three steps | Trainable parameters | Peak | Off and reload |
|---|---|---:|---:|---|
| 1.8B float16, LoRA r16 on the attention projections | 0.481, 0.378, 0.290 | 6,815,744 | 5,802 MiB | equal to the base token for token |
| 7B NF4, QLoRA r16 on the attention projections | 0.238, 0.204, 0.169 | 13,631,488 | 10,499 MiB | equal to the base token for token |

Two environment facts are part of the receipt:

- bitsandbytes 0.45.5 in the environment was below what transformers 5.24.1 asks (0.46.1); it was
  raised to 0.46.1, the only package changed; the freeze before and after is kept on the V100.
- The first 7B smoke compared a base loaded for inference with the base as the training path holds
  it (the preparation peft asks of a k-bit model casts every parameter that is not quantized to
  float32): the largest logit difference was 0.97 with 347 of 348 argmax equal. Under the same
  preparation the reload is exact; the inference preparation is read apart.
  `attempt-1-7b-not-run-5d0acf293aa0.json` and the first 7B worker receipt are kept as written.

## F01 — SFT of the 1.8B

The SFT fit pairs of D03 (zh-my 1461, my-zh 1510), 360 cal rows to select the checkpoint, LoRA r16
on the attention projections, both directions in every step, 8 rows a direction. Three plans were
registered before their training; none passed the development gate.

| Plan and candidate | Screen-64, sentence-mean difference (zh-my / my-zh) | dev192, sentence mean (zh-my / my-zh) | dev192, corpus level | Where it stopped |
|---|---:|---:|---:|---|
| `plan-attention-micro4.json`: loss over the supervised tokens | +2.39 / +0.95 | +3.07 / −0.23 | +3.29 / −0.05 | mechanical step on dev192 |
| `plan-attention-direction.json`: both directions weighed alike | +1.52 / +1.57 | +2.73 / +0.44 | +3.12 / +0.44 | passed both steps of the mechanical gate |
| `plan-attention-direction-mild.json`: one epoch, lr 5e-5 | +3.34 / +0.13 | +3.36 / +0.05 | +3.89 / −2.26 | mechanical step on dev192 (my-zh corpus) |

The second candidate passed the mechanical step on both sets (dev192 zh-my +2.73 in [+1.02, +4.38],
my-zh +0.44 in [−1.52, +2.41], no row at the budget in either direction) and failed the semantic one,
read blind by six reader agents that did not see which text was the candidate or any score: on the
screen set 3 new major errors in zh-my and 4 in my-zh against a limit of 1; on dev192 my-zh correct
67 to 58 with 7 new major errors in each direction. The third candidate raised zh-my and lost my-zh
at the corpus level.

- `plan-attention.json` is the first registered plan, kept: 16 rows in one forward ran out of memory
  on the logits of its first steps; no checkpoint was written.
- The usable start of the 1.8B stays the original model. The three candidates raise the zh-my score
  and none raises my-zh; which property of the fit pairs does this is not established. The blind
  classes are the result of this reading, not the verdict of an independent author.

## F02 — SFT of the 7B

The SFT fit pairs of D03 and the 360 cal rows, QLoRA r16 on the attention projections of the NF4
7B (13,631,488 parameters on 128 modules), one row a micro-batch. Two plans were registered; the
second was trained to its end and its candidate failed the semantic step on dev192.

- `plan-attention-direction.json` (three epochs, 519 steps) could not end inside one lease batch:
  a step took 31.5 seconds and a cal reading about 6.5 minutes on the V100. It was stopped after
  its first checkpoint at step 60, 38 minutes into its lease, and wrote no receipt. The lease
  history shows that batch as rc 0, because a unit that is stopped reads as exited; the candidate
  batch the chain asked for next ended in 9 seconds on rc 1 and generated no row. The batch is
  listed in the receipt under `runs_without_a_candidate`.
- `plan-attention-direction-1ep.json` (`00cd54f5`): one epoch, 173 steps, 477,119 supervised tokens,
  6,720 wall seconds, cal cross-entropy 1.1348 to 0.5556, step 173 selected.

| Reading | zh-my | my-zh |
|---|---:|---:|
| SCREEN-64, sentence-mean chrF++ against the base | +6.980 | +0.090 |
| dev192, sentence mean (95 % family interval) | +7.540 [+5.762, +9.080] | +1.841 [−0.079, +3.630] |
| dev192, corpus level | +8.087 | +1.145 |
| Rows improved, worsened, the same | 83, 13, 0 | 51, 41, 4 |
| Rows at the budget | 0 | 0 |
| Stuck words | 19 to 31 | |

The blind reading is by eight reader agents that saw the source, the reference and two texts, and
not which text was the candidate nor any score.

| Classes read blind (correct, minor, major) | zh-my base | zh-my candidate | my-zh base | my-zh candidate |
|---|---:|---:|---:|---:|
| SCREEN-64 | 29, 1, 2 | 30, 2, 0 | 30, 2, 0 | 26, 5, 1 |
| dev192 | 86, 6, 4 | 85, 7, 4 | 78, 8, 10 | 73, 9, 14 |

On the screen set the candidate made no new major error in zh-my and one in my-zh (limit 1). On
dev192 it made 3 new major errors in zh-my (7 repaired, 9 broken) and 5 in my-zh (6 repaired, 12
broken), and the correct share fell in both directions. The candidate is `COMPLETE_NEGATIVE` on the
semantic step of dev192; the usable start of the 7B stays the original model.

What F02 does not establish: anything as an independent qualification, and whether a longer
training of the 7B would pass. Three epochs are 4.3 hours of steps alone, more than one lease
batch holds.

## E01 — coverage of the memory index

An index built from the fit pairs of D03 on the tracks B1, E2, E3 and B6 (zh-my 1761, my-zh 1783)
and read the way R8 N01 read its index, with the code unchanged: keys of three families, a grid
point a cell frozen on the cal rows (201 and 186), the unrelated source and the family bootstrap.
`fit.json` (`cd1397f5`, commit `22144ee2`) was committed before any dev_probe row was read; the
reading rebuilt the frozen tables from the fit rows and matched their hashes. dev_probe (zh-my 219,
my-zh 215) was read once.

| Cell | Entries | Source units covered | Occurrence | Unrelated source | Shuffled memory | Advantage, 95% family interval |
|---|---:|---:|---:|---:|---:|---|
| zh-my token | 94 | 8.7 % | 0.814 | 0.209 | 0.194 | +0.605 [+0.530, +0.680] |
| zh-my grapheme | 74 | 5.2 % | 0.757 | 0.239 | 0.149 | +0.518 [+0.456, +0.584] |
| zh-my phrase | 64 | 6.0 % | 0.927 | 0.085 | 0.098 | +0.841 [+0.783, +0.900] |
| my-zh token | 84 | 6.5 % | 0.518 | 0.111 | 0.070 | +0.408 [+0.353, +0.465] |
| my-zh phrase | 55 | 6.7 % | 0.704 | 0.073 | 0.029 | +0.631 [+0.566, +0.690] |
| my-zh grapheme | 2 | closed on cal | | | | |

Coverage is counted over the source units of every dev_probe row, not over the rows with a match.
Five cells are verified; both directions are open to a trainable memory.

The disambiguation pairs of B3 (60 a direction, kept out of the index) were read against the frozen
tables: in three of the five cells with keys of a second sense those keys hit at least as often as
the single-sense keys (my-zh token 0.638 against 0.400, zh-my grapheme 0.958 against 0.694, zh-my
phrase 0.923 against 0.818) and in two less (my-zh phrase 0.677 against 0.774, zh-my token 0.667
against 0.746). The reading does not show that a collision marks the unreliable match.

Differences from R8 are in the receipt: the index comes from the fit pairs of D03 and not from the
150 fit rows of the A02 split, the model tokens are those of the tokenizer of the 1.8B, the families
of D03 are lineage families, and two readings were added (the shuffled memory and the pairs of B3).
The first probe wrote the names of the verified cells under `open_directions` of `coverage.json`;
the receipt derives the directions from the cells and dev_probe was not read again.

What E01 does not establish: anything as a translation result. Raw keys and senses stay on the V100
under `/home/cc/.cache/mt-pruning/r39-r1-e01-raw`.

## E02 — the trainable memory

The address is the 371 keys of the five cells E01 verified (zh-my 232: token 94, grapheme 74,
phrase 64; my-zh 139: token 84, phrase 55); the 60 keys that carry a second supported sense write
no hit. The memory is one trainable vector a key (759,808 parameters), a linear gate on the hidden
state at the hit (2,049) and a zero-initialised output projection (4,194,304): 4,956,161
parameters, written at the output of the embedding at the last prompt token of a matched key.
`plan.json` (`92f69f1a`, commit `97b28f9e`) was registered before any training.

Controls, beside OFF (the base of P01): the same memory with its vectors passed along among the
keys; a LoRA of equal parameter count without memory (r38, α76, on the query projections of 32
layers, 4,980,736 parameters) on the same steps; and the base with the stored senses of the matched
keys appended to the user prompt as retrieval data (the form of R6.1, at most 8 hints and 2048
bytes). The recipe is the one of F01 with one epoch: 182 steps, both directions in every step.

| Training | Steps | Supervised tokens | Wall | Cal selection reading (base 1.3359) |
|---|---:|---:|---:|---:|
| memory | 182 | 344,142 | 309 s | 1.3274 |
| adapter | 182 | 344,142 | 342 s | 0.8963 |

The seven functional gates, read on the real model after training (`memory.train_receipt.json`):

| Gate | Reading |
|---|---|
| zero_injection | the untrained memory changes nothing: 346 positions, largest difference 0 |
| miss_equivalence | a request without a hit equals the base: 83 positions, 0 |
| future_isolation | the logits of the prompt do not move when the answer after it changes: 152 positions, 0 |
| request_isolation | a request without hits after one with hits equals the base, and a neighbour is the same with and without the hits of its neighbour: 0. Alone against inside a padded float16 batch the kernels differ by up to 0.16: written apart, not gated |
| conflict_refusal | 7,856 hits over the fit and cal rows (2,739 rows with a hit), 60 keys with a second sense, 4,869 matches refused |
| learnable | the output projection has a gradient at the first step (0.456), the table and the gate from the second; loss 1.339 at the first step, 1.244 over the last ten |
| reload | the reloaded memory reproduces the trained answers: 218 positions, 0 |

| Candidate on dev192 | SCREEN-64 sentence mean (zh-my / my-zh) | dev192 sentence mean | dev192 corpus level | Rows improved, worsened, with another text (zh-my; my-zh) | Where it stopped |
|---|---:|---:|---:|---|---|
| memory | +0.248 / −0.352 | −0.105 / +0.205 | +0.102 / +0.118 | 14, 8, 24; 10, 9, 21 | mechanical step, both sets |
| memory shuffled | +0.191 / +0.056 | −0.187 / +0.153 | +0.017 / +0.324 | 8, 6, 14; 9, 4, 15 | mechanical step on dev192 |
| adapter | +2.810 / −1.033 | +2.991 / −0.621 | +3.535 / −0.555 | 66, 30, 96; 44, 49, 94 | mechanical step, both sets |
| hints | −4.036 / −0.438 | −5.324 / +0.112 | −5.726 / −0.178 | 12, 59, 71; 23, 17, 43 | mechanical step, both sets |

No arm reached the semantic step, so no class was read. The real memory changes the text of about
a quarter of the rows of dev192 and the better and the worse are close. E02 is
`COMPLETE_NEGATIVE`; the usable start of the 1.8B stays the original model. Tables of 16M and 32M
were not registered: the table holds one vector a verified key.

Facts of the run that the record holds:

- the first two chains could not start their units: 26 empty batches in the lease history (Z01);
- the first smoke read `request_isolation` as false on a comparison the plan does not make (a
  request alone against the same request in a padded batch); the gate reads the text of the plan
  since (commit `4c9b259a`);
- the same smoke matched the sources of the dev_probe rows against the keys, against the plan's
  "dev_probe is not read by this node"; nothing was trained, selected or generated from them, and
  the hits are computed for the fit and cal rows only since;
- the gate refused the first run of the hints, because its prompts carry the block
  (`attempt-1-hint-candidate-no-gate.*`). A hinted row now names the digest of the base prompt and
  the tokens the block added, the gate pairs it by those (`--appended`: 143 rows, 11,600 tokens, no
  budget lowered), and the arm was generated again.

What E02 does not establish: anything as an independent qualification, and that a larger table over
more verified keys would pass.

## K01 — teacher candidates

Read from the records, on the CPU; no candidate translation and no source sentence was opened.

| Teacher | What the records say | Speed | For the 2,971 fit sources (zh-my 1461, my-zh 1510) |
|---|---|---|---|
| the four-teacher acceptance of Wave01 | 3400 train and 600 dev candidates over 1620 and 1699 train source rows; `CANDIDATE_PREPARATION_ONLY_NOT_TRAINING_ADMITTED`; verdict `ACCEPT_SCOPED_QWEN4_MAX_4000_CANDIDATE_DELIVERY_HOLD_TRAINING`; under the #95 hold (R38-R2-A02) | — | not admitted |
| ALT candidates | 1200 train and 250 dev a direction | — | excluded with ALT110 by the Owner decision |
| the original K128 | GGUF `5c19d11c`, 18,236,702,240 bytes | 34.5 seconds a row (192 rows of the R38-R7 A03 chain) | 28.4 hours |
| the dense 7B | the runtime P01 qualified | 6.36 seconds a row (192 rows of P01) | 5.2 hours |

No teacher set is admitted for training and none was generated: the two generation times were not
afforded in this batch after F02 held the lease. That is a choice of this batch, not a rule. K01 is
`BLOCKED`; the distillation line is closed for this round.

Resume point: a resumable generation of the fit sources with the 7B base in batches of at most 180
minutes (the generation path is the one of the P01 worker and of the F02 candidate module; the
driver over the fit sources is not written), the filtering with the reference facts and the unified
score, the same-source control, then K02 and K03.

## K02, K03 — sequence distillation

`SKIPPED_CONDITION`: both need K01 PASS (`kd18`: K01 PASS and a usable start of the 1.8B; `kd7`:
K01 PASS and a usable start of the 7B). Neither ran; neither is a quality result.

## L01 — the looped window

Not reached in this round: the Loop structure was not qualified and the node has no receipt. The
route to L02 (`loop_train`: L01 PASS) is closed by that. The resume point is the structure
qualification itself: the re-entry of a window of 2 to 4 layers chosen in fit under the real layer
count, with a zero-output initialization, checked on first-epoch equivalence, the visit of the KV,
gradients and output norms, against a full-prefix reference.

## L02 — training with the loop

`SKIPPED_CONDITION`: L01 has no terminal state. The node did not run and is not a quality result.

## X01 — selection

`COMPLETE_NEGATIVE`: no candidate of F01, F02, E02, K02, K03 or L02 passed the development gate
(K02, K03 and L02 did not run). The bases of P01 stay for both capacities and the later
qualification (Q01, Q02) is closed for this round. Nothing was promoted on a cross-entropy or on a
proxy: the node reads the receipts and nothing else.

## Q01 — independent evaluation

`SKIPPED_CONDITION`: the route (`select`) needs a new candidate that passed the full development
gate. The holdout was not opened and no row of it was read.

## Q02 — native export

`SKIPPED_CONDITION`: Q01 did not pass. No candidate was frozen and nothing was exported to Q4 or
Q8 GGUF; nothing of this round is deployable.

## Z01 — the close

| State | Nodes |
|---|---|
| PASS | R00, D01, D02, D03, P01, P02, E01 |
| COMPLETE_NEGATIVE | F01, F02, E02, X01 |
| BLOCKED | K01 |
| SKIPPED_CONDITION | K02, K03, L02, Q01, Q02 |
| FAILED_TECHNICAL | none |
| not reached | L01 (the structure qualification of the looped window; its resume point is in the receipt) |

A blocked node is not counted as passed. The round closes with no model adoption, no gate of the
pruning line and no independent qualification: no candidate passed the development gate, the
holdout was not opened and nothing was exported. What the next round would do is in the receipt
under `next_round`, read from the experience records of the nodes.

Resources under the #27 lease (`lease-history.jsonl`, the 273 events of this round): 61 batches for
5.56 hours and 151 acquisitions that waited on a busy lease. By node: E02 41 batches (57.8
minutes), F01 5 (70.3), F02 3 (175.4), P01 4 (28.0), P02 7 (2.3), one probe (0.1). 29 batches were
released under five seconds: 26 are the units of E02 that did not start (the lease records a unit
that did not start as rc 0), 3 are short runs that did run. The lease was released at the close
(`lease-status.json`, 18:46:51Z: lease null).

Receipts and records are hashed as the V100 wrote them; `.gitattributes` keeps their bytes under
`results/` on every platform. The read-back of what was published is in the closing comment of
Issue #152: a receipt cannot hold the hash of the commit it is in.

## Resume — 2026-12-20/21 (correction receipt #152/7893405830)

The first round closed on 2026-12-20 with K01 `BLOCKED`, L01 not reached and K02, L02 skipped by
route. The resume opened those four nodes on the same branch and in the same write set, under the
correction receipt: the original 7B as the teacher and never the failed adapter of F02, every
manifest pinned by its SHA256, no gate lowered. The receipts of the first round stay as they were
written; a node that ran again wrote another file, and the one recorded last is the one that
counts. The continuation of 2026-12-21 registered a multi-teacher increment of the Task DAG (K01A to
K01E, K02A to K02E, L02B: Gemini, the original 30B-A3B and the 7B as teachers of the 1.8B) on the same
branch, as history is kept: nothing of the first round was rewritten. The increment is described
after the L02 section.

| Node | State after the resume | The receipt that counts | Code commit | Recorded |
|---|---|---|---|---|
| R00 | PASS | [R00/receipt.json](R00/receipt.json) | `287c9469` | V100, 2026-12-20 10:18Z |
| D01 | PASS | [D01/receipt.json](D01/receipt.json) | `49ea1592` | V100, 2026-12-20 10:34Z |
| D02 | PASS | [D02/receipt.json](D02/receipt.json) | `03ee3bbf` | V100, 2026-12-20 10:44Z |
| D03 | PASS | [D03/receipt.json](D03/receipt.json) | `33deba4b` | V100, 2026-12-20 11:19Z |
| P01 | PASS | [P01/receipt.json](P01/receipt.json) | `b63f9164` | V100, 2026-12-20 14:07Z |
| P02 | PASS | [P02/receipt.json](P02/receipt.json) | `09752858` | V100, 2026-12-20 14:14Z |
| F01 | COMPLETE_NEGATIVE | [F01/receipt.json](F01/receipt.json) | `c0f68984` | V100, 2026-12-20 14:29Z |
| F02 | COMPLETE_NEGATIVE | [F02/receipt.json](F02/receipt.json) | `16bec250` | V100, 2026-12-20 17:43Z |
| K01 | PASS | [K01/receipt-resume-waves01-04.json](K01/receipt-resume-waves01-04.json) | `3817fbab` | V100, 2026-12-20 22:53Z |
| K02 | COMPLETE_NEGATIVE | [K02/receipt-waves01-04.json](K02/receipt-waves01-04.json) | `a221b1fc` | V100, 2026-12-20 23:59Z |
| K03 | READY (the receipt it holds: SKIPPED_CONDITION) | [K03/receipt.json](K03/receipt.json) | `1c78ba18` | V100, 2026-12-20 17:49Z |
| E01 | PASS | [E01/receipt.json](E01/receipt.json) | `c7808684` | V100, 2026-12-20 15:15Z |
| E02 | COMPLETE_NEGATIVE | [E02/receipt.json](E02/receipt.json) | `af4e944b` | V100, 2026-12-20 18:45Z |
| L01 | PASS | [L01/receipt.json](L01/receipt.json) | `51713545` | V100, 2026-12-20 21:48Z |
| L02 | COMPLETE_NEGATIVE | [L02/receipt-ce-distill.json](L02/receipt-ce-distill.json) | `763a2369` | V100, 2026-12-21 01:38Z |
| K01A | PASS | [K01A/receipt.json](K01A/receipt.json) | `a9d04884` | V100, 2026-12-21 01:12Z |
| K01B | PASS | [K01B/receipt.json](K01B/receipt.json) | `d9c0e7f3` | V100, 2026-12-21 08:00Z |
| K01C | PASS | [K01C/receipt.json](K01C/receipt.json) | `7fbde999` | V100, 2026-12-21 07:18Z |
| K01D | PASS | [K01D/receipt.json](K01D/receipt.json) | `a5f2c18c` | V100, 2026-12-21 01:54Z |
| K01E | PASS | [K01E/receipt.json](K01E/receipt.json) | `d9c0e7f3` | V100, 2026-12-21 08:03Z |
| K02A | COMPLETE_NEGATIVE | [K02A/receipt-all-v1c.json](K02A/receipt-all-v1c.json) | `ee11e02d` | V100, 2026-12-21 08:58Z |
| K02B | COMPLETE_NEGATIVE | [K02B/receipt-all-v1c.json](K02B/receipt-all-v1c.json) | `421f2ff4` | V100, 2026-12-21 09:38Z |
| K02C | COMPLETE_NEGATIVE | [K02C/receipt-all-v1c.json](K02C/receipt-all-v1c.json) | `421f2ff4` | V100, 2026-12-21 09:48Z |
| K02D | COMPLETE_NEGATIVE | [K02D/receipt-all-v1c.json](K02D/receipt-all-v1c.json) | `ee11e02d` | V100, 2026-12-21 08:57Z |
| K02E | COMPLETE_NEGATIVE | [K02E/receipt-all-v1c.json](K02E/receipt-all-v1c.json) | `421f2ff4` | V100, 2026-12-21 09:51Z |
| L02B | SKIPPED_CONDITION | [L02B/receipt.json](L02B/receipt.json) | `421f2ff4` | V100, 2026-12-21 09:33Z |
| X01 | WAITING (the receipt it holds: COMPLETE_NEGATIVE) | [X01/receipt.json](X01/receipt.json) | `af4e944b` | V100, 2026-12-20 18:45Z |
| Q01 | SKIPPED_CONDITION | [Q01/receipt-route-464503173c3f.json](Q01/receipt-route-464503173c3f.json) | `f0ca4aa8` | V100, 2026-12-21 10:07Z |
| Q02 | SKIPPED_CONDITION | [Q02/receipt-route-f1773e05ee43.json](Q02/receipt-route-f1773e05ee43.json) | `f0ca4aa8` | V100, 2026-12-21 10:07Z |
| Z01 | BLOCKED | [Z01/receipt-resume.json](Z01/receipt-resume.json) | `f0ca4aa8` | V100, 2026-12-21 10:09Z |

The state of a node in this table is the one the closing of the resume (Z01) read: the receipt
recorded last and, for a node the route wrote a receipt for, what the route reads again over the
receipts as they are. K03 and X01 wait on a route that opened on the resume; the closing is
`BLOCKED`, not `PASS`, and says why in its receipt.

A `PASS` of K01 or L01 is not a quality result: K01 binds a teacher set and L01 qualifies a
structure. Nothing of the resume is a model adoption, a gate of the pruning line or an independent
qualification; dev192 is exposed development and SCREEN-64 is inside it.

### Data admission in the resume

Everything that was trained on or generated from in the resume came through `review.py` and
`admission.py`: two bilingual readers a sheet who saw the raw rows and nothing else, an
adjudication of every dispute, a manifest bound from the verdicts as written and checked by
`admission.py` against its SHA256.

| Pool | Waves | Units admitted | Manifest (on the V100) |
|---|---|---|---|
| teacher_source (the SFT pool) | 01–04 | 234 of 256 | `teacher_source.all-v2.reviewed.json` `705b8057…` |
| loop (the complete control groups L and B5) | 01–03 | 91 of 96 groups = 182 rows | `loop.all-v2.reviewed.json` `95ecd377…` |
| loop | 05 | 58 of 64 groups = 116 rows | `loop.wave05.reviewed.json` `fe0abde3…` |
| loop, the union | 01, 02, 03, 05 | 149 of 160 groups = 298 rows | `loop.all-v3.reviewed.json` `39cdb1b3…` |

The plans of L01 and L02 were registered on the v2 manifest (182 rows); the union v3 is admitted
and recorded for what comes next. The standard of the adjudication was one throughout: an added or
dropped qualifier, a dropped content word, a changed or misspelled name or term, a non-standard
transliteration, a changed number, modality or relation rejects; a term rendered by a functional
equivalent, or a reading a genuinely ambiguous source supports, accepts.

### K01 — the teacher set (PASS)

Four generation batches of the original 7B in NF4 under the #27 lease (`rerun.py`, resumable
candidate by candidate; about 14 minutes for 58 to 62 candidates), four waves of reading, 233
candidates over 233 reviewed teacher_source units: 176 accepted (zh-my 84 of 121, 0.694; my-zh 92 of
112, 0.821), 57 rejected with the reason of every rejection kept. The readers stood the teacher
against the admitted reference on 466 verdicts: equal 353, the teacher better 7, the teacher worse
106. By the registered rule the teacher is the weaker translation in both directions (the
references were accepted at 0.945 and 0.883 on the same waves), and the acceptance rate of a wave
is not that of the one before it (wave 04: zh-my 0.484, below the two-thirds share at which a
direction stops being generated). Both directions hold a usable set: K01 passes and the
distillation line opens; `training_admitted: true`. The first-round receipt (`BLOCKED`) stays.

### L01 — the looped window (PASS)

The perturbation signal of the fit rows of the loop pool took the window of layers 30 and 31 of the
1.8B (score 0.240); the state signal beside it would take layer 0 and chooses nothing. A block of
two square matrices (8,388,608 parameters, a zero-output initialization) is put on the window and
re-enters it once; six registered checks hold on the real model: the base before the first update
with and without a cache (difference 0.0), the second visit with its own KV entries (64 against 32)
and apart from the first, the incremental path equal to the whole prefix, a non-zero learnable
state (loss 0.998 to 0.021 over 60 updates an arm), save and reload (difference 0.0), and a cost
within 1.09 times the base. 319 seconds under the lease, 8,396 MiB at peak. The arms `direct`,
`equal_compute_nonloop` and `loop` are the arms L02 trains. Two defects of the block were found by
the tiny-model tests before any GPU run, and the first qualification plan could not run (its script
read the output of the base where it needed the cache); both files stay.

### K02 — sequence distillation against the references of the same rows (COMPLETE_NEGATIVE)

Two arms from the same weights, the same 176 rows in the same 100 steps, LoRA (r 16, alpha 32) on
the attention projections: `distill` on the accepted teacher sequences, `reference` on the
references of the same rows. The development gate is the one of F01, word for word. Both arms failed
its mechanical step, so no class was read.

| Arm | dev192, sentence-mean chrF++ against the base | corpus chrF++ | SCREEN-64 | cal cross-entropy against the references |
|---|---|---|---|---|
| distill | zh-my −2.935, my-zh −1.134 | −2.550, −1.112 | failed (−2.648, −1.504) | 1.336 → 1.726 |
| reference | zh-my +2.540, my-zh −0.665 | +2.915, −0.650 | passed | 1.336 → 1.132 |

The distillation arm stands below its same-source control as well (sentence-mean chrF++ zh-my
−5.475, my-zh −0.468). Training the 1.8B on the candidates the readers accepted from the 7B made it
worse against the references than the original model: what K01 read from the acceptance rates, K02
reads from the generations. The control itself gains zh-my and loses my-zh on dev192, as the SFT
arms of F01 did. The usable start of the 1.8B stays the original model; the distillation of this
teacher is closed under this recipe.

The receipts name the commit of the V100 worktree at their start: the worktree advanced during the
batch by commits that touched no file of the K02 code except one line of `p01_hf.py` (a run with a
Loop state on is named a candidate), which an adapter run does not read; `code_against_the_plan`
lists it.

### L02 — the Loop trained beside its controls (COMPLETE_NEGATIVE)

Two plans: `plan-ce-v3.json` over the 182 rows of the admitted loop groups (L and B5) and `plan-distill.json` over the 122 rows the readers
accepted from the 7B teacher of K01 on those rows. The Loop of L01 is trained beside its controls under one recipe:
110 steps on the loop rows and 70 on the teacher rows, every step 8 rows of a direction, the loss the mean over the
directions of the token-mean cross-entropy. The gate is the one of F01, word for word. Every arm failed its
mechanical step, so no class was read.

| Arm | Trains on | dev192, sentence-mean chrF++ against the base (zh-my / my-zh) | SCREEN-64 |
|---|---|---|---|
| `direct` | the loop rows; the direct adapter of L01 (the parameters of the block, no re-entry) | -0.853 / -0.650 | failed (-0.196 / -0.240) |
| `equal_compute_nonloop` | the loop rows; the parameters and the compute of the Loop without the re-entry | -1.759 / -1.478 | failed (-0.204 / -1.812) |
| `loop` | the loop rows; the Loop on (the window of layers 30 and 31 re-entered once) | -1.923 / -0.528 | failed (+0.352 / -1.106) |
| `off` | the loop rows; plain SFT, LoRA on the attention projections (the arm `attention` of F01) | +1.816 / +0.197 | passed (+1.727 / +1.988) |
| `loop_distill` | the teacher rows of the 7B; the Loop on | -2.746 / +0.089 | failed (-2.588 / -0.710) |
| `equal_compute_nonloop_distill` | the teacher rows of the 7B; without the re-entry | -2.646 / -0.839 | failed (-2.054 / -1.581) |

The rule of the node closes the Loop strategy of this capacity on two valid screen failures of the loop arms:
`loop` and `loop_distill` both failed SCREEN-64. The usable start of the 1.8B stays the original model; the adapters
of the six arms are kept as evidence only. Two earlier plans were voided before any training and stay:
`plan-ce.json` counted the LoRA of the `off` arm as if the key and value projections were square, and `plan-ce-v2.json`
was registered while `p01_hf.py` still wrote a run with a Loop state on as the base; nothing was trained under either.

### The multi-teacher increment — K01A to K01E, K02A to K02E, L02B

Registered as an increment of the Task DAG (`task-dag-increments.json`,
`R39-DENSE-R1-DELTA-MULTI-TEACHER`, 11 nodes and 27 dependencies) on the continuation of Issue #152.
The teacher is chosen by what two readers accept, never by the size of the model: Gemini (P0), the
original Hy-MT3-30B-A3B (P0) and the 7B (P1, the control) all translate the same sources, and the
rule that selects among them was registered before any candidate was read (`K01E/selection-rule-v1.json`).

#### K01A — the source pack (PASS)

230 rows of the admitted `teacher_source` units (234 admitted; the 4 members of loop groups are held
out), zh-my 120 and my-zh 110, FT 178, B2 31, B6 21, over the twelve labels of the pool; 128 of them
are the pilot (64 a direction). A teacher sees the source alone: the pack holds no reference, no
other teacher's text and no student output. Manifest `4b160bd7…` (on the V100), review
`teacher_source.all-v2.reviewed.json` `705b8057…`, row snapshot `564bc2b7…`. The identity of the K128
was read first (`5c19d11c…`, 18,236,702,240 bytes, 766 tensors; `llama-server` `cf2b8861…`).

#### The three teachers on the same 230 sources — K01B, K01C, K01D (PASS, the sets bound)

| Teacher | zh-my | my-zh | accepted rows where both readers stand it above the reference | two readers agree | under the #27 lease |
|---|---|---|---|---|---|
| the references (the reviewed units) | 121/128, 0.945 | 113/128, 0.883 | — | — | — |
| Gemini, the delivery on Drive (`teacher_model: unknown`) | 103/120, 0.858 | 100/110, 0.909 | 19 / 13 | 212 of 230; 18 disputes adjudicated, 3 accepted | none: written at its provider |
| Hy-MT3-30B-A3B, K128 Q4_K_M | 67/120, 0.558 | 80/110, 0.727 | 8 / 15 | 208 of 230; 22 disputes adjudicated, 3 accepted | 5 batches, 222 minutes |
| Hy-MT3-7B, the control (four waves and the loop rows) | 83/120 on the pack, 0.692 | 90/109 on the pack, 0.826 | 0 / 1 | as the four waves were read | 4 batches of the resume |

- **Gemini (K01B)**: the delivery names no model (`unknown` on the manifest and on every record); the
  importer keeps the gap as a lineage note and the admission rests on the readers. The self-check of
  the teacher claims completeness on all 230 records, 27 of which the readers rejected: a self-check
  admits nothing. The rejections are mostly an added qualifier or emphasis the source does not make
  (正式, 务必, 适合, 强, 约), then garbled terms, a non-standard name rendering (陈伟 → ချန်ဝေ့), a
  wrong commodity (မတ်ပဲ → 黑豆) and a widened time condition (着陆后尚未停稳 → 降落停稳前).
- **the K128 (K01C)**: weaker than the 7B on both directions and than the references. zh-my loses
  place and person names to a Mandarin transliteration (仰光, 曼德勒, 毛淡棉), garbles terms (二维码,
  托盘, 真空, 光伏) and truncates six rows at the budget; my-zh shifts terminology and relations
  (押金/定金, 磁带/胶带, 数量级, 到 3 度/降 3 度). The generation was therefore not extended to the full pool. One
  reader key typo was corrected to the header key before the binding; the verdict was not touched.
- **the 7B (K01D)**: the sets as they were admitted in the resume; no further generation.

#### K01E — the comparison and the selection (PASS)

The common sources are the rows every teacher has a qualified candidate for: **118 of 230** (zh-my 53,
my-zh 65; 51.3 % of the pack). The source-length quartiles of the common rows (14 / 28 / 66 / 103)
are those of the pack (11 / 28 / 64 / 99); the labels 交通, 实体称谓 and 日常 are thinned (9, 5 and 8 of
15, 20 and 20).

| Reading on the common sources | zh-my | my-zh |
|---|---|---|
| accepted candidates where both readers stand the teacher above the reference — Gemini / K128 / 7B | 12 / 5 / 0 of 53 | 9 / 12 / 1 of 65 |
| supervised tokens of the qualified candidates — Gemini / 7B / K128 | 10073 / 10467 / 10367 | 1271 / 1311 / 1314 |
| kept out of the selection (under two thirds of the reference acceptance) | K128 | none |

The rule keeps the reference of a row unless a candidate stands `teacher_better` with both readers:
**the reference on 91 rows, Gemini on 21, the K128 on 6.** By acceptance rate Gemini is the strongest
teacher in both directions; by the standing the readers gave on the common rows the best teacher of
zh-my is Gemini and that of my-zh is the K128. Both readings are in the receipt (`K01E/receipt.json`).
K01E compares texts on training sources: it is not an evaluation.

#### K02D, K02A, K02C, K02B, K02E — the distillation arms over the common sources

Five plans registered together before the first training (`all-v1c`; two earlier registrations, `all-v1` and
`all-v1b`, stopped at a defect of the plan and of the training step before any step was taken and stay as
history): the same rows in the same 60 steps in every node, LoRA (r 16, alpha 32) on the attention projections,
the recipe of K02 word for word. The reference arm is one training, K02D, and every teacher arm faces it on the
steps it was trained on. The gate is the one of F01. Supervised tokens (zh-my / my-zh): the reference 8950 / 1307,
Gemini 10126 / 1336, the selection 9264 / 1326, the K128 10420 / 1379, the 7B 10520 / 1376 — recorded, never equalised.

| Arm | dev192 sentence-mean chrF++ against the base, zh-my / my-zh | SCREEN-64 | the mechanical step | the semantic step |
|---|---|---|---|---|
| K02D reference | +3.148 / +1.423 | +2.349 / +0.598 | passed | failed; new majors 8/9, repaired 14/12, broken 13/22; correct 62 to 63 and 57 to 47 |
| K02A Gemini | -0.475 / +1.079 | +0.896 / +0.949 | SCREEN-64 passed, dev192 failed | not read |
| K02C the selection of the rule | +2.323 / +1.207 | +1.350 / +1.208 | passed | failed; new majors 7/4, repaired 13/9, broken 12/18; correct 60 to 60 and 62 to 54 |
| K02B the K128 | +2.085 / -1.312 | +2.037 / -1.810 | failed | not read |
| K02E the 7B | -2.877 / -0.199 | -2.262 / -0.906 | failed | not read |

States: K02D COMPLETE_NEGATIVE; K02A COMPLETE_NEGATIVE; K02C COMPLETE_NEGATIVE; K02B COMPLETE_NEGATIVE; K02E COMPLETE_NEGATIVE.

**What the five arms read.** No arm passed the frozen gate. K02D reference and K02C the selection of the rule passed the mechanical step and failed the semantic step: K02D reference 8 on zh-my and 9 on my-zh on dev192 (repaired 14 and 12, broken 13 and 22); K02C the selection of the rule 7 on zh-my and 4 on my-zh on dev192 (repaired 13 and 9, broken 12 and 18). The selection of the rule
keeps the reference on 91 of its 118 rows, so it trains mostly on what the control trains on: its new major errors are fewer than
the control's (7 and 4 against 8 and 9 on dev192) and its chrF++ is below the control's (zh-my +2.323, my-zh +1.207 against
zh-my +3.148, my-zh +1.423). `not_weaker.holds` is false on K02A Gemini, K02C the selection of the rule, K02B the K128 and K02E the 7B.

The arms that failed the mechanical step, sentence-mean chrF++ against the base: K02A Gemini zh-my -0.475, my-zh +1.079 on dev192 and +0.896, +0.949 on SCREEN-64; K02B the K128 zh-my +2.085, my-zh -1.312 on dev192 and +2.037, -1.810 on SCREEN-64; K02E the 7B zh-my -2.877, my-zh -0.199 on dev192 and -2.262, -0.906 on SCREEN-64.

The base wraps six of its 96 zh-my outputs in backticks (a per-row reading of the gate, `wrapped_in_backticks`);
the candidates of K02D, K02A, K02B and K02C and both arms of `gemfull-v1` wrap none, the candidate of K02E wraps six,
and one output of K02C holds a replacement character. The texts wrapped in backticks that the blind readers saw on
the sheet of K02C were the base's; where a reader stood them minor, the class is the one the protocol gives a flaw
that leaves the meaning intact.

**The second plan of K02A (`gemfull-v1`, a supplementary receipt: `primary: false`, read beside the first).** The
comparison of K01E for Gemini alone keeps every row Gemini qualified on (203 rows: the reference on 171 and Gemini on 32),
and both arms of the plan are trained in the node: 120 steps, supervised tokens Gemini 22408 / 2059 against the reference 20287 / 2026.

| Arm | dev192 sentence-mean chrF++ against the base, zh-my / my-zh | SCREEN-64 | the mechanical step | the semantic step |
|---|---|---|---|---|
| distill — all 203 Gemini sequences | -0.747 / -0.128 | +0.503 / +1.333 | SCREEN-64 passed, dev192 failed | not read |
| reference — the references of the same rows, trained here | +2.837 / -0.658 | +2.008 / -1.184 | failed | not read |

The receipt reads COMPLETE_NEGATIVE (distill COMPLETE_NEGATIVE, reference COMPLETE_NEGATIVE); it never becomes the receipt of K02A, whose status is that of its first plan. More Gemini rows
did not change the reading: with every row Gemini qualified on and twice the steps, the distillation arm lost chrF++ in both directions against the
base on dev192.

### L02B — the Loop on the data of the best teacher

`SKIPPED_CONDITION`: L02 — the CE-only Loop is not trained and read. The code is in `l02_loop/l02_multi.py` (the plan, the training and the receipt over the distillation arm
of K02B, K02C or K02E); the route needs L02 PASS and L02 is COMPLETE_NEGATIVE, so nothing of it ran.

### The routes read again at the close — K03, X01, Q01, Q02

| Node | State after the resume | The receipt it holds | Code commit | Recorded |
|---|---|---|---|---|
| K03 | READY (the receipt it holds: SKIPPED_CONDITION) | [K03/receipt.json](K03/receipt.json) | `1c78ba18` | V100, 2026-12-20 17:49Z |
| X01 | WAITING (the receipt it holds: COMPLETE_NEGATIVE) | [X01/receipt.json](X01/receipt.json) | `af4e944b` | V100, 2026-12-20 18:45Z |
| Q01 | SKIPPED_CONDITION | [Q01/receipt-route-464503173c3f.json](Q01/receipt-route-464503173c3f.json) | `f0ca4aa8` | V100, 2026-12-21 10:07Z |
| Q02 | SKIPPED_CONDITION | [Q02/receipt-route-f1773e05ee43.json](Q02/receipt-route-f1773e05ee43.json) | `f0ca4aa8` | V100, 2026-12-21 10:07Z |

The closing reads the route of every node it routes over the receipts as they are. Two receipts the route wrote in the
first round no longer count: K03 the route reads READY now: matched-source distillation and reference control; X01 the route reads WAITING now: stale route: K03. K03 (the 7B as a student: the K128 and the admitted teacher data, beside an SFT
control) stays deferred by the continuation and was not run; the Builder closes it by no receipt of its own, so X01
waits and the closing of the resume is BLOCKED. Whether K03 runs is a decision for the Owner.

Q01 was not opened: the holdout was not read. Q02 has no candidate to export.

### Z01 — the close of the resume (BLOCKED)

[Z01/receipt-resume.json](Z01/receipt-resume.json), 2026-12-21 10:09:00Z, code `f0ca4aa8`. 30 nodes.

| State | Nodes |
|---|---|
| PASS | R00, D01, D02, D03, P01, P02, K01, E01, L01, K01A, K01B, K01C, K01D, K01E |
| COMPLETE_NEGATIVE | F01, F02, K02, E02, L02, K02A, K02B, K02C, K02D, K02E |
| SKIPPED_CONDITION | L02B, Q01, Q02 |
| WAITING or READY: the route opened after the receipt the route wrote, and the node did not run | K03, X01 |

Resources under the #27 lease over the whole round (`lease-history-resume.jsonl`, 367 events of this round only, as the round kept its file):
92 batches for 11.23 hours and 183 acquisitions that waited on a busy lease; 35 batches were released under five seconds,
units that did not start among them. By node: F02 3 batches (175.4 minutes), K01 7 batches (93.8 minutes), F01 5 batches (70.3 minutes), L02 2 batches (64.3 minutes), E02 41 batches (57.8 minutes), K01C 5 batches (48.7 minutes), K02A 2 batches (41.5 minutes), K02 1 batch (28.5 minutes), P01 4 batches (28.0 minutes), K02E 1 batch (13.1 minutes), K02B 1 batch (13.0 minutes), K02C 1 batch (12.5 minutes), L01 9 batches (12.4 minutes), K02D 2 batches (11.9 minutes), P02 7 batches (2.3 minutes), other 1 batch (0.1 minutes). The lease was released at the close: yes.

### What the resume does not prove, and what was not done

- that anything here would hold on a set that was never exposed: dev192 is exposed development and
  SCREEN-64 is inside it, and no holdout row was opened;
- that the classes and the verdicts would be those of an author independent of the Builder: the readers
  of the teacher candidates and the blind readers of the gate were agents the Builder dispatched, blind
  to the arm and to every score where the reading is blind, and the adjudication of every dispute is the
  Builder's, written with its reason;
- that the acceptance of a teacher or the standing of a row against its reference generalizes beyond the
  230 sources of the pack, or that the common sources are a fair sample of the pack: the coverage and the
  bias are reported, not repaired;
- that the window of L01 is where a second visit helps a translation, or that another recipe, budget or
  teacher would do otherwise: one recipe and one state an arm were registered and run, under one budget,
  with the second plan of K02A as the one other budget (twice the steps over every Gemini row) — and it
  read the same;
- anything about the 7B as a student (K03): its route opened on the resume and it was not run.

**Not done, recorded as such.** The 360 cal rows of the SFT pool (the rows that select a checkpoint in F01)
were not semantically verified: the audit of the first round named it as a non-blocking finding and the
resume did not close it. In F01 and F02 they chose among checkpoints by cross-entropy against their own
references; in the K02 plans the checkpoint is the last step and the cal rows are read for diagnosis only
(`cal_cross_entropy` before and after), so no result of the multi-teacher increment depends on their
content. The Gemini delivery names no model (`teacher_model: unknown` on the manifest and on every record):
the lineage gap is recorded on each candidate and the receipt of K01B, and the admission rests on the
readers. The T03 to T06 tracks of that delivery (sources the teacher wrote itself) are listed and hashed
only. L02B was not run: its route needs L02 PASS.

**K03, the one route the resume opened and did not run.** In the first round K03 was skipped by route on a
`BLOCKED` K01. The resume passed K01 and the original 7B is a usable start, so the route reads `READY` now:
the skip the route wrote binds a receipt that no longer counts, X01 reads `WAITING` on it, and Z01 is
`BLOCKED`. K03 was not run because the continuation keeps the 7B as a student deferred; the Builder closed
it by no receipt of its own. Whether K03 runs (the 7B distilled from the K128 and the admitted teacher data,
beside an SFT control, on the GPU under the #27 lease) or is deferred by a decision of the Owner recorded
as such, is the one open decision this close leaves.

**Where the limit is.** The pack of K01A holds 230 sources whose references two readers verified; the fit
pool holds 2,971. On 118 to 203 verified rows no arm of this resume passed the frozen gate, whether it
trained on the references or on a teacher's sequences: the same-source reference control and the selection
of the rule raised chrF++ and Burmese fluency on dev192 and both failed the semantic step with
new major errors; the Gemini arms, the K128 and the 7B failed the mechanical step of the gate. Giving the Gemini data
the priority (the first arm trained after the control, then a second plan with every Gemini row and twice
the steps) did not change that. What would change it is not another teacher at this size but more verified
sources (and more than one recipe and budget, each registered before it runs); both are decisions for the
Owner, not for this resume.
