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
