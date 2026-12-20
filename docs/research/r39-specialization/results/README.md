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
