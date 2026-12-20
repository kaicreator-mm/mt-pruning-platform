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
