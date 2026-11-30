# R25 reproduction and evidence guide

## Status and fixed inputs

R25 is **PARTIAL**, not a quality PASS. The 96-expert search budget is exhausted: 91 new masks / 910 exact primary-Fit candidate trajectories, with no primary-gate pass. Secondary Fit, Holdout/Fresh, formal A4/A5, K80 and K64 were not opened.

- V100 host: `192.168.100.200`, user `cc`.
- Teacher: `~/.cache/mt-pruning/hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06`
- Teacher digest: `0d1fb958cefa104dfc2f187cbb74da2ed33735437160248f7bc05261b94bbc94`
- Corpus SHA256: `9caa788d82dea867889bdac6e62c0f1a3ff1b6d4b3ccd7cad19ba74c5a98a0c4`
- Exact CPU runtime: `~/miniconda3/envs/mt-pruning/bin/python`, torch `2.10.0+cpu`, transformers `5.24.1`.
- Engine checkout: `/home/cc/mt-pruning-platform` at `3212303e1e02994a5124db8c85195b91325c7a7c` (`engine.py` blob `2af43ca1710b029fdde0d1135ea9879fe8defe56`).
- GPU environment used only for the bounded G1 line: `~/miniconda3/envs/voxcpm/bin/python`, torch `2.5.1+cu121`, sm70.
- Nilar was not used for model computation, testing or replay. 22024 was unreachable, so independent replay used a separate stdlib process/script on V100 and is not represented as non-author review or independent inference.

## Exact execution commits

| Node | HEAD | TREE |
|---|---|---|
| A0/A1 | `fad48f4f6793df848d1cd7df92aceb3194de5159` | `1a83598526f164de6393043cde4c1910b8a45065` |
| A3.1 | `d06886411845679ac08ef6298dded78150a22ac6` | `06fc10dbaa10defb654099c290c5f55978e34e8b` |
| A3.2 | `db9a2a2969c7efb1d07d840939f59cee6987cd0e` | `7387c18b39a900d8f7a00afed78d4b9369138fef` |
| A3.3 | `d452bf1e0aa2879a6ed6d0170363d87b010480f1` | `4a951749ef41f524e876fc636507dce0ad20eff9` |
| Exploratory F16/native | `e8ef9c906123312a2f9f3ad0f629eddb7f8c558a` | `5caee1c5e58052e26bf5f1cb6219fb9a1c286ff6` |

The PR #5 history contains all of these commits. PR #4 was not modified and no PR was merged.

## Execution and recovery

Use a clean detached worktree at the exact node commit. All model jobs acquire `pipeline.lock` then `batch.lock` in that order; no launcher acquires a second nested lock. Jobs are detached with stdout/stderr fully redirected, so SSH is not required after launch.

A1 example:

```bash
export PYTHONPATH=/home/cc/mt-pruning-platform CUDA_VISIBLE_DEVICES=""
PY=~/miniconda3/envs/mt-pruning/bin/python
SRC=/home/cc/mt-pruning-r25/docs/research
$PY "$SRC/r25-a1-novel-primary.py" --selftest
bash "$SRC/r25-a1-novel-primary-queue.sh" --execute
# After a failure or host restart, with the same exact worktree and run directory:
bash "$SRC/r25-a1-novel-primary-queue.sh" --resume
/usr/bin/python3 -I "$SRC/r25-a1-novel-primary-independent-replay.py" \
  --root ~/.cache/mt-pruning/r25-a1-novel-primary-v1
```

Final A3.3 example:

```bash
SRC=/home/cc/mt-pruning-r25-a3/docs/research
$PY "$SRC/r25-a3-round1-primary.py" --selftest
bash "$SRC/r25-a3-round3-primary-queue.sh" --execute
# Same-code recovery only:
bash "$SRC/r25-a3-round3-primary-queue.sh" --resume
/usr/bin/python3 -I "$SRC/r25-a3-round1-independent-replay.py" \
  --root ~/.cache/mt-pruning/r25-a3-round3-primary-v1
```

Receipts are published with temporary-file + fsync + rename. Only rows whose final teacher-restoration check completed enter the reusable manifest. An uncommitted partial row is quarantined and recomputed; a changed plan, source HEAD/TREE, mask, split, teacher, or checkpoint fingerprint fails closed.

## Exploratory physical/native pilot

The final Fit report and independent replay rejected every candidate before `r25-exploratory-selection.json` was frozen. It selects exactly two complementary Pareto masks and forbids replacement based on pilot output.

```bash
SRC=/home/cc/mt-pruning-r25-pilot/docs/research
$PY "$SRC/r25-exploratory-pilot.py" --selftest
$PY "$SRC/r25-exploratory-pilot.py" --materialize --candidate r25p1
$PY "$SRC/r25-exploratory-pilot.py" --native --candidate r25p1
$PY "$SRC/r25-exploratory-pilot.py" --score --candidate r25p1
# Only after the raw archive and only for r25p1, to make room for r25p2:
$PY "$SRC/r25-exploratory-pilot.py" --cleanup --candidate r25p1
$PY "$SRC/r25-exploratory-pilot.py" --materialize --candidate r25p2
$PY "$SRC/r25-exploratory-pilot.py" --native --candidate r25p2
$PY "$SRC/r25-exploratory-pilot.py" --score --candidate r25p2
```

Materialization uses the reviewed R22 atomic publisher and direct GGUF slicer. Native output uses the corrected R21 `/completion` transport with effective greedy settings, raw request/response/server-log captures and deterministic repeats. Both are **exploratory only**.

## Main evidence

- A1: `docs/research/r25-a1-novel-primary-v1/evidence-manifest.json`
- A3.1: `docs/research/r25-a3-round1-primary-v1/evidence-manifest.json`
- A3.2: `docs/research/r25-a3-round2-primary-v1/evidence-manifest.json`
- A3.3: `docs/research/r25-a3-round3-primary-v1/evidence-manifest.json`
- G1 closeout: `docs/research/r25-g1-layer2-full-v3/evidence-manifest.json`
- Native pilots: `docs/research/r25-exploratory/r25p1/evidence-manifest.json` and `docs/research/r25-exploratory/r25p2/evidence-manifest.json`
- Delivery summary: `docs/research/r25-delivery-manifest.json`

The retained r25p2 artifact is `/home/cc/.cache/mt-pruning/r25-exploratory/r25p2-f16/model.gguf`, 45,953,803,936 bytes, SHA256 `62ef14434a1c7f73d0dba0b278e9d9993cc76b9b8cefc7f5c7a07f5c21bc6762`. The r25p1 GGUF bytes were removed only after its raw archive; its mask, source and cleanup receipt make the artifact reproducible. Source weights were never modified.

## Remaining restrictions

No primary-Fit pass means no formal quality acceptance, Q4 deployment acceptance, K80/K64 search or merge. The native pilots have only one smoke sample per direction plus two deterministic repeats. Independent batch review is still required; author self-tests and stdlib receipt replay are not independent acceptance.
