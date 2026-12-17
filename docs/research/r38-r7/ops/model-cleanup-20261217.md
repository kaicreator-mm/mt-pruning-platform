# Model cleanup on the V100, 2026-12-17

Ordered by the user on 2026-12-17: "delete tiers A and B, 29 files in all", that is the model
files of two closed tiers, while the four models the running work pins and the three inputs
of the Fusion anchor stay. The V100 volume had 40 GB free (98 % used) before and 369 GB free
(73 %) after.
## How

Read-only inventory first (`model-inventory-20261217.tsv`: size and sha256 of every model file,
read with `O_DIRECT`), then a reference check of every path against the scripts of R4 to R7.
`model_cleanup.py` verified, for all 29 files and before deleting any of them: a regular `.gguf`
under the research cache, not pinned, size and sha256 equal to the inventory, open in no process.
Each removal was written to `model-cleanup-20261217.ndjson` with path, bytes and sha256 before
the file was removed. The GPU lease work of R7 was running throughout and was not touched.
Unit `model-cleanup-20261217.service`, 14:54:23Z to 15:02:29Z.

## Removed: tier A, R20 to R31 (17 files, 218,636,125,856 bytes, 203.6 GiB)

| file | bytes | sha256 |
|---|---:|---|
`gguf-r20-r1/k96-f16.gguf` | 45,953,803,808 | `baf285001817a5e3b623c4d4e20844f1dbe23e14d79bf930ffc0c8b9aea3d9bd`
`gguf-r20-r1/k96-q4_k_m.gguf` | 13,933,995,552 | `b6f73a72ad0683a5d2fd6986405058086201261957d74c0b99ae16175c46259e`
`r28-candidates/robust64-q4_k_m.gguf` | 9,631,289,120 | `b0bcd20f43f76cf4a7a54cc55148413f4962c001508d2209e6d4968409ac4731`
`r28-models/k64-q4_k_m.gguf` | 9,631,289,120 | `fbe9f2ef8609e14f4aab9494cc6920c78a3d2718aad04272fd3244e882d8e500`
`r29-alt-pilot-v1/delivery/r29-direct-merge-v1/k64-alt24-q4_k_m.gguf` | 9,631,289,120 | `1b5d766f1149d781a69d6ea93c0e3026edebf1694d3426fafb399393c8f73277`
`r30-distill-v3/delivery/r30-distill-v3-k96-s212/k64-q4mp.gguf` | 15,596,709,536 | `1ecf7a1853a8c08e16a9aa215a512d09d8782cb24a62977d5b92bc0bbf2d6d19`
`r30-distill-v3/delivery/r30-distill-v3-k96-s425/k64-q4mp.gguf` | 15,596,709,536 | `bb1b12f227e2dcedfc77892fbbd0f201712cfd67c25bca4d51ff1911ef2d48d4`
`r30-distill-v3/delivery/r30-r31-scale-wave01-risk-v1-s100/k64-q4mp.gguf` | 11,294,002,976 | `e32239fab833ce210ccf5d6731fc8b24c619d50ffa104df31fcc9960067ebfa6`
`r30-distill-v3/delivery/r30-r31-scale-wave01-risk-v1-s250-half/k64-q4mp.gguf` | 11,294,002,976 | `dba72602ceed49df1cca31a3a8e0cf2bc373ac799958c0637eceb0b58ba96ea0`
`r30-k64-distill-v2/delivery/reference/k64-distill-q4_k_m.gguf` | 9,631,289,120 | `4e24f8ac8659f12a49e4673ee8e39b3a7f8337489be69de1effe33fe08456ea2`
`r30-k64-distill-v2/delivery/teacher/k64-distill-q4_k_m.gguf` | 9,631,289,120 | `9b90dc8c9339d76d61307404033024422546cbacce2962249254d74f398c87b4`
`r30-k64-distill-v2/mp/reference-q4mp.gguf` | 11,294,002,976 | `3d27b14a024bc819795903b7ca3bc11c04657672b8128e819864df4079c30b22`
`r30-k64-distill-v2/mp/teacher-q4mp.gguf` | 11,294,002,976 | `6f1bcb313ab001362bdea781ea36224435464edb2673069d8906ce25917ea102`
`r31-k64-output-sensitive-v1/early-hybrid64/k64-q4_k_m.gguf` | 9,631,289,120 | `7550f29d17a0e77d3f36fe4dcb9ce7d1501d607607f0f345eb25326b392b8c6a`
`r31-k64-small-v1/delivery/k48-q4_k_m.gguf` | 7,479,935,840 | `fd3790f31656b44f8aea10b1ab3e3f913532ad415f4817fb1d758f67e2e10926`
`r31-k64-small-v1/primary-k48/k48-q4_k_m.gguf` | 7,479,935,840 | `ccc5d37a5858388e5fdc28f9e692e82daf268fee6214fe4ee86dafee037bdaf0`
`r31-k64-small-v1/primary-k64/k64-q4_k_m.gguf` | 9,631,289,120 | `e0ff7d1b38aefeb0a16d4bf4864508ff59811059cc9730b0287411cfd261e959`

## Removed: tier B, R32 to R37 (12 files, 135,075,050,880 bytes, 125.8 GiB)

| file | bytes | sha256 |
|---|---:|---|
`r32-capability-recovery-v2/i19-three-layer-k64-v1/k64-q4mp.gguf` | 11,294,002,976 | `45bebc988d1918a99aa78d8ae9b9be50b52411d48c942673d648717e7f1f685e`
`r32-capability-recovery-v2/i56-primary-transfer-v1/primary_fusion.gguf` | 11,294,002,976 | `14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e`
`r32-capability-recovery-v2/i56-primary-transfer-v1/primary_mp.gguf` | 11,294,002,976 | `62f8cf7111bf22ed2c5a3f577282664d58df734c49c365929cd2848bd8cd2916`
`r32-capability-recovery-v2/i59-primary-direct-v1/k64-q4mp.gguf` | 11,294,002,976 | `318069d0ef1ad40048f162744e05d802179c9d8520219a5c43f10124bc1fa830`
`r32-capability-recovery-v2/i64-stored-direct-v1/k64-q4mp.gguf` | 11,294,002,976 | `9dbb2225e7b2a35cbec3567cc6d211e25626d1ec885195b8038d53a6de841455`
`r33-evidence-v1/c01-complement-v1/physical/k64-q4mp.gguf` | 11,294,002,976 | `c4b7fa5fb9b72ddfe6213f22cfb2e2045469b86665f00a2df4f0cfa178c15a6c`
`r33-evidence-v1/d03-fact-distill-v1/ce/k64-q4mp.gguf` | 11,294,002,976 | `31f81a7f87336f409116d9bf66a608b5c959e4198507a6e0b0cc7aeef6e757a9`
`r33-evidence-v1/d03-fact-distill-v1/fact/k64-q4mp.gguf` | 11,294,002,976 | `5f811e1857d2b1cc581df8e316b4e98746ed28dbbf3b5fea742bd90c923b715f`
`r34-c04-precision-v1/down.gguf` | 11,067,510,560 | `3629476320b00595d551b95226dd7dff132d8556b9a10c53ccb186fbfb75bfb4`
`r34-c04-precision-v1/gate.gguf` | 11,067,510,560 | `e2fe80c3a07f9bbc6d94d833cd920d60ec99b2cd5377951f9ec8d635b31ad641`
`r37-d03-donor-migration-v1/direct/k64-r37.gguf` | 11,294,002,976 | `69df1efda44a1d0197b6f2791b860c0874060c278fdbdfe4381a9989db5efe44`
`r37-d03-donor-migration-v1/donor/k64-r37.gguf` | 11,294,002,976 | `d1fba3e3c90903de91ef9f12670478d6a3635ff19ca4dcac446a7455d121e9bd`

Total removed: 29 files, 353,711,176,736 bytes (329.4 GiB).

## Kept (7 files)

| file | bytes | role |
|---|---:|---|
| `r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf` | 11,294,002,976 | S0, K64 Fusion, the R7 start |
| `r30-fast-teacher-v1/k128-q4_k_m.gguf` | 18,236,702,240 | T0, original K128 |
| `r28-candidates/swap8-96-q4_k_m.gguf` | 13,933,995,680 | T1, existing K96 |
| `r30-k64-distill-v2/mp/swap8-96-q4mp.gguf` | 15,596,709,536 | K96 in the Q4MP format the torch runtime reads |
| `r30-k64-distill-v2/mp/robust64-q4mp.gguf` | 11,294,002,976 | input B of `scripts/r32-recovery/anchor-fusion.py` |
| `r30-distill-v3/delivery/r30-distill-v3-lr1e4-s214/k64-q4mp.gguf` | 11,294,002,976 | input A of the Fusion anchor |
| `r30-distill-v3/delivery/r30-r31-scale-wave01-risk-v1-s250/k64-q4mp.gguf` | 11,294,002,976 | input N of the Fusion anchor |

## Consequence

None of the removed files was on Google Drive. Their identities, measurements and conclusions
stay in the research records of their rounds (hashes in the tables above); the models themselves
cannot be re-measured or re-run. The directories `r29-alt-pilot-v1` (ALT data) and the other
parent directories were not removed, only the listed files. Not touched: the HF original
snapshot under `hf_home` (56 GB), `r38-r2-a01-authorized-fit-v1` (44.6 GB) and
`r38-r2-reclaim-deltas-v2` (15.3 GB), which are not models.
