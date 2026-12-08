# D03 actual execution report (R37.1)

Issue #49, branch `task/r37-d03-r37-1-local`, pack `R37-D03-33ee7a3bb23a`, base `33ee7a3bb23a974f067816af8306f97f69543d8b`, common contract `R37.1-COMMON-RESEARCH-CONTRACT-v1` (SHA256 `9b291c931e6f64dc7b60af36da567f566b52e74e12c57ed40a2b4d81300428fc`). Role: authorized local implementer on the V100 shared lease (#27). This report establishes training and export facts only; it makes no translation-quality, product-qualification or D04 claim.

Most numbers below are printed from the files under `evidence/` by the script that produced the tables; the host-disk figures come from `evidence/host-disk-observation.json`. `evidence/evidence-index.json` holds the SHA256 of each copied file as measured on the host, with two edits made after collection listed under `post_collection_edits`; `evidence/shared-lease-ledger-damage.json` records the outage damage found in the shared lease ledger.

## Result at a glance (`evidence/d03-execution-result.json`)

- `status`: `COMPLETE_MATCHED_TRAINING_AND_PHYSICAL_EXPORTS`.
- Preflight PASS `2e8f721f4e2c8a70c7cb3a23317018b9690800da5e0ae4de727810282900c2a3`; direct 11/11 `38b28ae7ff0efe81a684c820c91f9e96f3aa808b211804d66a0df57dee5fdf35`; donor 11/11 `3c6990f8d457299d77c078ae00fe0f066f50c2abf466c816ccc486b6964475b9`.
- Direct model `69df1efda44a1d0197b6f2791b860c0874060c278fdbdfe4381a9989db5efe44`; donor model `d1fba3e3c90903de91ef9f12670478d6a3635ff19ca4dcac446a7455d121e9bd`; each 11,294,002,976 bytes, 336 intended F16 targets and 430 untouched tensors.
- Native load `NATIVE_LOAD_PASS` for both (direct `c930015cc3a03b8ebd1f170279bb5e3ef5110d840900d0aed2a33d171754f25a`, donor `52d354a69f530950ad28aeef4aee658a09279bfd421e52b9af5e05432d023f50`), 0 generation requests.
- Verified compute: GPU 104.65 min, CPU 2.75 min, peak reserved VRAM 13314 MiB (caps 240 / 120 / 16384).
- Lease-held wall: GPU 108.05 min over 13 GPU leases including 6 failed attempts; CPU 2.97 min excluding the evidence-collection leases.
- `model_quality`: `NOT_RUN`. `new_free_generation_requests`: 0.

## Host, work directory and deployed sources

Host `cc@192.168.100.200` (Tesla V100-SXM2-16GB). Persistent work directory `/home/cc/.cache/mt-pruning/r37-d03-donor-migration-v1` (never `/tmp`). Base sources, generated donor source and runtime binaries were hash-checked by the preflight against the contract: student `a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170`, teacher `5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619`, mask `b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3`, generated donor source `a587a7fe1d89b3d8eafe2aeb872452c75b84cb3e6a9a47fc6987c8908c696ae6`.

Sources present in `operator/` at collection time, from `evidence/evidence-index.json`. Training and export ran on exactly these files; the preflight ran on an earlier `train.py` (see the preflight section).

| file | deployed SHA256 | pack binding |
|---|---|---|
| `fit_plan.py` | `a7b8176e170ebb6ce244481e7a78bb86e635b7d90eeef7ab9b9ff5482885d0dc` | same |
| `train.py` | `dcf4fd098ff91ecb48ef1e26977d5b22a4538f6aaab534f35d3a03ad2e4b0824` | same |
| `export.py` | `e8a45c4caa29f0c152c2a852714c306f52930439deb1a38fb8cf19ebfb6ae9e5` | same |
| `verify_terminal.py` | `a84d72abb72cd154b1cd8eb50c67b5d7b40ec8da8121c3c2c2253fc40936ec47` | same |
| `run_phase.sh` | `6bfd0507b6cbd1d0f87ae098feab4d18e1a5505d585ebe8831f1b304fa1143b4` | same |
| `native_verify.py` at the first native attempt | `02ec2b215afc8954fd7bcf4a47d70f958623a9a4299ca526d3768036a906567c` | superseded by D03-TR1 |
| `native_verify.py` at the passing native attempt | `864ec3b9fab35135801c9d4f408b896f2d24ea5b0aff3eca8bd076ba5ed208c7` | bound at `ce8d2b67fa5a136aa093eee2691af200ba988f6c` |

## Lease timeline

Verbatim copy of this holder's and project's rows in `evidence/lease-history.jsonl` (2026-12-07 19:58 UTC to 2026-12-08 07:15 UTC). All dates in the table are 2026-12-08. The staging copy on the host held 58 rows; before the commit, the intact acquire row that follows the NUL bytes of the damaged ledger line was inserted in place, so the committed file holds 59 rows. The evidence index records the hash of both.

| batch | kind | lease unit | acquired (UTC) | released (UTC) | rc | held s |
|---|---|---|---|---|---|---|
| r37-d03-recovery-bootstrap | cpu | `lease-20261208T045522Z-21966` | 04:55:22 | 04:55:23 | 126 | 1.0 |
| r37-d03-recovery-bootstrap-r2 | cpu | `lease-20261208T045627Z-34866` | 04:56:27 | 04:56:28 | 1 | 1.0 |
| r37-d03-recovery-bootstrap-r3 | cpu | `lease-20261208T045701Z-36348` | 04:57:01 | 04:57:02 | 0 | 1.0 |
| r37-d03-preflight | gpu | `lease-20261208T045733Z-38311` | 04:57:33 | 04:57:34 | 127 | 1.0 |
| r37-d03-preflight | gpu | `lease-20261208T045827Z-42375` | 04:58:27 | 04:58:28 | 1 | 1.0 |
| r37-d03-lease-probe | cpu | `lease-20261208T045924Z-43452` | 04:59:24 | 04:59:25 | 1 | 1.0 |
| r37-d03-recovery-bootstrap-r4 | cpu | `lease-20261208T050119Z-46704` | 05:01:19 | 05:01:20 | 1 | 1.1 |
| r37-d03-preflight | gpu | `lease-20261208T050153Z-47213` | 05:01:53 | 05:02:47 | 1 | 53.7 |
| r37-d03-preflight | gpu | `lease-20261208T050405Z-48381` | 05:04:05 | 05:07:37 | 0 | 212.3 |
| r37-d03-direct-0 | gpu | `lease-20261208T050923Z-52648` | 05:09:23 | 05:09:34 | 1 | 11.3 |
| r37-d03-direct-0 | gpu | `lease-20261208T051044Z-53449` | 05:10:44 | 05:28:41 | 0 | 1077.0 |
| r37-d03-direct-1 | gpu | `lease-20261208T052920Z-61276` | 05:29:20 | 05:44:15 | 0 | 894.6 |
| r37-d03-donor-0 | gpu | `lease-20261208T054451Z-71010` | 05:44:51 | 06:28:23 | 0 | 2611.3 |
| r37-d03-donor-1 | gpu | `lease-20261208T063015Z-89974` | 06:30:15 | 06:55:45 | 0 | 1530.5 |
| r37-d03-export-direct | cpu | `lease-20261208T065724Z-100768` | 06:57:24 | 06:58:49 | 0 | 84.5 |
| r37-d03-export-donor | cpu | `lease-20261208T065849Z-101373` | 06:58:49 | 07:00:14 | 0 | 85.1 |
| r37-d03-native-direct | gpu | `lease-20261208T070132Z-102276` | 07:01:32 | 07:01:46 | 1 | 14.3 |
| r37-d03-native-donor | gpu | `lease-20261208T070147Z-102466` | 07:01:47 | 07:02:00 | 1 | 13.3 |
| r37-d03-verify | cpu | `lease-20261208T070200Z-102647` | 07:02:00 | 07:02:01 | 1 | 1.1 |
| r37-d03-native-direct-r2 | gpu | `lease-20261208T071058Z-104125` | 07:10:58 | 07:11:27 | 0 | 29.0 |
| r37-d03-native-donor-r2 | gpu | `lease-20261208T071127Z-104447` | 07:11:27 | 07:12:00 | 0 | 33.5 |
| r37-d03-verify-r2 | cpu | `lease-20261208T071201Z-104746` | 07:12:01 | 07:12:02 | 0 | 1.1 |
| r37-d03-collect | cpu | `lease-20261208T071337Z-105252` | 07:13:37 | 07:13:38 | 1 | 1.1 |

Lease-held wall over the rows above: GPU 6482.9 s (108.05 min), CPU 178.2 s (2.97 min). The ledger copy was taken while `r37-d03-collect-r2` was still running, so its release row (evidence collection, about 85 s of CPU) is absent.

The shared ledger itself carries a 646-byte NUL run left by the 2026-12-07 power outage: every ledger row written between 2026-12-07T20:21:00Z and 2026-12-08T04:55:22Z is unreadable, including the acquire of the first bootstrap attempt `lease-20261207T204308Z-2382680` that returned rc1 before the outage. The ledger belongs to the shared lease tooling and was not modified; see `evidence/shared-lease-ledger-damage.json`.

## Preflight (`evidence/preflight-result.json`, `evidence/preflight-events.ndjson`, `evidence/preflight.log`)

Eight fit-only phases on two fit sequences only (the 92-token row `t:SNT.121330.3494-2` and the 253-token maximum `t:SNT.88841.16000`); no evaluation data was read.

| phase | measured |
|---|---|
| identity | student, teacher, mask, generated donor source and contract SHA256 equal the contract; plan `09cd839e5238470be96fd7a7181e381a42482a4be1c23e22fb8a59bac4e21b7a` |
| alpha-zero parity | `torch.equal` logits and 672/672 gradients; provider calls 0 |
| actual L15 donor | nonzero donor L2 4.445676326751709; at most 7 extra deleted-expert calls per token per forward (limit 8); checkpoint replay identity true; current student h changed and donor recomputed |
| finite gradient update | 672 finite gradients, 672 changed tensors, norm 0.017545664682984352 |
| maximum-length resources | 253 tokens, peak reserved 11380 MiB, 61.1 s |
| total budget | projected 215.85 GPU minutes with a 25% margin, under the 240 cap |

`preflight_seconds` 174.55. The log keeps the three attempts: rc1 on the malformed empty `mt_units` field of the shared lease state, rc1 on a wrong operator path, then rc0. The PASS was produced at 05:04:05–05:07:37 UTC by the `train.py` as of commit `9f36540`; the two later pre-training commits touched only the per-step resume logic of `train_arm` and `run_phase.sh`. Both training arms then re-derived the initial, target and frozen tensor hashes from the loaded model and asserted them equal to this artifact.

## Training (`evidence/direct/`, `evidence/donor/`)

Same initialization, data order, optimizer, seed and schedule for both arms; only the alpha path differs. Each arm ran as a 6-update segment and a resumed 5-update segment; the resume reloaded adapters and optimizer state from the per-step checkpoint and asserted the plan, preflight, checkpoint, step and event hashes before continuing.

### Direct arm

| update | alpha | grad norm | zh-my grad norm | my-zh grad norm | extra expert calls | cumulative wall s | step wall s | peak reserved MiB | checkpoint sha256 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.0 | 1.0173 | 0.3775 | 0.8886 | 0 | 200.7 | 200.7 | 12216 | `36c6fd778be8d5428806ea01b3209ffa55bbb51f7a0eb0c2ac5334882d0cd9be` |
| 2 | 0.0 | 1.1575 | 0.2865 | 1.0895 | 0 | 372.7 | 172.0 | 12582 | `3ed276de6afc8a25cff4dd628f9415b8b2360a04ec68d4d56869e4c4a324cbdb` |
| 3 | 0.0 | 0.9128 | 0.2879 | 0.8364 | 0 | 543.4 | 170.7 | 12938 | `c852452b9196f54aa47c0e219118074f4f035fc52a6a84c3f185af24a8129f18` |
| 4 | 0.0 | 0.9936 | 0.3019 | 0.9251 | 0 | 715.2 | 171.8 | 13314 | `1739d66b9c2d42335ff95ae558ae43efba1a8e82bcf2f9a118b0de8539fa4653` |
| 5 | 0.0 | 1.3905 | 0.3843 | 1.2964 | 0 | 888.7 | 173.5 | 13314 | `e6c579071142193090ac3a2bf532ce02b702ad94ddc92e70858e0b11a714e80a` |
| 6 | 0.0 | 0.6598 | 0.1000 | 0.6472 | 0 | 1059.6 | 170.9 | 13314 | `317e2ef9e8752409a627ee225908158c4d922148661390d3e46b326787e147b9` |
| 7 | 0.0 | 0.5565 | 0.0563 | 0.5517 | 0 | 1260.2 | 200.6 | 11980 | `1ffbd9730090f7750dd8f440c5e26ef3b0f3d8860239b4e888be2af6b3d37234` |
| 8 | 0.0 | 0.4274 | 0.0665 | 0.4166 | 0 | 1429.2 | 169.0 | 12328 | `1c610c61bff368568c6d46f1639e52770552934f41efc37f52636328e3b793a5` |
| 9 | 0.0 | 0.3199 | 0.0707 | 0.3091 | 0 | 1600.9 | 171.6 | 12330 | `aaf6e1200aee0cea93cf2a2fb46a5da7261bac79fda50f5b9c2364c4d85639bc` |
| 10 | 0.0 | 0.5463 | 0.0687 | 0.5363 | 0 | 1769.5 | 168.7 | 12330 | `e5f7c3b0507bd050d2efc1e803b25b9251987cba1e7f8b82845778f91658384a` |
| 11 | 0.0 | 0.3866 | 0.0937 | 0.3627 | 0 | 1937.2 | 167.6 | 12330 | `4e1816537d3f3221d1a3fbd604d7eb4bc1cef668f16c447fe23a1706a866a1bf` |

### Donor arm

| update | alpha | grad norm | zh-my grad norm | my-zh grad norm | extra expert calls | cumulative wall s | step wall s | peak reserved MiB | checkpoint sha256 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 1.0215 | 0.3802 | 0.8903 | 8916 | 438.8 | 438.8 | 12216 | `1594921e04a7041c169480ca997e12f5c86fc1953ef35698c0286202fe34af8a` |
| 2 | 0.4375 | 1.1677 | 0.2864 | 1.0997 | 8374 | 965.8 | 527.1 | 12582 | `d7352c7ed12ca316b4d93bded3950c5e09c34d7cb8ce56e10aa17b2d68774517` |
| 3 | 0.375 | 0.9201 | 0.2863 | 0.8451 | 8092 | 1391.6 | 425.8 | 12938 | `163595739c2afeea89996790db2f90e29d1ef25c8e28403ee6b706b3bc164a9a` |
| 4 | 0.3125 | 1.0073 | 0.3010 | 0.9390 | 8476 | 1801.3 | 409.7 | 13314 | `d2a34ac0df64e9e7578640e9afb81eab63f21a74cbedffc99fbbdd53b61ac507` |
| 5 | 0.25 | 1.3483 | 0.3869 | 1.2501 | 8890 | 2225.1 | 423.8 | 13314 | `45e235a4638f71cf48a30630843001d180c03d3676e1234ab802994f4e96cf40` |
| 6 | 0.1875 | 0.6634 | 0.1006 | 0.6507 | 6920 | 2593.4 | 368.3 | 13314 | `7300c09b1adc66d8e6fefc67c420a9d3e5d7df443368736346b7dc3be343b765` |
| 7 | 0.125 | 0.5434 | 0.0551 | 0.5386 | 8288 | 3133.4 | 540.0 | 11980 | `bb1319b7c3c9a0dbb61a33da4ca40ece5ced711930c64d9e8011d9289f60f7f4` |
| 8 | 0.0625 | 0.4170 | 0.0664 | 0.4060 | 8010 | 3600.7 | 467.4 | 12328 | `d04ee7d9617322f773bdf14f05705205a74948a4b1a652328645ccdfd27553b7` |
| 9 | 0.0 | 0.3323 | 0.0701 | 0.3221 | 0 | 3770.5 | 169.8 | 12330 | `8a646b6113d2d9f75cc9f3741af4e7f36274979e1fa976a769975f5718402fe4` |
| 10 | 0.0 | 0.5725 | 0.0676 | 0.5628 | 0 | 3939.8 | 169.3 | 12330 | `134b0624ba502ca132f80776bafb3ddc1175db90de340c18cd26922e9871bfd9` |
| 11 | 0.0 | 0.3890 | 0.0933 | 0.3647 | 0 | 4106.1 | 166.3 | 12330 | `b6fe17d36fd3d1cb6c29d60ebf888f1ba43c58fa5ea6ea868e20485f328033a8` |


Per-update wall: direct 167.6–200.6 s; donor 368.3–540.0 s while alpha was positive and 166.3–169.8 s for the three pure updates. Donor accounting over the whole arm: 160 provider forwards, 65,966 extra deleted-expert calls, 32,006 expert-triple loads, donor_seconds 4040.82, at most 7 extra experts per token per forward, zero donor calls in updates 9–11. Both arms changed 672 adapter tensors and kept the 430 unauthorized tensors and frozen buffers identical (asserted again by the terminal verifier).

Observation, not a conclusion: the per-update global gradient norms of the two arms are close at every step (for example update 1: direct 1.0173, donor 1.0215; update 5: direct 1.3905, donor 1.3483). Whether the donor changed what was learned is a D04 question.

## Physical export (`evidence/direct/export-result.json`, `evidence/donor/export-result.json`)

| arm | output SHA256 | bytes | targets | untouched | changed elements | negative-zero no-ops preserved | wall s |
|---|---|---|---|---|---|---|---|
| direct | `69df1efda44a1d0197b6f2791b860c0874060c278fdbdfe4381a9989db5efe44` | 11,294,002,976 | 336 | 430 | 767,486,903 | 294 | 82.0 |
| donor | `d1fba3e3c90903de91ef9f12670478d6a3635ff19ca4dcac446a7455d121e9bd` | 11,294,002,976 | 336 | 430 | 767,732,001 | 294 | 83.0 |

The exporter read the anchor (SHA256 re-verified before and after), applied each rank-8 scale-2 delta to the 336 F16 tensors in the original GGUF layout, wrote every other byte unchanged and re-read the output tensor by tensor. Each export ran on CPU with CUDA hidden.

## Native verification (`evidence/direct/native-result.json`, `evidence/donor/native-result.json`)

The pinned `llama-server` (9 runtime hashes re-verified) loaded each exported model with context 2048, batch 512 and `--no-warmup`, and answered `/props`; no generation request was made.

| arm | status | peak VRAM MiB | GGUF architecture | expert banks vs anchor | wall s |
|---|---|---|---|---|---|
| direct | `NATIVE_LOAD_PASS` | 11265 | block_count 48, expert_count 64, expert_used_count 8 | identical, 47 layers | 27.56 |
| donor | `NATIVE_LOAD_PASS` | 11265 | block_count 48, expert_count 64, expert_used_count 8 | identical, 47 layers | 32.64 |

Bank shapes measured in the anchor and in both exports: gate and up `(64, 768, 1152)` on 47 layers; down `(64, 2048, 630)` on 23 layers and `(64, 2048, 432)` on 24 layers. No donor, K128, cache or sidecar is needed to load either model.

## Budgets

| item | cap | lease-held wall | verified compute (`d03-execution-result.json`) |
|---|---|---|---|
| GPU | 240 min | 108.05 min | 104.65 min |
| CPU | 120 min | 2.97 min plus evidence collection | 2.75 min |
| peak VRAM | 16384 MiB | 13314 MiB (training), 11265 MiB (native) | 13314 MiB |
| new free generation requests | 0 | 0 | 0 |
| longest GPU lease | 45 min | 43.5 min (`r37-d03-donor-0`) | — |

Host disk: every D03 lease was acquired, and the shared lease tool refuses an acquisition below its floor of 12,884,901,888 bytes; the ledger holds no refused acquisition for this holder. `df` at 08:14:26 UTC, after both exports, reported 112,177,926,144 bytes available on the work filesystem of 1,508,372,086,784 bytes (`evidence/host-disk-observation.json`). The two exports are 22,588,005,952 bytes in total; even adding that back leaves the filesystem below the 15% management target, so the target was out of reach before the exports. Pre-export free space was not persisted and is not claimed.

## Code changes and repairs, in order

The pack binds `ce8d2b67fa5a136aa093eee2691af200ba988f6c` through commit `71e5566`. After the independent static review, five source changes were made; each is one fix commit plus one manifest-binding commit.

| fix commit | change | when, relative to training |
|---|---|---|
| `16a086c` | parse the shared lease state when its empty `mt_units` field is `""""`; exact shape only, no bypass | before any model execution |
| `9f36540` | resolve the sibling `operator/` deployment path | during preflight bring-up, after a failed attempt that loaded the model |
| `041b80f` | resume from the persisted update count instead of a fixed 6+5 split; atomic partial receipts | before the first training update |
| `9e8a7e2` | correct one `mapping_and_targets` call | before the first training update; the first `direct-0` attempt stopped after 11.3 s without an update |
| `ce8d2b6` | derive expert-bank geometry and MoE hyperparameters from the frozen anchor instead of hard-coded constants | after both exports; the single post-training repair, recorded in `technical-repair-1.md` |

No source changed while a training segment was running. Training and export artifacts came from the bound sources `dcf4fd09…` (`train.py`) and `e8a45c4c…` (`export.py`) throughout. Whether the four pre-training bring-up fixes fall inside the contract's "one bounded technical repair" is left to the independent reviewer; they are listed here in full.

## Not claimed

No chrF++, no generation on evaluation data, no gate verdict, no D04 admission by this document. The exported models are research artifacts; nothing here is a product release. The checkpoints and models stay on the host (paths and SHA256 in `evidence/evidence-index.json`); only their hashes are in git.
