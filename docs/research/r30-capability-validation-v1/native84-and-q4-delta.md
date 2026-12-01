# R30 native84 terminal + Q4 LoRA retention diagnosis

Status: research evidence only (ALT official dev, 7 rows per direction). No formal quality claim.
Source: V100 (CC-LAN200), shared lease; driver `reviewed-v2/resume-pipeline.sh`, diagnostic `reviewed-v2/q4-delta.py`.

## 1. Pipeline terminal

Gateway job `job_01M8S4F7G900EDAF53EFY1WWY9` stopped after the teacher Q4 step: at 2026-12-01T15:51:29Z the
reference-merge lease was refused with `CPU_BUSY load1=8.02>=6.0` (16-thread quantize build just finished).
No V100 process, unit or lease was left behind (lease `null`, GPU 0 MiB). Teacher F16 merge + Q4 were terminal and
re-hashed on site, so only the remaining steps were resumed with the same receipt pins and lease wrapper
(`native84-pipeline-resume.log`):

| Step | UTC | rc | Artifact SHA256 |
|---|---|---:|---|
| reference F16 merge | 16:02:04–16:05:06 | 0 | receipt `c73d231155aa872f36e26342dd63a15005a8285d8014ad7aa5f9a93eccc4b3d4`, F16 `4e3b3162c49324cc72fec08acf2fe9fdf4d44b9d4aedef46144bb5a22938a166` |
| reference Q4_K_M | 16:05:06–16:08:42 | 0 | `4e24f8ac8659f12a49e4673ee8e39b3a7f8337489be69de1effe33fe08456ea2` (same_untouched 430, changed 336) |
| native84 (2 arms x 42) | 16:09:12–16:10:41 | 0 | result `6219c0993e066579e5480c5f3da89e0726be2727c0f8fef2efe69370c5e929ee` |

Teacher arm (earlier, job terminal): merge receipt `a3842fec…c120e1b`, F16 `07951dfa…d8a98b8`, Q4 `9b90dc8c…398c87b4`.
Both training receipts were re-read: 8 real optimizer steps each (GPU allocated ~8.7 GB, reserved ~11.3 GB).
The reference arm's low host memory peak (1.6 GB vs 34 GB) is page-cache reuse of the already-read 31 GB weights, not a
missing model load.

## 2. Five-model ALT dev42 comparison (greedy, chrF++ vs ALT references)

| Direction | K128 F16 | K96 Q4 | K64 Q4 base | K64 teacher-8 (Q4) | K64 reference-8 (Q4) |
|---|---:|---:|---:|---:|---:|
| zh-my | 34.87 | 33.69 | 31.81 | 30.88 | 32.89 |
| my-zh | 14.59 | 12.88 | 11.58 | 11.61 | 11.61 |
| zh-en | 66.30 | 64.97 | 59.27 | 58.90 | 58.52 |
| en-zh | 43.58 | 42.55 | 36.83 | 38.01 | 38.01 |
| en-my | 37.98 | 34.26 | 34.23 | 29.39 | 30.34 |
| my-en | 58.68 | 54.28 | 47.15 | 49.44 | 48.90 |
| mean 6 | 42.67 | 40.44 | 36.81 | 36.37 | 36.71 |
| zh-my avg | 24.73 | 23.29 | 21.70 | 21.25 | 22.25 |
| decode tok/s | 8.76 | 123.5 | 142.8 | 142.9 | 142.5 |

Output identity on the 42 rows: teacher vs base 18/42 identical texts, reference vs base 16/42, teacher vs reference 16/42.
Both tuned arms have one `length` finish in en-my (640-token loop; the base output was a normal EOS sentence), base has none.
Output tokens: base 2975, teacher 3478, reference 3456. The two arms train on different targets yet move in the same
direction with identical scores on en-zh and my-zh.

## 3. Q4 LoRA retention (control Q4 vs tuned Q4, 336 merged tensors)

| Metric | teacher-8 | reference-8 |
|---|---:|---:|
| LoRA delta, relative RMS at F16 | 0.0179% | 0.0194% |
| Q4 delta vs control, relative RMS | 0.992% | 1.041% |
| energy ratio Q4 delta / LoRA delta | 55.4 | 53.8 |
| cos(Q4 delta, LoRA delta) | 0.019 | 0.020 |
| weights whose Q4 code changed | 6.44% | 7.05% |

## 4. Reading

1. The 8-step LR 2e-5 update is below the Q4_K_M quantization step: re-quantizing the 336 LoRA targets replaces the
   update with quantization noise ~55x its energy and orthogonal to it. The Q4 "distilled" models are effectively the
   base plus ~1% RMS noise on attention/shared weights. The chrF++ moves in section 2 are the effect of that noise
   (two different targets, same pattern), not of distillation. Decision: neither arm is a candidate.
2. The pruned model is in a perturbation-sensitive regime: 1% weight noise changes more than half of the greedy outputs
   and can trigger or remove degenerate loops. Seven-row-per-direction panels cannot resolve effects of this size.
3. Any QLoRA improvement must be exported with the adapted tensors kept in F16 (mixed precision: routed experts on the
   pinned Q4_K_M mixture, attention/shared/dense targets F16, `mp-rules.txt` -> 10.8 GiB, fits V100). This makes
   tuned-vs-control differ by exactly the merged F16 delta. Low-LR "merge strength" diagnostics (0.25/0.5/1.0) were
   skipped: there is no retained signal to scale.
4. K64's visible deficits against K128 are number and named-entity errors (e.g. "10 weeks" -> "one week",
   "93rd minute" -> "23rd minute", "Xbox 360" -> "XBOK320"), which K128 translates correctly. ALT references are noisier
   than K128 outputs, so K128 outputs are the better training target and a useful silver reference.

## 5. Next

Mixed-precision re-export of the three models and a K128 Q4_K_M fast-teacher profile are being validated
(`stage1-eval.sh`), then wider FLORES-dev evaluation (600 rows), K128 teacher generation on the 480 ALT train candidates,
and batched distillation (LR 1e-4, periodic checkpoints) with mixed-precision export.
