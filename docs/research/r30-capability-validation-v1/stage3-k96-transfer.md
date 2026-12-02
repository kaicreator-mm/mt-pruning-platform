# R30 stage 3: transferring the distillation recipe to K96 (swap8-96)

Status: research evidence on exposed panels. Not a formal quality claim.

## 1. Setup

Same teacher outputs (425 admitted ALT rows), same LoRA placement (attention + dense/shared MLP, routed experts
NF4-frozen), LR 1e-4 warmup+cosine. K96 leaves no room for batching on 16 GB: batch 1, 425 steps = 1 epoch,
checkpoints every 53 steps; the run was interrupted at step 88 by a V100 host reboot (2026-12-01T23:53Z, back
02:33Z) and resumed from step 53 (84.9 min total, peak 12.7 GB reserved). Control: the same mask in mixed
precision (`mp/swap8-96-q4mp.gguf`, 15.6 GB).

| Checkpoint | LoRA rel. RMS | q4mp SHA256 (15,596,709,536 bytes) |
|---|---:|---|
| step 212 (half epoch) | 0.70% | `1ecf7a1853a8c08e16a9aa215a512d09d8782cb24a62977d5b92bc0bbf2d6d19` |
| step 425 (one epoch) | 0.74% | `bb1b12f227e2dcedfc77892fbbd0f201712cfd67c25bca4d51ff1911ef2d48d4` |

Both exports: provenance PASS vs the K96 mixed-precision control; full-GPU residency 15,403 MiB, 101 tok/s.

## 2. Why there was little to recover

Teacher-forced NLL of the base K96 on the K128 F16 dev outputs is already low (zh-my 0.063, en-my 0.082,
en-zh 0.232, zh-en 0.277, my-zh 0.570, my-en 0.661) against K64's 0.224 / 0.231 / 0.464 / 0.734 / 1.438 / 1.449.
After one epoch: ALT-reference dev NLL improves slightly on all six directions (my-en 3.04→2.62, my-zh 4.53→4.26,
others −0.02…−0.13); NLL on K128 outputs is mixed (my-en 0.661→0.515 better, en-zh 0.232→0.246 worse).

## 3. Free generation (pinned greedy)

| Panel / model | en-my | en-zh | my-en | my-zh | zh-en | zh-my | mean | zh-my/my-zh | 640-finish |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLORES 600: K96 swap8 Q4 (incumbent) | 43.18 | 31.70 | 56.09 | 20.84 | 59.26 | 39.28 | 41.73 | 30.06 | 0 |
| FLORES 600: K96 distill s212 MP | 43.23 | 30.23 | 56.30 | 20.87 | 59.22 | 39.36 | 41.53 | 30.11 | 0 |
| FLORES 600: K96 distill s425 MP | 43.17 | 31.85 | 56.76 | 20.78 | 59.07 | 39.22 | 41.81 | 30.00 | 0 |
| ALT dev42: K96 swap8 Q4 | 34.26 | 42.55 | 54.28 | 12.88 | 64.97 | 33.69 | 40.44 | 23.29 | 0 |
| ALT dev42: K96 MP control | 34.67 | 40.98 | 55.64 | 13.92 | 65.15 | 36.34 | 41.12 | 25.13 | 0 |
| ALT dev42: K96 distill s212 MP | 34.96 | 40.36 | 56.58 | 13.81 | 65.60 | 36.00 | 41.22 | 24.90 | 0 |
| FLORES p78: K96 swap8 Q4 | 42.23 | 30.86 | 60.67 | 20.51 | 57.59 | 36.31 | 41.36 | 28.41 | 0 |
| FLORES p78: K96 distill s212 MP | 44.33 | 29.90 | 62.12 | 19.44 | 58.04 | 37.47 | 41.88 | 28.45 | 0 |

Paired bootstrap on the 600-row panel, distilled s425 − K96 swap8 Q4: en-my +0.18 [−0.6,+0.9], en-zh +0.15
[−0.9,+1.3], my-en +0.54 [−0.3,+1.3], my-zh −0.20 [−1.2,+0.8], zh-en −0.31 [−0.9,+0.3], zh-my −0.16 [−0.7,+0.4];
10–43 of 100 outputs per direction are identical. s212 is the same within noise (my-zh −0.90 [−1.9,+0.05]).

## 4. Decision

The recipe that recovers about half of K64's pruning loss has **no measurable effect on K96**: K96 is already
within noise of the K128 Q4 proxy and its routing mass is mostly intact, so there is little left for
sequence-level distillation to restore. The incumbent `swap8-96-q4_k_m` (123 tok/s, 13.8 GB) stays the best K96 and
the recommended V100 deployment; the distilled K96 (101 tok/s, 15.4 GB) is not a candidate. Closing the remaining
K96↔K128 gap (my-en −1.9, my-zh −1.2 on the wide panel) would need a different lever (more data / epochs with
regularisation, or logits-level KD), which was not pursued.
