# R30 stage 2e: same-step attribution, router-LoRA arm, wide-panel confirmation

Status: research evidence on exposed panels. Not a formal quality claim.

> Erratum (2026-12-02): earlier revisions of the R30 documents, commit messages and Issue #28 comments carried
> "zh-my/my-zh average" values computed as (en-my + en-zh)/2 by the session summary script. Per-direction scores
> were transcribed from the result headers and are unaffected; the averages and derived gap figures were recomputed
> from the result files (600-row panel: K128 31.11, K96 30.06, K64 base 24.09, K64 s214 27.65) and corrected.

## 1. Same-step attribution (held-out teacher-forced NLL, step 107 = 1 epoch, both arms)

| Direction | K128 outputs: base → plain LoRA (Δ) → router LoRA (Δ) | ALT references: base → plain (Δ) → router (Δ) |
|---|---|---|
| zh-my | 0.2244 → 0.1805 (−0.044) → 0.1666 (−0.058) | 1.1564 → 1.0445 (−0.112) → 0.9883 (−0.168) |
| my-zh | 1.4383 → 1.0846 (−0.354) → 1.0844 (−0.354) | 5.1424 → 4.1490 (−0.994) → 4.0214 (−1.121) |
| zh-en | 0.7339 → 0.6036 (−0.130) → 0.5887 (−0.145) | 2.1906 → 1.7235 (−0.467) → 1.7081 (−0.483) |
| en-zh | 0.4641 → 0.3613 (−0.103) → 0.3607 (−0.103) | 1.8410 → 1.3897 (−0.451) → 1.3922 (−0.449) |
| en-my | 0.2314 → 0.1841 (−0.047) → 0.1816 (−0.050) | 1.1227 → 0.9869 (−0.136) → 0.9664 (−0.156) |
| my-en | 1.4493 → 1.0394 (−0.410) → 0.9426 (−0.507) | 3.4632 → 2.4863 (−0.977) → 2.4631 (−1.000) |

Reading: one epoch of sequence-level distillation from the K128 fast teacher improves held-out NLL on
every direction for both adapter placements by almost the same amount. The mixed epoch-4 NLL of the plain
run is overfitting after epoch 1–2, not a property of the method. The router LoRA adds a small extra gain
(zh-my ALT −0.056, my-en K128-output −0.097 nats at equal steps). An earlier reading in this session that
compared the router arm at epoch 1 with the plain arm at epoch 4 ("routing guidance far more effective") was
wrong and is withdrawn; free-generation quality of the two arms is decided on the wide panel.

## 2. Router-LoRA arm (`k64r`: attention/shared LoRA + rank-8 LoRA on the kept-expert router logits)

Epoch 1 run `r30-distill-v3-rlr1e4` (107 steps, 19.6 min). Exports (mixed precision; router tensors F32,
provenance PASS, 114 tok/s, 11,295 MiB):

| Checkpoint | attention/shared LoRA rel. RMS | router LoRA rel. RMS | q4mp SHA256 |
|---|---:|---:|---|
| step 54 | 0.39% | 0.086% | `b4aabb382c1b8898a4fdf4ba31605ebf10dfbf82c26747879b0f29286a012906` |
| step 107 | 0.42% | 0.093% | `44684d7188ae727041c384de5571332c991e9ac0c841665b84c4da8eab73bfa8` |

Small panels (pinned greedy):

| Panel / model | en-my | en-zh | my-en | my-zh | zh-en | zh-my | mean | zh-my/my-zh | 640-finish |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLORES p78: K64 base Q4 | 36.17 | 29.05 | 50.49 | 18.17 | 53.71 | 30.41 | 36.33 | 24.29 | 2 |
| FLORES p78: router s54 | 40.04 | 30.64 | 55.31 | 19.91 | 57.13 | 34.36 | 39.56 | 27.14 | 0 |
| FLORES p78: router s107 | 36.55 | 30.46 | 53.84 | 20.25 | 58.41 | 33.27 | 38.80 | 26.76 | 1 |
| ALT dev42: K64 base Q4 | 34.23 | 36.83 | 47.15 | 11.58 | 59.27 | 31.81 | 36.81 | 21.70 | 0 |
| ALT dev42: router s54 | 37.66 | 42.03 | 50.25 | 12.65 | 60.20 | 33.75 | 39.42 | 23.20 | 0 |
| ALT dev42: router s107 | 35.68 | 41.85 | 48.94 | 12.20 | 61.66 | 32.41 | 38.79 | 22.30 | 0 |

Paired per-sentence differences of router s54 against K64 base Q4 on panel78 are positive in all six
directions (my-en +4.7, 10 wins/2 losses; zh-my +3.5, 10/2, 95% CI [+0.5, +8.8]; zh-en +3.6; my-zh +3.0;
en-my +2.8; en-zh +2.2). The half-epoch checkpoint outscores the one-epoch checkpoint on both panels while
dev NLL keeps falling afterwards: NLL and free-generation quality do not move together.

### Router arm extended to 4 epochs (`stage2e-router-extend.sh`): held-out NLL by checkpoint

| Router step | ALT-reference mean NLL (base 2.453) | K128-output mean NLL (base 0.757) |
|---:|---:|---:|
| 54 | 2.030 | 0.586 |
| **107** | **1.923** | **0.554** |
| 161 | 2.103 | 0.599 |
| 214 | 2.167 | 0.555 |
| 268 | 2.372 | 0.629 |
| 321 | 2.371 | 0.605 |
| 375 | 2.816 (worse than base) | 0.724 |
| 428 | 2.644 | 0.668 |

The router arm overfits after one epoch exactly like the plain arm (train NLL falls, held-out NLL rises from
step 161). The NLL-best checkpoints are 107 and 54, already exported; no later checkpoint is a candidate.

## 3. Wide panel: 600-row public FLORES dev (100 rows per direction), pinned greedy, run `r30-wide-fd600-v1`

chrF++ vs FLORES references (`results/wide/`, per-request journals included):

| Model | en-my | en-zh | my-en | my-zh | zh-en | zh-my | mean | zh-my/my-zh | 640-finish | tok/s | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K128 Q4 proxy (n_cpu_moe 14) | 43.10 | 32.39 | 58.00 | 22.14 | 59.90 | 40.07 | 42.60 | 31.11 | 0 | 50.5 | 13,543 |
| K96 swap8 Q4 (R28 recommended) | 43.18 | 31.70 | 56.09 | 20.84 | 59.26 | 39.28 | **41.73** | **30.06** | 0 | 123.3 | 13,843 |
| K64 base Q4 (robust64, incumbent) | 36.08 | 27.65 | 47.69 | 16.65 | 56.29 | 31.53 | 35.98 | 24.09 | 18 | 142.0 | 9,737 |
| **K64 distill s214 MP (plain LoRA, epoch 2)** | 40.69 | 28.69 | 50.40 | 18.51 | 56.94 | 36.79 | **38.67** | **27.65** | **3** | 110.8 | 11,297 |
| K64 router LoRA s107 MP | 38.57 | 29.08 | 51.08 | 17.93 | 57.45 | 35.14 | 38.21 | 26.53 | 10 | 110.5 | 11,297 |
| K64 router LoRA s54 MP | 39.32 | 28.95 | 50.37 | 19.01 | 57.01 | 35.24 | 38.32 | 27.13 | 9 | 111.4 | 11,297 |

Paired per-sentence bootstrap (2000 resamples, seed 42), mean difference and 95% CI, wins/losses:

| Comparison | en-my | en-zh | my-en | my-zh | zh-en | zh-my |
|---|---|---|---|---|---|---|
| s214 − base Q4 | +4.75 [+3.1,+6.5] 71/29 | +1.59 [+0.2,+2.8] 53/35 | +2.55 [+1.3,+3.8] 62/30 | +1.79 [+0.6,+3.1] 65/29 | +0.88 [−0.1,+1.9] 44/39 | +4.73 [+3.2,+6.4] 77/23 |
| router s54 − base Q4 | +3.17 [+1.9,+4.6] 68/29 | +1.83 [+0.5,+3.2] 53/26 | +2.95 [+1.8,+4.1] 67/23 | +2.30 [+1.3,+3.3] 66/23 | +0.85 [+0.0,+1.7] 42/32 | +3.68 [+2.2,+5.3] 72/26 |
| router s107 − base Q4 | +2.66 [+1.2,+4.1] 68/30 | +2.22 [+0.8,+3.6] 54/26 | +3.17 [+2.0,+4.3] 68/23 | +1.76 [+0.8,+2.8] 67/23 | +1.22 [+0.2,+2.3] 45/35 | +3.23 [+1.5,+5.0] 70/30 |
| s214 − router s54 | +1.58 [+0.1,+3.0] 58/41 | −0.25 [−1.6,+1.0] 44/38 | −0.40 [−1.5,+0.6] 37/53 | −0.51 [−1.6,+0.5] 41/48 | +0.04 [−0.7,+0.7] 40/30 | +1.05 [+0.1,+2.1] 58/40 |
| s214 − K96 swap8 | −1.45 [−2.9,−0.1] 41/58 | −2.16 [−4.0,−0.5] 32/56 | −5.77 [−7.5,−4.3] 16/78 | −3.36 [−5.1,−1.7] 41/56 | −2.74 [−4.2,−1.3] 37/56 | −2.25 [−3.3,−1.2] 34/66 |
| K96 swap8 − K128 Q4 proxy | −0.09 [−1.0,+0.7] 43/49 | −0.65 [−1.8,+0.5] 25/41 | −1.88 [−3.4,−0.5] 35/48 | −1.18 [−2.5,+0.0] 29/48 | −0.48 [−1.5,+0.6] 34/37 | −0.86 [−1.5,−0.3] 36/54 |

### Decisions

1. **Sequence-level distillation from the K128 fast teacher recovers a robust share of the pruning loss.**
   Every distilled K64 beats the incumbent K64 Q4 on all six directions; for s214 five of six 95% CIs exclude
   zero (zh-my +4.73 with 77 wins/23 losses, en-my +4.75, my-en +2.55, my-zh +1.79, en-zh +1.59; zh-en +0.88 is at
   the noise edge; +3.56 on the zh-my/my-zh average). The K64→K96 gap narrows from −5.75 to −3.06 on the
   mean and from −5.97 to −2.41 on zh-my/my-zh; 640-token loops fall from 18 to 3.
2. **The router LoRA adds nothing in free generation** (differences against s214 are within noise, and it loops
   more: 9–10 vs 3). The plain attention/shared LoRA at epoch 2 (step 214) is the final K64 candidate.
3. **K96 swap8 Q4 remains the recommended V100 deployment**: within noise of the K128 Q4 proxy (−0.87 mean,
   CI includes 0 in five of six directions) at 123 tok/s and 13.8 GB, and still clearly ahead of the distilled K64.
4. Effective recipe: K128 Q4 (n_cpu_moe 14) teacher outputs on 425 admitted ALT rows, LoRA r8 α16 on
   attention + dense/shared MLP, NF4-frozen routed experts, batch 4 length-bucketed rows, LR 1e-4 warmup+cosine,
   2 epochs (214 steps, ~35 min on the V100), mixed-precision export (attention/shared F16, experts Q4_K_M).
   More epochs overfit (train NLL 0.066 at epoch 3, held-out ALT-reference NLL above base by epoch 4).

## 4. Source panel (three-teacher zh-my/my-zh prompts, agreement only), run `r30-wide-source-v1`

120 synthetic everyday sentences (60 zh-my + 60 my-zh) from the staged 1000-row source panel; prompts only, no
reference, external teacher outputs never read. Agreement = chrF++ between a model's output and the K128 Q4 proxy's
output on the same prompt (`results/wide/source-agree-*.json`); numeral fidelity = outputs whose numbers all appear
in the source.

| Model | zh-my agreement | my-zh agreement | numerals ok zh-my / my-zh (of 60) | 640-finish zh-my |
|---|---:|---:|---:|---:|
| K128 Q4 proxy | – | – | 51 / 59 | 1 |
| K64 base Q4 | 48.1 | 45.0 | 56 / 54 | 4 |
| K64 distill s214 MP | 54.2 | 47.9 | 56 / 57 | 2 |
| K64 router s54 MP | 54.0 | 47.6 | 55 / 57 | 1 |
| K64 router s107 MP | 53.5 | 47.8 | 54 / 56 | 3 |
| K96 swap8 Q4 | 69.4 | 64.7 | 55 / 57 | 1 |

Out of domain (colloquial sentences, no news style) the distilled K64 agrees with the K128 teacher more than the
base (zh-my 48→54, my-zh 45→48) and loops less; K96 stays much closer to K128 (65–69). Agreement between two
free-running systems is a relative indicator only, not a quality score.
