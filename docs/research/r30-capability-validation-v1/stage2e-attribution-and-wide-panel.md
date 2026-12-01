# R30 stage 2e: same-step attribution, router-LoRA arm, wide-panel confirmation

Status: research evidence on exposed panels. Not a formal quality claim.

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
| FLORES p78: K64 base Q4 | 36.17 | 29.05 | 50.49 | 18.17 | 53.71 | 30.41 | 36.33 | 32.61 | 2 |
| FLORES p78: router s54 | 40.04 | 30.64 | 55.31 | 19.91 | 57.13 | 34.36 | 39.56 | 35.34 | 0 |
| FLORES p78: router s107 | 36.55 | 30.46 | 53.84 | 20.25 | 58.41 | 33.27 | 38.80 | 33.50 | 1 |
| ALT dev42: K64 base Q4 | 34.23 | 36.83 | 47.15 | 11.58 | 59.27 | 31.81 | 36.81 | 35.53 | 0 |
| ALT dev42: router s54 | 37.66 | 42.03 | 50.25 | 12.65 | 60.20 | 33.75 | 39.42 | 39.84 | 0 |
| ALT dev42: router s107 | 35.68 | 41.85 | 48.94 | 12.20 | 61.66 | 32.41 | 38.79 | 38.77 | 0 |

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

## 3. Wide panel and source panel

Filled in by `stage2e-router-extend.sh` → `stage2c-wide.sh` (600-row public FLORES-dev panel with K64 base Q4,
K96 swap8 Q4 and the K128 Q4 proxy; then the zh-my/my-zh three-teacher source prompts, agreement only).
