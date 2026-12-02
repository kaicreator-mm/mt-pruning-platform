# R30 stage 2b: sequence-level distillation of K64 from the K128 fast teacher

Status: research evidence on exposed panels (ALT official dev42, FLORES panel78). Not a formal quality claim.
Wide-panel confirmation follows in stage 2c.

## 1. Data

K128 Q4_K_M (n_cpu_moe 14) translated the 480 ALT train candidates (486 requests, all EOS, 34,505 tokens).
Automatic admission (`reviewed-v2/prepare-v3.py`) kept **425 rows**: zh-my 140, my-zh 137, en-zh 37, zh-en 37,
my-en 38, en-my 36; 29,323 target tokens. Rejected: 31 outputs with numbers absent from the source (real teacher
errors), 17 over length, 6 length-ratio outliers, 1 dropped >=3-digit number. An earlier strict numeral rule
(`data-strict-filter-387`, 387 rows) rejected legitimate month/unit spellings and the pronoun "၄င်း"; it was
replaced before training. Dev sets: ALT dev42 references and the pinned K128 F16 outputs for the same 42 rows.

## 2. Training (`train-v3.py`, run `r30-distill-v3-lr1e4`)

Batched trainer: 4 length-bucketed rows per step, 9.7 s/step (the R30 v2 trainer needed 9 s per row), peak
13.6 GB reserved. LoRA rank 8 alpha 16 on attention + dense/shared MLP, routed experts NF4-frozen; LR 1e-4,
warmup 10 + cosine to 0.1x, 428 steps = 4 epochs, seed 127. Checkpoints every half epoch.

Token-weighted train NLL by epoch: 0.259, 0.141, 0.066, 0.029 (memorisation of the 425 rows).
Held-out NLL at step 428: on K128 outputs my-zh 1.438→1.210 and my-en 1.449→1.100 improve, zh-en 0.734→0.886
and en-zh 0.464→0.564 worsen, zh-my/en-my unchanged; on ALT references every direction worsens by 0.22–0.36
except my-en. The late epochs are therefore not a uniform improvement; free generation decides.

## 3. Mixed-precision exports and free generation (pinned greedy)

| Checkpoint | LoRA rel. RMS | q4mp SHA256 (11,294,002,976 bytes) |
|---|---:|---|
| step 107 (epoch 1) | 0.61% | `d838f237c0a620103506ad90ef869c7cbd468eef79f209db3a18d12190104cfd` |
| step 214 (epoch 2) | 0.94% | `e91e7a14c92647b2d05e0c36c4f334988487cfcc7bd5121265ea177236c13956` |
| step 428 (epoch 4) | 1.12% | `b81e033c43d0f40de551043a2c326b4570837e1f14f7ad0001ec0070fb4d302e` |

Paths on the V100 host: `/home/cc/.cache/mt-pruning/r30-distill-v3/delivery/r30-distill-v3-lr1e4-s{107,214,428}/k64-q4mp.gguf`;
checkpoints `/home/cc/.cache/mt-pruning/r30-distill-v3/runs/r30-distill-v3-lr1e4/step-NNNN.pt`
(step 107 `4adf03a5501b70e4e53cf5c042a47a9dad60c1d9fa6ce97b788d67b6c1b36c9b`).

All three: `verify-mp.py` PASS (430 non-target tensors byte-identical to the control, targets equal to the merged F16).
Speed 114 tok/s, 11,295 MiB, same as the MP control.

FLORES panel78 (12 rows per direction), chrF++ vs FLORES references:

| Model | en-my | en-zh | my-en | my-zh | zh-en | zh-my | mean | zh-my/my-zh avg | 640-finish |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K64 base Q4 (incumbent robust64) | 36.17 | 29.05 | 50.49 | 18.17 | 53.71 | 30.41 | 36.33 | 24.29 | 2 |
| K64 base MP control | 30.40 | 29.46 | 50.25 | 18.22 | 52.10 | 27.93 | 34.73 | 23.07 | 4 |
| distill s107 MP | 32.71 | 30.36 | 52.89 | 19.33 | 57.08 | 34.13 | 37.75 | 26.73 | 2 |
| **distill s214 MP** | **41.33** | 29.39 | 52.34 | **20.94** | 56.78 | **34.22** | **39.17** | **27.58** | **0** |
| distill s428 MP | 35.69 | 28.87 | 54.21 | 18.47 | 58.15 | 33.98 | 38.23 | 26.22 | 1 |

ALT dev42 (7 rows per direction):

| Model | en-my | en-zh | my-en | my-zh | zh-en | zh-my | mean | zh-my/my-zh avg | 640-finish |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K64 base Q4 | 34.23 | 36.83 | 47.15 | 11.58 | 59.27 | 31.81 | 36.81 | 21.70 | 0 |
| K64 base MP control | 35.10 | 38.25 | 49.59 | 11.70 | 59.98 | 29.85 | 37.41 | 20.78 | 1 |
| distill s107 MP | 37.05 | 43.97 | 47.51 | 12.34 | 46.46 | 34.03 | 36.89 | 23.19 | 1 |
| distill s214 MP | 36.82 | 43.90 | 52.65 | 12.44 | 58.00 | 32.40 | 39.37 | 22.42 | 0 |
| distill s428 MP | 34.62 | 36.73 | 53.46 | 12.43 | 48.38 | 31.60 | 36.21 | 22.01 | 0 |

Agreement of the distilled checkpoints with the MP control is 43–53 chrF (zh-my/my-zh): the outputs changed
substantially, unlike the F16-ulp-level 8-step arms.

## 4. Reading

1. The two-epoch checkpoint (s214) is the best of the three on FLORES: +2.8 mean, +3.29 on zh-my/my-zh and no
   640-finish, with every direction at or above the incumbent K64 Q4 (+3.29 on the zh-my/my-zh average). On ALT it gains
   most on the English-target directions (en-zh +7.1, my-en +5.5) and slightly on zh-my/my-zh (+0.6/+0.9),
   losing on one zh-en sentence.
2. One epoch is weaker (a zh-en loop), four epochs overfit (ALT en-zh/zh-en fall back to the base).
3. Twelve rows per direction cannot establish the size of the gain; s214 (and s107 as the earlier point) go to the
   600-row public FLORES-dev panel against K64 base Q4, K96 swap8 Q4 and the K128 Q4 proxy.
