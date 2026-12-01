# R30 stage 1: mixed-precision export, fast K128 teacher, and greedy-decoding sensitivity

Status: research evidence on exposed panels (ALT official dev42, 7 rows per direction; FLORES panel78, 12 groups).
No formal quality claim. Scripts: `reviewed-v2/stage1-eval.sh`, `verify-mp.py`, `evaluate-models.py`, `agree.py`.

## 1. Mixed-precision exports (pinned quantizer, `--tensor-type-file mp-rules.txt`)

| File | Bytes | SHA256 |
|---|---:|---|
| `r30-k64-distill-v2/mp/robust64-q4mp.gguf` (control) | 11,294,002,976 | `de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d` |
| `mp/teacher-q4mp.gguf` | 11,294,002,976 | `6f1bcb313ab001362bdea781ea36224435464edb2673069d8906ce25917ea102` |
| `mp/reference-q4mp.gguf` | 11,294,002,976 | `3d27b14a024bc819795903b7ca3bc11c04657672b8128e819864df4079c30b22` |
| `r30-fast-teacher-v1/k128-q4_k_m.gguf` | 18,236,702,240 | `5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619` |

Tensor types in the q4mp files: 336 LoRA targets F16, 119 Q4_K, 24 Q6_K, 287 F32. Provenance
(`results/mp-verify-*.json`): for both arms all 430 non-target tensors are byte-identical to the control and every
F16 target payload equals the merged F16 file, so tuned-vs-control differs by exactly the merged LoRA delta
(32.9% / 34.4% of target elements, i.e. at the F16 rounding level).

## 2. The 8-step LR 2e-5 arms re-exported in mixed precision (pinned greedy protocol)

| Panel | Model | en-my | en-zh | my-en | my-zh | zh-en | zh-my | mean | 640-finish |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ALT dev42 | K64 base Q4 | 34.23 | 36.83 | 47.15 | 11.58 | 59.27 | 31.81 | 36.81 | 0 |
| ALT dev42 | K64 base MP | 35.10 | 38.25 | 49.59 | 11.70 | 59.98 | 29.85 | 37.41 | 1 |
| ALT dev42 | teacher-8 MP | 35.69 | 38.25 | 50.50 | 13.02 | 59.45 | 34.38 | 38.55 | 0 |
| ALT dev42 | reference-8 MP | 35.58 | 35.69 | 50.22 | 12.14 | 58.90 | 33.08 | 37.60 | 0 |
| FLORES p78 | K64 base Q4 | 36.17 | 29.05 | 50.49 | 18.17 | 53.71 | 30.41 | 36.33 | 2 |
| FLORES p78 | K64 base MP | 30.40 | 29.46 | 50.25 | 18.22 | 52.10 | 27.93 | 34.73 | 4 |
| FLORES p78 | teacher-8 MP | 36.44 | 29.46 | 51.37 | 17.44 | 52.57 | 27.83 | 35.85 | 3 |
| FLORES p78 | reference-8 MP | 36.39 | 29.46 | 52.06 | 17.36 | 52.41 | 27.45 | 35.86 | 3 |

Speed/VRAM (full GPU): MP 112–114 tok/s, 11,295 MiB; pure Q4 143 tok/s, 9,735 MiB.

## 3. Greedy decoding of the pruned model is chaotic at the F16-ulp level

Identical outputs between variants on the same rows:

| Pair | ALT dev42 | FLORES p78 |
|---|---:|---:|
| base MP vs base Q4 (attention/shared precision only) | 10/42 | 13/72 |
| base MP vs teacher-8 MP (exact 0.018% delta) | 22/42 | 46/72 |
| base MP vs reference-8 MP | 23/42 | 45/72 |
| teacher-8 MP vs reference-8 MP | 25/42 | 42/72 |
| base Q4 vs Q4-requantized arms (native84, quantization noise) | 18/42, 16/42 | n/a |

First divergence typically occurs within the first 30 generated tokens. The 640-token loops concentrate on the same
fragile sentences (panel78 groups 534/703) and which variant falls into one is close to random. Consequences:

1. The native84 chrF++ moves of the Q4 arms were noise, now confirmed from the clean side: with the exact delta the
   arms stay close to the MP control (cross-model chrF between MP models mostly 80–95, one my-zh pair 59; the same MP
   models agree with the pure-Q4 control only at 54–74), and the two arms become each other's nearest neighbour
   (zh-my 90 / 95).
2. Seven- or twelve-row panels cannot rank candidates: a precision change alone moves en-my by -5.8 on panel78.
   Candidate selection moves to the 600-row public FLORES-dev panel (`panels/flores-dev600.json`, superset of the 12
   frozen groups; devtest never read) and reports 640-finish counts explicitly.
3. Deployment decoding parameters deserve their own measurement: near-tie decisions under greedy decoding are what
   turns into loops; a low-temperature or repetition-penalized profile is evaluated for the final candidate.

## 4. Fast K128 teacher: Q4_K_M with partial CPU MoE (`--n-cpu-moe`), FLORES panel78

| Profile | tok/s | prefill ms/token | VRAM MiB | mean chrF++ | zh-my / my-zh |
|---|---:|---:|---:|---:|---|
| K128 F16 pinned (`--n-cpu-moe 40`, R28) | 8.76 | – | 13,001 | 42.37 | 35.85 / 20.58 |
| K128 Q4 n24 | 35.3 | 11.09 | 10,077 | 41.29 | 36.57 / 20.41 |
| K128 Q4 n18 | 39.3 | 8.75 | 12,123 | 41.45 | 36.64 / 20.41 |
| **K128 Q4 n14** | **48.1** | 6.94 | **13,515** | **41.77** | 37.44 / 20.41 |

Agreement with the pinned K128 F16 rows (`results/fastteacher-agree-*.json`): chrF++ ~80.5 both ways, 22/72 identical
outputs; the two Q4 profiles agree with each other at 96 (59/72 identical). K128 Q4 is therefore a K128-class teacher
with the same quality level within panel noise but different surface realizations; it is used only to generate
distillation targets and as the K128 reference on the 600-row panel (labelled "K128 Q4 proxy"). The pinned K128 F16
remains the reference wherever its rows exist (ALT dev42, panel78).

## 5. Decisions

- Distillation targets: K128 Q4 (n14) outputs on the 480 ALT train candidates, automatically admitted
  (`prepare-v3.py`: EOS, length, script, numeral consistency with the source, no loop, no duplicates, no dev overlap).
- Trainer: batched v3 (`train-v3.py`), LR 1e-4 with warmup+cosine, periodic checkpoints; every export is mixed precision.
- Neither 8-step arm is a candidate. No merge-strength sweep (no retained signal to scale).
