# R38-R5 — Training-Driven Capability Recovery

Status: ACTIVE_RESEARCH. Parent issue #30; predecessor R38-R4 (`docs/research/r38-r4`).
Objective: recover zh-my / my-zh translation quality on the pruned K64 Fusion model
(`a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170`) through actual
fine-tuning, distillation and targeted mechanism work, with every candidate compared against
the same base model, data, budget and decoding.

## Task DAG

```text
R00 Historical asset reuse
A01 Training dataset construction      A02 Teacher output/state cache (later)
A03 Development and retention baseline B00 Training runtime optimization
B01 Multi-layer Adapter baseline  ->  B02 Adapter capacity/position optimization
C01 Translation knowledge distillation -> C02 Hidden-state distillation -> C03 Semantic fact recovery
D01 Trainable selective Loop        D02 Direction-aware N-gram/Engram
E01 Joint training and ablation     E02 Extended translation evaluation
F01 Quantization / GGUF / deployment   Z01 Research convergence and experience
```

## R00 / A01 / A03 — actual assets and data roles

- **Training**: the 110 ALT110 fit rows (55 my-zh / 55 zh-my, all `train_allowed`, max 253
  tokens). Owner authority "使用 ALT 数据微调" (2026-12-15) plus the R38-R5 D1 target of
  100-300 rows. B01 consumes one epoch plus 18 seeded repeats (9 per direction) = 128
  micro-samples, 9,911 supervised tokens (my-zh 1,058 / zh-my 8,853).
- **Fixed probe (32 rows)** and **generation panel (16 rows)**: the already approved OmniL2L
  calibration/selection evaluation groups (16 per direction), reused as a *revealed
  development* panel. They are never trained on. Generation uses the median-length 8 of 16
  per direction with `cap = min(192, max(64, reference + 48))`.
- **Excluded**: FT120 (HOLD), Native200 and #13 (protected), unadmitted synthetic candidates.
- **Runtime**: the R38-R4 real-fit driver stack (pinned i60/i61 GGUF bridge, chunked FP32
  response CE, AdamW, activation checkpointing, explicit final reload). Training and
  generation now run as separate bounded leases so a slow full-prefix evaluation cannot
  consume the training lease.

Panel preflight (`scripts/r38_r5/b01/panel.py`) authenticates the historical bundle,
builds the rows, applies the same validation the GPU worker uses, and records the source
hashes the worker verifies before touching the GPU.

## B01 — ordinary multi-layer Adapter baseline

Hypothesis: a four-layer rank-8 attention-output residual Adapter recovers pruned
translation ability that the single-layer rank-4 Adapter of R38-R4 could not.

| Item | Value |
|---|---|
| Layers | 3, 8, 15, 31 (evidence: routing gaps at 3/8, measured state drift at 15, largest unconfounded drift window at 31) |
| Adapter | `down` random, `up` zero; scale `alpha/rank = 2.0` |
| Trainable parameters | 131,072 |
| Optimizer | AdamW, lr 1e-4, weight decay 0.01, cosine schedule, 2 warmup steps |
| Batch | micro batch 1, gradient accumulation 4 → 32 optimizer steps |
| Precision | FP32 adapter, loss and optimizer state; frozen quantized base |
| Probe | same 32 rows before and after (teacher-forced response NLL) |
| Checkpoint | `B01/32.pt` with adapter, optimizer and RNG state, reloaded before use |

Layer evidence sources: `docs/research/r38-r2/a01/fit26-layer-stability.md`,
`fit38-router-margin-diagnostic.md`, `final-fit110-layer-map.json`,
`docs/research/r37/d01/live-l15-intermediate.md`, `docs/research/r37/d03/`.

Results and experience records are stored under this directory as they are produced.
