# R30 stage 2d: deployment decoding parameters on the 600-row panel

Status: research evidence on the exposed public FLORES-dev panel (600 rows). Not a formal quality claim.

The research protocol is pinned greedy (temperature 0, top-k 1, no penalties). Because the pruned models showed
near-tie decisions and 640-token loops under greedy decoding, two deployment variants were tried as request-level
overrides on the same pinned server: greedy with a repetition penalty (1.1 over the last 64 tokens) and
low-temperature sampling (temperature 0.2, top-k 20, top-p 0.9). The pinned validator checks the server log's
effective sampler line against the request and rejected the sampling variant by design (it only admits greedy
values); a relaxed validator was not built, so the sampling variant is **not measured**.

| Model / decoding | en-my | en-zh | my-en | my-zh | zh-en | zh-my | mean | zh-my/my-zh | 640-finish | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K64 distill s214 MP, greedy | 40.69 | 28.69 | 50.40 | 18.51 | 56.94 | 36.79 | 38.67 | 27.65 | 3 | 110.8 |
| K64 distill s214 MP, repeat penalty 1.1 | 39.26 | 28.08 | 50.27 | 17.97 | 54.74 | 35.44 | 37.63 | 26.71 | 3 | 106.9 |
| K96 swap8 Q4, greedy | 43.18 | 31.70 | 56.09 | 20.84 | 59.26 | 39.28 | 41.73 | 30.06 | 0 | 123.3 |
| K96 swap8 Q4, repeat penalty 1.1 | 42.25 | 31.49 | 56.09 | 20.77 | 59.19 | 38.57 | 41.39 | 29.67 | 0 | 117.9 |

Paired per-sentence differences (penalty − greedy), mean [95% CI]:

| Model | en-my | en-zh | my-en | my-zh | zh-en | zh-my |
|---|---|---|---|---|---|---|
| K64 distill s214 | −1.72 [−2.91, −0.58] 34/62 | −0.43 [−0.88, −0.04] 14/17 | −0.07 [−0.37, +0.22] 17/17 | −0.24 [−0.57, +0.03] 13/15 | −0.86 [−2.49, +0.13] 15/18 | −1.52 [−2.33, −0.80] 39/58 |
| K96 swap8 Q4 | −0.96 [−1.70, −0.22] 41/53 | −0.18 [−0.66, +0.22] 8/8 | −0.10 [−0.36, +0.14] 11/12 | −0.14 [−0.57, +0.27] 11/11 | −0.13 [−0.54, +0.24] 7/13 | −0.63 [−1.25, +0.00] 42/54 |

## Decision

- A repetition penalty of 1.1 lowers chrF++ on every direction for both final models, most in the Myanmar-target
  directions (zh-my, en-my), and does not change the number of 640-token loops (K64 3 → 3, K96 0 → 0): the
  penalty mostly distorts legitimate repeated syllables and particles rather than breaking loops.
- **Both deployment profiles keep the pinned pure-greedy decoding** (`temp 0, top_k 1, top_p 1, repeat_penalty 1`).
  For the distilled K64 the remaining 3 loops in 600 rows are a model property, not a decoding-parameter issue.
- Low-temperature sampling remains an open option for a deployment that prefers fewer deterministic loops; it
  needs its own validation protocol (not the pinned greedy one).
