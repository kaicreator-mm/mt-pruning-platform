# R30 P1: expert trajectory / knowledge map (existing routing evidence, no new inference)

Source: `reviewed-v2/knowledge-map.py` on the R19 calibration marginals
(`run-d01b-r19/baseline/stats.npz`, 24 sentences x 6 directions, prefill/decode mass per layer/expert)
and the R19 per-position traces (48 validation sentences; K128 and the physical R19 K96 on identical
teacher-forced inputs). Raw output: `results/knowledge-map.json`. **Everything below is marginal routing
statistics and co-occurrence; it is not expert function or causal proof.**

## 1. K64 (robust64) mask view

| View | kept routing mass |
|---|---:|
| mean over layers/directions | 79.4% (min layer 71.3%) |
| prefill / decode | 79.3% / 79.4% |
| by direction | zh-my 80.4, my-zh 79.2, zh-en 78.6, en-zh 79.9, en-my 80.4, my-en 77.8 |
| decode by direction | my-zh 81.3, en-my 80.9, en-zh 80.8, zh-my 80.3, **zh-en 76.4, my-en 76.9** |
| within K128's actual top-8 (traces) | 20–24% of selected mass hits a pruned expert; layers 1–15 23–25%, layers 16–47 18–21% |

Weakest layers (lowest kept mass): **3, 1, 9, 4, 8, 12, 10, 6** (all in the first 15 layers; kept mass 73–79%),
then 34 and 15. Late layers keep 81–87%. Early-layer routing is the most distributed, so uniform K=64
loses most there; the two English-target directions lose most at decode time, matching FLORES
(my-en -14.4, zh-en -6.3 for K64).

## 2. Trajectory structure (K128 traces, 10,147 positions)

- Adjacent-layer Jaccard of a token's top-8 expert sets: 0.48 — about half of the selected experts change
  between consecutive layers; 9,188 distinct top-1 trajectories over 47 layers (per direction+position),
  i.e. top-1 paths are nearly unique per token.
- Pruned-expert co-activation partners inside the same token's top-8 are diffuse: the top kept partner
  carries 7–33% of the pruned expert's co-activation mass in the worst layers. No single obvious
  substitute per pruned expert, which lowers the expected value of whole-expert merging.

## 3. Teacher -> student routing divergence (K128 vs physical R19 K96, 14 aligned traces)

Mean Jaccard between K128's and K96's top-8 per layer 0.68 (min 0.645). K96 places 14.1% of its routing
mass on experts outside K128's top-8 ("substitute mass"; 15.1% in layers 1–15, 13.6% later). The pruned
router therefore re-routes a substantial share of each token's processing to experts the teacher did not
select; routing distributions of teacher and student are not the same space and must not be aligned directly.

## 4. Use for the K64 recovery work

- Early layers (1–15) are where compensation has the most to recover; a router-weight adaptation or a
  per-layer expert budget would target them first (runtime supports uniform K only, so merging or
  trained compensation are the feasible paths).
- The numbers support treating the lost ~20% mass as the pruning damage and measuring any change by real
  translation; no mask change is made from this map alone.
