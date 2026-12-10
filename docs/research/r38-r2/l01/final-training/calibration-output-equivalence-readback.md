# Calibration output-equivalence readback

Actual source job job_01M9GBB6D400QMG27RAAB5FW48 rc0 at 2026-12-10T16:07Z. Rehashed 23 calibration terminal files against sealed terminal digests and each decoded prediction against its stored SHA256. No raw predictions or prediction hashes exported in the aggregate report. Three complete six-arm my-zh groups; fourth group has five of six requests, excluded from aggregate. No selection output accessed.

| Comparison | Identical decoded text | Changed | Sentence chrF++ deltas on complete groups |
|---|---:|---:|---|
| L3_LOOP vs L3_PAR | 1 | 2 | -0.6630, 0, -1.7441 |
| L15_18_LOOP vs L15_18_PAR | 2 | 1 | +0.7215, 0, 0 |
| L3_LOOP vs FUSION_OFF | 2 | 1 | 0, 0, -11.1792 |
| L15_18_LOOP vs FUSION_OFF | 2 | 1 | +0.7215, 0, 0 |
| L3_RESIDUAL vs FUSION_OFF | 3 | 0 | 0, 0, 0 |

Distinct decoded predictions per group: 3,1,3. Text identity is a behavioral observation, not logit/hidden-state parity or semantic acceptance. Different output with equal score must not be treated as equivalent; equal output does not establish absence of trained-state changes. Independent source-grounded semantics remains pending. Preserve all identical and changed outputs in the existing equal-arm review protocol. No pruning, training, inference, candidate selection or gate change is authorized by this auxiliary analysis. Active V3 pinned branch unchanged.
