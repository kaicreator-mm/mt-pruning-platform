# R35 wave01 / EXP-292 — actual first functional probes

Owner approved R35; R34 unchanged terminal. Formal plan JSON184590173742b4f84ef1454978dcad10e0db9f1c / MD d0c45ad05135a9266a30590ad323687c6dd7887a; main #30 R35. Exact code c557d787aad5aede8e813e653d3d94c22afce999/blob c94098df13beb2da8d5f3eb90c191617b06a0ae0, deployed SHA3e4a15431e1cebff02dd3fe2103752b4f7197d10559b2fe335d2e820419386f1. Deployment/selftest job_01M9815J6400VAAVEXJQ27JN2D rc0 (5 basic checks); CPU shared lease actual job_01M98162B300G1S0B9P8P40SMG rc0, 32.45s wall, CPU82.367s, peak1.6G; GPU0MiB at inventory and intermediate readback. No new GPU inference/training or candidate. One unrelated directory permission error during inventory; required source reads succeeded.

A01 scoped actual: old R33 dataset manifest and exact source lineage verified by existing pinned importer; 16 fit and16 holdout per direction,64 source groups,128 states (last prefill and midpoint forced decode); no source/article fit/holdout overlap, no native200 exact normalized-source overlap; historic held exposed, no near-duplicate guarantee or independent #13 access. Selected actual raw capture hashes verified (64), full Fusion file SHA rechecked, 1047 raw tensor/slot hash entries. Actual source-host result SHA ea03ac0a46628ecb32a5003c6868aed08a58d095c7c643f6be91640a103a64fd, durable ~/.cache/mt-pruning/r35-wave01-functional-v1/result.json; machine summary [wave01-functional-result.json](wave01-functional-result.json) commit5473fdb369755340666232d87ad93c5d833c2cda/readback job_01M9818TQ300VYZ9B10YZ2BD6Z. Full weight manifest retained on host, GitHub digest and full receipt pin, not claiming all individual hashes copied to GitHub.

A02 scoped common bridge: six actual MoE layers, each128 states;768/768 native top8 sets exact, scaled router weights within .005, max routed output reconstruction error2.3385% (contract15%), all finite. This validates this local quantized routed FFN reconstruction; not full block/attention/KV equivalence, no end-to-end outcome. N/M must verify route-specific bridge before training.

## L01 cross-layer identical normalized input
Evaluate each donor's own router/routed FFN on the target layer's exact captured normalized hidden input, compare to target's recomputed routed FFN. Same top8 budget; no cross-layer expert-ID identity. Relative error = ||donor-target||/||target||; zero-output control1.0.

| donor→target | held zh-my | held my-zh | mean cosine (all states) |
|---|---:|---:|---:|
|15→16|1.204347|1.238766|.145915|
|30→31|1.421970|1.343933|.091195|
|40→41|1.439153|1.351804|.046834|

All raw substitutions worse than zero-output relative error, so direct sharing NO_GO. Fit-only worst directional mean selected15→16 (fit1.248982/1.254708), before using held for decision; only that pair admitted to one bounded L02 *learnability* test, not physical candidate. It is a challenging gap, not a claim of equivalent computation. L02 freeze one low-rank depth-specific adapter on true same-state target, zero-output initialized with nonzero factor, equal-parameter control on donor-independent input or zero-output base, include identity/off and unadapted donor, source/phase weighting; no held fitting; both directions must meet inherited local absolute<=.15, relative improvement>=10%, worst source<=.25 before physical sharing, and compare phase-specific error. If fails, close pair and avoid repeating pair/rank sweep. No actual adapter fit yet.

## W01 actual channel deletion simulation
L15 fixed 768→512 channels, jointly prune Gate/Up output and corresponding Down input; importance = fit-only mean squared routed weighted activation times Down-column norm squared. Compare same count deterministic random and Down-column magnitude; exact original weights, output normalized to full *computed* routed output. No retraining. 56/64 slots observed fit,56 held-active,3 held-active not seen fit (magnitude fallback); avoid claim of complete expert coverage.

| method | held zh-my both | held my-zh both |
|---|---:|---:|
| activation contribution |.250907|.301863|
| magnitude |.535135|.526855|
| random |.543406|.537288|

Activation score reduces error vs magnitude by53.11%/42.71%, not translation gain. Held phase mean prefill .103436/.104154 vs forced decode .398377/.499571; clear phase gap, fit decode .212470/.187737. Source-balanced evaluation, historical selected panel. Gross theoretical L15 bank saving56,623,104B, alignment512 meets K block256, no physical model made. W01 positive relative functional signal, not acceptable absolute replacement; W02 READY for one bounded restoration training, with phase-aware matched training objective, actual 512 channel structure, untrained same mask and same-capacity magnitude control. Must freeze exact train-only source IDs, all channel indices, optimizer/steps/parameters, local target threshold and net bytes before training. Require both directional/phase retention and no source collapse; no sweep and no physical export before passing. Reuse original Q4-derived function target for local self-recovery; K128 teacher path only if actual evidence supports later, not assumed.

## Remaining scope
A00/A01/A02/L01/W01 scoped complete; L02/W02 ready to freeze and execute actual bounded training; N01/M01 independently READY, no artificial prerequisite from Loop/width. N01 new full source semantic units and explicit removable neural function (not previous n-gram coverage repeat), M01 actual joint channel alignment/merge (not mask swap). No new model or qualification; all formal gates untouched. Research allocation remains nonbinding. R35 four routes are active, not automatically advanced or eliminated.
