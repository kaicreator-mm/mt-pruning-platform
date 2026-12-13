# R38-R4 W1 — T01 error-focused CE and directional probe experience

## Actual interim evidence (2026-12-13)

At 06:44:07 UTC, readback job job_01M9Q29T8900JNVERH0W2MJQ2E verified the M02 worker active, GPU 11533 MiB used, 4612 MiB free, 34% utilization. BASE 2/2 actual generation results, UNIGRAM 12/12 actual optimizer steps; remaining generation and other memory arms still pending. Checkpoint reload at step 8 completed and step 12 checkpoint receipt exists. L01 and R01 controllers active, waiting. No inference of future success.

The exact same four fit-only probe rows before/after training contain 30 my-zh response tokens and 283 zh-my response tokens. Ordinary Unigram NLL: overall 0.9270451344 -> 0.9231235842; accuracy 0.8083067093 -> 0.8051118211. my-zh NLL 1.3868095130 -> 1.3769773766, accuracy 0.8000 unchanged; zh-my NLL 0.8783068611 -> 0.8750118748, accuracy 0.8091872792 -> 0.8056537102. Shuffled address aggregate NLL 0.9294438423. Off-before/off-after receipts identical SHA256 e27c2bb00384ae318bdc9411e65c23dc1e2f79f7e61949cc1aeb7d0b7d53b1d1. The modest diagnostic loss improvement is not translation-quality improvement; one fewer correct token overall. Direction weights are highly unequal even with equal numbers of groups.

## T01 scope and actual deployment

Read the existing R38-R2 teacher crosswalk and response provenance records: 110 fit groups have historical teacher ID/direction/model bindings, 56 exact historical K128 distillation targets and 54 human-reference targets. Teacher correctness and same-prefix soft target evidence are NOT_ESTABLISHED. Do not equate a historical completion or hard target with a same-prefix distribution. No new teacher calls or KD in this wave.

Implemented CE-only fallback under T01: BASE / CE / ERROR_CE, identical Unigram memory geometry, seed, fresh initialization, AdamW, training rows and evaluation decoding. Trainable arms each 12 steps, maximum 24 total, six actual generation requests cap. Error-weighted arm applies detached 1.5 weight to currently mispredicted response tokens and 1.0 otherwise, normalizes over the full response across chunks; no masking of correct tokens, no new labels, EOS included. Both arms measured with ordinary unweighted CE at evaluation. CPU fixtures passed 5/5 (uniform equivalence, weighting, finite gradient, all-correct equivalence and normalization). Existing shared 12 fit train rows; separate 4 fit-only probe and 2 generation rows, remaining available pool only three groups/direction after excluding all registered prior panels and R01 new technical rows. Freeze panel before outputs; no independent quality claim. Exact local source and preflight stored in ../t01/w1-error-ce-preflight.json.

Launch job job_01M9Q290PZ00QT9VCCHN2TECKZ EXIT0. T01 controller el03-r38-r4-w1-error-ce-v1.service invocation 64eeeb0416594f629ef0be6151c99bec active; worker not started at 06:44:07 UTC. Wait for M02, L01, R01 controllers to stop, then existing resource guard admission; no GPU lease during wait, no dependence on unrelated scientific positives. Total wait bound 19800 s, service cap 27900 s. New GPU scientific outcome not yet available.

## New methods and limits

- Inspect per-direction losses and accuracy, token counts and paired actual generation, not pooled NLL alone. Here the token imbalance is 9.43:1; do not treat a balanced number of examples as balanced token evidence. Source-grounded semantics still required.
- Negative controls: exact off equivalence and shuffled addressing complement, but do not replace, matched trained controls and generation.
- A limited, preregistered CE objective comparison can advance training methodology without inventing teacher soft labels. Do not directly compare the weighted training objective with unweighted NLL.
- Existing lawful fit pool is nearly exhausted for fresh within-fit probes under current registered exclusions. Reuse training panels where lawful, keep probes distinct; future broader quality experiments require real expanded-fit and independent-role authority, not artificial duplicates. POI still candidate-only.
- Local serial execution M02 -> L01 -> R01 -> T01, preserve checks and negative results; no formal DAG node closure, no new data or teacher rights.

