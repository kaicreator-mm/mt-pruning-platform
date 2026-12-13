# R38-R4 quantity role, classifier and explicit stage diagnosis (2026-12-14)

## Actual bounded CPU attempt
Independent code-mode JavaScript, 30 authored comparisons (6 targeted regression cases, 24 new cases including adversarial semantic counterexamples). No model weights, training data, GPU, protected panels, or optimizer. Fixtures are authored and run in the same development session, not independent held-out evaluation. Source commit b62dc44aa9edff1709f82009ebf87d552fbdad63, scripts/r38_r4/t01/quantity_role_unit_stage_probe.js. Complete per-case actual and expected status, parsed fields and reasons in docs/research/r38-r4/experience/artifacts/quantity_role_unit_stage_probe.json, commit 589bd65f5bf6ed979e30222afd25dd8b65622569, blob 41e66e921af91e330cb5f67aaf6d4962ff0fcb68; GitHub readback verified all 30 records and reported counts.
Previous probe 23 results verified in GitHub readback (commit a8b1ec4b9904e0f19cf2829b8ba691e0062ff62d, blob de33bcd0d9c72e9e008e1659b5c9f39fd048df8b); previous role-only metric 21/23, two false matches (unit and positive sequence). Not directly comparable to this new panel. Prior source and full result preserved; no silent relabeling. New parser distinguishes supported quantity value/polarity, coarse classifier family and explicit FIRST/REMAINDER/NEXT stages, abstains if scoped role ambiguous or one side lacks explicit stage. It does NOT resolve actual noun identity, action predicate, unrecognized temporal modifiers, or arbitrary unit conversions.

| Expected status | Cases | Correct |
|---|---:|---:|
| Compatible |8|8|
| Conflict |10|6|
| Abstain |12|12|
| Total |30|26|

All six targeted regression expectations met: distinguish bottle vs generic classifier, explicitly swapped first/next quantities, abstain on missing explicit order, allow reordered affirmative/rejected clauses, detect polarity swap, abstain on missing first-stage marker. These are purpose-designed tests, not evidence of generalization. Four deliberately retained false compatible results:
- water vs oil with same bottle count
- purchase vs deliver with same count/unit
- missing tomorrow temporal modifier
- books vs generic merchandise with count 5 and generic classifier
No false conflict on eight compatible fixtures; 4/10 expected semantic conflicts missed. "COMPATIBLE" means only supported fields compatible, never translation accepted. Ambiguous classifier mapping is not universal semantic unit equivalence. No more rules added merely to fit these known counterexamples; keep as limited diagnostic for quantity/factual probes, not quality gate or automatic decoding repair. No GPU dispatch justified by this diagnostic alone.

## Live V100 and predecessor disposition
Initial Gateway job_01M9RJA9M900T6PWEARHCPD70Z at20:43:15Z; final job_01M9RJCQPC003Y5ZH9BP0SKJB4 at2026-12-13T20:44:35Z: b05 remains active, 24/36 long-context result files, GPU11443MiB/40% utilization sampled. Original numeral v1 RESOURCE_DEFERRED_NO_WORKER unchanged, v2 WAITING_RESOURCE; seven other existing downstream controllers waiting. No new terminal result, no new lease, no duplicate submit, no actual parameter update. Engram position old prerequisite remains unresolved. Existing v2 conditional wait retained; do not rebind old evidence to it.
## Experience completeness
V4 exact binary already committed and verified 15e2e7b1cd6e7581a5691d8c910da31ea9fdd448. Two post-V4 code-mode diagnostic experiments (23+30 comparisons, 53 total) are stored directly in GitHub with full raw result JSON and source, including 2 prior and 4 current false-compatible cases. Keep separate from historical 14 synthetic model/algorithm screens (1069 comparisons, 38650 toy updates, 990 calibration records). No new cumulative ZIP generated, no claims about earlier non-emitted calibration or unavailable historical logs. No new historical omission confirmed by this limited readback. Prior no-worker, L02 failures and receipt discrepancy remain recorded. No DAG closure, no candidate promotion, no replay or rerouting of refused specific fit operation.
