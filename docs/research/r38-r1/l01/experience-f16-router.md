# R38-R1 task-local experience: numerical path, MoE sensitivity, and bounded research

## Transferable method

1. Reproduce the actual defect at a measured boundary, not an invented tensor fixture. Bind original weights, input, backend and source result by SHA. Verify isolated default operation against actual model output before drawing conclusions.
2. Compare equal logical inputs with different execution shapes and an independent high-precision reference. Storage precision, activation conversion, accumulator and output conversion are different factors. An exact padded shape can be expensive and is not inherently more accurate.
3. Validate any operator improvement again in the full original model before adopting it in Loop/Engram. An unchanged checkpoint and fixed Top8 do not ensure the same routes near a selection boundary. Keep bidirectional conclusions separate.
4. Separate successful process execution from PASS of the scientific gate. Preserve adverse controls, including an observer changing the computation graph. A CPU router reconstruction is evidence for a mechanism, not unperturbed native execution proof.
5. Stop repeated precision flag/layout search after a targeted candidate fails. Do not modify the core architecture, remove experts, or silently weaken the current gate to hide the issue.

## Decisions from actual R38-R1 evidence

- Same observed normalized input, Q/K/V F16 default replay matches 12/12 native tensors. FP32 accumulation reduces local cross-shape error to ~1e-7, while fixed32 gives exact equality across the tested isolated shapes. Neither proves whole-model parity.
- Targeted original48 Q/K/V/O FP32 profile: my-zh cross-shape relative L2 .13518013 -> .12294958; zh-my .03182466 -> .28934827. Original/off exact, same-schedule reset/rewind exact, but both exceed .02. Reject this profile for current adoption. Actual F16 storage unchanged. No new translation, generation or trained model.
- Earlier controlled hidden-state replay suggests near-boundary Top8 sensitivity at L9/L16/L46 in one my-zh example. The direct route observer failed its own control. No universal claim and no runtime routing change.

## Research-method decision for next round (proposal only)

R38 is model architecture research, not a general CUDA backend rewrite. The original runtime fails the controller's pre-frozen absolute cross-shape tolerance before either extension is enabled. Preserve this negative evidence. The existing contract requires pre-frozen numerical tolerances, separate exact original/off controls, causal cache behavior and real gradient witnesses. Consider a narrowly scoped prospective gate design amendment, with independent review/authority before actual use: isolate inherited baseline shape variability from extension-added differences; retain exact original/off, real enabled nonzero candidate and gradient/update requirements, exact same-schedule reset/rewind, causal isolation, actual loaded trained-adapter parity, predeclared same-shape comparisons and strict end-to-end fresh/retention quality/resource gates. Do not automatically pass existing failed results or reuse them as a prospective pass. If the original absolute gate is kept, the remaining bounded work should target a proven shared path rather than repeatedly changing floating-point precision. No amended threshold or candidate eligibility is specified or approved by this record.

Machine-readable task-local records: `experience-f16-router.json`. Stage for canonical ledger only at accepted integration/closeout as authorized; do not edit EXP001-305, claim new formal experiment IDs, or reopen negative cases.
