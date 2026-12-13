# R38-R4 CPU-first context-gated MoE route correction

## Scope and execution
Actual independent ChatGPT CPU container torch2.10.0+cpu. 60 fitted toy routers, 7,200 AdamW updates, 120 matched evaluated configurations. Two disjoint sets of five seeds, three regimes each (localized correction, test distribution shift, null). 2,048 training /4,096 calibration /8,192 test draws per seed and regime, separate RNG streams. Frozen random 16 experts, top4 uniform aggregation, 24-dimensional input, 12 classes, rank4 correction. Constructed teacher scores provide supervised MSE targets; no actual teacher expert labels, Hy-MT3 model, real translation data, fit binding or protected data accessed. Null is deliberately perfect baseline. No actual latency or VRAM proof.

## Screen 1 (negative)
Seeds401/409/419/421/431, bias vs low-rank, each evaluated full correction vs calibrated single expert swap (same top4). Calibration max harm 1pp; independent test gate requires localized >=1pp gain and shifted >=.5pp, >=4/5 positive seeds each, harm<=1.5pp, inactive loss<=1pp, negative-control delta>=-.25pp. 30 fits/3600 updates.
| regime | base | bias global | lowrank global | single-swap bias / lowrank |
|---|---:|---:|---:|---:|
| localized |66.135|57.666|53.674|66.135 /66.135|
| shift |82.832|70.447|51.414|82.832 /82.832|
| null |100|100|100|100 /100|
Lowrank global localized -12.461pp, inactive -54.590pp; shift -31.418pp. Calibrated single-swap abstained; NO_GO.
Exact local source SHA256 92b06fe34b19dd369bf4f9a920dbf664835c91964c8228e15397a65433c207dc; result SHA256 ef6ea1785d6a4f14082b2405b1f632d551767e1a3b77e7794c84ab1d4ef5d114. Source commit ca87836779917bac788fc4c30085951ca4bd90e7.

## Screen 2 (positive limited method screen)
New seeds433/439/443/449/457. Compare ungated rank4 (160 params) with context-gated rank4 (185 params), not exactly parameter-matched. Gate sigmoid(3*(x@gate+bias)), zero residual init. Same expert count, top4, initial lowrank weights, optimizer/steps/panels; one swap max. Additionally preregistered localized gain >=1pp vs matched ungated single-swap. 30 fits/3600 updates.
| regime | base | ungated global | ungated single | gated global | gated single |
|---|---:|---:|---:|---:|---:|
| localized |66.201|53.706|66.196|87.998|68.247|
| shift |82.676|52.175|82.671|86.548|83.855|
| null |100|100|100|100|100|
Gated single localized +2.046pp (5/5 wins), harm .605pp, changed12.329%, inactive -.112pp. Shift +1.179pp (5/5 wins), harm .298pp, changed5.999%, inactive -.047pp. Null zero changes/degradation. Full gated routing much larger localized gain (+21.797pp) but harm7.842pp/inactive -13.712pp; shift harm8.706pp. CPU screen PASS for conservative single swap, not global. Exact source SHA e3b06ae416323728f334f3adf80aba8294e16174fdc6acbd96ba926a64c15012; full result SHA d97e913d25de671e6243e93a45a7f5210a23673d97ae894f6ef228c59b19b2d5; source commit42795d107bc3fd9dc8f6a5398208d44a0f6c76c8. Local result files /mnt/data/r38r4_cpu/moe_route_{pilot,gated}.json.

## Actual target and next decision
Gateway job_01M9RFXTVF0010M7X8W1SBEJCQ observed 2026-12-13T20:01:28Z: long-context b04 active,20/36 complete,11411 MiB GPU/37%, eight subsequent controllers waiting; maximum 164 outstanding requests incl conditional. Numeric wait deadline20:34:32Z remains risk. No new GPU dispatch. Consume existing numeral-route observation first; its correlation cannot demonstrate causal expert benefit. Toy supervised score target is artificially constructed and not an available qualified actual teacher target; real route supervision requires independent lawful method/data and actual matched intervention. Current top8 in K64 is unchanged; candidate concept is a bounded at-most-one replacement only when calibrated correction has sufficient margin, not extra expert compute. No claim of actual throughput improvement because gate overhead and expert locality unmeasured. Preserve null/off identity, fixed K, actual matched model translation and retention gates. CPU screen only, no new Task DAG node, no promotion, no retry/reroute/delegation of prior specific refused fit binding.
Experience: global lowrank correction may learn the wrong behavior outside its domain; contextual gating can improve route prediction but must independently bound intervention harm. Distinguish teacher-score supervision in a synthetic fixture from real translation supervision. Do not dispatch a GPU sweep merely because a toy screen passed; wait for actual route observation to locate a relevant target.