# R38-R1 focused runtime research delta

Owner direction #30/7527543083: prioritize Hy-MT3-Loop-Engram Adaptive MoE. Keep the original default Fusion K64 runtime; prior CUDA switch and targeted F32 repairs failed full-model gates. Preserve both L01 and N02 negative results.

## Prospective technical gate (not active)
- Baseline .02 absolute cross-shape diagnostic remains recorded, with explicit BASELINE_ABSOLUTE_FAIL if failed. It is not itself a new model's quality result.
- Exact disabled/off and exact local zero/reject behavior, real candidate computation and gradient/state updates unchanged.
- Whole-native enabled zero/reject: each fixed position same-schedule relative L2 <=0.002, exact argmax, cross-shape difference-of-differences <=0.002. Both individual and excess-drift bounds required. These are proposed controller engineering values, not owner-specified and not retrospective acceptance.
- Exact reset/rewind, causal/logical KV, sequence boundaries, actual max2048 and <=16GiB; Engram real per-position index/mask. Observer controls mandatory.
- One actual trained adapter per module serialized/reloaded, local matched-input deployed-weight residual bridge <=0.005, actual active contribution per direction, full native trained effect and cache witness. C02/C04 full native bridge requirements not waived.
- Four preselected A01 fit-only technical groups (long/median per direction, excluding previously tested longest groups); positions fixed before outputs. No held data or new free generation. No prior result counted as prospective pass.

## Activation
Four affected tasks L01/N02/C02/C04 only. No change in 20 tasks, 47 edges, caps, accepted terminals, A01 isolation, all E01/J01/Q01/Q02 quality and resource/product gates. No budget reset or additional backend repair. Exact independent scoped acceptance, controller activation, native readback, refreshed unique JIT and Claims required before actual execution. See normative runtime-delta.json and affected-task-pack-overlay.json. All historical records preserved.
