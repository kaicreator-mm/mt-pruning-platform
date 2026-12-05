# Hy-MT3 K64 recurrent-depth optimization (R32, #30)

Status: bounded research workstream; no runtime, weight, release or quality promotion. Owner requested addition after relevant internal expert evidence. Predecessor EXP-077 (same-gate M/D) and EXP-079 (M-only replication). Do not disturb the current shared GPU or the incumbent Fusion. K48 paused.

## Motivation and references

- Geiping et al., Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach, https://arxiv.org/abs/2502.05171: recurrent-depth architecture and trained depth scaling, not proof for Hy-MT3.
- McLeish et al., Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence, https://arxiv.org/abs/2511.07384: pretrained feedforward retrofit and recurrence-aware training, math-domain results do not guarantee translation.
- Training-Free Looped Transformers, https://arxiv.org/abs/2605.23872 and https://github.com/L-z-Chen/Training-Free-Looped-Transformer: mid-stack iteration on frozen checkpoints; naive repetition can hurt. Control recurrence placement, residual update and cache semantics.
- Memory-Efficient Looped Transformer, https://huggingface.co/papers/2605.07721: learned KV sharing is a separate trained mechanism, not permission to overwrite existing KV blindly.

## Actual architecture and intervention position

HF config SHA1212e1c3d7e015085d58b14060130e966e94f143218ffcaedf660d8769b51aae, HYV3ForCausalLM, 48 physical blocks (first dense, 47 MoE), d_model=2048, 32 Q/4 KV heads, head_dim=128, 8 routed + 1 shared expert, original128/K64 retained experts per MoE, sigmoid router/bias and 2.826 scaling. Actual deployed llama.cpp src/models/hy-v3.cpp SHA7bab12001749fbff698abeefce202b40ebe5b204b7e6ffb828e63212b9fef4a2, readback job_01M92XJ3BN007Z58XEJYWZ6RKA. Graph does RMSNorm→Attention→residual ffn_inp→RMSNorm→routed MoE+shared FFN→residual→cvec→next layer. MTP excluded in main decoder. L18 is a hypothesis because actual L18 decoder correction modestly improves three cohorts; not proof of recurrence or optimal layer.

## Loop-0 — bounded actual FFN recurrence, after M-only terminal or as separately labelled feasibility if shared hardware permits

Hold weights, mask, original model hash, tokenizer and unchanged baseline; no attention reapplication. Source generator scripts/r32-recovery/prepare-hyv3-ffn-loop-graph.py (0e792086369eae38d9d393d9381d307f05cb8474) takes exact source SHA, creates a fresh output only. Build isolated source/runtime, never edit active llama.cpp or overwrite shared libraries. Mode immutable per process, no MTP, MoE cache disabled, no hook for duplicated intra-layer tensor names; direct GPU/CPU comparison with off variant, same actual greedy protocol. This is an FFN-only recurrence probe, not a full Transformer loop. Not yet generated against source, compiled, or tested.

Let x be post-attention residual, F(x)=routed MoE(RMSNorm(x))+shared expert(RMSNorm(x)).
- off: y=x+F(x) (exact baseline, no extra graph).
- scale: y=x+1.25 F(x), one evaluation, magnitude control.
- loop: x1=x+F(x); y=x1+0.25 F(x1), same weights, recompute norm/router/expert outputs on updated state.
- Fixed one extra pass, gamma .25 chosen as conservative experimental default, not calibrated or claimed optimal; no sweep. Scale control has matched coefficient sum, not compute budget. cvec only once, no extra attention/KV writes. Active expert calls can increase by up to eight routed + one shared at L18 per token; actual latency and allocations measured, no parameter savings from adding a pass.
- First check generated source syntax/actual graph capacity, off path exact tokens and KV position vs existing native/no-hook using matched execution. If graph path differs, stop and diagnose, no quality inference. Verify second computation actually consumes x1, router can change, outputs finite and memory/latency measured. Preserve graph-cache identity per process. Use two short actual witnesses both directions, then small fixed source-only stratified development panel (8 each direction, no selection by current output); off/scale/loop actual complete free translations. Gate on existing task-quality rules, fact review, finish, tokens/s, memory, no unacceptable regression. If loop adds nothing beyond scale or introduces degradation, stop this configuration; do not sweep all layers or iterations. No independent quality claim.
- Only after actual unhooked recurrence evidence compare M-only, loop-only, M+loop with same original layer choice and compatible execution, keep original external fact consumer separately measured. M-only original router weights can be packaged without D prediction if independently useful; current M-only binary still loads full sidecar, so no claimed size savings.

## Loop-1 — full block recurrent depth, conditional

Implement separate logical recurrence step and causal KV history per repeated attention layer/loop; retain correct RoPE token position, distinguish physical weight layer from logical cache slot, prove prefill/decode equivalence, no duplicate KV append at same token position. Start fixed one repeated middle block, at most a contiguous 2–4 block group only with evidence. Compare fixed full-block loop with FFN-only and scaled residual controls; do not assume share/overwrite KV safe. GQA F16 ideal extra cache per logical attention layer = 2(K,V)*4*128*2 bytes = 2048 bytes/token (~4 MiB at context2048), excludes allocator/scratch and actual backend layout. Physical 48→49 logical block applications with one extra full layer, not exact latency ratio. No automatic full-depth training or extra layers.

## Loop-2 — recurrence-aware calibration/distillation, only if worthwhile

Freeze incumbent; loop-1 identity/one-pass path retained. Prefer very small per-step bridge/gate/LoRA and original K128 teacher paired logit/task targets on admitted frozen data, direction-balanced objective, actual gradient reset; compare matched optimizer/data/compute continued training without loop. V100 16GB resource preflight before training. Train recurrence counts 1/2 only when feasible; no extrapolation claims. Evaluate native bidirectional quality and actual semantic facts, no more than two selected candidates, formal independent quality gate unchanged. Dynamic halting (Loop-3) only after fixed recurrence demonstrates repeatable benefit; no probabilistic trigger derived from test labels. Loop-4 shared-block layer replacement and physical layer removal only after proven recurrent capability, separate capacity/cost gates. No K48 until K64 quality requirements met.

## Relation to parallel external memory

External anchored and deterministic role facts are not looped model weights. Evaluate source-bound corrections independently from recurrence and routing; preserve raw outputs; use actual output replays when possible. Quantity/contract role EXP-078 design evidence only, not added to frozen consumer without new-source validation. Focus common explicit facts, no wide low-support grammar expansion.

## Actual progress successor EXP-081

Initial M-only dispatch failed at SSH banner, verified no remote plan or runner, safely retried job_01M92Y3YT80032CK62V66B1GJS, observed6/36 raw. Loop-0 actual source generation completed job_01M92Y4Q7V00S20XADA3SAGNNR exit0, source7bab12001749fbff698abeefce202b40ebe5b204b7e6ffb828e63212b9fef4a2 → isolated generated25ed6690418383f7e8b052ab27ee9075f6dab6cedaf52b1a3b789802a1576109. Generator Python syntax passed. C++ syntax attempt stopped before compiler because compile_commands has no standalone hy-v3.cpp entry; actual isolated target build and graph/token equivalence remain pending. Active runtime unchanged.

## EXP-082–086 actual runtime boundary

M-only fixed native confirmation failed to replicate (observe/M39.800745/39.499591, mean-.366858 CI[-.852643,-.018072],36 raw SHA,4 exact witnesses); stop expanding M-only, retain Fusion. Loop isolated Unity Build completed job_01M92YPBV1006WGCT68NHV1KC5 exit0, exact actual unity_4_cxx.cxx replacement and relink,44 unchanged objects+4 backend libs, original lib hash unchanged. Isolated lib6dfc190b266499c8c52528a472a2eb11b1b2e2503236b9b6409aa7e9bceda6bd, receipt c391b0c4d3b6eb36216e204e44afe6bbaf78d147b1d13cf927f85a065ff91c0b. Actual no-hook driver verifies loaded library via dladdr, KV position and all finite logits. Frozen panel20875e121bec003ec67885b58fcf7d9ac040dd75e14d8113a9efdfd25a35a266; controller job_01M92Z0YR80064HG44XP3N8MP3 exit1: original/off 2/2 historical exact, scale 2/2 completed, loop first witness nonfinite logits, no panel started. Witness fea1cb89eb358f4800de9596624b3835e72a07f82bf896b0b96390d14bd9a960, failure log3dd51b2420737bcfe94d273058b392752e2fdd4cf8c64b003158963da3666718. Graph nodes3334→3377; CUDA0 compute buffer82.50→174.75MiB. Stop quality execution, do not alter gamma. First-nonfinite trace compiled after batch sequence API correction and dispatched job_01M92ZAP1R00XQSG4QYYVZK3BX, off/loop GPU and loop CPU, first witness prefill+up to4 generated tokens; pending terminal. Trace can alter scheduler; no-hook failure retained. Loop-1+ conditional stages remain blocked by actual Loop-0 numerical correctness; no recurrence quality or compression claim.

## Priority successor EXP-087/088

Actual bounded trace terminal b4f5aedc3e0b53384ae5cafe58a9a40ac48b3080a228a6acf9b085dfe7a932b1: off-gpu finite, loop-gpu24 and loop-cpu0 second ffn_moe_down-18 first observed2048/524288 nonfinite in first32-token batch; L19 all nonfinite, all120832 logits nonfinite. L18 host-resident in partial offload; no CUDA-specific cause established. Expert-slot trace first dispatch exit1 with no trace; precise slot/root cause pending. [Latest priorities](r32-research-priority.md): P1 bounded, only minimal slot localization and evidence-driven repair; stop if no concrete mechanism, no gamma/layer sweep, no full-block or quality panel until correctness. P0 task-gap and restoration first.
