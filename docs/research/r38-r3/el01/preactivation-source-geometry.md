# EL01 pre-activation research preparation — actual HyV3 packed structure and second-visit cost

Scope: read-only existing source/aggregate metadata, no data payload, no model/GPU, no actual EL01 claim/acceptance. R2 L01 remains active. Reviewed R3 design 12f68bfe2846ba4e5687db033fb521b5c0db48ea; independent #30/7600034658.

## Exact inputs

- R2 integration 1490a8b8d3374bfbc73371582508c35a98eb48ef; scripts/r32-recovery/i61_gguf_model.py blob 33f16e7efb4f4886f3a30ae8e1df4a766307ddc5. Source geometry, not fresh runtime execution. Existing L01 runtime pins must still be checked independently at actual JIT.
- docs/research/r38-r2/a01/final-fit110-layer-map.json blob 94a74f033936b8ddb351565b3d1021c79e4d1021: actual inherited fit110 aggregate map 48 layers, 8818 positions, 4 direction/phase cells per layer; causal language function UNKNOWN throughout. No new private sample reads. Historical L15–18 mixed/negative retained; L3 early relative excess hypothesis; L30–33 alternative recorded historically, not added as a third candidate. No window selected before L01 terminal and actual JIT. Initial two hypotheses remain L3 and L15–18 only.
- R2 preparation 0a68499e817358e71329e8a54496c898401d9809, 89 distinct CPU fixture tests, not accepted actual L02 model. Reuse rank/state/ledger/metric components only after verified applicability.

## Source-derived decomposition

All 47 MoE blocks have width2048, three packed gate/up/down expert banks (64 x 768 x 2048, or transpose), shared FFN768, router FP32 [64,2048], FP32 bias [64]. Selection is sigmoid(logit)+bias top8; weights are **unbiased sigmoid** gathered, normalized, scaled 2.826. Preserve exact ordering/weight semantics. Routed expert elements per layer = 3*64*768*2048 = 301989888; shared FFN = 4718592 elements. Do not copy either bank or shared FFN in initial variant. L0 is dense and not a candidate. Each block uses n1/n2 RMSNorm 2048, Q/K norm128 each, Q32/KV4 heads128, split-half RoPE base11158840, repeated K/V for full-prefix attention. No persistent incremental KV in this source. A visit-specific K/V projection implies independent logical cache slots and exact absolute positions; compact GQA cache arithmetic not actual peak allocation.

| projection | output x input | elements |
|---|---:|---:|
| q | 4096 x 2048 | 8388608 |
| k | 512 x 2048 | 1048576 |
| v | 512 x 2048 | 1048576 |
| o | 2048 x 4096 | 8388608 |
| router | 64 x 2048 | 131072 |
| selection bias | 64 | 64 |
| four norm vectors | 2048+2048+128+128 | 4352 |

A full independent nonexpert copy per additional visit per layer, excluding shared FFN and routed experts, is 38290688 bytes (36.5168 MiB) from FP16 projections/FP32 router,bias,norm. Four layers 153162752 bytes (146.0674 MiB). No GGUF metadata, alignment, quantization, optimizer, training activations or runtime copies included. This is projected persistent tensor payload only.

## Low-rank visit-1 parameter budget

Rank values below are *arithmetic comparison*, not sweep or newly authorized candidates. Initial preference rank4 router-only or attention-only; norm additive gain with zero init only conditional combination, no router bias changes initially. Frozen visit0 unmodified; zero-effective B initialization with nonzero A permits B gradient at first step; verify actual gradients; no simultaneous double-zero. On second visit use independent low-rank projection delta before original sigmoid/normalization or at Q/K/V/O before corresponding source operations; no forward monkeypatch on shared modules, explicit visit parameter and unchanged base tensor identity. Do not add residual at a different point and call it equal. Compare same visit/compute/parameter controls and nonloop.

| rank | attention A+B | router A+B | optional norm deltas | all FP32 bytes / L3 | all FP32 bytes / L15–18 |
|---:|---:|---:|---:|---:|---:|
| 4 | 69632 | 8448 | 4352 | 329728 | 1318912 |
| 16 | 278528 | 33792 | 4352 | 1266688 | 5066752 |
| 32 | 557056 | 67584 | 4352 | 2515968 | 10063872 |

Rank4 combined extra persistent bytes four layers 1.25781 MiB; still increases deployed bytes versus Fusion if not offset by actual physical savings. No parameter compression claim. One extra visit L3 +8 routed expert calls/token (2.13% over 376); L15–18 +32 (8.51%), plus extra shared/attention/dense projection compute. Compact FP16 K/V at batch1 context2048, per extra logical layer 2*4*128*2048*2=4194304 bytes=4 MiB, one vs four extra layers 4/16 MiB; full-prefix source actually repeats K/V and has different temporary peaks. No performance inference.

## Next implementation boundary

EL02 prep: explicit visit-aware router first, keep exact packed Bank objects and shared MLP, enforce off/zero numerical equality, real nonzero gradient after a matched update on synthetic CPU. Then attention projections with precise shape and independent visit KV identity, avoiding duplicated base buffers. Test FP32/FP16, selection bias not used in weights, routed contribution accumulation, parameter inventory and base immutability. Actual native/packed model parity and semantic quality require EL03+ JIT after authorized R00; no claim until independent acceptance. Do not read real selection, fresh, retention, final or protected data. Evidence for actual model quality remains UNKNOWN.
