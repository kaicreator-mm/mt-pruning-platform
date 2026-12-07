# R37.1 D02 implementation-ready receipt

The current execution pack is rebound at integration `cbaf85b504d3e5d18e3389bda1e9fe5fe73aa16b` after the N01 terminal integration. Previous task branches, packs, claims and data evidence remain in history; stale or semantically invalid dispatches were explicitly superseded and are not reused as current authority.

## Frozen common contract

`R37.1-COMMON-RESEARCH-CONTRACT-v1` is frozen at commit `ebe00eb6cd5d76fc388c033df73efc3324b7d417`, path `docs/research/r37/d02/common-research-contract.json`, SHA256 `9b291c931e6f64dc7b60af36da567f566b52e74e12c57ed40a2b4d81300428fc`. Prior candidate SHA `8357f5cd71dc7397fc0b06976fc5b47d832b0f9a720eecd00274d9c954deae91` remains history; independent findings #48/7494636349 were repaired before acceptance without model output.

- Fit: 110 rows (55 per direction), 54 ALT human references and 56 historical local K128 distillations, 21,157 tokens and 11 matched updates per arm. Fit SHA256 `34f06d493aa2…`.
- Evaluation: final 96 unique groups (32 fresh + 16 retention per direction), two fixed repeats, 98 requests per model and 294 total. Panel SHA256 `daa1595d7c…`; request-spec SHA256 `d7ada97740…`. The interim panel is explicitly rejected.
- Runtime: exact V100/Torch/CUDA/NumPy, nine native binary hashes, tokenizer snapshot/files, AdamW defaults, model/mask/source identities, rank/scale/seed/alpha schedule, preflight tolerances/stop conditions, physical export and all quality/resource thresholds are bound in the contract.
- Research-only independent LLM data evidence is not human gold. Q02 private custody and qualified human product gates remain unchanged.

## Actual validation

- Nine focused unit tests passed with exit 0, including mandatory contract hash, removed-gate, bootstrap-drift and frozen `arm_max` negative cases.
- Full mechanical contract validation passed with exit 0 at exact committed `HEAD`.
- Actual shared-lease reconstruction checks passed: fit 110/110 and evaluation 96/96, with zero mismatches across source/reference/prompt/token/request identities. Scripts and logs are preserved; no source text was printed and no model was run.
- Pinned execution-pack schema and v34 currentness oracle returned `PACK_CURRENT`.
- Live native dependency readback: D02 is blocked by closed D01 #45; D03 is still blocked by open D02 #48.
- Model execution, GPU work, training and new free-generation requests: `NOT_RUN` / zero. Provider CI is not configured and is not claimed as PASS.

This receipt is implementation-ready, not final task acceptance. Required independent exact-result review and integration remain. D03 is not dispatched by this document.
