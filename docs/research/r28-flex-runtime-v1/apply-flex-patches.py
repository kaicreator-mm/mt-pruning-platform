"""R28 flex runtime patches for the pinned llama.cpp source (research knobs, env-gated).
Mirrors the existing LLAMA_MOE_RANDOM_ROUTING pattern: no CLI surface changes, defaults
keep the original graph bit-for-bit. Apply to a COPY of the source tree only.

  LLAMA_EXPERT_USED_OVERRIDE=N     cap per-layer activated experts at N (T03, fixed-k)
  LLAMA_MOE_MASS_THRESHOLD=t       adaptive-k: keep the minimal leading slots whose normalized
                                   routing mass reaches t (T04.1); 0/unset = original top-k
  LLAMA_MOE_MIN_K / LLAMA_MOE_MAX_K  bounds for adaptive-k (default 4 / n_expert_used)
  LLAMA_MOE_SPARSE_IDS=1           also emit expert id -1 for dropped slots so backends that
                                   skip -1 (CPU mul_mat_id/add_id) do less work (T04.3)
Usage: python -I apply-flex-patches.py <llama.cpp source root>   (idempotent; rewrites 4 files)
"""
import pathlib,sys
S=pathlib.Path(sys.argv[1])
def patch(rel,anchors):
 p=S/rel;s=p.read_text(encoding="utf-8");n0=s
 for old,new in anchors:
  if new in s and old not in s:continue  # already applied
  assert s.count(old)==1,(rel,"anchor count",s.count(old),old[:60]);s=s.replace(old,new)
 if s!=n0:p.write_text(s,encoding="utf-8",newline="\n");print("patched",rel)
 else:print("unchanged",rel)

# ---- 1. cparams: new knobs ----
patch("src/llama-cparams.h",[(
"    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs\n",
"    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs\n"
"    // R28 research knobs (env-gated, see llama-context.cpp); threshold 0 keeps the original top-k graph.\n"
"    float    moe_mass_threshold; // adaptive-k: cumulative normalized routing mass to retain\n"
"    uint32_t moe_min_k;          // adaptive-k lower bound\n"
"    uint32_t moe_max_k;          // adaptive-k upper bound\n"
"    bool     moe_sparse_ids;     // emit expert id -1 for dropped slots (CPU paths skip them)\n")])

# ---- 2. context: read env, same pattern as LLAMA_MOE_RANDOM_ROUTING ----
patch("src/llama-context.cpp",[(
"        if (cparams.moe_random_routing && hparams.n_expert > 0) {\n"
"            LLAMA_LOG_WARN(\"%s: MoE random routing enabled - the output is not valid, use for benchmarks only\\n\", __func__);\n"
"        }\n"
"    }\n",
"        if (cparams.moe_random_routing && hparams.n_expert > 0) {\n"
"            LLAMA_LOG_WARN(\"%s: MoE random routing enabled - the output is not valid, use for benchmarks only\\n\", __func__);\n"
"        }\n"
"    }\n"
"\n"
"    // R28: adaptive expert activation (research). Defaults preserve the original graph exactly.\n"
"    {\n"
"        cparams.moe_mass_threshold = 0.0f;\n"
"        cparams.moe_min_k          = 4;\n"
"        cparams.moe_max_k          = hparams.n_expert_used_max();\n"
"        cparams.moe_sparse_ids     = false;\n"
"        if (const char * v = getenv(\"LLAMA_MOE_MASS_THRESHOLD\")) { cparams.moe_mass_threshold = (float) atof(v); }\n"
"        if (const char * v = getenv(\"LLAMA_MOE_MIN_K\"))          { cparams.moe_min_k          = (uint32_t) atoi(v); }\n"
"        if (const char * v = getenv(\"LLAMA_MOE_MAX_K\"))          { cparams.moe_max_k          = (uint32_t) atoi(v); }\n"
"        if (const char * v = getenv(\"LLAMA_MOE_SPARSE_IDS\"))     { cparams.moe_sparse_ids     = atoi(v) != 0; }\n"
"        if (hparams.n_expert > 0 && cparams.moe_mass_threshold > 0.0f) {\n"
"            cparams.moe_min_k = std::max<uint32_t>(1, std::min(cparams.moe_min_k, hparams.n_expert_used_max()));\n"
"            cparams.moe_max_k = std::max(cparams.moe_min_k, std::min(cparams.moe_max_k, hparams.n_expert_used_max()));\n"
"            LLAMA_LOG_WARN(\"%s: MoE adaptive-k enabled: mass_threshold=%.3f min_k=%u max_k=%u sparse_ids=%d\\n\", __func__,\n"
"                    cparams.moe_mass_threshold, cparams.moe_min_k, cparams.moe_max_k, (int) cparams.moe_sparse_ids);\n"
"        }\n"
"    }\n")])

# ---- 3. hparams: runtime cap of activated experts (no GGUF rewrite) ----
patch("src/llama-model.cpp",[(
"    ml.get_key_or_arr(LLM_KV_EXPERT_USED_COUNT, hparams.n_expert_used_arr, hparams.n_layer_all, false);\n",
"    ml.get_key_or_arr(LLM_KV_EXPERT_USED_COUNT, hparams.n_expert_used_arr, hparams.n_layer_all, false);\n"
"    // R28 research knob: cap the per-layer activated expert count at load time. The GGUF is untouched;\n"
"    // the effective value is logged once and every downstream graph shape follows the capped array.\n"
"    if (const char * eu = std::getenv(\"LLAMA_EXPERT_USED_OVERRIDE\")) {\n"
"        const uint32_t cap = (uint32_t) std::atoi(eu);\n"
"        if (cap > 0) {\n"
"            for (auto & x : hparams.n_expert_used_arr) { if (x > cap) { x = cap; } }\n"
"            LLAMA_LOG_WARN(\"%s: expert_used_count capped to %u by LLAMA_EXPERT_USED_OVERRIDE (max now %u)\\n\", __func__, cap, hparams.n_expert_used_max());\n"
"        }\n"
"    }\n")])

# ---- 4. graph: adaptive-k after weight normalization ----
patch("src/llama-graph.cpp",[(
"        weights = ggml_div(ctx0, weights, weights_sum); // [n_expert_used, n_tokens]\n"
"        cb(weights, \"ffn_moe_weights_norm\", il);\n"
"\n"
"        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);\n"
"    }\n",
"        weights = ggml_div(ctx0, weights, weights_sum); // [n_expert_used, n_tokens]\n"
"        cb(weights, \"ffn_moe_weights_norm\", il);\n"
"\n"
"        if (cparams.moe_mass_threshold > 0.0f) {\n"
"            // R28 adaptive-k (research). Slot order is the original biased argsort (slot 0 = strongest).\n"
"            // Keep the minimal leading slots whose cumulative normalized mass reaches the threshold,\n"
"            // bounded by [min_k, max_k]; renormalize the kept weights exactly as the norm_w path above.\n"
"            const int64_t ne = n_expert_used, nt = n_tokens;\n"
"            const uint32_t kmax0 = (uint32_t) n_expert_used;\n"
"            const uint32_t kmin = std::max<uint32_t>(1, std::min(cparams.moe_min_k, kmax0));\n"
"            const uint32_t kmax = std::max(kmin, std::min(cparams.moe_max_k, kmax0));\n"
"            ggml_tensor * cum  = ggml_cumsum(ctx0, weights);                       // [ne, nt] cumulative mass incl. slot\n"
"            ggml_tensor * prev = ggml_sub(ctx0, cum, weights);                     // [ne, nt] mass strictly before slot\n"
"            ggml_tensor * thr  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, ne, nt), cparams.moe_mass_threshold);\n"
"            ggml_tensor * keep0 = ggml_step(ctx0, ggml_sub(ctx0, thr, prev));      // 1 while mass-before < threshold\n"
"            ggml_tensor * idx   = ggml_reshape_2d(ctx0, ggml_arange(ctx0, 0, ne, 1), ne, 1); // [ne, 1] slot index\n"
"            ggml_tensor * kminT = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), (float) kmin - 0.5f);\n"
"            ggml_tensor * kmaxT = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), (float) kmax - 0.5f);\n"
"            // ggml binary ops take the shape of their FIRST argument; keep idx first and negate.\n"
"            ggml_tensor * keepMin = ggml_step(ctx0, ggml_scale(ctx0, ggml_sub(ctx0, idx, kminT), -1.0f)); // [ne, 1] slot < min_k\n"
"            ggml_tensor * keepMax = ggml_step(ctx0, ggml_scale(ctx0, ggml_sub(ctx0, idx, kmaxT), -1.0f)); // [ne, 1] slot < max_k\n"
"            ggml_tensor * keep = ggml_mul(ctx0, ggml_clamp(ctx0, ggml_add(ctx0, keep0, keepMin), 0.0f, 1.0f), keepMax); // [ne, nt]\n"
"            cb(keep, \"ffn_moe_keep\", il);\n"
"            ggml_tensor * w2 = ggml_mul(ctx0, weights, keep);\n"
"            ggml_tensor * w2s = ggml_clamp(ctx0, ggml_sum_rows(ctx0, w2), 6.103515625e-5f, INFINITY);\n"
"            weights = ggml_div(ctx0, w2, w2s);                                     // [ne, nt] renormalized\n"
"            cb(weights, \"ffn_moe_weights_adaptive\", il);\n"
"            if (cparams.moe_sparse_ids) {\n"
"                // Dropped slots get expert id -1. The CPU mul_mat_id/add_id paths skip -1 and write zeros;\n"
"                // the CUDA paths do not (yet), so only combine with --n-cpu-moe covering every MoE layer.\n"
"                // F32 arithmetic then cast: kept -> sel, dropped -> -1 (no I32 binary ops needed).\n"
"                ggml_tensor * sel_f = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);          // [ne, nt]\n"
"                ggml_tensor * one   = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), 1.0f);\n"
"                ggml_tensor * ids_f = ggml_add(ctx0, ggml_mul(ctx0, sel_f, keep), ggml_sub(ctx0, keep, one));\n"
"                selected_experts = ggml_cast(ctx0, ids_f, GGML_TYPE_I32);\n"
"                cb(selected_experts, \"ffn_moe_topk_sparse\", il);\n"
"            }\n"
"        }\n"
"\n"
"        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);\n"
"    }\n"
"\n"
"    if (cparams.moe_mass_threshold > 0.0f) {\n"
"        static bool r28_logged = false;\n"
"        if (!r28_logged) {\n"
"            r28_logged = true;\n"
"            LLAMA_LOG_INFO(\"%s: adaptive-k graph: n_expert=%d n_expert_used=%d min_k=%u max_k=%u threshold=%.3f\\n\", __func__,\n"
"                    n_expert, n_expert_used, cparams.moe_min_k, cparams.moe_max_k, cparams.moe_mass_threshold);\n"
"        }\n"
"    }\n")])
print("R28_FLEX_PATCHES_APPLIED")
