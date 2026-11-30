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
  if new in s:continue  # already applied (checked first: `old` is often a prefix of `new`)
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
"                selected_experts->op_params[1] = 1; // R28: ids carry -1 for dropped slots; backends check this flag ([0] is ggml_cast's type)\n"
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

# ---- 5. CUDA MMVQ MoE kernel: dropped slot (-1) writes zeros, no weight reads (Volta decode path) ----
patch("ggml/src/ggml-cuda/mmvq.cu",[(
"    ggml_cuda_pdl_sync();\n"
"    const uint32_t channel_x = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];\n"
"    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);\n",
"    ggml_cuda_pdl_sync();\n"
"    const uint32_t channel_x = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];\n"
"    // R28: expert id -1 marks a slot dropped by adaptive-k; skip the dot products and emit zeros so the\n"
"    // downstream weight multiply and slot sum see exactly zero (the CPU paths already skip -1).\n"
"    if (!shared_expert && int32_t(channel_x) < 0) {\n"
"        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {\n"
"            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = 0.0f;\n"
"        }\n"
"        return;\n"
"    }\n"
"    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);\n")])

# ---- 6. CUDA add_id: id -1 has no bias row, pass the (zeroed) source through ----
patch("ggml/src/ggml-cuda/add-id.cu",[(
"    for (int64_t i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {\n"
"        dst_row[i0] = src0_row[i0] + src1_row[i0];\n"
"    }\n",
"    // R28: id -1 (dropped slot) has no bias row; copy the zeroed source through.\n"
"    if (i11 < 0) {\n"
"        for (int64_t i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {\n"
"            dst_row[i0] = src0_row[i0];\n"
"        }\n"
"        return;\n"
"    }\n"
"    for (int64_t i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {\n"
"        dst_row[i0] = src0_row[i0] + src1_row[i0];\n"
"    }\n")])

# ---- 7. CUDA mul_mat_id dispatch: zero dst for pair-compaction paths, bypass mmq-few ----
patch("ggml/src/ggml-cuda/ggml-cuda.cu",[(
"    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;\n"
"\n"
"    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]\n"
"    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {\n"
"        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ\n"
"        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, cc);\n",
"    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;\n"
"\n"
"    // R28 adaptive-k sparse ids: op_params[0]==1 marks a mul_mat_id whose ids tensor may contain -1.\n"
"    // MMVQ kernels write zeros for dropped slots themselves; the pair-compaction paths (MMQ/MMF) never\n"
"    // touch them, so zero the destination up front. mmq-few builds its own pairs and is bypassed.\n"
"    const bool r28_sparse_ids = ids != nullptr && ids->op_params[1] == 1;\n"
"    if (r28_sparse_ids) {\n"
"        GGML_ASSERT(dst->view_src == nullptr);\n"
"        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), ctx.stream()));\n"
"    }\n"
"\n"
"    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]\n"
"    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {\n"
"        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ\n"
"        const bool use_mmq_few = !r28_sparse_ids && ggml_cuda_should_use_mmq_few(src0, src1, ids, cc);\n")])

# ---- 8. graph: no-op placeholder (the sparse flag lives on the ids tensor, set in patch 4) ----
# (kept as a no-op so the patch numbering stays stable)
print("R28_CUDA_SPARSE_PATCHES_APPLIED")

# ---- 9. CUDA mmid pair-compaction: negative ids must count for no expert (treat like the out-of-range INT_MAX) ----
def patch_all(rel,old,new,expected,helper=False):
 p=S/rel;s=p.read_text(encoding="utf-8")
 if new in s:print("unchanged",rel);return
 assert s.count(old)==expected,(rel,"anchor count",s.count(old),expected);s=s.replace(old,new)
 if helper:
  anchor='static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");\n'
  assert s.count(anchor)==1,(rel,"helper anchor")
  s=s.replace(anchor,anchor+"\n// R28: negative ids mark slots dropped by adaptive-k; count them for no expert (like the out-of-range INT_MAX).\nstatic __device__ __forceinline__ int r28_id(const int x) { return x < 0 ? INT_MAX : x; }\n")
 p.write_text(s,encoding="utf-8",newline="\n");print("patched",rel)
patch_all("ggml/src/ggml-cuda/mmid.cu","ids[it*si1 + iex] : INT_MAX","r28_id(ids[it*si1 + iex]) : INT_MAX",6,helper=True)
print("R28_MMID_PATCH_APPLIED")

# ---- 10. CUDA MMQ id path: mark the inverse map (-1) for slots that no expert will claim ----
patch("ggml/src/ggml-cuda/mmq.cu",[(
"    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.\n",
"    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.\n"
"    // R28: with adaptive-k sparse ids (-1) the dedup inverse map is only written for matched pairs;\n"
"    // pre-mark every slot so dropped ones stay -1 and the scatter quantize kernel skips them.\n"
"    if (ids->op_params[1] == 1 && ne11 == 1 && n_expert_used > 1) {\n"
"        CUDA_CHECK(cudaMemsetAsync(ids_src1.get(), 0xFF, ne_get_rows*sizeof(int32_t), stream));\n"
"    }\n")])

# ---- 11. CUDA scatter quantize: skip slots with no compact row ----
patch_all("ggml/src/ggml-cuda/quantize.cu",
"const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];",
"const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];\n            if (i < 0) { continue; } // R28: -1 = slot dropped by adaptive-k, no compact row",
4)
print("R28_MMQ_SPARSE_PATCHES_APPLIED")

# ---- 12. CUDA fused GLU + MMQ writes straight into the GLU node: zero it first when ids carry -1 ----
patch_all("ggml/src/ggml-cuda/ggml-cuda.cu",
"                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);\n",
"                    if (ids && ids->op_params[1] == 1) { CUDA_CHECK(cudaMemsetAsync(cgraph->nodes[glu_idx]->data, 0, ggml_nbytes(cgraph->nodes[glu_idx]), cuda_ctx->stream())); } // R28: dropped slots stay zero\n"
"                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);\n",
2)
print("R28_FUSED_SPARSE_PATCH_APPLIED")

# ---- 13. CUDA MMQ/MMF: tile_spec is written per expert over the compact columns; with sparse ids the
#         compact row count is smaller and seam slots in between are never written -> zero the array. ----
patch("ggml/src/ggml-cuda/mmq.cu",[(
"    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);\n",
"    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);\n"
"    if (ids->op_params[1] == 1) { // R28: dropped slots leave seam tile slots unwritten; zero = empty tile\n"
"        CUDA_CHECK(cudaMemsetAsync(tile_spec.get(), 0, ntj*sizeof(ggml_cuda_mm_id_tile_spec), stream));\n"
"    }\n")])
patch("ggml/src/ggml-cuda/mmf.cu",[(
"        tile_spec_dev.alloc(ctx.pool(), max_tiles);\n",
"        tile_spec_dev.alloc(ctx.pool(), max_tiles);\n"
"        if (ids && ids->op_params[1] == 1) { // R28: dropped slots leave seam tile slots unwritten; zero = empty tile\n"
"            CUDA_CHECK(cudaMemsetAsync(tile_spec_dev.get(), 0, max_tiles*sizeof(ggml_cuda_mm_id_tile_spec), ctx.stream()));\n"
"        }\n")])
print("R28_TILE_SPEC_PATCH_APPLIED")

# ---- 14. llama-context host-side expert copy: skip dropped slots (-1) instead of asserting ----
patch("src/llama-context.cpp",[(
"                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];\n"
"                GGML_ASSERT(id >= 0 && id < n_expert);\n"
"                st.used[id] = true;\n",
"                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];\n"
"                if (id < 0) { continue; } // R28: adaptive-k dropped slot, no expert to copy\n"
"                GGML_ASSERT(id >= 0 && id < n_expert);\n"
"                st.used[id] = true;\n")])
print("R28_CONTEXT_COPY_PATCH_APPLIED")

# ---- 15. CUDA sorted mul_mat_id fallback (host-streamed F16 experts on Volta): dropped slots get a
#         placeholder row after every expert group (never computed) and dst_sorted is zeroed. ----
patch("ggml/src/ggml-cuda/ggml-cuda.cu",[(
"                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);\n"
"                assert(expert_to_use >= 0 && expert_to_use < ne02);\n"
"                if (expert_to_use == i02) {\n",
"                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);\n"
"                if (expert_to_use >= 0) { assert(expert_to_use < ne02); } // R28: -1 = dropped slot\n"
"                if (expert_to_use == i02) {\n"
),(
"    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));\n",
"    // R28: adaptive-k dropped slots (-1) get a placeholder row after every expert group (so the GEMM never\n"
"    // computes them) and the sorted destination is zeroed; the scatter-back then yields exact zeros.\n"
"    if (ids->op_params[1] == 1) {\n"
"        for (int64_t i12 = 0; i12 < ne12; ++i12) {\n"
"            for (int64_t iex = 0; iex < n_expert_used; ++iex) {\n"
"                const int32_t e = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);\n"
"                if (e < 0) {\n"
"                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();\n"
"                    ids_to_sorted_host.push_back(i12*ne11);\n"
"                }\n"
"            }\n"
"        }\n"
"        CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr, 0, ne2*n_expert_used*ne0*ts_dst_sorted, stream));\n"
"    }\n"
"    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));\n")])
print("R28_SORTED_FALLBACK_PATCH_APPLIED")
