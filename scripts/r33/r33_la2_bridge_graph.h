// Prepared L13 graph math for the exact L12 rank4 bridge schema.
// Not integrated or compiled until L12 passes the matched selection gate.
// Include only in the isolated Hy-V3 research translation unit.
#pragma once
#include "llama-graph.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cfloat>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace mt_r33_la2 {
constexpr size_t width = 2048, rank = 4, count = 18433;
using weights = std::array<float, count>;

inline weights read_exact(const std::string & path) {
    // External controller must verify all SHA bindings before process launch.
    // Decode explicit little-endian IEEE FP32 rather than assuming host endian.
    static_assert(sizeof(float) == 4, "FP32 required");
    std::array<unsigned char, count * 4> bytes{};
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char *>(bytes.data()), bytes.size()) ||
        f.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("invalid LA2 adapter length");
    }
    weights w{};
    for (size_t i = 0; i < count; ++i) {
        uint32_t u = 0;
        for (size_t j = 0; j < 4; ++j) {
            u |= uint32_t(bytes[4*i+j]) << (8*j);
        }
        std::memcpy(&w[i], &u, 4);
        if (!std::isfinite(w[i])) throw std::runtime_error("nonfinite LA2 adapter");
    }
    return w;
}

class graph_input final : public llm_graph_input_i {
    const weights w;
public:
    ggml_tensor * a;
    ggml_tensor * b;
    ggml_tensor * gate_w;
    ggml_tensor * gate_b;
    graph_input(ggml_context * ctx, const weights & source)
        : w(source) {
        a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rank);
        b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, width);
        gate_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
        gate_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_set_input(a);
        ggml_set_input(b);
        ggml_set_input(gate_w);
        ggml_set_input(gate_b);
        ggml_set_name(a, "la2.bridge.A");
        ggml_set_name(b, "la2.bridge.B");
        ggml_set_name(gate_w, "la2.exit.g");
        ggml_set_name(gate_b, "la2.exit.b");
    }
    void set_input(const llama_ubatch *) override {
        ggml_backend_tensor_set(a, w.data(), 0, width*rank*4);
        ggml_backend_tensor_set(b, w.data()+width*rank, 0, width*rank*4);
        ggml_backend_tensor_set(gate_w, w.data()+2*width*rank, 0, width*4);
        ggml_backend_tensor_set(gate_b, w.data()+2*width*rank+width, 0, 4);
    }
    // Only valid in a research process with immutable mode and sidecar.
    // Other graph inputs still enforce their own shape and cache reuse checks.
    bool can_reuse(const llm_graph_params &) override { return true; }
};

inline ggml_tensor * norm2(ggml_context * c, ggml_tensor * x) {
    return ggml_sqrt(c, ggml_sum_rows(c, ggml_sqr(c, x)));
}
inline ggml_tensor * correction(ggml_context * c, graph_input & p,
        ggml_tensor * first, ggml_tensor * base) {
    GGML_ASSERT(first->ne[0] == width && base->ne[0] == width);
    auto * u = ggml_rms_norm(c, first, 1e-5f);
    auto * d = ggml_mul_mat(c, p.b, ggml_mul_mat(c, p.a, u));
    auto * lim = ggml_scale(c, norm2(c, base), .1f);
    auto * den = ggml_clamp(c, norm2(c, d), 1e-12f, FLT_MAX);
    auto * scale = ggml_clamp(c, ggml_div(c, lim, den), 0.f, 1.f);
    return ggml_mul(c, d, scale);
}
inline ggml_tensor * gate(ggml_context * c, graph_input & p, ggml_tensor * first) {
    auto * u = ggml_rms_norm(c, first, 1e-5f);
    auto * z = ggml_add(c, ggml_mul_mat(c, p.gate_w, u), p.gate_b);
    return ggml_scale(c, ggml_sigmoid(c, z), .5f);
}
inline ggml_tensor * reentry(ggml_context * c, graph_input & p,
        ggml_tensor * entry, ggml_tensor * first) {
    return ggml_add(c, entry, correction(c, p, first, entry));
}
inline ggml_tensor * single(ggml_context * c, graph_input & p, ggml_tensor * first) {
    return ggml_add(c, first, ggml_mul(c, correction(c,p,first,first), gate(c,p,first)));
}
inline ggml_tensor * loop_exit(ggml_context * c, graph_input & p,
        ggml_tensor * first, ggml_tensor * second) {
    return ggml_add(c, first, ggml_mul(c, ggml_sub(c,second,first), gate(c,p,first)));
}
// GGML native residual stream may be FP32 while trainer rounds to FP16 at
// bridge boundaries. Do not infer equivalence from these equations alone:
// L13 must capture same-prefix h0/h1/bridge/gate/exit and paired logit deltas.
} // namespace mt_r33_la2
