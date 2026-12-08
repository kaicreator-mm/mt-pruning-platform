// Research-only immutable rank4 F32 sidecar, one shared physical block group.
// No raw texts or memory table. Same parameter layout as TrainedLoopState.
#include <array>
#include <cmath>
#include <fstream>
#include <memory>
#include <vector>
#include "ggml-backend.h"

class r38_loop_sidecar_input : public llm_graph_input_i {
public:
    ggml_tensor * A = nullptr, * B = nullptr, * g = nullptr;
    float b = 0.0f;
    const std::vector<float> * weights = nullptr;
    static const std::vector<float> & load() {
        static const auto data = []() {
            const char * path = std::getenv("MT_R38_LOOP_SIDECAR");
            if (!path || !*path) throw std::runtime_error("R38 loop sidecar required");
            std::ifstream f(path, std::ios::binary);
            std::vector<float> x(18433);
            if (!f.read(reinterpret_cast<char *>(x.data()), x.size()*sizeof(float)) ||
                f.peek() != std::char_traits<char>::eof()) throw std::runtime_error("R38 sidecar size");
            for (float v : x) if (!std::isfinite(v)) throw std::runtime_error("R38 sidecar nonfinite");
            return x;
        }();
        return data;
    }
    explicit r38_loop_sidecar_input(ggml_context * ctx) {
        weights = &load();
        A = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 4);
        B = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2048);
        g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
        b = (*weights)[18432];
        ggml_set_input(A); ggml_set_input(B); ggml_set_input(g);
        ggml_set_name(A, "r38_loop_A"); ggml_set_name(B, "r38_loop_B"); ggml_set_name(g, "r38_loop_g");
    }
    void set_input(const llama_ubatch *) override {
        ggml_backend_tensor_set(A, weights->data(), 0, 8192*sizeof(float));
        ggml_backend_tensor_set(B, weights->data()+8192, 0, 8192*sizeof(float));
        ggml_backend_tensor_set(g, weights->data()+16384, 0, 2048*sizeof(float));
    }
    bool can_reuse(const llm_graph_params &) override { return true; }
    ggml_tensor * transition(ggml_context * ctx, ggml_tensor * h, ggml_tensor * u) {
        auto * d = ggml_mul_mat(ctx, B, ggml_mul_mat(ctx, A, ggml_rms_norm(ctx, u, 1e-5f)));
        auto * hn = ggml_sqrt(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, h)));
        auto * dn = ggml_clamp(ctx, ggml_sqrt(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, d))), 1e-12f, 1e30f);
        auto * ratio = ggml_clamp(ctx, ggml_div(ctx, ggml_scale(ctx, hn, .1f), dn), 0.0f, 1.0f);
        d = ggml_mul(ctx, d, ggml_repeat(ctx, ratio, d));
        return ggml_add(ctx, ggml_add(ctx, h, ggml_scale(ctx, ggml_sub(ctx, u, h), .125f)), d);
    }
    ggml_tensor * writeback(ggml_context * ctx, ggml_tensor * u, ggml_tensor * v) {
        auto * gate = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale_bias(ctx,
            ggml_mul_mat(ctx, g, ggml_rms_norm(ctx, u, 1e-5f)), 1.0f, b)), .5f);
        auto * d = ggml_sub(ctx, v, u);
        auto * delta = ggml_mul(ctx, d, ggml_repeat(ctx, gate, d));
        ggml_set_name(delta,"r38_loop_delta");
        return ggml_add(ctx, u, delta);
    }
};
