// Scope: standalone regression for the same guard as isolated llama-context patch.
// Not a native ggml scheduler or model inference test.
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <array>
#include <iostream>
enum arch { LLM_ARCH_HY_V3, LLM_ARCH_INKLING2_LOOP, OTHER };
struct context { struct { arch arch_id; } model; };
bool use_partial_copy(arch model_arch) {
    const char * mt_r33_loop_mode = std::getenv("MT_R32_FFN_LOOP_MODE");
    const bool mt_r33_hyv3_loop = model_arch == LLM_ARCH_HY_V3 &&
        mt_r33_loop_mode != nullptr && std::strcmp(mt_r33_loop_mode, "loop") == 0;
    if (model_arch == LLM_ARCH_INKLING2_LOOP || mt_r33_hyv3_loop) {
        return false;
    }
    return true;
}
int main() {
    for (auto a : {LLM_ARCH_HY_V3, LLM_ARCH_INKLING2_LOOP, OTHER}) {
        for (const char * mode : {"off", "scale", "loop"}) {
            setenv("MT_R32_FFN_LOOP_MODE", mode, 1);
            assert(use_partial_copy(a) == (a != LLM_ARCH_INKLING2_LOOP && !(a == LLM_ARCH_HY_V3 && !strcmp(mode,"loop"))));
        }
        unsetenv("MT_R32_FFN_LOOP_MODE");
        assert(use_partial_copy(a) == (a != LLM_ARCH_INKLING2_LOOP));
    }
    // Explicitly model the witnessed first and second routing selections.
    // Only expert 24 is newly selected; first pass did not copy it.
    const std::array<int,8> first{5,62,6,36,59,2,19,15};
    const std::array<int,8> second{5,6,36,62,2,59,24,19};
    std::array<bool,64> copied{};
    for (int id : first) copied[id]=true;
    assert(!copied[24]);
    setenv("MT_R32_FFN_LOOP_MODE","loop",1);
    if (!use_partial_copy(LLM_ARCH_HY_V3)) copied.fill(true);
    for (int id : second) assert(copied[id]);
    std::cout << "12 guard combinations + witnessed copy-set fixture PASS\n";
}
