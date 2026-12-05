"""Generate an isolated Hy-V3 graph variant for one extra FFN/MoE depth step.
Never modify the active llama.cpp checkout. The caller must pin the source SHA
and build/test the generated source in a separate experiment checkout.
This is an FFN-only recurrence probe, not a full looped Transformer.
"""
import argparse,hashlib,pathlib
p=argparse.ArgumentParser()
p.add_argument("source",type=pathlib.Path);p.add_argument("expected_source_sha256")
p.add_argument("output",type=pathlib.Path)
a=p.parse_args();raw=a.source.read_bytes()
assert hashlib.sha256(raw).hexdigest()==a.expected_source_sha256,"source pin"
assert a.source.resolve()!=a.output.resolve() and not a.output.exists(),"fresh output"
s=raw.decode("utf-8")
begin=s.index("llama_model_hy_v3::graph::graph(")
end=s.index("    cur = build_norm(inpL, model.output_norm",begin)
g=s[begin:end]
anchor="        cur = ggml_add(ctx0, cur, ffn_inp);\n        cur = build_cvec(cur, il);"
assert g.count(anchor)==1,"residual anchor"
# Reuse the actual original routed+shared expert implementation, not a guessed HF API.
start=g.index("        if (model.layers[il].ffn_gate_inp == nullptr)")
stop=g.index(anchor,start)
first=g[start:stop]
assert all(q in first for q in ("build_moe_ffn(", "ffn_shared_out", "ffn_moe_out", "ffn_out", "hparams.expert_weights_scale"))
# Fixed experimental process mode; original inference unaffected when off.
# No same-layer callback observer permitted in loop modes: duplicated tensor
# names and repeated MoE graph nodes require a distinct later diagnostic.
# No MoE cache or MTP for the initial controlled test.
mode_code="""    const char * mt_r32_mode_env = std::getenv("MT_R32_FFN_LOOP_MODE");
    const std::string mt_r32_mode = mt_r32_mode_env ? mt_r32_mode_env : "off";
    if (mt_r32_mode != "off" && mt_r32_mode != "scale" && mt_r32_mode != "loop") {
        throw std::runtime_error("MT_R32_FFN_LOOP_MODE must be off, scale, or loop");
    }
"""
mode_anchor="    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));\n"
assert g.count(mode_anchor)==1
g=g.replace(mode_anchor,mode_anchor+mode_code)
# At L18, scale control and recurrence use identical initial FFN evaluation.
# In loop mode second step recomputes norm, router, all selected expert MLPs
# and the shared expert, from the updated actual residual. No attention/KV
# invocation, no reuse of the first step's router or output.
second=first.replace("\n","\n            ").rstrip()
insert="""        if (il == 18 && mt_r32_mode == "scale") {
            cur = ggml_scale(ctx0, cur, 1.25f);
        }
        cur = ggml_add(ctx0, cur, ffn_inp);
        if (il == 18 && mt_r32_mode == "loop") {
            ggml_tensor * mt_r32_first_residual = cur;
            cur = build_norm(mt_r32_first_residual, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "mt_r32_loop_ffn_norm", il);
            """+second+"""
            cur = ggml_add(ctx0, mt_r32_first_residual, ggml_scale(ctx0, cur, 0.25f));
            cb(cur, "mt_r32_loop_l_out", il);
        }
        cur = build_cvec(cur, il);"""
g=g.replace(anchor,insert)
assert g.count("build_moe_ffn(")==2 and g.count("build_attn(")==1
assert g.count("cur = build_cvec(cur, il);")==1
new="#include <cstdlib>\n#include <stdexcept>\n"+s[:begin]+g+s[end:]
with a.output.open("x",encoding="utf-8",newline="\n") as f:f.write(new)
print("SOURCE",a.expected_source_sha256,"GENERATED",hashlib.sha256(a.output.read_bytes()).hexdigest())
