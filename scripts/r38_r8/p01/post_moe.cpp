// R38-R8 P01: the post-MoE compensation interface of the native K64, as a sidecar.
//
// The program is linked against the pinned flex libraries and goes through the argument
// parser, the model parameters and the context parameters of llama-server, so a pass without a
// hook is the arithmetic path of the server. A pass with a hook adds a gated correction to
// block outputs through the eval callback of the scheduler:
//
//     out = y + gate(y) * bound(up(rms(y - source)))
//
// y is l_out-<L>, the residual after block L; source is the residual after an earlier block
// (-1: none, the correction reads y itself). Everything is float32 on the host; the corrected
// tensor is written back before the next block reads it. Token ids and logits stay in the
// output directory on the host; the receipt of a batch carries their hashes only.
//
//   post_moe --spec SPEC --weights FILE --out DIR --passes off,zero,probe:15+16 -- ARGS
//
// ARGS are the model and context arguments of llama-server; its own parser reads them here.
// SPEC lines: `eos ID`, `vocab N`, `dump N` (logit rows kept per row and pass),
// `row NAME CAP N id ...` (the prompt token ids of a row; a name that repeats is run again).
// The first pass must be `off`: its token ids are the forced sequence of the probe passes.
#include "arg.h"
#include "common.h"
#include "nlohmann/json.hpp"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {

void need(bool ok, const std::string & what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

double seconds_since(const std::chrono::steady_clock::time_point & start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

template <typename T> T pod(std::ifstream & file, const char * what) {
    T value;
    file.read(reinterpret_cast<char *>(&value), sizeof value);
    need(bool(file), std::string("weights file ended early at ") + what);
    return value;
}

// ---------------------------------------------------------------- weights

struct Module {
    int layer = 0, source = -1, rank = 0, gate_rank = 0;
    float bound = 0.0f, eps = 1e-6f, fixed_gate = 0.0f;
    // row-major: down[rank][width], up[width][rank], gate_down[gate_rank][width],
    // gate_up[width][gate_rank], gate_bias[width]
    std::vector<float> down, up, gate_down, gate_up, gate_bias;
};

std::vector<Module> read_weights(const std::string & path, int width) {
    std::ifstream file(path, std::ios::binary);
    need(bool(file), "weights file " + path);
    char magic[6] = {};
    file.read(magic, 6);
    need(std::string(magic, 6) == "R8PM1\n", "weights magic");
    need(pod<int32_t>(file, "width") == width, "weights width is not the model width");
    const int32_t count = pod<int32_t>(file, "module count");
    need(count >= 0 && count <= 64, "weights module count");
    std::vector<Module> modules;
    for (int index = 0; index < count; ++index) {
        Module m;
        m.layer       = pod<int32_t>(file, "layer");
        m.source      = pod<int32_t>(file, "source");
        m.rank        = pod<int32_t>(file, "rank");
        m.gate_rank   = pod<int32_t>(file, "gate_rank");
        m.bound       = pod<float>(file, "bound");
        m.eps         = pod<float>(file, "eps");
        m.fixed_gate  = pod<float>(file, "fixed_gate");
        need(m.rank >= 1 && m.rank <= 64 && m.gate_rank >= 0 && m.gate_rank <= 64 && m.source < m.layer,
             "module geometry");
        const auto array = [&](size_t elements) {
            std::vector<float> values(elements, 0.0f);
            if (elements) {
                file.read(reinterpret_cast<char *>(values.data()), std::streamsize(elements * sizeof(float)));
            }
            need(bool(file), "weights array ended early");
            for (float value : values) {
                need(std::isfinite(value), "weights are finite");
            }
            return values;
        };
        m.down      = array(size_t(m.rank) * width);
        m.up        = array(size_t(width) * m.rank);
        m.gate_down = array(size_t(m.gate_rank) * width);
        m.gate_up   = array(size_t(width) * m.gate_rank);
        m.gate_bias = array(width);
        modules.push_back(std::move(m));
    }
    need(file.peek() == EOF, "weights file has trailing bytes");
    return modules;
}

struct Trace {
    std::vector<float> delta, n, a, c, g;
};

// One position: y is the block output, source the residual of the source block (or null).
// Returns the relative size of the correction, |out - y| over |y|.
double apply(const Module & m, const float * y, const float * source, float * out, int width, bool zero,
             Trace * trace, int & guarded) {
    const int H = width, R = m.rank;
    std::vector<float> delta(H), n(H), a(R, 0.0f), c(H, 0.0f), g(H);
    float ms = 0.0f;
    for (int i = 0; i < H; ++i) {
        const float d = source ? y[i] - source[i] : y[i];
        delta[i] = d;
        ms += d * d;
    }
    const float rms = std::sqrt(ms / H + m.eps);
    for (int i = 0; i < H; ++i) {
        float value = delta[i] / rms;
        if (!std::isfinite(value)) {
            value = 0.0f;
        }
        n[i] = value;
    }
    if (!zero) {
        for (int k = 0; k < R; ++k) {
            float sum = 0.0f;
            for (int i = 0; i < H; ++i) {
                sum += m.down[k * H + i] * n[i];
            }
            a[k] = sum;
        }
        for (int i = 0; i < H; ++i) {
            float sum = 0.0f;
            for (int k = 0; k < R; ++k) {
                sum += m.up[i * R + k] * a[k];
            }
            c[i] = sum;
        }
        if (m.bound > 0.0f) {
            for (int i = 0; i < H; ++i) {
                c[i] = m.bound * std::tanh(c[i] / m.bound);
            }
        }
    }
    if (m.gate_rank == 0) {
        std::fill(g.begin(), g.end(), m.fixed_gate);
    } else {
        std::vector<float> ga(m.gate_rank, 0.0f);
        if (!zero) {
            for (int k = 0; k < m.gate_rank; ++k) {
                float sum = 0.0f;
                for (int i = 0; i < H; ++i) {
                    sum += m.gate_down[k * H + i] * y[i];
                }
                ga[k] = sum;
            }
        }
        for (int i = 0; i < H; ++i) {
            float sum = m.gate_bias[i];
            for (int k = 0; k < m.gate_rank; ++k) {
                sum += m.gate_up[i * m.gate_rank + k] * ga[k];
            }
            g[i] = 1.0f / (1.0f + std::exp(-sum));
        }
    }
    double dy = 0.0, yy = 0.0;
    for (int i = 0; i < H; ++i) {
        const float correction = g[i] * c[i];
        float value = y[i] + correction;
        if (!std::isfinite(value)) {
            value = y[i];
            ++guarded;
        }
        out[i] = value;
        dy += double(value - y[i]) * double(value - y[i]);
        yy += double(y[i]) * double(y[i]);
    }
    if (trace) {
        trace->delta = delta;
        trace->n = n;
        trace->a = a;
        trace->c = c;
        trace->g = g;
    }
    return yy > 0.0 ? std::sqrt(dy / yy) : 0.0;
}

// ---------------------------------------------------------------- spec

struct Row {
    std::string name;
    int cap = 0;
    std::vector<int32_t> prompt;
};

struct Spec {
    int32_t eos = -1;
    int vocab = 0;
    int dump = 6;
    std::vector<Row> rows;
};

Spec read_spec(const std::string & path) {
    std::ifstream file(path);
    need(bool(file), "spec " + path);
    Spec spec;
    std::string key;
    while (file >> key) {
        if (key == "eos") {
            file >> spec.eos;
        } else if (key == "vocab") {
            file >> spec.vocab;
        } else if (key == "dump") {
            file >> spec.dump;
        } else if (key == "row") {
            Row row;
            size_t count = 0;
            file >> row.name >> row.cap >> count;
            need(bool(file) && count > 0 && count <= 2048 && row.cap > 0 && row.cap <= 2048, "spec row");
            for (size_t i = 0; i < count; ++i) {
                int32_t id = 0;
                file >> id;
                need(bool(file) && id >= 0, "spec token");
                row.prompt.push_back(id);
            }
            spec.rows.push_back(row);
        } else {
            throw std::runtime_error("spec key " + key);
        }
    }
    need(spec.eos >= 0 && spec.vocab > 0 && !spec.rows.empty(), "spec is incomplete");
    return spec;
}

// ---------------------------------------------------------------- the hook

void write_raw(const std::filesystem::path & path, const std::vector<float> & values) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(values.data()), std::streamsize(values.size() * sizeof(float)));
    file.close();
    need(bool(file), "write " + path.string());
}

struct Hook {
    std::vector<Module> * modules = nullptr;
    std::set<int> active;              // the layers whose module is active in this pass
    bool zero = false;                 // every weight reads as zero: the interface without a correction
    int width = 0;

    bool on = false;                   // inside a decode call
    int n_tokens = 0;
    std::vector<float> * norm_store = nullptr;   // result_norm of the call, when wanted
    bool dump = false;                 // trace the last position of this call
    std::filesystem::path dump_prefix;

    std::map<int, std::vector<float>> sources;   // captured in the current call

    long long calls = 0, prefill_calls = 0, decode_calls = 0, prefill_tokens = 0, decode_tokens = 0;
    long long applied = 0, applied_calls = 0, readback_failures = 0, guarded = 0;
    double rel_min = HUGE_VAL, rel_max = 0.0;
    std::string error;

    static bool callback(ggml_tensor * tensor, bool ask, void * user) noexcept {
        Hook * hook = static_cast<Hook *>(user);
        try {
            return hook->observe(tensor, ask);
        } catch (const std::exception & e) {
            hook->error = e.what();
            return false;
        } catch (...) {
            hook->error = "callback";
            return false;
        }
    }

    std::vector<float> read(ggml_tensor * tensor) const {
        need(tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->buffer,
             std::string("tensor is not a contiguous float32 buffer: ") + tensor->name);
        const size_t count = ggml_nelements(tensor);
        std::vector<float> values(count);
        ggml_backend_tensor_get(tensor, values.data(), 0, count * sizeof(float));
        return values;
    }

    bool observe(ggml_tensor * tensor, bool ask) {
        if (!on) {
            return false;
        }
        const std::string name = tensor->name;
        // The contract of the scheduler: at `ask` the answer says whether the node is observed;
        // after an observed node is computed the answer says whether to go on. A false answer
        // there stops the rest of the graph (r38-r8-p01-smoke-v3 computed nothing after a source).
        if (norm_store && name == "result_norm") {
            if (ask) {
                return true;
            }
            need(tensor->ne[0] == width && tensor->type == GGML_TYPE_F32, "result_norm shape");
            norm_store->assign(width, 0.0f);
            ggml_backend_tensor_get(tensor, norm_store->data(), 0, size_t(width) * sizeof(float));
            return true;
        }
        if (name.rfind("l_out-", 0) != 0) {
            return false;
        }
        const int layer = std::atoi(name.c_str() + 6);
        const bool target = active.count(layer) > 0;
        bool source = false;
        for (const Module & m : *modules) {
            if (m.source == layer && active.count(m.layer)) {
                source = true;
            }
        }
        if (!target && !source) {
            return false;
        }
        if (ask) {
            return true;
        }
        const std::vector<float> y = read(tensor);
        need(y.size() == size_t(width) * n_tokens && tensor->ne[0] == width && tensor->ne[1] == n_tokens,
             "l_out shape " + name);
        if (source) {
            need(!sources.count(layer), "the source was captured twice in one call: " + name);
            sources[layer] = y;
        }
        if (!target) {
            return true;
        }
        std::vector<float> out(y.size());
        for (int j = 0; j < n_tokens; ++j) {
            for (const Module & m : *modules) {
                if (m.layer != layer || !active.count(m.layer)) {
                    continue;
                }
                const float * src = nullptr;
                if (m.source >= 0) {
                    const auto found = sources.find(m.source);
                    need(found != sources.end(),
                         "the source block " + std::to_string(m.source) + " was not read before " + name);
                    src = found->second.data() + size_t(j) * width;
                }
                const bool trace = dump && j == n_tokens - 1;
                Trace kept;
                int guarded_now = 0;
                const double rel = apply(m, y.data() + size_t(j) * width, src, out.data() + size_t(j) * width, width,
                                         zero, trace ? &kept : nullptr, guarded_now);
                guarded += guarded_now;
                ++applied;
                rel_min = std::min(rel_min, rel);
                rel_max = std::max(rel_max, rel);
                if (trace) {
                    const std::string prefix = dump_prefix.string() + "-L" + std::to_string(layer);
                    if (m.source >= 0) {
                        write_raw(prefix + "-source.f32", std::vector<float>(src, src + width));
                    }
                    write_raw(prefix + "-y.f32", std::vector<float>(y.data() + size_t(j) * width,
                                                                   y.data() + size_t(j + 1) * width));
                    write_raw(prefix + "-delta.f32", kept.delta);
                    write_raw(prefix + "-n.f32", kept.n);
                    write_raw(prefix + "-a.f32", kept.a);
                    write_raw(prefix + "-c.f32", kept.c);
                    write_raw(prefix + "-g.f32", kept.g);
                    write_raw(prefix + "-out.f32",
                              std::vector<float>(out.data() + size_t(j) * width, out.data() + size_t(j + 1) * width));
                }
            }
        }
        ggml_backend_tensor_set(tensor, out.data(), 0, out.size() * sizeof(float));
        ++applied_calls;
        if (read(tensor) != out) {
            ++readback_failures;
        }
        return true;
    }
};

// ---------------------------------------------------------------- decoding

struct Step {
    int32_t top1 = -1, top2 = -1;
    float top1_logit = 0.0f, top2_logit = 0.0f;
    int nonfinite = 0;
    std::vector<float> logits, norm;
};

struct Result {
    std::vector<int32_t> ids;
    std::string finish;
    int32_t stop_token = -1;
    std::vector<Step> steps;
    int first_divergence = -1;     // a forced pass: the first step whose argmax is not the forced token
    double prompt_ms = 0.0, decode_ms = 0.0;
};

Step summarize(const std::vector<float> & logits) {
    Step step;
    float best = -HUGE_VAL, second = -HUGE_VAL;
    for (int i = 0; i < int(logits.size()); ++i) {
        const float value = logits[i];
        if (!std::isfinite(value)) {
            ++step.nonfinite;
            continue;
        }
        if (value > best) {
            second = best;
            step.top2 = step.top1;
            best = value;
            step.top1 = i;
        } else if (value > second) {
            second = value;
            step.top2 = i;
        }
    }
    step.top1_logit = best;
    step.top2_logit = second;
    need(step.top1 >= 0 && step.nonfinite == 0, "logits are finite");
    step.logits = logits;
    return step;
}

struct Diff {
    bool bitwise = true;
    long long differing = 0;
    float max_abs = 0.0f;
};

Diff compare(const std::vector<float> & a, const std::vector<float> & b) {
    Diff diff;
    if (a.size() != b.size()) {
        diff.bitwise = false;
        diff.differing = LLONG_MAX;
        return diff;
    }
    diff.bitwise = std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float gap = std::fabs(a[i] - b[i]);
        if (gap != 0.0f) {
            ++diff.differing;
        }
        diff.max_abs = std::max(diff.max_abs, gap);
    }
    return diff;
}

struct Engine {
    llama_context * ctx = nullptr;
    int ubatch = 0;
    int vocab = 0;
    Hook * hook = nullptr;

    // Feeds every token from position 0 in ubatches, logits on the last token only (the
    // pattern of the server: one logit row per call). The memory must be cleared by the caller.
    std::vector<float> feed(const std::vector<int32_t> & tokens, std::vector<float> * norm, double * ms,
                            const std::filesystem::path & trace) {
        std::vector<float> logits;
        for (size_t off = 0; off < tokens.size(); off += size_t(ubatch)) {
            const int n = int(std::min(size_t(ubatch), tokens.size() - off));
            llama_batch batch = llama_batch_init(n, 0, 1);
            batch.n_tokens = n;
            for (int j = 0; j < n; ++j) {
                batch.token[j] = tokens[off + j];
                batch.pos[j] = llama_pos(off + j);
                batch.n_seq_id[j] = 1;
                batch.seq_id[j][0] = 0;
                batch.logits[j] = (off + size_t(j) + 1 == tokens.size()) ? 1 : 0;
            }
            logits = call(batch, norm, ms, trace);
        }
        return logits;
    }

    std::vector<float> step(int32_t token, int32_t pos, std::vector<float> * norm, double * ms,
                            const std::filesystem::path & trace) {
        llama_batch batch = llama_batch_init(1, 0, 1);
        batch.n_tokens = 1;
        batch.token[0] = token;
        batch.pos[0] = pos;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        return call(batch, norm, ms, trace);
    }

    std::vector<float> call(llama_batch & batch, std::vector<float> * norm, double * ms,
                            const std::filesystem::path & trace) {
        const bool traced = !trace.empty();
        if (hook) {
            hook->on = true;
            hook->n_tokens = batch.n_tokens;
            hook->norm_store = norm;
            if (norm) {
                norm->clear();
            }
            hook->dump = traced;
            hook->dump_prefix = trace;
            hook->sources.clear();
            ++hook->calls;
            if (batch.n_tokens > 1) {
                ++hook->prefill_calls;
                hook->prefill_tokens += batch.n_tokens;
            } else {
                ++hook->decode_calls;
                ++hook->decode_tokens;
            }
        }
        const auto start = std::chrono::steady_clock::now();
        const int rc = llama_decode(ctx, batch);
        // the work of a call is asynchronous on a device: a pass without a hook would time its
        // launch only (r38-r8-p01-runtime-v1 read 0.8 ms a step); the wait belongs to the timing
        llama_synchronize(ctx);
        if (ms) {
            *ms += seconds_since(start) * 1000.0;
        }
        if (hook) {
            hook->on = false;
            hook->dump = false;
        }
        llama_batch_free(batch);
        need(rc == 0 && (!hook || hook->error.empty()),
             "llama_decode returned " + std::to_string(rc) + (hook && !hook->error.empty() ? ": " + hook->error : ""));
        float * row = llama_get_logits_ith(ctx, batch.n_tokens - 1);
        need(row != nullptr, "no logits for the last token");
        return std::vector<float>(row, row + vocab);
    }
};

Result generate(Engine & engine, const llama_vocab * vocab, const Row & row,
                const std::vector<int32_t> * forced, const std::filesystem::path & traces) {
    llama_memory_clear(llama_get_memory(engine.ctx), true);
    Result result;
    std::vector<int32_t> tokens = row.prompt;
    std::vector<float> norm;
    const int cap = forced ? std::min(int(row.cap), int(forced->size())) : row.cap;
    need(cap > 0, "nothing to generate for " + row.name);
    std::vector<float> logits = engine.feed(tokens, &norm, &result.prompt_ms, traces / "prefill");
    while (int(result.steps.size()) < cap) {
        result.steps.push_back(summarize(logits));
        Step & step = result.steps.back();
        step.norm = norm;
        const size_t index = result.steps.size() - 1;
        if (forced) {
            if (step.top1 != (*forced)[index] && result.first_divergence < 0) {
                result.first_divergence = int(index);
            }
            result.ids.push_back((*forced)[index]);
        } else {
            if (llama_vocab_is_eog(vocab, step.top1)) {
                result.finish = "eog";
                result.stop_token = step.top1;
                break;
            }
            result.ids.push_back(step.top1);
        }
        logits = engine.step(result.ids.back(), int32_t(tokens.size()), &norm, &result.decode_ms,
                             index == 0 ? traces / "decode0" : std::filesystem::path());
        tokens.push_back(result.ids.back());
    }
    if (forced) {
        need(result.steps.size() == forced->size() || int(result.steps.size()) == row.cap, "forced length");
        result.finish = "forced";
    } else if (result.finish.empty()) {
        result.finish = "length";
    }
    return result;
}

std::vector<int> sample_positions(int count, int wanted) {
    std::set<int> picked;
    for (int i = 0; i < 3 && i < count; ++i) {
        picked.insert(i);
    }
    picked.insert(count / 2);
    for (int i = 1; i <= 2 && i <= count; ++i) {
        picked.insert(count - i);
    }
    while (int(picked.size()) > wanted) {
        picked.erase(std::next(picked.begin(), picked.size() / 2));
    }
    return std::vector<int>(picked.begin(), picked.end());
}

json diff_json(const Diff & diff) {
    return {{"bitwise", diff.bitwise}, {"differing_values", diff.differing}, {"max_abs", diff.max_abs}};
}

struct Pass {
    std::string name;
    bool hooked = false;
    bool zero = false;
    std::set<int> layers;
};

Pass read_pass(const std::string & text) {
    Pass pass;
    pass.name = text;
    if (text == "off") {
        return pass;
    }
    pass.hooked = true;
    if (text == "zero") {
        pass.zero = true;
        return pass;
    }
    need(text.rfind("probe:", 0) == 0, "pass " + text);
    const std::string layers = text.substr(6);
    size_t start = 0;
    while (start <= layers.size()) {
        const size_t plus = layers.find('+', start);
        const std::string item = layers.substr(start, plus == std::string::npos ? std::string::npos : plus - start);
        const int layer = std::atoi(item.c_str());
        need(!item.empty() && layer > 0 && item == std::to_string(layer), "pass layers " + text);
        pass.layers.insert(layer);
        if (plus == std::string::npos) {
            break;
        }
        start = plus + 1;
    }
    need(!pass.layers.empty(), "pass layers " + text);
    return pass;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        std::string spec_path, weights_path, out_path, passes_text;
        std::vector<char *> server_args;
        for (int i = 1; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "--") {
                for (int j = i + 1; j < argc; ++j) {
                    server_args.push_back(argv[j]);
                }
                break;
            }
            need(i + 1 < argc && server_args.empty(), "usage: post_moe --spec S --weights W --out D --passes P -- ARGS");
            if (option == "--spec") { spec_path = argv[++i]; }
            else if (option == "--weights") { weights_path = argv[++i]; }
            else if (option == "--out") { out_path = argv[++i]; }
            else if (option == "--passes") { passes_text = argv[++i]; }
            else { throw std::runtime_error("option " + option); }
        }
        need(!spec_path.empty() && !weights_path.empty() && !out_path.empty() && !passes_text.empty() && !server_args.empty(),
             "usage: post_moe --spec S --weights W --out D --passes P -- ARGS");
        std::vector<Pass> passes;
        size_t start = 0;
        while (true) {
            const size_t comma = passes_text.find(',', start);
            passes.push_back(read_pass(passes_text.substr(start, comma == std::string::npos ? std::string::npos : comma - start)));
            if (comma == std::string::npos) {
                break;
            }
            start = comma + 1;
        }
        need(!passes.empty() && passes.front().name == "off", "the first pass is off");
        const Spec spec = read_spec(spec_path);
        const auto started = std::chrono::steady_clock::now();

        ggml_backend_load_all();
        llama_backend_init();
        common_params params;
        // the parser of the server reads a full argv: the program name comes first
        std::vector<char *> parser_args(argv, argv + 1);
        parser_args.insert(parser_args.end(), server_args.begin(), server_args.end());
        const bool parsed = common_params_parse(int(parser_args.size()), parser_args.data(), params, LLAMA_EXAMPLE_SERVER);
        need(parsed, "the server arguments were not accepted");
        // the server asks for one logit row per sequence and call
        params.n_outputs_max = 1;
        params.n_outputs_max_per_seq = 1;
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);
        common_fit_apply(params, mparams, cparams);

        llama_model * loaded = common_model_load(params.model.get_paths(), mparams);
        need(loaded != nullptr, "the model did not load");
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(loaded, llama_model_free);
        const llama_vocab * vocab = llama_model_get_vocab(model.get());
        const int width = llama_model_n_embd(model.get());
        const int layers = llama_model_n_layer(model.get());
        const int vocab_size = llama_vocab_n_tokens(vocab);
        need(vocab_size == spec.vocab, "vocab is not the one of the spec");
        need(llama_vocab_is_eog(vocab, spec.eos), "the eos of the spec is an end token");

        std::vector<Module> modules = read_weights(weights_path, width);
        for (const Module & m : modules) {
            need(m.layer < layers, "a module sits beyond the last block");
        }
        std::set<int> every;
        for (const Module & m : modules) {
            every.insert(m.layer);
        }
        std::filesystem::create_directory(out_path);
        const std::filesystem::path out(out_path);
        std::filesystem::create_directory(out / "raw");

        json pass_records = json::array();
        std::map<std::string, Result> reference;          // the off pass: ids and logits
        std::map<std::string, Result> norm_reference;     // the zero pass: the terminal norm per step
        json hooks = json::array();
        for (const Pass & pass : passes) {
            Hook hook;
            hook.modules = &modules;
            hook.zero = pass.zero;
            hook.width = width;
            if (pass.hooked) {
                hook.active = pass.zero ? every : pass.layers;
                for (int layer : pass.layers) {
                    need(every.count(layer), "pass " + pass.name + ": no module at block " + std::to_string(layer));
                }
            }
            llama_context_params context_params = cparams;
            if (pass.hooked) {
                context_params.cb_eval = Hook::callback;
                context_params.cb_eval_user_data = &hook;
            }
            llama_context * made = llama_init_from_model(model.get(), context_params);
            need(made != nullptr, "the context did not start for pass " + pass.name);
            std::string tag = pass.name;                  // a directory name on every host
            std::replace(tag.begin(), tag.end(), ':', '-');
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(made, llama_free);
            Engine engine{ctx.get(), int(llama_n_ubatch(ctx.get())), vocab_size, pass.hooked ? &hook : nullptr};
            const auto pass_started = std::chrono::steady_clock::now();

            std::map<std::string, Result> first;
            json rows = json::array();
            for (const Row & row : spec.rows) {
                const std::vector<int32_t> * forced = nullptr;
                std::vector<int32_t> forced_copy;
                if (pass.hooked && !pass.zero) {
                    const auto found = reference.find(row.name);
                    need(found != reference.end(), "pass " + pass.name + ": no off result for " + row.name);
                    forced_copy = found->second.ids;
                    forced = &forced_copy;
                }
                const auto place = first.find(row.name);
                if (place == first.end()) {
                    const std::filesystem::path traces = out / "raw" / (tag + "-" + row.name);
                    if (pass.hooked) {
                        std::filesystem::create_directories(traces);
                    }
                    Result result = generate(engine, vocab, row, forced, pass.hooked ? traces : std::filesystem::path());
                    json record = {
                        {"name", row.name}, {"prompt_tokens", row.prompt.size()}, {"finish", result.finish},
                        {"stop_token", result.stop_token}, {"steps", result.steps.size()}, {"ids", result.ids},
                        {"first_divergence", result.first_divergence < 0 ? json() : json(result.first_divergence)},
                        {"prompt_ms", result.prompt_ms}, {"decode_ms", result.decode_ms},
                        {"top1", std::vector<int32_t>()}, {"top1_logit", std::vector<float>()},
                        {"top2", std::vector<int32_t>()}, {"top2_logit", std::vector<float>()},
                        {"recompute", json::array()}, {"dumps", json::object()}};
                    for (const Step & step : result.steps) {
                        record["top1"].push_back(step.top1);
                        record["top1_logit"].push_back(step.top1_logit);
                        record["top2"].push_back(step.top2);
                        record["top2_logit"].push_back(step.top2_logit);
                    }
                    // the cache: the same tokens again in a fresh memory against the cached steps
                    std::vector<int32_t> prefix = row.prompt;
                    for (int position : sample_positions(int(result.steps.size()), spec.dump)) {
                        std::vector<float> fresh_norm;
                        prefix.resize(row.prompt.size());
                        prefix.insert(prefix.end(), result.ids.begin(), result.ids.begin() + position);
                        llama_memory_clear(llama_get_memory(ctx.get()), true);
                        double ms = 0.0;
                        const std::vector<float> fresh = engine.feed(prefix, &fresh_norm, &ms, std::filesystem::path());
                        const Diff diff = compare(fresh, result.steps[position].logits);
                        const Step fresh_step = summarize(fresh);
                        record["recompute"].push_back({
                            {"position", position}, {"tokens", prefix.size()}, {"fresh_ms", ms},
                            {"argmax_equal", fresh_step.top1 == result.steps[position].top1},
                            {"cached_margin", result.steps[position].top1_logit - result.steps[position].top2_logit},
                            {"fresh_margin", fresh_step.top1_logit - fresh_step.top2_logit},
                            {"logits", diff_json(diff)},
                            {"norm", diff_json(compare(fresh_norm, result.steps[position].norm))}});
                        const std::filesystem::path dump = out / "raw" / tag / (row.name + "-" + std::to_string(position) + ".f32");
                        std::filesystem::create_directories(dump.parent_path());
                        write_raw(dump, result.steps[position].logits);
                        record["dumps"][std::to_string(position)] = dump.string();
                    }
                    rows.push_back(record);
                    first[row.name] = std::move(result);
                } else {
                    // the same request again in the same context after other requests
                    Result again = generate(engine, vocab, row, forced, std::filesystem::path());
                    const Result & before = place->second;
                    json record = {{"name", row.name}, {"repeat_of", row.name}, {"finish", again.finish},
                                   {"steps", again.steps.size()}, {"ids_equal", again.ids == before.ids},
                                   {"first_divergence", again.first_divergence < 0 ? json() : json(again.first_divergence)},
                                   {"steps_compared", json::array()}};
                    Diff logits, norms;
                    const size_t count = std::min(before.steps.size(), again.steps.size());
                    record["step_count_equal"] = before.steps.size() == again.steps.size();
                    for (size_t i = 0; i < count; ++i) {
                        const Diff a = compare(before.steps[i].logits, again.steps[i].logits);
                        const Diff b = compare(before.steps[i].norm, again.steps[i].norm);
                        logits.bitwise = logits.bitwise && a.bitwise;
                        logits.differing += a.differing;
                        logits.max_abs = std::max(logits.max_abs, a.max_abs);
                        norms.bitwise = norms.bitwise && b.bitwise;
                        norms.differing += b.differing;
                        norms.max_abs = std::max(norms.max_abs, b.max_abs);
                    }
                    record["logits"] = diff_json(logits);
                    record["norm"] = diff_json(norms);
                    rows.push_back(record);
                }
            }

            // against the earlier passes on the same prefix, step by step: logits against the
            // off pass, the terminal norm against the zero pass (the off pass reads no norm)
            json against = json::object();
            if (pass.name != "off") {
                Diff all, norms;
                const bool with_norms = !pass.zero && !norm_reference.empty();
                for (const auto & item : first) {
                    const Result & mine = item.second;
                    const Result & base = reference.at(item.first);
                    const Result & norm_base = with_norms ? norm_reference.at(item.first) : base;
                    Diff row_diff, row_norm;
                    const size_t count = std::min(mine.steps.size(), base.steps.size());
                    for (size_t i = 0; i < count; ++i) {
                        const Diff a = compare(mine.steps[i].logits, base.steps[i].logits);
                        const Diff b = with_norms ? compare(mine.steps[i].norm, norm_base.steps[i].norm) : Diff();
                        row_diff.bitwise = row_diff.bitwise && a.bitwise;
                        row_diff.differing += a.differing;
                        row_diff.max_abs = std::max(row_diff.max_abs, a.max_abs);
                        row_norm.bitwise = row_norm.bitwise && b.bitwise;
                        row_norm.differing += b.differing;
                        row_norm.max_abs = std::max(row_norm.max_abs, b.max_abs);
                    }
                    against[item.first] = {{"steps", count}, {"logits", diff_json(row_diff)},
                                          {"norm", with_norms ? json(diff_json(row_norm)) : json()},
                                          {"ids_equal", mine.ids == base.ids}};
                    all.bitwise = all.bitwise && row_diff.bitwise;
                    all.differing += row_diff.differing;
                    all.max_abs = std::max(row_diff.max_abs, all.max_abs);
                    norms.bitwise = norms.bitwise && row_norm.bitwise;
                    norms.differing += row_norm.differing;
                    norms.max_abs = std::max(norms.max_abs, row_norm.max_abs);
                }
                against["_all"] = {{"logits", diff_json(all)}, {"norm", with_norms ? json(diff_json(norms)) : json()}};
            }
            if (pass.name == "off") {
                reference = first;
            }
            if (pass.zero) {
                norm_reference = first;
            }
            hooks.push_back({
                {"pass", pass.name}, {"hooked", pass.hooked}, {"zero", pass.zero},
                {"layers", pass.layers}, {"calls", hook.calls}, {"prefill_calls", hook.prefill_calls},
                {"decode_calls", hook.decode_calls}, {"prefill_tokens", hook.prefill_tokens},
                {"decode_tokens", hook.decode_tokens}, {"applied", hook.applied},
                {"applied_calls", hook.applied_calls}, {"readback_failures", hook.readback_failures},
                {"guarded", hook.guarded}, {"rel_min", hook.rel_min == HUGE_VAL ? json() : json(hook.rel_min)},
                {"rel_max", hook.rel_max}});
            pass_records.push_back({
                {"name", pass.name}, {"hooked", pass.hooked}, {"zero", pass.zero}, {"layers", pass.layers},
                {"n_ctx", llama_n_ctx(ctx.get())}, {"n_batch", llama_n_batch(ctx.get())}, {"n_ubatch", llama_n_ubatch(ctx.get())},
                {"rows", rows}, {"against_off", against},
                {"seconds", seconds_since(pass_started)}});
            ctx.reset();
            std::cout << "pass " << pass.name << " done in " << seconds_since(pass_started) << " s" << std::endl;
        }
        model.reset();
        llama_backend_free();

        json receipt = {
            {"schema", "R38-R8-P01-SIDECAR-v1"},
            {"arguments", std::vector<std::string>(server_args.begin(), server_args.end())},
            {"width", width}, {"layers", layers}, {"vocab", vocab_size},
            {"context", {{"n_ctx", cparams.n_ctx}, {"n_batch", cparams.n_batch}, {"n_ubatch", cparams.n_ubatch},
                         {"n_seq_max", cparams.n_seq_max}, {"n_threads", cparams.n_threads},
                         {"n_threads_batch", cparams.n_threads_batch}, {"type_k", int(cparams.type_k)},
                         {"type_v", int(cparams.type_v)}, {"flash_attn_type", int(cparams.flash_attn_type)},
                         {"offload_kqv", cparams.offload_kqv}, {"op_offload", cparams.op_offload},
                         {"no_perf", cparams.no_perf}, {"swa_full", cparams.swa_full}, {"kv_unified", cparams.kv_unified},
                         {"n_outputs_max", cparams.n_outputs_max}, {"n_outputs_max_per_seq", cparams.n_outputs_max_per_seq}}},
            {"model", {{"n_gpu_layers", params.n_gpu_layers},
                       {"tensor_buft_overrides", params.tensor_buft_overrides.size()},
                       {"load_mode", int(mparams.load_mode)}, {"check_tensors", mparams.check_tensors},
                       {"warmup", params.warmup}}},
            {"modules", json::array()},
            {"passes", pass_records}, {"hooks", hooks}, {"spec_rows", spec.rows.size()},
            {"seconds", seconds_since(started)}};
        for (const Module & m : modules) {
            receipt["modules"].push_back({{"layer", m.layer}, {"source", m.source}, {"rank", m.rank},
                                          {"gate_rank", m.gate_rank}, {"bound", m.bound}, {"eps", m.eps},
                                          {"fixed_gate", m.fixed_gate}});
        }
        std::ofstream(out / "receipt.json") << receipt.dump(1) << std::endl;
        std::cout << "post_moe complete: " << passes.size() << " passes, " << spec.rows.size() << " rows, "
                  << seconds_since(started) << " s" << std::endl;
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "post_moe: " << e.what() << std::endl;
        return 1;
    }
}
