#pragma once
#include "llama-model-loader.h"

// Qwen4 GGUF exporters concatenate these projection rows. The existing graph
// consumes the separate projections; the two descriptors share the original
// shard, quantized row stride and file offsets, including under direct I/O.
static void qwen4_projection_views(llama_model_loader & ml) {
    if (ml.arch_name != "qwen4exp") return;
    struct rule { const char * packed; const char * first; const char * second; };
    static const rule rules[] = {
        {"hc_attn_down_inject", "hc_attn_down", "hc_attn_inject"},
        {"hc_ffn_down_inject",  "hc_ffn_down",  "hc_ffn_inject"},
        {"attn_qkv_gate",       "attn_qkv",     "attn_gate"},
        {"ssm_beta_alpha",      "ssm_beta",     "ssm_alpha"},
    };
    std::vector<std::pair<std::string, unsigned>> packed;
    for (const auto & entry : ml.weights_map) {
        const auto dot = entry.first.find('.', 4);
        if (entry.first.compare(0, 4, "blk.") || dot == std::string::npos) continue;
        const auto tail = entry.first.substr(dot + 1);
        for (unsigned i = 0; i < 4; ++i)
            if (tail == std::string(rules[i].packed) + ".weight") packed.emplace_back(entry.first, i);
    }
    if (packed.empty()) return;
    uint32_t hc, rank, inner, heads, groups, state;
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT, hc);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, rank);
    ml.get_key(LLM_KV_SSM_INNER_SIZE, inner);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, heads);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT, groups);
    ml.get_key(LLM_KV_SSM_STATE_SIZE, state);
    const int64_t first_rows[]  = {rank, rank, int64_t(2)*groups*state + inner, heads};
    const int64_t second_rows[] = {hc, hc, inner, heads};
    ggml_context_ptr ctx(ggml_init({2 * packed.size() * ggml_tensor_overhead(), nullptr, true}));
    if (!ctx) throw std::runtime_error("could not allocate Qwen4 projection metadata");
    for (const auto & entry : packed) {
        const unsigned i = entry.second;
        const auto original = ml.weights_map.at(entry.first);
        const auto * t = original.tensor;
        if (!ggml_is_matrix(t) || !ggml_is_contiguous(t) || first_rows[i] <= 0 ||
            second_rows[i] <= 0 || first_rows[i] + second_rows[i] != t->ne[1])
            throw std::runtime_error("invalid packed Qwen4 projection: " + entry.first);
        const auto prefix = entry.first.substr(0, entry.first.find('.', 4) + 1);
        auto add = [&](const char * suffix, int64_t rows, size_t offset) {
            auto name = prefix + suffix + ".weight";
            auto w = original;
            w.tensor = ggml_new_tensor_2d(ctx.get(), t->type, t->ne[0], rows);
            ggml_set_name(w.tensor, name.c_str());
            w.offs += offset;
            if (!ml.weights_map.emplace(name, w).second)
                throw std::runtime_error("duplicate Qwen4 projection: " + name);
        };
        add(rules[i].first, first_rows[i], 0);
        add(rules[i].second, second_rows[i], size_t(first_rows[i]) * t->nb[1]);
        ml.weights_map.erase(entry.first);
    }
    ml.contexts.emplace_back(std::move(ctx));
}
