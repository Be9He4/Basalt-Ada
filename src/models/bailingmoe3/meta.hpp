// src/models/bailingmoe3/meta.hpp - metadata validation and description for bailingmoe3 packs (CPU-only).
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::bailingmoe3 {

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string("bailingmoe3.") + suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "bailingmoe3") return "architecture is '" + arch->s + "', this adapter requires 'bailingmoe3'";
    for (const char* k : {"block_count", "embedding_length", "expert_count", "expert_used_count",
                          "kda.head_dim", "attention.kv_lora_rank", "attention.key_length_mla",
                          "attention.value_length_mla"}) {
        if (key_u(g, k) == 0) return std::string("missing or zero bailingmoe3.") + k;
    }
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = "bailingmoe3";
    const uint64_t total_blocks = key_u(g, "block_count");
    const uint64_t mtp = key_u(g, "nextn_predict_layers");
    d.n_layers = (int64_t) (total_blocks > mtp ? total_blocks - mtp : total_blocks);
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) key_u(g, "expert_feed_forward_length");
    d.n_expert_shared = (int64_t) key_u(g, "expert_shared_count");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace basalt::models::bailingmoe3
