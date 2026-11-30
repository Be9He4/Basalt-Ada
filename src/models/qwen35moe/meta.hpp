// src/models/qwen35moe/meta.hpp - qwen35moe metadata validation, description, and geometry (host-only, no CUDA).
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen35moe {

inline constexpr const char* kArch = "qwen35moe";

struct Geometry {
    int n_layers = 0;
    int n_embd = 0;
    int n_vocab = 0;
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    int n_expert = 0;
    int n_used = 0;
    int n_ff_exp = 0;
    int n_ff_shexp = 0;
    int gdn_state = 0;
    int gdn_k_heads = 0;
    int gdn_v_heads = 0;
    int gdn_conv = 0;
    int full_attn_interval = 4;
    int n_nextn = 0;
    int64_t context_length = 0;
    float eps = 1e-6f;
    kernels::RopeSpec rope{};
    std::vector<bool> recurrent;

    int gdn_value_dim() const { return gdn_v_heads * gdn_state; }
    int gdn_conv_channels() const { return 2 * gdn_k_heads * gdn_state + gdn_v_heads * gdn_state; }
    bool has_mtp() const { return n_nextn > 0; }
};

inline const MetaValue* key(const GgufFile& g, const char* suffix) {
    return g.get(std::string("qwen35moe.") + suffix);
}

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = key(g, suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires 'qwen35moe'";
    for (const char* k : {"block_count", "embedding_length", "attention.head_count", "attention.head_count_kv",
                          "attention.key_length", "rope.dimension_count", "expert_count", "expert_used_count",
                          "expert_feed_forward_length", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank",
                          "ssm.conv_kernel"}) {
        if (key_u(g, k) == 0) return std::string("missing or zero qwen35moe.") + k;
    }
    if (!g.get("tokenizer.ggml.tokens")) return "missing tokenizer.ggml.tokens";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) key_u(g, "expert_feed_forward_length");
    d.n_expert_shared = 1;
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

inline Geometry parse_geometry(const GgufFile& g, std::string& err) {
    Geometry o;
    o.n_layers = (int) key_u(g, "block_count");
    o.n_embd = (int) key_u(g, "embedding_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) o.n_vocab = (int) t->count;
    o.n_head = (int) key_u(g, "attention.head_count");
    o.n_kv = (int) key_u(g, "attention.head_count_kv");
    o.head_dim = (int) key_u(g, "attention.key_length");
    o.n_expert = (int) key_u(g, "expert_count");
    o.n_used = (int) key_u(g, "expert_used_count");
    o.n_ff_exp = (int) key_u(g, "expert_feed_forward_length");
    o.n_ff_shexp = (int) key_u(g, "expert_shared_feed_forward_length");
    if (o.n_ff_shexp == 0) o.n_ff_shexp = o.n_ff_exp;
    o.gdn_state = (int) key_u(g, "ssm.state_size");
    o.gdn_k_heads = (int) key_u(g, "ssm.group_count");
    o.gdn_v_heads = (int) key_u(g, "ssm.time_step_rank");
    o.gdn_conv = (int) key_u(g, "ssm.conv_kernel");
    if (o.gdn_state != 128 || o.gdn_k_heads != 16 || (o.gdn_v_heads != 32 && o.gdn_v_heads != 48) || o.gdn_conv != 4) {
        err = "qwen35moe: unsupported GDN geometry";
        return o;
    }
    o.full_attn_interval = (int) key_u(g, "full_attention_interval");
    if (o.full_attn_interval <= 0) o.full_attn_interval = 4;
    o.n_nextn = (int) key_u(g, "nextn_predict_layers");
    o.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* e = key(g, "attention.layer_norm_rms_epsilon")) o.eps = (float) e->num();
    o.rope.rot = (int) key_u(g, "rope.dimension_count");
    if (const MetaValue* f = key(g, "rope.freq_base")) o.rope.theta = (float) f->num();
    int sec[3] = {0, 0, 0};
    if (const MetaValue* s = key(g, "rope.dimension_sections"))
        for (size_t i = 0; i < 3 && i < s->items.size(); ++i) sec[i] = (int) s->items[i].u;
    if (sec[0] + sec[1] + sec[2] != o.rope.rot / 2) {
        err = "qwen35moe: rope.dimension_sections do not cover rope.dimension_count / 2";
        return o;
    }
    for (int i = 0; i < o.rope.rot / 2 && i < 64; ++i)
        o.rope.axis[i] = (int8_t) (i % 3 == 1 && i < 3 * sec[1] ? 1 : i % 3 == 2 && i < 3 * sec[2] ? 2 : 0);

    const MetaValue* rec = key(g, "attention.recurrent_layers");
    o.recurrent.resize((size_t) o.n_layers, false);
    for (int il = 0; il < o.n_layers; ++il) {
        if (rec && rec->items.size() >= (size_t) o.n_layers) o.recurrent[(size_t) il] = rec->items[(size_t) il].u != 0;
        else o.recurrent[(size_t) il] = ((il + 1) % o.full_attn_interval != 0);
    }
    return o;
}

}  // namespace basalt::models::qwen35moe
