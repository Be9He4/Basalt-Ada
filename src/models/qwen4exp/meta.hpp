// src/models/qwen4exp/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <string>

namespace basalt::models::qwen4exp {

inline core::ModelGeometry geometry_from_gguf(const GgufFile& g) {
    core::ModelGeometry d;
    if (const MetaValue* v = g.get("qwen4exp.embedding_length")) d.n_embd = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.full_attention_interval")) d.qsa_interval = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.block_count")) {
        int64_t bc = (int64_t) v->u;
        if (const MetaValue* nn = g.get("qwen4exp.nextn_predict_layers")) {
            const int64_t nextn = (int64_t) nn->u;
            if (nextn > 0 && bc > nextn && (bc - nextn) % d.qsa_interval == 0) bc -= nextn;
        }
        d.n_layers = bc;
    }
    if (const MetaValue* v = g.get("qwen4exp.ssm.state_size")) d.ssm_state_size = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.ssm.group_count")) d.ssm_k_heads = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.ssm.time_step_rank")) d.ssm_v_heads = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.ssm.conv_kernel")) d.ssm_d_conv = (int64_t) v->u;
    d.ssm_value_dim = d.ssm_state_size * d.ssm_v_heads;
    d.ssm_conv_channels = 2 * d.ssm_state_size * d.ssm_k_heads + d.ssm_value_dim;
    if (const MetaValue* v = g.get("qwen4exp.attention.head_count")) d.n_head = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.attention.head_count_kv")) d.n_head_kv = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.attention.key_length")) d.head_dim = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.attention.indexer.head_count")) d.idx_q_heads = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.attention.indexer.key_length")) d.idx_key_dim = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.hyper_connection.count")) d.hc = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.hyper_connection.low_rank")) d.hc_lr = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.expert_count")) d.n_expert = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.expert_used_count")) d.n_expert_used = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.expert_feed_forward_length")) d.n_ff = (int64_t) v->u;
    if (const MetaValue* v = g.get("qwen4exp.embedding_length_per_layer_input")) d.ple_head_dim = (int64_t) v->u;
    else d.ple_head_dim = d.n_embd / 16;
    return d;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this adapter requires 'qwen4exp'";
    const char* reqs[] = {
        "qwen4exp.block_count",
        "qwen4exp.embedding_length",
        "qwen4exp.expert_count",
        "qwen4exp.expert_used_count",
        "qwen4exp.attention.head_count",
        "qwen4exp.attention.head_count_kv",
    };
    for (const char* k : reqs) {
        if (!g.get(k)) return std::string("missing ") + k;
    }
    const core::ModelGeometry geo = geometry_from_gguf(g);
    if (geo.n_embd != 2560 && geo.n_embd != 2048)
        return "qwen4exp.embedding_length = " + std::to_string(geo.n_embd) + ", expected 2560 or 2048";
    if (geo.n_layers <= 0 || geo.n_layers % geo.qsa_interval != 0)
        return "qwen4exp.block_count = " + std::to_string(geo.n_layers) + " is not a positive multiple of full_attention_interval";
    if (geo.n_head_kv != 2 || geo.head_dim != 256)
        return "qwen4exp.attention.head_count_kv / key_length must be 2 / 256";
    if (geo.hc != 4)
        return "qwen4exp.hyper_connection.count = " + std::to_string(geo.hc) + ", expected 4";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    const core::ModelGeometry geo = geometry_from_gguf(g);
    model::ModelDesc d;
    d.arch = "qwen4exp";
    d.n_layers = geo.n_layers;
    d.n_embd = geo.n_embd;
    d.n_expert = geo.n_expert;
    d.n_expert_used = geo.n_expert_used;
    d.n_ff_exp = geo.n_ff;
    d.n_vocab = 248320;
    return d;
}

}  // namespace basalt::models::qwen4exp
