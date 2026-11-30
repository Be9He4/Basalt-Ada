// src/models/qwen35moe/pack.cpp - parse meta, experts.layout, mtp_experts.layout, and vision/mmproj.
#include "models/qwen35moe/pack.hpp"

#include <sstream>

namespace basalt::models::qwen35moe {
namespace {

using core::Json;

bool parse_experts_layout(const std::string& text, int expected_layers, int expected_n_expert,
                          std::vector<ExpertLayerLayout>& out, std::string& err) {
    out.clear();
    std::istringstream iss(text);
    std::string line;
    bool first = true;
    while (std::getline(iss, line)) {
        if (line.empty()) continue;
        if (first && line[0] == '#') {
            first = false;
            if (line.find("n_expert " + std::to_string(expected_n_expert)) == std::string::npos) {
                err = "qwen35moe: experts.layout expert count mismatch";
                return false;
            }
            continue;
        }
        first = false;
        ExpertLayerLayout el;
        std::istringstream ls(line);
        if (!(ls >> el.layer >> el.gu_type >> el.d_type >> el.offset >> el.blob_bytes)) {
            err = "qwen35moe: bad experts.layout row: " + line;
            return false;
        }
        out.push_back(el);
    }
    if ((int) out.size() != expected_layers) {
        err = "qwen35moe: expected " + std::to_string(expected_layers) + " expert layers, got " +
              std::to_string(out.size());
        return false;
    }
    return true;
}

std::vector<bool> bool_arr(const Json* j) {
    std::vector<bool> v;
    if (j && j->is_array())
        for (const Json& x : j->items) v.push_back(x.is_number() ? x.num() != 0 : x.b);
    return v;
}

}  // namespace

bool Pack::open(const std::string& path, std::string& err) {
    if (!file.open(path, err) || !file.load_meta(err)) return false;
    const Json& meta = file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != kArch) {
        err = path + ": not a qwen35moe pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }

    auto num = [&](const std::string& s, double def = 0.0) {
        const Json* j = kv->get("qwen35moe." + s);
        return j && j->is_number() ? j->num() : def;
    };

    g = Geometry{};
    g.n_layers = (int) num("block_count");
    g.n_embd = (int) num("embedding_length");
    if (const Json* t = kv->get("tokenizer.ggml.tokens")) g.n_vocab = (int) t->count;
    g.n_head = (int) num("attention.head_count");
    g.n_kv = (int) num("attention.head_count_kv");
    g.head_dim = (int) num("attention.key_length");
    g.n_expert = (int) num("expert_count");
    g.n_used = (int) num("expert_used_count");
    g.n_ff_exp = (int) num("expert_feed_forward_length");
    g.n_ff_shexp = (int) num("expert_shared_feed_forward_length", g.n_ff_exp);
    g.gdn_state = (int) num("ssm.state_size");
    g.gdn_k_heads = (int) num("ssm.group_count");
    g.gdn_v_heads = (int) num("ssm.time_step_rank");
    g.gdn_conv = (int) num("ssm.conv_kernel");
    g.full_attn_interval = (int) num("full_attention_interval", 4.0);
    g.n_nextn = (int) num("nextn_predict_layers");
    g.context_length = (int64_t) num("context_length");
    g.eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    g.rope.rot = (int) num("rope.dimension_count");
    g.rope.theta = (float) num("rope.freq_base", 10000000.0);

    int sec[3] = {0, 0, 0};
    if (const Json* s = kv->get("qwen35moe.rope.dimension_sections"); s && s->is_array())
        for (size_t i = 0; i < 3 && i < s->items.size(); ++i) sec[i] = (int) s->items[i].u64();
    if (sec[0] + sec[1] + sec[2] != g.rope.rot / 2) {
        err = path + ": rope.dimension_sections do not cover rope.dimension_count / 2";
        return false;
    }
    for (int i = 0; i < g.rope.rot / 2 && i < 64; ++i)
        g.rope.axis[i] = (int8_t) (i % 3 == 1 && i < 3 * sec[1] ? 1 : i % 3 == 2 && i < 3 * sec[2] ? 2 : 0);

    const std::vector<bool> rec = bool_arr(kv->get("qwen35moe.attention.recurrent_layers"));
    g.recurrent.assign((size_t) g.n_layers, false);
    for (int il = 0; il < g.n_layers; ++il) {
        g.recurrent[(size_t) il] = rec.size() >= (size_t) g.n_layers ? rec[(size_t) il]
                                                                     : ((il + 1) % g.full_attn_interval != 0);
    }

    if (g.n_layers <= 0 || g.n_embd <= 0 || g.n_vocab <= 0 || g.n_expert <= 0 || g.n_used <= 0) {
        err = path + ": meta.gguf_kv's qwen35moe geometry is incomplete";
        return false;
    }

    const core::ModelFile::Section* s_gguf = file.find("gguf");
    const core::ModelFile::Section* s_exp = file.find("experts");
    if (!s_gguf || !s_exp) {
        err = path + ": pack missing gguf or experts section";
        return false;
    }
    experts_range = file.range("experts");
    vision = file.range("vision/mmproj");
    if (file.find("mtp_experts")) {
        mtp_experts_range = file.range("mtp_experts");
        std::vector<uint8_t> mtp_bytes;
        if (!file.read("mtp_experts.layout", mtp_bytes, err)) return false;
        if (!parse_experts_layout(std::string(mtp_bytes.begin(), mtp_bytes.end()), 1, g.n_expert, mtp_experts, err))
            return false;
    }

    std::vector<uint8_t> layout_bytes;
    if (!file.read("experts.layout", layout_bytes, err)) return false;
    if (!parse_experts_layout(std::string(layout_bytes.begin(), layout_bytes.end()), g.n_layers, g.n_expert, experts, err))
        return false;

    for (const auto& [name, t] : tj->members) {
        TensorEntry te;
        te.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        te.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& d : sh->items) te.shape.push_back((int64_t) d.u64());
        std::string sec_name = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) sec_name = s->s;
        const core::ModelFile::Section* sec_ptr = file.find(sec_name);
        if (!sec_ptr) {
            err = path + ": tensor " + name + " names a missing section " + sec_name;
            return false;
        }
        te.offset = sec_ptr->offset + t.get("offset")->u64();
        tensors.emplace(name, std::move(te));
    }
    return true;
}

}  // namespace basalt::models::qwen35moe
