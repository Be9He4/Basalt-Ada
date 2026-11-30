// src/models/bailingmoe3/pack.cpp - reads a bailingmoe3 .basalt pack's metadata, tensors, and experts.layout.
#include "models/bailingmoe3/pack.hpp"

#include <sstream>

namespace basalt::models::bailingmoe3 {
namespace {

int json_int(const core::Json* obj, const char* key, int def = 0) {
    if (!obj) return def;
    const core::Json* v = obj->get(key);
    return (v && v->is_number()) ? (int) v->num() : def;
}

int64_t json_i64(const core::Json* obj, const char* key, int64_t def = 0) {
    if (!obj) return def;
    const core::Json* v = obj->get(key);
    return (v && v->is_number()) ? (int64_t) v->num() : def;
}

float json_flt(const core::Json* obj, const char* key, float def = 0.0f) {
    if (!obj) return def;
    const core::Json* v = obj->get(key);
    return (v && v->is_number()) ? (float) v->num() : def;
}

bool json_bool(const core::Json* obj, const char* key, bool def = false) {
    if (!obj) return def;
    const core::Json* v = obj->get(key);
    return (v && v->type == core::Json::Type::Bool) ? v->b : def;
}

std::vector<int> json_int_arr(const core::Json* obj, const char* key) {
    std::vector<int> out;
    if (!obj) return out;
    const core::Json* v = obj->get(key);
    if (!v || !v->is_array()) return out;
    for (const auto& el : v->items)
        if (el.is_number()) out.push_back((int) el.num());
    return out;
}

std::vector<float> json_flt_arr(const core::Json* obj, const char* key) {
    std::vector<float> out;
    if (!obj) return out;
    const core::Json* v = obj->get(key);
    if (!v || !v->is_array()) return out;
    for (const auto& el : v->items)
        if (el.is_number()) out.push_back((float) el.num());
    return out;
}

}  // namespace

bool parse_experts_layout(const std::string& layout_raw, int n_layers, int n_dense, int n_expert,
                          uint64_t experts_bytes, std::vector<ExpertLayer>& experts, std::string& err) {
    experts.assign((size_t) n_layers, ExpertLayer{});
    std::istringstream iss(layout_raw);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        int l = -1, gu = -1, d = -1, up = -1;
        uint64_t off = 0, blob = 0;
        if (!(ls >> l >> gu >> d >> off >> blob)) {
            err = "malformed experts.layout line: " + line;
            return false;
        }
        if (!(ls >> up)) up = gu;
        if (l < 0 || l >= n_layers) {
            err = "experts.layout layer out of range: " + std::to_string(l);
            return false;
        }
        if (off + (uint64_t) n_expert * blob > experts_bytes) {
            err = "experts.layout exceeds experts section at layer " + std::to_string(l);
            return false;
        }
        experts[(size_t) l] = ExpertLayer{true, gu, up, d, off, blob};
    }
    for (int l = n_dense; l < n_layers; ++l) {
        if (!experts[(size_t) l].present) {
            err = "experts.layout misses MoE layer " + std::to_string(l);
            return false;
        }
    }
    return true;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const core::Json& m = p.file.meta();
    const core::Json* arch = m.get("arch");
    if (!arch || !arch->is_string() || arch->s != "bailingmoe3") {
        err = path + ": not a bailingmoe3 pack";
        return false;
    }
    const core::Json* geo = m.get("geometry");
    if (!geo || !geo->is_object()) {
        err = path + ": missing geometry";
        return false;
    }
    Geometry& g = p.geo;
    const int total_blocks = json_int(geo, "block_count");
    const int mtp = json_int(geo, "nextn_predict_layers", 0);
    g.n_layers = total_blocks > mtp ? total_blocks - mtp : total_blocks;
    g.n_dense = json_int(geo, "leading_dense_block_count", 2);
    g.n_embd = json_int(geo, "embedding_length");
    g.n_ff = json_int(geo, "feed_forward_length");
    g.n_vocab = json_int(geo, "vocab_size");
    g.context_length = json_i64(geo, "context_length", 262144);
    g.rms_eps = json_flt(geo, "attention.layer_norm_rms_epsilon", 1e-6f);

    g.n_heads = json_int(geo, "attention.head_count", 32);
    g.kda_head_dim = json_int(geo, "kda.head_dim", 128);
    g.kda_conv = json_int(geo, "ssm.conv_kernel", 4);
    g.kda_lower_bound = json_flt(geo, "kda.gate_lower_bound", -5.0f);
    g.head_count_kv = json_int_arr(geo, "attention.head_count_kv");

    g.kv_lora_rank = json_int(geo, "attention.kv_lora_rank", 512);
    g.qk_rope_dim = json_int(geo, "rope.dimension_count", 64);
    g.qk_head_dim = json_int(geo, "attention.key_length_mla", 192);
    g.qk_nope_dim = g.qk_head_dim - g.qk_rope_dim;
    g.v_head_dim = json_int(geo, "attention.value_length_mla", 128);
    g.rope_theta = json_flt(geo, "rope.freq_base", 6000000.0f);

    g.n_expert = json_int(geo, "expert_count", 512);
    g.n_used = json_int(geo, "expert_used_count", 8);
    g.n_group = json_int(geo, "expert_group_count", 8);
    g.topk_group = json_int(geo, "expert_group_used_count", 4);
    g.n_shared = json_int(geo, "expert_shared_count", 1);
    g.n_ff_exp = json_int(geo, "expert_feed_forward_length", 768);
    g.n_ff_shexp = json_int(geo, "expert_shared_feed_forward_length", 768);
    g.routed_scale = json_flt(geo, "expert_weights_scale", 2.5f);
    g.norm_topk_prob = json_bool(geo, "expert_weights_norm", true);
    g.swiglu_clamp_exp = json_flt_arr(geo, "swiglu_clamp_exp");
    g.swiglu_clamp_shexp = json_flt_arr(geo, "swiglu_clamp_shexp");

    if (g.n_layers <= 0 || g.n_embd <= 0 || (int) g.head_count_kv.size() < g.n_layers) {
        err = path + ": invalid bailingmoe3 geometry";
        return false;
    }

    const core::Json* ts = m.get("tensors");
    if (!ts || !ts->is_object()) {
        err = path + ": missing tensors";
        return false;
    }
    for (const auto& [name, val] : ts->members) {
        if (!val.is_object()) continue;
        std::string sec_name = "gguf";
        if (const core::Json* sec = val.get("section"); sec && sec->is_string()) {
            sec_name = sec->s;
            if (sec_name != "dense" && sec_name != "gguf") continue;
        }
        const core::ModelFile::Section* sref = p.file.find(sec_name);
        if (!sref) {
            err = path + ": missing section " + sec_name;
            return false;
        }
        const uint64_t sec_off = sref->offset;
        const uint64_t sec_bytes = sref->bytes;
        const uint64_t off = (uint64_t) json_i64(&val, "offset");
        const uint64_t bytes = (uint64_t) json_i64(&val, "bytes");
        if (off + bytes > sec_bytes) {
            err = path + ": tensor " + name + " out of section bounds";
            return false;
        }
        TensorRef tr;
        tr.name = name;
        tr.type = json_int(&val, "type_id");
        tr.offset = sec_off + off;
        tr.bytes = bytes;
        if (const core::Json* sh = val.get("shape"); sh && sh->is_array()) {
            for (const auto& d : sh->items)
                if (d.is_number()) tr.shape.push_back((uint64_t) d.num());
        }
        p.tensors.emplace(name, std::move(tr));
    }

    const core::ModelFile::Section* ex_sec = p.file.find("experts");
    if (!ex_sec) {
        err = path + ": missing experts section";
        return false;
    }
    const uint64_t ex_bytes = ex_sec->bytes;
    p.experts_range = p.file.range("experts");
    p.vision_mmproj = p.file.range("vision/mmproj");

    std::vector<uint8_t> layout_bytes;
    if (!p.file.read("experts.layout", layout_bytes, err)) return false;
    std::string layout_raw(layout_bytes.begin(), layout_bytes.end());
    if (!parse_experts_layout(layout_raw, g.n_layers, g.n_dense, g.n_expert, ex_bytes, p.experts, err)) return false;

    // Optional native 1-layer MTP drafter (mtp/dense + mtp/dense.index + mtp/gguf + mtp/experts + mtp/experts.layout)
    const core::Json* mtp_j = m.get("mtp");
    const core::ModelFile::Section* md_sec = p.file.find("mtp/dense");
    const core::ModelFile::Section* mg_sec = p.file.find("mtp/gguf");
    const core::ModelFile::Section* me_sec = p.file.find("mtp/experts");
    if (mtp_j && mtp_j->is_object() && md_sec && mg_sec && me_sec &&
        p.file.find("mtp/dense.index") && p.file.find("mtp/experts.layout")) {
        const core::Json* layers_j = mtp_j->get("layers");
        if (layers_j && layers_j->is_array() && !layers_j->items.empty() && layers_j->items[0].is_number()) {
            p.mtp.layer = (int) layers_j->items[0].num();
        }
        std::vector<uint8_t> idx_bytes;
        std::string tmp_err;
        if (p.mtp.layer >= 0 && p.file.read("mtp/dense.index", idx_bytes, tmp_err)) {
            std::istringstream iss(std::string(idx_bytes.begin(), idx_bytes.end()));
            std::string line;
            while (std::getline(iss, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream ls(line);
                std::string name;
                int layer = 0, kind = 0;
                uint64_t src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0, ne0 = 0, ne1 = 0;
                if (!(ls >> name >> layer >> kind >> src_off >> src_bytes >> dst_off >> dst_bytes >> ne0 >> ne1))
                    continue;
                if (kind == 0 || src_off + src_bytes > md_sec->bytes) continue;
                TensorRef tr;
                tr.name = name;
                tr.type = 0;   // F32
                tr.offset = md_sec->offset + src_off;
                tr.bytes = src_bytes;
                tr.shape.push_back(ne0);
                if (ne1 > 0) tr.shape.push_back(ne1);
                p.mtp.tensors.emplace(name, std::move(tr));
            }
        }
        if (const core::Json* mtp_ts = mtp_j->get("tensors"); mtp_ts && mtp_ts->is_object()) {
            for (const auto& [name, val] : mtp_ts->members) {
                if (!val.is_object()) continue;
                const uint64_t off = (uint64_t) json_i64(&val, "offset");
                const uint64_t bytes = (uint64_t) json_i64(&val, "bytes");
                if (off + bytes > mg_sec->bytes) continue;
                TensorRef tr;
                tr.name = name;
                tr.type = json_int(&val, "type_id");
                tr.offset = mg_sec->offset + off;
                tr.bytes = bytes;
                if (const core::Json* sh = val.get("shape"); sh && sh->is_array()) {
                    for (const auto& d : sh->items)
                        if (d.is_number()) tr.shape.push_back((uint64_t) d.num());
                }
                p.mtp.tensors.emplace(name, std::move(tr));
            }
        }
        std::vector<uint8_t> mel_bytes;
        if (p.file.read("mtp/experts.layout", mel_bytes, tmp_err)) {
            std::istringstream iss(std::string(mel_bytes.begin(), mel_bytes.end()));
            std::string line;
            while (std::getline(iss, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream ls(line);
                int layer = -1, gu = 0, d = 0;
                uint64_t off = 0, blob = 0;
                if (ls >> layer >> gu >> d >> off >> blob && layer == p.mtp.layer &&
                    off + blob * (uint64_t) g.n_expert <= me_sec->bytes) {
                    p.mtp.experts.present = true;
                    p.mtp.experts.gu_type = gu;
                    p.mtp.experts.d_type = d;
                    p.mtp.experts.offset = me_sec->offset + off;
                    p.mtp.experts.blob_bytes = blob;
                }
            }
        }
        p.mtp.present = p.mtp.experts.present &&
                        p.mtp.find("nextn.eh_proj.weight") &&
                        p.mtp.find("nextn.enorm.weight") &&
                        p.mtp.find("nextn.hnorm.weight") &&
                        p.mtp.find("layer_output_norm.weight") &&
                        p.mtp.find("attn_q.weight") &&
                        p.mtp.find("attn_kv_a_mqa.weight") &&
                        p.mtp.find("attn_k_b.weight") &&
                        p.mtp.find("attn_v_b.weight") &&
                        p.mtp.find("attn_output.weight") &&
                        p.mtp.find("attn_gate.weight") &&
                        p.mtp.find("ffn_gate_inp.weight");
    }
    return true;
}

}  // namespace basalt::models::bailingmoe3
