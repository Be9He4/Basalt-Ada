// src/models/bailingmoe3/pack.hpp - bailingmoe3 .basalt pack geometry, tensor table, and experts layout.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::bailingmoe3 {

struct Geometry {
    int n_layers = 0;         ///< trunk layers (block_count - nextn_predict_layers)
    int n_dense = 2;          ///< leading_dense_block_count
    int n_embd = 0;
    int n_ff = 0;             ///< dense MLP intermediate size
    int n_vocab = 0;
    int64_t context_length = 0;
    float rms_eps = 1e-6f;

    // Attention & KDA
    int n_heads = 32;
    int kda_head_dim = 128;
    int kda_conv = 4;
    float kda_lower_bound = -5.0f;
    std::vector<int> head_count_kv;   ///< 0 = KDA linear layer, > 0 = Gated MLA layer

    // MLA
    int kv_lora_rank = 512;
    int qk_nope_dim = 128;
    int qk_rope_dim = 64;
    int qk_head_dim = 192;
    int v_head_dim = 128;
    float rope_theta = 6000000.0f;

    // MoE
    int n_expert = 512;
    int n_used = 8;
    int n_group = 8;
    int topk_group = 4;
    int n_shared = 1;
    int n_ff_exp = 768;
    int n_ff_shexp = 768;
    float routed_scale = 2.5f;
    bool norm_topk_prob = true;
    std::vector<float> swiglu_clamp_exp;
    std::vector<float> swiglu_clamp_shexp;

    bool is_kda(int l) const { return l >= 0 && l < (int) head_count_kv.size() && head_count_kv[(size_t) l] == 0; }
    bool is_dense(int l) const { return l >= 0 && l < n_dense; }
    int num_mla_layers() const {
        int c = 0;
        for (int l = 0; l < n_layers; ++l)
            if (!is_kda(l)) ++c;
        return c;
    }
    int num_kda_layers() const { return n_layers - num_mla_layers(); }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
    uint64_t offset = 0;           ///< absolute file offset
    uint64_t bytes = 0;
};

struct ExpertLayer {
    bool present = false;
    int gu_type = 0, up_type = -1, d_type = 0;
    uint64_t offset = 0, blob_bytes = 0;
};

struct MtpPack {
    bool present = false;
    int layer = -1;
    std::map<std::string, TensorRef> tensors;
    ExpertLayer experts;

    const TensorRef* find(const char* suffix) const {
        if (layer < 0) return nullptr;
        auto it = tensors.find("blk." + std::to_string(layer) + "." + suffix);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;
    core::FileRange experts_range;
    core::FileRange vision_mmproj;
    MtpPack mtp;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorRef* find(int layer, const char* suffix) const {
        return find("blk." + std::to_string(layer) + "." + suffix);
    }
};

/// Opens a bailingmoe3 .basalt pack and fills `p`.
bool open_pack(const std::string& path, Pack& p, std::string& err);

/// Parses `experts.layout` text into `experts` (exposed for CPU unit tests).
bool parse_experts_layout(const std::string& layout_raw, int n_layers, int n_dense, int n_expert,
                          uint64_t experts_bytes, std::vector<ExpertLayer>& experts, std::string& err);

}  // namespace basalt::models::bailingmoe3
