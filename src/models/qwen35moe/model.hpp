// src/models/qwen35moe/model.hpp - loaded Qwen3.6 / qwen35moe model (weights, ExpertTier, MTP, Vision).
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/adapter.hpp"
#include "models/qwen35moe/experts.hpp"
#include "models/qwen35moe/pack.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::vision {
class Mmproj;
class CudaEncoder;
class CpuEncoder;
}

namespace basalt::models::qwen35moe {

constexpr int64_t kDefaultContext = 8192;
constexpr int kChunk = 4096;

struct Q8Mat {
    const int8_t* codes = nullptr;        // wgemm::q8_planes int8 codes [rows][K]
    const uint16_t* scales = nullptr;     // row-major fp16 scales [rows][K/32]
    const uint16_t* scales_t = nullptr;   // transposed fp16 scales [K/32][scale_plane_ld(rows)] for prefill::q8
    int64_t rows = 0, cols = 0;
};

struct LayerWeights {
    bool recurrent = false;
    const float* attn_norm = nullptr;
    const float* post_attn_norm = nullptr;

    // GDN
    Q8Mat qkv, gate_z, ssm_out;
    const uint16_t* ssm_alpha = nullptr;
    const uint16_t* ssm_beta = nullptr;
    const uint16_t* ssm_ab = nullptr;
    const float* ssm_conv1d = nullptr;
    const float* ssm_dt = nullptr;
    const float* ssm_a = nullptr;
    const float* ssm_norm = nullptr;

    // Full attention
    Q8Mat q, k, v, o;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;

    // MoE + Shared expert
    const float* gate_inp = nullptr;
    const float* shexp_gate_inp = nullptr;
    Q8Mat shexp_gate, shexp_up, shexp_down;
    int gu_type = 0, d_type = 0;
    uint64_t blob_bytes = 0;
    uint64_t expert_stride = 0;
};

struct MtpWeights {
    bool present = false;
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    const float* shared_head_norm = nullptr;
    Q8Mat eh_proj;
    LayerWeights layer;
    const uint8_t* experts_dev = nullptr;   // all n_expert blobs contiguous on GPU
};

enum class KvFormat { Fp16, Int8, K8V4 };

class Qwen35MoeModel final : public model::LoadedModel {
public:
    Qwen35MoeModel();
    ~Qwen35MoeModel() override;

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.g; }
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    const MtpWeights& mtp() const { return mtp_; }
    const uint16_t* embedding() const { return embd_dev_; }
    const Q8Mat& head() const { return head_; }
    const float* output_norm() const { return output_norm_; }
    KvFormat kv_format() const { return kv_; }
    int64_t kv_resident() const { return kv_resident_; }
    int64_t kv_far_cells() const { return ctx_ - kv_resident_; }
    bool zha_enabled() const { return zha_; }
    int device() const { return device_; }
    const model::LoadRequest& flags() const { return flags_; }

    core::ExpertTier* tier() const { return tier_.get(); }
    TierExperts* experts() const { return experts_.get(); }
    int stage_experts() const { return stage_experts_; }
    uint64_t stage_slot() const { return stage_slot_; }
    int mtp_idx() const { return geo().n_layers; }
    int n_attn_layers() const { return n_attn_; }
    int n_gdn_layers() const { return n_gdn_; }
    int attn_slot(int l) const { return attn_idx_[(size_t) l]; }
    int gdn_slot(int l) const { return gdn_idx_[(size_t) l]; }

    vision::Mmproj* mmproj() const { return mmproj_.get(); }
    vision::CudaEncoder* cuda_encoder() const { return cuda_enc_.get(); }
    vision::CpuEncoder* cpu_encoder() const { return cpu_enc_.get(); }
    bool vision_cpu() const { return vision_cpu_; }
    bool vision_attach(int tokens, std::string& err);
    void vision_detach();
    vision::CpuEncoder* ensure_cpu_encoder(std::string& err);
    std::weak_ptr<void>& shared() { return shared_; }

private:
    bool load_q8(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file, Q8Mat& m,
                 std::string& err);
    float* load_f32(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    uint16_t* load_bf16(const std::string& name, uint64_t elems, core::LoadPlan& reads, int file, std::string& err);
    void* device_buf(uint64_t bytes);

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    std::vector<int> attn_idx_, gdn_idx_;
    int n_attn_ = 0, n_gdn_ = 0;
    MtpWeights mtp_;
    Q8Mat head_;
    float* output_norm_ = nullptr;
    uint16_t* embd_host_ = nullptr;
    uint16_t* embd_dev_ = nullptr;
    std::vector<void*> dev_;
    KvFormat kv_ = KvFormat::Fp16;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    int64_t kv_resident_ = kDefaultContext;
    bool zha_ = false;
    std::unique_ptr<core::ExpertTier> tier_;
    std::unique_ptr<TierExperts> experts_;
    float* tier_rows_ = nullptr;
    int stage_experts_ = 0;
    uint64_t stage_slot_ = 0;
    std::unique_ptr<vision::Mmproj> mmproj_;
    std::unique_ptr<vision::CudaEncoder> cuda_enc_;
    std::unique_ptr<vision::CpuEncoder> cpu_enc_;
    bool vision_cpu_ = false;
    void* enc_arena_ = nullptr;
    size_t enc_bytes_ = 0;
    bool vision_lent_ = false;
    std::string pack_path_;
    std::weak_ptr<void> shared_;
};

}  // namespace basalt::models::qwen35moe
