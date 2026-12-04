// src/models/bailingmoe3/model.hpp - loaded bailingmoe3 (Ling-3.2-Air) model: dense/gguf weights on GPU 0,
// token embeddings in host RAM, and shared 3-tier ExpertTier over the 40 MoE layers.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/mmproj.hpp"
#include "models/bailingmoe3/pack.hpp"
#include "models/bailingmoe3/zha_mla_state.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::bailingmoe3 {

struct DevTensor {
    void* ptr = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    std::vector<uint64_t> shape;
};

constexpr int64_t kDefaultContext = 8192;
constexpr uint64_t kCardSpare = 512ull << 20;

class BailingMoe3Model final : public model::LoadedModel {
public:
    BailingMoe3Model();
    ~BailingMoe3Model() override;

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const DevTensor* tensor(const std::string& name) const;
    const DevTensor* tensor(int layer, const char* suffix) const {
        return tensor("blk." + std::to_string(layer) + "." + suffix);
    }

    bool embedding_row(int32_t token, float* out) const;
    core::ExpertTierSpec tier_spec() const;

    struct SharedTier {
        std::shared_ptr<core::ExpertTier> tier;
        float* h_x = nullptr;
        float* h_rows = nullptr;
    };
    SharedTier& shared_tier() const { return shared_tier_; }

    const model::LoadRequest& flags() const { return flags_; }
    const std::string& path() const { return path_; }
    int fd() const { return fd_; }
    int device() const { return device_; }
    bool cache_fp8() const { return fp8_; }
    const ZhaMlaConfig& zha_config() const { return zha_cfg_; }
    int spec() const { return spec_; }
    bool has_mtp() const { return mtp_enabled_; }
    const DevTensor* mtp_tensor(const char* suffix) const;
    const uint8_t* mtp_experts_ram() const { return mtp_experts_ram_.empty() ? nullptr : mtp_experts_ram_.data(); }
    const kernels::NativeExpertLayout& mtp_gpu_lay() const { return mtp_gpu_lay_; }
    int draft_experts() const { return std::clamp(flags_.draft_experts, 0, 64); }
    bool has_vision() const { return vis_staged_; }
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid, cudaStream_t stream, bool& shrunk, bool& lent);
    void release_vision(bool& shrunk, bool& lent);

private:
    Pack pack_;
    ZhaMlaConfig zha_cfg_;
    model::ModelDesc desc_;
    std::map<std::string, DevTensor> dev_;
    mutable SharedTier shared_tier_;
    model::LoadRequest flags_;
    std::string path_;
    platform::MappedFile embd_map_;
    const uint8_t* embd_ = nullptr;
    int embd_type_ = 0;
    uint64_t embd_row_bytes_ = 0;
    int device_ = 0, fd_ = -1;
    bool fp8_ = true;
    int64_t ctx_ = kDefaultContext;
    int spec_ = 1;
    bool mtp_enabled_ = false;
    std::map<std::string, DevTensor> mtp_dev_;
    std::vector<uint8_t> mtp_experts_ram_;
    kernels::NativeExpertLayout mtp_gpu_lay_{};
    vision::Mmproj mmproj_;
    vision::CudaEncoder vis_enc_;
    bool vis_staged_ = false;
    void* vis_arena_ = nullptr;
    size_t vis_arena_bytes_ = 0;
};

std::unique_ptr<model::ModelSession> make_session(BailingMoe3Model& model, std::string& err);

}  // namespace basalt::models::bailingmoe3
