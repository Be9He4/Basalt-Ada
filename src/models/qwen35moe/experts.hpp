// src/models/qwen35moe/experts.hpp - routed experts via core::ExpertTier (VRAM blobs + CPU ExpertPool doorbell).
#pragma once

#include "basalt/core/expert_tier.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::models::qwen35moe {

class Qwen35MoeModel;

class TierExperts {
public:
    static constexpr int kRows = 16;
    static constexpr int kMoePairs = kRows * 8;

    ~TierExperts();
    static std::unique_ptr<TierExperts> make(const Qwen35MoeModel& m, core::ExpertTier& tier, float* host_out,
                                             std::string& err);

    bool off_card() const;
    const unsigned long long* tab(int l) const;
    bool begin_window(cudaStream_t stream, std::string& err);
    void ring(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream);
    void merge(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream);
    void issue_copies();
    void end_window(int rows, cudaStream_t stream);
    bool prompt_begin(cudaStream_t stream, std::string& err);
    bool failed(std::string& err) const;

private:
    struct Impl;
    TierExperts();
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::qwen35moe
