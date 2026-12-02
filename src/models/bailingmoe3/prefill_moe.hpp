// src/models/bailingmoe3/prefill_moe.hpp - batched MoE prefill via prefill::mmq (CSR sort, double-buffered async
// staging, native mixed gate/up handling, and Ryzen CPU split for low-multiplicity RAM experts).
#pragma once

#include "basalt/prefill/moe_mmq.hpp"
#include "models/bailingmoe3/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::bailingmoe3 {

/// Returns the MMQ Q8_1 activation layout class (0 = D4, 1 = DS4, 2 = D2S6) matching src/prefill/mmq/mmq.cuh.
int mmq_ds_layout(int ggml_type) noexcept;

/// True when two ggml weight types share the exact same MMQ Q8_1 activation quantization layout.
inline bool same_mmq_ds_layout(int a, int b) noexcept {
    return mmq_ds_layout(a) == mmq_ds_layout(b);
}

class PrefillMoe {
public:
    PrefillMoe() = default;
    ~PrefillMoe() { release(); }

    PrefillMoe(const PrefillMoe&) = delete;
    PrefillMoe& operator=(const PrefillMoe&) = delete;

    bool init_host(BailingMoe3Model& m, int max_rows, std::string& err);
    bool acquire_device(std::string& err);
    void release_device();
    void release();

    uint64_t device_bytes() const { return device_bytes_; }
    bool can_run(int layer) const;

    bool run(int layer, int rows, const float* d_norm, const int32_t* d_ids, const float* d_weights,
             const float* d_shared, float* d_x, cudaStream_t stream, prefill::mmq::Context& mmq_ctx,
             std::string& err);

private:
    struct Stage {
        uint8_t* gu = nullptr;
        uint8_t* down = nullptr;
        int32_t* tok = nullptr;
        int32_t* pairs = nullptr;
        int32_t* bounds = nullptr;
        uint8_t* host = nullptr;   // lazy pinned host bounce buffer for file-only experts
        cudaEvent_t copied = nullptr;
        cudaEvent_t done = nullptr;
    };

    BailingMoe3Model* m_ = nullptr;
    int max_rows_ = 0;
    bool host_ready_ = false;
    bool device_ready_ = false;
    uint64_t device_bytes_ = 0;
    std::vector<uint8_t> layer_ok_;

    size_t max_gu_stride_ = 0;
    size_t max_d_stride_ = 0;
    size_t max_blob_bytes_ = 0;

    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t ev_ids_ = nullptr;
    cudaEvent_t ev_xnorm_ = nullptr;
    cudaEvent_t ev_cpu_pairs_ = nullptr;
    Stage stage_[2];

    float* plan_out_ = nullptr;
    int32_t* pair_ident_ = nullptr;
    void* xq_all_ = nullptr;
    void* xq1_ = nullptr;
    float* gu_ = nullptr;
    float* h_ = nullptr;
    void* xq2_ = nullptr;

    // Pinned host buffers
    int32_t* h_ids_ = nullptr;
    int32_t* h_launch_tok_ = nullptr;
    int32_t* h_launch_pairs_ = nullptr;
    int32_t* h_launch_bounds_ = nullptr;
    int32_t* h_cpu_pairs_ = nullptr;
    float* cpu_x_ = nullptr;
    float* cpu_rows_ = nullptr;
    std::vector<uint8_t> cpu_act_;

    // Reusable host CSR scratch
    std::vector<int32_t> h_cnt_;
    std::vector<int32_t> h_off_;
    std::vector<int32_t> h_pairs_;
};

}  // namespace basalt::models::bailingmoe3
