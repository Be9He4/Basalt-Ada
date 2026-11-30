// src/models/qwen35moe/kernels.hpp - small model-specific CUDA glue kernels (doorbell ring/merge, MoE reduce, MTP cat).
#pragma once

#include <cstdint>

namespace basalt::models::qwen35moe {

struct MoeBell {
    uint32_t ring;
    uint32_t ticket;
    uint32_t done;
    uint32_t abort;
};

void launch_moe_ring(int layer, int rows, int k, int n_expert, int width, const unsigned long long* tab,
                     const float* x, const int32_t* ids, float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq,
                     void* stream);

void launch_moe_merge(int rows, int k, int n_expert, int width, const unsigned long long* tab, const int32_t* ids,
                      const float* host_out, float* expert_out, MoeBell* bell, const uint32_t* seq, void* stream);

void launch_moe_reduce_add(const float* expert_out, const float* weights, int rows, int k, int width,
                           const float* shexp_out, const float* shexp_gate, float* residual, void* stream);

void launch_moe_reduce_add_bf16(const float* expert_out, const float* weights, int rows, int k, int width,
                                const float* shexp_out, const float* shexp_gate, uint16_t* residual, void* stream);

void launch_sigmoid_mul(const float* gate_logit, float* vec, int rows, int width, void* stream);

}  // namespace basalt::models::qwen35moe
