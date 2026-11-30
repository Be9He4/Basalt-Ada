// src/models/qwen35moe/kernels.cu - doorbell ring/merge, MoE reduce + gated shared expert, and sigmoid scale.
#include "models/qwen35moe/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

namespace basalt::models::qwen35moe {
namespace {

__global__ void moe_ring_kernel(int layer, int rows, int k, int n_expert, int width,
                                const unsigned long long* __restrict__ tab, const float* __restrict__ x,
                                const int32_t* __restrict__ ids, float* __restrict__ x_m,
                                int32_t* __restrict__ ids_m, MoeBell* bell, uint32_t* seq) {
    const int tid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int) (gridDim.x * blockDim.x);
    const int total_pairs = rows * k;

    __shared__ int any_miss;
    if (threadIdx.x == 0) any_miss = 0;
    __syncthreads();

    int local_miss = 0;
    for (int p = tid; p < total_pairs; p += stride) {
        const int32_t e = ids[p];
        ids_m[p] = e;
        if (e >= 0 && e < n_expert && tab[e] == 0) local_miss = 1;
    }
    if (local_miss) atomicOr(&any_miss, 1);

    // Copy all input rows unconditionally when rows is small (<= 16). Only missed rows are read on CPU.
    for (int i = tid; i < rows * width; i += stride) x_m[i] = x[i];

    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        // Check across all pairs quickly on thread 0 if any block saw a miss
        bool miss = false;
        for (int p = 0; p < total_pairs; ++p) {
            const int32_t e = ids[p];
            if (e >= 0 && e < n_expert && tab[e] == 0) {
                miss = true;
                break;
            }
        }
        if (miss) {
            const uint32_t t = ++(*seq);
            kernels::doorbell_store_relaxed(&bell->ticket, t);
            const uint32_t word = 1u | ((uint32_t) (layer & 0xff) << 8) | ((uint32_t) rows << 16);
            kernels::doorbell_store_release(&bell->ring, word);
        }
    }
}

__global__ void moe_merge_kernel(int rows, int k, int n_expert, int width,
                                 const unsigned long long* __restrict__ tab, const int32_t* __restrict__ ids,
                                 const float* __restrict__ host_out, float* __restrict__ expert_out,
                                 const MoeBell* bell, const uint32_t* seq) {
    const int total_pairs = rows * k;
    bool miss = false;
    for (int p = 0; p < total_pairs; ++p) {
        const int32_t e = ids[p];
        if (e >= 0 && e < n_expert && tab[e] == 0) {
            miss = true;
            break;
        }
    }
    if (!miss) return;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        kernels::doorbell_spin(&bell->done, *seq, &bell->abort, 256);
    }
    __syncthreads();
    const int tid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int) (gridDim.x * blockDim.x);
    for (int p = 0; p < total_pairs; ++p) {
        const int32_t e = ids[p];
        if (e < 0 || e >= n_expert || tab[e] != 0) continue;
        const float* src = host_out + (size_t) p * width;
        float* dst = expert_out + (size_t) p * width;
        for (int i = tid; i < width; i += stride) dst[i] = src[i];
    }
}

__global__ void moe_reduce_add_kernel(const float* __restrict__ expert_out, const float* __restrict__ weights,
                                      int rows, int k, int width, const float* __restrict__ shexp_out,
                                      const float* __restrict__ shexp_gate, float* __restrict__ residual) {
    const int r = (int) blockIdx.y;
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= rows || c >= width) return;
    float sum = 0.0f;
    const float* wr = weights + (size_t) r * k;
    const float* er = expert_out + (size_t) r * k * width + c;
    for (int j = 0; j < k; ++j) sum += wr[j] * er[(size_t) j * width];
    if (shexp_out) {
        const float g = 1.0f / (1.0f + expf(-shexp_gate[r]));
        sum += g * shexp_out[(size_t) r * width + c];
    }
    residual[(size_t) r * width + c] += sum;
}

__global__ void moe_reduce_add_bf16_kernel(const float* __restrict__ expert_out, const float* __restrict__ weights,
                                           int rows, int k, int width, const float* __restrict__ shexp_out,
                                           const float* __restrict__ shexp_gate, uint16_t* __restrict__ residual) {
    const int r = (int) blockIdx.y;
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= rows || c >= width) return;
    float sum = 0.0f;
    const float* wr = weights + (size_t) r * k;
    const float* er = expert_out + (size_t) r * k * width + c;
    for (int j = 0; j < k; ++j) sum += wr[j] * er[(size_t) j * width];
    if (shexp_out) {
        const float g = 1.0f / (1.0f + expf(-shexp_gate[r]));
        sum += g * shexp_out[(size_t) r * width + c];
    }
    const size_t idx = (size_t) r * width + c;
    residual[idx] = kernels::bf16_from_f32(kernels::f32_from_bf16(residual[idx]) + sum);
}

__global__ void sigmoid_mul_kernel(const float* __restrict__ gate_logit, float* __restrict__ vec, int rows, int width) {
    const int r = (int) blockIdx.y;
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= rows || c >= width) return;
    const float g = 1.0f / (1.0f + expf(-gate_logit[r]));
    vec[(size_t) r * width + c] *= g;
}

}  // namespace

void launch_moe_ring(int layer, int rows, int k, int n_expert, int width, const unsigned long long* tab,
                     const float* x, const int32_t* ids, float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq,
                     void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    moe_ring_kernel<<<1, 256, 0, s>>>(layer, rows, k, n_expert, width, tab, x, ids, x_m, ids_m, bell, seq);
}

void launch_moe_merge(int rows, int k, int n_expert, int width, const unsigned long long* tab, const int32_t* ids,
                      const float* host_out, float* expert_out, MoeBell* bell, const uint32_t* seq, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    moe_merge_kernel<<<1, 256, 0, s>>>(rows, k, n_expert, width, tab, ids, host_out, expert_out, bell, seq);
}

void launch_moe_reduce_add(const float* expert_out, const float* weights, int rows, int k, int width,
                           const float* shexp_out, const float* shexp_gate, float* residual, void* stream) {
    const dim3 grid((unsigned) ((width + 255) / 256), (unsigned) rows);
    moe_reduce_add_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(expert_out, weights, rows, k, width, shexp_out,
                                                                   shexp_gate, residual);
}

void launch_moe_reduce_add_bf16(const float* expert_out, const float* weights, int rows, int k, int width,
                                const float* shexp_out, const float* shexp_gate, uint16_t* residual, void* stream) {
    const dim3 grid((unsigned) ((width + 255) / 256), (unsigned) rows);
    moe_reduce_add_bf16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(expert_out, weights, rows, k, width, shexp_out,
                                                                        shexp_gate, residual);
}

void launch_sigmoid_mul(const float* gate_logit, float* vec, int rows, int width, void* stream) {
    const dim3 grid((unsigned) ((width + 255) / 256), (unsigned) rows);
    sigmoid_mul_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(gate_logit, vec, rows, width);
}

}  // namespace basalt::models::qwen35moe
