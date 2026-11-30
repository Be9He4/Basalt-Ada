// src/models/bailingmoe3/kernels/mla.cu - Gated MLA kernels: NeoX RoPE, kv_a RMSNorm + KV cache write (FP16/FP8),
// query assembly, and causal absorbed MLA attention.
#include "basalt/models/bailingmoe3/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::bailingmoe3 {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("bailingmoe3 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = 0.f;
    if (warp == 0) {
        total = lane < nw ? smem[lane] : 0.f;
        total = warp_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void neox_rope_pair(float x0, float x1, int pair, int pos, float theta, float& y0, float& y1,
                                               int rope_dim) {
    const float inv = powf(theta, -2.0f * (float) pair / (float) rope_dim);
    const float ang = (float) pos * inv;
    float s, c;
    __sincosf(ang, &s, &c);
    y0 = x0 * c - x1 * s;
    y1 = x0 * s + x1 * c;
}

// Split q_all [rows, n_heads, qk_nope + qk_rope] -> q_nope [n_heads, rows, qk_nope] (head-major for per-head wk_b)
// and q_pe [rows, n_heads, qk_rope] with NeoX RoPE applied.
__global__ void __launch_bounds__(256)
mla_q_split_rope_kernel(const float* __restrict__ q_all, int pos0, int rows, int n_heads, int qk_nope, int qk_rope,
                        float rope_theta, float* __restrict__ q_nope, float* __restrict__ q_pe) {
    const int qk_head = qk_nope + qk_rope;
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const float* src = q_all + ((size_t) r * n_heads + h) * qk_head;
    float* dst_n = q_nope + ((size_t) h * rows + r) * qk_nope;
    float* dst_p = q_pe + ((size_t) r * n_heads + h) * qk_rope;
    for (int i = threadIdx.x; i < qk_nope; i += blockDim.x) dst_n[i] = src[i];
    const int half = qk_rope >> 1;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float y0, y1;
        neox_rope_pair(src[qk_nope + i], src[qk_nope + half + i], i, pos0 + r, rope_theta, y0, y1, qk_rope);
        dst_p[i] = y0;
        dst_p[half + i] = y1;
    }
}

// Norm kv [rows, kv_lora] with kv_norm_w, apply NeoX RoPE to k_pe [rows, qk_rope], and write [kv | k_pe] into cache.
template <bool FP8>
__global__ void __launch_bounds__(256)
mla_kv_norm_rope_cache_kernel(const float* __restrict__ kv_all, const float* __restrict__ kv_norm_w, int pos0,
                              int kv_lora, int qk_rope, float rope_theta, float eps, void* __restrict__ kv_cache) {
    __shared__ float s_red[8];
    const int r = blockIdx.x;
    const int stride = kv_lora + qk_rope;
    const float* src = kv_all + (size_t) r * stride;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) {
        const float v = src[i];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, s_red) / (float) kv_lora + eps);
    const size_t dst_off = (size_t) (pos0 + r) * stride;
    if constexpr (FP8) {
        auto* dst = reinterpret_cast<__nv_fp8_storage_t*>(kv_cache) + dst_off;
        for (int i = threadIdx.x; i < kv_lora; i += blockDim.x)
            dst[i] = __nv_cvt_float_to_fp8(src[i] * inv * kv_norm_w[i], __NV_SATFINITE, __NV_E4M3);
        const int half = qk_rope >> 1;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float y0, y1;
            neox_rope_pair(src[kv_lora + i], src[kv_lora + half + i], i, pos0 + r, rope_theta, y0, y1, qk_rope);
            dst[kv_lora + i] = __nv_cvt_float_to_fp8(y0, __NV_SATFINITE, __NV_E4M3);
            dst[kv_lora + half + i] = __nv_cvt_float_to_fp8(y1, __NV_SATFINITE, __NV_E4M3);
        }
    } else {
        auto* dst = reinterpret_cast<__half*>(kv_cache) + dst_off;
        for (int i = threadIdx.x; i < kv_lora; i += blockDim.x)
            dst[i] = __float2half_rn(src[i] * inv * kv_norm_w[i]);
        const int half = qk_rope >> 1;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float y0, y1;
            neox_rope_pair(src[kv_lora + i], src[kv_lora + half + i], i, pos0 + r, rope_theta, y0, y1, qk_rope);
            dst[kv_lora + i] = __float2half_rn(y0);
            dst[kv_lora + half + i] = __float2half_rn(y1);
        }
    }
}

__global__ void __launch_bounds__(256)
mla_assemble_q_kernel(const float* __restrict__ q_nope_abs, const float* __restrict__ q_pe, float* __restrict__ q_full,
                      int rows, int n_heads, int kv_lora, int qk_rope) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int full = kv_lora + qk_rope;
    const float* src_n = q_nope_abs + ((size_t) h * rows + r) * kv_lora;
    const float* src_p = q_pe + ((size_t) r * n_heads + h) * qk_rope;
    float* dst = q_full + ((size_t) r * n_heads + h) * full;
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) dst[i] = src_n[i];
    for (int i = threadIdx.x; i < qk_rope; i += blockDim.x) dst[kv_lora + i] = src_p[i];
}

__device__ __forceinline__ float load_cache_f32(const void* cache, size_t idx, bool fp8) {
    if (fp8) {
        const auto v = reinterpret_cast<const __nv_fp8_storage_t*>(cache)[idx];
        return __half2float(__half(__nv_cvt_fp8_to_halfraw(v, __NV_E4M3)));
    }
    return __half2float(reinterpret_cast<const __half*>(cache)[idx]);
}

// Causal absorbed MLA attention: 1 block per (row, head), blockDim.x = 256.
// Online softmax over t in [0..pos0+r], accumulating ctx [kv_lora = 512] (2 elements per thread).
template <bool FP8>
__global__ void __launch_bounds__(256)
mla_attend_kernel(const float* __restrict__ q_full, const void* __restrict__ kv_cache, int pos0, int n_heads,
                  int kv_lora, int qk_rope, float scale, float* __restrict__ ctx_out) {
    __shared__ float s_q[640];
    __shared__ float s_red[8];
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int full = kv_lora + qk_rope;
    const int keys = pos0 + r + 1;

    const float* qr = q_full + ((size_t) r * n_heads + h) * full;
    for (int i = tid; i < full; i += blockDim.x) s_q[i] = qr[i];
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f;
    float m = -1e30f, l = 0.0f;

    for (int t = 0; t < keys; ++t) {
        const size_t base = (size_t) t * full;
        float dot = 0.0f;
        for (int i = tid; i < full; i += blockDim.x) {
            const float kv = load_cache_f32(kv_cache, base + i, FP8);
            dot = fmaf(s_q[i], kv, dot);
        }
        const float score = block_sum(dot, s_red) * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p = expf(score - m_new);
        m = m_new;
        l = l * alpha + p;
        acc0 = acc0 * alpha + p * load_cache_f32(kv_cache, base + tid, FP8);
        acc1 = acc1 * alpha + p * load_cache_f32(kv_cache, base + 256 + tid, FP8);
    }

    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    // Write head-major [n_heads, rows, kv_lora] so wv_b GEMV/GEMM per head is contiguous!
    float* dst = ctx_out + ((size_t) h * gridDim.x + r) * kv_lora;
    dst[tid] = acc0 * inv_l;
    dst[256 + tid] = acc1 * inv_l;
}

__global__ void __launch_bounds__(256)
mla_transpose_out_kernel(const float* __restrict__ src, float* __restrict__ dst, int rows, int n_heads, int v_dim) {
    const int64_t total = (int64_t) rows * n_heads * v_dim;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int r = (int) (idx / (n_heads * v_dim));
        const int rem = (int) (idx % (n_heads * v_dim));
        const int h = rem / v_dim;
        const int d = rem % v_dim;
        dst[idx] = src[((size_t) h * rows + r) * v_dim + d];
    }
}

}  // namespace

void mla_split_rope_cache_f32(const float* q_all, const float* kv_all, const float* kv_norm_w, int pos0, int rows,
                              int n_heads, int qk_nope, int qk_rope, int kv_lora, float rope_theta, float eps,
                              float* q_nope, float* q_pe, void* kv_cache, int64_t cap, bool fp8, void* stream) {
    if (rows <= 0) return;
    if ((int64_t) pos0 + rows > cap) throw std::runtime_error("bailingmoe3: MLA cache overflow");
    mla_q_split_rope_kernel<<<dim3((unsigned) rows, (unsigned) n_heads), 256, 0, (cudaStream_t) stream>>>(
        q_all, pos0, rows, n_heads, qk_nope, qk_rope, rope_theta, q_nope, q_pe);
    if (fp8) {
        mla_kv_norm_rope_cache_kernel<true><<<rows, 256, 0, (cudaStream_t) stream>>>(
            kv_all, kv_norm_w, pos0, kv_lora, qk_rope, rope_theta, eps, kv_cache);
    } else {
        mla_kv_norm_rope_cache_kernel<false><<<rows, 256, 0, (cudaStream_t) stream>>>(
            kv_all, kv_norm_w, pos0, kv_lora, qk_rope, rope_theta, eps, kv_cache);
    }
    check("mla_split_rope_cache_f32");
}

void mla_assemble_q_f32(const float* q_nope_abs, const float* q_pe, float* q_full, int rows, int n_heads, int kv_lora,
                        int qk_rope, void* stream) {
    if (rows <= 0) return;
    mla_assemble_q_kernel<<<dim3((unsigned) rows, (unsigned) n_heads), 256, 0, (cudaStream_t) stream>>>(
        q_nope_abs, q_pe, q_full, rows, n_heads, kv_lora, qk_rope);
    check("mla_assemble_q_f32");
}

size_t mla_attend_scratch_bytes(int rows, int n_heads, int kv_lora) {
    (void) rows;
    (void) n_heads;
    (void) kv_lora;
    return 0;
}

void mla_attend_f32(const float* q_full, const void* kv_cache, int pos0, int rows, int n_heads, int kv_lora,
                    int qk_rope, int64_t cap, bool fp8, float scale, float* ctx_out, void* scratch, void* stream) {
    (void) scratch;
    if (rows <= 0) return;
    if ((int64_t) pos0 + rows > cap || kv_lora != 512 || kv_lora + qk_rope > 640)
        throw std::runtime_error("bailingmoe3: mla_attend_f32 geometry out of range");
    const dim3 grid((unsigned) rows, (unsigned) n_heads);
    if (fp8) {
        mla_attend_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(q_full, kv_cache, pos0, n_heads, kv_lora,
                                                                         qk_rope, scale, ctx_out);
    } else {
        mla_attend_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(q_full, kv_cache, pos0, n_heads, kv_lora,
                                                                          qk_rope, scale, ctx_out);
    }
    check("mla_attend_f32");
}

void mla_transpose_out_f32(const float* src_head_major, float* dst_row_major, int rows, int n_heads, int v_dim,
                           void* stream) {
    const int64_t n = (int64_t) rows * n_heads * v_dim;
    if (n <= 0) return;
    const int blocks = (int) std::min<int64_t>(4096, (n + 255) / 256);
    mla_transpose_out_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(src_head_major, dst_row_major, rows, n_heads, v_dim);
    check("mla_transpose_out_f32");
}

}  // namespace basalt::models::bailingmoe3
