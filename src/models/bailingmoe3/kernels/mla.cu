// src/models/bailingmoe3/kernels/mla.cu - Gated MLA kernels: interleaved NORM RoPE, kv_a RMSNorm + KV cache write (FP16/FP8),
// query assembly, single-launch split-K decode attention (mqa_chunk.cuh), and Tensor-Core prefill attention.
#include "basalt/kernels/mqa_chunk.cuh"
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

constexpr int kMaxTotalSplits = 64;
constexpr int kSplitHB = 8;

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

__device__ __forceinline__ void rope_norm_pair(float x0, float x1, int pair, int pos, float theta, float& y0, float& y1,
                                               int rope_dim) {
    const float inv = powf(theta, -2.0f * (float) pair / (float) rope_dim);
    const float ang = (float) pos * inv;
    float s, c;
    __sincosf(ang, &s, &c);
    y0 = x0 * c - x1 * s;
    y1 = x0 * s + x1 * c;
}

__device__ __forceinline__ int mrope_pair_pos(const int32_t* __restrict__ pos_3d, int r, int base_pos, int pair) {
    if (!pos_3d) return base_pos + r;
    if (pair < 24) return pos_3d[(size_t) r * 3 + ((pair & 1) ? 2 : 1)];
    return pos_3d[(size_t) r * 3];
}

// Split q_all [rows, n_heads, qk_nope + qk_rope] -> q_nope [n_heads, rows, qk_nope] (head-major for per-head wk_b)
// and q_pe [rows, n_heads, qk_rope] with NeoX RoPE (or 3D M-RoPE when pos_3d != nullptr) applied.
__global__ void __launch_bounds__(256)
mla_q_split_rope_kernel(const float* __restrict__ q_all, int base_pos, const int32_t* __restrict__ pos_3d, int rows,
                        int n_heads, int qk_nope, int qk_rope, float rope_theta, float* __restrict__ q_nope,
                        float* __restrict__ q_pe) {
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
        const int rp = mrope_pair_pos(pos_3d, r, base_pos, i);
        rope_norm_pair(src[qk_nope + 2 * i], src[qk_nope + 2 * i + 1], i, rp, rope_theta, y0, y1, qk_rope);
        dst_p[2 * i] = y0;
        dst_p[2 * i + 1] = y1;
    }
}

// Norm kv [rows, kv_lora] with kv_norm_w, apply NeoX RoPE (or 3D M-RoPE) to k_pe [rows, qk_rope], and write [kv | k_pe] into cache.
template <bool FP8>
__global__ void __launch_bounds__(256)
mla_kv_norm_rope_cache_kernel(const float* __restrict__ kv_all, const float* __restrict__ kv_norm_w, int pos0,
                              int base_pos, const int32_t* __restrict__ pos_3d, int kv_lora, int qk_rope,
                              float rope_theta, float eps, void* __restrict__ kv_cache) {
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
            const int rp = mrope_pair_pos(pos_3d, r, base_pos, i);
            rope_norm_pair(src[kv_lora + 2 * i], src[kv_lora + 2 * i + 1], i, rp, rope_theta, y0, y1, qk_rope);
            dst[kv_lora + 2 * i] = __nv_cvt_float_to_fp8(y0, __NV_SATFINITE, __NV_E4M3);
            dst[kv_lora + 2 * i + 1] = __nv_cvt_float_to_fp8(y1, __NV_SATFINITE, __NV_E4M3);
        }
    } else {
        auto* dst = reinterpret_cast<__half*>(kv_cache) + dst_off;
        for (int i = threadIdx.x; i < kv_lora; i += blockDim.x)
            dst[i] = __float2half_rn(src[i] * inv * kv_norm_w[i]);
        const int half = qk_rope >> 1;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float y0, y1;
            const int rp = mrope_pair_pos(pos_3d, r, base_pos, i);
            rope_norm_pair(src[kv_lora + 2 * i], src[kv_lora + 2 * i + 1], i, rp, rope_theta, y0, y1, qk_rope);
            dst[kv_lora + 2 * i] = __float2half_rn(y0);
            dst[kv_lora + 2 * i + 1] = __float2half_rn(y1);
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

// ---- mqa_chunk.cuh row adapters for contiguous [512 + 64] FP8 / FP16 KV cache ---------------------------------------------

struct RowFp8 {
    static constexpr size_t kRowBytes = 576;
    using Raw4 = uint32_t;
    using Raw2 = uint16_t;
    using RawR = uint16_t;
    using Scales = basalt::kernels::mqa::NoScales;

    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ Raw4 load4(const uint8_t* row, int i) {
        return *reinterpret_cast<const uint32_t*>(row + 4 * i);
    }
    static __device__ __forceinline__ void cvt4(Raw4 raw, Scales, int, float (&k)[4]) {
        const __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(raw & 0xffffu), __NV_E4M3));
        const __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(raw >> 16), __NV_E4M3));
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        k[0] = f0.x; k[1] = f0.y; k[2] = f1.x; k[3] = f1.y;
    }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* row, int i) {
        return *reinterpret_cast<const uint16_t*>(row + 2 * i);
    }
    static __device__ __forceinline__ void cvt2(Raw2 raw, float* v) {
        const __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) raw, __NV_E4M3));
        const float2 f = __half22float2(h);
        v[0] = f.x; v[1] = f.y;
    }
    static __device__ __forceinline__ RawR loadr(const uint8_t* row, int i) {
        return *reinterpret_cast<const uint16_t*>(row + 512 + 2 * i);
    }
    static __device__ __forceinline__ void cvtr(RawR raw, float* k) { cvt2(raw, k); }
};

struct RowF16 {
    static constexpr size_t kRowBytes = 576 * 2;
    using Raw4 = uint2;
    using Raw2 = uint32_t;
    using RawR = uint32_t;
    using Scales = basalt::kernels::mqa::NoScales;

    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ Raw4 load4(const uint8_t* row, int i) {
        return *reinterpret_cast<const uint2*>(row + 8 * i);
    }
    static __device__ __forceinline__ void cvt4(Raw4 raw, Scales, int, float (&k)[4]) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        k[0] = f0.x; k[1] = f0.y; k[2] = f1.x; k[3] = f1.y;
    }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* row, int i) {
        return *reinterpret_cast<const uint32_t*>(row + 4 * i);
    }
    static __device__ __forceinline__ void cvt2(Raw2 raw, float* v) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&raw));
        v[0] = f.x; v[1] = f.y;
    }
    static __device__ __forceinline__ RawR loadr(const uint8_t* row, int i) {
        return *reinterpret_cast<const uint32_t*>(row + 1024 + 4 * i);
    }
    static __device__ __forceinline__ void cvtr(RawR raw, float* k) { cvt2(raw, k); }
};

// Scratch layout for split-K decode:
//   op       : max_rows * n_heads * max_splits * 512 floats
//   ml       : max_rows * n_heads * max_splits * 2 floats
//   counters : max_rows * (n_heads / kSplitHB) int32 (initialized to 0)
//   sinks    : n_heads floats (initialized to -INFINITY)
constexpr size_t align256(size_t x) { return (x + 255) & ~(size_t) 255; }

struct SplitScratch {
    float* op;
    float* ml;
    int* counters;
    float* sinks;
    int max_splits;
};

SplitScratch unpack_scratch(void* scratch, int max_rows, int n_heads) {
    const size_t op_bytes = align256((size_t) kMaxTotalSplits * n_heads * 512 * sizeof(float));
    const size_t ml_bytes = align256((size_t) kMaxTotalSplits * n_heads * 2 * sizeof(float));
    const size_t cnt_bytes = align256((size_t) max_rows * (n_heads / kSplitHB) * sizeof(int));
    auto* base = static_cast<uint8_t*>(scratch);
    return {
        reinterpret_cast<float*>(base),
        reinterpret_cast<float*>(base + op_bytes),
        reinterpret_cast<int*>(base + op_bytes + ml_bytes),
        reinterpret_cast<float*>(base + op_bytes + ml_bytes + cnt_bytes),
        kMaxTotalSplits,
    };
}

__global__ void init_sinks_kernel(float* sinks, int n_heads) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_heads) sinks[i] = -INFINITY;
}

// Single-launch self-merging split-K decode attention, writing head-major ctx_out [n_heads, rows, 512].
template <class R, int HB>
__global__ void __launch_bounds__(basalt::kernels::mqa::kThreads)
mla_attend_split_kernel(const float* __restrict__ q_full, const uint8_t* __restrict__ kv_cache, int pos0, int rows,
                        int n_heads, float scale, int n_splits, int max_splits, float* __restrict__ ml,
                        float* __restrict__ op, int* __restrict__ counters, const float* __restrict__ sinks,
                        float* __restrict__ ctx_out) {
    namespace mqa = basalt::kernels::mqa;
    constexpr int W = mqa::kLatent + 64;
    __shared__ float4 qs[HB * W / 4];
    static_assert(mqa::merge_scratch_floats(HB, kMaxTotalSplits) <= HB * W, "merge scratch fits qs");
    __shared__ __align__(16) float sc[HB][mqa::kChunk];
    __shared__ int rowid[mqa::kChunk];
    __shared__ int last;

    const int s = blockIdx.x, g = blockIdx.y, t = blockIdx.z, tid = threadIdx.x;
    const int keys = pos0 + t + 1;
    const int n_ch = max(1, (keys + mqa::kChunk - 1) / mqa::kChunk);
    if (s >= n_splits) return;
    const int active_splits = min(n_splits, n_ch);
    if (s >= active_splits) return;

    const int head0 = g * HB;
    constexpr int kQ4 = HB * W / 4, kQ = (kQ4 + mqa::kThreads - 1) / mqa::kThreads;
    float4 qv[kQ];
    const float4* qg = reinterpret_cast<const float4*>(q_full + ((size_t) t * n_heads + head0) * W);
#pragma unroll
    for (int k = 0; k < kQ; ++k)
        if (tid + k * mqa::kThreads < kQ4) qv[k] = qg[tid + k * mqa::kThreads];
#pragma unroll
    for (int k = 0; k < kQ; ++k)
        if (tid + k * mqa::kThreads < kQ4) qs[tid + k * mqa::kThreads] = qv[k];
    __syncthreads();

    const size_t base = ((size_t) t * n_heads + head0) * max_splits;
    float M[HB], L[HB];
    float2 A[HB];
#pragma unroll
    for (int h = 0; h < HB; ++h) {
        M[h] = -INFINITY;
        L[h] = 0.0f;
        A[h] = make_float2(0.0f, 0.0f);
    }

    const int iters = (n_ch - s + active_splits - 1) / active_splits;
    for (int c = s; c < n_ch; c += active_splits) {
        if (tid < mqa::kChunk) {
            const int j = c * mqa::kChunk + tid;
            rowid[tid] = (j < keys) ? j : -1;
        }
        __syncthreads();
        mqa::chunk<R, R, HB, 64>(true, kv_cache, scale, qs, sc, rowid, ml + (base + s) * 2, (size_t) max_splits * 2,
                                 op + (base + s) * mqa::kLatent, (size_t) max_splits * mqa::kLatent);
        if (iters > 1) {
#pragma unroll
            for (int h = 0; h < HB; ++h) {
                const float mc = ml[(base + (size_t) h * max_splits + s) * 2];
                const float lc = ml[(base + (size_t) h * max_splits + s) * 2 + 1];
                const float2 vc = reinterpret_cast<const float2*>(
                    op + (base + (size_t) h * max_splits + s) * mqa::kLatent)[tid];
                if (mc != -INFINITY) {
                    const float mn = fmaxf(M[h], mc);
                    const float a_prev = (M[h] == -INFINITY) ? 0.0f : expf(M[h] - mn);
                    const float a_cur = expf(mc - mn);
                    M[h] = mn;
                    L[h] = L[h] * a_prev + lc * a_cur;
                    A[h].x = A[h].x * a_prev + vc.x * a_cur;
                    A[h].y = A[h].y * a_prev + vc.y * a_cur;
                }
            }
            __syncthreads();
        }
    }

    if (iters > 1) {
#pragma unroll
        for (int h = 0; h < HB; ++h) {
            ml[(base + (size_t) h * max_splits + s) * 2] = M[h];
            ml[(base + (size_t) h * max_splits + s) * 2 + 1] = L[h];
            reinterpret_cast<float2*>(op + (base + (size_t) h * max_splits + s) * mqa::kLatent)[tid] = A[h];
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        int* cnt = counters + (size_t) t * (n_heads / HB) + g;
        last = atomicAdd(cnt, 1) == active_splits - 1;
        if (last) *cnt = 0;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();

    float2 o[HB];
    mqa::merge<HB, true>(op + base * mqa::kLatent, (size_t) max_splits * mqa::kLatent, ml + base * 2,
                         (size_t) max_splits * 2, active_splits, sinks + head0, reinterpret_cast<float*>(qs), o);
#pragma unroll
    for (int h = 0; h < HB; ++h)
        reinterpret_cast<float2*>(ctx_out + ((size_t) (head0 + h) * rows + t) * mqa::kLatent)[tid] = o[h];
}

// ---- Tensor-Core absorbed MLA prefill (mma.m16n8k16, sm_89 native) --------------------------------------------------------

constexpr int kMmaCells = 32, kLd = 584, kPLd = 40;

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t) __cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t) __cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void mma16816h(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 fetch8(const uint16_t* cache, size_t cell, int ch) {
    return *reinterpret_cast<const uint4*>(cache + cell * 576 + ch * 8);
}
__device__ __forceinline__ uint4 fetch8(const uint8_t* cache, size_t cell, int ch) {
    const uint2 u = *reinterpret_cast<const uint2*>(cache + cell * 576 + ch * 8);
    return make_uint4(u.x, u.y, 0, 0);
}
__device__ __forceinline__ uint4 half8(const uint16_t*, uint4 v, int) { return v; }
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t codes) {
    const __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) codes, __NV_E4M3));
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint4 half8(const uint8_t*, uint4 v, int) {
    return make_uint4(e4m3x2_to_h2(v.x & 0xffffu), e4m3x2_to_h2(v.x >> 16),
                      e4m3x2_to_h2(v.y & 0xffffu), e4m3x2_to_h2(v.y >> 16));
}

template <int G>
constexpr size_t mma_smem() {
    return (size_t) (16 * G * kLd + kMmaCells * kLd + 16 * G * kPLd) * 2 +
           (2 * 16 * G * 32 + 2 * 16 * G) * sizeof(float);
}

template <typename C, int G>
__global__ void __launch_bounds__(256)
mla_attend_mma_kernel(const float* __restrict__ q_full, const C* __restrict__ kv_cache, int pos0, int rows,
                      int n_heads, float scale, float* __restrict__ ctx_out) {
    extern __shared__ __align__(16) unsigned char smraw[];
    constexpr int W = 576, M = 16 * G;
    uint16_t* qh = reinterpret_cast<uint16_t*>(smraw);
    uint16_t* ks = qh + M * kLd;
    uint16_t* ph = ks + kMmaCells * kLd;
    float* sp = reinterpret_cast<float*>(ph + M * kPLd);
    float* alpha_s = sp + 2 * M * 32;
    float* l_s = alpha_s + M;

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int t = blockIdx.y, h0 = blockIdx.x * M;
    const int n = pos0 + t + 1;

    for (int i = tid; i < M * W; i += 256) {
        const int h = i / W, e = i - h * W;
        qh[h * kLd + e] = __half_as_ushort(__float2half_rn(q_full[((size_t) t * n_heads + h0 + h) * W + e] * scale));
    }

    float m[2 * G], l[2 * G];
#pragma unroll
    for (int hh = 0; hh < 2 * G; ++hh) {
        m[hh] = -1e30f;
        l[hh] = 0.0f;
    }
    if (tid < M) l_s[tid] = 0.0f;

    float acc[8 * G][4];
#pragma unroll
    for (int j = 0; j < 8 * G; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    const int id = lane >> 3, r8 = lane & 7, rg = w % G, dq = w / G;
    const int kh = (w / G) & 1, cp = w / (2 * G);

    constexpr int kPer = kMmaCells * (W / 8) / 256;
    uint4 pre[kPer];
    auto fetch = [&](int j0) {
        const int tn = min(kMmaCells, n - j0);
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i = tid + k * 256, c = i / (W / 8), ch = i - c * (W / 8);
            pre[k] = make_uint4(0, 0, 0, 0);
            if (c < tn) pre[k] = fetch8(kv_cache, (size_t) (j0 + c), ch);
        }
    };
    fetch(0);

    for (int j0 = 0; j0 < n; j0 += kMmaCells) {
        const int tn = min(kMmaCells, n - j0);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i = tid + k * 256, c = i / (W / 8), ch = i - c * (W / 8);
            *reinterpret_cast<uint4*>(ks + c * kLd + ch * 8) = half8(kv_cache, pre[k], ch);
        }
        __syncthreads();
        if (j0 + kMmaCells < n) fetch(j0 + kMmaCells);

        {
            float c[G][4];
#pragma unroll
            for (int nt = 0; nt < G; ++nt) c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0.0f;
            for (int kk = 0; kk < 9; ++kk) {
                const int kb = (kh * 18 + kk * 2) * 16;
                uint32_t b[G][4];
#pragma unroll
                for (int nt = 0; nt < G; ++nt) ldsm4(b[nt], ks + ((cp * G + nt) * 8 + r8) * kLd + kb + id * 8);
#pragma unroll
                for (int s2 = 0; s2 < 2; ++s2) {
                    const int kd = kb + s2 * 16;
                    uint32_t ah[4];
                    ldsm4(ah, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kd + (id >> 1) * 8);
#pragma unroll
                    for (int nt = 0; nt < G; ++nt) mma16816h(c[nt], ah, b[nt][2 * s2], b[nt][2 * s2 + 1]);
                }
            }
            const int row = rg * 16 + (lane >> 2);
#pragma unroll
            for (int nt = 0; nt < G; ++nt) {
                const int col = (cp * G + nt) * 8 + (lane & 3) * 2;
                sp[(kh * M + row) * 32 + col] = c[nt][0];
                sp[(kh * M + row) * 32 + col + 1] = c[nt][1];
                sp[(kh * M + row + 8) * 32 + col] = c[nt][2];
                sp[(kh * M + row + 8) * 32 + col + 1] = c[nt][3];
            }
        }
        __syncthreads();

#pragma unroll
        for (int hh = 0; hh < 2 * G; ++hh) {
            const int h = w * 2 * G + hh;
            const bool valid = lane < tn;
            const float sc = valid ? sp[h * 32 + lane] + sp[(M + h) * 32 + lane] : -1e30f;
            float mx = sc;
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float nm = fmaxf(m[hh], mx);
            const float alpha = (m[hh] <= -1e29f) ? 0.0f : expf(m[hh] - nm);
            const float p = valid ? expf(sc - nm) : 0.0f;
            float sum = p;
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            l[hh] = l[hh] * alpha + sum;
            m[hh] = nm;
            ph[h * kPLd + lane] = __half_as_ushort(__float2half_rn(p));
            if (lane == 0) {
                alpha_s[h] = alpha;
                l_s[h] = l[hh];
            }
        }
        __syncthreads();

        {
            const float a0 = alpha_s[rg * 16 + (lane >> 2)], a1 = alpha_s[rg * 16 + (lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8 * G; ++j) {
                acc[j][0] *= a0; acc[j][1] *= a0;
                acc[j][2] *= a1; acc[j][3] *= a1;
            }
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                uint32_t ah[4];
                ldsm4(ah, ph + (rg * 16 + (id & 1) * 8 + r8) * kPLd + s2 * 16 + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4 * G; ++jj) {
                    uint32_t b[4];
                    ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kLd + dq * 64 * G + jj * 16 + (id >> 1) * 8);
                    mma16816h(acc[2 * jj], ah, b[0], b[1]);
                    mma16816h(acc[2 * jj + 1], ah, b[2], b[3]);
                }
            }
        }
    }

    __syncthreads();
    const int row = rg * 16 + (lane >> 2);
    const float i0 = l_s[row] > 0.0f ? (1.0f / l_s[row]) : 0.0f;
    const float i1 = l_s[row + 8] > 0.0f ? (1.0f / l_s[row + 8]) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8 * G; ++j) {
        const int d = dq * 64 * G + j * 8 + (lane & 3) * 2;
        float* o0 = ctx_out + ((size_t) (h0 + row) * rows + t) * 512 + d;
        float* o1 = ctx_out + ((size_t) (h0 + row + 8) * rows + t) * 512 + d;
        o0[0] = acc[j][0] * i0; o0[1] = acc[j][1] * i0;
        o1[0] = acc[j][2] * i1; o1[1] = acc[j][3] * i1;
    }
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

__global__ void head_major_ids_kernel(int32_t* ids, int32_t* bounds, int heads, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < heads * rows) ids[i] = i;
    if (i <= heads) bounds[i] = i * rows;
}

}  // namespace

void mla_split_rope_cache_f32(const float* q_all, const float* kv_all, const float* kv_norm_w, int pos0, int rows,
                              int n_heads, int qk_nope, int qk_rope, int kv_lora, float rope_theta, float eps,
                              float* q_nope, float* q_pe, void* kv_cache, int64_t cap, bool fp8, void* stream,
                              const int32_t* pos_3d, int rope_pos0) {
    if (rows <= 0) return;
    if ((int64_t) pos0 + rows > cap) throw std::runtime_error("bailingmoe3: MLA cache overflow");
    const int base_pos = rope_pos0 >= 0 ? rope_pos0 : pos0;
    if (q_all && q_nope && q_pe) {
        mla_q_split_rope_kernel<<<dim3((unsigned) rows, (unsigned) n_heads), 256, 0, (cudaStream_t) stream>>>(
            q_all, base_pos, pos_3d, rows, n_heads, qk_nope, qk_rope, rope_theta, q_nope, q_pe);
    }
    if (fp8) {
        mla_kv_norm_rope_cache_kernel<true><<<rows, 256, 0, (cudaStream_t) stream>>>(
            kv_all, kv_norm_w, pos0, base_pos, pos_3d, kv_lora, qk_rope, rope_theta, eps, kv_cache);
    } else {
        mla_kv_norm_rope_cache_kernel<false><<<rows, 256, 0, (cudaStream_t) stream>>>(
            kv_all, kv_norm_w, pos0, base_pos, pos_3d, kv_lora, qk_rope, rope_theta, eps, kv_cache);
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

size_t mla_attend_scratch_bytes(int max_rows, int n_heads, int kv_lora) {
    (void) kv_lora;
    const size_t op_bytes = align256((size_t) kMaxTotalSplits * n_heads * 512 * sizeof(float));
    const size_t ml_bytes = align256((size_t) kMaxTotalSplits * n_heads * 2 * sizeof(float));
    const size_t cnt_bytes = align256((size_t) max_rows * (n_heads / kSplitHB) * sizeof(int));
    const size_t sink_bytes = align256((size_t) n_heads * sizeof(float));
    return op_bytes + ml_bytes + cnt_bytes + sink_bytes;
}

void mla_attend_init_scratch(void* scratch, int max_rows, int n_heads, void* stream) {
    if (!scratch) return;
    SplitScratch sc = unpack_scratch(scratch, max_rows, n_heads);
    const size_t cnt_bytes = (size_t) max_rows * (n_heads / kSplitHB) * sizeof(int);
    cudaMemsetAsync(sc.counters, 0, cnt_bytes, (cudaStream_t) stream);
    init_sinks_kernel<<<(n_heads + 63) / 64, 64, 0, (cudaStream_t) stream>>>(sc.sinks, n_heads);
    check("mla_attend_init_scratch");
}

void mla_attend_f32(const float* q_full, const void* kv_cache, int pos0, int rows, int n_heads, int kv_lora,
                    int qk_rope, int64_t cap, bool fp8, float scale, float* ctx_out, void* scratch, void* stream) {
    if (rows <= 0) return;
    if ((int64_t) pos0 + rows > cap || kv_lora != 512 || qk_rope != 64 || (n_heads % 16) != 0)
        throw std::runtime_error("bailingmoe3: mla_attend_f32 geometry out of range");

    if (rows <= 8 && scratch != nullptr) {
        const int max_keys = pos0 + rows;
        const int n_ch = std::max(1, (max_keys + basalt::kernels::mqa::kChunk - 1) / basalt::kernels::mqa::kChunk);
        const int max_splits = std::max(1, kMaxTotalSplits / rows);
        const int n_splits = std::min(max_splits, n_ch);
        SplitScratch sc = unpack_scratch(scratch, std::max(rows, 8), n_heads);
        const dim3 grid((unsigned) n_splits, (unsigned) (n_heads / kSplitHB), (unsigned) rows);
        if (fp8) {
            mla_attend_split_kernel<RowFp8, kSplitHB><<<grid, basalt::kernels::mqa::kThreads, 0, (cudaStream_t) stream>>>(
                q_full, static_cast<const uint8_t*>(kv_cache), pos0, rows, n_heads, scale, n_splits, max_splits,
                sc.ml, sc.op, sc.counters, sc.sinks, ctx_out);
        } else {
            mla_attend_split_kernel<RowF16, kSplitHB><<<grid, basalt::kernels::mqa::kThreads, 0, (cudaStream_t) stream>>>(
                q_full, static_cast<const uint8_t*>(kv_cache), pos0, rows, n_heads, scale, n_splits, max_splits,
                sc.ml, sc.op, sc.counters, sc.sinks, ctx_out);
        }
        check("mla_attend_split");
        return;
    }

    constexpr size_t smem = mma_smem<1>();
    static bool attr_set_fp8 = false, attr_set_f16 = false;
    const dim3 grid((unsigned) (n_heads / 16), (unsigned) rows);
    if (fp8) {
        if (!attr_set_fp8) {
            cudaFuncSetAttribute(mla_attend_mma_kernel<uint8_t, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
            attr_set_fp8 = true;
        }
        mla_attend_mma_kernel<uint8_t, 1><<<grid, 256, smem, (cudaStream_t) stream>>>(
            q_full, static_cast<const uint8_t*>(kv_cache), pos0, rows, n_heads, scale, ctx_out);
    } else {
        if (!attr_set_f16) {
            cudaFuncSetAttribute(mla_attend_mma_kernel<uint16_t, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
            attr_set_f16 = true;
        }
        mla_attend_mma_kernel<uint16_t, 1><<<grid, 256, smem, (cudaStream_t) stream>>>(
            q_full, static_cast<const uint16_t*>(kv_cache), pos0, rows, n_heads, scale, ctx_out);
    }
    check("mla_attend_mma");
}

void mla_transpose_out_f32(const float* src_head_major, float* dst_row_major, int rows, int n_heads, int v_dim,
                           void* stream) {
    const int64_t n = (int64_t) rows * n_heads * v_dim;
    if (n <= 0) return;
    const int blocks = (int) std::min<int64_t>(4096, (n + 255) / 256);
    mla_transpose_out_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(src_head_major, dst_row_major, rows, n_heads, v_dim);
    check("mla_transpose_out_f32");
}

void mla_head_major_ids(int32_t* ids, int32_t* bounds, int heads, int rows, void* stream) {
    const int n = std::max(heads * rows, heads + 1);
    head_major_ids_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(ids, bounds, heads, rows);
    check("mla_head_major_ids");
}

}  // namespace basalt::models::bailingmoe3
