// src/models/bailingmoe3/kernels/zha_mla.cu - Dynamic MLA-ZHA kernels for bailingmoe3:
// tied-K/V FP8 host leaves + VRAM ring writer, chunk summary builder, histogram selector,
// clock-cache pool manager, mqa_chunk decode, and sm_89 Tensor-Core prefill.
#include "basalt/kernels/mqa_chunk.cuh"
#include "basalt/models/bailingmoe3/zha_mla.hpp"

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
    if (e != cudaSuccess) throw std::runtime_error(std::string("bailingmoe3 zha_mla ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ int64_t i64_max(int64_t a, int64_t b) { return a > b ? a : b; }
__device__ __forceinline__ int64_t i64_min(int64_t a, int64_t b) { return a < b ? a : b; }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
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

__device__ __forceinline__ float block_max(float v, float* smem) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    v = warp_max(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float best = -INFINITY;
    if (warp == 0) {
        best = lane < nw ? smem[lane] : -INFINITY;
        best = warp_max(best);
        if (lane == 0) smem[0] = best;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_min(float v, float* smem) {
    return -block_max(-v, smem);
}

__device__ __forceinline__ void rope_norm_pair(float x0, float x1, int pair, int64_t pos, float theta,
                                               float& y0, float& y1, int rope_dim) {
    const float inv = powf(theta, -2.0f * (float) pair / (float) rope_dim);
    const float ang = (float) pos * inv;
    float s, c;
    __sincosf(ang, &s, &c);
    y0 = x0 * c - x1 * s;
    y1 = x0 * s + x1 * c;
}

__device__ __forceinline__ float fp8_to_f32(__nv_fp8_storage_t v) {
    const __half h = __half(__nv_cvt_fp8_to_halfraw(v, __NV_E4M3));
    return __half2float(h);
}

__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t codes) {
    const __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) codes, __NV_E4M3));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ int64_t zha_mrope_pair_pos(const int32_t* __restrict__ pos_3d, int r, int64_t base_pos,
                                                     int pair) {
    if (!pos_3d) return base_pos + r;
    if (pair < 24) return pos_3d[(size_t) r * 3 + ((pair & 1) ? 2 : 1)];
    return pos_3d[(size_t) r * 3];
}

// ---- 1. Split Q + Norm/RoPE KV -> Host FP8 Leaves + VRAM FP8 Ring -------------------------------------------------------

__global__ void __launch_bounds__(256)
mla_q_split_rope_zha_kernel(const float* __restrict__ q_all, int64_t base_pos, const int32_t* __restrict__ pos_3d,
                            int rows, int n_heads, int qk_nope, int qk_rope, float rope_theta,
                            float* __restrict__ q_nope, float* __restrict__ q_pe) {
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
        const int64_t rp = zha_mrope_pair_pos(pos_3d, r, base_pos, i);
        rope_norm_pair(src[qk_nope + 2 * i], src[qk_nope + 2 * i + 1], i, rp, rope_theta, y0, y1, qk_rope);
        dst_p[2 * i] = y0;
        dst_p[2 * i + 1] = y1;
    }
}

__global__ void __launch_bounds__(256)
mla_kv_norm_rope_zha_kernel(const float* __restrict__ kv_all, const float* __restrict__ kv_norm_w,
                            int64_t pos0, int64_t base_pos, const int32_t* __restrict__ pos_3d,
                            int kv_lora, int qk_rope, float rope_theta, float eps,
                            uint8_t* __restrict__ leaves_fp8, uint8_t* __restrict__ ring_fp8, int64_t zring) {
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
    const int64_t pos = pos0 + r;
    auto* dst_l = reinterpret_cast<__nv_fp8_storage_t*>(leaves_fp8 + (size_t) pos * stride);
    auto* dst_r = reinterpret_cast<__nv_fp8_storage_t*>(ring_fp8 + (size_t) (pos % zring) * stride);
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) {
        const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(src[i] * inv * kv_norm_w[i], __NV_SATFINITE, __NV_E4M3);
        dst_l[i] = c;
        dst_r[i] = c;
    }
    const int half = qk_rope >> 1;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float y0, y1;
        const int64_t rp = zha_mrope_pair_pos(pos_3d, r, base_pos, i);
        rope_norm_pair(src[kv_lora + 2 * i], src[kv_lora + 2 * i + 1], i, rp, rope_theta, y0, y1, qk_rope);
        const __nv_fp8_storage_t c0 = __nv_cvt_float_to_fp8(y0, __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8_storage_t c1 = __nv_cvt_float_to_fp8(y1, __NV_SATFINITE, __NV_E4M3);
        dst_l[kv_lora + 2 * i] = c0;
        dst_l[kv_lora + 2 * i + 1] = c1;
        dst_r[kv_lora + 2 * i] = c0;
        dst_r[kv_lora + 2 * i + 1] = c1;
    }
}

__global__ void __launch_bounds__(256)
zha_mla_refill_ring_kernel(const uint8_t* __restrict__ leaves_fp8, uint8_t* __restrict__ ring_fp8,
                           int64_t from, int64_t zring) {
    const int64_t pos = from + blockIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>(leaves_fp8 + (size_t) pos * kZhaMlaDim);
    uint4* dst = reinterpret_cast<uint4*>(ring_fp8 + (size_t) (pos % zring) * kZhaMlaDim);
    constexpr int kVec = kZhaMlaDim / 16;  // 36
    for (int i = threadIdx.x; i < kVec; i += blockDim.x) dst[i] = src[i];
}

__global__ void zha_fill_int_kernel(int* __restrict__ p, size_t n, int v) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}

// ---- 2. Chunk Summary Builder (Tied-K/V FP8) ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128)
zha_mla_build_kernel(const float* __restrict__ refs, const uint8_t* __restrict__ src_fp8, int64_t src_ring,
                     int c0, int C, int R, float scale, uint8_t* __restrict__ sum_kv, float* __restrict__ bhat) {
    const int c = c0 + (int) blockIdx.x;
    const int r = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= R) return;

    float qr[16];
    const float* ref_r = refs + (size_t) r * kZhaMlaLatent;
#pragma unroll
    for (int g = 0; g < 16; ++g) qr[g] = ref_r[g * 32 + lane];

    float m = -INFINITY, l = 0.0f;
    float acc_c[16] = {};
    float acc_p[2] = {};

    for (int j = 0; j < C; ++j) {
        const int64_t pos = (int64_t) c * C + j;
        const int64_t slot = src_ring > 0 ? (pos % src_ring) : pos;
        const auto* row = reinterpret_cast<const __nv_fp8_storage_t*>(src_fp8 + (size_t) slot * kZhaMlaDim);

        float kv_c[16];
        float dot = 0.0f;
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            kv_c[g] = fp8_to_f32(row[g * 32 + lane]);
            dot += qr[g] * kv_c[g];
        }
        dot = warp_sum(dot) * scale;

        const float mn = fmaxf(m, dot);
        const float f = expf(m - mn);
        const float e = expf(dot - mn);
        l = l * f + e;
#pragma unroll
        for (int g = 0; g < 16; ++g) acc_c[g] = acc_c[g] * f + e * kv_c[g];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float vp = fp8_to_f32(row[kZhaMlaLatent + p * 32 + lane]);
            acc_p[p] = acc_p[p] * f + e * vp;
        }
        m = mn;
    }

    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    auto* dst = reinterpret_cast<__nv_fp8_storage_t*>(sum_kv + ((size_t) c * R + r) * kZhaMlaDim);
    float ref_dot = 0.0f;
#pragma unroll
    for (int g = 0; g < 16; ++g) {
        const float v = acc_c[g] * inv_l;
        ref_dot += qr[g] * v;
        dst[g * 32 + lane] = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float v = acc_p[p] * inv_l;
        dst[kZhaMlaLatent + p * 32 + lane] = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    }
    ref_dot = warp_sum(ref_dot) * scale;
    if (lane == 0) bhat[(size_t) c * R + r] = m + logf(l) - ref_dot;
}

// ---- 3. Summary Scoring + Pooled Histogram Selection + Clock-Cache Pool ------------------------------------------------

constexpr int kScoreTile = 8;

__global__ void __launch_bounds__(256)
zha_mla_score_kernel(const float* __restrict__ q_full, const uint8_t* __restrict__ sum_kv,
                     const float* __restrict__ bhat, int nf, int R, int n_heads, int max_chunks, float scale,
                     float* __restrict__ score, uint8_t* __restrict__ rstar) {
    const int c0 = 1 + (int) blockIdx.x * kScoreTile;
    const int t = (int) blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nw = blockDim.x >> 5;
    if (c0 > nf) return;

    for (int h = warp; h < n_heads; h += nw) {
        const float* qh = q_full + ((size_t) t * n_heads + h) * kZhaMlaDim;
        float q_c[16], q_p[2];
#pragma unroll
        for (int g = 0; g < 16; ++g) q_c[g] = qh[g * 32 + lane];
#pragma unroll
        for (int p = 0; p < 2; ++p) q_p[p] = qh[kZhaMlaLatent + p * 32 + lane];

        for (int dc = 0; dc < kScoreTile; ++dc) {
            const int c = c0 + dc;
            if (c > nf) break;
            float best_s = -INFINITY;
            int best_r = 0;
            for (int r = 0; r < R; ++r) {
                const auto* sr = reinterpret_cast<const __nv_fp8_storage_t*>(sum_kv + ((size_t) c * R + r) * kZhaMlaDim);
                float dot = 0.0f;
#pragma unroll
                for (int g = 0; g < 16; ++g) dot += q_c[g] * fp8_to_f32(sr[g * 32 + lane]);
#pragma unroll
                for (int p = 0; p < 2; ++p) dot += q_p[p] * fp8_to_f32(sr[kZhaMlaLatent + p * 32 + lane]);
                const float s = warp_sum(dot) * scale + bhat[(size_t) c * R + r];
                if (s > best_s) {
                    best_s = s;
                    best_r = r;
                }
            }
            if (lane == 0) {
                const size_t idx = ((size_t) t * n_heads + h) * max_chunks + c;
                score[idx] = best_s;
                rstar[idx] = (uint8_t) best_r;
            }
        }
    }
}

__device__ __forceinline__ void
select_from_pk_body(float* __restrict__ pk, int max_chunks, int nf, float budget, int min_chunks, int max_sel,
                    int pool_p, const int* __restrict__ pmap, float stick,
                    uint8_t* __restrict__ sel, int* __restrict__ sel_list, int* __restrict__ sel_count) {
    __shared__ float red[32];
    __shared__ int hist[1024], sums[32];
    __shared__ int found, above_s;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nt = blockDim.x;

    float mn = INFINITY, mx = -INFINITY;
    for (int i = tid; i < nf; i += nt) {
        float v = pk[i];
        if (pmap && pmap[1 + i] >= 0) {
            v += stick;
            pk[i] = v;
        }
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    const float lo = block_min(mn, red), hi = block_max(mx, red);
    const int cap_sel = max(0, pool_p - 1);
    const int B = nf ? min(cap_sel, min(nf, max(min_chunks, min(max_sel, (int) lrintf(budget * nf))))) : 0;
    float thr = -INFINITY;
    if (B == 0) {
        thr = INFINITY;
    } else if (B < nf && hi > lo) {
        float a = lo, width = (hi - lo) / 1024.f;
        bool top_bin = true;
        float b_end = INFINITY;
        int need = B;
        for (int level = 0; level < 2; ++level) {
            for (int k = tid; k < 1024; k += nt) hist[k] = 0;
            if (tid == 0) found = 0, above_s = 0;
            __syncthreads();
            for (int i = tid; i < nf; i += nt) {
                const float v = pk[i];
                if (v < a || v >= b_end) continue;
                const int bin = min(1023, max(0, (int) ((v - a) / width)));
                atomicAdd(&hist[bin], 1);
            }
            __syncthreads();
            int v = tid < 1024 ? hist[1023 - tid] : 0;
            for (int o = 1; o < 32; o <<= 1) {
                const int t2 = __shfl_up_sync(0xffffffffu, v, o);
                if (lane >= o) v += t2;
            }
            if (lane == 31) sums[w] = v;
            __syncthreads();
            if (w == 0) {
                int s = lane < (nt >> 5) ? sums[lane] : 0;
                for (int o = 1; o < 32; o <<= 1) {
                    const int t2 = __shfl_up_sync(0xffffffffu, s, o);
                    if (lane >= o) s += t2;
                }
                sums[lane] = s;
            }
            __syncthreads();
            const int S = v + (w ? sums[w - 1] : 0);
            const int Sabove = S - (tid < 1024 ? hist[1023 - tid] : 0);
            if (tid < 1024 && S >= need && Sabove < need) found = 1023 - tid, above_s = Sabove;
            __syncthreads();
            const int k = found;
            need -= above_s;
            a = a + k * width;
            b_end = (top_bin && k == 1023) ? b_end : a + width;
            top_bin = top_bin && k == 1023;
            width /= 1024.f;
            __syncthreads();
        }
        thr = a;
    }

    if (tid == 0) {
        sel[0] = 1;
        sel_list[0] = 0;
        int cnt = 1;
        const int max_cnt = min(pool_p, 1 + max_sel);
        for (int c = 1; c <= nf; ++c) {
            const bool keep = (cnt < max_cnt) && (pk[c - 1] >= thr);
            sel[c] = keep ? 1 : 0;
            if (keep) sel_list[cnt++] = c;
        }
        *sel_count = cnt;
    }
    __syncthreads();
    for (int c = nf + 1 + tid; c < max_chunks; c += nt) sel[c] = 0;
}

__global__ void __launch_bounds__(1024)
zha_mla_select_kernel(const float* __restrict__ score, int rows, int n_heads, int max_chunks, int nf,
                      float budget, int min_chunks, int max_sel, int pool_p,
                      const int* __restrict__ pmap, float stick,
                      uint8_t* __restrict__ sel, int* __restrict__ sel_list, int* __restrict__ sel_count) {
    extern __shared__ float pk[];
    __shared__ float red[32];
    const int tid = threadIdx.x, nt = blockDim.x;
    const int nh = rows * n_heads;

    for (int i = tid; i < nf; i += nt) pk[i] = -INFINITY;
    __syncthreads();

    for (int q = 0; q < nh; ++q) {
        const float* sq = score + (size_t) q * max_chunks;
        float m = -INFINITY;
        for (int i = tid; i < nf; i += nt) m = fmaxf(m, sq[1 + i]);
        const float top = block_max(m, red);
        for (int i = tid; i < nf; i += nt) pk[i] = fmaxf(pk[i], sq[1 + i] - top);
        __syncthreads();
    }

    select_from_pk_body(pk, max_chunks, nf, budget, min_chunks, max_sel, pool_p, pmap, stick, sel, sel_list, sel_count);
}

__global__ void __launch_bounds__(256)
zha_mla_rowmax_kernel(const float* __restrict__ score, int max_chunks, int nf, float* __restrict__ row_max) {
    __shared__ float red[32];
    const int q = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float* sq = score + (size_t) q * max_chunks;
    float m = -INFINITY;
    for (int i = tid; i < nf; i += 256) m = fmaxf(m, sq[1 + i]);
    const float top = block_max(m, red);
    if (tid == 0) row_max[q] = top;
}

__global__ void __launch_bounds__(256)
zha_mla_peak_reduce_kernel(const float* __restrict__ score, const float* __restrict__ row_max, int nh, int max_chunks,
                           float* __restrict__ pk_out) {
    __shared__ float red[32];
    const int c = 1 + (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    float mx = -INFINITY;
    for (int q = tid; q < nh; q += 256) mx = fmaxf(mx, score[(size_t) q * max_chunks + c] - row_max[q]);
    const float top = block_max(mx, red);
    if (tid == 0) pk_out[c - 1] = top;
}

__global__ void __launch_bounds__(1024)
zha_mla_select_from_pk_kernel(const float* __restrict__ pk_in, int max_chunks, int nf,
                              float budget, int min_chunks, int max_sel, int pool_p,
                              const int* __restrict__ pmap, float stick,
                              uint8_t* __restrict__ sel, int* __restrict__ sel_list, int* __restrict__ sel_count) {
    extern __shared__ float pk[];
    const int tid = threadIdx.x, nt = blockDim.x;
    for (int i = tid; i < nf; i += nt) pk[i] = pk_in[i];
    __syncthreads();
    select_from_pk_body(pk, max_chunks, nf, budget, min_chunks, max_sel, pool_p, pmap, stick, sel, sel_list, sel_count);
}

__global__ void __launch_bounds__(256)
zha_mla_lookup_kernel(const int* __restrict__ sel_list, const int* __restrict__ sel_count,
                      int P, int now, int* __restrict__ stamp, const int* __restrict__ pmap,
                      int* __restrict__ aux, int* __restrict__ sel_slot) {
    const int n = *sel_count;
    const int i = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = sel_list[i];
    const int s = pmap[c];
    if (s >= 0) {
        stamp[s] = now;
        sel_slot[i] = s;
    } else {
        const int idx = atomicAdd(&aux[1], 1);
        if (idx < P) aux[2 + idx] = i;
    }
}

__global__ void __launch_bounds__(1024)
zha_mla_assign_par_kernel(const int* __restrict__ sel_list, int P, int now,
                          int* __restrict__ owner, int* __restrict__ stamp,
                          int* __restrict__ pmap, int* __restrict__ aux, int* __restrict__ sel_slot) {
    __shared__ int sums[32];
    const int k = threadIdx.x, lane = k & 31, w = k >> 5;
    const int n = min(aux[1], P), hand = aux[0];
    if (n == 0) return;
    const int h = (hand + k) % P;
    const bool open = k < P && stamp[h] != now;
    const unsigned m = __ballot_sync(0xffffffffu, open);
    if (lane == 0) sums[w] = __popc(m);
    __syncthreads();
    if (w == 0) {
        int v = lane < (int) (blockDim.x >> 5) ? sums[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += t;
        }
        sums[lane] = v;
    }
    __syncthreads();
    const int i = __popc(m & ((1u << lane) - 1)) + (w ? sums[w - 1] : 0);
    if (!open || i >= n) return;
    const int sel_idx = aux[2 + i];
    const int c = sel_list[sel_idx];
    if (owner[h] >= 0) pmap[owner[h]] = -1;
    owner[h] = c;
    pmap[c] = h;
    stamp[h] = now;
    sel_slot[sel_idx] = h;
    if (i == n - 1) aux[0] = (h + 1) % P;
}

__global__ void __launch_bounds__(256)
zha_mla_fill_fp8_kernel(const uint8_t* __restrict__ leaves_fp8, const int* __restrict__ sel_list,
                        const int* __restrict__ sel_slot, const int* __restrict__ aux, int P,
                        uint8_t* __restrict__ pool, int C) {
    const int misses = min(aux[1], P);
    const int m = (int) blockIdx.x;
    if (m >= misses) return;
    const int sel_idx = aux[2 + m];
    const int c = sel_list[sel_idx];
    const int slot = sel_slot[sel_idx];
    const uint4* src = reinterpret_cast<const uint4*>(leaves_fp8 + (size_t) c * C * kZhaMlaDim);
    uint4* dst = reinterpret_cast<uint4*>(pool + (size_t) slot * C * kZhaMlaDim);
    const int vecs = (C * kZhaMlaDim) / 16;
    for (int i = threadIdx.x; i < vecs; i += blockDim.x) dst[i] = src[i];
}

__global__ void zha_mla_reset_miss_kernel(int* aux) { aux[1] = 0; }

// ---- 4. Decode Attention (mqa_chunk.cuh, exact pool + ring + unselected summaries) -------------------------------------

struct RowFp8 {
    static constexpr size_t kRowBytes = kZhaMlaDim;
    using Raw4 = uint32_t;
    using Raw2 = uint16_t;
    using RawR = uint16_t;
    using Scales = basalt::kernels::mqa::NoScales;

    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ Raw4 load4(const uint8_t* row, int i) {
        return *reinterpret_cast<const uint32_t*>(row + 4 * i);
    }
    static __device__ __forceinline__ void cvt4(Raw4 raw, Scales, int, float (&k)[4]) {
        const __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (raw & 0xffffu), __NV_E4M3));
        const __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (raw >> 16), __NV_E4M3));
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
        return *reinterpret_cast<const uint16_t*>(row + kZhaMlaLatent + 2 * i);
    }
    static __device__ __forceinline__ void cvtr(RawR raw, float* k) { cvt2(raw, k); }
};

struct DecSplitScratch {
    float* ml;
    float* op;
    int* counters;
    float* sinks;
};

constexpr size_t kDecMlCount = 8 * 32 * kMaxTotalSplits * 2;
constexpr size_t kDecOpCount = 8 * 32 * kMaxTotalSplits * kZhaMlaLatent;
constexpr size_t kDecCountersCount = 8 * 4;

static DecSplitScratch unpack_dec_scratch(void* scratch) {
    auto* base = static_cast<float*>(scratch);
    DecSplitScratch sc;
    sc.ml = base;
    sc.op = sc.ml + kDecMlCount;
    sc.counters = reinterpret_cast<int*>(sc.op + kDecOpCount);
    sc.sinks = reinterpret_cast<float*>(sc.counters + kDecCountersCount);
    return sc;
}

template <int HB>
__global__ void __launch_bounds__(basalt::kernels::mqa::kThreads)
zha_mla_attend_dec_kernel(const float* __restrict__ q_full,
                          const uint8_t* __restrict__ pool, const uint8_t* __restrict__ ring, int64_t zring,
                          const uint8_t* __restrict__ sum_kv, const float* __restrict__ score,
                          const uint8_t* __restrict__ rstar, const uint8_t* __restrict__ sel,
                          const int* __restrict__ sel_list, const int* __restrict__ sel_slot,
                          const int* __restrict__ sel_count,
                          int nf, int64_t recent_start, int64_t pos0, int rows, int n_heads,
                          int C, int R, int max_chunks, float scale, int n_splits, int max_splits,
                          float* __restrict__ ml, float* __restrict__ op, int* __restrict__ counters,
                          const float* __restrict__ sinks, float* __restrict__ ctx_out) {
    namespace mqa = basalt::kernels::mqa;
    constexpr int W = kZhaMlaDim;
    __shared__ float4 qs[HB * W / 4];
    __shared__ float sc[HB][mqa::kChunk];
    __shared__ int rowid[mqa::kChunk];
    __shared__ bool last;

    const int s = blockIdx.x, g = blockIdx.y, t = blockIdx.z, tid = threadIdx.x;
    if (s >= n_splits) return;

    const int64_t keys = pos0 + t + 1;
    const int n_sel = sel_count ? *sel_count : 0;
    const int n_rec_rows = (int) i64_max(0, keys - recent_start);
    const int n_rec_ch = (n_rec_rows + mqa::kChunk - 1) / mqa::kChunk;
    const int has_sum = (nf > 0) ? 1 : 0;
    const int total_items = n_sel + n_rec_ch + has_sum;
    const int active_splits = min(n_splits, max(1, total_items));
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

    auto fold_chunk_res = [&](const float* m_src, const float* l_src, const float2* v_src) {
#pragma unroll
        for (int h = 0; h < HB; ++h) {
            const float mc = m_src[h * max_splits * 2];
            const float lc = l_src[h * max_splits * 2];
            const float2 vc = v_src[h * max_splits * (mqa::kLatent / 2)];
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
    };

    int n_folded = 0;
    for (int item = s; item < total_items; item += active_splits) {
        if (item < n_sel + n_rec_ch) {
            const uint8_t* src_ptr = nullptr;
            if (item < n_sel) {
                const int c_id = sel_list[item];
                const int slot = sel_slot[item];
                if (tid < mqa::kChunk) {
                    const int64_t j = (int64_t) c_id * C + tid;
                    rowid[tid] = (j < keys) ? (slot * C + tid) : -1;
                }
                src_ptr = pool;
            } else {
                const int rc = item - n_sel;
                if (tid < mqa::kChunk) {
                    const int64_t j = recent_start + (int64_t) rc * mqa::kChunk + tid;
                    rowid[tid] = (j < keys) ? (int) (j % zring) : -1;
                }
                src_ptr = ring;
            }
            __syncthreads();
            mqa::chunk<RowFp8, RowFp8, HB, 64>(true, src_ptr, scale, qs, sc, rowid,
                                               ml + (base + s) * 2, (size_t) max_splits * 2,
                                               op + (base + s) * mqa::kLatent, (size_t) max_splits * mqa::kLatent);
            fold_chunk_res(ml + (base + s) * 2, ml + (base + s) * 2 + 1,
                           reinterpret_cast<const float2*>(op + (base + s) * mqa::kLatent) + tid);
            __syncthreads();
            ++n_folded;
        } else {
            // Unselected far chunk summaries (c = 1 .. nf where !sel[c])
            for (int c = 1; c <= nf; ++c) {
                if (sel[c]) continue;
#pragma unroll
                for (int h = 0; h < HB; ++h) {
                    const size_t sidx = ((size_t) t * n_heads + head0 + h) * max_chunks + c;
                    const float sc_c = score[sidx];
                    const int r_c = rstar[sidx];
                    const auto* sv = reinterpret_cast<const __nv_fp8_storage_t*>(
                        sum_kv + ((size_t) c * R + r_c) * kZhaMlaDim);
                    const float v0 = fp8_to_f32(sv[2 * tid]);
                    const float v1 = fp8_to_f32(sv[2 * tid + 1]);
                    const float mn = fmaxf(M[h], sc_c);
                    const float a_prev = (M[h] == -INFINITY) ? 0.0f : expf(M[h] - mn);
                    const float a_cur = expf(sc_c - mn);
                    M[h] = mn;
                    L[h] = L[h] * a_prev + a_cur;
                    A[h].x = A[h].x * a_prev + v0 * a_cur;
                    A[h].y = A[h].y * a_prev + v1 * a_cur;
                }
            }
            ++n_folded;
        }
    }

    if (n_folded > 0) {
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

// ---- 5. Tensor-Core Prefill Attention (mma.m16n8k16, sm_89 native) -----------------------------------------------------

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
__device__ __forceinline__ uint4 fetch8_fp8(const uint8_t* cache, size_t cell, int ch) {
    const uint2 u = *reinterpret_cast<const uint2*>(cache + cell * kZhaMlaDim + ch * 8);
    return make_uint4(u.x, u.y, 0, 0);
}
__device__ __forceinline__ uint4 half8_fp8(uint4 v) {
    return make_uint4(e4m3x2_to_h2(v.x & 0xffffu), e4m3x2_to_h2(v.x >> 16),
                      e4m3x2_to_h2(v.y & 0xffffu), e4m3x2_to_h2(v.y >> 16));
}

template <int G>
constexpr size_t zha_mma_smem() {
    constexpr int M = 16 * G;
    return (size_t) (M * kLd + kMmaCells * kLd + M * kPLd) * 2 +
           (size_t) (2 * M * 32 + 2 * M + M) * sizeof(float);
}

template <int G>
__global__ void __launch_bounds__(256)
zha_mla_attend_prefill_kernel(const float* __restrict__ q_full,
                              const uint8_t* __restrict__ pool, const uint8_t* __restrict__ ring, int64_t zring,
                              const uint8_t* __restrict__ sum_kv, const float* __restrict__ score,
                              const uint8_t* __restrict__ rstar, const uint8_t* __restrict__ sel,
                              const int* __restrict__ sel_list, const int* __restrict__ sel_slot,
                              const int* __restrict__ sel_count,
                              int nf, int64_t recent_start, int64_t pos0, int rows, int n_heads,
                              int C, int R, int max_chunks, float scale, float* __restrict__ ctx_out) {
    constexpr int M = 16 * G;
    constexpr int W = kZhaMlaDim;
    extern __shared__ uint8_t smraw[];
    uint16_t* qh = reinterpret_cast<uint16_t*>(smraw);
    uint16_t* ks = qh + M * kLd;
    uint16_t* ph = ks + kMmaCells * kLd;
    float* sp = reinterpret_cast<float*>(ph + M * kPLd);
    float* alpha_s = sp + 2 * M * 32;
    float* l_s = alpha_s + M;
    float* m_s = l_s + M;

    const int tid = (int) threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int t = (int) blockIdx.y, h0 = (int) blockIdx.x * M;
    const int64_t n = pos0 + t + 1;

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
    if (tid < M) {
        l_s[tid] = 0.0f;
        m_s[tid] = -1e30f;
    }

    float acc[8 * G][4];
#pragma unroll
    for (int j = 0; j < 8 * G; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    const int id = lane >> 3, r8 = lane & 7, rg = w % G, dq = w / G;
    const int kh = (w / G) & 1, cp = w / (2 * G);

    const int n_sel = sel_count ? *sel_count : 0;
    const int64_t n_rec_rows = i64_max(0, n - recent_start);
    const int n_rec_tiles = (int) ((n_rec_rows + kMmaCells - 1) / kMmaCells);
    const int total_tiles = n_sel * 2 + n_rec_tiles;

    constexpr int kPer = kMmaCells * (W / 8) / 256;
    uint4 pre[kPer];
    int pre_tn = 0;
    auto fetch = [&](int tile_idx) {
        if (tile_idx < n_sel * 2) {
            const int k = tile_idx >> 1;
            const int sub = tile_idx & 1;
            const int c_id = sel_list[k];
            const int slot = sel_slot[k];
            const int64_t j0 = (int64_t) c_id * C + sub * kMmaCells;
            const int tn = (int) i64_min((int64_t) kMmaCells, i64_max(0, n - j0));
            pre_tn = tn;
            const int64_t cache_base = (int64_t) slot * C + sub * kMmaCells;
#pragma unroll
            for (int kk = 0; kk < kPer; ++kk) {
                const int i = tid + kk * 256, c = i / (W / 8), ch = i - c * (W / 8);
                pre[kk] = (c < tn) ? fetch8_fp8(pool, (size_t) (cache_base + c), ch) : make_uint4(0, 0, 0, 0);
            }
        } else {
            const int rt = tile_idx - n_sel * 2;
            const int64_t j0 = recent_start + (int64_t) rt * kMmaCells;
            const int tn = (int) i64_min((int64_t) kMmaCells, i64_max(0, n - j0));
            pre_tn = tn;
#pragma unroll
            for (int kk = 0; kk < kPer; ++kk) {
                const int i = tid + kk * 256, c = i / (W / 8), ch = i - c * (W / 8);
                pre[kk] = (c < tn) ? fetch8_fp8(ring, (size_t) ((j0 + c) % zring), ch) : make_uint4(0, 0, 0, 0);
            }
        }
    };

    if (total_tiles > 0) fetch(0);

    for (int tile_idx = 0; tile_idx < total_tiles; ++tile_idx) {
        const int tn = pre_tn;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kPer; ++kk) {
            const int i = tid + kk * 256, c = i / (W / 8), ch = i - c * (W / 8);
            *reinterpret_cast<uint4*>(ks + c * kLd + ch * 8) = half8_fp8(pre[kk]);
        }
        __syncthreads();
        if (tile_idx + 1 < total_tiles) fetch(tile_idx + 1);
        if (tn == 0) continue;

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
                m_s[h] = m[hh];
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
    float m_row0 = m_s[row], m_row1 = m_s[row + 8];
    float l_row0 = l_s[row], l_row1 = l_s[row + 8];

    if (nf > 0) {
        for (int c = 1; c <= nf; ++c) {
            if (sel[c] || (int64_t) (c + 1) * C > n) continue;
            const size_t sidx0 = ((size_t) t * n_heads + h0 + row) * max_chunks + c;
            const size_t sidx1 = ((size_t) t * n_heads + h0 + row + 8) * max_chunks + c;
            const float sc0 = score[sidx0], sc1 = score[sidx1];
            const bool do0 = (sc0 > m_row0 - 18.0f);
            const bool do1 = (sc1 > m_row1 - 18.0f);
            if (!do0 && !do1) continue;

            float e0 = 0.0f, e1 = 0.0f;
            const __nv_fp8_storage_t* sv0 = nullptr;
            const __nv_fp8_storage_t* sv1 = nullptr;
            if (do0) {
                if (sc0 > m_row0) {
                    const float a0 = (m_row0 <= -1e29f) ? 0.0f : expf(m_row0 - sc0);
                    m_row0 = sc0;
                    l_row0 = l_row0 * a0 + 1.0f;
                    e0 = 1.0f;
#pragma unroll
                    for (int j = 0; j < 8 * G; ++j) { acc[j][0] *= a0; acc[j][1] *= a0; }
                } else {
                    e0 = expf(sc0 - m_row0);
                    l_row0 += e0;
                }
                const int r0 = rstar[sidx0];
                sv0 = reinterpret_cast<const __nv_fp8_storage_t*>(sum_kv + ((size_t) c * R + r0) * kZhaMlaDim);
            }
            if (do1) {
                if (sc1 > m_row1) {
                    const float a1 = (m_row1 <= -1e29f) ? 0.0f : expf(m_row1 - sc1);
                    m_row1 = sc1;
                    l_row1 = l_row1 * a1 + 1.0f;
                    e1 = 1.0f;
#pragma unroll
                    for (int j = 0; j < 8 * G; ++j) { acc[j][2] *= a1; acc[j][3] *= a1; }
                } else {
                    e1 = expf(sc1 - m_row1);
                    l_row1 += e1;
                }
                const int r1 = rstar[sidx1];
                sv1 = reinterpret_cast<const __nv_fp8_storage_t*>(sum_kv + ((size_t) c * R + r1) * kZhaMlaDim);
            }
#pragma unroll
            for (int j = 0; j < 8 * G; ++j) {
                const int d = dq * 64 * G + j * 8 + (lane & 3) * 2;
                if (sv0) {
                    acc[j][0] += fp8_to_f32(sv0[d]) * e0;
                    acc[j][1] += fp8_to_f32(sv0[d + 1]) * e0;
                }
                if (sv1) {
                    acc[j][2] += fp8_to_f32(sv1[d]) * e1;
                    acc[j][3] += fp8_to_f32(sv1[d + 1]) * e1;
                }
            }
        }
    }

    const float i0 = l_row0 > 0.0f ? (1.0f / l_row0) : 0.0f;
    const float i1 = l_row1 > 0.0f ? (1.0f / l_row1) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8 * G; ++j) {
        const int d = dq * 64 * G + j * 8 + (lane & 3) * 2;
        float* o0 = ctx_out + ((size_t) (h0 + row) * rows + t) * kZhaMlaLatent + d;
        float* o1 = ctx_out + ((size_t) (h0 + row + 8) * rows + t) * kZhaMlaLatent + d;
        o0[0] = acc[j][0] * i0; o0[1] = acc[j][1] * i0;
        o1[0] = acc[j][2] * i1; o1[1] = acc[j][3] * i1;
    }
}

}  // namespace

void mla_split_rope_zha_f32(const float* q_all, const float* kv_all, const float* kv_norm_w, int64_t pos0, int rows,
                            int n_heads, int qk_nope, int qk_rope, int kv_lora, float rope_theta, float eps,
                            float* q_nope, float* q_pe, uint8_t* leaves_fp8, uint8_t* ring_fp8, int64_t zring,
                            void* stream, const int32_t* pos_3d, int64_t rope_pos0) {
    if (rows <= 0) return;
    const int64_t base_pos = rope_pos0 >= 0 ? rope_pos0 : pos0;
    mla_q_split_rope_zha_kernel<<<dim3((unsigned) rows, (unsigned) n_heads), 256, 0, (cudaStream_t) stream>>>(
        q_all, base_pos, pos_3d, rows, n_heads, qk_nope, qk_rope, rope_theta, q_nope, q_pe);
    mla_kv_norm_rope_zha_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        kv_all, kv_norm_w, pos0, base_pos, pos_3d, kv_lora, qk_rope, rope_theta, eps, leaves_fp8, ring_fp8, zring);
    check("mla_split_rope_zha_f32");
}

void zha_mla_refill_ring_f32(const uint8_t* leaves_fp8, uint8_t* ring_fp8, int64_t from, int rows, int64_t zring,
                             void* stream) {
    if (rows <= 0) return;
    zha_mla_refill_ring_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(leaves_fp8, ring_fp8, from, zring);
    check("zha_mla_refill_ring_f32");
}

__global__ void zha_init_sinks_kernel(float* sinks, int n_heads) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_heads) sinks[i] = -INFINITY;
}

void zha_mla_cache_clear(ZhaMlaCache& cache, int max_chunks, void* stream) {
    if (cache.P <= 0 || !cache.owner) return;
    cudaStream_t s = (cudaStream_t) stream;
    zha_fill_int_kernel<<<(cache.P + 255) / 256, 256, 0, s>>>(cache.owner, (size_t) cache.P, -1);
    cudaMemsetAsync(cache.stamp, 0, (size_t) cache.P * sizeof(int), s);
    zha_fill_int_kernel<<<(max_chunks + 255) / 256, 256, 0, s>>>(cache.pmap, (size_t) max_chunks, -1);
    cudaMemsetAsync(cache.aux, 0, (size_t) (cache.P + 2) * sizeof(int), s);
    cache.now = 0;
    check("zha_mla_cache_clear");
}

void zha_mla_init_dec_scratch(void* split_scratch, void* stream) {
    if (!split_scratch) return;
    cudaStream_t s = (cudaStream_t) stream;
    DecSplitScratch sc = unpack_dec_scratch(split_scratch);
    cudaMemsetAsync(sc.counters, 0, kDecCountersCount * sizeof(int), s);
    zha_init_sinks_kernel<<<1, 32, 0, s>>>(sc.sinks, 32);
    check("zha_mla_init_dec_scratch");
}

void zha_mla_build_f32(const float* refs, const uint8_t* src_fp8, int64_t src_ring, int c0, int c1, int C, int R,
                       float scale, uint8_t* sum_kv, float* bhat, void* stream) {
    if (c1 <= c0) return;
    if (R <= 0 || R > 4) throw std::runtime_error("bailingmoe3 zha_mla_build: R must be in 1..4");
    zha_mla_build_kernel<<<(unsigned) (c1 - c0), (unsigned) (R * 32), 0, (cudaStream_t) stream>>>(
        refs, src_fp8, src_ring, c0, C, R, scale, sum_kv, bhat);
    check("zha_mla_build_f32");
}

void zha_mla_attend_f32(const ZhaMlaParams& z, const float* q_full, const uint8_t* leaves_fp8, const uint8_t* ring_fp8,
                        int64_t zring, const uint8_t* sum_kv, const float* bhat, int built, int max_chunks,
                        int64_t pos0, int rows, int n_heads, float scale, ZhaMlaCache& cache, const ZhaMlaWork& wk,
                        float* ctx_out, void* stream) {
    if (rows <= 0) return;
    if (n_heads != 32) throw std::runtime_error("bailingmoe3 zha_mla_attend: n_heads must be 32");
    cudaStream_t s = (cudaStream_t) stream;

    const int64_t end_pos = pos0 + rows - 1;
    const int64_t far_end = end_pos - z.recent;
    const int nf = (far_end >= z.C) ? std::min(built - 1, (int) (far_end / z.C) - 1) : 0;
    const int64_t recent_start = (nf > 0) ? (int64_t) (nf + 1) * z.C : 0;

    if (nf > 0) {
        zha_mla_score_kernel<<<dim3((unsigned) ((nf + kScoreTile - 1) / kScoreTile), (unsigned) rows), 256, 0, s>>>(
            q_full, sum_kv, bhat, nf, z.R, n_heads, max_chunks, scale, wk.score, wk.rstar);
        const size_t sel_smem = (size_t) nf * sizeof(float);
        const int nh = rows * n_heads;
        if (nh > 256 && wk.row_max && wk.pk) {
            zha_mla_rowmax_kernel<<<(unsigned) nh, 256, 0, s>>>(wk.score, max_chunks, nf, wk.row_max);
            zha_mla_peak_reduce_kernel<<<(unsigned) nf, 256, 0, s>>>(wk.score, wk.row_max, nh, max_chunks, wk.pk);
            zha_mla_select_from_pk_kernel<<<1, 1024, sel_smem, s>>>(
                wk.pk, max_chunks, nf, z.budget, z.min_chunks, z.max_sel, cache.P,
                cache.pmap, (rows <= 8) ? z.stick : 0.0f, wk.sel, wk.sel_list, wk.sel_count);
        } else {
            zha_mla_select_kernel<<<1, 1024, sel_smem, s>>>(
                wk.score, rows, n_heads, max_chunks, nf, z.budget, z.min_chunks, z.max_sel, cache.P,
                cache.pmap, (rows <= 8) ? z.stick : 0.0f, wk.sel, wk.sel_list, wk.sel_count);
        }

        ++cache.now;
        zha_mla_reset_miss_kernel<<<1, 1, 0, s>>>(cache.aux);
        const int lookup_blocks = (std::min(cache.P, 1 + z.max_sel) + 255) / 256;
        zha_mla_lookup_kernel<<<std::max(1, lookup_blocks), 256, 0, s>>>(
            wk.sel_list, wk.sel_count, cache.P, cache.now, cache.stamp, cache.pmap, cache.aux, wk.sel_slot);
        zha_mla_assign_par_kernel<<<1, 1024, 0, s>>>(
            wk.sel_list, cache.P, cache.now, cache.owner, cache.stamp, cache.pmap, cache.aux, wk.sel_slot);
        const int fill_blocks = std::min(cache.P, 1 + z.max_sel);
        zha_mla_fill_fp8_kernel<<<fill_blocks, 256, 0, s>>>(
            leaves_fp8, wk.sel_list, wk.sel_slot, cache.aux, cache.P, cache.pool, z.C);
    }

    if (rows <= 8 && wk.split_scratch != nullptr) {
        const int max_splits = std::max(1, kMaxTotalSplits / rows);
        const int max_items = (nf > 0 ? std::min(cache.P, 1 + z.max_sel) + 1 : 0) +
                              (int) ((end_pos - recent_start + z.C) / z.C);
        const int n_splits = std::min(max_splits, std::max(1, max_items));
        DecSplitScratch sc = unpack_dec_scratch(wk.split_scratch);
        const dim3 grid((unsigned) n_splits, (unsigned) (n_heads / kSplitHB), (unsigned) rows);
        zha_mla_attend_dec_kernel<kSplitHB><<<grid, basalt::kernels::mqa::kThreads, 0, s>>>(
            q_full, cache.pool, ring_fp8, zring, sum_kv, wk.score, wk.rstar, wk.sel,
            wk.sel_list, wk.sel_slot, (nf > 0) ? wk.sel_count : nullptr,
            nf, recent_start, pos0, rows, n_heads, z.C, z.R, max_chunks, scale, n_splits, max_splits,
            sc.ml, sc.op, sc.counters, sc.sinks, ctx_out);
        check("zha_mla_attend_dec");
        return;
    }

    constexpr int G = 2;
    const size_t smem = zha_mma_smem<G>();
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(zha_mla_attend_prefill_kernel<G>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        attr_set = true;
    }
    const dim3 grid((unsigned) (n_heads / (16 * G)), (unsigned) rows);
    zha_mla_attend_prefill_kernel<G><<<grid, 256, smem, s>>>(
        q_full, cache.pool, ring_fp8, zring, sum_kv, wk.score, wk.rstar, wk.sel,
        wk.sel_list, wk.sel_slot, (nf > 0) ? wk.sel_count : nullptr,
        nf, recent_start, pos0, rows, n_heads, z.C, z.R, max_chunks, scale, ctx_out);
    check("zha_mla_attend_prefill");
}

}  // namespace basalt::models::bailingmoe3
