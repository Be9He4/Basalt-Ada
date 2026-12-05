// src/models/qwen35moe/zha.cu - Opt-in ZHA-style sparse far-KV decode kernels for qwen35moe (HD = 256, INT8).
#include "models/qwen35moe/zha.hpp"

#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>

namespace basalt::models::qwen35moe {
namespace {

constexpr int kHd = kZhaHeadDim;
constexpr int kScalesPerRow = kHd / 64;   // 4
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kNegInf = -1e30f;

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt qwen35moe", "zha: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ int64_t i64_max(int64_t a, int64_t b) { return a > b ? a : b; }
__device__ __forceinline__ int64_t i64_min(int64_t a, int64_t b) { return a < b ? a : b; }

__device__ __forceinline__ int64_t resolve_pos0(int64_t pos0, const int32_t* pos_dev) {
    return pos_dev ? (int64_t) (*pos_dev) : pos0;
}

__device__ __forceinline__ int compute_recent_page0(int64_t pos_t, int64_t kv_resident, int recent_tokens) {
    const int64_t recent_start = i64_max(kv_resident, pos_t - (int64_t) recent_tokens);
    return (int) ((recent_start - kv_resident) / kZhaPage);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void zha_build_minmax_device(kernels::KvInt8 src, int64_t src_row_offset, int page0,
                                                        int n_kv, int max_far_pages, uint16_t* k_min,
                                                        uint16_t* k_max) {
    const int p = page0 + (int) blockIdx.x;
    const int g = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const int scale_idx = d >> 6;
    const int64_t base_cell = (int64_t) (p - page0) * kZhaPage + src_row_offset;

    float mn = FLT_MAX;
    float mx = -FLT_MAX;
    for (int j = 0; j < kZhaPage; ++j) {
        const int64_t row = (base_cell + j) * n_kv + g;
        const float sc = __half2float(__ushort_as_half(src.ks[row * kScalesPerRow + scale_idx]));
        const float v = __half2float(__float2half_rn((float) src.k[row * kHd + d] * sc));
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    const size_t out_idx = ((size_t) g * max_far_pages + p) * kHd + d;
    k_min[out_idx] = __half_as_ushort(__float2half_rn(mn));
    k_max[out_idx] = __half_as_ushort(__float2half_rn(mx));
}

__global__ void zha_build_minmax_i8_kernel(kernels::KvInt8 src, int64_t src_row_offset, int page0, int n_pages,
                                           int n_kv, int max_far_pages, uint16_t* __restrict__ k_min,
                                           uint16_t* __restrict__ k_max, int32_t* __restrict__ built_dev) {
    if ((int) blockIdx.x < n_pages) {
        zha_build_minmax_device(src, src_row_offset, page0, n_kv, max_far_pages, k_min, k_max);
    }
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && built_dev) {
        *built_dev = page0 + n_pages;
    }
}

__global__ void zha_fill_i32_kernel(int32_t* __restrict__ dst, size_t n, int32_t val) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void zha_invalidate_kernel(int from_page, int n_kv, int max_far_pages, int pool_pages,
                                      int32_t* __restrict__ owner, int32_t* __restrict__ pmap,
                                      int32_t* __restrict__ built_dev) {
    const int g = (int) blockIdx.x;
    for (int s = (int) threadIdx.x; s < pool_pages; s += (int) blockDim.x) {
        const size_t idx = (size_t) g * pool_pages + s;
        if (owner[idx] >= from_page) owner[idx] = -1;
    }
    for (int p = from_page + (int) threadIdx.x; p < max_far_pages; p += (int) blockDim.x) {
        pmap[(size_t) g * max_far_pages + p] = -1;
    }
    if (g == 0 && threadIdx.x == 0 && built_dev) *built_dev = from_page;
}

// Block: (page_group, head, tok), 256 threads (8 warps, each warp scores 1 page across 256 dims via 8 dims/lane).
__global__ void zha_score_minmax_kernel(const float* __restrict__ q_rot, const uint16_t* __restrict__ k_min,
                                        const uint16_t* __restrict__ k_max, int n_tok, int n_head, int n_kv,
                                        int max_far_pages, int64_t pos0, const int32_t* __restrict__ pos_dev,
                                        int64_t kv_resident, int recent_tokens, const int32_t* __restrict__ built_dev,
                                        float* __restrict__ scores) {
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int p = (int) blockIdx.x * 8 + warp;
    const int h = (int) blockIdx.y;
    const int t = (int) blockIdx.z;
    if (t >= n_tok || h >= n_head) return;

    const int64_t p0 = resolve_pos0(pos0, pos_dev);
    const int built = *built_dev;
    const int recent_p0 = compute_recent_page0(p0 + t, kv_resident, recent_tokens);
    const int n_cand = min(built, max(0, recent_p0));
    if (p >= n_cand) return;

    const int G = n_head / n_kv;
    const int g = h / G;
    const float* qp = q_rot + ((size_t) t * n_head + h) * kHd + lane * 8;
    const float4 q0 = *reinterpret_cast<const float4*>(qp);
    const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);

    const size_t base = ((size_t) g * max_far_pages + p) * kHd + lane * 8;
    const uint4 mn_w = *reinterpret_cast<const uint4*>(k_min + base);
    const uint4 mx_w = *reinterpret_cast<const uint4*>(k_max + base);
    const __half2* mnh = reinterpret_cast<const __half2*>(&mn_w);
    const __half2* mxh = reinterpret_cast<const __half2*>(&mx_w);

    const float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fmn = __half22float2(mnh[i]);
        const float2 fmx = __half22float2(mxh[i]);
        sum += fmaxf(qv[2 * i] * fmn.x, qv[2 * i] * fmx.x);
        sum += fmaxf(qv[2 * i + 1] * fmn.y, qv[2 * i + 1] * fmx.y);
    }
    sum = warp_sum(sum) * rsqrtf((float) kHd);
    if (lane == 0) {
        scores[((size_t) t * n_head + h) * max_far_pages + p] = sum;
    }
}

__device__ __forceinline__ int block_sum_256(int val, int* smem_w) {
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) val += __shfl_xor_sync(0xffffffffu, val, o);
    if (lane == 0) smem_w[warp] = val;
    __syncthreads();
    int total = (lane < 8) ? smem_w[lane] : 0;
    if (warp == 0) {
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
        if (lane == 0) smem_w[0] = total;
    }
    __syncthreads();
    return smem_w[0];
}

// One block per (h, t), 256 threads. Binary-searches threshold and deterministically emits top-K pages
// in increasing page-ID order (higher score first, lower page-ID tie-breaker) and deduplicates per KV head.
__global__ void zha_select_topk_kernel(const float* __restrict__ scores, int n_tok, int n_head, int n_kv,
                                       int max_far_pages, int64_t pos0, const int32_t* __restrict__ pos_dev,
                                       int64_t kv_resident, int recent_tokens, const int32_t* __restrict__ built_dev,
                                       int top_k, int max_sel_cap, int32_t* __restrict__ sel_pages,
                                       int32_t* __restrict__ sel_counts, uint32_t* __restrict__ page_seen,
                                       int32_t* __restrict__ unique_pages, int32_t* __restrict__ unique_count) {
    const int h = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (h >= n_head || t >= n_tok) return;

    const int64_t p0 = resolve_pos0(pos0, pos_dev);
    const int built = *built_dev;
    const int recent_p0 = compute_recent_page0(p0 + t, kv_resident, recent_tokens);
    const int n_cand = min(built, max(0, recent_p0));
    const int cap = min(max_sel_cap, top_k > 0 ? top_k : n_cand);
    const int want = min(cap, n_cand);

    const size_t th_idx = (size_t) t * n_head + h;
    if (want <= 0) {
        if (tid == 0) sel_counts[th_idx] = 0;
        return;
    }

    const int G = n_head / n_kv;
    const int g = h / G;
    int32_t* out_sel = sel_pages + th_idx * max_sel_cap;
    uint32_t* seen = page_seen + (size_t) g * max_far_pages;
    int32_t* u_pages = unique_pages + (size_t) g * max_far_pages;

    if (h % G == 0) {
        const int r0 = max(0, recent_p0);
        for (int p = r0 + tid; p < built; p += 256) {
            if (atomicExch(&seen[p], 1u) == 0u) {
                const int u = atomicAdd(&unique_count[g], 1);
                if (u < max_far_pages) u_pages[u] = p;
            }
        }
    }

    if (want == n_cand) {
        if (tid == 0) sel_counts[th_idx] = want;
        for (int p = tid; p < n_cand; p += 256) {
            out_sel[p] = p;
            if (atomicExch(&seen[p], 1u) == 0u) {
                const int u = atomicAdd(&unique_count[g], 1);
                if (u < max_far_pages) u_pages[u] = p;
            }
        }
        return;
    }

    const float* sc = scores + th_idx * max_far_pages;
    __shared__ float smem_f[16];
    __shared__ int smem_i[8];
    __shared__ int smem_emit;

    float lmin = FLT_MAX;
    float lmax = -FLT_MAX;
    for (int p = tid; p < n_cand; p += 256) {
        const float v = sc[p];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, o));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    }
    if (lane == 0) {
        smem_f[warp] = lmin;
        smem_f[8 + warp] = lmax;
    }
    __syncthreads();
    if (warp == 0) {
        float mn = (lane < 8) ? smem_f[lane] : FLT_MAX;
        float mx = (lane < 8) ? smem_f[8 + lane] : -FLT_MAX;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        }
        if (lane == 0) {
            smem_f[0] = mn;
            smem_f[1] = mx;
        }
    }
    __syncthreads();

    float lo = smem_f[0];
    float hi = smem_f[1];
    for (int iter = 0; iter < 24; ++iter) {
        const float mid = 0.5f * (lo + hi);
        int cnt = 0;
        for (int p = tid; p < n_cand; p += 256) {
            if (sc[p] >= mid) ++cnt;
        }
        const int tot = block_sum_256(cnt, smem_i);
        if (tot >= want) lo = mid;
        else hi = mid;
    }
    const float thresh = lo;

    if (tid == 0) smem_emit = 0;
    __syncthreads();

    // Pass 1: emit strictly > thresh in deterministic chunked order (256-page blocks, thread 0..255).
    for (int base = 0; base < n_cand; base += 256) {
        const int p = base + tid;
        const bool take = (p < n_cand) && (sc[p] > thresh);
        const unsigned mask = __ballot_sync(0xffffffffu, take);
        const int w_cnt = __popc(mask);
        const int w_off = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) smem_i[warp] = w_cnt;
        __syncthreads();
        int prefix = 0;
        for (int w = 0; w < warp; ++w) prefix += smem_i[w];
        const int base_out = smem_emit;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += smem_i[w];
            smem_emit = base_out + tot;
        }
        if (take) {
            const int idx = base_out + prefix + w_off;
            if (idx < want) {
                out_sel[idx] = p;
                if (atomicExch(&seen[p], 1u) == 0u) {
                    const int u = atomicAdd(&unique_count[g], 1);
                    if (u < max_far_pages) u_pages[u] = p;
                }
            }
        }
        __syncthreads();
    }

    // Pass 2: fill remaining slots with == thresh (or >= lo fallback) in increasing page ID order.
    for (int base = 0; base < n_cand; base += 256) {
        if (smem_emit >= want) break;
        const int p = base + tid;
        const bool take = (p < n_cand) && (sc[p] == thresh);
        const unsigned mask = __ballot_sync(0xffffffffu, take);
        const int w_cnt = __popc(mask);
        const int w_off = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) smem_i[warp] = w_cnt;
        __syncthreads();
        int prefix = 0;
        for (int w = 0; w < warp; ++w) prefix += smem_i[w];
        const int base_out = smem_emit;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += smem_i[w];
            smem_emit = base_out + tot;
        }
        if (take) {
            const int idx = base_out + prefix + w_off;
            if (idx < want) {
                out_sel[idx] = p;
                if (atomicExch(&seen[p], 1u) == 0u) {
                    const int u = atomicAdd(&unique_count[g], 1);
                    if (u < max_far_pages) u_pages[u] = p;
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) sel_counts[th_idx] = min(want, smem_emit);
}

// Grid: n_kv, Block: 32 (one warp per KV head). Updates GPU LRU metadata and emits miss list.
__global__ void zha_cache_assign_lru_kernel(const int32_t* __restrict__ unique_pages,
                                            const int32_t* __restrict__ unique_count, int n_kv, int max_far_pages,
                                            int pool_pages, int32_t* __restrict__ owner, int32_t* __restrict__ stamp,
                                            int32_t* __restrict__ pmap, int32_t* __restrict__ clock_dev,
                                            int32_t* __restrict__ miss_pages, int32_t* __restrict__ miss_slots,
                                            int32_t* __restrict__ miss_count) {
    const int g = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    if (g >= n_kv) return;

    int now = 0;
    if (lane == 0) {
        now = clock_dev[g] + 1;
        clock_dev[g] = now;
        miss_count[g] = 0;
    }
    now = __shfl_sync(0xffffffffu, now, 0);

    const int n_u = min(unique_count[g], max_far_pages);
    const int32_t* u_g = unique_pages + (size_t) g * max_far_pages;
    int32_t* owner_g = owner + (size_t) g * pool_pages;
    int32_t* stamp_g = stamp + (size_t) g * pool_pages;
    int32_t* pmap_g = pmap + (size_t) g * max_far_pages;
    int32_t* mp_g = miss_pages + (size_t) g * pool_pages;
    int32_t* ms_g = miss_slots + (size_t) g * pool_pages;

    // Pass 1: pin all hits for this window so Pass 2 does not evict them.
    for (int i = lane; i < n_u; i += 32) {
        const int p = u_g[i];
        const int slot = pmap_g[p];
        if (slot >= 0) stamp_g[slot] = now;
    }
    __syncwarp();

    // Pass 2: assign misses to oldest unpinned slots (if pool overflows, leave pmap[p] = -1 for mapped fallback).
    int misses = 0;
    for (int i = 0; i < n_u; ++i) {
        const int p = u_g[i];
        if (pmap_g[p] >= 0) continue;

        int best_st = now;
        int best_slot = -1;
        for (int s = lane; s < pool_pages; s += 32) {
            const int st = stamp_g[s];
            if (st < best_st) {
                best_st = st;
                best_slot = s;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const int ost = __shfl_xor_sync(0xffffffffu, best_st, o);
            const int oslot = __shfl_xor_sync(0xffffffffu, best_slot, o);
            if (ost < best_st || (ost == best_st && oslot >= 0 && (best_slot < 0 || oslot < best_slot))) {
                best_st = ost;
                best_slot = oslot;
            }
        }
        if (best_slot < 0) continue;   // all pool slots pinned in this window -> overflow fallback
        if (lane == 0) {
            const int old_p = owner_g[best_slot];
            if (old_p >= 0) pmap_g[old_p] = -1;
            owner_g[best_slot] = p;
            pmap_g[p] = best_slot;
            stamp_g[best_slot] = now;
            if (misses < pool_pages) {
                mp_g[misses] = p;
                ms_g[misses] = best_slot;
                ++misses;
            }
        }
        __syncwarp();
    }
    if (lane == 0) miss_count[g] = misses;
}

// Grid: (pool_pages, n_kv), Block: 256. Coalesced uint4 copy of missed 64-token pages into VRAM pool.
__global__ void zha_gather_i8_kernel(kernels::KvInt8 far_q8, int n_kv, int pool_pages,
                                     const int32_t* __restrict__ miss_pages, const int32_t* __restrict__ miss_slots,
                                     const int32_t* __restrict__ miss_count, kernels::KvInt8 pool) {
    const int m = (int) blockIdx.x;
    const int g = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (g >= n_kv || m >= miss_count[g]) return;

    const int p = miss_pages[(size_t) g * pool_pages + m];
    const int slot = miss_slots[(size_t) g * pool_pages + m];

    const size_t dst_page_rows = ((size_t) g * pool_pages + slot) * kZhaPage;
    // 256 threads = 16 threads/row (16 bytes * 16 = 256 B) * 16 rows/step -> 4 steps for 64 rows.
    const int row_in_step = tid >> 4;
    const int col16 = (tid & 15) * 16;
    for (int step = 0; step < 4; ++step) {
        const int j = step * 16 + row_in_step;
        const int64_t src_row = ((int64_t) p * kZhaPage + j) * n_kv + g;
        const size_t dst_row = dst_page_rows + j;
        *reinterpret_cast<uint4*>(pool.k + dst_row * kHd + col16) =
            *reinterpret_cast<const uint4*>(far_q8.k + src_row * kHd + col16);
        *reinterpret_cast<uint4*>(pool.v + dst_row * kHd + col16) =
            *reinterpret_cast<const uint4*>(far_q8.v + src_row * kHd + col16);
    }
    // Scales: 64 rows * 4 uint16_t = 256 values -> 1 per thread.
    const int j = tid >> 2;
    const int s = tid & 3;
    const int64_t src_row = ((int64_t) p * kZhaPage + j) * n_kv + g;
    const size_t dst_row = dst_page_rows + j;
    pool.ks[dst_row * kScalesPerRow + s] = far_q8.ks[src_row * kScalesPerRow + s];
    pool.vs[dst_row * kScalesPerRow + s] = far_q8.vs[src_row * kScalesPerRow + s];
}

// Grid: (kZhaSplits, n_head, n_tok), Block: 128 (4 warps).
// Each warp processes 1 cell at a time across 32 lanes (8 dims/lane).
__global__ void gqa_decode_attn_sparse_i8_kernel(const float* __restrict__ q_rot, kernels::KvInt8 near_q8,
                                                 kernels::KvInt8 far_q8, kernels::KvInt8 pool,
                                                 const int32_t* __restrict__ pmap, const int32_t* __restrict__ built_dev,
                                                 const int32_t* __restrict__ sel_pages,
                                                 const int32_t* __restrict__ sel_counts, int n_head, int n_kv,
                                                 int64_t pos0, const int32_t* __restrict__ pos_dev, int n_tok,
                                                 int64_t kv_resident, int recent_tokens, int pool_pages,
                                                 int max_far_pages, int max_sel_cap, float* __restrict__ part) {
    const int b = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int t = (int) blockIdx.z;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (t >= n_tok || h >= n_head) return;

    const int64_t p0 = resolve_pos0(pos0, pos_dev);
    const int64_t pos_t = p0 + t;
    const int G = n_head / n_kv;
    const int g = h / G;
    const float q_scale = kLog2E * rsqrtf((float) kHd);

    const float* qp = q_rot + ((size_t) t * n_head + h) * kHd + lane * 8;
    const float4 q0 = *reinterpret_cast<const float4*>(qp);
    const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
    const float qv[8] = {q0.x * q_scale, q0.y * q_scale, q0.z * q_scale, q0.w * q_scale,
                         q1.x * q_scale, q1.y * q_scale, q1.z * q_scale, q1.w * q_scale};

    const int64_t res_cells = i64_min(pos_t + 1, kv_resident);
    const int n_res_pages = (int) ((res_cells + kZhaPage - 1) / kZhaPage);

    int n_sel = 0;
    int recent_p0 = 0;
    int64_t tail_cells = 0;
    if (pos_t + 1 > kv_resident) {
        n_sel = sel_counts[(size_t) t * n_head + h];
        recent_p0 = compute_recent_page0(pos_t, kv_resident, recent_tokens);
        const int64_t tail_start = kv_resident + (int64_t) recent_p0 * kZhaPage;
        tail_cells = i64_max(0, pos_t + 1 - tail_start);
    }
    const int n_tail_pages = (int) ((tail_cells + kZhaPage - 1) / kZhaPage);
    const int total_pages = n_res_pages + n_sel + n_tail_pages;

    const int32_t* sel_th = sel_pages + ((size_t) t * n_head + h) * max_sel_cap;
    const int32_t* pmap_g = pmap + (size_t) g * max_far_pages;
    const int built = built_dev ? *built_dev : 0;
    const int scale_idx = lane >> 3;   // 8 lanes * 8 dims = 64 dims per scale

    float rm = kNegInf;
    float rl = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int lp = b; lp < total_pages; lp += kZhaSplits) {
        int n_cells = kZhaPage;
        int mode = 0;   // 0=near, 1=pool, 2=far_mapped
        int64_t base_row = 0;

        if (lp < n_res_pages) {
            const int64_t c0 = (int64_t) lp * kZhaPage;
            n_cells = (int) i64_min((int64_t) kZhaPage, res_cells - c0);
            mode = 0;
            base_row = c0;
        } else if (lp < n_res_pages + n_sel) {
            const int fp = sel_th[lp - n_res_pages];
            const int slot = pmap_g[fp];
            if (slot >= 0) {
                mode = 1;
                base_row = ((int64_t) g * pool_pages + slot) * kZhaPage;
            } else {
                mode = 2;
                base_row = (int64_t) fp * kZhaPage;
            }
        } else {
            const int tp = lp - n_res_pages - n_sel;
            const int fp = recent_p0 + tp;
            n_cells = (int) i64_min((int64_t) kZhaPage, tail_cells - (int64_t) tp * kZhaPage);
            const int slot = (fp < built) ? pmap_g[fp] : -1;
            if (slot >= 0) {
                mode = 1;
                base_row = ((int64_t) g * pool_pages + slot) * kZhaPage;
            } else {
                mode = 2;
                base_row = (int64_t) fp * kZhaPage;
            }
        }

        for (int j = warp; j < n_cells; j += 4) {
            const int8_t* kp = nullptr;
            const int8_t* vp = nullptr;
            float sk = 0.0f, sv = 0.0f;
            if (mode == 1) {
                const size_t r = (size_t) (base_row + j);
                kp = pool.k + r * kHd + lane * 8;
                vp = pool.v + r * kHd + lane * 8;
                sk = __half2float(__ushort_as_half(pool.ks[r * kScalesPerRow + scale_idx]));
                sv = __half2float(__ushort_as_half(pool.vs[r * kScalesPerRow + scale_idx]));
            } else {
                const kernels::KvInt8& q8 = (mode == 0) ? near_q8 : far_q8;
                const int64_t r = (base_row + j) * n_kv + g;
                kp = q8.k + r * kHd + lane * 8;
                vp = q8.v + r * kHd + lane * 8;
                sk = __half2float(__ushort_as_half(q8.ks[r * kScalesPerRow + scale_idx]));
                sv = __half2float(__ushort_as_half(q8.vs[r * kScalesPerRow + scale_idx]));
            }

            int8_t kb[8], vb[8];
            *reinterpret_cast<int2*>(kb) = *reinterpret_cast<const int2*>(kp);
            *reinterpret_cast<int2*>(vb) = *reinterpret_cast<const int2*>(vp);

            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) dot += qv[e] * ((float) kb[e] * sk);
            const float s = warp_sum(dot);

            const float mn = fmaxf(rm, s);
            const float alpha = exp2f(rm - mn);
            const float p_w = exp2f(s - mn);
            rl = rl * alpha + p_w;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = acc[e] * alpha + p_w * ((float) vb[e] * sv);
            rm = mn;
        }
    }

    // Merge the 4 warps in shared memory in fixed warp order 0..3.
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][kHd];
    if (lane == 0) {
        sm_m[warp] = rm;
        sm_l[warp] = rl;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) sm_o[warp][lane * 8 + e] = acc[e];
    __syncthreads();

    // Threads 0..255? Block has 128 threads: each thread merges 2 dims (d = tid, d + 128).
    float m_tot = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float w[4], l_tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = (sm_m[i] <= kNegInf * 0.5f) ? 0.0f : exp2f(sm_m[i] - m_tot);
        l_tot += sm_l[i] * w[i];
    }
    float* out_part = part + (((size_t) t * n_head + h) * kZhaSplits + b) * (kHd + 2);
    if (tid == 0) {
        out_part[0] = m_tot;
        out_part[1] = l_tot;
    }
    for (int d = tid; d < kHd; d += 128) {
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o += sm_o[i][d] * w[i];
        out_part[2 + d] = o;
    }
}

__global__ void gqa_sparse_merge_kernel(const float* __restrict__ part, int n_head, float* __restrict__ out,
                                        const float* __restrict__ gate_q, uint16_t* __restrict__ gated16) {
    const int h = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const float* p = part + ((size_t) t * n_head + h) * kZhaSplits * (kHd + 2);

    float m = kNegInf;
    for (int b = 0; b < kZhaSplits; ++b) m = fmaxf(m, p[(size_t) b * (kHd + 2)]);
    float l = 0.0f, a = 0.0f;
    for (int b = 0; b < kZhaSplits; ++b) {
        const float* pb = p + (size_t) b * (kHd + 2);
        const float w = (pb[0] <= kNegInf * 0.5f) ? 0.0f : exp2f(pb[0] - m);
        l = fmaf(pb[1], w, l);
        a = fmaf(pb[2 + d], w, a);
    }
    const float o = l > 0.0f ? (a / l) : 0.0f;
    const size_t i = ((size_t) t * n_head + h) * kHd + d;
    if (out) out[i] = o;
    if (gated16) {
        const float g = gate_q[((size_t) t * n_head + h) * 2 * kHd + kHd + d];
        gated16[i] = __bfloat16_as_ushort(__float2bfloat16_rn(o / (1.0f + expf(-g))));
    }
}

// ---- K8V4 (INT8 K + FWHT256-rotated Q4_0 V) ------------------------------------------------------------------------

__device__ __forceinline__ void fwht256_warp(float (&reg)[8], int lane) {
    constexpr float kScale = 1.0f / 16.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) reg[i] *= kScale;
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = reg[j];
            const float v2 = __shfl_xor_sync(0xffffffffu, v, h, 32);
            reg[j] = (lane & h) == 0 ? (v + v2) : (v2 - v);
        }
    }
#pragma unroll
    for (int h = 32; h < 256; h <<= 1) {
        const int step = h >> 5;
#pragma unroll
        for (int j = 0; j < 8; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

__device__ __forceinline__ uint16_t q4_group_pack(float x, uint8_t& byte) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) {
            amax = a;
            mval = v;
        }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    int q = __float2int_rz(x * id + 8.5f);
    const uint8_t qc = (uint8_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    const uint8_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = (uint8_t) (qc | (qhi << 4));
    return __half_as_ushort(__float2half_rn(d));
}

// Grid: (n_tok, n_kv), Block: 32 (one warp per (t, head)).
__global__ void k8v4_pack_v_kernel(const float* __restrict__ v_proj, int n_tok, int n_kv, int64_t pos0,
                                   const int32_t* __restrict__ pos_dev, int64_t kv_resident,
                                   uint8_t* __restrict__ near_vq4, uint8_t* __restrict__ far_vq4) {
    const int t = (int) blockIdx.x;
    const int g = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    if (t >= n_tok || g >= n_kv) return;

    const float* src = v_proj + ((size_t) t * n_kv + g) * kHd;
    float reg[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) reg[b] = src[b * 32 + lane];
    fwht256_warp(reg, lane);

    const int64_t c = resolve_pos0(pos0, pos_dev) + t;
    const bool far = (far_vq4 != nullptr) && (c >= kv_resident);
    const int64_t row = (far ? (c - kv_resident) : c) * n_kv + g;
    uint8_t* dst = (far ? far_vq4 : near_vq4) + (size_t) row * kQ4RowBytes;

#pragma unroll
    for (int b = 0; b < 8; ++b) {
        uint8_t byte = 0;
        const uint16_t d = q4_group_pack(reg[b], byte);
        uint8_t* blk = dst + b * 18;
        if (lane == 0) *reinterpret_cast<uint16_t*>(blk) = d;
        if (lane < 16) blk[2 + lane] = byte;
    }
}

// Grid: n_rows, Block: 256 (1 thread per dim; 8 blocks of 32 values per row).
__global__ void k8v4_dequant_v_to_i8_kernel(const uint8_t* __restrict__ src_vq4, int64_t n_rows,
                                            int8_t* __restrict__ dst_v, uint16_t* __restrict__ dst_vs) {
    const int64_t row = (int64_t) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (row >= n_rows) return;

    const int b = d >> 5;
    const int sub = d & 31;
    const uint8_t* blk = src_vq4 + (size_t) row * kQ4RowBytes + b * 18;
    const float sc = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
    const uint8_t packed = blk[2 + (sub & 15)];
    const int q = (sub < 16) ? (packed & 0xF) : (packed >> 4);
    const float val = (float) (q - 8) * sc;

    // Re-quantize to INT8 per 64 values (two adjacent 32-value blocks share 1 scale).
    __shared__ float sm_max[8];
    float amax = fabsf(val);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (sub == 0) sm_max[b] = amax;
    __syncthreads();

    const int pair = b & ~1;
    const float gmax = fmaxf(sm_max[pair], sm_max[pair + 1]);
    const __half hs = __float2half_rn(gmax / 127.0f);
    const float fsc = __half2float(hs);
    const float qv = fsc > 0.0f ? rintf(val / fsc) : 0.0f;
    dst_v[(size_t) row * kHd + d] = (int8_t) fmaxf(-127.0f, fminf(127.0f, qv));
    if ((d & 63) == 0) dst_vs[(size_t) row * kScalesPerRow + (d >> 6)] = __half_as_ushort(hs);
}

// Grid: n_rows, Block: 32 (one warp per 256-dim row).
__global__ void k8v4_inv_fwht256_inplace_kernel(float* __restrict__ x, int64_t n_rows) {
    const int64_t row = (int64_t) blockIdx.x;
    const int lane = (int) threadIdx.x;
    if (row >= n_rows) return;
    float* p = x + (size_t) row * kHd;
    float reg[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) reg[b] = p[b * 32 + lane];
    fwht256_warp(reg, lane);
#pragma unroll
    for (int b = 0; b < 8; ++b) p[b * 32 + lane] = reg[b];
}

// Grid: (pool_pages, n_kv), Block: 256. Coalesced copy of missed 64-token K8V4 pages.
__global__ void zha_gather_k8v4_kernel(kernels::KvInt8 far_k8, const uint8_t* __restrict__ far_vq4, int n_kv,
                                       int pool_pages, const int32_t* __restrict__ miss_pages,
                                       const int32_t* __restrict__ miss_slots, const int32_t* __restrict__ miss_count,
                                       kernels::KvInt8 pool_k8, uint8_t* __restrict__ pool_vq4) {
    const int m = (int) blockIdx.x;
    const int g = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (g >= n_kv || m >= miss_count[g]) return;

    const int p = miss_pages[(size_t) g * pool_pages + m];
    const int slot = miss_slots[(size_t) g * pool_pages + m];
    const size_t dst_page_rows = ((size_t) g * pool_pages + slot) * kZhaPage;

    // INT8 K: 64 rows * 256 B -> 4 steps of 16 rows * 16 uint4s
    const int row_in_step = tid >> 4;
    const int col16 = (tid & 15) * 16;
    for (int step = 0; step < 4; ++step) {
        const int j = step * 16 + row_in_step;
        const int64_t src_row = ((int64_t) p * kZhaPage + j) * n_kv + g;
        const size_t dst_row = dst_page_rows + j;
        *reinterpret_cast<uint4*>(pool_k8.k + dst_row * kHd + col16) =
            *reinterpret_cast<const uint4*>(far_k8.k + src_row * kHd + col16);
    }
    // Ks: 64 rows * 4 uint16_t = 256 -> 1 per thread
    const int j_s = tid >> 2;
    const int s_s = tid & 3;
    const int64_t src_srow = ((int64_t) p * kZhaPage + j_s) * n_kv + g;
    pool_k8.ks[(dst_page_rows + j_s) * kScalesPerRow + s_s] = far_k8.ks[src_srow * kScalesPerRow + s_s];

    // Q4_0 V: 64 rows * 144 B = 9,216 B = 576 uint4s (144 B = 9 uint4s per row -> 256 threads handle 256 uint4s/iter)
    // Wait: far_vq4 rows are strided by n_kv, so copy per row: 9 uint4s per row * 64 rows = 576 uint4s!
    for (int idx = tid; idx < kZhaPage * 9; idx += 256) {
        const int j = idx / 9;
        const int u = idx - j * 9;
        const int64_t src_row = ((int64_t) p * kZhaPage + j) * n_kv + g;
        const size_t dst_row = dst_page_rows + j;
        *reinterpret_cast<uint4*>(pool_vq4 + dst_row * kQ4RowBytes + u * 16) =
            *reinterpret_cast<const uint4*>(far_vq4 + src_row * kQ4RowBytes + u * 16);
    }
}

// Grid: (kZhaSplits, n_head, n_tok), Block: 128 (4 warps).
// Each lane holds strided dims `b * 32 + lane` (b = 0..7) so Q4_0 V blocks map 1:1 to `acc[b]`.
__global__ void gqa_decode_attn_sparse_k8v4_kernel(
    const float* __restrict__ q_rot, kernels::KvInt8 near_k8, const uint8_t* __restrict__ near_vq4,
    kernels::KvInt8 far_k8, const uint8_t* __restrict__ far_vq4, kernels::KvInt8 pool_k8,
    const uint8_t* __restrict__ pool_vq4, const int32_t* __restrict__ pmap, const int32_t* __restrict__ built_dev,
    const int32_t* __restrict__ sel_pages, const int32_t* __restrict__ sel_counts, int n_head, int n_kv, int64_t pos0,
    const int32_t* __restrict__ pos_dev, int n_tok, int64_t kv_resident, int recent_tokens, int pool_pages,
    int max_far_pages, int max_sel_cap, bool exact, float* __restrict__ part) {
    const int b = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int t = (int) blockIdx.z;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (t >= n_tok || h >= n_head) return;

    const int64_t p0 = resolve_pos0(pos0, pos_dev);
    const int64_t pos_t = p0 + t;
    const int G = n_head / n_kv;
    const int g = h / G;
    const float q_scale = kLog2E * rsqrtf((float) kHd);

    const float* qp = q_rot + ((size_t) t * n_head + h) * kHd;
    float qv[8];
#pragma unroll
    for (int blk = 0; blk < 8; ++blk) qv[blk] = qp[blk * 32 + lane] * q_scale;

    const int64_t res_cells = i64_min(pos_t + 1, kv_resident);
    const int n_res_pages = (int) ((res_cells + kZhaPage - 1) / kZhaPage);

    int n_sel = 0;
    int recent_p0 = 0;
    int64_t tail_cells = 0;
    if (pos_t + 1 > kv_resident) {
        if (exact) {
            recent_p0 = 0;
            tail_cells = pos_t + 1 - kv_resident;
        } else {
            n_sel = sel_counts[(size_t) t * n_head + h];
            recent_p0 = compute_recent_page0(pos_t, kv_resident, recent_tokens);
            const int64_t tail_start = kv_resident + (int64_t) recent_p0 * kZhaPage;
            tail_cells = i64_max(0, pos_t + 1 - tail_start);
        }
    }
    const int n_tail_pages = (int) ((tail_cells + kZhaPage - 1) / kZhaPage);
    const int total_pages = n_res_pages + n_sel + n_tail_pages;

    const int32_t* sel_th = (!exact && sel_pages) ? (sel_pages + ((size_t) t * n_head + h) * max_sel_cap) : nullptr;
    const int32_t* pmap_g = (!exact && pmap) ? (pmap + (size_t) g * max_far_pages) : nullptr;
    const int built = (!exact && built_dev) ? *built_dev : 0;

    float rm = kNegInf;
    float rl = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int lp = b; lp < total_pages; lp += kZhaSplits) {
        int n_cells = kZhaPage;
        int mode = 0;
        int64_t base_row = 0;

        if (lp < n_res_pages) {
            const int64_t c0 = (int64_t) lp * kZhaPage;
            n_cells = (int) i64_min((int64_t) kZhaPage, res_cells - c0);
            mode = 0;
            base_row = c0;
        } else if (lp < n_res_pages + n_sel) {
            const int fp = sel_th[lp - n_res_pages];
            const int slot = pmap_g[fp];
            if (slot >= 0) {
                mode = 1;
                base_row = ((int64_t) g * pool_pages + slot) * kZhaPage;
            } else {
                mode = 2;
                base_row = (int64_t) fp * kZhaPage;
            }
        } else {
            const int tp = lp - n_res_pages - n_sel;
            const int fp = recent_p0 + tp;
            n_cells = (int) i64_min((int64_t) kZhaPage, tail_cells - (int64_t) tp * kZhaPage);
            const int slot = (!exact && fp < built) ? pmap_g[fp] : -1;
            if (slot >= 0) {
                mode = 1;
                base_row = ((int64_t) g * pool_pages + slot) * kZhaPage;
            } else {
                mode = 2;
                base_row = (int64_t) fp * kZhaPage;
            }
        }

        for (int j = warp; j < n_cells; j += 4) {
            const int8_t* kp = nullptr;
            const uint16_t* ksp = nullptr;
            const uint8_t* vp = nullptr;
            if (mode == 1) {
                const size_t r = (size_t) (base_row + j);
                kp = pool_k8.k + r * kHd;
                ksp = pool_k8.ks + r * kScalesPerRow;
                vp = pool_vq4 + r * kQ4RowBytes;
            } else {
                const kernels::KvInt8& k8 = (mode == 0) ? near_k8 : far_k8;
                const uint8_t* vq = (mode == 0) ? near_vq4 : far_vq4;
                const int64_t r = (base_row + j) * n_kv + g;
                kp = k8.k + r * kHd;
                ksp = k8.ks + r * kScalesPerRow;
                vp = vq + (size_t) r * kQ4RowBytes;
            }

            float k_sc[4];
#pragma unroll
            for (int si = 0; si < 4; ++si) k_sc[si] = __half2float(__ushort_as_half(ksp[si]));

            float dot = 0.0f;
#pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                dot += qv[blk] * ((float) kp[blk * 32 + lane] * k_sc[blk >> 1]);
            }
            const float s = warp_sum(dot);

            const float mn = fmaxf(rm, s);
            const float alpha = exp2f(rm - mn);
            const float p_w = exp2f(s - mn);
            rl = rl * alpha + p_w;

            const int sub_q = lane & 15;
            const bool hi = lane >= 16;
#pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                const uint8_t* bptr = vp + blk * 18;
                const float dv = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bptr)));
                const uint8_t packed = bptr[2 + sub_q];
                const int q = hi ? (packed >> 4) : (packed & 0xF);
                acc[blk] = acc[blk] * alpha + p_w * ((float) (q - 8) * dv);
            }
            rm = mn;
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][kHd];
    if (lane == 0) {
        sm_m[warp] = rm;
        sm_l[warp] = rl;
    }
#pragma unroll
    for (int blk = 0; blk < 8; ++blk) sm_o[warp][blk * 32 + lane] = acc[blk];
    __syncthreads();

    float m_tot = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float w[4], l_tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = (sm_m[i] <= kNegInf * 0.5f) ? 0.0f : exp2f(sm_m[i] - m_tot);
        l_tot += sm_l[i] * w[i];
    }
    float* out_part = part + (((size_t) t * n_head + h) * kZhaSplits + b) * (kHd + 2);
    if (tid == 0) {
        out_part[0] = m_tot;
        out_part[1] = l_tot;
    }
    for (int d = tid; d < kHd; d += 128) {
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o += sm_o[i][d] * w[i];
        out_part[2 + d] = o;
    }
}

// Grid: (n_head, n_tok), Block: 32 (one warp per (h, t)). Merges splits, inverts FWHT256, and applies gate.
__global__ void gqa_sparse_merge_k8v4_kernel(const float* __restrict__ part, int n_head, float* __restrict__ out,
                                             const float* __restrict__ gate_q, uint16_t* __restrict__ gated16) {
    const int h = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    const float* p = part + ((size_t) t * n_head + h) * kZhaSplits * (kHd + 2);

    float m = kNegInf;
    for (int b = 0; b < kZhaSplits; ++b) m = fmaxf(m, p[(size_t) b * (kHd + 2)]);
    float l = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < kZhaSplits; ++b) {
        const float* pb = p + (size_t) b * (kHd + 2);
        const float w = (pb[0] <= kNegInf * 0.5f) ? 0.0f : exp2f(pb[0] - m);
        l = fmaf(pb[1], w, l);
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) acc[blk] = fmaf(pb[2 + blk * 32 + lane], w, acc[blk]);
    }
    const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int blk = 0; blk < 8; ++blk) acc[blk] *= inv_l;

    fwht256_warp(acc, lane);

    const size_t base = ((size_t) t * n_head + h) * kHd;
    const size_t gbase = ((size_t) t * n_head + h) * 2 * kHd + kHd;
#pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        const int d = blk * 32 + lane;
        const float o = acc[blk];
        if (out) out[base + d] = o;
        if (gated16) {
            const float g = gate_q[gbase + d];
            gated16[base + d] = __bfloat16_as_ushort(__float2bfloat16_rn(o / (1.0f + expf(-g))));
        }
    }
}

}  // namespace

uint64_t zha_vram_bytes(int64_t max_far_cells, int n_trunk_attn, int n_head, int n_kv, int max_win, int pool_pages,
                        int max_sel_cap, bool v_q4) {
    const int64_t max_far_pages = std::max<int64_t>(1, (max_far_cells + kZhaPage - 1) / kZhaPage);
    const uint64_t sum_per_layer = 2ull * (uint64_t) n_kv * (uint64_t) max_far_pages * kHd * sizeof(uint16_t);
    const uint64_t pool_elems = (uint64_t) n_kv * (uint64_t) pool_pages * kZhaPage * kHd;
    const uint64_t k_pool = kernels::kv_code_bytes(pool_elems, false) + kernels::kv_scale_bytes(pool_elems, false);
    const uint64_t v_pool = v_q4 ? ((uint64_t) n_kv * (uint64_t) pool_pages * kZhaPage * kQ4RowBytes) : k_pool;
    const uint64_t pool_per_layer = k_pool + v_pool;
    const uint64_t meta_per_layer =
        (2ull * (uint64_t) n_kv * (uint64_t) pool_pages + (uint64_t) n_kv * (uint64_t) max_far_pages +
         (uint64_t) n_kv + 1ull) *
        sizeof(int32_t);
    const uint64_t layers_bytes = (uint64_t) n_trunk_attn * (sum_per_layer + pool_per_layer + meta_per_layer);

    const uint64_t work_bytes =
        (uint64_t) max_win * (uint64_t) n_head * (uint64_t) max_far_pages * sizeof(float) +
        (uint64_t) max_win * (uint64_t) n_head * (uint64_t) max_sel_cap * sizeof(int32_t) +
        (uint64_t) max_win * (uint64_t) n_head * sizeof(int32_t) +
        (uint64_t) n_kv * (uint64_t) max_far_pages * sizeof(int32_t) +
        (uint64_t) n_kv * sizeof(int32_t) +
        2ull * (uint64_t) n_kv * (uint64_t) pool_pages * sizeof(int32_t) +
        (uint64_t) n_kv * sizeof(int32_t) +
        (uint64_t) n_kv * (uint64_t) max_far_pages * sizeof(uint32_t) +
        (uint64_t) max_win * (uint64_t) n_head * kZhaSplits * (kHd + 2) * sizeof(float);
    return layers_bytes + work_bytes;
}

void zha_build_minmax_i8(kernels::KvInt8 src_q8, int64_t src_row_offset, int page0, int n_pages, int n_kv,
                         int max_far_pages, uint16_t* k_min, uint16_t* k_max, int32_t* built_dev, void* stream) {
    if (n_pages <= 0) return;
    zha_build_minmax_i8_kernel<<<dim3((unsigned) n_pages, (unsigned) n_kv), 256, 0, cs(stream)>>>(
        src_q8, src_row_offset, page0, n_pages, n_kv, max_far_pages, k_min, k_max, built_dev);
    check("zha_build_minmax_i8");
}

void zha_cache_clear(ZhaLayer& layer, int n_kv, int max_far_pages, int pool_pages, bool reset_built, void* stream) {
    const cudaStream_t st = cs(stream);
    const size_t pool_n = (size_t) n_kv * (size_t) pool_pages;
    const size_t map_n = (size_t) n_kv * (size_t) max_far_pages;
    zha_fill_i32_kernel<<<(unsigned) ((pool_n + 255) / 256), 256, 0, st>>>(layer.owner, pool_n, -1);
    zha_fill_i32_kernel<<<(unsigned) ((map_n + 255) / 256), 256, 0, st>>>(layer.pmap, map_n, -1);
    cudaMemsetAsync(layer.stamp, 0, pool_n * sizeof(int32_t), st);
    cudaMemsetAsync(layer.clock_dev, 0, (size_t) n_kv * sizeof(int32_t), st);
    if (reset_built) {
        cudaMemsetAsync(layer.built_dev, 0, sizeof(int32_t), st);
        layer.built_host = 0;
    }
    check("zha_cache_clear");
}

void zha_invalidate_pages(ZhaLayer& layer, int from_page, int n_kv, int max_far_pages, int pool_pages, void* stream) {
    const int fp = std::max(0, from_page);
    zha_invalidate_kernel<<<(unsigned) n_kv, 256, 0, cs(stream)>>>(fp, n_kv, max_far_pages, pool_pages, layer.owner,
                                                                   layer.pmap, layer.built_dev);
    layer.built_host = std::min(layer.built_host, fp);
    check("zha_invalidate_pages");
}

void zha_score_minmax(const float* q_rot, const uint16_t* k_min, const uint16_t* k_max, int n_tok, int n_head, int n_kv,
                      int max_far_pages, int64_t pos0, const int32_t* pos_dev, int64_t kv_resident, int recent_tokens,
                      const int32_t* built_dev, float* scores, void* stream) {
    const int pg = (max_far_pages + 7) / 8;
    zha_score_minmax_kernel<<<dim3((unsigned) pg, (unsigned) n_head, (unsigned) n_tok), 256, 0, cs(stream)>>>(
        q_rot, k_min, k_max, n_tok, n_head, n_kv, max_far_pages, pos0, pos_dev, kv_resident, recent_tokens, built_dev,
        scores);
    check("zha_score_minmax");
}

void zha_select_topk_per_head(const float* scores, int n_tok, int n_head, int n_kv, int max_far_pages, int64_t pos0,
                              const int32_t* pos_dev, int64_t kv_resident, int recent_tokens, const int32_t* built_dev,
                              int top_k, int max_sel_cap, int32_t* sel_pages, int32_t* sel_counts, uint32_t* page_seen,
                              int32_t* unique_pages, int32_t* unique_count, void* stream) {
    const cudaStream_t st = cs(stream);
    cudaMemsetAsync(page_seen, 0, (size_t) n_kv * (size_t) max_far_pages * sizeof(uint32_t), st);
    cudaMemsetAsync(unique_count, 0, (size_t) n_kv * sizeof(int32_t), st);
    zha_select_topk_kernel<<<dim3((unsigned) n_head, (unsigned) n_tok), 256, 0, st>>>(
        scores, n_tok, n_head, n_kv, max_far_pages, pos0, pos_dev, kv_resident, recent_tokens, built_dev, top_k,
        max_sel_cap, sel_pages, sel_counts, page_seen, unique_pages, unique_count);
    check("zha_select_topk_per_head");
}

void zha_cache_assign_lru(const int32_t* unique_pages, const int32_t* unique_count, int n_kv, int max_far_pages,
                          int pool_pages, int32_t* owner, int32_t* stamp, int32_t* pmap, int32_t* clock_dev,
                          int32_t* miss_pages, int32_t* miss_slots, int32_t* miss_count, void* stream) {
    zha_cache_assign_lru_kernel<<<(unsigned) n_kv, 32, 0, cs(stream)>>>(
        unique_pages, unique_count, n_kv, max_far_pages, pool_pages, owner, stamp, pmap, clock_dev, miss_pages,
        miss_slots, miss_count);
    check("zha_cache_assign_lru");
}

void zha_gather_i8(kernels::KvInt8 far_q8, int n_kv, int pool_pages, const int32_t* miss_pages,
                   const int32_t* miss_slots, const int32_t* miss_count, kernels::KvInt8 pool, void* stream) {
    if (pool_pages <= 0) return;
    zha_gather_i8_kernel<<<dim3((unsigned) pool_pages, (unsigned) n_kv), 256, 0, cs(stream)>>>(
        far_q8, n_kv, pool_pages, miss_pages, miss_slots, miss_count, pool);
    check("zha_gather_i8");
}

void gqa_decode_attn_sparse_i8(const float* q_rot, kernels::KvInt8 near_q8, kernels::KvInt8 far_q8,
                               const ZhaLayer& zlayer, const ZhaWork& wk, int n_head, int n_kv, int64_t pos0,
                               const int32_t* pos_dev, int n_tok, int64_t kv_resident, int recent_tokens, int pool_pages,
                               int max_far_pages, int max_sel_cap, const float* gate_q, uint16_t* gated16, float* out,
                               void* stream) {
    const cudaStream_t st = cs(stream);
    gqa_decode_attn_sparse_i8_kernel<<<dim3((unsigned) kZhaSplits, (unsigned) n_head, (unsigned) n_tok), 128, 0, st>>>(
        q_rot, near_q8, far_q8, zlayer.pool, zlayer.pmap, zlayer.built_dev, wk.sel_pages, wk.sel_counts, n_head, n_kv,
        pos0, pos_dev, n_tok, kv_resident, recent_tokens, pool_pages, max_far_pages, max_sel_cap, wk.part);
    gqa_sparse_merge_kernel<<<dim3((unsigned) n_head, (unsigned) n_tok), kHd, 0, st>>>(
        wk.part, n_head, out, gate_q, gated16);
    check("gqa_decode_attn_sparse_i8");
}

void k8v4_pack_v(const float* v_proj, int n_tok, int n_kv, int64_t pos0, const int32_t* pos_dev, int64_t kv_resident,
                 uint8_t* near_vq4, uint8_t* far_vq4, void* stream) {
    if (n_tok <= 0) return;
    k8v4_pack_v_kernel<<<dim3((unsigned) n_tok, (unsigned) n_kv), 32, 0, cs(stream)>>>(
        v_proj, n_tok, n_kv, pos0, pos_dev, kv_resident, near_vq4, far_vq4);
    check("k8v4_pack_v");
}

void k8v4_dequant_v_to_i8(const uint8_t* src_vq4, int64_t n_rows, int8_t* dst_v, uint16_t* dst_vs, void* stream) {
    if (n_rows <= 0) return;
    k8v4_dequant_v_to_i8_kernel<<<(unsigned) n_rows, kHd, 0, cs(stream)>>>(src_vq4, n_rows, dst_v, dst_vs);
    check("k8v4_dequant_v_to_i8");
}

void k8v4_inv_fwht256_inplace(float* x, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    k8v4_inv_fwht256_inplace_kernel<<<(unsigned) n_rows, 32, 0, cs(stream)>>>(x, n_rows);
    check("k8v4_inv_fwht256_inplace");
}

void zha_gather_k8v4(kernels::KvInt8 far_k8, const uint8_t* far_vq4, int n_kv, int pool_pages,
                     const int32_t* miss_pages, const int32_t* miss_slots, const int32_t* miss_count,
                     kernels::KvInt8 pool_k8, uint8_t* pool_vq4, void* stream) {
    if (pool_pages <= 0) return;
    zha_gather_k8v4_kernel<<<dim3((unsigned) pool_pages, (unsigned) n_kv), 256, 0, cs(stream)>>>(
        far_k8, far_vq4, n_kv, pool_pages, miss_pages, miss_slots, miss_count, pool_k8, pool_vq4);
    check("zha_gather_k8v4");
}

void gqa_decode_attn_sparse_k8v4(const float* q_rot, kernels::KvInt8 near_k8, const uint8_t* near_vq4,
                                 kernels::KvInt8 far_k8, const uint8_t* far_vq4, const ZhaLayer& zlayer,
                                 const ZhaWork& wk, int n_head, int n_kv, int64_t pos0, const int32_t* pos_dev,
                                 int n_tok, int64_t kv_resident, int recent_tokens, int pool_pages, int max_far_pages,
                                 int max_sel_cap, bool exact, const float* gate_q, uint16_t* gated16, float* out,
                                 void* stream) {
    const cudaStream_t st = cs(stream);
    gqa_decode_attn_sparse_k8v4_kernel<<<dim3((unsigned) kZhaSplits, (unsigned) n_head, (unsigned) n_tok), 128, 0, st>>>(
        q_rot, near_k8, near_vq4, far_k8, far_vq4, zlayer.pool, zlayer.pool_vq4, zlayer.pmap, zlayer.built_dev,
        wk.sel_pages, wk.sel_counts, n_head, n_kv, pos0, pos_dev, n_tok, kv_resident, recent_tokens, pool_pages,
        max_far_pages, max_sel_cap, exact, wk.part);
    gqa_sparse_merge_k8v4_kernel<<<dim3((unsigned) n_head, (unsigned) n_tok), 32, 0, st>>>(
        wk.part, n_head, out, gate_q, gated16);
    check("gqa_decode_attn_sparse_k8v4");
}

}  // namespace basalt::models::qwen35moe
