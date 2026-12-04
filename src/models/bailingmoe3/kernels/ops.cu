// src/models/bailingmoe3/kernels/ops.cu - norms, clamped SwiGLU, group-limited sigmoid router, MoE combine, and helpers.
#include "basalt/models/bailingmoe3/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

__global__ void __launch_bounds__(256) rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                         float* __restrict__ y, int dim, float eps) {
    __shared__ float smem[8];
    const int r = blockIdx.x;
    const float* xr = x + (size_t) r * dim;
    float* yr = y + (size_t) r * dim;
    float ss = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / (float) dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

__global__ void __launch_bounds__(256) add_residual_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                                             float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = a[i] + b[i];
}

__global__ void __launch_bounds__(256) swiglu_clamped_kernel(const float* __restrict__ gate,
                                                               const float* __restrict__ up, float* __restrict__ out,
                                                               int64_t n, float limit) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float g = gate[i];
        float sg = g / (1.0f + expf(-g));
        float u = up[i];
        if (limit > 0.f) {
            sg = fminf(sg, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        out[i] = sg * u;
    }
}

__global__ void __launch_bounds__(256) swiglu_split_clamped_kernel(const float* __restrict__ gu,
                                                                     float* __restrict__ out, int64_t n, int n_ff,
                                                                     float limit) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / n_ff;
        const int64_t j = i - r * n_ff;
        const float* row = gu + r * (2 * (int64_t) n_ff);
        const float g = row[j];
        float sg = g / (1.0f + expf(-g));
        float u = row[n_ff + j];
        if (limit > 0.f) {
            sg = fminf(sg, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        out[i] = sg * u;
    }
}

__global__ void __launch_bounds__(256) mla_gate_mul_kernel(float* __restrict__ attn_out,
                                                             const float* __restrict__ gate_logits, int rows,
                                                             int n_heads, int head_dim) {
    const int64_t total = (int64_t) rows * n_heads * head_dim;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int th = (int) (idx / head_dim);
        const float g = 1.0f / (1.0f + expf(-gate_logits[th]));
        attn_out[idx] *= g;
    }
}

// One block per token row (max 1024 experts). Exact group-limited sigmoid routing.
__global__ void __launch_bounds__(512)
group_router_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                    kernels::ResidentTabs held, int n_expert, int top_k, int n_group,
                    int topk_group, float scale, int32_t* __restrict__ ids, float* __restrict__ weights,
                    float prior_lambda) {
    __shared__ float s_score[1024];
    __shared__ float s_route[1024];
    __shared__ float s_route_biased[1024];
    __shared__ float s_grp[64];
    __shared__ uint8_t s_keep[64];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row_l = logits + (size_t) r * n_expert;

    for (int e = tid; e < n_expert; e += blockDim.x) {
        const float lv = row_l[e];
        const float sc_raw = 1.0f / (1.0f + expf(-lv));
        const float sc = isnan(sc_raw) ? 0.0f : sc_raw;
        const float b = bias ? bias[e] : 0.0f;
        const float pr = (prior_lambda != 0.0f && held.held(e)) ? prior_lambda : 0.0f;
        const float sr = sc + b;
        const float srb = sr + pr;
        s_score[e] = sc;
        s_route[e] = isnan(sr) ? -1e30f : sr;
        s_route_biased[e] = isnan(srb) ? -1e30f : srb;
    }
    __syncthreads();

    if (tid == 0) {
        const int per_grp = n_expert / n_group;
        for (int g = 0; g < n_group; ++g) {
            float m1 = -1e30f, m2 = -1e30f;
            for (int i = 0; i < per_grp; ++i) {
                const float v = s_route[g * per_grp + i];
                if (v > m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
            }
            s_grp[g] = m1 + m2;
            s_keep[g] = 0;
        }
        for (int pick = 0; pick < topk_group; ++pick) {
            int best_g = -1;
            float best_v = -1e35f;
            for (int g = 0; g < n_group; ++g) {
                if (s_keep[g]) continue;
                if (s_grp[g] > best_v) { best_v = s_grp[g]; best_g = g; }
            }
            if (best_g >= 0) s_keep[best_g] = 1;
        }
        int32_t* row_ids = ids + (size_t) r * top_k;
        float* row_w = weights + (size_t) r * top_k;
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = -1;
            float best_v = -1e35f;
            for (int g = 0; g < n_group; ++g) {
                if (!s_keep[g]) continue;
                for (int i = 0; i < per_grp; ++i) {
                    const int e = g * per_grp + i;
                    bool taken = false;
                    for (int p = 0; p < k; ++p)
                        if (row_ids[p] == e) { taken = true; break; }
                    if (taken) continue;
                    const float v = s_route_biased[e];
                    if (v > best_v) { best_v = v; best_e = e; }
                }
            }
            if (best_e < 0) best_e = k;
            row_ids[k] = best_e;
            row_w[k] = s_score[best_e];
            sum += row_w[k];
        }
        const float inv = scale / (sum + 1e-20f);
        for (int k = 0; k < top_k; ++k) row_w[k] *= inv;
    }
}

__global__ void __launch_bounds__(256)
moe_combine_kernel(const float* __restrict__ routed, const float* __restrict__ weights,
                   const float* __restrict__ shared, const float* __restrict__ residual,
                   float* __restrict__ out, int rows, int top_k, int n_embd) {
    const int64_t total = (int64_t) rows * n_embd;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int r = (int) (idx / n_embd);
        const int c = (int) (idx % n_embd);
        float acc = (shared ? shared[idx] : 0.0f) + (residual ? residual[idx] : 0.0f);
        const float* rw = weights + (size_t) r * top_k;
        for (int k = 0; k < top_k; ++k) {
            const float wk = rw[k];
            if (wk != 0.0f) acc = fmaf(wk, routed[((size_t) r * top_k + k) * n_embd + c], acc);
        }
        out[idx] = acc;
    }
}

__global__ void __launch_bounds__(256)
moe_combine_mapped_kernel(const float* __restrict__ pair_rows, const int32_t* __restrict__ pair_map,
                          const float* __restrict__ weights, const float* __restrict__ shared,
                          const float* __restrict__ residual, float* __restrict__ out, int rows, int top_k, int n_embd) {
    const int64_t total = (int64_t) rows * n_embd;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int r = (int) (idx / n_embd);
        const int c = (int) (idx % n_embd);
        float acc = (shared ? shared[idx] : 0.0f) + (residual ? residual[idx] : 0.0f);
        const float* rw = weights + (size_t) r * top_k;
        const int32_t* pm = pair_map + (size_t) r * top_k;
        for (int k = 0; k < top_k; ++k) {
            const float wk = rw[k];
            if (wk != 0.0f) acc = fmaf(wk, pair_rows[(size_t) pm[k] * n_embd + c], acc);
        }
        out[idx] = acc;
    }
}

__global__ void __launch_bounds__(256) f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = __float2half_rn(src[i]);
}

__global__ void __launch_bounds__(256) f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = __half2float(src[i]);
}

}  // namespace

void rms_norm_f32(const float* x, const float* w, float* y, int rows, int dim, float eps, void* stream) {
    if (rows <= 0) return;
    rms_norm_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(x, w, y, dim, eps);
    check("rms_norm_f32");
}

void add_residual_f32(const float* a, const float* b, float* y, int64_t count, void* stream) {
    if (count <= 0) return;
    const int blocks = (int) std::min<int64_t>(4096, (count + 255) / 256);
    add_residual_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(a, b, y, count);
    check("add_residual_f32");
}

void swiglu_clamped_f32(const float* gate, const float* up, float* out, int rows, int n_ff, float limit, void* stream) {
    const int64_t n = (int64_t) rows * n_ff;
    if (n <= 0) return;
    const int blocks = (int) std::min<int64_t>(4096, (n + 255) / 256);
    swiglu_clamped_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(gate, up, out, n, limit);
    check("swiglu_clamped_f32");
}

void swiglu_split_clamped_f32(const float* gu, float* out, int rows, int n_ff, float limit, void* stream) {
    const int64_t n = (int64_t) rows * n_ff;
    if (n <= 0) return;
    const int blocks = (int) std::min<int64_t>(4096, (n + 255) / 256);
    swiglu_split_clamped_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(gu, out, n, n_ff, limit);
    check("swiglu_split_clamped_f32");
}

void mla_gate_mul_f32(float* attn_out, const float* gate_logits, int rows, int n_heads, int head_dim, void* stream) {
    const int64_t n = (int64_t) rows * n_heads * head_dim;
    if (n <= 0) return;
    const int blocks = (int) std::min<int64_t>(4096, (n + 255) / 256);
    mla_gate_mul_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(attn_out, gate_logits, rows, n_heads, head_dim);
    check("mla_gate_mul_f32");
}

void group_router_select_f32(const float* logits, const float* bias, const kernels::ResidentTabs& held, int rows,
                             int n_expert, int top_k, int n_group, int topk_group, float scale, int32_t* ids,
                             float* weights, float prior_lambda, void* stream) {
    if (rows <= 0) return;
    if (n_expert > 1024 || n_group > 64 || n_expert % n_group != 0)
        throw std::runtime_error("bailingmoe3: router geometry out of range");
    group_router_kernel<<<rows, 512, 0, (cudaStream_t) stream>>>(logits, bias, held, n_expert, top_k, n_group,
                                                                 topk_group, scale, ids, weights, prior_lambda);
    check("group_router_select_f32");
}

void moe_combine_f32(const float* routed_rows, const float* weights, const float* shared, const float* residual,
                     float* out, int rows, int top_k, int n_embd, void* stream) {
    const int64_t n = (int64_t) rows * n_embd;
    if (n <= 0) return;
    const int blocks = (int) std::min<int64_t>(4096, (n + 255) / 256);
    moe_combine_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(routed_rows, weights, shared, residual, out, rows,
                                                                top_k, n_embd);
    check("moe_combine_f32");
}

void moe_combine_mapped_f32(const float* pair_rows, const int32_t* pair_map, const float* weights, const float* shared,
                            const float* residual, float* out, int rows, int top_k, int n_embd, void* stream) {
    const int64_t n = (int64_t) rows * n_embd;
    if (n <= 0) return;
    const int blocks = (int) std::min<int64_t>(4096, (n + 255) / 256);
    moe_combine_mapped_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(pair_rows, pair_map, weights, shared, residual,
                                                                       out, rows, top_k, n_embd);
    check("moe_combine_mapped_f32");
}

__global__ void __launch_bounds__(256)
moe_scatter_add_kernel(const float* __restrict__ plan_out, const int32_t* __restrict__ plan_pairs,
                       const float* __restrict__ weights, float* __restrict__ dst, int n_rows, int top_k,
                       int n_embd) {
    const int64_t total = (int64_t) n_rows * n_embd;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int i = (int) (idx / n_embd);
        const int c = (int) (idx % n_embd);
        const int32_t p = plan_pairs[i];
        const float w = weights[p];
        if (w != 0.0f) {
            const int tok = p / top_k;
            atomicAdd(&dst[(size_t) tok * n_embd + c], plan_out[idx] * w);
        }
    }
}

void moe_scatter_add_f32(const float* plan_out, const int32_t* plan_pairs, const float* weights, float* dst,
                         int n_rows, int top_k, int n_embd, void* stream) {
    const int64_t n = (int64_t) n_rows * n_embd;
    if (n <= 0) return;
    const int blocks = (int) std::min<int64_t>(4096, (n + 255) / 256);
    moe_scatter_add_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(plan_out, plan_pairs, weights, dst, n_rows, top_k,
                                                                    n_embd);
    check("moe_scatter_add_f32");
}

void f32_to_f16(const float* src, void* dst, int64_t count, void* stream) {
    if (count <= 0) return;
    const int blocks = (int) std::min<int64_t>(4096, (count + 255) / 256);
    f32_to_f16_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(src, reinterpret_cast<__half*>(dst), count);
    check("f32_to_f16");
}

void f16_to_f32(const void* src, float* dst, int64_t count, void* stream) {
    if (count <= 0) return;
    const int blocks = (int) std::min<int64_t>(4096, (count + 255) / 256);
    f16_to_f32_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __half*>(src), dst, count);
    check("f16_to_f32");
}

namespace {

__global__ void __launch_bounds__(256)
mtp_concat_norm_kernel(const float* __restrict__ emb, const float* __restrict__ hid,
                       const float* __restrict__ enorm_w, const float* __restrict__ hnorm_w,
                       float* __restrict__ cat_out, int dim, float eps) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* er = emb + (size_t) r * dim;
    const float* hr = hid + (size_t) r * dim;
    float* out = cat_out + (size_t) r * 2 * dim;

    float es = 0.0f, hs = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float ev = er[i];
        const float hv = hr[i];
        es += ev * ev;
        hs += hv * hv;
    }
    __shared__ float s_e[8], s_h[8];
    const int lane = tid & 31, warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        es += __shfl_xor_sync(0xffffffffu, es, off);
        hs += __shfl_xor_sync(0xffffffffu, hs, off);
    }
    if (lane == 0) {
        s_e[warp] = es;
        s_h[warp] = hs;
    }
    __syncthreads();
    if (warp == 0) {
        float ve = (lane < 8) ? s_e[lane] : 0.0f;
        float vh = (lane < 8) ? s_h[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            ve += __shfl_xor_sync(0xffffffffu, ve, off);
            vh += __shfl_xor_sync(0xffffffffu, vh, off);
        }
        if (lane == 0) {
            s_e[0] = rsqrtf(ve / (float) dim + eps);
            s_h[0] = rsqrtf(vh / (float) dim + eps);
        }
    }
    __syncthreads();
    const float ei = s_e[0], hi = s_h[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        out[i] = er[i] * ei * enorm_w[i];
        out[dim + i] = hr[i] * hi * hnorm_w[i];
    }
}

__global__ void __launch_bounds__(256)
argmax_prob_kernel(const float* __restrict__ logits, int n_vocab, int32_t* __restrict__ out_id,
                   float* __restrict__ out_prob) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    float mx = -1e38f;
    int id = 0;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        const float v = logits[i];
        if (v > mx) { mx = v; id = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mx, off);
        const int oi = __shfl_xor_sync(0xffffffffu, id, off);
        if (ov > mx || (ov == mx && oi < id)) { mx = ov; id = oi; }
    }
    __shared__ float s_mx[8], s_sum[8];
    __shared__ int32_t s_id[8];
    if (lane == 0) { s_mx[warp] = mx; s_id[warp] = id; }
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? s_mx[lane] : -1e38f;
        int bi = (lane < 8) ? s_id[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bm, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bm || (ov == bm && oi < bi)) { bm = ov; bi = oi; }
        }
        if (lane == 0) { s_mx[0] = bm; s_id[0] = bi; }
    }
    __syncthreads();
    const float gmax = s_mx[0];
    float sum = 0.0f;
    for (int i = tid; i < n_vocab; i += blockDim.x) sum += expf(logits[i] - gmax);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane == 0) s_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float vs = (lane < 8) ? s_sum[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) vs += __shfl_xor_sync(0xffffffffu, vs, off);
        if (lane == 0) {
            *out_id = s_id[0];
            *out_prob = 1.0f / fmaxf(vs, 1.0f);
        }
    }
}

}  // namespace

void mtp_concat_norm_f32(const float* emb, const float* hid, const float* enorm_w, const float* hnorm_w, float* cat_out,
                         int rows, int dim, float eps, void* stream) {
    if (rows <= 0) return;
    mtp_concat_norm_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(emb, hid, enorm_w, hnorm_w, cat_out, dim, eps);
    check("mtp_concat_norm_f32");
}

void argmax_prob_f32(const float* logits, int n_vocab, int32_t* out_id, float* out_prob, void* stream) {
    argmax_prob_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(logits, n_vocab, out_id, out_prob);
    check("argmax_prob_f32");
}

}  // namespace basalt::models::bailingmoe3
