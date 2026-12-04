// src/models/bailingmoe3/kernels/kda.cu - Kimi Delta Attention (KDA) kernels: causal conv1d+silu, lower-bounded
// channel decay gate, delta-rule recurrent state update, and gated per-head RMSNorm.
#include "basalt/models/bailingmoe3/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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

// Causal depthwise 1D conv (k_conv = 4) + SiLU over [rows, d_inner]; conv_hist holds [(k_conv-1), d_inner].
// Each thread processes channel c across t = 0..rows-1 sequentially, updating conv_hist in-place.
__global__ void __launch_bounds__(256)
kda_conv1d_silu_kernel(float* __restrict__ conv_hist, const float* __restrict__ x, const float* __restrict__ w,
                       float* __restrict__ y, int rows, int d_inner, int k_conv, bool commit) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d_inner) return;
    // conv_hist layout: [k_conv - 1][d_inner], oldest at 0, newest at k_conv - 2
    float h0 = conv_hist[0 * d_inner + c];
    float h1 = conv_hist[1 * d_inner + c];
    float h2 = conv_hist[2 * d_inner + c];
    const float w0 = w[c * k_conv + 0];
    const float w1 = w[c * k_conv + 1];
    const float w2 = w[c * k_conv + 2];
    const float w3 = w[c * k_conv + 3];
    for (int t = 0; t < rows; ++t) {
        const float xt = x[(size_t) t * d_inner + c];
        const float sum = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
        y[(size_t) t * d_inner + c] = sum / (1.0f + expf(-sum));
        h0 = h1;
        h1 = h2;
        h2 = xt;
    }
    if (commit) {
        conv_hist[0 * d_inner + c] = h0;
        conv_hist[1 * d_inner + c] = h1;
        conv_hist[2 * d_inner + c] = h2;
    }
}

__global__ void __launch_bounds__(256)
kda_conv_shift_n_kernel(float* __restrict__ conv_q, float* __restrict__ conv_k, float* __restrict__ conv_v,
                        const float* __restrict__ q_raw, const float* __restrict__ k_raw,
                        const float* __restrict__ v_raw, int n_keep, int d_inner) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d_inner) return;
    auto shift_one = [&](float* hist, const float* x) {
        const float old[3] = {hist[0 * d_inner + c], hist[1 * d_inner + c], hist[2 * d_inner + c]};
        for (int k = 0; k < 3; ++k) {
            const int idx = n_keep - 3 + k;
            hist[(size_t) k * d_inner + c] = (idx >= 0) ? x[(size_t) idx * d_inner + c] : old[3 + idx];
        }
    };
    shift_one(conv_q, q_raw);
    shift_one(conv_k, k_raw);
    shift_one(conv_v, v_raw);
}

__global__ void __launch_bounds__(256)
kda_conv1d_silu_tiled_kernel(const float* __restrict__ conv_hist, const float* __restrict__ x,
                             const float* __restrict__ w, float* __restrict__ y,
                             int rows, int d_inner, int k_conv) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d_inner) return;
    const int t0 = (int) blockIdx.y * 16;
    const int t1 = min(rows, t0 + 16);
    float h0 = (t0 >= 3) ? x[(size_t) (t0 - 3) * d_inner + c] : conv_hist[(size_t) t0 * d_inner + c];
    float h1 = (t0 >= 2) ? x[(size_t) (t0 - 2) * d_inner + c] : conv_hist[(size_t) (t0 + 1) * d_inner + c];
    float h2 = (t0 >= 1) ? x[(size_t) (t0 - 1) * d_inner + c] : conv_hist[(size_t) (t0 + 2) * d_inner + c];
    const float w0 = w[c * k_conv + 0];
    const float w1 = w[c * k_conv + 1];
    const float w2 = w[c * k_conv + 2];
    const float w3 = w[c * k_conv + 3];
    for (int t = t0; t < t1; ++t) {
        const float xt = x[(size_t) t * d_inner + c];
        const float sum = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
        y[(size_t) t * d_inner + c] = sum / (1.0f + expf(-sum));
        h0 = h1;
        h1 = h2;
        h2 = xt;
    }
}

__global__ void __launch_bounds__(256)
kda_conv1d_shift_hist_kernel(float* __restrict__ conv_hist, const float* __restrict__ x, int rows, int d_inner) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d_inner) return;
    conv_hist[0 * d_inner + c] = x[(size_t) (rows - 3) * d_inner + c];
    conv_hist[1 * d_inner + c] = x[(size_t) (rows - 2) * d_inner + c];
    conv_hist[2 * d_inner + c] = x[(size_t) (rows - 1) * d_inner + c];
}

__global__ void __launch_bounds__(256)
kda_gate_kernel(const float* __restrict__ f_raw, const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                const float* __restrict__ beta_raw, float* __restrict__ gate_out, float* __restrict__ beta_out,
                int rows, int n_heads, int head_dim, float lower_bound) {
    const int d_inner = n_heads * head_dim;
    const int64_t total = (int64_t) rows * d_inner;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int r = (int) (idx / d_inner);
        const int hd = (int) (idx % d_inner);
        const int h = hd / head_dim;
        const float g = (f_raw[idx] + dt_bias[hd]) * ssm_a[h];
        gate_out[idx] = lower_bound / (1.0f + expf(-g));
        if (hd % head_dim == 0) {
            const int rh = r * n_heads + h;
            beta_out[rh] = 1.0f / (1.0f + expf(-beta_raw[rh]));
        }
    }
}

// KDA delta-rule recurrence: 4 row-groups (32 key rows/warp) x 4 column-tiles (32 cols/block) = 128 blocks.
// Each thread holds 32 state entries in registers (zero spilling on sm_89) with coalesced 32-col loads/stores.
__global__ void __launch_bounds__(128)
kda_recurrent_split_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                           const float* __restrict__ gate, const float* __restrict__ beta,
                           float* __restrict__ state, float* __restrict__ out,
                           int rows, int n_heads, float eps, bool commit) {
    constexpr int D = 128;
    constexpr int COL_TILE = 32;
    constexpr int ROWS_PER_WARP = 32;
    const int h = blockIdx.x;
    const int ct = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int j = ct * COL_TILE + lane;
    const int i0 = warp * ROWS_PER_WARP;
    const int d_inner = n_heads * D;

    __shared__ float s_q[D];
    __shared__ float s_k[D];
    __shared__ float s_g[D];
    __shared__ float s_v[COL_TILE];
    __shared__ float s_red[4];
    __shared__ float s_part[4][COL_TILE];

    float* sh = state + (size_t) h * D * D;
    float col[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) col[r] = sh[(i0 + r) * D + j];

    const float inv_sqrt_d = rsqrtf((float) D);

    for (int t = 0; t < rows; ++t) {
        const size_t base = (size_t) t * d_inner + h * D;
        const float kj = k[base + tid];
        const float gj = gate[base + tid];

        const float kn = block_sum(kj * kj, s_red);
        if (out) {
            const float qj = q[base + tid];
            const float qn = block_sum(qj * qj, s_red);
            s_q[tid] = qj * rsqrtf(qn + eps) * inv_sqrt_d;
        }
        s_k[tid] = kj * rsqrtf(kn + eps);
        s_g[tid] = expf(gj);
        if (warp == 0) s_v[lane] = v[base + j];
        __syncthreads();

        float vp = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            col[r] *= s_g[i0 + r];
            vp = fmaf(col[r], s_k[i0 + r], vp);
        }
        s_part[warp][lane] = vp;
        __syncthreads();

        const float v_pred = s_part[0][lane] + s_part[1][lane] + s_part[2][lane] + s_part[3][lane];
        const float bt = beta[(size_t) t * n_heads + h];
        const float delta = bt * (s_v[lane] - v_pred);
        float op = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            col[r] = fmaf(s_k[i0 + r], delta, col[r]);
            if (out) op = fmaf(col[r], s_q[i0 + r], op);
        }
        if (out) {
            __syncthreads();
            s_part[warp][lane] = op;
            __syncthreads();

            if (warp == 0) {
                out[base + j] = s_part[0][lane] + s_part[1][lane] + s_part[2][lane] + s_part[3][lane];
            }
        }
        __syncthreads();
    }

    if (commit) {
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) sh[(i0 + r) * D + j] = col[r];
    }
}

// Single-launch fused decode KDA (rows == 1, k_conv == 4, head_dim == 128):
// conv1d(q,k,v) + L2-norm(q,k) + gate + split-row recurrence (32 rows/thread) + RMSNorm*sigmoid(out_gate).
__global__ void __launch_bounds__(512)
kda_decode_fused_kernel(float* __restrict__ conv_q, float* __restrict__ conv_k, float* __restrict__ conv_v,
                        const float* __restrict__ q_raw, const float* __restrict__ k_raw,
                        const float* __restrict__ v_raw, const float* __restrict__ w_q,
                        const float* __restrict__ w_k, const float* __restrict__ w_v,
                        const float* __restrict__ f_raw, const float* __restrict__ dt_bias,
                        const float* __restrict__ ssm_a, const float* __restrict__ beta_raw,
                        const float* __restrict__ out_gate, const float* __restrict__ norm_w,
                        float* __restrict__ state, float* __restrict__ out,
                        int n_heads, float lower_bound, float eps) {
    constexpr int D = 128;
    constexpr int RG = 4;
    constexpr int RPG = D / RG;
    const int h = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int c = h * D + col;
    const int d_inner = n_heads * D;

    __shared__ float sq[D], sk[D], sv[D], sg[D];
    __shared__ float red[RG][D];
    __shared__ float rg_red[RG][4];
    __shared__ float s_beta;

    auto do_conv = [&](float* hist, const float* raw, const float* w) -> float {
        const float h0 = hist[0 * d_inner + c];
        const float h1 = hist[1 * d_inner + c];
        const float h2 = hist[2 * d_inner + c];
        const float xt = raw[c];
        const float sum = h0 * w[c * 4 + 0] + h1 * w[c * 4 + 1] + h2 * w[c * 4 + 2] + xt * w[c * 4 + 3];
        hist[0 * d_inner + c] = h1;
        hist[1 * d_inner + c] = h2;
        hist[2 * d_inner + c] = xt;
        return sum / (1.0f + expf(-sum));
    };

    float s[RPG];
    float* sh = state + (size_t) h * D * D;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = sh[(rg * RPG + r) * D + col];

    if (rg == 0) {
        const float qy = do_conv(conv_q, q_raw, w_q);
        const float qs = warp_sum(qy * qy);
        if ((col & 31) == 0) rg_red[0][col >> 5] = qs;
        sq[col] = qy;
    } else if (rg == 1) {
        const float ky = do_conv(conv_k, k_raw, w_k);
        const float ks = warp_sum(ky * ky);
        if ((col & 31) == 0) rg_red[1][col >> 5] = ks;
        sk[col] = ky;
    } else if (rg == 2) {
        sv[col] = do_conv(conv_v, v_raw, w_v);
    } else {
        const float g = (f_raw[c] + dt_bias[c]) * ssm_a[h];
        sg[col] = expf(lower_bound / (1.0f + expf(-g)));
        if (col == 0) s_beta = 1.0f / (1.0f + expf(-beta_raw[h]));
    }
    __syncthreads();

    if (rg == 0) {
        const float qn = rg_red[0][0] + rg_red[0][1] + rg_red[0][2] + rg_red[0][3];
        sq[col] *= rsqrtf(qn + eps) * rsqrtf((float) D);
    } else if (rg == 1) {
        const float kn = rg_red[1][0] + rg_red[1][1] + rg_red[1][2] + rg_red[1][3];
        sk[col] *= rsqrtf(kn + eps);
    }
    __syncthreads();

    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] *= sg[rg * RPG + r];
        kv = fmaf(s[r], sk[rg * RPG + r], kv);
    }
    red[rg][col] = kv;
    __syncthreads();

    const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
    const float delta = s_beta * (sv[col] - kv_col);
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = fmaf(sk[rg * RPG + r], delta, s[r]);
        sh[(rg * RPG + r) * D + col] = s[r];
        o = fmaf(s[r], sq[rg * RPG + r], o);
    }
    __syncthreads();
    red[rg][col] = o;
    __syncthreads();

    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        sq_part = oc * oc;
    }
    sq_part = warp_sum(sq_part);
    if (rg == 0 && (col & 31) == 0) rg_red[0][col >> 5] = sq_part;
    __syncthreads();

    if (rg == 0) {
        const float ss = rg_red[0][0] + rg_red[0][1] + rg_red[0][2] + rg_red[0][3];
        const float inv = rsqrtf(ss / (float) D + eps);
        const float og = 1.0f / (1.0f + expf(-out_gate[c]));
        out[c] = oc * inv * norm_w[col] * og;
    }
}

__global__ void __launch_bounds__(128)
kda_norm_gate_kernel(const float* __restrict__ o, const float* __restrict__ out_gate, const float* __restrict__ norm_w,
                     float* __restrict__ out, int n_heads, int head_dim, float eps) {
    __shared__ float s_red[4];
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const size_t idx = ((size_t) r * n_heads + h) * head_dim + d;
    const float ov = o[idx];
    const float ss = block_sum(ov * ov, s_red);
    const float inv = rsqrtf(ss / (float) head_dim + eps);
    const float g = 1.0f / (1.0f + expf(-out_gate[idx]));
    out[idx] = ov * inv * norm_w[d] * g;
}

}  // namespace

void kda_conv1d_silu_f32(float* conv_hist, const float* x, float* y, int rows, int d_inner, int k_conv, void* stream) {
    (void) conv_hist;
    (void) x;
    (void) y;
    (void) rows;
    (void) d_inner;
    (void) k_conv;
    (void) stream;
    throw std::runtime_error("bailingmoe3: use kda_conv1d_silu_w_f32");
}

void kda_conv1d_silu_w_f32(float* conv_hist, const float* x, const float* w, float* y, int rows, int d_inner, int k_conv,
                           void* stream, bool commit) {
    if (rows <= 0) return;
    if (k_conv != 4) throw std::runtime_error("bailingmoe3: kda conv_kernel must be 4");
    const int ch_blocks = (d_inner + 255) / 256;
    if (rows <= 8 || !commit) {
        kda_conv1d_silu_kernel<<<ch_blocks, 256, 0, (cudaStream_t) stream>>>(conv_hist, x, w, y, rows, d_inner, k_conv,
                                                                            commit);
    } else {
        const dim3 grid((unsigned) ch_blocks, (unsigned) ((rows + 15) / 16));
        kda_conv1d_silu_tiled_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(conv_hist, x, w, y, rows, d_inner, k_conv);
        kda_conv1d_shift_hist_kernel<<<ch_blocks, 256, 0, (cudaStream_t) stream>>>(conv_hist, x, rows, d_inner);
    }
    check("kda_conv1d_silu_w_f32");
}

void kda_gate_f32(const float* f_raw, const float* dt_bias, const float* ssm_a, const float* beta_raw, float* gate_out,
                  float* beta_out, int rows, int n_heads, int head_dim, float lower_bound, void* stream) {
    const int64_t total = (int64_t) rows * n_heads * head_dim;
    if (total <= 0) return;
    const int blocks = (int) std::min<int64_t>(4096, (total + 255) / 256);
    kda_gate_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(f_raw, dt_bias, ssm_a, beta_raw, gate_out, beta_out,
                                                              rows, n_heads, head_dim, lower_bound);
    check("kda_gate_f32");
}

void kda_recurrent_f32(const float* q, const float* k, const float* v, const float* gate, const float* beta,
                       float* state, float* out, int rows, int n_heads, int head_dim, float eps, void* stream,
                       bool commit) {
    if (rows <= 0) return;
    if (head_dim != 128) throw std::runtime_error("bailingmoe3: kda head_dim must be 128");
    const dim3 grid((unsigned) n_heads, 4);
    kda_recurrent_split_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(q, k, v, gate, beta, state, out, rows,
                                                                        n_heads, eps, commit);
    check("kda_recurrent_f32");
}

void kda_commit_window_f32(float* conv_q, float* conv_k, float* conv_v,
                           const float* q_raw, const float* k_raw, const float* v_raw,
                           const float* k2, const float* v2, const float* gate, const float* beta,
                           float* state, int n_keep, int n_heads, int head_dim, int k_conv, float eps, void* stream) {
    if (n_keep <= 0) return;
    if (k_conv != 4 || head_dim != 128) throw std::runtime_error("bailingmoe3: kda commit geometry mismatch");
    const int d_inner = n_heads * head_dim;
    const int ch_blocks = (d_inner + 255) / 256;
    kda_conv_shift_n_kernel<<<ch_blocks, 256, 0, (cudaStream_t) stream>>>(conv_q, conv_k, conv_v, q_raw, k_raw, v_raw,
                                                                         n_keep, d_inner);
    kda_recurrent_split_kernel<<<dim3((unsigned) n_heads, 4), 128, 0, (cudaStream_t) stream>>>(
        k2, k2, v2, gate, beta, state, nullptr, n_keep, n_heads, eps, true);
    check("kda_commit_window_f32");
}

void kda_norm_gate_f32(const float* o, const float* out_gate, const float* norm_w, float* out, int rows, int n_heads,
                       int head_dim, float eps, void* stream) {
    if (rows <= 0) return;
    kda_norm_gate_kernel<<<dim3((unsigned) rows, (unsigned) n_heads), head_dim, 0, (cudaStream_t) stream>>>(
        o, out_gate, norm_w, out, n_heads, head_dim, eps);
    check("kda_norm_gate_f32");
}

void kda_decode_fused_f32(float* conv_q, float* conv_k, float* conv_v,
                          const float* q_raw, const float* k_raw, const float* v_raw,
                          const float* w_q, const float* w_k, const float* w_v,
                          const float* f_raw, const float* dt_bias, const float* ssm_a,
                          const float* beta_raw, const float* out_gate, const float* norm_w,
                          float* state, float* out,
                          int n_heads, int head_dim, float lower_bound, float eps, void* stream) {
    if (head_dim != 128) throw std::runtime_error("bailingmoe3: kda head_dim must be 128");
    kda_decode_fused_kernel<<<(unsigned) n_heads, dim3(128, 4), 0, (cudaStream_t) stream>>>(
        conv_q, conv_k, conv_v, q_raw, k_raw, v_raw, w_q, w_k, w_v, f_raw, dt_bias, ssm_a,
        beta_raw, out_gate, norm_w, state, out, n_heads, lower_bound, eps);
    check("kda_decode_fused_f32");
}

}  // namespace basalt::models::bailingmoe3
