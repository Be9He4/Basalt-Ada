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
                       float* __restrict__ y, int rows, int d_inner, int k_conv) {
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
    conv_hist[0 * d_inner + c] = h0;
    conv_hist[1 * d_inner + c] = h1;
    conv_hist[2 * d_inner + c] = h2;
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

// KDA delta-rule recurrence: one block per head (blockDim.x = head_dim = 128).
// Thread j owns column j of S[h, i, j] across all i in 0..head_dim-1 in registers!
// S[h, i, j] layout in global memory: [n_heads][head_dim][head_dim].
__global__ void __launch_bounds__(128)
kda_recurrent_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                     const float* __restrict__ gate, const float* __restrict__ beta,
                     float* __restrict__ state, float* __restrict__ out,
                     int rows, int n_heads, int head_dim, float eps) {
    constexpr int D = 128;
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const int d_inner = n_heads * D;

    __shared__ float s_q[D];
    __shared__ float s_k[D];
    __shared__ float s_g[D];
    __shared__ float s_red[4];

    float* sh = state + (size_t) h * D * D;
    float col[D];
#pragma unroll
    for (int i = 0; i < D; ++i) col[i] = sh[i * D + j];

    const float inv_sqrt_d = rsqrtf((float) D);

    for (int t = 0; t < rows; ++t) {
        const size_t base = (size_t) t * d_inner + h * D;
        const float qj = q[base + j];
        const float kj = k[base + j];
        const float vj = v[base + j];
        const float gj = gate[base + j];

        const float qn = block_sum(qj * qj, s_red);
        const float kn = block_sum(kj * kj, s_red);
        s_q[j] = qj * rsqrtf(qn + eps) * inv_sqrt_d;
        s_k[j] = kj * rsqrtf(kn + eps);
        s_g[j] = expf(gj);
        __syncthreads();

        float v_pred = 0.0f;
#pragma unroll
        for (int i = 0; i < D; ++i) {
            col[i] *= s_g[i];
            v_pred = fmaf(col[i], s_k[i], v_pred);
        }
        const float bt = beta[(size_t) t * n_heads + h];
        const float delta = bt * (vj - v_pred);
        float oj = 0.0f;
#pragma unroll
        for (int i = 0; i < D; ++i) {
            col[i] = fmaf(s_k[i], delta, col[i]);
            oj = fmaf(col[i], s_q[i], oj);
        }
        out[base + j] = oj;
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < D; ++i) sh[i * D + j] = col[i];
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
                           void* stream) {
    if (rows <= 0) return;
    if (k_conv != 4) throw std::runtime_error("bailingmoe3: kda conv_kernel must be 4");
    const int blocks = (d_inner + 255) / 256;
    kda_conv1d_silu_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(conv_hist, x, w, y, rows, d_inner, k_conv);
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
                       float* state, float* out, int rows, int n_heads, int head_dim, float eps, void* stream) {
    if (rows <= 0) return;
    if (head_dim != 128) throw std::runtime_error("bailingmoe3: kda head_dim must be 128");
    kda_recurrent_kernel<<<n_heads, 128, 0, (cudaStream_t) stream>>>(q, k, v, gate, beta, state, out, rows, n_heads,
                                                                     head_dim, eps);
    check("kda_recurrent_f32");
}

void kda_norm_gate_f32(const float* o, const float* out_gate, const float* norm_w, float* out, int rows, int n_heads,
                       int head_dim, float eps, void* stream) {
    if (rows <= 0) return;
    kda_norm_gate_kernel<<<dim3((unsigned) rows, (unsigned) n_heads), head_dim, 0, (cudaStream_t) stream>>>(
        o, out_gate, norm_w, out, n_heads, head_dim, eps);
    check("kda_norm_gate_f32");
}

}  // namespace basalt::models::bailingmoe3
