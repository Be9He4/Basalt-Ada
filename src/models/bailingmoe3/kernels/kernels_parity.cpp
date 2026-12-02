// src/models/bailingmoe3/kernels/kernels_parity.cpp - GPU parity test for bailingmoe3 KDA/MLA/router kernels.
#include "basalt/models/bailingmoe3/kernels.hpp"
#include "basalt/models/bailingmoe3/math_ref.hpp"
#include "basalt/models/bailingmoe3/zha_mla.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

float det_val(int64_t idx) {
    uint64_t x = (uint64_t) idx * 6364136223846793005ull + 1442695040888963407ull;
    x ^= x >> 33;
    return (float) ((int32_t) (x & 0xfff) - 2048) * 0.0005f;
}

void cpu_mla_ref(const float* q_full, const float* kv_cache, int pos0, int rows, int n_heads, int kv_lora,
                 int qk_rope, float scale, std::vector<float>& out) {
    const int full = kv_lora + qk_rope;
    out.assign((size_t) n_heads * rows * kv_lora, 0.0f);
    for (int t = 0; t < rows; ++t) {
        const int keys = pos0 + t + 1;
        for (int h = 0; h < n_heads; ++h) {
            const float* q = q_full + ((size_t) t * n_heads + h) * full;
            std::vector<float> scores((size_t) keys);
            float m = -1e30f;
            for (int k = 0; k < keys; ++k) {
                const float* kv = kv_cache + (size_t) k * full;
                double dot = 0.0;
                for (int i = 0; i < full; ++i) dot += (double) q[i] * kv[i];
                scores[(size_t) k] = (float) dot * scale;
                m = std::max(m, scores[(size_t) k]);
            }
            double sum = 0.0;
            std::vector<double> acc((size_t) kv_lora, 0.0);
            for (int k = 0; k < keys; ++k) {
                const float p = std::exp(scores[(size_t) k] - m);
                sum += p;
                const float* kv = kv_cache + (size_t) k * full;
                for (int i = 0; i < kv_lora; ++i) acc[(size_t) i] += (double) p * kv[i];
            }
            float* dst = out.data() + ((size_t) h * rows + t) * kv_lora;
            const double inv = sum > 0.0 ? 1.0 / sum : 0.0;
            for (int i = 0; i < kv_lora; ++i) dst[i] = (float) (acc[(size_t) i] * inv);
        }
    }
}

bool test_mla_case(int pos0, int rows, bool fp8, float tol) {
    using namespace basalt::models::bailingmoe3;
    const int n_heads = 32, kv_lora = 512, qk_rope = 64, full = 576;
    const int cap = pos0 + rows;
    const float scale = 1.0f / std::sqrt(192.0f);

    std::vector<float> h_q((size_t) rows * n_heads * full);
    std::vector<float> h_kv_f32((size_t) cap * full);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = det_val((int64_t) i + 17);
    for (size_t i = 0; i < h_kv_f32.size(); ++i) h_kv_f32[i] = det_val((int64_t) i + 99991);

    // Quantize host reference KV identically to cache format so test isolates kernel math
    std::vector<uint8_t> h_cache_fp8;
    std::vector<uint16_t> h_cache_f16;
    if (fp8) {
        h_cache_fp8.resize((size_t) cap * full);
        for (size_t i = 0; i < h_kv_f32.size(); ++i) {
            const auto b = __nv_cvt_float_to_fp8(h_kv_f32[i], __NV_SATFINITE, __NV_E4M3);
            h_cache_fp8[i] = b;
            h_kv_f32[i] = __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
        }
    } else {
        h_cache_f16.resize((size_t) cap * full);
        for (size_t i = 0; i < h_kv_f32.size(); ++i) {
            const __half h = __float2half_rn(h_kv_f32[i]);
            h_cache_f16[i] = __half_as_ushort(h);
            h_kv_f32[i] = __half2float(h);
        }
    }

    std::vector<float> ref;
    cpu_mla_ref(h_q.data(), h_kv_f32.data(), pos0, rows, n_heads, kv_lora, qk_rope, scale, ref);

    float *d_q = nullptr, *d_out = nullptr;
    void *d_kv = nullptr, *d_sc = nullptr;
    const size_t sc_bytes = mla_attend_scratch_bytes(8, n_heads, kv_lora);
    cudaMalloc(&d_q, h_q.size() * sizeof(float));
    cudaMalloc(&d_out, ref.size() * sizeof(float));
    cudaMalloc(&d_kv, fp8 ? h_cache_fp8.size() : h_cache_f16.size() * sizeof(uint16_t));
    cudaMalloc(&d_sc, sc_bytes);

    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (fp8) cudaMemcpy(d_kv, h_cache_fp8.data(), h_cache_fp8.size(), cudaMemcpyHostToDevice);
    else cudaMemcpy(d_kv, h_cache_f16.data(), h_cache_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    mla_attend_init_scratch(d_sc, 8, n_heads, nullptr);

    mla_attend_f32(d_q, d_kv, pos0, rows, n_heads, kv_lora, qk_rope, cap, fp8, scale, d_out, d_sc, nullptr);
    std::vector<float> got(ref.size());
    cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float e = std::fabs(got[i] - ref[i]);
        if (e > max_err) max_err = e;
    }

    cudaFree(d_q);
    cudaFree(d_out);
    cudaFree(d_kv);
    cudaFree(d_sc);

    if (max_err > tol || std::isnan(max_err)) {
        std::fprintf(stderr, "FAIL mla(pos0=%d, rows=%d, fp8=%d): max_err=%g > tol=%g\n",
                     pos0, rows, (int) fp8, max_err, tol);
        return false;
    }
    std::printf("  mla(pos0=%d, rows=%d, fp8=%d): max_err=%g PASS\n", pos0, rows, (int) fp8, max_err);
    return true;
}

}  // namespace

int main() {
    using namespace basalt::models::bailingmoe3;

    // 1. RMSNorm parity
    {
        const int rows = 2, dim = 128;
        std::vector<float> h_x(rows * dim, 1.0f), h_w(dim, 0.5f), h_y(rows * dim, 0.0f);
        float *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
        cudaMalloc(&d_x, h_x.size() * sizeof(float));
        cudaMalloc(&d_w, h_w.size() * sizeof(float));
        cudaMalloc(&d_y, h_y.size() * sizeof(float));
        cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice);
        rms_norm_f32(d_x, d_w, d_y, rows, dim, 1e-6f, nullptr);
        cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (float v : h_y) {
            if (std::fabs(v - 0.5f) > 1e-4f) {
                std::fprintf(stderr, "bailingmoe3_kernels_parity: rms_norm mismatch %f\n", v);
                return 1;
            }
        }
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_y);
    }

    // 2. Split-K decode MLA parity (pos0 = 0, 127, 4096, 16384; rows = 1, 4, 8; fp8 & fp16)
    for (bool fp8 : {false, true}) {
        const float tol = fp8 ? 1e-3f : 1e-3f;
        for (int pos0 : {0, 127, 4096, 16384}) {
            if (!test_mla_case(pos0, 1, fp8, tol)) return 1;
        }
        if (!test_mla_case(127, 4, fp8, tol)) return 1;
        if (!test_mla_case(0, 8, fp8, tol)) return 1;
        if (!test_mla_case(127, 8, fp8, tol)) return 1;
    }

    // 2b. Repeated sequential calls reusing the same scratch (verifies atomic counter reset)
    {
        const int n_heads = 32, kv_lora = 512, qk_rope = 64, full = 576;
        const int cap = 256;
        const float scale = 1.0f / std::sqrt(192.0f);
        std::vector<float> h_q(8 * n_heads * full, 0.01f);
        std::vector<uint8_t> h_kv(cap * full, 0);
        float *d_q = nullptr, *d_out = nullptr;
        void *d_kv = nullptr, *d_sc = nullptr;
        cudaMalloc(&d_q, h_q.size() * sizeof(float));
        cudaMalloc(&d_out, n_heads * 8 * kv_lora * sizeof(float));
        cudaMalloc(&d_kv, h_kv.size());
        cudaMalloc(&d_sc, mla_attend_scratch_bytes(8, n_heads, kv_lora));
        cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(d_kv, 0, h_kv.size());
        mla_attend_init_scratch(d_sc, 8, n_heads, nullptr);
        for (int step = 0; step < 4; ++step) {
            mla_attend_f32(d_q, d_kv, step * 32, 8, n_heads, kv_lora, qk_rope, cap, true, scale, d_out, d_sc, nullptr);
            mla_attend_f32(d_q, d_kv, step * 32 + 8, 1, n_heads, kv_lora, qk_rope, cap, true, scale, d_out, d_sc, nullptr);
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "bailingmoe3_kernels_parity: repeated scratch sync failed\n");
            return 1;
        }
        cudaFree(d_q); cudaFree(d_out); cudaFree(d_kv); cudaFree(d_sc);
        std::printf("  mla(repeated scratch reuse): PASS\n");
    }

    // 2c. mla_head_major_ids parity
    {
        const int heads = 32, rows = 16;
        int32_t *d_ids = nullptr, *d_bounds = nullptr;
        cudaMalloc(&d_ids, (size_t) heads * rows * sizeof(int32_t));
        cudaMalloc(&d_bounds, (size_t) (heads + 1) * sizeof(int32_t));
        mla_head_major_ids(d_ids, d_bounds, heads, rows, nullptr);
        std::vector<int32_t> ids(heads * rows), bounds(heads + 1);
        cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(bounds.data(), d_bounds, bounds.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        for (int i = 0; i < heads * rows; ++i) {
            if (ids[i] != i) {
                std::fprintf(stderr, "bailingmoe3_kernels_parity: mla_head_major_ids ids[%d]=%d\n", i, ids[i]);
                return 1;
            }
        }
        for (int h = 0; h <= heads; ++h) {
            if (bounds[h] != h * rows) {
                std::fprintf(stderr, "bailingmoe3_kernels_parity: mla_head_major_ids bounds[%d]=%d\n", h, bounds[h]);
                return 1;
            }
        }
        cudaFree(d_ids); cudaFree(d_bounds);
        std::printf("  mla_head_major_ids(32, 16): PASS\n");
    }

    // 4. swiglu_split_clamped_f32 parity (limit = 0 and limit = 7.0f)
    for (float limit : {0.0f, 7.0f}) {
        const int rows = 5, n_ff = 64;
        std::vector<float> h_gu((size_t) rows * 2 * n_ff), h_out((size_t) rows * n_ff);
        for (size_t i = 0; i < h_gu.size(); ++i) h_gu[i] = det_val((int64_t) i + 313) * 12.0f;
        float *d_gu = nullptr, *d_out = nullptr;
        cudaMalloc(&d_gu, h_gu.size() * sizeof(float));
        cudaMalloc(&d_out, h_out.size() * sizeof(float));
        cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * sizeof(float), cudaMemcpyHostToDevice);
        swiglu_split_clamped_f32(d_gu, d_out, rows, n_ff, limit, nullptr);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float max_err = 0.0f;
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < n_ff; ++j) {
                const float g = h_gu[(size_t) r * 2 * n_ff + j];
                float sg = g / (1.0f + std::exp(-g));
                float u = h_gu[(size_t) r * 2 * n_ff + n_ff + j];
                if (limit > 0.0f) {
                    sg = std::min(sg, limit);
                    u = std::clamp(u, -limit, limit);
                }
                max_err = std::max(max_err, std::fabs(h_out[(size_t) r * n_ff + j] - sg * u));
            }
        }
        cudaFree(d_gu); cudaFree(d_out);
        if (max_err > 1e-5f || std::isnan(max_err)) {
            std::fprintf(stderr, "FAIL swiglu_split_clamped_f32(limit=%g): max_err=%g\n", limit, max_err);
            return 1;
        }
        std::printf("  swiglu_split_clamped_f32(limit=%g): max_err=%g PASS\n", limit, max_err);
    }

    // 5. moe_combine_mapped_f32 parity
    {
        const int rows = 4, top_k = 3, n_embd = 32;
        const int n_pairs = rows * top_k;
        std::vector<float> h_pr((size_t) n_pairs * n_embd), h_w((size_t) n_pairs);
        std::vector<float> h_sh((size_t) rows * n_embd), h_res((size_t) rows * n_embd), h_out((size_t) rows * n_embd);
        std::vector<int32_t> h_map(n_pairs);
        for (int i = 0; i < n_pairs; ++i) h_map[i] = n_pairs - 1 - i;
        for (size_t i = 0; i < h_pr.size(); ++i) h_pr[i] = det_val((int64_t) i + 501);
        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = (i % 3 == 2) ? 0.0f : (0.3f + 0.1f * (float) i);
        for (size_t i = 0; i < h_sh.size(); ++i) h_sh[i] = det_val((int64_t) i + 901);
        for (size_t i = 0; i < h_res.size(); ++i) h_res[i] = det_val((int64_t) i + 1201);

        float *d_pr = nullptr, *d_w = nullptr, *d_sh = nullptr, *d_res = nullptr, *d_out = nullptr;
        int32_t* d_map = nullptr;
        cudaMalloc(&d_pr, h_pr.size() * sizeof(float));
        cudaMalloc(&d_map, h_map.size() * sizeof(int32_t));
        cudaMalloc(&d_w, h_w.size() * sizeof(float));
        cudaMalloc(&d_sh, h_sh.size() * sizeof(float));
        cudaMalloc(&d_res, h_res.size() * sizeof(float));
        cudaMalloc(&d_out, h_out.size() * sizeof(float));
        cudaMemcpy(d_pr, h_pr.data(), h_pr.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_map, h_map.data(), h_map.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice);

        moe_combine_mapped_f32(d_pr, d_map, d_w, d_sh, d_res, d_out, rows, top_k, n_embd, nullptr);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost);

        float max_err = 0.0f;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < n_embd; ++c) {
                float acc = h_sh[(size_t) r * n_embd + c] + h_res[(size_t) r * n_embd + c];
                for (int k = 0; k < top_k; ++k) {
                    const float wk = h_w[(size_t) r * top_k + k];
                    if (wk != 0.0f) acc += wk * h_pr[(size_t) h_map[(size_t) r * top_k + k] * n_embd + c];
                }
                max_err = std::max(max_err, std::fabs(h_out[(size_t) r * n_embd + c] - acc));
            }
        }
        cudaFree(d_pr); cudaFree(d_map); cudaFree(d_w); cudaFree(d_sh); cudaFree(d_res); cudaFree(d_out);
        if (max_err > 1e-5f || std::isnan(max_err)) {
            std::fprintf(stderr, "FAIL moe_combine_mapped_f32: max_err=%g\n", max_err);
            return 1;
        }
        std::printf("  moe_combine_mapped_f32: max_err=%g PASS\n", max_err);
    }

    // 3. Tensor-Core prefill MLA parity (rows = 32; pos0 = 0, 512; fp8 & fp16)
    for (bool fp8 : {false, true}) {
        for (int pos0 : {0, 512}) {
            if (!test_mla_case(pos0, 32, fp8, 2e-3f)) return 1;
        }
    }

    // 4. KDA conv1d (rows = 1, 4, 128)
    for (int rows : {1, 4, 128}) {
        const int n_heads = 4, head_dim = 128, d_inner = n_heads * head_dim, k_conv = 4;
        std::vector<float> h_hist((size_t) (k_conv - 1) * d_inner), h_x((size_t) rows * d_inner), h_w((size_t) d_inner * k_conv);
        std::vector<float> h_y((size_t) rows * d_inner), h_hist_out((size_t) (k_conv - 1) * d_inner);
        for (size_t i = 0; i < h_hist.size(); ++i) h_hist[i] = det_val((int64_t) i + 101);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = det_val((int64_t) i + 501);
        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = det_val((int64_t) i + 901) * 0.5f;

        std::vector<double> ref_hist(h_hist.begin(), h_hist.end()), ref_y((size_t) rows * d_inner);
        for (int c = 0; c < d_inner; ++c) {
            double h0 = ref_hist[0 * d_inner + c], h1 = ref_hist[1 * d_inner + c], h2 = ref_hist[2 * d_inner + c];
            double w0 = h_w[c * 4 + 0], w1 = h_w[c * 4 + 1], w2 = h_w[c * 4 + 2], w3 = h_w[c * 4 + 3];
            for (int t = 0; t < rows; ++t) {
                double xt = h_x[(size_t) t * d_inner + c];
                double s = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
                ref_y[(size_t) t * d_inner + c] = s / (1.0 + std::exp(-s));
                h0 = h1; h1 = h2; h2 = xt;
            }
            ref_hist[0 * d_inner + c] = h0;
            ref_hist[1 * d_inner + c] = h1;
            ref_hist[2 * d_inner + c] = h2;
        }

        float *d_hist = nullptr, *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
        cudaMalloc(&d_hist, h_hist.size() * sizeof(float));
        cudaMalloc(&d_x, h_x.size() * sizeof(float));
        cudaMalloc(&d_w, h_w.size() * sizeof(float));
        cudaMalloc(&d_y, h_y.size() * sizeof(float));
        cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice);

        kda_conv1d_silu_w_f32(d_hist, d_x, d_w, d_y, rows, d_inner, k_conv, nullptr);
        cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_hist_out.data(), d_hist, h_hist_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_hist); cudaFree(d_x); cudaFree(d_w); cudaFree(d_y);

        float max_err = 0.0f;
        for (size_t i = 0; i < h_y.size(); ++i) max_err = std::max(max_err, (float) std::fabs(h_y[i] - ref_y[i]));
        for (size_t i = 0; i < h_hist_out.size(); ++i) max_err = std::max(max_err, (float) std::fabs(h_hist_out[i] - ref_hist[i]));
        if (max_err > 1e-5f || std::isnan(max_err)) {
            std::fprintf(stderr, "FAIL kda_conv1d(rows=%d): max_err=%g\n", rows, max_err);
            return 1;
        }
        std::printf("  kda_conv1d(rows=%d): max_err=%g PASS\n", rows, max_err);
    }

    // 5. KDA split-row recurrent parity (rows = 1, 8, 128)
    for (int rows : {1, 8, 128}) {
        const int n_heads = 4, D = 128, d_inner = n_heads * D;
        const float eps = 1e-6f;
        std::vector<float> h_q((size_t) rows * d_inner), h_k((size_t) rows * d_inner), h_v((size_t) rows * d_inner);
        std::vector<float> h_g((size_t) rows * d_inner), h_b((size_t) rows * n_heads);
        std::vector<float> h_s0((size_t) n_heads * D * D), h_s_out((size_t) n_heads * D * D), h_out((size_t) rows * d_inner);
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = det_val((int64_t) i + 11);
            h_k[i] = det_val((int64_t) i + 301);
            h_v[i] = det_val((int64_t) i + 701);
            h_g[i] = -0.05f - 0.1f * std::fabs(det_val((int64_t) i + 1101));
        }
        for (size_t i = 0; i < h_b.size(); ++i) h_b[i] = 0.2f + 0.1f * std::fabs(det_val((int64_t) i + 1501));
        for (size_t i = 0; i < h_s0.size(); ++i) h_s0[i] = det_val((int64_t) i + 1901) * 0.1f;

        std::vector<double> ref_s(h_s0.begin(), h_s0.end()), ref_out((size_t) rows * d_inner, 0.0);
        const double inv_sqrt_d = 1.0 / std::sqrt((double) D);
        for (int h = 0; h < n_heads; ++h) {
            for (int t = 0; t < rows; ++t) {
                const size_t base = (size_t) t * d_inner + h * D;
                double qn = 0.0, kn = 0.0;
                for (int i = 0; i < D; ++i) { qn += (double) h_q[base + i] * h_q[base + i]; kn += (double) h_k[base + i] * h_k[base + i]; }
                std::vector<double> qv(D), kv(D), gv(D);
                for (int i = 0; i < D; ++i) {
                    qv[i] = h_q[base + i] / std::sqrt(qn + eps) * inv_sqrt_d;
                    kv[i] = h_k[base + i] / std::sqrt(kn + eps);
                    gv[i] = std::exp((double) h_g[base + i]);
                }
                const double bt = h_b[(size_t) t * n_heads + h];
                for (int j = 0; j < D; ++j) {
                    double vp = 0.0;
                    for (int i = 0; i < D; ++i) {
                        ref_s[((size_t) h * D + i) * D + j] *= gv[i];
                        vp += ref_s[((size_t) h * D + i) * D + j] * kv[i];
                    }
                    const double delta = bt * ((double) h_v[base + j] - vp);
                    double oj = 0.0;
                    for (int i = 0; i < D; ++i) {
                        ref_s[((size_t) h * D + i) * D + j] += kv[i] * delta;
                        oj += ref_s[((size_t) h * D + i) * D + j] * qv[i];
                    }
                    ref_out[base + j] = oj;
                }
            }
        }

        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr, *d_b = nullptr, *d_s = nullptr, *d_o = nullptr;
        cudaMalloc(&d_q, h_q.size() * sizeof(float)); cudaMalloc(&d_k, h_k.size() * sizeof(float));
        cudaMalloc(&d_v, h_v.size() * sizeof(float)); cudaMalloc(&d_g, h_g.size() * sizeof(float));
        cudaMalloc(&d_b, h_b.size() * sizeof(float)); cudaMalloc(&d_s, h_s0.size() * sizeof(float));
        cudaMalloc(&d_o, h_out.size() * sizeof(float));
        cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_s, h_s0.data(), h_s0.size() * sizeof(float), cudaMemcpyHostToDevice);

        kda_recurrent_f32(d_q, d_k, d_v, d_g, d_b, d_s, d_o, rows, n_heads, D, eps, nullptr);
        cudaMemcpy(h_out.data(), d_o, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_s_out.data(), d_s, h_s_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_g); cudaFree(d_b); cudaFree(d_s); cudaFree(d_o);

        float max_err = 0.0f;
        for (size_t i = 0; i < h_out.size(); ++i) max_err = std::max(max_err, (float) std::fabs(h_out[i] - ref_out[i]));
        for (size_t i = 0; i < h_s_out.size(); ++i) max_err = std::max(max_err, (float) std::fabs(h_s_out[i] - ref_s[i]));
        if (max_err > 1e-4f || std::isnan(max_err)) {
            std::fprintf(stderr, "FAIL kda_recurrent(rows=%d): max_err=%g\n", rows, max_err);
            return 1;
        }
        std::printf("  kda_recurrent(rows=%d): max_err=%g PASS\n", rows, max_err);
    }

    // 6. KDA fused decode (5 steps) vs unfused GPU calls
    {
        const int steps = 5, n_heads = 4, D = 128, d_inner = n_heads * D;
        const float lower_bound = -5.0f, eps = 1e-6f;
        std::vector<float> h_cq((size_t) 3 * d_inner), h_ck((size_t) 3 * d_inner), h_cv((size_t) 3 * d_inner);
        std::vector<float> h_wq((size_t) d_inner * 4), h_wk((size_t) d_inner * 4), h_wv((size_t) d_inner * 4);
        std::vector<float> h_dtb(d_inner), h_sa(n_heads), h_nw(D), h_s0((size_t) n_heads * D * D);
        for (size_t i = 0; i < h_cq.size(); ++i) { h_cq[i] = det_val(i + 1); h_ck[i] = det_val(i + 2); h_cv[i] = det_val(i + 3); }
        for (size_t i = 0; i < h_wq.size(); ++i) { h_wq[i] = det_val(i + 4) * 0.5f; h_wk[i] = det_val(i + 5) * 0.5f; h_wv[i] = det_val(i + 6) * 0.5f; }
        for (size_t i = 0; i < h_dtb.size(); ++i) h_dtb[i] = det_val(i + 7);
        for (size_t i = 0; i < h_sa.size(); ++i) h_sa[i] = -0.5f - 0.1f * (float) i;
        for (size_t i = 0; i < h_nw.size(); ++i) h_nw[i] = 0.8f + 0.2f * det_val(i + 8);
        for (size_t i = 0; i < h_s0.size(); ++i) h_s0[i] = det_val(i + 9) * 0.1f;

        auto alloc_copy = [](const std::vector<float>& v) {
            float* p = nullptr;
            cudaMalloc(&p, v.size() * sizeof(float));
            cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
            return p;
        };
        float *dcq_f = alloc_copy(h_cq), *dck_f = alloc_copy(h_ck), *dcv_f = alloc_copy(h_cv), *ds_f = alloc_copy(h_s0);
        float *dcq_u = alloc_copy(h_cq), *dck_u = alloc_copy(h_ck), *dcv_u = alloc_copy(h_cv), *ds_u = alloc_copy(h_s0);
        float *dwq = alloc_copy(h_wq), *dwk = alloc_copy(h_wk), *dwv = alloc_copy(h_wv);
        float *ddtb = alloc_copy(h_dtb), *dsa = alloc_copy(h_sa), *dnw = alloc_copy(h_nw);
        float *dq = nullptr, *dk = nullptr, *dv = nullptr, *df = nullptr, *db = nullptr, *dg = nullptr;
        float *dq2 = nullptr, *dk2 = nullptr, *dv2 = nullptr, *df2 = nullptr, *db2 = nullptr, *dko = nullptr;
        float *do_f = nullptr, *do_u = nullptr;
        cudaMalloc(&dq, d_inner * 4); cudaMalloc(&dk, d_inner * 4); cudaMalloc(&dv, d_inner * 4);
        cudaMalloc(&df, d_inner * 4); cudaMalloc(&db, n_heads * 4); cudaMalloc(&dg, d_inner * 4);
        cudaMalloc(&dq2, d_inner * 4); cudaMalloc(&dk2, d_inner * 4); cudaMalloc(&dv2, d_inner * 4);
        cudaMalloc(&df2, d_inner * 4); cudaMalloc(&db2, n_heads * 4); cudaMalloc(&dko, d_inner * 4);
        cudaMalloc(&do_f, d_inner * 4); cudaMalloc(&do_u, d_inner * 4);

        float max_err = 0.0f;
        for (int st = 0; st < steps; ++st) {
            std::vector<float> hq(d_inner), hk(d_inner), hv(d_inner), hf(d_inner), hb(n_heads), hg(d_inner);
            for (int i = 0; i < d_inner; ++i) {
                hq[i] = det_val(st * 1000 + i + 1); hk[i] = det_val(st * 1000 + i + 2);
                hv[i] = det_val(st * 1000 + i + 3); hf[i] = det_val(st * 1000 + i + 4);
                hg[i] = det_val(st * 1000 + i + 5);
            }
            for (int i = 0; i < n_heads; ++i) hb[i] = det_val(st * 100 + i + 6);
            cudaMemcpy(dq, hq.data(), d_inner * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dk, hk.data(), d_inner * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dv, hv.data(), d_inner * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(df, hf.data(), d_inner * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(db, hb.data(), n_heads * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dg, hg.data(), d_inner * 4, cudaMemcpyHostToDevice);

            kda_decode_fused_f32(dcq_f, dck_f, dcv_f, dq, dk, dv, dwq, dwk, dwv, df, ddtb, dsa, db, dg, dnw, ds_f, do_f,
                                 n_heads, D, lower_bound, eps, nullptr);

            kda_conv1d_silu_w_f32(dcq_u, dq, dwq, dq2, 1, d_inner, 4, nullptr);
            kda_conv1d_silu_w_f32(dck_u, dk, dwk, dk2, 1, d_inner, 4, nullptr);
            kda_conv1d_silu_w_f32(dcv_u, dv, dwv, dv2, 1, d_inner, 4, nullptr);
            kda_gate_f32(df, ddtb, dsa, db, df2, db2, 1, n_heads, D, lower_bound, nullptr);
            kda_recurrent_f32(dq2, dk2, dv2, df2, db2, ds_u, dko, 1, n_heads, D, eps, nullptr);
            kda_norm_gate_f32(dko, dg, dnw, do_u, 1, n_heads, D, eps, nullptr);

            std::vector<float> of(d_inner), ou(d_inner);
            cudaMemcpy(of.data(), do_f, d_inner * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ou.data(), do_u, d_inner * 4, cudaMemcpyDeviceToHost);
            for (int i = 0; i < d_inner; ++i) max_err = std::max(max_err, std::fabs(of[i] - ou[i]));
        }
        std::vector<float> sf(h_s0.size()), su(h_s0.size()), cf(h_cq.size()), cu(h_cq.size());
        cudaMemcpy(sf.data(), ds_f, sf.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(su.data(), ds_u, su.size() * 4, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < sf.size(); ++i) max_err = std::max(max_err, std::fabs(sf[i] - su[i]));
        cudaMemcpy(cf.data(), dcq_f, cf.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(cu.data(), dcq_u, cu.size() * 4, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < cf.size(); ++i) max_err = std::max(max_err, std::fabs(cf[i] - cu[i]));

        for (float* p : {dcq_f, dck_f, dcv_f, ds_f, dcq_u, dck_u, dcv_u, ds_u, dwq, dwk, dwv, ddtb, dsa, dnw,
                         dq, dk, dv, df, db, dg, dq2, dk2, dv2, df2, db2, dko, do_f, do_u})
            cudaFree(p);
        if (max_err > 1e-4f || std::isnan(max_err)) {
            std::fprintf(stderr, "FAIL kda_decode_fused_f32: max_err=%g\n", max_err);
            return 1;
        }
        std::printf("  kda_decode_fused_f32(steps=%d): max_err=%g PASS\n", steps, max_err);
    }

    // 7. MLA-ZHA parity tests (split_rope, build, exact attend budget=1.0, sparse attend + clock eviction)
    {
        const int n_heads = 32, qk_nope = 128, qk_rope = 64, kv_lora = 512, full = 576;
        const int cap = 2304, zring = 1728, C = 64, R = 4, max_chunks = 64;
        const int total_tokens = 2048;
        const float rope_theta = 6000000.0f, eps = 1e-6f, scale = 1.0f / std::sqrt(192.0f);

        // 7a. split_rope_zha vs mla_split_rope_cache_f32
        {
            const int rows = 16, pos0 = 100;
            std::vector<float> h_qa((size_t) rows * n_heads * (qk_nope + qk_rope));
            std::vector<float> h_kva((size_t) rows * full), h_kvn(kv_lora);
            for (size_t i = 0; i < h_qa.size(); ++i) h_qa[i] = det_val((int64_t) i + 10);
            for (size_t i = 0; i < h_kva.size(); ++i) h_kva[i] = det_val((int64_t) i + 500);
            for (size_t i = 0; i < h_kvn.size(); ++i) h_kvn[i] = 0.9f + 0.1f * det_val((int64_t) i + 900);

            float *d_qa = nullptr, *d_kva = nullptr, *d_kvn = nullptr;
            float *d_qn0 = nullptr, *d_qp0 = nullptr, *d_qn1 = nullptr, *d_qp1 = nullptr;
            uint8_t *d_ref_kv = nullptr, *d_leaves = nullptr, *d_ring = nullptr;
            cudaMalloc(&d_qa, h_qa.size() * 4); cudaMalloc(&d_kva, h_kva.size() * 4); cudaMalloc(&d_kvn, h_kvn.size() * 4);
            cudaMalloc(&d_qn0, (size_t) n_heads * rows * qk_nope * 4); cudaMalloc(&d_qp0, (size_t) rows * n_heads * qk_rope * 4);
            cudaMalloc(&d_qn1, (size_t) n_heads * rows * qk_nope * 4); cudaMalloc(&d_qp1, (size_t) rows * n_heads * qk_rope * 4);
            cudaMalloc(&d_ref_kv, (size_t) cap * full); cudaMallocHost(&d_leaves, (size_t) cap * full); cudaMalloc(&d_ring, (size_t) zring * full);
            cudaMemcpy(d_qa, h_qa.data(), h_qa.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_kva, h_kva.data(), h_kva.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_kvn, h_kvn.data(), h_kvn.size() * 4, cudaMemcpyHostToDevice);

            mla_split_rope_cache_f32(d_qa, d_kva, d_kvn, pos0, rows, n_heads, qk_nope, qk_rope, kv_lora, rope_theta, eps,
                                     d_qn0, d_qp0, d_ref_kv, cap, true, nullptr);
            mla_split_rope_zha_f32(d_qa, d_kva, d_kvn, pos0, rows, n_heads, qk_nope, qk_rope, kv_lora, rope_theta, eps,
                                   d_qn1, d_qp1, d_leaves, d_ring, zring, nullptr);
            cudaDeviceSynchronize();

            std::vector<uint8_t> ref_b((size_t) rows * full), ring_b((size_t) rows * full);
            cudaMemcpy(ref_b.data(), d_ref_kv + (size_t) pos0 * full, ref_b.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(ring_b.data(), d_ring + (size_t) (pos0 % zring) * full, ring_b.size(), cudaMemcpyDeviceToHost);
            bool ok = true;
            for (size_t i = 0; i < ref_b.size(); ++i)
                if (ref_b[i] != d_leaves[(size_t) pos0 * full + i] || ref_b[i] != ring_b[i]) ok = false;

            cudaFree(d_qa); cudaFree(d_kva); cudaFree(d_kvn);
            cudaFree(d_qn0); cudaFree(d_qp0); cudaFree(d_qn1); cudaFree(d_qp1);
            cudaFree(d_ref_kv); cudaFreeHost(d_leaves); cudaFree(d_ring);
            if (!ok) {
                std::fprintf(stderr, "FAIL zha_mla_split_rope_parity\n");
                return 1;
            }
            std::printf("  zha_mla_split_rope_parity: PASS\n");
        }

        // 7b. Exact & sparse attend parity against mla_attend_f32 (decode rows=1,4 and prefill rows=32 at pos0=2048)
        std::vector<uint8_t> h_kv((size_t) cap * full);
        for (int t = 0; t < total_tokens + 64; ++t) {
            for (int d = 0; d < full; ++d) {
                const float v = det_val((int64_t) t * full + d + 7) * 2.0f;
                const __nv_fp8_storage_t code = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
                h_kv[(size_t) t * full + d] = (uint8_t) code;
            }
        }
        std::vector<float> h_refs((size_t) R * kv_lora);
        for (size_t i = 0; i < h_refs.size(); ++i) h_refs[i] = det_val((int64_t) i + 1234) * 3.0f;

        uint8_t *d_kv = nullptr, *d_leaves = nullptr, *d_ring = nullptr, *d_sum = nullptr, *d_pool = nullptr;
        float *d_refs = nullptr, *d_bhat = nullptr;
        int *d_owner = nullptr, *d_stamp = nullptr, *d_pmap = nullptr, *d_aux = nullptr;
        float* d_score = nullptr; uint8_t *d_rstar = nullptr, *d_sel = nullptr;
        int *d_sel_list = nullptr, *d_sel_slot = nullptr, *d_sel_count = nullptr;
        void *d_ref_sc = nullptr, *d_zha_sc = nullptr;

        cudaMalloc(&d_kv, (size_t) cap * full);
        cudaMallocHost(&d_leaves, (size_t) cap * full);
        cudaMalloc(&d_ring, (size_t) zring * full);
        cudaMalloc(&d_sum, (size_t) max_chunks * R * full);
        cudaMalloc(&d_bhat, (size_t) max_chunks * R * 4);
        cudaMalloc(&d_refs, h_refs.size() * 4);

        const int P = 64;
        cudaMalloc(&d_pool, (size_t) P * C * full);
        cudaMalloc(&d_owner, (size_t) P * 4);
        cudaMalloc(&d_stamp, (size_t) P * 4);
        cudaMalloc(&d_pmap, (size_t) max_chunks * 4);
        cudaMalloc(&d_aux, (size_t) (P + 2) * 4);

        const size_t hs = (size_t) 32 * n_heads * max_chunks;
        cudaMalloc(&d_score, hs * 4);
        cudaMalloc(&d_rstar, hs);
        cudaMalloc(&d_sel, max_chunks);
        cudaMalloc(&d_sel_list, (size_t) max_chunks * 4);
        cudaMalloc(&d_sel_slot, (size_t) max_chunks * 4);
        cudaMalloc(&d_sel_count, 4);

        cudaMalloc(&d_ref_sc, mla_attend_scratch_bytes(8, n_heads, kv_lora));
        mla_attend_init_scratch(d_ref_sc, 8, n_heads, nullptr);
        const size_t zha_sc_bytes = (8 * 32 * 64 * 2 + 8 * 32 * 64 * kv_lora + 8 * 4 + 32) * 4;
        cudaMalloc(&d_zha_sc, zha_sc_bytes);
        cudaMemset(d_zha_sc, 0, zha_sc_bytes);
        zha_mla_init_dec_scratch(d_zha_sc, nullptr);

        cudaMemcpy(d_kv, h_kv.data(), (size_t) cap * full, cudaMemcpyHostToDevice);
        std::memcpy(d_leaves, h_kv.data(), (size_t) cap * full);
        cudaMemcpy(d_refs, h_refs.data(), h_refs.size() * 4, cudaMemcpyHostToDevice);

        const int built = total_tokens / C;  // 32 chunks
        zha_mla_build_f32(d_refs, d_leaves, 0, 0, built, C, R, scale, d_sum, d_bhat, nullptr);
        const int64_t refill = total_tokens - 1280;
        zha_mla_refill_ring_f32(d_leaves, d_ring, refill, 1280, zring, nullptr);

        float* d_rowmax = nullptr;
        float* d_pk = nullptr;
        cudaMalloc(&d_rowmax, (size_t) 32 * n_heads * sizeof(float));
        cudaMalloc(&d_pk, (size_t) max_chunks * sizeof(float));

        ZhaMlaCache cache{d_pool, P, d_owner, d_stamp, d_pmap, d_aux, 0};
        ZhaMlaWork wk{};
        wk.score = d_score;
        wk.rstar = d_rstar;
        wk.row_max = d_rowmax;
        wk.pk = d_pk;
        wk.sel = d_sel;
        wk.sel_list = d_sel_list;
        wk.sel_slot = d_sel_slot;
        wk.sel_count = d_sel_count;
        wk.split_scratch = d_zha_sc;

        for (int rows : {1, 4, 32}) {
            const int pos0 = total_tokens - rows;
            std::vector<float> h_q((size_t) rows * n_heads * full);
            for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = det_val((int64_t) i + 4321 + rows) * 2.0f;
            float *d_q = nullptr, *d_o_ref = nullptr, *d_o_zha = nullptr;
            cudaMalloc(&d_q, h_q.size() * 4);
            cudaMalloc(&d_o_ref, (size_t) n_heads * rows * kv_lora * 4);
            cudaMalloc(&d_o_zha, (size_t) n_heads * rows * kv_lora * 4);
            cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice);

            mla_attend_f32(d_q, d_kv, pos0, rows, n_heads, kv_lora, qk_rope, cap, true, scale, d_o_ref,
                           (rows <= 8) ? d_ref_sc : nullptr, nullptr);

            // Exact check: budget=1.0, max_sel=63 -> all far chunks selected
            zha_mla_cache_clear(cache, max_chunks, nullptr);
            ZhaMlaParams zp_exact;
            zp_exact.C = C; zp_exact.R = R; zp_exact.recent = 1024; zp_exact.budget = 1.0f; zp_exact.max_sel = 63;
            zha_mla_attend_f32(zp_exact, d_q, d_leaves, d_ring, zring, d_sum, d_bhat, built, max_chunks,
                               pos0, rows, n_heads, scale, cache, wk, d_o_zha, nullptr);

            std::vector<float> o_ref((size_t) n_heads * rows * kv_lora), o_zha((size_t) n_heads * rows * kv_lora);
            cudaMemcpy(o_ref.data(), d_o_ref, o_ref.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(o_zha.data(), d_o_zha, o_zha.size() * 4, cudaMemcpyDeviceToHost);
            float max_err = 0.0f;
            for (size_t i = 0; i < o_ref.size(); ++i) max_err = std::max(max_err, std::fabs(o_ref[i] - o_zha[i]));
            const float tol = (rows <= 8) ? 1e-3f : 2e-3f;
            if (max_err > tol || std::isnan(max_err)) {
                std::fprintf(stderr, "FAIL zha_mla_attend_exact(rows=%d): max_err=%g\n", rows, max_err);
                return 1;
            }
            std::printf("  zha_mla_attend_exact(rows=%d): max_err=%g PASS\n", rows, max_err);

            // Sparse + clock eviction check: budget=0.25, small P=8 (1+4 <= 8)
            ZhaMlaCache small_cache{d_pool, 8, d_owner, d_stamp, d_pmap, d_aux, 0};
            zha_mla_cache_clear(small_cache, max_chunks, nullptr);
            ZhaMlaParams zp_sparse;
            zp_sparse.C = C; zp_sparse.R = R; zp_sparse.recent = 1024; zp_sparse.budget = 0.25f; zp_sparse.max_sel = 4;
            zha_mla_attend_f32(zp_sparse, d_q, d_leaves, d_ring, zring, d_sum, d_bhat, built, max_chunks,
                               pos0, rows, n_heads, scale, small_cache, wk, d_o_zha, nullptr);
            cudaMemcpy(o_zha.data(), d_o_zha, o_zha.size() * 4, cudaMemcpyDeviceToHost);
            double dot = 0.0, n0 = 0.0, n1 = 0.0;
            for (size_t i = 0; i < o_ref.size(); ++i) {
                if (std::isnan(o_zha[i]) || std::isinf(o_zha[i])) {
                    std::fprintf(stderr, "FAIL zha_mla_attend_sparse(rows=%d): NaN/Inf\n", rows);
                    return 1;
                }
                dot += (double) o_ref[i] * o_zha[i];
                n0 += (double) o_ref[i] * o_ref[i];
                n1 += (double) o_zha[i] * o_zha[i];
            }
            const double cos_sim = dot / (std::sqrt(n0) * std::sqrt(n1) + 1e-12);
            if (cos_sim < 0.98) {
                std::fprintf(stderr, "FAIL zha_mla_attend_sparse(rows=%d): cos_sim=%g\n", rows, cos_sim);
                return 1;
            }
            std::printf("  zha_mla_attend_sparse(rows=%d): cos_sim=%.5f PASS\n", rows, cos_sim);

            cudaFree(d_q); cudaFree(d_o_ref); cudaFree(d_o_zha);
        }

        // 7c. Negative-score ZHA exact decode parity (catches non--INFINITY sink in split_scratch)
        {
            const int pos0 = total_tokens - 1;
            std::vector<uint8_t> neg_kv((size_t) cap * full, 0x38);  // 1.0f in FP8 E4M3
            cudaMemcpy(d_kv, neg_kv.data(), (size_t) cap * full, cudaMemcpyHostToDevice);
            std::memcpy(d_leaves, neg_kv.data(), (size_t) cap * full);
            zha_mla_build_f32(d_refs, d_leaves, 0, 0, built, C, R, scale, d_sum, d_bhat, nullptr);
            zha_mla_refill_ring_f32(d_leaves, d_ring, refill, 1280, zring, nullptr);

            std::vector<float> h_q((size_t) n_heads * full, -0.08f);  // dot ~ -3.33 < 0
            float *d_q = nullptr, *d_o_ref = nullptr, *d_o_zha = nullptr;
            cudaMalloc(&d_q, h_q.size() * 4);
            cudaMalloc(&d_o_ref, (size_t) n_heads * kv_lora * 4);
            cudaMalloc(&d_o_zha, (size_t) n_heads * kv_lora * 4);
            cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice);

            mla_attend_f32(d_q, d_kv, pos0, 1, n_heads, kv_lora, qk_rope, cap, true, scale, d_o_ref,
                           d_ref_sc, nullptr);
            zha_mla_cache_clear(cache, max_chunks, nullptr);
            ZhaMlaParams zp_exact;
            zp_exact.C = C; zp_exact.R = R; zp_exact.recent = 1024; zp_exact.budget = 1.0f; zp_exact.max_sel = 63;
            zha_mla_attend_f32(zp_exact, d_q, d_leaves, d_ring, zring, d_sum, d_bhat, built, max_chunks,
                               pos0, 1, n_heads, scale, cache, wk, d_o_zha, nullptr);

            std::vector<float> o_ref((size_t) n_heads * kv_lora), o_zha((size_t) n_heads * kv_lora);
            cudaMemcpy(o_ref.data(), d_o_ref, o_ref.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(o_zha.data(), d_o_zha, o_zha.size() * 4, cudaMemcpyDeviceToHost);
            float max_err = 0.0f;
            for (size_t i = 0; i < o_ref.size(); ++i) max_err = std::max(max_err, std::fabs(o_ref[i] - o_zha[i]));
            if (max_err > 1e-3f || std::isnan(max_err)) {
                std::fprintf(stderr, "FAIL zha_mla_attend_neg_scores: max_err=%g\n", max_err);
                return 1;
            }
            std::printf("  zha_mla_attend_neg_scores: max_err=%g PASS\n", max_err);
            cudaFree(d_q); cudaFree(d_o_ref); cudaFree(d_o_zha);
        }

        cudaFree(d_rowmax);
        cudaFree(d_pk);
        cudaFree(d_kv); cudaFreeHost(d_leaves); cudaFree(d_ring); cudaFree(d_sum); cudaFree(d_bhat); cudaFree(d_refs);
        cudaFree(d_pool); cudaFree(d_owner); cudaFree(d_stamp); cudaFree(d_pmap); cudaFree(d_aux);
        cudaFree(d_score); cudaFree(d_rstar); cudaFree(d_sel); cudaFree(d_sel_list); cudaFree(d_sel_slot);
        cudaFree(d_sel_count); cudaFree(d_ref_sc); cudaFree(d_zha_sc);
    }

    // Group router + ResidentTabs route-prior parity
    {
        const int ne = 64, top_k = 4, n_grp = 4, topk_grp = 2;
        const float scale = 2.0f;
        std::vector<float> logits(ne, 0.0f);
        logits[1] = 0.0f;   // sig = 0.50
        logits[2] = 0.2f;   // sig ~ 0.5498
        logits[3] = 0.4f;   // sig ~ 0.5987
        logits[4] = 0.6f;   // sig ~ 0.6457
        logits[5] = 0.1f;   // sig ~ 0.5250 -> boosted by +0.08 -> 0.6050 > 0.5987
        std::vector<int32_t> tab(ne, -1);
        tab[5] = 0;

        float* d_logits = nullptr;
        int32_t *d_tab = nullptr, *d_ids = nullptr;
        float* d_w = nullptr;
        cudaMalloc(&d_logits, ne * sizeof(float));
        cudaMalloc(&d_tab, ne * sizeof(int32_t));
        cudaMalloc(&d_ids, top_k * sizeof(int32_t));
        cudaMalloc(&d_w, top_k * sizeof(float));
        cudaMemcpy(d_logits, logits.data(), ne * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tab, tab.data(), ne * sizeof(int32_t), cudaMemcpyHostToDevice);

        basalt::kernels::ResidentTabs held{};
        held.add(d_tab);

        std::vector<int32_t> ids(top_k);
        std::vector<float> w(top_k);
        group_router_select_f32(d_logits, nullptr, held, 1, ne, top_k, n_grp, topk_grp, scale, d_ids, d_w, 0.0f, nullptr);
        cudaMemcpy(ids.data(), d_ids, top_k * sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (ids[0] != 4 || ids[1] != 3 || ids[2] != 2 || ids[3] != 5) {
            std::fprintf(stderr, "FAIL group_router_route_prior(0): got %d,%d,%d,%d\n", ids[0], ids[1], ids[2], ids[3]);
            return 1;
        }

        group_router_select_f32(d_logits, nullptr, held, 1, ne, top_k, n_grp, topk_grp, scale, d_ids, d_w, 0.08f, nullptr);
        cudaMemcpy(ids.data(), d_ids, top_k * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(w.data(), d_w, top_k * sizeof(float), cudaMemcpyDeviceToHost);
        if (ids[0] != 4 || ids[1] != 5 || ids[2] != 3 || ids[3] != 2) {
            std::fprintf(stderr, "FAIL group_router_route_prior(0.08): got %d,%d,%d,%d\n", ids[0], ids[1], ids[2], ids[3]);
            return 1;
        }
        const float sig5 = 1.0f / (1.0f + std::exp(-0.1f));
        const float sig2 = 1.0f / (1.0f + std::exp(-0.2f));
        const float sig3 = 1.0f / (1.0f + std::exp(-0.4f));
        const float sig4 = 1.0f / (1.0f + std::exp(-0.6f));
        const float exp_w1 = scale * sig5 / (sig4 + sig5 + sig3 + sig2);
        if (std::fabs(w[1] - exp_w1) > 1e-5f) {
            std::fprintf(stderr, "FAIL group_router_route_prior weight: got %g expected %g\n", w[1], exp_w1);
            return 1;
        }

        // Unbiased group selection: held experts in losing group 3 must NOT hijack winning groups 0 and 1
        std::fill(logits.begin(), logits.end(), -10.0f);
        logits[0] = 0.25f; logits[1] = 0.25f;   // group 0: unheld
        logits[16] = 0.20f; logits[17] = 0.20f; // group 1: unheld
        logits[48] = 0.15f; logits[49] = 0.15f; // group 3: lower unbiased score, but held
        std::fill(tab.begin(), tab.end(), -1);
        tab[48] = 0; tab[49] = 0;
        cudaMemcpy(d_logits, logits.data(), ne * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tab, tab.data(), ne * sizeof(int32_t), cudaMemcpyHostToDevice);
        group_router_select_f32(d_logits, nullptr, held, 1, ne, top_k, n_grp, topk_grp, scale, d_ids, d_w, 0.08f, nullptr);
        cudaMemcpy(ids.data(), d_ids, top_k * sizeof(int32_t), cudaMemcpyDeviceToHost);
        for (int k = 0; k < top_k; ++k) {
            if (ids[k] >= 48) {
                std::fprintf(stderr, "FAIL group_router_route_prior group_hijack: picked %d\n", ids[k]);
                return 1;
            }
        }
        std::printf("  group_router_route_prior: PASS\n");
        cudaFree(d_logits); cudaFree(d_tab); cudaFree(d_ids); cudaFree(d_w);
    }

    // KDA non-mutating verify + replay commit parity (n_keep = 1, 2, 4)
    {
        const int nh = 4, hd = 128, di = nh * hd, k_conv = 4, rows = 4;
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        auto rand_vec = [&](size_t n) {
            std::vector<float> v(n);
            for (float& x : v) x = dist(rng);
            return v;
        };
        const auto h0_q = rand_vec((size_t) (k_conv - 1) * di);
        const auto h0_k = rand_vec((size_t) (k_conv - 1) * di);
        const auto h0_v = rand_vec((size_t) (k_conv - 1) * di);
        const auto s0 = rand_vec((size_t) nh * hd * hd);
        const auto q_raw = rand_vec((size_t) rows * di);
        const auto k_raw = rand_vec((size_t) rows * di);
        const auto v_raw = rand_vec((size_t) rows * di);
        const auto w_q = rand_vec((size_t) di * k_conv);
        const auto w_k = rand_vec((size_t) di * k_conv);
        const auto w_v = rand_vec((size_t) di * k_conv);
        const auto f_raw = rand_vec((size_t) rows * di);
        const auto dt_b = rand_vec((size_t) di);
        std::vector<float> ssm_a(nh, -1.0f);
        const auto beta_raw = rand_vec((size_t) rows * nh);

        float *cq = nullptr, *ck = nullptr, *cv = nullptr, *st = nullptr;
        float *dq_raw = nullptr, *dk_raw = nullptr, *dv_raw = nullptr;
        float *dwq = nullptr, *dwk = nullptr, *dwv = nullptr;
        float *dq2 = nullptr, *dk2 = nullptr, *dv2 = nullptr;
        float *df_raw = nullptr, *ddt = nullptr, *da = nullptr, *db_raw = nullptr, *dg = nullptr, *db = nullptr, *dout = nullptr;
        float *cq_ref = nullptr, *ck_ref = nullptr, *cv_ref = nullptr, *st_ref = nullptr;
        auto alloc_copy = [&](float*& p, const std::vector<float>& src) {
            cudaMalloc(&p, src.size() * 4);
            cudaMemcpy(p, src.data(), src.size() * 4, cudaMemcpyHostToDevice);
        };
        alloc_copy(dq_raw, q_raw); alloc_copy(dk_raw, k_raw); alloc_copy(dv_raw, v_raw);
        alloc_copy(dwq, w_q); alloc_copy(dwk, w_k); alloc_copy(dwv, w_v);
        alloc_copy(df_raw, f_raw); alloc_copy(ddt, dt_b); alloc_copy(da, ssm_a); alloc_copy(db_raw, beta_raw);
        cudaMalloc(&dq2, rows * di * 4); cudaMalloc(&dk2, rows * di * 4); cudaMalloc(&dv2, rows * di * 4);
        cudaMalloc(&dg, rows * di * 4); cudaMalloc(&db, rows * nh * 4); cudaMalloc(&dout, rows * di * 4);
        cudaMalloc(&cq, (k_conv - 1) * di * 4); cudaMalloc(&ck, (k_conv - 1) * di * 4); cudaMalloc(&cv, (k_conv - 1) * di * 4);
        cudaMalloc(&st, nh * hd * hd * 4);
        cudaMalloc(&cq_ref, (k_conv - 1) * di * 4); cudaMalloc(&ck_ref, (k_conv - 1) * di * 4); cudaMalloc(&cv_ref, (k_conv - 1) * di * 4);
        cudaMalloc(&st_ref, nh * hd * hd * 4);

        for (int n_keep : {1, 2, 4}) {
            cudaMemcpy(cq, h0_q.data(), h0_q.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(ck, h0_k.data(), h0_k.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(cv, h0_v.data(), h0_v.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(st, s0.data(), s0.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(cq_ref, h0_q.data(), h0_q.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(ck_ref, h0_k.data(), h0_k.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(cv_ref, h0_v.data(), h0_v.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(st_ref, s0.data(), s0.size() * 4, cudaMemcpyHostToDevice);

            // Non-mutating verify on `rows = 4`, then commit `n_keep`
            kda_conv1d_silu_w_f32(cq, dq_raw, dwq, dq2, rows, di, k_conv, nullptr, /*commit=*/false);
            kda_conv1d_silu_w_f32(ck, dk_raw, dwk, dk2, rows, di, k_conv, nullptr, /*commit=*/false);
            kda_conv1d_silu_w_f32(cv, dv_raw, dwv, dv2, rows, di, k_conv, nullptr, /*commit=*/false);
            kda_gate_f32(df_raw, ddt, da, db_raw, dg, db, rows, nh, hd, -5.0f, nullptr);
            kda_recurrent_f32(dq2, dk2, dv2, dg, db, st, dout, rows, nh, hd, 1e-6f, nullptr, /*commit=*/false);
            kda_commit_window_f32(cq, ck, cv, dq_raw, dk_raw, dv_raw, dk2, dv2, dg, db, st, n_keep, nh, hd, k_conv, 1e-6f, nullptr);

            // Reference: mutating run on `n_keep`
            kda_conv1d_silu_w_f32(cq_ref, dq_raw, dwq, dq2, n_keep, di, k_conv, nullptr, /*commit=*/true);
            kda_conv1d_silu_w_f32(ck_ref, dk_raw, dwk, dk2, n_keep, di, k_conv, nullptr, /*commit=*/true);
            kda_conv1d_silu_w_f32(cv_ref, dv_raw, dwv, dv2, n_keep, di, k_conv, nullptr, /*commit=*/true);
            kda_gate_f32(df_raw, ddt, da, db_raw, dg, db, n_keep, nh, hd, -5.0f, nullptr);
            kda_recurrent_f32(dq2, dk2, dv2, dg, db, st_ref, dout, n_keep, nh, hd, 1e-6f, nullptr, /*commit=*/true);

            auto check_eq = [&](float* a, float* b, size_t n, const char* tag) {
                std::vector<float> ha(n), hb(n);
                cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hb.data(), b, n * 4, cudaMemcpyDeviceToHost);
                float mx = 0.0f;
                for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(ha[i] - hb[i]));
                if (mx > 1e-6f || std::isnan(mx)) {
                    std::fprintf(stderr, "FAIL kda_verify_and_commit(n_keep=%d, %s): max_err=%g\n", n_keep, tag, mx);
                    return false;
                }
                return true;
            };
            if (!check_eq(cq, cq_ref, h0_q.size(), "conv_q") ||
                !check_eq(ck, ck_ref, h0_k.size(), "conv_k") ||
                !check_eq(cv, cv_ref, h0_v.size(), "conv_v") ||
                !check_eq(st, st_ref, s0.size(), "state"))
                return 1;
        }
        std::printf("  kda_verify_and_commit(n_keep=1,2,4): PASS\n");
        cudaFree(cq); cudaFree(ck); cudaFree(cv); cudaFree(st);
        cudaFree(cq_ref); cudaFree(ck_ref); cudaFree(cv_ref); cudaFree(st_ref);
        cudaFree(dq_raw); cudaFree(dk_raw); cudaFree(dv_raw);
        cudaFree(dwq); cudaFree(dwk); cudaFree(dwv);
        cudaFree(dq2); cudaFree(dk2); cudaFree(dv2);
        cudaFree(df_raw); cudaFree(ddt); cudaFree(da); cudaFree(db_raw); cudaFree(dg); cudaFree(db); cudaFree(dout);
    }

    // MTP argmax_prob_f32 parity
    {
        const int nv = 1024;
        std::vector<float> lg(nv, -4.0f);
        lg[333] = 2.0f;
        lg[777] = 5.0f;
        float *d_lg = nullptr, *d_pr = nullptr;
        int32_t* d_id = nullptr;
        cudaMalloc(&d_lg, nv * 4); cudaMalloc(&d_pr, 4); cudaMalloc(&d_id, 4);
        cudaMemcpy(d_lg, lg.data(), nv * 4, cudaMemcpyHostToDevice);
        argmax_prob_f32(d_lg, nv, d_id, d_pr, nullptr);
        int32_t id = -1; float pr = 0.0f;
        cudaMemcpy(&id, d_id, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&pr, d_pr, 4, cudaMemcpyDeviceToHost);
        double sum = 0.0;
        for (float x : lg) sum += std::exp((double) x - 5.0);
        const float exp_pr = (float) (1.0 / sum);
        if (id != 777 || std::fabs(pr - exp_pr) > 1e-5f) {
            std::fprintf(stderr, "FAIL argmax_prob_f32: id=%d prob=%g expected=%g\n", id, pr, exp_pr);
            return 1;
        }
        std::printf("  argmax_prob_f32: PASS\n");
        cudaFree(d_lg); cudaFree(d_pr); cudaFree(d_id);
    }

    // M-RoPE 3D parity (pairs 0..23 H/W interleaved, 24..31 T)
    {
        const int rows = 2, n_heads = 2, qk_nope = 4, qk_rope = 64, kv_lora = 512, cap = 8;
        const int qk_head = qk_nope + qk_rope, stride = kv_lora + qk_rope;
        const float theta = 6000000.0f, eps = 1e-6f;
        std::vector<float> hq((size_t) rows * n_heads * qk_head);
        for (size_t idx = 0; idx < hq.size(); ++idx) hq[idx] = 0.1f + 0.01f * (float) (idx % 17);
        std::vector<float> hkv((size_t) rows * stride, 0.5f);
        std::vector<float> hnw(kv_lora, 1.0f);
        const int32_t pos3d[6] = {10, 12, 17, 10, 13, 19};
        float *dq = nullptr, *dkv = nullptr, *dnw = nullptr, *dqn = nullptr, *dqp = nullptr;
        uint16_t* dcache = nullptr;
        int32_t* dpos = nullptr;
        cudaMalloc(&dq, hq.size() * 4); cudaMalloc(&dkv, hkv.size() * 4); cudaMalloc(&dnw, hnw.size() * 4);
        cudaMalloc(&dqn, (size_t) n_heads * rows * qk_nope * 4); cudaMalloc(&dqp, (size_t) rows * n_heads * qk_rope * 4);
        cudaMalloc(&dcache, (size_t) cap * stride * 2); cudaMalloc(&dpos, sizeof(pos3d));
        cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dkv, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dnw, hnw.data(), hnw.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dpos, pos3d, sizeof(pos3d), cudaMemcpyHostToDevice);
        mla_split_rope_cache_f32(dq, dkv, dnw, 0, rows, n_heads, qk_nope, qk_rope, kv_lora, theta, eps, dqn, dqp,
                                 dcache, cap, /*fp8=*/false, nullptr, dpos, -1);
        std::vector<float> qp((size_t) rows * n_heads * qk_rope);
        cudaMemcpy(qp.data(), dqp, qp.size() * 4, cudaMemcpyDeviceToHost);
        float mx = 0.0f;
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < 32; ++i) {
                const int rp = (i < 24) ? pos3d[r * 3 + ((i & 1) ? 2 : 1)] : pos3d[r * 3];
                const float inv = std::pow(theta, -2.0f * (float) i / (float) qk_rope);
                const float ang = (float) rp * inv;
                const size_t qbase = (size_t) r * n_heads * qk_head + qk_nope;
                const float x0 = hq[qbase + 2 * i];
                const float x1 = hq[qbase + 2 * i + 1];
                const float e0 = x0 * std::cos(ang) - x1 * std::sin(ang);
                const float e1 = x0 * std::sin(ang) + x1 * std::cos(ang);
                mx = std::max(mx, std::fabs(qp[r * n_heads * qk_rope + 2 * i] - e0));
                mx = std::max(mx, std::fabs(qp[r * n_heads * qk_rope + 2 * i + 1] - e1));
            }
        }
        if (mx > 1e-5f || std::isnan(mx)) {
            std::fprintf(stderr, "FAIL mla_mrope_3d_parity: max_err=%g\n", mx);
            return 1;
        }
        std::printf("  mla_mrope_3d_parity: max_err=%g PASS\n", mx);
        cudaFree(dq); cudaFree(dkv); cudaFree(dnw); cudaFree(dqn); cudaFree(dqp); cudaFree(dcache); cudaFree(dpos);
    }

    std::printf("bailingmoe3_kernels_parity: PASS\n");
    return 0;
}
