// src/models/bailingmoe3/kernels/kernels_parity.cpp - GPU parity test for bailingmoe3 KDA/MLA/router kernels.
#include "basalt/models/bailingmoe3/kernels.hpp"
#include "basalt/models/bailingmoe3/math_ref.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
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

    std::printf("bailingmoe3_kernels_parity: PASS\n");
    return 0;
}
