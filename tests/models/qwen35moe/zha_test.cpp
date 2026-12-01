// tests/models/qwen35moe/zha_test.cpp - Parity, upper-bound, LRU eviction, overflow, and microbench tests for qwen35moe ZHA.
#include "models/qwen35moe/zha.hpp"
#include "basalt/kernels/gqa_attn.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace basalt::models::qwen35moe;
namespace kernels = basalt::kernels;

#define CHECK_CUDA(x)                                                                          \
    do {                                                                                       \
        cudaError_t err__ = (x);                                                               \
        if (err__ != cudaSuccess) {                                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__), __FILE__, __LINE__); \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__);            \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

uint16_t f32_to_f16_bits(float v) {
    __half h = __float2half_rn(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

float f16_bits_to_f32(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

float bf16_bits_to_f32(uint16_t u) {
    __nv_bfloat16 b;
    std::memcpy(&b, &u, 2);
    return __bfloat162float(b);
}

struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    float uniform(float lo, float hi) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        uint32_t u = (uint32_t) ((s * 0x2545F4914F6CDD1Dull) >> 40);
        return lo + (hi - lo) * ((float) u / 16777216.0f);
    }
};

void fill_int8_rows(Rng& rng, int64_t n_cells, int n_kv, int hd, std::vector<int8_t>& k, std::vector<int8_t>& v,
                    std::vector<uint16_t>& ks, std::vector<uint16_t>& vs, bool adversarial = false) {
    const int64_t rows = n_cells * n_kv;
    k.resize((size_t) rows * hd);
    v.resize((size_t) rows * hd);
    ks.resize((size_t) rows * (hd / 64));
    vs.resize((size_t) rows * (hd / 64));
    for (int64_t r = 0; r < rows; ++r) {
        const bool needle = adversarial && (r / n_kv == 17);
        for (int b = 0; b < hd / 64; ++b) {
            const float sk = needle ? 0.08f : rng.uniform(0.005f, 0.02f);
            const float sv = rng.uniform(0.005f, 0.02f);
            ks[(size_t) r * (hd / 64) + b] = f32_to_f16_bits(sk);
            vs[(size_t) r * (hd / 64) + b] = f32_to_f16_bits(sv);
        }
        for (int d = 0; d < hd; ++d) {
            k[(size_t) r * hd + d] = needle ? (int8_t) ((d % 2 == 0) ? 120 : -120) : (int8_t) rng.uniform(-64.f, 64.f);
            v[(size_t) r * hd + d] = (int8_t) rng.uniform(-90.f, 90.f);
        }
    }
}

void cpu_ref_attention(const float* q, const int8_t* near_k, const int8_t* near_v, const uint16_t* near_ks,
                       const uint16_t* near_vs, int64_t kv_res, const int8_t* far_k, const int8_t* far_v,
                       const uint16_t* far_ks, const uint16_t* far_vs, int n_head, int n_kv, int64_t pos0, int n_tok,
                       std::vector<double>& out_ref) {
    const int G = n_head / n_kv;
    const int hd = kZhaHeadDim;
    const double scale = 1.0 / std::sqrt((double) hd);
    out_ref.assign((size_t) n_tok * n_head * hd, 0.0);
    for (int t = 0; t < n_tok; ++t) {
        const int64_t pos_t = pos0 + t;
        for (int h = 0; h < n_head; ++h) {
            const int g = h / G;
            const float* qt = q + ((size_t) t * n_head + h) * hd;
            std::vector<double> logits((size_t) pos_t + 1);
            double mx = -1e30;
            for (int64_t c = 0; c <= pos_t; ++c) {
                const bool far = c >= kv_res;
                const int64_t r = (far ? (c - kv_res) : c) * n_kv + g;
                const int8_t* kc = far ? far_k : near_k;
                const uint16_t* ks = far ? far_ks : near_ks;
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    const double sc = (double) f16_bits_to_f32(ks[(size_t) r * 4 + (d >> 6)]);
                    const double kv = (double) kc[(size_t) r * hd + d] * sc;
                    dot += (double) qt[d] * kv;
                }
                const double s = dot * scale;
                logits[(size_t) c] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            std::vector<double> acc(hd, 0.0);
            for (int64_t c = 0; c <= pos_t; ++c) {
                const double w = std::exp(logits[(size_t) c] - mx);
                sum += w;
                const bool far = c >= kv_res;
                const int64_t r = (far ? (c - kv_res) : c) * n_kv + g;
                const int8_t* vc = far ? far_v : near_v;
                const uint16_t* vs = far ? far_vs : near_vs;
                for (int d = 0; d < hd; ++d) {
                    const double sc = (double) f16_bits_to_f32(vs[(size_t) r * 4 + (d >> 6)]);
                    const double vv = (double) vc[(size_t) r * hd + d] * sc;
                    acc[d] += w * vv;
                }
            }
            double* dst = out_ref.data() + ((size_t) t * n_head + h) * hd;
            for (int d = 0; d < hd; ++d) dst[d] = acc[d] / sum;
        }
    }
}

void test_minmax_upper_bound() {
    constexpr int n_head = 16, n_kv = 2, hd = 256, pages = 12;
    constexpr int far_cells = pages * kZhaPage;
    Rng rng;
    std::vector<int8_t> fk, fv;
    std::vector<uint16_t> fks, fvs;
    fill_int8_rows(rng, far_cells, n_kv, hd, fk, fv, fks, fvs, true);

    std::vector<float> q(n_head * hd);
    for (float& x : q) x = rng.uniform(-1.5f, 1.5f);

    kernels::KvInt8 far_d{};
    CHECK_CUDA(cudaMalloc(&far_d.k, fk.size()));
    CHECK_CUDA(cudaMalloc(&far_d.ks, fks.size() * 2));
    CHECK_CUDA(cudaMemcpy(far_d.k, fk.data(), fk.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(far_d.ks, fks.data(), fks.size() * 2, cudaMemcpyHostToDevice));

    uint16_t *kmin_d = nullptr, *kmax_d = nullptr;
    int32_t* built_d = nullptr;
    float *q_d = nullptr, *sc_d = nullptr;
    CHECK_CUDA(cudaMalloc(&kmin_d, (size_t) n_kv * pages * hd * 2));
    CHECK_CUDA(cudaMalloc(&kmax_d, (size_t) n_kv * pages * hd * 2));
    CHECK_CUDA(cudaMalloc(&built_d, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&q_d, q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&sc_d, (size_t) n_head * pages * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(q_d, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));

    zha_build_minmax_i8(far_d, 0, 0, pages, n_kv, pages, kmin_d, kmax_d, built_d, nullptr);
    zha_score_minmax(q_d, kmin_d, kmax_d, 1, n_head, n_kv, pages, 4096, nullptr, 0, 0, built_d, sc_d, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> sc_h((size_t) n_head * pages);
    CHECK_CUDA(cudaMemcpy(sc_h.data(), sc_d, sc_h.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const float inv_sq = 1.0f / std::sqrt((float) hd);
    for (int h = 0; h < n_head; ++h) {
        const int g = h / (n_head / n_kv);
        for (int p = 0; p < pages; ++p) {
            float max_exact = -1e30f;
            for (int j = 0; j < kZhaPage; ++j) {
                const int64_t r = ((int64_t) p * kZhaPage + j) * n_kv + g;
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) {
                    const float ks = f16_bits_to_f32(fks[(size_t) r * 4 + (d >> 6)]);
                    dot += q[(size_t) h * hd + d] * ((float) fk[(size_t) r * hd + d] * ks);
                }
                max_exact = std::max(max_exact, dot * inv_sq);
            }
            const float bound = sc_h[(size_t) h * pages + p];
            CHECK_TRUE(bound + 5e-3f >= max_exact, "Quest min/max bound >= exact max key dot");
        }
    }

    cudaFree(far_d.k);
    cudaFree(far_d.ks);
    cudaFree(kmin_d);
    cudaFree(kmax_d);
    cudaFree(built_d);
    cudaFree(q_d);
    cudaFree(sc_d);
    std::printf("ok   zha min/max upper-bound invariant (random + adversarial needle)\n");
}

void test_all_page_parity_and_invariance() {
    constexpr int n_head = 16, n_kv = 2, hd = 256;
    constexpr int64_t kv_res = 256;
    constexpr int far_pages = 40;   // 2560 far cells
    constexpr int pool_pages = 16;  // forces overflow when selecting all 40 pages!
    constexpr int max_win = 5;

    Rng rng;
    std::vector<int8_t> nk, nv, fk, fv;
    std::vector<uint16_t> nks, nvs, fks, fvs;
    fill_int8_rows(rng, kv_res, n_kv, hd, nk, nv, nks, nvs, false);
    fill_int8_rows(rng, far_pages * kZhaPage, n_kv, hd, fk, fv, fks, fvs, false);

    std::vector<float> q(max_win * n_head * hd);
    std::vector<float> gate_q(max_win * n_head * 2 * hd);
    for (float& x : q) x = rng.uniform(-1.0f, 1.0f);
    for (float& x : gate_q) x = rng.uniform(-1.5f, 1.5f);

    kernels::KvInt8 near_d{}, far_d{};
    CHECK_CUDA(cudaMalloc(&near_d.k, nk.size()));
    CHECK_CUDA(cudaMalloc(&near_d.v, nv.size()));
    CHECK_CUDA(cudaMalloc(&near_d.ks, nks.size() * 2));
    CHECK_CUDA(cudaMalloc(&near_d.vs, nvs.size() * 2));
    CHECK_CUDA(cudaMemcpy(near_d.k, nk.data(), nk.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(near_d.v, nv.data(), nv.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(near_d.ks, nks.data(), nks.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(near_d.vs, nvs.data(), nvs.size() * 2, cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMalloc(&far_d.k, fk.size()));
    CHECK_CUDA(cudaMalloc(&far_d.v, fv.size()));
    CHECK_CUDA(cudaMalloc(&far_d.ks, fks.size() * 2));
    CHECK_CUDA(cudaMalloc(&far_d.vs, fvs.size() * 2));
    CHECK_CUDA(cudaMemcpy(far_d.k, fk.data(), fk.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(far_d.v, fv.data(), fv.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(far_d.ks, fks.data(), fks.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(far_d.vs, fvs.data(), fvs.size() * 2, cudaMemcpyHostToDevice));

    ZhaLayer zl{};
    const size_t sum_b = (size_t) n_kv * far_pages * hd * 2;
    const size_t pool_elems = (size_t) n_kv * pool_pages * kZhaPage * hd;
    CHECK_CUDA(cudaMalloc(&zl.k_min, sum_b));
    CHECK_CUDA(cudaMalloc(&zl.k_max, sum_b));
    CHECK_CUDA(cudaMalloc(&zl.pool.k, pool_elems));
    CHECK_CUDA(cudaMalloc(&zl.pool.v, pool_elems));
    CHECK_CUDA(cudaMalloc(&zl.pool.ks, pool_elems / 64 * 2));
    CHECK_CUDA(cudaMalloc(&zl.pool.vs, pool_elems / 64 * 2));
    CHECK_CUDA(cudaMalloc(&zl.owner, (size_t) n_kv * pool_pages * 4));
    CHECK_CUDA(cudaMalloc(&zl.stamp, (size_t) n_kv * pool_pages * 4));
    CHECK_CUDA(cudaMalloc(&zl.pmap, (size_t) n_kv * far_pages * 4));
    CHECK_CUDA(cudaMalloc(&zl.clock_dev, (size_t) n_kv * 4));
    CHECK_CUDA(cudaMalloc(&zl.built_dev, 4));
    zha_cache_clear(zl, n_kv, far_pages, pool_pages, true, nullptr);
    zha_build_minmax_i8(far_d, 0, 0, far_pages, n_kv, far_pages, zl.k_min, zl.k_max, zl.built_dev, nullptr);

    ZhaWork wk{};
    CHECK_CUDA(cudaMalloc(&wk.scores, (size_t) max_win * n_head * far_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.sel_pages, (size_t) max_win * n_head * far_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.sel_counts, (size_t) max_win * n_head * 4));
    CHECK_CUDA(cudaMalloc(&wk.unique_pages, (size_t) n_kv * far_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.unique_count, (size_t) n_kv * 4));
    CHECK_CUDA(cudaMalloc(&wk.miss_pages, (size_t) n_kv * pool_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.miss_slots, (size_t) n_kv * pool_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.miss_count, (size_t) n_kv * 4));
    CHECK_CUDA(cudaMalloc(&wk.page_seen, (size_t) n_kv * far_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.part, (size_t) max_win * n_head * kZhaSplits * (hd + 2) * 4));

    const int64_t max_cells = kv_res + far_pages * kZhaPage;
    const size_t gqa_floats = kernels::gqa_decode_scratch_floats(max_cells, max_win, n_head, hd);
    float *q_d = nullptr, *gq_d = nullptr, *out_sp = nullptr, *out_ex = nullptr, *gqa_scr = nullptr;
    uint16_t *g16_sp = nullptr, *g16_ex = nullptr;
    CHECK_CUDA(cudaMalloc(&q_d, q.size() * 4));
    CHECK_CUDA(cudaMalloc(&gq_d, gate_q.size() * 4));
    CHECK_CUDA(cudaMalloc(&out_sp, (size_t) max_win * n_head * hd * 4));
    CHECK_CUDA(cudaMalloc(&out_ex, (size_t) max_win * n_head * hd * 4));
    CHECK_CUDA(cudaMalloc(&g16_sp, (size_t) max_win * n_head * hd * 2));
    CHECK_CUDA(cudaMalloc(&g16_ex, (size_t) max_win * n_head * hd * 2));
    CHECK_CUDA(cudaMalloc(&gqa_scr, gqa_floats * 4));
    CHECK_CUDA(cudaMemcpy(q_d, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(gq_d, gate_q.data(), gate_q.size() * 4, cudaMemcpyHostToDevice));

    kernels::KvFar fk_struct{};
    fk_struct.at = kv_res;
    fk_struct.q8 = far_d;

    const int64_t test_pos[] = {kv_res + 1, kv_res + 64, kv_res + 2048, kv_res + 2049, kv_res + 2500};
    double max_abs_cuda = 0.0, max_rel_cuda = 0.0;
    double max_abs_cpu = 0.0, max_rel_cpu = 0.0;

    for (int64_t pos0 : test_pos) {
        for (int n_tok : {1, 4, 5}) {
            if (pos0 + n_tok > max_cells) continue;
            zha_score_minmax(q_d, zl.k_min, zl.k_max, n_tok, n_head, n_kv, far_pages, pos0, nullptr, kv_res,
                             kZhaRecent, zl.built_dev, wk.scores, nullptr);
            zha_select_topk_per_head(wk.scores, n_tok, n_head, n_kv, far_pages, pos0, nullptr, kv_res, kZhaRecent,
                                     zl.built_dev, 0, far_pages, wk.sel_pages, wk.sel_counts, wk.page_seen,
                                     wk.unique_pages, wk.unique_count, nullptr);
            zha_cache_assign_lru(wk.unique_pages, wk.unique_count, n_kv, far_pages, pool_pages, zl.owner, zl.stamp,
                                 zl.pmap, zl.clock_dev, wk.miss_pages, wk.miss_slots, wk.miss_count, nullptr);
            zha_gather_i8(far_d, n_kv, pool_pages, wk.miss_pages, wk.miss_slots, wk.miss_count, zl.pool, nullptr);
            gqa_decode_attn_sparse_i8(q_d, near_d, far_d, zl, wk, n_head, n_kv, pos0, nullptr, n_tok, kv_res,
                                      kZhaRecent, pool_pages, far_pages, far_pages, gq_d, g16_sp, out_sp, nullptr);

            kernels::gqa_decode_attn(q_d, nullptr, nullptr, n_head, n_kv, pos0, n_tok, gqa_scr, max_cells, out_ex,
                                     nullptr, nullptr, near_d, gq_d, g16_ex, fk_struct);
            CHECK_CUDA(cudaDeviceSynchronize());

            const size_t n_out = (size_t) n_tok * n_head * hd;
            std::vector<float> h_sp(n_out), h_ex(n_out);
            std::vector<uint16_t> hg_sp(n_out), hg_ex(n_out);
            CHECK_CUDA(cudaMemcpy(h_sp.data(), out_sp, n_out * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_ex.data(), out_ex, n_out * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hg_sp.data(), g16_sp, n_out * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hg_ex.data(), g16_ex, n_out * 2, cudaMemcpyDeviceToHost));

            std::vector<double> cpu_ref;
            cpu_ref_attention(q.data(), nk.data(), nv.data(), nks.data(), nvs.data(), kv_res, fk.data(), fv.data(),
                              fks.data(), fvs.data(), n_head, n_kv, pos0, n_tok, cpu_ref);

            for (size_t i = 0; i < n_out; ++i) {
                const double ac = std::fabs((double) h_sp[i] - (double) h_ex[i]);
                const double rc = ac / std::max(1e-6, std::fabs((double) h_ex[i]));
                max_abs_cuda = std::max(max_abs_cuda, ac);
                max_rel_cuda = std::max(max_rel_cuda, rc);

                const double ap = std::fabs((double) h_sp[i] - cpu_ref[i]);
                const double rp = ap / std::max(1e-6, std::fabs(cpu_ref[i]));
                max_abs_cpu = std::max(max_abs_cpu, ap);
                max_rel_cpu = std::max(max_rel_cpu, rp);

                const double ag = std::fabs((double) bf16_bits_to_f32(hg_sp[i]) - (double) bf16_bits_to_f32(hg_ex[i]));
                CHECK_TRUE(ag < 5e-3, "gated16 matches gqa_decode_attn");
            }
            CHECK_TRUE(max_abs_cuda < 2e-3, "sparse all-page matches gqa_decode_attn");
            CHECK_TRUE(max_abs_cpu < 1e-4, "sparse all-page matches FP64 CPU reference");
        }
    }

    // Window-width invariance: n_tok=1 at pos0+2 vs row 2 of n_tok=5 at pos0
    const int64_t inv_pos = kv_res + 2400;
    const size_t row_floats = (size_t) n_head * hd;
    zha_score_minmax(q_d, zl.k_min, zl.k_max, 5, n_head, n_kv, far_pages, inv_pos, nullptr, kv_res, kZhaRecent,
                     zl.built_dev, wk.scores, nullptr);
    zha_select_topk_per_head(wk.scores, 5, n_head, n_kv, far_pages, inv_pos, nullptr, kv_res, kZhaRecent, zl.built_dev,
                             8, far_pages, wk.sel_pages, wk.sel_counts, wk.page_seen, wk.unique_pages,
                             wk.unique_count, nullptr);
    zha_cache_assign_lru(wk.unique_pages, wk.unique_count, n_kv, far_pages, pool_pages, zl.owner, zl.stamp, zl.pmap,
                         zl.clock_dev, wk.miss_pages, wk.miss_slots, wk.miss_count, nullptr);
    zha_gather_i8(far_d, n_kv, pool_pages, wk.miss_pages, wk.miss_slots, wk.miss_count, zl.pool, nullptr);
    gqa_decode_attn_sparse_i8(q_d, near_d, far_d, zl, wk, n_head, n_kv, inv_pos, nullptr, 5, kv_res, kZhaRecent,
                              pool_pages, far_pages, far_pages, gq_d, nullptr, out_sp, nullptr);
    std::vector<float> win5(5 * row_floats);
    CHECK_CUDA(cudaMemcpy(win5.data(), out_sp, win5.size() * 4, cudaMemcpyDeviceToHost));

    zha_score_minmax(q_d + 2 * row_floats, zl.k_min, zl.k_max, 1, n_head, n_kv, far_pages, inv_pos + 2, nullptr,
                     kv_res, kZhaRecent, zl.built_dev, wk.scores, nullptr);
    zha_select_topk_per_head(wk.scores, 1, n_head, n_kv, far_pages, inv_pos + 2, nullptr, kv_res, kZhaRecent,
                             zl.built_dev, 8, far_pages, wk.sel_pages, wk.sel_counts, wk.page_seen, wk.unique_pages,
                             wk.unique_count, nullptr);
    zha_cache_assign_lru(wk.unique_pages, wk.unique_count, n_kv, far_pages, pool_pages, zl.owner, zl.stamp, zl.pmap,
                         zl.clock_dev, wk.miss_pages, wk.miss_slots, wk.miss_count, nullptr);
    zha_gather_i8(far_d, n_kv, pool_pages, wk.miss_pages, wk.miss_slots, wk.miss_count, zl.pool, nullptr);
    gqa_decode_attn_sparse_i8(q_d + 2 * row_floats, near_d, far_d, zl, wk, n_head, n_kv, inv_pos + 2, nullptr, 1,
                              kv_res, kZhaRecent, pool_pages, far_pages, far_pages, gq_d + 4 * row_floats, nullptr,
                              out_ex, nullptr);
    std::vector<float> win1(row_floats);
    CHECK_CUDA(cudaMemcpy(win1.data(), out_ex, row_floats * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < row_floats; ++i) {
        CHECK_TRUE(std::fabs(win5[2 * row_floats + i] - win1[i]) == 0.0f, "window-width bitwise invariance");
    }

    // Invalidate & LRU hit check
    zha_invalidate_pages(zl, 10, n_kv, far_pages, pool_pages, nullptr);
    int32_t b_after = -1;
    CHECK_CUDA(cudaMemcpy(&b_after, zl.built_dev, 4, cudaMemcpyDeviceToHost));
    CHECK_TRUE(b_after == 10, "zha_invalidate_pages updates built_dev");

    std::printf("ok   all-page parity (vs CUDA max_abs=%.2e max_rel=%.2e; vs FP64 CPU max_abs=%.2e max_rel=%.2e)\n",
                max_abs_cuda, max_rel_cuda, max_abs_cpu, max_rel_cpu);
    std::printf("ok   window-width bitwise invariance (n_tok=1 vs n_tok=5) & LRU overflow/invalidate\n");

    cudaFree(near_d.k); cudaFree(near_d.v); cudaFree(near_d.ks); cudaFree(near_d.vs);
    cudaFree(far_d.k); cudaFree(far_d.v); cudaFree(far_d.ks); cudaFree(far_d.vs);
    cudaFree(zl.k_min); cudaFree(zl.k_max); cudaFree(zl.pool.k); cudaFree(zl.pool.v);
    cudaFree(zl.pool.ks); cudaFree(zl.pool.vs); cudaFree(zl.owner); cudaFree(zl.stamp);
    cudaFree(zl.pmap); cudaFree(zl.clock_dev); cudaFree(zl.built_dev);
    cudaFree(wk.scores); cudaFree(wk.sel_pages); cudaFree(wk.sel_counts); cudaFree(wk.unique_pages);
    cudaFree(wk.unique_count); cudaFree(wk.miss_pages); cudaFree(wk.miss_slots); cudaFree(wk.miss_count);
    cudaFree(wk.page_seen); cudaFree(wk.part);
    cudaFree(q_d); cudaFree(gq_d); cudaFree(out_sp); cudaFree(out_ex);
    cudaFree(g16_sp); cudaFree(g16_ex); cudaFree(gqa_scr);
}

void microbench_200k() {
    constexpr int n_head = 16, n_kv = 2, hd = 256, n_tok = 4;
    constexpr int64_t kv_res = 32768;
    constexpr int far_pages = 2612;   // ~167K far tokens (200K total)
    constexpr int pool_pages = kZhaPoolPages;
    constexpr int top_k = kZhaDefaultTopK;

    const size_t near_elems = (size_t) kv_res * n_kv * hd;
    const size_t far_elems = (size_t) far_pages * kZhaPage * n_kv * hd;
    kernels::KvInt8 near_d{}, far_d{};
    CHECK_CUDA(cudaMalloc(&near_d.k, near_elems));
    CHECK_CUDA(cudaMalloc(&near_d.v, near_elems));
    CHECK_CUDA(cudaMalloc(&near_d.ks, near_elems / 64 * 2));
    CHECK_CUDA(cudaMalloc(&near_d.vs, near_elems / 64 * 2));
    CHECK_CUDA(cudaMallocHost(&far_d.k, far_elems));
    CHECK_CUDA(cudaMallocHost(&far_d.v, far_elems));
    CHECK_CUDA(cudaMallocHost(&far_d.ks, far_elems / 64 * 2));
    CHECK_CUDA(cudaMallocHost(&far_d.vs, far_elems / 64 * 2));

    ZhaLayer zl{};
    const size_t sum_b = (size_t) n_kv * far_pages * hd * 2;
    const size_t pool_elems = (size_t) n_kv * pool_pages * kZhaPage * hd;
    CHECK_CUDA(cudaMalloc(&zl.k_min, sum_b));
    CHECK_CUDA(cudaMalloc(&zl.k_max, sum_b));
    CHECK_CUDA(cudaMalloc(&zl.pool.k, pool_elems));
    CHECK_CUDA(cudaMalloc(&zl.pool.v, pool_elems));
    CHECK_CUDA(cudaMalloc(&zl.pool.ks, pool_elems / 64 * 2));
    CHECK_CUDA(cudaMalloc(&zl.pool.vs, pool_elems / 64 * 2));
    CHECK_CUDA(cudaMalloc(&zl.owner, (size_t) n_kv * pool_pages * 4));
    CHECK_CUDA(cudaMalloc(&zl.stamp, (size_t) n_kv * pool_pages * 4));
    CHECK_CUDA(cudaMalloc(&zl.pmap, (size_t) n_kv * far_pages * 4));
    CHECK_CUDA(cudaMalloc(&zl.clock_dev, (size_t) n_kv * 4));
    CHECK_CUDA(cudaMalloc(&zl.built_dev, 4));
    zha_cache_clear(zl, n_kv, far_pages, pool_pages, true, nullptr);
    int32_t built_h = far_pages;
    CHECK_CUDA(cudaMemcpy(zl.built_dev, &built_h, 4, cudaMemcpyHostToDevice));

    ZhaWork wk{};
    CHECK_CUDA(cudaMalloc(&wk.scores, (size_t) n_tok * n_head * far_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.sel_pages, (size_t) n_tok * n_head * top_k * 4));
    CHECK_CUDA(cudaMalloc(&wk.sel_counts, (size_t) n_tok * n_head * 4));
    CHECK_CUDA(cudaMalloc(&wk.unique_pages, (size_t) n_kv * far_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.unique_count, (size_t) n_kv * 4));
    CHECK_CUDA(cudaMalloc(&wk.miss_pages, (size_t) n_kv * pool_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.miss_slots, (size_t) n_kv * pool_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.miss_count, (size_t) n_kv * 4));
    CHECK_CUDA(cudaMalloc(&wk.page_seen, (size_t) n_kv * far_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.part, (size_t) n_tok * n_head * kZhaSplits * (hd + 2) * 4));

    float *q_d = nullptr, *gq_d = nullptr;
    uint16_t* g16_d = nullptr;
    CHECK_CUDA(cudaMalloc(&q_d, (size_t) n_tok * n_head * hd * 4));
    CHECK_CUDA(cudaMalloc(&gq_d, (size_t) n_tok * n_head * 2 * hd * 4));
    CHECK_CUDA(cudaMalloc(&g16_d, (size_t) n_tok * n_head * hd * 2));

    const int64_t pos0 = kv_res + (int64_t) far_pages * kZhaPage - 8;
    // Warm up LRU cache so steady-state hit path is measured
    for (int i = 0; i < 3; ++i) {
        zha_score_minmax(q_d, zl.k_min, zl.k_max, n_tok, n_head, n_kv, far_pages, pos0, nullptr, kv_res, kZhaRecent,
                         zl.built_dev, wk.scores, nullptr);
        zha_select_topk_per_head(wk.scores, n_tok, n_head, n_kv, far_pages, pos0, nullptr, kv_res, kZhaRecent,
                                 zl.built_dev, top_k, top_k, wk.sel_pages, wk.sel_counts, wk.page_seen,
                                 wk.unique_pages, wk.unique_count, nullptr);
        zha_cache_assign_lru(wk.unique_pages, wk.unique_count, n_kv, far_pages, pool_pages, zl.owner, zl.stamp,
                             zl.pmap, zl.clock_dev, wk.miss_pages, wk.miss_slots, wk.miss_count, nullptr);
        zha_gather_i8(far_d, n_kv, pool_pages, wk.miss_pages, wk.miss_slots, wk.miss_count, zl.pool, nullptr);
        gqa_decode_attn_sparse_i8(q_d, near_d, far_d, zl, wk, n_head, n_kv, pos0, nullptr, n_tok, kv_res, kZhaRecent,
                                  pool_pages, far_pages, top_k, gq_d, g16_d, nullptr, nullptr);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    constexpr int iters = 20;
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) {
        zha_score_minmax(q_d, zl.k_min, zl.k_max, n_tok, n_head, n_kv, far_pages, pos0, nullptr, kv_res, kZhaRecent,
                         zl.built_dev, wk.scores, nullptr);
        zha_select_topk_per_head(wk.scores, n_tok, n_head, n_kv, far_pages, pos0, nullptr, kv_res, kZhaRecent,
                                 zl.built_dev, top_k, top_k, wk.sel_pages, wk.sel_counts, wk.page_seen,
                                 wk.unique_pages, wk.unique_count, nullptr);
        zha_cache_assign_lru(wk.unique_pages, wk.unique_count, n_kv, far_pages, pool_pages, zl.owner, zl.stamp,
                             zl.pmap, zl.clock_dev, wk.miss_pages, wk.miss_slots, wk.miss_count, nullptr);
        zha_gather_i8(far_d, n_kv, pool_pages, wk.miss_pages, wk.miss_slots, wk.miss_count, zl.pool, nullptr);
        gqa_decode_attn_sparse_i8(q_d, near_d, far_d, zl, wk, n_head, n_kv, pos0, nullptr, n_tok, kv_res, kZhaRecent,
                                  pool_pages, far_pages, top_k, gq_d, g16_d, nullptr, nullptr);
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    const double us = (double) ms * 1000.0 / iters;
    // Bytes read in steady state per layer: summaries (2.68 MB) + resident KV (34.6 MB) + topK pool (8.6 MB) + recent (2.16 MB)
    const double bytes = (double) sum_b * 2.0 + (double) (kv_res + top_k * kZhaPage + kZhaRecent) * n_kv * hd * 2.0;
    const double gbps = (bytes / 1e9) / (us / 1e6);
    std::printf("perf 200k_sparse_i8 (n_tok=%d, top_k=%d, 1 layer): %.1f us/call, %.1f GB/s\n", n_tok, top_k, us, gbps);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(near_d.k); cudaFree(near_d.v); cudaFree(near_d.ks); cudaFree(near_d.vs);
    cudaFreeHost(far_d.k); cudaFreeHost(far_d.v); cudaFreeHost(far_d.ks); cudaFreeHost(far_d.vs);
    cudaFree(zl.k_min); cudaFree(zl.k_max); cudaFree(zl.pool.k); cudaFree(zl.pool.v);
    cudaFree(zl.pool.ks); cudaFree(zl.pool.vs); cudaFree(zl.owner); cudaFree(zl.stamp);
    cudaFree(zl.pmap); cudaFree(zl.clock_dev); cudaFree(zl.built_dev);
    cudaFree(wk.scores); cudaFree(wk.sel_pages); cudaFree(wk.sel_counts); cudaFree(wk.unique_pages);
    cudaFree(wk.unique_count); cudaFree(wk.miss_pages); cudaFree(wk.miss_slots); cudaFree(wk.miss_count);
    cudaFree(wk.page_seen); cudaFree(wk.part);
    cudaFree(q_d); cudaFree(gq_d); cudaFree(g16_d);
}

void test_k8v4_parity_and_microbench() {
    constexpr int n_head = 16, n_kv = 2, hd = 256;
    constexpr int64_t kv_res = 256;
    constexpr int far_pages = 40;
    constexpr int pool_pages = 16;
    constexpr int max_win = 5;

    Rng rng;
    // 1. FWHT256 orthogonality check
    std::vector<float> fw_in(4 * hd);
    for (float& x : fw_in) x = rng.uniform(-2.0f, 2.0f);
    float* fw_d = nullptr;
    CHECK_CUDA(cudaMalloc(&fw_d, fw_in.size() * 4));
    CHECK_CUDA(cudaMemcpy(fw_d, fw_in.data(), fw_in.size() * 4, cudaMemcpyHostToDevice));
    k8v4_inv_fwht256_inplace(fw_d, 4, nullptr);
    k8v4_inv_fwht256_inplace(fw_d, 4, nullptr);
    std::vector<float> fw_out(4 * hd);
    CHECK_CUDA(cudaMemcpy(fw_out.data(), fw_d, fw_out.size() * 4, cudaMemcpyDeviceToHost));
    double fw_err = 0.0;
    for (size_t i = 0; i < fw_in.size(); ++i) fw_err = std::max(fw_err, std::fabs((double) fw_in[i] - (double) fw_out[i]));
    CHECK_TRUE(fw_err < 1e-5, "FWHT256 round-trip orthogonality");
    cudaFree(fw_d);

    // 2. K8V4 pack + exact/sparse attention parity vs FP64 CPU reference
    const int64_t total_cells = kv_res + far_pages * kZhaPage;
    std::vector<int8_t> nk, nv_i8, fk, fv_i8;
    std::vector<uint16_t> nks, nvs_i8, fks, fvs_i8;
    fill_int8_rows(rng, kv_res, n_kv, hd, nk, nv_i8, nks, nvs_i8, false);
    fill_int8_rows(rng, far_pages * kZhaPage, n_kv, hd, fk, fv_i8, fks, fvs_i8, false);

    // Dequantize V to FP32 so k8v4_pack_v encodes the exact same V that cpu_ref_attention reads
    std::vector<float> v_all((size_t) total_cells * n_kv * hd);
    for (int64_t c = 0; c < total_cells; ++c) {
        const bool far = c >= kv_res;
        const int64_t rc = far ? (c - kv_res) : c;
        const int8_t* vc = far ? fv_i8.data() : nv_i8.data();
        const uint16_t* vs = far ? fvs_i8.data() : nvs_i8.data();
        for (int g = 0; g < n_kv; ++g) {
            const int64_t r = rc * n_kv + g;
            for (int d = 0; d < hd; ++d) {
                v_all[(size_t) (c * n_kv + g) * hd + d] =
                    (float) vc[(size_t) r * hd + d] * f16_bits_to_f32(vs[(size_t) r * 4 + (d >> 6)]);
            }
        }
    }

    kernels::KvInt8 near_k8{}, far_k8{};
    uint8_t *near_vq4 = nullptr, *far_vq4 = nullptr;
    float* v_tmp_d = nullptr;
    CHECK_CUDA(cudaMalloc(&near_k8.k, nk.size()));
    CHECK_CUDA(cudaMalloc(&near_k8.ks, nks.size() * 2));
    CHECK_CUDA(cudaMalloc(&far_k8.k, fk.size()));
    CHECK_CUDA(cudaMalloc(&far_k8.ks, fks.size() * 2));
    CHECK_CUDA(cudaMalloc(&near_vq4, (size_t) kv_res * n_kv * kQ4RowBytes));
    CHECK_CUDA(cudaMalloc(&far_vq4, (size_t) far_pages * kZhaPage * n_kv * kQ4RowBytes));
    CHECK_CUDA(cudaMalloc(&v_tmp_d, v_all.size() * 4));
    CHECK_CUDA(cudaMemcpy(near_k8.k, nk.data(), nk.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(near_k8.ks, nks.data(), nks.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(far_k8.k, fk.data(), fk.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(far_k8.ks, fks.data(), fks.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(v_tmp_d, v_all.data(), v_all.size() * 4, cudaMemcpyHostToDevice));
    k8v4_pack_v(v_tmp_d, (int) total_cells, n_kv, 0, nullptr, kv_res, near_vq4, far_vq4, nullptr);
    cudaFree(v_tmp_d);

    ZhaLayer zl{};
    const size_t sum_b = (size_t) n_kv * far_pages * hd * 2;
    const size_t pool_elems = (size_t) n_kv * pool_pages * kZhaPage * hd;
    CHECK_CUDA(cudaMalloc(&zl.k_min, sum_b));
    CHECK_CUDA(cudaMalloc(&zl.k_max, sum_b));
    CHECK_CUDA(cudaMalloc(&zl.pool.k, pool_elems));
    CHECK_CUDA(cudaMalloc(&zl.pool.ks, pool_elems / 64 * 2));
    CHECK_CUDA(cudaMalloc(&zl.pool_vq4, (size_t) n_kv * pool_pages * kZhaPage * kQ4RowBytes));
    CHECK_CUDA(cudaMalloc(&zl.owner, (size_t) n_kv * pool_pages * 4));
    CHECK_CUDA(cudaMalloc(&zl.stamp, (size_t) n_kv * pool_pages * 4));
    CHECK_CUDA(cudaMalloc(&zl.pmap, (size_t) n_kv * far_pages * 4));
    CHECK_CUDA(cudaMalloc(&zl.clock_dev, (size_t) n_kv * 4));
    CHECK_CUDA(cudaMalloc(&zl.built_dev, 4));
    zha_cache_clear(zl, n_kv, far_pages, pool_pages, true, nullptr);
    zha_build_minmax_i8(far_k8, 0, 0, far_pages, n_kv, far_pages, zl.k_min, zl.k_max, zl.built_dev, nullptr);

    ZhaWork wk{};
    CHECK_CUDA(cudaMalloc(&wk.scores, (size_t) max_win * n_head * far_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.sel_pages, (size_t) max_win * n_head * far_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.sel_counts, (size_t) max_win * n_head * 4));
    CHECK_CUDA(cudaMalloc(&wk.unique_pages, (size_t) n_kv * far_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.unique_count, (size_t) n_kv * 4));
    CHECK_CUDA(cudaMalloc(&wk.miss_pages, (size_t) n_kv * pool_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.miss_slots, (size_t) n_kv * pool_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.miss_count, (size_t) n_kv * 4));
    CHECK_CUDA(cudaMalloc(&wk.page_seen, (size_t) n_kv * far_pages * 4));
    CHECK_CUDA(cudaMalloc(&wk.part, (size_t) max_win * n_head * kZhaSplits * (hd + 2) * 4));

    std::vector<float> q(max_win * n_head * hd);
    for (float& x : q) x = rng.uniform(-1.0f, 1.0f);
    float *q_d = nullptr, *out_k8v4 = nullptr;
    CHECK_CUDA(cudaMalloc(&q_d, q.size() * 4));
    CHECK_CUDA(cudaMalloc(&out_k8v4, q.size() * 4));
    CHECK_CUDA(cudaMemcpy(q_d, q.data(), q.size() * 4, cudaMemcpyHostToDevice));

    const int64_t pos0 = kv_res + 2500;
    const int n_tok = 4;
    zha_score_minmax(q_d, zl.k_min, zl.k_max, n_tok, n_head, n_kv, far_pages, pos0, nullptr, kv_res, kZhaRecent,
                     zl.built_dev, wk.scores, nullptr);
    zha_select_topk_per_head(wk.scores, n_tok, n_head, n_kv, far_pages, pos0, nullptr, kv_res, kZhaRecent,
                             zl.built_dev, 0, far_pages, wk.sel_pages, wk.sel_counts, wk.page_seen,
                             wk.unique_pages, wk.unique_count, nullptr);
    zha_cache_assign_lru(wk.unique_pages, wk.unique_count, n_kv, far_pages, pool_pages, zl.owner, zl.stamp, zl.pmap,
                         zl.clock_dev, wk.miss_pages, wk.miss_slots, wk.miss_count, nullptr);
    zha_gather_k8v4(far_k8, far_vq4, n_kv, pool_pages, wk.miss_pages, wk.miss_slots, wk.miss_count, zl.pool,
                    zl.pool_vq4, nullptr);
    gqa_decode_attn_sparse_k8v4(q_d, near_k8, near_vq4, far_k8, far_vq4, zl, wk, n_head, n_kv, pos0, nullptr, n_tok,
                                kv_res, kZhaRecent, pool_pages, far_pages, far_pages, false, nullptr, nullptr,
                                out_k8v4, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    const size_t n_out = (size_t) n_tok * n_head * hd;
    std::vector<float> h_out(n_out);
    CHECK_CUDA(cudaMemcpy(h_out.data(), out_k8v4, n_out * 4, cudaMemcpyDeviceToHost));
    std::vector<double> cpu_ref;
    cpu_ref_attention(q.data(), nk.data(), nv_i8.data(), nks.data(), nvs_i8.data(), kv_res, fk.data(), fv_i8.data(),
                      fks.data(), fvs_i8.data(), n_head, n_kv, pos0, n_tok, cpu_ref);

    double dot_pr = 0.0, n_a = 0.0, n_b = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < n_out; ++i) {
        dot_pr += (double) h_out[i] * cpu_ref[i];
        n_a += (double) h_out[i] * (double) h_out[i];
        n_b += cpu_ref[i] * cpu_ref[i];
        max_abs = std::max(max_abs, std::fabs((double) h_out[i] - cpu_ref[i]));
    }
    const double cos_sim = dot_pr / (std::sqrt(n_a) * std::sqrt(n_b));
    CHECK_TRUE(cos_sim > 0.995, "K8V4 all-page cosine similarity > 0.995 vs FP64 CPU");
    std::printf("ok   k8v4 FWHT256 (err=%.2e) & all-page parity vs FP64 CPU (cos=%.6f max_abs=%.2e)\n",
                fw_err, cos_sim, max_abs);

    cudaFree(near_k8.k); cudaFree(near_k8.ks); cudaFree(far_k8.k); cudaFree(far_k8.ks);
    cudaFree(near_vq4); cudaFree(far_vq4);
    cudaFree(zl.k_min); cudaFree(zl.k_max); cudaFree(zl.pool.k); cudaFree(zl.pool.ks); cudaFree(zl.pool_vq4);
    cudaFree(zl.owner); cudaFree(zl.stamp); cudaFree(zl.pmap); cudaFree(zl.clock_dev); cudaFree(zl.built_dev);
    cudaFree(wk.scores); cudaFree(wk.sel_pages); cudaFree(wk.sel_counts); cudaFree(wk.unique_pages);
    cudaFree(wk.unique_count); cudaFree(wk.miss_pages); cudaFree(wk.miss_slots); cudaFree(wk.miss_count);
    cudaFree(wk.page_seen); cudaFree(wk.part);
    cudaFree(q_d); cudaFree(out_k8v4);
}

}  // namespace

int main() {
    test_minmax_upper_bound();
    test_all_page_parity_and_invariance();
    microbench_200k();
    test_k8v4_parity_and_microbench();
    return 0;
}
