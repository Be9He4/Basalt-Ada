// include/basalt/models/bailingmoe3/zha_mla.hpp - Dynamic MLA-ZHA (Zyphra Hierarchical Attention) kernels for bailingmoe3.
// Tied-K/V FP8 E4M3 host-RAM leaves, VRAM recent ring, VRAM 64-token chunk summaries, and VRAM clock-cache pool.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::bailingmoe3 {

constexpr int kZhaMlaDim = 576;       // kv_lora_rank (512) + qk_rope_dim (64)
constexpr int kZhaMlaLatent = 512;
constexpr int kZhaMlaRope = 64;
constexpr int kZhaMlaChunk = 64;
constexpr int kZhaMlaSubRows = 128;
constexpr int32_t kZhaMlaMagic = 0x5A48414D;  // "ZHAM"

struct ZhaMlaParams {
    int C = 64;
    int R = 4;
    int recent = 1024;
    int min_chunks = 1;
    int max_sel = 256;
    float budget = 0.16f;
    float stick = 1.0f;
};

struct ZhaMlaCache {
    uint8_t* pool = nullptr;   // [P * C * kZhaMlaDim] FP8 E4M3
    int P = 0;
    int* owner = nullptr;      // [P] chunk id or -1
    int* stamp = nullptr;      // [P] last access step
    int* pmap = nullptr;       // [max_chunks] pool slot or -1
    int* aux = nullptr;        // [P + 2]: aux[0]=clock hand, aux[1]=miss count, aux[2..]=missed chunk ids
    int now = 0;
};

struct ZhaMlaWork {
    float* score = nullptr;    // [sub_rows * n_heads * max_chunks]
    uint8_t* rstar = nullptr;  // [sub_rows * n_heads * max_chunks]
    float* row_max = nullptr;  // [sub_rows * n_heads] (prompt 2-stage select)
    float* pk = nullptr;       // [max_chunks] (prompt 2-stage select)
    uint8_t* sel = nullptr;    // [max_chunks]
    int* sel_list = nullptr;   // [max_chunks]
    int* sel_slot = nullptr;   // [max_chunks]
    int* sel_count = nullptr;  // [1]
    void* split_scratch = nullptr;
};

void mla_split_rope_zha_f32(const float* q_all, const float* kv_all, const float* kv_norm_w, int64_t pos0, int rows,
                            int n_heads, int qk_nope, int qk_rope, int kv_lora, float rope_theta, float eps,
                            float* q_nope, float* q_pe, uint8_t* leaves_fp8, uint8_t* ring_fp8, int64_t zring,
                            void* stream, const int32_t* pos_3d = nullptr, int64_t rope_pos0 = -1);

void zha_mla_refill_ring_f32(const uint8_t* leaves_fp8, uint8_t* ring_fp8, int64_t from, int rows, int64_t zring,
                             void* stream);

void zha_mla_cache_clear(ZhaMlaCache& cache, int max_chunks, void* stream);
void zha_mla_init_dec_scratch(void* split_scratch, void* stream);

void zha_mla_build_f32(const float* refs, const uint8_t* src_fp8, int64_t src_ring, int c0, int c1, int C, int R,
                       float scale, uint8_t* sum_kv, float* bhat, void* stream);

void zha_mla_attend_f32(const ZhaMlaParams& z, const float* q_full, const uint8_t* leaves_fp8, const uint8_t* ring_fp8,
                        int64_t zring, const uint8_t* sum_kv, const float* bhat, int built, int max_chunks,
                        int64_t pos0, int rows, int n_heads, float scale, ZhaMlaCache& cache, const ZhaMlaWork& wk,
                        float* ctx_out, void* stream);

}  // namespace basalt::models::bailingmoe3
