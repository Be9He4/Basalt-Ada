// include/basalt/models/inkling2/zha.hpp - ZHA (Zyphra Hierarchical Attention) kernels for Inkling 2 full layers.
// Ported from PolyStrata (inkling2_zha.hpp / inkling2_zha.cu): 4-bit Q4_0 host-RAM KV leaves, VRAM summaries and
// chunk cache pool, plus FP16->Q4_0/Q8_0 bridge writer.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::inkling2::zha {

constexpr size_t kZhaQ4 = size_t(1) << 62;
inline size_t zha_q8n_make(size_t rows, int cap, bool q4) { return rows | ((size_t) cap << 32) | (q4 ? kZhaQ4 : 0); }

struct Zha {
    int C = 64, R = 4, recent = 1024;
    float budget = 0.16f;
    int min_chunks = 1;
    int max_sel = 256;
};

struct ZhaKv {
    const uint16_t* k16 = nullptr;
    const uint16_t* v16 = nullptr;
    const int8_t* kc = nullptr;
    const uint16_t* ks = nullptr;
    const int8_t* vc = nullptr;
    const uint16_t* vs = nullptr;
    long long row = 0;
    int headed = 1;
    int q4 = 0;
};

void store_q4(const float* x, int8_t* codes, uint16_t* scales, int n, long long pos, int rows, long long ring,
              void* stream);

void q4_to_q8(const int8_t* src_codes, const uint16_t* src_scales, long long from, int8_t* dst_codes,
              uint16_t* dst_scales, long long to, long long ring, int n, int rows, void* stream);

/// Encode `rows` FP16 K/V rows at `src[(r0_off + r) % src_cap]` (actually `k_f16[(pos0 + r) % src_cap]` when `src_pos_mod`
/// is true, i.e., `attn_prepare`/`decode_prepare` indexed `p % a.cap`) into Q4_0 host leaves at `pos0 + r` and Q8_0 VRAM
/// ring at `(pos0 + r) % n_ring`.
void store_f16_to_q4_q8(const void* k_f16, const void* v_f16, int64_t src_cap, int64_t pos0, int rows, int n_vals,
                        int8_t* leaf_kc, uint16_t* leaf_ks, int8_t* leaf_vc, uint16_t* leaf_vs,
                        int8_t* ring_kc, uint16_t* ring_ks, int8_t* ring_vc, uint16_t* ring_vs,
                        int64_t n_ring, void* stream);

struct ZhaWork {
    float* S = nullptr;
    size_t s_floats = 0;
    float* score = nullptr;
    uint8_t* rstar = nullptr;
    uint8_t* sel = nullptr;
    int* cmap = nullptr;
    int* count = nullptr;
    int* glist = nullptr;
    int heads = 1;
    ZhaKv stage;
};

struct ZhaCache {
    ZhaKv pool;
    int P = 0;
    int* owner = nullptr;
    int* stamp = nullptr;
    int* pmap = nullptr;
    int* aux = nullptr;
    int now = 0;
};

void zha_cache_clear(ZhaCache& cache, int kv_heads, int max_chunks, void* stream);

void zha_build(const float* refs, const ZhaKv& ring, long long n_ring, int c0, int c1, int C, int R, int kv_heads,
               int max_chunks, uint16_t* khat, uint16_t* vhat, float* bhat, void* stream, size_t q8n = 0);

void zha_attend(void* blas, const Zha& z, const float* q, const ZhaKv& leaves, const ZhaKv& ring, long long n_ring,
                const uint16_t* khat, const uint16_t* vhat, const float* bhat, int built, int max_chunks, long long pos,
                int rows, int n_head, int kv_heads, const float* r, const float* table, int extent, int nrel,
                const float* sinks, const ZhaWork& wk, float* out, void* stream, ZhaCache* cache = nullptr,
                bool keep = false, int sum_cap = 0);

}  // namespace basalt::models::inkling2::zha
