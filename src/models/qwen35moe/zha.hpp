// src/models/qwen35moe/zha.hpp - Opt-in ZHA-style sparse far-KV decode (Quest min/max + VRAM LRU pool) for qwen35moe.
#pragma once

#include "basalt/kernels/gqa_attn.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::qwen35moe {

constexpr int kZhaPage = 64;
constexpr int kZhaRecent = 2048;
constexpr int kZhaDefaultTopK = 128;
constexpr int kZhaPoolPages = 320;
constexpr int kZhaHeadDim = 256;
constexpr int kZhaSplits = 16;
constexpr size_t kQ4RowBytes = (kZhaHeadDim / 32) * 18;   // 144 B per 256-dim head

/// Per-layer ZHA state (summaries + VRAM LRU chunk pool) for one trunk GQA layer.
struct ZhaLayer {
    uint16_t* k_min = nullptr;   ///< [n_kv, max_far_pages, kZhaHeadDim] FP16
    uint16_t* k_max = nullptr;   ///< [n_kv, max_far_pages, kZhaHeadDim] FP16
    kernels::KvInt8 pool{};      ///< [n_kv, pool_pages, kZhaPage, kZhaHeadDim] INT8 K/V + scales (V null if K8V4)
    uint8_t* pool_vq4 = nullptr; ///< [n_kv, pool_pages, kZhaPage, kQ4RowBytes] rotated Q4_0 V (K8V4 only)
    int32_t* owner = nullptr;    ///< [n_kv, pool_pages] -> far page id (-1 = empty)
    int32_t* stamp = nullptr;    ///< [n_kv, pool_pages] -> LRU clock stamp
    int32_t* pmap = nullptr;     ///< [n_kv, max_far_pages] -> pool slot (-1 = not cached)
    int32_t* clock_dev = nullptr;
    int32_t* built_dev = nullptr;
    int built_host = 0;
};

/// Shared scratch across trunk GQA layers for one decode window.
struct ZhaWork {
    float* scores = nullptr;        ///< [max_win, n_head, max_far_pages]
    int32_t* sel_pages = nullptr;   ///< [max_win, n_head, max_sel_cap]
    int32_t* sel_counts = nullptr;  ///< [max_win, n_head]
    int32_t* unique_pages = nullptr;///< [n_kv, max_unique]
    int32_t* unique_count = nullptr;///< [n_kv]
    int32_t* miss_pages = nullptr;  ///< [n_kv, pool_pages]
    int32_t* miss_slots = nullptr;  ///< [n_kv, pool_pages]
    int32_t* miss_count = nullptr;  ///< [n_kv]
    uint32_t* page_seen = nullptr;  ///< [n_kv, max_far_pages]
    float* part = nullptr;          ///< [max_win, n_head, kZhaSplits, kZhaHeadDim + 2]
};

/// Total VRAM bytes reserved for ZHA across `n_trunk_attn` layers and shared `ZhaWork`.
uint64_t zha_vram_bytes(int64_t max_far_cells, int n_trunk_attn, int n_head, int n_kv, int max_win,
                        int pool_pages = kZhaPoolPages, int max_sel_cap = kZhaDefaultTopK, bool v_q4 = false);

/// Build FP16 k_min / k_max summaries for `n_pages` complete 64-token far pages starting at `page0`.
/// `src_q8` holds rows starting at `src_row_offset` (0 for `pf_kv_far_stage_`, or `page0 * 64` for `far_kv`).
void zha_build_minmax_i8(kernels::KvInt8 src_q8, int64_t src_row_offset, int page0, int n_pages, int n_kv,
                         int max_far_pages, uint16_t* k_min, uint16_t* k_max, int32_t* built_dev, void* stream);

/// Clear LRU pool metadata and optionally reset `built_dev` to 0.
void zha_cache_clear(ZhaLayer& layer, int n_kv, int max_far_pages, int pool_pages, bool reset_built, void* stream);

/// Invalidate any cached far pages >= `from_page` and set `*built_dev = from_page` (for rewind/truncation).
void zha_invalidate_pages(ZhaLayer& layer, int from_page, int n_kv, int max_far_pages, int pool_pages, void* stream);

/// Score candidate far pages using Quest k_min/k_max upper bound.
void zha_score_minmax(const float* q_rot, const uint16_t* k_min, const uint16_t* k_max, int n_tok, int n_head, int n_kv,
                      int max_far_pages, int64_t pos0, const int32_t* pos_dev, int64_t kv_resident, int recent_tokens,
                      const int32_t* built_dev, float* scores, void* stream);

/// Select top-K far pages independently per (token, query head) and deduplicate per KV head.
/// `top_k <= 0` selects all candidate far pages (bounded by `max_sel_cap`).
void zha_select_topk_per_head(const float* scores, int n_tok, int n_head, int n_kv, int max_far_pages, int64_t pos0,
                              const int32_t* pos_dev, int64_t kv_resident, int recent_tokens, const int32_t* built_dev,
                              int top_k, int max_sel_cap, int32_t* sel_pages, int32_t* sel_counts, uint32_t* page_seen,
                              int32_t* unique_pages, int32_t* unique_count, void* stream);

/// Update per-KV-head GPU LRU table and emit `miss_pages`/`miss_slots` for pages not already in `pool`.
void zha_cache_assign_lru(const int32_t* unique_pages, const int32_t* unique_count, int n_kv, int max_far_pages,
                          int pool_pages, int32_t* owner, int32_t* stamp, int32_t* pmap, int32_t* clock_dev,
                          int32_t* miss_pages, int32_t* miss_slots, int32_t* miss_count, void* stream);

/// Coalesced uint4 copy of missed 64-token INT8 pages from `far_q8` into VRAM `pool`.
void zha_gather_i8(kernels::KvInt8 far_q8, int n_kv, int pool_pages, const int32_t* miss_pages,
                   const int32_t* miss_slots, const int32_t* miss_count, kernels::KvInt8 pool, void* stream);

/// Sparse causal INT8 decode attention over resident prefix, selected far pages (LRU pool or mapped fallback), and
/// exact recent/tail tokens, followed by gated BF16 output (`gated16`).
void gqa_decode_attn_sparse_i8(const float* q_rot, kernels::KvInt8 near_q8, kernels::KvInt8 far_q8,
                               const ZhaLayer& zlayer, const ZhaWork& wk, int n_head, int n_kv, int64_t pos0,
                               const int32_t* pos_dev, int n_tok, int64_t kv_resident, int recent_tokens, int pool_pages,
                               int max_far_pages, int max_sel_cap, const float* gate_q, uint16_t* gated16, float* out,
                               void* stream);

/// Pack FP32 `v_proj` [n_tok, n_kv, 256] into FWHT256-rotated Q4_0 rows in `near_vq4` or `far_vq4`.
void k8v4_pack_v(const float* v_proj, int n_tok, int n_kv, int64_t pos0, const int32_t* pos_dev, int64_t kv_resident,
                 uint8_t* near_vq4, uint8_t* far_vq4, void* stream);

/// Unpack `n_rows` of Q4_0 V (`kQ4RowBytes` per row) into INT8 `dst_v` + `dst_vs` for prefill `gqa_prompt_attn`.
void k8v4_dequant_v_to_i8(const uint8_t* src_vq4, int64_t n_rows, int8_t* dst_v, uint16_t* dst_vs, void* stream);

/// Apply orthonormal FWHT256 (`scale = 1/16`) in-place to `n_rows` FP32 rows of 256 dims.
void k8v4_inv_fwht256_inplace(float* x, int64_t n_rows, void* stream);

/// Coalesced copy of missed 64-token K8V4 pages from `far_k8`/`far_vq4` into VRAM `pool_k8`/`pool_vq4`.
void zha_gather_k8v4(kernels::KvInt8 far_k8, const uint8_t* far_vq4, int n_kv, int pool_pages,
                     const int32_t* miss_pages, const int32_t* miss_slots, const int32_t* miss_count,
                     kernels::KvInt8 pool_k8, uint8_t* pool_vq4, void* stream);

/// Sparse (or exact when `exact == true`) causal K8V4 decode attention + inverse FWHT256 + gated BF16 output.
void gqa_decode_attn_sparse_k8v4(const float* q_rot, kernels::KvInt8 near_k8, const uint8_t* near_vq4,
                                 kernels::KvInt8 far_k8, const uint8_t* far_vq4, const ZhaLayer& zlayer,
                                 const ZhaWork& wk, int n_head, int n_kv, int64_t pos0, const int32_t* pos_dev,
                                 int n_tok, int64_t kv_resident, int recent_tokens, int pool_pages, int max_far_pages,
                                 int max_sel_cap, bool exact, const float* gate_q, uint16_t* gated16, float* out,
                                 void* stream);

}  // namespace basalt::models::qwen35moe
