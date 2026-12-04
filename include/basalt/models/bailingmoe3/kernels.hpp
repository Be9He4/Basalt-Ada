// include/basalt/models/bailingmoe3/kernels.hpp - CUDA kernels for Ling-3.2-Air (bailingmoe3): KDA linear attention,
// Gated MLA full attention, group-limited sigmoid router, clamped SwiGLU, and elementwise helpers.
#pragma once

#include "basalt/kernels/route_lossy.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::bailingmoe3 {

// ---- general elementwise & norms ---------------------------------------------------------------------------------------

void rms_norm_f32(const float* x, const float* w, float* y, int rows, int dim, float eps, void* stream);
void add_residual_f32(const float* a, const float* b, float* y, int64_t count, void* stream);
void swiglu_clamped_f32(const float* gate, const float* up, float* out, int rows, int n_ff, float limit, void* stream);
void swiglu_split_clamped_f32(const float* gu, float* out, int rows, int n_ff, float limit, void* stream);
void mla_gate_mul_f32(float* attn_out, const float* gate_logits, int rows, int n_heads, int head_dim, void* stream);

// ---- MoE routing & combine ---------------------------------------------------------------------------------------------

void group_router_select_f32(const float* logits, const float* bias, const kernels::ResidentTabs& held, int rows,
                             int n_expert, int top_k, int n_group, int topk_group, float scale, int32_t* ids,
                             float* weights, float prior_lambda, void* stream);

void moe_combine_f32(const float* routed_rows, const float* weights, const float* shared, const float* residual,
                     float* out, int rows, int top_k, int n_embd, void* stream);

void moe_combine_mapped_f32(const float* pair_rows, const int32_t* pair_map, const float* weights, const float* shared,
                            const float* residual, float* out, int rows, int top_k, int n_embd, void* stream);

void moe_scatter_add_f32(const float* plan_out, const int32_t* plan_pairs, const float* weights, float* dst,
                         int n_rows, int top_k, int n_embd, void* stream);

// ---- KDA (Kimi Delta Attention) ----------------------------------------------------------------------------------------

void kda_conv1d_silu_w_f32(float* conv_hist, const float* x, const float* w, float* y, int rows, int d_inner, int k_conv,
                           void* stream, bool commit = true);

void kda_gate_f32(const float* f_raw, const float* dt_bias, const float* ssm_a, const float* beta_raw, float* gate_out,
                  float* beta_out, int rows, int n_heads, int head_dim, float lower_bound, void* stream);

void kda_recurrent_f32(const float* q, const float* k, const float* v, const float* gate, const float* beta,
                       float* state, float* out, int rows, int n_heads, int head_dim, float eps, void* stream,
                       bool commit = true);

void kda_commit_window_f32(float* conv_q, float* conv_k, float* conv_v,
                           const float* q_raw, const float* k_raw, const float* v_raw,
                           const float* k2, const float* v2, const float* gate, const float* beta,
                           float* state, int n_keep, int n_heads, int head_dim, int k_conv, float eps, void* stream);

void kda_norm_gate_f32(const float* o, const float* out_gate, const float* norm_w, float* out, int rows, int n_heads,
                       int head_dim, float eps, void* stream);

void kda_decode_fused_f32(float* conv_q, float* conv_k, float* conv_v,
                          const float* q_raw, const float* k_raw, const float* v_raw,
                          const float* w_q, const float* w_k, const float* w_v,
                          const float* f_raw, const float* dt_bias, const float* ssm_a,
                          const float* beta_raw, const float* out_gate, const float* norm_w,
                          float* state, float* out,
                          int n_heads, int head_dim, float lower_bound, float eps, void* stream);

// ---- Gated MLA ---------------------------------------------------------------------------------------------------------

void mla_split_rope_cache_f32(const float* q_all, const float* kv_all, const float* kv_norm_w, int pos0, int rows,
                              int n_heads, int qk_nope, int qk_rope, int kv_lora, float rope_theta, float eps,
                              float* q_nope, float* q_pe, void* kv_cache, int64_t cap, bool fp8, void* stream,
                              const int32_t* pos_3d = nullptr, int rope_pos0 = -1);

void mla_assemble_q_f32(const float* q_nope_abs, const float* q_pe, float* q_full, int rows, int n_heads, int kv_lora,
                        int qk_rope, void* stream);

void mla_attend_f32(const float* q_full, const void* kv_cache, int pos0, int rows, int n_heads, int kv_lora,
                    int qk_rope, int64_t cap, bool fp8, float scale, float* ctx_out, void* scratch, void* stream);

void mla_transpose_out_f32(const float* src_head_major, float* dst_row_major, int rows, int n_heads, int v_dim,
                           void* stream);

size_t mla_attend_scratch_bytes(int max_rows, int n_heads, int kv_lora);
void mla_attend_init_scratch(void* scratch, int max_rows, int n_heads, void* stream);
void mla_head_major_ids(int32_t* ids, int32_t* bounds, int heads, int rows, void* stream);

// ---- Type conversions --------------------------------------------------------------------------------------------------

void f32_to_f16(const float* src, void* dst, int64_t count, void* stream);
void f16_to_f32(const void* src, float* dst, int64_t count, void* stream);

// ---- MTP helpers -------------------------------------------------------------------------------------------------------

void mtp_concat_norm_f32(const float* emb, const float* hid, const float* enorm_w, const float* hnorm_w, float* cat_out,
                         int rows, int dim, float eps, void* stream);

void argmax_prob_f32(const float* logits, int n_vocab, int32_t* out_id, float* out_prob, void* stream);

}  // namespace basalt::models::bailingmoe3
