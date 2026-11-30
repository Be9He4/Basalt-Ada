// src/models/qwen35moe/session.cpp - Qwen3.6 MoE (qwen35moe) decode, prefill, MTP drafting, Vision, and checkpoints.
#include "models/qwen35moe/session.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/mrope_positions.hpp"
#include "basalt/vision/preprocess.hpp"
#include "models/qwen35moe/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <sstream>

namespace basalt::models::qwen35moe {
namespace {

constexpr int kTypeBf16 = 30;

kernels::RopeSpec make_rope_spec(const Geometry& g) { return g.rope; }

void wgemm_q8(const Q8Mat& m, const void* act, int T, float* y, int64_t ld_y,
              const kernels::wgemm::Workspace& ws, cudaStream_t stream,
              kernels::wgemm::Epilogue epi = kernels::wgemm::Epilogue::Store, uint16_t* y16 = nullptr) {
    kernels::wgemm::Call c;
    c.fmt = kernels::wgemm::Format::Q8;
    c.K = m.cols;
    c.n = 1;
    c.epi = epi;
    c.m[0].w = reinterpret_cast<const uint8_t*>(m.codes);
    c.m[0].rows = m.rows;
    c.m[0].scales = reinterpret_cast<const uint8_t*>(m.scales);
    c.m[0].y = y;
    c.m[0].ld_y = ld_y;
    c.m[0].y16 = y16;
    kernels::wgemm::gemm(c, act, T, ws, stream);
}

void wgemm_q8_2(const Q8Mat& m0, float* y0, int64_t ld0, const Q8Mat& m1, float* y1, int64_t ld1,
                const void* act, int T, const kernels::wgemm::Workspace& ws, cudaStream_t stream,
                kernels::wgemm::Epilogue epi = kernels::wgemm::Epilogue::Store, void* act_out = nullptr) {
    kernels::wgemm::Call c;
    c.fmt = kernels::wgemm::Format::Q8;
    c.K = m0.cols;
    c.n = 2;
    c.epi = epi;
    c.act_out = act_out;
    c.m[0].w = reinterpret_cast<const uint8_t*>(m0.codes);
    c.m[0].rows = m0.rows;
    c.m[0].scales = reinterpret_cast<const uint8_t*>(m0.scales);
    c.m[0].y = y0;
    c.m[0].ld_y = ld0;
    c.m[1].w = reinterpret_cast<const uint8_t*>(m1.codes);
    c.m[1].rows = m1.rows;
    c.m[1].scales = reinterpret_cast<const uint8_t*>(m1.scales);
    c.m[1].y = y1;
    c.m[1].ld_y = ld1;
    kernels::wgemm::gemm(c, act, T, ws, stream);
}

void wgemm_q8_3(const Q8Mat& m0, float* y0, int64_t ld0, const Q8Mat& m1, float* y1, int64_t ld1,
                const Q8Mat& m2, float* y2, int64_t ld2, const void* act, int T,
                const kernels::wgemm::Workspace& ws, cudaStream_t stream) {
    kernels::wgemm::Call c;
    c.fmt = kernels::wgemm::Format::Q8;
    c.K = m0.cols;
    c.n = 3;
    c.epi = kernels::wgemm::Epilogue::Store;
    c.m[0] = {reinterpret_cast<const uint8_t*>(m0.codes), m0.rows, nullptr, y0, ld0,
              reinterpret_cast<const uint8_t*>(m0.scales), nullptr, nullptr};
    c.m[1] = {reinterpret_cast<const uint8_t*>(m1.codes), m1.rows, nullptr, y1, ld1,
              reinterpret_cast<const uint8_t*>(m1.scales), nullptr, nullptr};
    c.m[2] = {reinterpret_cast<const uint8_t*>(m2.codes), m2.rows, nullptr, y2, ld2,
              reinterpret_cast<const uint8_t*>(m2.scales), nullptr, nullptr};
    kernels::wgemm::gemm(c, act, T, ws, stream);
}

}  // namespace

Qwen35MoeSession::Qwen35MoeSession(Qwen35MoeModel& m, int id) : model_(m), id_(id) {}

Qwen35MoeSession::~Qwen35MoeSession() {
    const core::OnDevice dev_guard(model_.device());
    if (stream_) cudaStreamSynchronize(stream_);
    release_prefill_ws();
    for (void* p : dev_owned_) cudaFree(p);
    dev_owned_.clear();
    if (stream_) cudaStreamDestroy(stream_);
}

void* Qwen35MoeSession::dev_alloc(size_t bytes, std::string& err, const char* tag) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        err = std::string("qwen35moe: out of device memory allocating ") + tag;
        return nullptr;
    }
    dev_owned_.push_back(p);
    return p;
}

bool Qwen35MoeSession::init(std::string& err) {
    const core::OnDevice dev_guard(model_.device());
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "qwen35moe: cudaStreamCreateWithFlags failed";
        return false;
    }

    const Geometry& g = model_.geo();
    const int64_t ctx = model_.context();
    max_win_ = (model_.flags().spec > 1 && model_.mtp().present)
                   ? std::min(model_.flags().spec, kMaxSpec)
                   : 1;

    // 1. KV cache (trunk attention layers + optional MTP layer)
    n_kv_layers_ = model_.n_attn_layers() + (model_.mtp().present ? 1 : 0);
    const int64_t kv_elems = ctx * g.n_kv * g.head_dim;
    if (model_.kv_format() == KvFormat::Int8) {
        k_i8_.resize((size_t) n_kv_layers_);
        v_i8_.resize((size_t) n_kv_layers_);
        ks_i8_.resize((size_t) n_kv_layers_);
        vs_i8_.resize((size_t) n_kv_layers_);
        const size_t cbytes = kernels::kv_code_bytes((size_t) kv_elems, false);
        const size_t sbytes = kernels::kv_scale_bytes((size_t) kv_elems, false);
        for (int i = 0; i < n_kv_layers_; ++i) {
            if (!(k_i8_[i] = (int8_t*) dev_alloc(cbytes, err, "kv_k8")) ||
                !(v_i8_[i] = (int8_t*) dev_alloc(cbytes, err, "kv_v8")) ||
                !(ks_i8_[i] = (uint16_t*) dev_alloc(sbytes, err, "kv_ks")) ||
                !(vs_i8_[i] = (uint16_t*) dev_alloc(sbytes, err, "kv_vs"))) {
                return false;
            }
            kv_bytes_total_ += 2 * (cbytes + sbytes);
        }
    } else {
        k_fp16_.resize((size_t) n_kv_layers_);
        v_fp16_.resize((size_t) n_kv_layers_);
        const size_t bytes = (size_t) kv_elems * sizeof(uint16_t);
        for (int i = 0; i < n_kv_layers_; ++i) {
            if (!(k_fp16_[i] = (uint16_t*) dev_alloc(bytes, err, "kv_k16")) ||
                !(v_fp16_[i] = (uint16_t*) dev_alloc(bytes, err, "kv_v16"))) {
                return false;
            }
            kv_bytes_total_ += 2 * bytes;
        }
    }

    // 2. GDN state + conv history
    const int64_t C = g.gdn_conv_channels();
    const int64_t V = g.gdn_value_dim();
    const int64_t Q = (int64_t) g.n_head * g.head_dim;
    const int64_t KV = (int64_t) g.n_kv * g.head_dim;
    gdn_state_stride_ = (size_t) g.gdn_state * g.gdn_v_heads * g.gdn_state + (size_t) C * 3;
    gdn_state_bytes_ = (size_t) model_.n_gdn_layers() * gdn_state_stride_ * sizeof(float);
    if (!(gdn_state_ = (float*) dev_alloc(gdn_state_bytes_, err, "gdn_state"))) return false;
    cudaMemsetAsync(gdn_state_, 0, gdn_state_bytes_, stream_);

    // GDN commit staging
    commit_h_stride_ = (size_t) max_win_ * (size_t) C;
    commit_gb_stride_ = (size_t) max_win_ * (size_t) g.gdn_v_heads;
    if (!(commit_h_ = (float*) dev_alloc((size_t) model_.n_gdn_layers() * commit_h_stride_ * sizeof(float), err, "commit_h")) ||
        !(commit_qkv_ = (float*) dev_alloc((size_t) model_.n_gdn_layers() * commit_h_stride_ * sizeof(float), err, "commit_qkv")) ||
        !(commit_gate_ = (float*) dev_alloc((size_t) model_.n_gdn_layers() * commit_gb_stride_ * sizeof(float), err, "commit_gate")) ||
        !(commit_beta_ = (float*) dev_alloc((size_t) model_.n_gdn_layers() * commit_gb_stride_ * sizeof(float), err, "commit_beta")) ||
        !(commit_keep_dev_ = (int32_t*) dev_alloc(sizeof(int32_t), err, "commit_keep"))) {
        return false;
    }

    // 3. wgemm workspace sized for max_win_ across all Q8Mat shapes
    size_t max_pf = 0, max_tk = 0;
    auto check_ws = [&](int64_t K, int64_t rows0, int64_t rows1 = 0, int64_t rows2 = 0) {
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Q8;
        c.K = K;
        c.n = 1 + (rows1 > 0 ? 1 : 0) + (rows2 > 0 ? 1 : 0);
        c.m[0].rows = rows0;
        c.m[1].rows = rows1;
        c.m[2].rows = rows2;
        size_t pf = 0, tk = 0;
        kernels::wgemm::workspace_need(c, pf, tk);
        max_pf = std::max(max_pf, pf);
        max_tk = std::max(max_tk, tk);
    };
    check_ws(g.n_embd, C, V);
    check_ws(V, g.n_embd);
    check_ws(g.n_embd, 2 * Q, KV, KV);
    check_ws(Q, g.n_embd);
    check_ws(g.n_embd, g.n_ff_shexp, g.n_ff_shexp);
    check_ws(g.n_ff_shexp, g.n_embd);
    check_ws(g.n_embd, g.n_vocab);
    if (model_.mtp().present) check_ws(2 * g.n_embd, g.n_embd);
    wgemm_ws_.partial_floats = max_pf;
    wgemm_ws_.tickets_n = max_tk;
    if (!(wgemm_ws_.partial = (float*) dev_alloc(max_pf * sizeof(float), err, "wgemm_partial")) ||
        !(wgemm_ws_.tickets = (int32_t*) dev_alloc(max_tk * sizeof(int32_t), err, "wgemm_tickets"))) {
        return false;
    }
    cudaMemsetAsync(wgemm_ws_.tickets, 0, max_tk * sizeof(int32_t), stream_);

    const size_t max_act_bytes = std::max<size_t>(
        kernels::wgemm::act_bytes(std::max<int64_t>({g.n_embd * 2, V, Q, g.n_ff_shexp})),
        (size_t) max_win_ * (size_t) std::max<int64_t>({g.n_embd * 2, V, Q, g.n_ff_shexp}) * sizeof(uint16_t));
    if (!(act_pack_ = dev_alloc(max_act_bytes, err, "act_pack"))) return false;

    // 4. Decode scratch
    gqa_scratch_floats_ = kernels::gqa_decode_scratch_floats(ctx, max_win_, g.n_head, g.head_dim);
    const size_t yq_bytes = std::max(
        kernels::native_q8_1_bytes((int) V, max_win_),
        kernels::native_q8_1_bytes((int) g.n_embd, max_win_));
    const int max_pairs = max_win_ * g.n_used;
    size_t moe_scr_bytes = kernels::native_expert_scratch_bytes(max_pairs, g.n_ff_exp);

    if (!(tok_dev_ = (int32_t*) dev_alloc((size_t) max_win_ * sizeof(int32_t), err, "tok_dev")) ||
        !(pos_dev_ = (int32_t*) dev_alloc((size_t) max_win_ * 3 * sizeof(int32_t), err, "pos_dev")) ||
        !(x_ = (float*) dev_alloc((size_t) max_win_ * g.n_embd * sizeof(float), err, "x")) ||
        !(x_norm_ = (float*) dev_alloc((size_t) max_win_ * g.n_embd * sizeof(float), err, "x_norm")) ||
        !(q_full_ = (float*) dev_alloc((size_t) max_win_ * 2 * Q * sizeof(float), err, "q_full")) ||
        !(q_rot_ = (float*) dev_alloc((size_t) max_win_ * Q * sizeof(float), err, "q_rot")) ||
        !(k_proj_ = (float*) dev_alloc((size_t) max_win_ * KV * sizeof(float), err, "k_proj")) ||
        !(v_proj_ = (float*) dev_alloc((size_t) max_win_ * KV * sizeof(float), err, "v_proj")) ||
        !(attn_out_ = (float*) dev_alloc((size_t) max_win_ * Q * sizeof(float), err, "attn_out")) ||
        !(attn_gated_ = (float*) dev_alloc((size_t) max_win_ * Q * sizeof(float), err, "attn_gated")) ||
        !(gqa_scratch_ = (float*) dev_alloc(gqa_scratch_floats_ * sizeof(float), err, "gqa_scratch")) ||
        !(gdn_o_ = (float*) dev_alloc((size_t) max_win_ * V * sizeof(float), err, "gdn_o")) ||
        !(gdn_y_ = (float*) dev_alloc((size_t) max_win_ * V * sizeof(float), err, "gdn_y")) ||
        !(yq_scratch_ = dev_alloc(yq_bytes, err, "yq_scratch")) ||
        !(router_logits_ = (float*) dev_alloc((size_t) max_win_ * g.n_expert * sizeof(float), err, "router_logits")) ||
        !(router_ids_ = (int32_t*) dev_alloc((size_t) max_pairs * sizeof(int32_t), err, "router_ids")) ||
        !(router_weights_ = (float*) dev_alloc((size_t) max_pairs * sizeof(float), err, "router_weights")) ||
        !(shexp_gate_ = (float*) dev_alloc((size_t) max_win_ * sizeof(float), err, "shexp_gate")) ||
        !(shexp_g_ = (float*) dev_alloc((size_t) max_win_ * g.n_ff_shexp * sizeof(float), err, "shexp_g")) ||
        !(shexp_u_ = (float*) dev_alloc((size_t) max_win_ * g.n_ff_shexp * sizeof(float), err, "shexp_u")) ||
        !(shexp_h_ = (float*) dev_alloc((size_t) max_win_ * g.n_ff_shexp * sizeof(float), err, "shexp_h")) ||
        !(shexp_out_ = (float*) dev_alloc((size_t) max_win_ * g.n_embd * sizeof(float), err, "shexp_out")) ||
        !(moe_out_ = (float*) dev_alloc((size_t) max_pairs * g.n_embd * sizeof(float), err, "moe_out")) ||
        !(moe_scratch_ = dev_alloc(moe_scr_bytes, err, "moe_scratch")) ||
        !(moe_ptr_ = (unsigned long long*) dev_alloc((size_t) max_pairs * sizeof(unsigned long long), err, "moe_ptr")) ||
        !(moe_start_ = (int32_t*) dev_alloc((size_t) (max_pairs + 2) * sizeof(int32_t), err, "moe_start")) ||
        !(moe_ngroups_ = (int32_t*) dev_alloc(sizeof(int32_t), err, "moe_ngroups")) ||
        !(moe_dst_ = (int32_t*) dev_alloc((size_t) max_pairs * sizeof(int32_t), err, "moe_dst")) ||
        !(moe_tok_ = (int32_t*) dev_alloc((size_t) max_pairs * sizeof(int32_t), err, "moe_tok")) ||
        !(logits_ = (float*) dev_alloc((size_t) max_win_ * g.n_vocab * sizeof(float), err, "logits")) ||
        !(pick_dev_ = (int32_t*) dev_alloc((size_t) max_win_ * sizeof(int32_t), err, "pick_dev"))) {
        return false;
    }

    // 5. MTP scratch
    if (model_.mtp().present) {
        if (!(h_last_ = (float*) dev_alloc((size_t) g.n_embd * sizeof(float), err, "h_last")) ||
            !(h_win_ = (float*) dev_alloc((size_t) max_win_ * g.n_embd * sizeof(float), err, "h_win")) ||
            !(mtp_eh_in_ = (float*) dev_alloc((size_t) max_win_ * 2 * g.n_embd * sizeof(float), err, "mtp_eh_in")) ||
            !(mtp_hid_ = (float*) dev_alloc((size_t) g.n_embd * sizeof(float), err, "mtp_hid")) ||
            !(mtp_tok_dev_ = (int32_t*) dev_alloc(sizeof(int32_t), err, "mtp_tok_dev")) ||
            !(mtp_logits_ = (float*) dev_alloc((size_t) g.n_vocab * sizeof(float), err, "mtp_logits")) ||
            !(mtp_pick_dev_ = (int32_t*) dev_alloc(sizeof(int32_t), err, "mtp_pick_dev")) ||
            !(mtp_tab_dev_ = (unsigned long long*) dev_alloc((size_t) g.n_expert * sizeof(unsigned long long), err,
                                                             "mtp_tab_dev")) ||
            !(mtp_prev_tok_ = (int32_t*) dev_alloc((size_t) max_win_ * sizeof(int32_t), err, "mtp_prev_tok"))) {
            return false;
        }
        std::vector<unsigned long long> mtp_tab((size_t) g.n_expert);
        for (int e = 0; e < g.n_expert; ++e) {
            mtp_tab[(size_t) e] = (unsigned long long) (model_.mtp().experts_dev + (size_t) e * model_.mtp().layer.expert_stride);
        }
        cudaMemcpyAsync(mtp_tab_dev_, mtp_tab.data(), (size_t) g.n_expert * sizeof(unsigned long long),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemsetAsync(h_last_, 0, (size_t) g.n_embd * sizeof(float), stream_);
    }

    return cudaStreamSynchronize(stream_) == cudaSuccess;
}

model::Result Qwen35MoeSession::prepare() {
    if (model_.experts()) {
        std::string err;
        // ExpertTier already warms up during Model::attach()
    }
    return {};
}

void Qwen35MoeSession::reset_if_pos0(int64_t pos) {
    if (pos != 0) return;
    const core::OnDevice dev_guard(model_.device());
    rope_delta_ = 0;
    h_last_valid_ = false;
    h_last_pos_ = -1;
    if (gdn_state_ && gdn_state_bytes_ > 0) {
        cudaMemsetAsync(gdn_state_, 0, gdn_state_bytes_, stream_);
    }
}

kernels::KvInt8 Qwen35MoeSession::kv_int8_layer(int attn_idx) const {
    kernels::KvInt8 q8;
    if (model_.kv_format() == KvFormat::Int8) {
        q8.k = k_i8_[(size_t) attn_idx];
        q8.v = v_i8_[(size_t) attn_idx];
        q8.ks = ks_i8_[(size_t) attn_idx];
        q8.vs = vs_i8_[(size_t) attn_idx];
    }
    return q8;
}

int Qwen35MoeSession::max_window() const { return max_win_; }
int Qwen35MoeSession::max_verify_window() const { return max_win_; }

model::Result Qwen35MoeSession::forward_decode_trunk(const int32_t* tokens_host, int n_tok, int64_t pos0,
                                                     bool save_commit) {
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    const kernels::RopeSpec rope = make_rope_spec(g);

    std::vector<int32_t> pos3((size_t) n_tok * 3);
    for (int t = 0; t < n_tok; ++t) {
        const int32_t p = (int32_t) (pos0 + t + rope_delta_);
        pos3[(size_t) t * 3 + 0] = p;
        pos3[(size_t) t * 3 + 1] = p;
        pos3[(size_t) t * 3 + 2] = p;
    }
    cudaMemcpyAsync(tok_dev_, tokens_host, (size_t) n_tok * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(pos_dev_, pos3.data(), (size_t) n_tok * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    kernels::iq_embed_rows(kTypeBf16, model_.embedding(), (size_t) g.n_embd * 2, tok_dev_, n_tok, g.n_embd, x_, stream_);

    const int64_t C = g.gdn_conv_channels();
    const int64_t V = g.gdn_value_dim();
    const int64_t Q = (int64_t) g.n_head * g.head_dim;

    std::string err;
    if (!model_.experts()->begin_window(stream_, err)) return {model::Status::Error, err};
    if (model_.tier()->route_lossy()) model_.tier()->publish_held(stream_);

    for (int il = 0; il < g.n_layers; ++il) {
        const LayerWeights& lw = model_.layer(il);
        kernels::wgemm::norm_pack(x_, lw.attn_norm, g.eps, g.n_embd, n_tok, act_pack_, x_norm_, stream_);

        if (lw.recurrent) {
            const int g_idx = model_.gdn_slot(il);
            float* st = gdn_state_ + (size_t) g_idx * gdn_state_stride_;
            float* h_buf = commit_h_ + (size_t) g_idx * commit_h_stride_;
            float* qkv_buf = commit_qkv_ + (size_t) g_idx * commit_h_stride_;
            float* gate_buf = commit_gate_ + (size_t) g_idx * commit_gb_stride_;
            float* beta_buf = commit_beta_ + (size_t) g_idx * commit_gb_stride_;

            wgemm_q8_2(lw.qkv, qkv_buf, C, lw.gate_z, gdn_o_, V, act_pack_, n_tok, wgemm_ws_, stream_);
            // Note: dec_gdn_rec_split reads z (lw.gate_z output) in dec_gdn_rec_norm, so keep z in gdn_y_ and o in gdn_o_!
            cudaMemcpyAsync(gdn_y_, gdn_o_, (size_t) n_tok * V * sizeof(float), cudaMemcpyDeviceToDevice, stream_);

            kernels::DecRecArgs a;
            a.state = st;
            a.qkv = qkv_buf;
            a.conv_w = lw.ssm_conv1d;
            a.x = x_norm_;
            a.w_alpha = lw.ssm_alpha;
            a.w_beta = lw.ssm_beta;
            a.dt = lw.ssm_dt;
            a.ssm_a = lw.ssm_a;
            a.z = gdn_y_;
            a.gamma = lw.ssm_norm;
            a.h = h_buf;
            a.gate = gate_buf;
            a.beta = beta_buf;
            a.o = gdn_o_;
            a.y = nullptr;
            a.yq = yq_scratch_;
            a.C = (int) C;
            a.n_embd = (int) g.n_embd;
            a.h_k = g.gdn_k_heads;
            a.h_v = g.gdn_v_heads;
            a.eps = g.eps;
            a.gate_act = kernels::GdnGate::Silu;

            // Ada (sm_89) requires dec_gdn_rec_split + dec_gdn_rec_norm (no thread-block clusters).
            kernels::dec_gdn_rec_split(a, n_tok, stream_);
            kernels::dec_gdn_rec_norm(a, n_tok, stream_);

            if (!save_commit) {
                cudaMemcpyAsync(commit_keep_dev_, &n_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
                kernels::GdnCommitLayers cl;
                cl.state = st;
                cl.h = h_buf;
                cl.qkv = qkv_buf;
                cl.gate = gate_buf;
                cl.beta = beta_buf;
                cl.state_stride = gdn_state_stride_;
                cl.h_stride = commit_h_stride_;
                cl.gb_stride = commit_gb_stride_;
                cl.C = (int) C;
                cl.h_k = g.gdn_k_heads;
                cl.h_v = g.gdn_v_heads;
                cl.n_layers = 1;
                cl.n_keep = commit_keep_dev_;
                kernels::gdn_commit_layers(cl, stream_, 32, max_win_);
            }

            kernels::wgemm::pack(gdn_o_, V, V, n_tok, act_pack_, stream_);
            // Wait: dec_gdn_rec_norm wrote q8_1 into yq_scratch_, so native_mmvq / native_q8_0_mmvq is exact and avoids re-packing!
            kernels::native_q8_0_mmvq(lw.ssm_out.raw, yq_scratch_, gdn_y_, (int) V, (int) g.n_embd, n_tok, stream_);
            kernels::add_scaled(x_, gdn_y_, nullptr, (int64_t) n_tok * g.n_embd, stream_);
        } else {
            const int a_idx = model_.attn_slot(il);
            const kernels::KvInt8 q8 = kv_int8_layer(a_idx);
            const uint16_t* k_cache = q8.k ? nullptr : k_fp16_[(size_t) a_idx];
            const uint16_t* v_cache = q8.v ? nullptr : v_fp16_[(size_t) a_idx];

            wgemm_q8_3(lw.q, q_full_, 2 * Q, lw.k, k_proj_, (int64_t) g.n_kv * g.head_dim, lw.v, v_proj_,
                       (int64_t) g.n_kv * g.head_dim, act_pack_, n_tok, wgemm_ws_, stream_);
            kernels::attn_qk_prepare(q_full_, k_proj_, v_proj_, lw.q_norm, lw.k_norm, g.eps, rope, pos_dev_, n_tok,
                                     g.n_head, g.n_kv, q_rot_, const_cast<uint16_t*>(k_cache),
                                     const_cast<uint16_t*>(v_cache), pos0, stream_, g.head_dim, true, 0, nullptr, q8);
            kernels::gqa_decode_attn(q_rot_, k_cache, v_cache, g.n_head, g.n_kv, pos0, n_tok, gqa_scratch_,
                                     model_.context(), attn_out_, stream_, nullptr, q8);
            kernels::attn_gate(attn_out_, q_full_, attn_gated_, n_tok, g.n_head, stream_);
            kernels::wgemm::pack(attn_gated_, Q, Q, n_tok, act_pack_, stream_);
            wgemm_q8(lw.o, act_pack_, n_tok, x_, g.n_embd, wgemm_ws_, stream_, kernels::wgemm::Epilogue::Add);
        }

        // Post-attention norm + MoE + shared expert
        kernels::wgemm::norm_pack(x_, lw.post_attn_norm, g.eps, g.n_embd, n_tok, act_pack_, x_norm_, stream_);

        // Router (Softmax, weight_scale = 1.0)
        kernels::RouterArgs ra;
        ra.n_expert = g.n_expert;
        ra.n_embd = g.n_embd;
        ra.k = g.n_used;
        ra.weight_scale = 1.0f;
        ra.gate = kernels::RouterGate::Softmax;
        if (model_.tier()->route_lossy()) {
            ra.prior = model_.tier()->route_prior();
            ra.held = model_.tier()->held_tabs(il);
        }
        kernels::router(x_norm_, lw.gate_inp, nullptr, n_tok, ra, router_logits_, router_ids_, router_weights_, stream_);

        // CPU misses ring (concurrent with GPU hits + shared expert)
        model_.experts()->ring(il, n_tok, x_norm_, router_ids_, stream_);

        // Shared expert: gate_inp_shexp . x_norm, plus SwiGLU(gate, up) -> down
        kernels::f32_rows_dot(x_norm_, lw.shexp_gate_inp, shexp_gate_, n_tok, 1, g.n_embd, stream_);
        wgemm_q8_2(lw.shexp_gate, shexp_g_, g.n_ff_shexp, lw.shexp_up, shexp_u_, g.n_ff_shexp, act_pack_, n_tok,
                   wgemm_ws_, stream_);
        kernels::swiglu_scaled(shexp_g_, shexp_u_, nullptr, nullptr, shexp_h_, n_tok, g.n_ff_shexp, g.n_ff_shexp,
                               stream_);
        kernels::wgemm::pack(shexp_h_, g.n_ff_shexp, g.n_ff_shexp, n_tok, act_pack_, stream_);
        wgemm_q8(lw.shexp_down, act_pack_, n_tok, shexp_out_, g.n_embd, wgemm_ws_, stream_);

        // GPU-resident routed experts
        const int pairs = n_tok * g.n_used;
        kernels::quantize_q8_1_rows(x_norm_, n_tok, g.n_embd, yq_scratch_, stream_);
        kernels::moe_plan(router_ids_, n_tok, g.n_used, g.n_expert, model_.experts()->tab(il), moe_ptr_, moe_start_,
                          moe_ngroups_, moe_dst_, moe_tok_, stream_);
        const auto nl = kernels::native_expert_layout(lw.gu_type, lw.d_type, g.n_embd, g.n_ff_exp);
        kernels::native_expert_grouped(nl, moe_ptr_, moe_start_, moe_ngroups_, moe_dst_, moe_tok_, pairs, pairs,
                                       yq_scratch_, moe_scratch_, moe_out_, stream_);

        // Merge CPU misses + reduce-add into residual x_
        model_.experts()->merge(il, n_tok, router_ids_, moe_out_, stream_);
        launch_moe_reduce_add(moe_out_, router_weights_, n_tok, g.n_used, (int) g.n_embd, shexp_out_, shexp_gate_, x_,
                              stream_);
        moe_lookups_ += pairs;
    }

    model_.experts()->end_window(n_tok, stream_);

    if (model_.mtp().present && h_win_) {
        cudaMemcpyAsync(h_win_, x_, (size_t) n_tok * g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    }

    kernels::wgemm::norm_pack(x_, model_.output_norm(), g.eps, g.n_embd, n_tok, act_pack_, x_norm_, stream_);
    wgemm_q8(model_.head(), act_pack_, n_tok, logits_, g.n_vocab, wgemm_ws_, stream_);

    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        return {model::Status::Error, "qwen35moe: CUDA error in decode"};
    }
    if (model_.experts()->failed(err)) return {model::Status::Error, err};
    return {};
}

model::Result Qwen35MoeSession::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0 || r.n_tokens > max_win_) {
        return {model::Status::Error, "qwen35moe: invalid decode window size"};
    }
    if (r.pos + r.n_tokens > model_.context()) {
        return {model::Status::Refused, "qwen35moe: context length exceeded"};
    }
    reset_if_pos0(r.pos);

    // Save previous tokens for MTP if needed
    last_win_rows_ = r.n_tokens;
    last_win_pos0_ = r.pos;
    last_win_tokens_.assign(r.tokens, r.tokens + r.n_tokens);

    const bool defer_gdn_commit = (max_win_ > 1);
    if (auto res = forward_decode_trunk(r.tokens, r.n_tokens, r.pos, defer_gdn_commit); !res.ok()) {
        return res;
    }

    const Geometry& g = model_.geo();
    const core::OnDevice dev_guard(model_.device());

    // Sample row tokens / next_token / logits
    kernels::SamplerParams sp = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!r.sampling || sp.temperature <= 0.0f) sp.greedy = true;
    sp.logit_bias = logit_bias_;

    const int32_t* hist_ptr = nullptr;
    int hist_len = 0;
    if (r.history && r.history_len > 0 && sp.penalty_last_n > 0) {
        const int need = r.n_tokens * r.history_len;
        if (need > history_cap_) {
            std::string err;
            if (!(history_dev_ = (int32_t*) dev_alloc((size_t) need * sizeof(int32_t), err, "history_dev"))) {
                return {model::Status::Error, err};
            }
            history_cap_ = need;
        }
        cudaMemcpyAsync(history_dev_, r.history, (size_t) need * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        hist_ptr = history_dev_;
        hist_len = r.history_len;
    }

    if (r.row_tokens) {
        kernels::sample_tokens(logits_, r.n_tokens, (int) g.n_vocab, hist_ptr, hist_len, sp, pick_dev_, stream_);
        cudaMemcpyAsync(r.row_tokens, pick_dev_, (size_t) r.n_tokens * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        if (r.next_token) {
            cudaMemcpyAsync(r.next_token, pick_dev_ + r.n_tokens - 1, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        }
    } else if (r.next_token) {
        kernels::SamplerParams sp1 = sp;
        if (hist_ptr) {
            hist_ptr += (size_t) (r.n_tokens - 1) * hist_len;
        }
        kernels::sample_tokens(logits_ + (size_t) (r.n_tokens - 1) * g.n_vocab, 1, (int) g.n_vocab, hist_ptr, hist_len,
                               sp1, pick_dev_, stream_);
        cudaMemcpyAsync(r.next_token, pick_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    }

    if (r.logits) {
        cudaMemcpyAsync(r.logits, logits_ + (size_t) (r.n_tokens - 1) * g.n_vocab,
                        (size_t) g.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    }

    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        return {model::Status::Error, "qwen35moe: CUDA error in decode sampling"};
    }
    return {};
}

model::Result Qwen35MoeSession::forward_mtp_tokens(const int32_t* tokens_dev, const float* prev_hid_dev, int n_tok,
                                                   int64_t pos0, float* hid_out, float* logits_out) {
    const Geometry& g = model_.geo();
    const MtpWeights& mtp = model_.mtp();
    const LayerWeights& lw = mtp.layer;
    const kernels::RopeSpec rope = make_rope_spec(g);
    const int64_t Q = (int64_t) g.n_head * g.head_dim;
    const int64_t KV = (int64_t) g.n_kv * g.head_dim;

    // Embedding in x_, then concat [rms_norm(emb, enorm), rms_norm(prev_hid, hnorm)] -> mtp_eh_in_
    kernels::iq_embed_rows(kTypeBf16, model_.embedding(), (size_t) g.n_embd * 2, tokens_dev, n_tok, g.n_embd, x_, stream_);
    kernels::rms_norm_rows(x_, mtp.enorm, mtp_eh_in_, n_tok, g.n_embd, g.eps, stream_, 2 * g.n_embd);
    kernels::rms_norm_rows(prev_hid_dev, mtp.hnorm, mtp_eh_in_ + g.n_embd, n_tok, g.n_embd, g.eps, stream_, 2 * g.n_embd);

    kernels::wgemm::pack(mtp_eh_in_, 2 * g.n_embd, 2 * g.n_embd, n_tok, act_pack_, stream_);
    wgemm_q8(mtp.eh_proj, act_pack_, n_tok, x_, g.n_embd, wgemm_ws_, stream_);

    // Layer 40 full attention (MTP KV slot = model_.n_attn_layers())
    std::vector<int32_t> pos3((size_t) n_tok * 3);
    for (int t = 0; t < n_tok; ++t) {
        const int32_t p = (int32_t) (pos0 + t + rope_delta_);
        pos3[(size_t) t * 3 + 0] = p;
        pos3[(size_t) t * 3 + 1] = p;
        pos3[(size_t) t * 3 + 2] = p;
    }
    cudaMemcpyAsync(pos_dev_, pos3.data(), (size_t) n_tok * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    kernels::wgemm::norm_pack(x_, lw.attn_norm, g.eps, g.n_embd, n_tok, act_pack_, x_norm_, stream_);
    const int a_idx = model_.n_attn_layers();
    const kernels::KvInt8 q8 = kv_int8_layer(a_idx);
    const uint16_t* k_cache = q8.k ? nullptr : k_fp16_[(size_t) a_idx];
    const uint16_t* v_cache = q8.v ? nullptr : v_fp16_[(size_t) a_idx];

    wgemm_q8_3(lw.q, q_full_, 2 * Q, lw.k, k_proj_, KV, lw.v, v_proj_, KV, act_pack_, n_tok, wgemm_ws_, stream_);
    kernels::attn_qk_prepare(q_full_, k_proj_, v_proj_, lw.q_norm, lw.k_norm, g.eps, rope, pos_dev_, n_tok, g.n_head,
                             g.n_kv, q_rot_, const_cast<uint16_t*>(k_cache), const_cast<uint16_t*>(v_cache), pos0,
                             stream_, g.head_dim, true, 0, nullptr, q8);
    kernels::gqa_decode_attn(q_rot_, k_cache, v_cache, g.n_head, g.n_kv, pos0, n_tok, gqa_scratch_, model_.context(),
                             attn_out_, stream_, nullptr, q8);
    kernels::attn_gate(attn_out_, q_full_, attn_gated_, n_tok, g.n_head, stream_);
    kernels::wgemm::pack(attn_gated_, Q, Q, n_tok, act_pack_, stream_);
    wgemm_q8(lw.o, act_pack_, n_tok, x_, g.n_embd, wgemm_ws_, stream_, kernels::wgemm::Epilogue::Add);

    // Layer 40 MoE (all 256 experts on GPU!) + shared expert
    kernels::wgemm::norm_pack(x_, lw.post_attn_norm, g.eps, g.n_embd, n_tok, act_pack_, x_norm_, stream_);
    kernels::RouterArgs ra;
    ra.n_expert = g.n_expert;
    ra.n_embd = g.n_embd;
    ra.k = g.n_used;
    ra.weight_scale = 1.0f;
    ra.gate = kernels::RouterGate::Softmax;
    kernels::router(x_norm_, lw.gate_inp, nullptr, n_tok, ra, router_logits_, router_ids_, router_weights_, stream_);

    kernels::f32_rows_dot(x_norm_, lw.shexp_gate_inp, shexp_gate_, n_tok, 1, g.n_embd, stream_);
    wgemm_q8_2(lw.shexp_gate, shexp_g_, g.n_ff_shexp, lw.shexp_up, shexp_u_, g.n_ff_shexp, act_pack_, n_tok,
               wgemm_ws_, stream_);
    kernels::swiglu_scaled(shexp_g_, shexp_u_, nullptr, nullptr, shexp_h_, n_tok, g.n_ff_shexp, g.n_ff_shexp, stream_);
    kernels::wgemm::pack(shexp_h_, g.n_ff_shexp, g.n_ff_shexp, n_tok, act_pack_, stream_);
    wgemm_q8(lw.shexp_down, act_pack_, n_tok, shexp_out_, g.n_embd, wgemm_ws_, stream_);

    const int pairs = n_tok * g.n_used;
    kernels::quantize_q8_1_rows(x_norm_, n_tok, g.n_embd, yq_scratch_, stream_);
    kernels::moe_plan(router_ids_, n_tok, g.n_used, g.n_expert, mtp_tab_dev_, moe_ptr_, moe_start_, moe_ngroups_, moe_dst_,
                      moe_tok_, stream_);
    const auto nl = kernels::native_expert_layout(lw.gu_type, lw.d_type, g.n_embd, g.n_ff_exp);
    kernels::native_expert_grouped(nl, moe_ptr_, moe_start_, moe_ngroups_, moe_dst_, moe_tok_, pairs, pairs,
                                   yq_scratch_, moe_scratch_, moe_out_, stream_);

    launch_moe_reduce_add(moe_out_, router_weights_, n_tok, g.n_used, (int) g.n_embd, shexp_out_, shexp_gate_, x_,
                          stream_);

    if (hid_out) {
        cudaMemcpyAsync(hid_out, x_, (size_t) n_tok * g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    }
    if (logits_out) {
        kernels::wgemm::norm_pack(x_, mtp.shared_head_norm, g.eps, g.n_embd, n_tok, act_pack_, x_norm_, stream_);
        wgemm_q8(model_.head(), act_pack_, n_tok, logits_out, g.n_vocab, wgemm_ws_, stream_);
    }
    return {};
}

model::Result Qwen35MoeSession::decode_kept(ModelSession* const* sessions, const int* kept, int n) {
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    for (int i = 0; i < n; ++i) {
        auto* s = static_cast<Qwen35MoeSession*>(sessions[i]);
        const int k = kept[i];
        if (k <= 0) continue;
        if (s->max_win_ > 1 && model_.n_gdn_layers() > 0) {
            cudaMemcpyAsync(s->commit_keep_dev_, &k, sizeof(int32_t), cudaMemcpyHostToDevice, s->stream_);
            kernels::GdnCommitLayers cl;
            cl.state = s->gdn_state_;
            cl.h = s->commit_h_;
            cl.qkv = s->commit_qkv_;
            cl.gate = s->commit_gate_;
            cl.beta = s->commit_beta_;
            cl.state_stride = s->gdn_state_stride_;
            cl.h_stride = s->commit_h_stride_;
            cl.gb_stride = s->commit_gb_stride_;
            cl.C = (int) g.gdn_conv_channels();
            cl.h_k = g.gdn_k_heads;
            cl.h_v = g.gdn_v_heads;
            cl.n_layers = model_.n_gdn_layers();
            cl.n_keep = s->commit_keep_dev_;
            kernels::gdn_commit_layers(cl, s->stream_, 32, s->max_win_);
        }
        if (model_.mtp().present && s->max_win_ > 1 && s->h_win_) {
            // Update MTP KV for accepted rows if we have a valid previous trunk hidden state
            if (s->h_last_valid_ && s->last_win_pos0_ == s->h_last_pos_ + 1) {
                // Row 0 pairs with h_last_; rows 1..k-1 pair with h_win_[0..k-2]
                cudaMemcpyAsync(s->mtp_prev_tok_, s->last_win_tokens_.data(), (size_t) k * sizeof(int32_t),
                                cudaMemcpyHostToDevice, s->stream_);
                // Build contiguous prev_hid in s->mtp_eh_in_? Better: copy h_last_ to h_win_ temporarily?
                // Even simpler: copy h_win_[k-1] to h_last_ AFTER running MTP!
                // Wait: mtp_hid_ is unused during decode_kept; we can run row 0 with h_last_, and rows 1..k-1 with h_win_!
                if (auto res = s->forward_mtp_tokens(s->mtp_prev_tok_, s->h_last_, 1, s->last_win_pos0_, nullptr, nullptr);
                    !res.ok()) {
                    return res;
                }
                if (k > 1) {
                    if (auto res = s->forward_mtp_tokens(s->mtp_prev_tok_ + 1, s->h_win_, k - 1,
                                                         s->last_win_pos0_ + 1, nullptr, nullptr);
                        !res.ok()) {
                        return res;
                    }
                }
            }
            cudaMemcpyAsync(s->h_last_, s->h_win_ + (size_t) (k - 1) * g.n_embd,
                            (size_t) g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, s->stream_);
            s->h_last_valid_ = true;
            s->h_last_pos_ = s->last_win_pos0_ + k - 1;
        }
        if (cudaStreamSynchronize(s->stream_) != cudaSuccess) {
            return {model::Status::Error, "qwen35moe: CUDA error in decode_kept"};
        }
    }
    return {};
}

model::Result Qwen35MoeSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    draft_ids_.clear();
    draft_conf_.clear();
    if (!model_.mtp().present || !h_last_valid_ || n <= 0) return {};
    if (pos + n > model_.context()) return {};

    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    const int n_draft = std::min(n, max_win_ - 1);
    if (n_draft <= 0) return {};

    int32_t cur_tok = anchor;
    const float* cur_hid = h_last_;
    kernels::SamplerParams greedy;
    greedy.greedy = true;

    for (int d = 0; d < n_draft; ++d) {
        cudaMemcpyAsync(mtp_tok_dev_, &cur_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        if (auto res = forward_mtp_tokens(mtp_tok_dev_, cur_hid, 1, pos + d, mtp_hid_, mtp_logits_); !res.ok()) {
            return res;
        }
        kernels::sample_tokens(mtp_logits_, 1, (int) g.n_vocab, nullptr, 0, greedy, mtp_pick_dev_, stream_);
        int32_t next_id = 0;
        cudaMemcpyAsync(&next_id, mtp_pick_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return {model::Status::Error, "qwen35moe: CUDA error in draft_begin"};
        }
        draft_ids_.push_back(next_id);
        draft_conf_.push_back(0.8f);
        cur_tok = next_id;
        cur_hid = mtp_hid_;
    }
    return {};
}

model::Result Qwen35MoeSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    (void) need;
    n = std::min<int>((int) draft_ids_.size(), max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = draft_ids_[(size_t) i];
        if (conf) conf[i] = draft_conf_[(size_t) i];
    }
    return {};
}

bool Qwen35MoeSession::ensure_prefill_ws(int64_t chunk_len, std::string& err) {
    if (pf_cap_ >= chunk_len) return true;
    release_prefill_ws();
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    const int64_t C = g.gdn_conv_channels();
    const int64_t V = g.gdn_value_dim();
    const int64_t Q = (int64_t) g.n_head * g.head_dim;
    const int64_t KV = (int64_t) g.n_kv * g.head_dim;
    const int64_t max_pairs = chunk_len * g.n_used;

    auto palloc = [&](size_t bytes, const char* tag) -> void* {
        if (bytes == 0) return nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            err = std::string("qwen35moe: out of device memory for prefill ") + tag;
            return nullptr;
        }
        pf_owned_.push_back(p);
        return p;
    };

    const size_t q8_act_bytes = prefill::q8::act_bytes(chunk_len, std::max<int64_t>({g.n_embd, V, Q, g.n_ff_shexp}));
    const size_t xq_bytes = prefill::mmq::q8_bytes(max_pairs, g.n_embd);
    const size_t hq_bytes = prefill::mmq::q8_bytes(max_pairs, g.n_ff_exp);
    const size_t sort_scr = kernels::moe_sort_scratch((int) max_pairs, g.n_expert);
    const size_t gdn_w = kernels::gdn_work_bytes(chunk_len, g.gdn_v_heads);

    uint64_t max_stride = 0, max_pad = 0;
    for (int il = 0; il < g.n_layers; ++il) {
        max_stride = std::max<uint64_t>(max_stride, model_.layer(il).expert_stride);
        max_pad = std::max<uint64_t>(max_pad, prefill::mmq::read_past_bytes(model_.layer(il).gu_type, g.n_embd));
        max_pad = std::max<uint64_t>(max_pad, prefill::mmq::read_past_bytes(model_.layer(il).d_type, g.n_ff_exp));
    }
    const size_t stage_bytes = (size_t) model_.stage_experts() * max_stride + max_pad;

    if (!(pf_tok_dev_ = (int32_t*) palloc((size_t) chunk_len * sizeof(int32_t), "tok")) ||
        !(pf_pos_dev_ = (int32_t*) palloc((size_t) chunk_len * 3 * sizeof(int32_t), "pos")) ||
        !(pf_x_ = (float*) palloc((size_t) chunk_len * g.n_embd * sizeof(float), "x")) ||
        !(pf_x_norm_ = (float*) palloc((size_t) chunk_len * g.n_embd * sizeof(float), "x_norm")) ||
        !(pf_q8_act_ = palloc(q8_act_bytes, "q8_act")) ||
        !(pf_q_full_ = (float*) palloc((size_t) chunk_len * 2 * Q * sizeof(float), "q_full")) ||
        !(pf_k_ = (float*) palloc((size_t) chunk_len * KV * sizeof(float), "k")) ||
        !(pf_v_ = (float*) palloc((size_t) chunk_len * KV * sizeof(float), "v")) ||
        !(pf_q_rot_ = (float*) palloc((size_t) chunk_len * Q * sizeof(float), "q_rot")) ||
        !(pf_attn_out_ = (float*) palloc((size_t) chunk_len * Q * sizeof(float), "attn_out")) ||
        !(pf_attn_gated_ = (float*) palloc((size_t) chunk_len * Q * sizeof(float), "attn_gated")) ||
        !(pf_gdn_qkv_ = (float*) palloc((size_t) chunk_len * C * sizeof(float), "gdn_qkv")) ||
        !(pf_gdn_h_ = (float*) palloc((size_t) chunk_len * C * sizeof(float), "gdn_h")) ||
        !(pf_gdn_z_ = (float*) palloc((size_t) chunk_len * V * sizeof(float), "gdn_z")) ||
        !(pf_gdn_ab_ = (float*) palloc((size_t) chunk_len * 2 * g.gdn_v_heads * sizeof(float), "gdn_ab")) ||
        !(pf_gdn_gate_ = (float*) palloc((size_t) chunk_len * g.gdn_v_heads * sizeof(float), "gdn_gate")) ||
        !(pf_gdn_beta_ = (float*) palloc((size_t) chunk_len * g.gdn_v_heads * sizeof(float), "gdn_beta")) ||
        !(pf_gdn_work_ = palloc(gdn_w, "gdn_work")) ||
        !(pf_gdn_y_ = (float*) palloc((size_t) chunk_len * V * sizeof(float), "gdn_y")) ||
        !(pf_gdn_yn_ = (float*) palloc((size_t) chunk_len * V * sizeof(float), "gdn_yn")) ||
        !(pf_router_logits_ = (float*) palloc((size_t) chunk_len * g.n_expert * sizeof(float), "router_logits")) ||
        !(pf_router_ids_ = (int32_t*) palloc((size_t) max_pairs * sizeof(int32_t), "router_ids")) ||
        !(pf_router_weights_ = (float*) palloc((size_t) max_pairs * sizeof(float), "router_weights")) ||
        !(pf_sort_scratch_ = palloc(sort_scr, "sort_scratch")) ||
        !(pf_bounds_ = (int32_t*) palloc((size_t) (g.n_expert + 1) * sizeof(int32_t), "bounds")) ||
        !(pf_sort_tok_ = (int32_t*) palloc((size_t) max_pairs * sizeof(int32_t), "sort_tok")) ||
        !(pf_sort_dst_ = (int32_t*) palloc((size_t) max_pairs * sizeof(int32_t), "sort_dst")) ||
        !(pf_sort_exp_ = (int32_t*) palloc((size_t) max_pairs * sizeof(int32_t), "sort_exp")) ||
        !(pf_id_map_dev_ = (int32_t*) palloc((size_t) max_pairs * sizeof(int32_t), "id_map")) ||
        !(pf_xq_ = palloc(xq_bytes, "xq")) ||
        !(pf_moe_gu_ = (float*) palloc((size_t) max_pairs * 2 * g.n_ff_exp * sizeof(float), "moe_gu")) ||
        !(pf_moe_h_ = (float*) palloc((size_t) max_pairs * g.n_ff_exp * sizeof(float), "moe_h")) ||
        !(pf_moe_hq_ = palloc(hq_bytes, "moe_hq")) ||
        !(pf_moe_out_ = (float*) palloc((size_t) max_pairs * g.n_embd * sizeof(float), "moe_out")) ||
        !(pf_shexp_gate_ = (float*) palloc((size_t) chunk_len * sizeof(float), "shexp_gate")) ||
        !(pf_shexp_g_ = (float*) palloc((size_t) chunk_len * g.n_ff_shexp * sizeof(float), "shexp_g")) ||
        !(pf_shexp_u_ = (float*) palloc((size_t) chunk_len * g.n_ff_shexp * sizeof(float), "shexp_u")) ||
        !(pf_shexp_h_ = (float*) palloc((size_t) chunk_len * g.n_ff_shexp * sizeof(float), "shexp_h")) ||
        !(pf_shexp_out_ = (float*) palloc((size_t) chunk_len * g.n_embd * sizeof(float), "shexp_out")) ||
        !(pf_stage_dev_ = (uint8_t*) palloc(stage_bytes, "stage"))) {
        release_prefill_ws();
        return false;
    }

    cudaMemsetAsync(pf_stage_dev_, 0, stage_bytes, stream_);
    pf_id_map_host_.resize((size_t) max_pairs);
    std::iota(pf_id_map_host_.begin(), pf_id_map_host_.end(), 0);
    cudaMemcpyAsync(pf_id_map_dev_, pf_id_map_host_.data(), (size_t) max_pairs * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream_);
    pf_bounds_host_.resize((size_t) g.n_expert + 1);
    if (!mmq_ctx_) {
        mmq_ctx_ = std::make_unique<prefill::mmq::Context>();
        for (int il = 0; il < g.n_layers; ++il) {
            prefill::mmq::load(model_.layer(il).gu_type, 2 * g.n_ff_exp);
            prefill::mmq::load(model_.layer(il).d_type, g.n_embd);
        }
    }
    pf_cap_ = chunk_len;
    return cudaStreamSynchronize(stream_) == cudaSuccess;
}

void Qwen35MoeSession::release_prefill_ws() {
    if (pf_owned_.empty()) return;
    const core::OnDevice dev_guard(model_.device());
    if (stream_) cudaStreamSynchronize(stream_);
    for (void* p : pf_owned_) cudaFree(p);
    pf_owned_.clear();
    pf_cap_ = 0;
}

void Qwen35MoeSession::end_prompt() { release_prefill_ws(); }

model::Result Qwen35MoeSession::forward_prefill_rows(const int32_t* tokens_host, const float* emb_rows_host,
                                                     int n_tok, int64_t pos0, const int32_t* mrope_pos_host) {
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    const kernels::RopeSpec rope = make_rope_spec(g);

    std::string err;
    if (!ensure_prefill_ws(n_tok, err)) return {model::Status::Error, err};
    if (model_.experts() && !model_.experts()->prompt_begin(stream_, err)) return {model::Status::Error, err};

    if (mrope_pos_host) {
        cudaMemcpyAsync(pf_pos_dev_, mrope_pos_host, (size_t) n_tok * 3 * sizeof(int32_t), cudaMemcpyHostToDevice,
                        stream_);
    } else {
        std::vector<int32_t> pos3((size_t) n_tok * 3);
        for (int t = 0; t < n_tok; ++t) {
            const int32_t p = (int32_t) (pos0 + t + rope_delta_);
            pos3[(size_t) t * 3 + 0] = p;
            pos3[(size_t) t * 3 + 1] = p;
            pos3[(size_t) t * 3 + 2] = p;
        }
        cudaMemcpyAsync(pf_pos_dev_, pos3.data(), (size_t) n_tok * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    }

    if (emb_rows_host) {
        cudaMemcpyAsync(pf_x_, emb_rows_host, (size_t) n_tok * g.n_embd * sizeof(float), cudaMemcpyHostToDevice,
                        stream_);
    } else {
        cudaMemcpyAsync(pf_tok_dev_, tokens_host, (size_t) n_tok * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        kernels::iq_embed_rows(kTypeBf16, model_.embedding(), (size_t) g.n_embd * 2, pf_tok_dev_, n_tok, g.n_embd,
                               pf_x_, stream_);
    }

    const int64_t C = g.gdn_conv_channels();
    const int64_t V = g.gdn_value_dim();
    const int64_t Q = (int64_t) g.n_head * g.head_dim;
    const int64_t KV = (int64_t) g.n_kv * g.head_dim;

    for (int il = 0; il < g.n_layers; ++il) {
        const LayerWeights& lw = model_.layer(il);
        kernels::rms_norm_rows(pf_x_, lw.attn_norm, n_tok, (int) g.n_embd, g.eps, pf_x_norm_, stream_);
        prefill::q8::quantize(pf_x_norm_, n_tok, g.n_embd, g.n_embd, pf_q8_act_, stream_);

        if (lw.recurrent) {
            const int g_idx = model_.gdn_slot(il);
            float* st = gdn_state_ + (size_t) g_idx * gdn_state_stride_;
            float* hist = st + (size_t) g.gdn_state * g.gdn_v_heads * g.gdn_state;

            const prefill::q8::Segment seg[2] = {
                {lw.qkv.codes, C, lw.qkv.scales_t, pf_gdn_qkv_, C},
                {lw.gate_z.codes, V, lw.gate_z.scales_t, pf_gdn_z_, V},
            };
            prefill::q8::gemm_segmented(seg, 2, g.n_embd, pf_q8_act_, n_tok, prefill::q8::Epilogue::Store, stream_);
            kernels::bf16_rows_dot(pf_x_norm_, lw.ssm_ab, pf_gdn_ab_, n_tok, 2 * g.gdn_v_heads, g.n_embd, stream_);
            kernels::gdn_gates(pf_gdn_ab_, lw.ssm_dt, lw.ssm_a, pf_gdn_gate_, pf_gdn_beta_, n_tok, stream_,
                               g.gdn_v_heads);
            kernels::gdn_conv(hist, pf_gdn_qkv_, lw.ssm_conv1d, pf_gdn_h_, n_tok, stream_, g.gdn_v_heads);
            kernels::gdn_recurrence(st, pf_gdn_h_, pf_gdn_gate_, pf_gdn_beta_, pf_gdn_z_, lw.ssm_norm, g.eps,
                                    pf_gdn_work_, pf_gdn_y_, nullptr, n_tok, stream_, kernels::GdnGate::Silu, pf_gdn_yn_,
                                    nullptr, nullptr, g.gdn_v_heads);
            prefill::q8::quantize(pf_gdn_yn_, n_tok, V, V, pf_q8_act_, stream_);
            prefill::q8::gemm(lw.ssm_out.codes, lw.ssm_out.scales_t, g.n_embd, V, pf_q8_act_, n_tok, pf_x_, g.n_embd,
                              prefill::q8::Epilogue::Add, stream_);
        } else {
            const int a_idx = model_.attn_slot(il);
            const kernels::KvInt8 q8 = kv_int8_layer(a_idx);
            const uint16_t* k_cache = q8.k ? nullptr : k_fp16_[(size_t) a_idx];
            const uint16_t* v_cache = q8.v ? nullptr : v_fp16_[(size_t) a_idx];

            const prefill::q8::Segment seg[3] = {
                {lw.q.codes, 2 * Q, lw.q.scales_t, pf_q_full_, 2 * Q},
                {lw.k.codes, KV, lw.k.scales_t, pf_k_, KV},
                {lw.v.codes, KV, lw.v.scales_t, pf_v_, KV},
            };
            prefill::q8::gemm_segmented(seg, 3, g.n_embd, pf_q8_act_, n_tok, prefill::q8::Epilogue::Store, stream_);
            kernels::attn_qk_prepare(pf_q_full_, pf_k_, pf_v_, lw.q_norm, lw.k_norm, g.eps, rope, pf_pos_dev_, n_tok,
                                     g.n_head, g.n_kv, pf_q_rot_, const_cast<uint16_t*>(k_cache),
                                     const_cast<uint16_t*>(v_cache), pos0, stream_, g.head_dim, true, 0, nullptr, q8);
            kernels::gqa_prompt_attn(pf_q_rot_, k_cache, v_cache, g.n_head, g.n_kv, pos0, n_tok, pf_attn_out_, stream_,
                                     q8);
            kernels::attn_gate(pf_attn_out_, pf_q_full_, pf_attn_gated_, n_tok, g.n_head, stream_);
            prefill::q8::quantize(pf_attn_gated_, n_tok, Q, Q, pf_q8_act_, stream_);
            prefill::q8::gemm(lw.o.codes, lw.o.scales_t, g.n_embd, Q, pf_q8_act_, n_tok, pf_x_, g.n_embd,
                              prefill::q8::Epilogue::Add, stream_);
        }

        // Post-attention norm + MoE + shared expert
        kernels::rms_norm_rows(pf_x_, lw.post_attn_norm, n_tok, (int) g.n_embd, g.eps, pf_x_norm_, stream_);
        kernels::RouterArgs ra;
        ra.n_expert = g.n_expert;
        ra.n_embd = g.n_embd;
        ra.k = g.n_used;
        ra.weight_scale = 1.0f;
        ra.gate = kernels::RouterGate::Softmax;
        kernels::f32_rows_dot(pf_x_norm_, lw.gate_inp, pf_router_logits_, n_tok, g.n_expert, g.n_embd, stream_);
        kernels::router_select(pf_router_logits_, nullptr, n_tok, ra, pf_router_ids_, pf_router_weights_, stream_);

        // Shared expert
        kernels::f32_rows_dot(pf_x_norm_, lw.shexp_gate_inp, pf_shexp_gate_, n_tok, 1, g.n_embd, stream_);
        prefill::q8::quantize(pf_x_norm_, n_tok, g.n_embd, g.n_embd, pf_q8_act_, stream_);
        const prefill::q8::Segment sseg[2] = {
            {lw.shexp_gate.codes, g.n_ff_shexp, lw.shexp_gate.scales_t, pf_shexp_g_, g.n_ff_shexp},
            {lw.shexp_up.codes, g.n_ff_shexp, lw.shexp_up.scales_t, pf_shexp_u_, g.n_ff_shexp},
        };
        prefill::q8::gemm_segmented(sseg, 2, g.n_embd, pf_q8_act_, n_tok, prefill::q8::Epilogue::Store, stream_);
        kernels::swiglu_scaled(pf_shexp_g_, pf_shexp_u_, nullptr, nullptr, pf_shexp_h_, n_tok, g.n_ff_shexp,
                               g.n_ff_shexp, stream_);
        prefill::q8::quantize(pf_shexp_h_, n_tok, g.n_ff_shexp, g.n_ff_shexp, pf_q8_act_, stream_);
        prefill::q8::gemm(lw.shexp_down.codes, lw.shexp_down.scales_t, g.n_embd, g.n_ff_shexp, pf_q8_act_, n_tok,
                          pf_shexp_out_, g.n_embd, prefill::q8::Epilogue::Store, stream_);

        // Routed experts via MMQ
        const int total_pairs = n_tok * g.n_used;
        kernels::moe_sort(pf_router_ids_, n_tok, g.n_used, g.n_expert, pf_sort_scratch_, pf_bounds_, pf_sort_tok_,
                          pf_sort_dst_, pf_sort_exp_, stream_);
        cudaMemcpyAsync(pf_bounds_host_.data(), pf_bounds_, (size_t) (g.n_expert + 1) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return {model::Status::Error, "qwen35moe: CUDA error in prefill moe_sort"};
        }

        prefill::mmq::quantize(pf_x_norm_, pf_sort_tok_, pf_xq_, lw.gu_type, g.n_embd, g.n_embd, total_pairs, stream_);

        const auto nl = kernels::native_expert_layout(lw.gu_type, lw.d_type, g.n_embd, g.n_ff_exp);
        std::vector<uint64_t> tab_host((size_t) g.n_expert);
        cudaMemcpyAsync(tab_host.data(), model_.experts()->tab(il), (size_t) g.n_expert * sizeof(uint64_t),
                        cudaMemcpyDeviceToHost, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return {model::Status::Error, "qwen35moe: CUDA error copying expert table"};
        }
        int stage_idx = 0;

        // Pass 1: gate + up
        for (int e = 0; e < g.n_expert; ++e) {
            const int cnt = pf_bounds_host_[(size_t) e + 1] - pf_bounds_host_[(size_t) e];
            if (cnt <= 0) continue;
            const uint8_t* w_ptr = reinterpret_cast<const uint8_t*>(tab_host[(size_t) e]);
            if (!w_ptr) {
                const uint8_t* hblob = model_.tier()->host_blob(il, e);
                if (!hblob) return {model::Status::Error, "qwen35moe: missing expert blob in prefill"};
                uint8_t* dst = pf_stage_dev_ + (size_t) stage_idx * lw.expert_stride;
                cudaMemcpyAsync(dst, hblob, lw.blob_bytes, cudaMemcpyHostToDevice, stream_);
                w_ptr = dst;
                stage_idx = (stage_idx + 1) % model_.stage_experts();
            }
            prefill::mmq::Product p;
            p.w = w_ptr;
            p.type = lw.gu_type;
            p.w_rows = 2 * g.n_ff_exp;
            p.w_cols = g.n_embd;
            p.expert_bytes = lw.expert_stride;
            p.n = 1;
            p.xq = pf_xq_;
            p.bounds = pf_bounds_ + e;
            p.ids = pf_id_map_dev_;
            p.total_rows = total_pairs;
            p.max_rows = cnt;
            p.dst = pf_moe_gu_;
            p.ld_dst = 2 * g.n_ff_exp;
            if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
                return {model::Status::Error,
                        "qwen35moe: CUDA error before mmq gu il=" + std::to_string(il) + " e=" + std::to_string(e) +
                            " type=" + std::to_string(lw.gu_type) + ": " + cudaGetErrorString(ce)};
            }
            mmq_ctx_->run(p, stream_);
        }

        kernels::swiglu_scaled(pf_moe_gu_, pf_moe_gu_ + g.n_ff_exp, nullptr, nullptr, pf_moe_h_, total_pairs,
                               g.n_ff_exp, 2 * g.n_ff_exp, stream_);
        prefill::mmq::quantize(pf_moe_h_, nullptr, pf_moe_hq_, lw.d_type, g.n_ff_exp, g.n_ff_exp, total_pairs, stream_);

        // Pass 2: down
        stage_idx = 0;
        for (int e = 0; e < g.n_expert; ++e) {
            const int cnt = pf_bounds_host_[(size_t) e + 1] - pf_bounds_host_[(size_t) e];
            if (cnt <= 0) continue;
            const uint8_t* w_ptr = reinterpret_cast<const uint8_t*>(tab_host[(size_t) e]);
            if (!w_ptr) {
                const uint8_t* hblob = model_.tier()->host_blob(il, e);
                uint8_t* dst = pf_stage_dev_ + (size_t) stage_idx * lw.expert_stride;
                cudaMemcpyAsync(dst, hblob, lw.blob_bytes, cudaMemcpyHostToDevice, stream_);
                w_ptr = dst;
                stage_idx = (stage_idx + 1) % model_.stage_experts();
            }
            prefill::mmq::Product p;
            p.w = w_ptr + nl.down_off;
            p.type = lw.d_type;
            p.w_rows = g.n_embd;
            p.w_cols = g.n_ff_exp;
            p.expert_bytes = lw.expert_stride;
            p.n = 1;
            p.xq = pf_moe_hq_;
            p.bounds = pf_bounds_ + e;
            p.ids = pf_sort_dst_;
            p.total_rows = total_pairs;
            p.max_rows = cnt;
            p.dst = pf_moe_out_;
            p.ld_dst = g.n_embd;
            if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
                return {model::Status::Error,
                        "qwen35moe: CUDA error before mmq down il=" + std::to_string(il) + " e=" + std::to_string(e) +
                            " type=" + std::to_string(lw.d_type) + ": " + cudaGetErrorString(ce)};
            }
            mmq_ctx_->run(p, stream_);
        }

        launch_moe_reduce_add(pf_moe_out_, pf_router_weights_, n_tok, g.n_used, (int) g.n_embd, pf_shexp_out_,
                              pf_shexp_gate_, pf_x_, stream_);
    }

    if (model_.mtp().present && max_win_ > 1 && n_tok > 0) {
        if (tokens_host && n_tok > 1) {
            // Keep MTP KV aligned for the final prefill tokens (last <= max_win_ tokens)
            const int tail_n = std::min(n_tok - 1, max_win_);
            const int start_t = n_tok - tail_n;
            cudaMemcpyAsync(mtp_prev_tok_, tokens_host + start_t, (size_t) tail_n * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_);
            for (int t = 0; t < tail_n; ++t) {
                if (auto res = forward_mtp_tokens(mtp_prev_tok_ + t, pf_x_ + (size_t) (start_t + t - 1) * g.n_embd, 1,
                                                  pos0 + start_t + t, nullptr, nullptr);
                    !res.ok()) {
                    return res;
                }
            }
        }
        cudaMemcpyAsync(h_last_, pf_x_ + (size_t) (n_tok - 1) * g.n_embd, (size_t) g.n_embd * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_);
        h_last_valid_ = true;
        h_last_pos_ = pos0 + n_tok - 1;
    }

    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        return {model::Status::Error, "qwen35moe: CUDA error in prefill"};
    }
    return {};
}

model::Result Qwen35MoeSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {};
    if (r.pos + r.n_tokens > model_.context()) {
        return {model::Status::Refused, "qwen35moe: context length exceeded"};
    }
    reset_if_pos0(r.pos);
    const int step = std::min<int>(kChunk, 512);
    int done = 0;
    while (done < r.n_tokens) {
        if (r.stop && r.stop()) break;
        const int n = std::min(step, r.n_tokens - done);
        if (auto res = forward_prefill_rows(r.tokens + done, nullptr, n, r.pos + done, nullptr); !res.ok()) {
            return res;
        }
        done += n;
        if (r.progress) r.progress(done);
    }
    if (!r.more) end_prompt();
    return {};
}

model::Result Qwen35MoeSession::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                             model::ImageGrid& grid) {
    if (!model_.flags().vision) {
        return {model::Status::NotImplemented, "qwen35moe: vision not enabled (pass --vision)"};
    }
    vision::Image img;
    std::string err;
    if (!vision::decode_image(data, bytes, img, err)) {
        return {model::Status::Error, "qwen35moe: image decode: " + err};
    }
    vision::Geometry vg;
    const vision::Size canvas = vision::fit_size(img.w, img.h, vg);
    const vision::Image resized = vision::to_canvas(img, canvas);
    std::vector<float> planar, patches;
    vision::normalize_planar(resized, planar);
    vision::patchify(planar, canvas, vg, patches);

    const int merge_px = vg.patch * vg.merge;
    grid.nx = canvas.w / merge_px;
    grid.ny = canvas.h / merge_px;
    n_rows = grid.nx * grid.ny;

    if (model_.vision_cpu()) {
        if (!model_.cpu_encoder()->encode(patches, canvas, rows)) {
            return {model::Status::Error, "qwen35moe: CPU vision encode failed"};
        }
    } else {
        if (!model_.vision_attach(n_rows, err)) {
            return {model::Status::Error, err};
        }
        if (!model_.cuda_encoder()->encode(patches, canvas, rows)) {
            return {model::Status::Error, "qwen35moe: CUDA vision encode: " + model_.cuda_encoder()->last_error()};
        }
    }
    return {};
}

model::Result Qwen35MoeSession::encode_patches(const std::vector<float>& patches, int w, int h,
                                               std::vector<float>& rows) {
    if (!model_.flags().vision) {
        return {model::Status::NotImplemented, "qwen35moe: vision not enabled"};
    }
    const int n_rows = (w / 32) * (h / 32);
    std::string err;
    if (model_.vision_cpu()) {
        if (!model_.cpu_encoder()->encode(patches, {w, h}, rows)) {
            return {model::Status::Error, "qwen35moe: CPU vision encode_patches failed"};
        }
    } else {
        if (!model_.vision_attach(n_rows, err)) return {model::Status::Error, err};
        if (!model_.cuda_encoder()->encode(patches, {w, h}, rows)) {
            return {model::Status::Error, "qwen35moe: CUDA vision encode: " + model_.cuda_encoder()->last_error()};
        }
    }
    return {};
}

void Qwen35MoeSession::images_done() { model_.vision_detach(); }

model::Result Qwen35MoeSession::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) {
    if (n_rows <= 0) return {};
    if (pos + n_rows > model_.context()) {
        return {model::Status::Refused, "qwen35moe: context length exceeded"};
    }
    reset_if_pos0(pos);
    const Geometry& g = model_.geo();
    const int64_t p = pos + rope_delta_;
    const int nx = grid.nx > 0 ? grid.nx : 0, ny = grid.ny > 0 ? grid.ny : 0;
    const bool is_grid = nx > 0 && ny > 0 && (int64_t) nx * ny == n_rows;
    const int step = std::min<int>(kChunk, 512);
    std::vector<int32_t> pos3;
    for (int at = 0; at < n_rows;) {
        const int n = std::min(step, n_rows - at);
        pos3.resize((size_t) n * 3);
        for (int t = 0; t < n; ++t) {
            const int j = at + t;
            pos3[(size_t) t * 3 + 0] = (int32_t) (is_grid ? p : p + j);
            pos3[(size_t) t * 3 + 1] = (int32_t) (is_grid ? p + j / nx : p + j);
            pos3[(size_t) t * 3 + 2] = (int32_t) (is_grid ? p + j % nx : p + j);
        }
        if (auto res = forward_prefill_rows(nullptr, rows + (size_t) at * g.n_embd, n, pos + at, pos3.data()); !res.ok()) {
            return res;
        }
        at += n;
    }
    if (is_grid) rope_delta_ += std::max(nx, ny) - n_rows;
    return {};
}

model::Result Qwen35MoeSession::set_logit_bias(const float* bias) {
    logit_bias_ = bias;
    return {};
}

model::Result Qwen35MoeSession::resample_row(int row, const float* bias, int32_t& token) {
    if (row < 0 || row >= last_win_rows_) {
        return {model::Status::Error, "qwen35moe: resample_row out of range"};
    }
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    kernels::SamplerParams sp;
    sp.greedy = true;
    sp.logit_bias = bias;
    kernels::sample_tokens(logits_ + (size_t) row * g.n_vocab, 1, (int) g.n_vocab, nullptr, 0, sp, pick_dev_, stream_);
    cudaMemcpyAsync(&token, pick_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        return {model::Status::Error, "qwen35moe: CUDA error in resample_row"};
    }
    return {};
}

model::Result Qwen35MoeSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n <= 0 || row0 + n > last_win_rows_) {
        return {model::Status::Error, "qwen35moe: row_logprobs out of range"};
    }
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    const size_t scr_f = kernels::row_logprobs_scratch_floats(n, (int) g.n_vocab);
    float* scr = nullptr;
    int32_t* picks_dev = nullptr;
    float* out_dev = nullptr;
    if (cudaMalloc(&scr, scr_f * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&picks_dev, (size_t) n * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&out_dev, (size_t) n * kernels::kLogprobStride * sizeof(float)) != cudaSuccess) {
        cudaFree(scr); cudaFree(picks_dev); cudaFree(out_dev);
        return {model::Status::Error, "qwen35moe: OOM in row_logprobs"};
    }
    cudaMemcpyAsync(picks_dev, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    kernels::row_logprobs(logits_ + (size_t) row0 * g.n_vocab, n, (int) g.n_vocab, picks_dev, top, out_dev, scr,
                          stream_);
    cudaMemcpyAsync(out, out_dev, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    const cudaError_t ce = cudaStreamSynchronize(stream_);
    cudaFree(scr);
    cudaFree(picks_dev);
    cudaFree(out_dev);
    if (ce != cudaSuccess) return {model::Status::Error, "qwen35moe: CUDA error in row_logprobs"};
    return {};
}

model::Result Qwen35MoeSession::copy_logits(int row, float* out) {
    if (row < 0 || row >= last_win_rows_) {
        return {model::Status::Error, "qwen35moe: copy_logits out of range"};
    }
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    cudaMemcpyAsync(out, logits_ + (size_t) row * g.n_vocab, (size_t) g.n_vocab * sizeof(float), cudaMemcpyDeviceToHost,
                    stream_);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        return {model::Status::Error, "qwen35moe: CUDA error in copy_logits"};
    }
    return {};
}

size_t Qwen35MoeSession::running_bytes() const {
    const Geometry& g = model_.geo();
    return 24 + gdn_state_bytes_ + (h_last_ ? (size_t) g.n_embd * sizeof(float) : 0);
}

model::Result Qwen35MoeSession::running_state(int64_t pos, bool save, core::RunningState& s) {
    (void) save;
    const Geometry& g = model_.geo();
    s.head.resize(24);
    std::memcpy(s.head.data(), &pos, sizeof(int64_t));
    std::memcpy(s.head.data() + 8, &rope_delta_, sizeof(int64_t));
    s.head[16] = h_last_valid_ ? 1 : 0;
    s.regions.clear();
    s.regions.push_back({gdn_state_, gdn_state_bytes_});
    if (h_last_) s.regions.push_back({h_last_, (size_t) g.n_embd * sizeof(float)});
    s.stream = stream_;
    return {};
}

model::Result Qwen35MoeSession::running_restored(int64_t pos, const uint8_t* head) {
    if (head) {
        std::memcpy(&rope_delta_, head + 8, sizeof(int64_t));
        h_last_valid_ = (head[16] != 0);
        h_last_pos_ = pos > 0 ? pos - 1 : -1;
    }
    return {};
}

size_t Qwen35MoeSession::cells_bytes(int64_t positions) const {
    if (positions <= 0) return 0;
    const Geometry& g = model_.geo();
    const int64_t row_elems = (int64_t) g.n_kv * g.head_dim;
    const size_t per_pos = model_.kv_format() == KvFormat::Int8
                               ? 2 * (kernels::kv_code_bytes((size_t) row_elems, false) +
                                      kernels::kv_scale_bytes((size_t) row_elems, false))
                               : 2 * (size_t) row_elems * sizeof(uint16_t);
    return (size_t) n_kv_layers_ * (size_t) positions * per_pos;
}

model::Result Qwen35MoeSession::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    const int64_t row_elems = (int64_t) g.n_kv * g.head_dim;
    kv.resize((size_t) n_kv_layers_);
    auto d2h = [&](core::ConversationBuffer& buf, const void* dev, size_t bytes) {
        buf.resize(bytes);
        const uint8_t* src = static_cast<const uint8_t*>(dev);
        buf.visit(0, bytes, [&](uint8_t* p, size_t n, size_t at) {
            cudaMemcpyAsync(p, src + at, n, cudaMemcpyDeviceToHost, stream_);
            return true;
        });
    };
    for (int i = 0; i < n_kv_layers_; ++i) {
        auto& dst = kv[(size_t) i];
        dst.cells = positions;
        dst.heads = g.n_kv;
        dst.head_dim = g.head_dim;
        dst.page_size = 1;
        if (model_.kv_format() == KvFormat::Int8) {
            const size_t cb = kernels::kv_code_bytes((size_t) positions * row_elems, false);
            const size_t sb = kernels::kv_scale_bytes((size_t) positions * row_elems, false);
            d2h(dst.k, k_i8_[(size_t) i], cb);
            d2h(dst.k_scale, ks_i8_[(size_t) i], sb);
            d2h(dst.v, v_i8_[(size_t) i], cb);
            d2h(dst.v_scale, vs_i8_[(size_t) i], sb);
        } else {
            const size_t b = (size_t) positions * row_elems * sizeof(uint16_t);
            d2h(dst.k, k_fp16_[(size_t) i], b);
            d2h(dst.v, v_fp16_[(size_t) i], b);
        }
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        return {model::Status::Error, "qwen35moe: CUDA error in save_cells"};
    }
    return {};
}

model::Result Qwen35MoeSession::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if ((int) kv.size() != n_kv_layers_) {
        return {model::Status::Error, "qwen35moe: restore_cells layer count mismatch"};
    }
    const core::OnDevice dev_guard(model_.device());
    const Geometry& g = model_.geo();
    const int64_t row_elems = (int64_t) g.n_kv * g.head_dim;
    auto h2d = [&](void* dev, const core::ConversationBuffer& buf, size_t bytes) {
        uint8_t* dst = static_cast<uint8_t*>(dev);
        buf.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
            cudaMemcpyAsync(dst + at, p, n, cudaMemcpyHostToDevice, stream_);
            return true;
        });
    };
    for (int i = 0; i < n_kv_layers_; ++i) {
        const auto& src = kv[(size_t) i];
        if (model_.kv_format() == KvFormat::Int8) {
            const size_t cb = kernels::kv_code_bytes((size_t) positions * row_elems, false);
            const size_t sb = kernels::kv_scale_bytes((size_t) positions * row_elems, false);
            h2d(k_i8_[(size_t) i], src.k, cb);
            h2d(ks_i8_[(size_t) i], src.k_scale, sb);
            h2d(v_i8_[(size_t) i], src.v, cb);
            h2d(vs_i8_[(size_t) i], src.v_scale, sb);
        } else {
            const size_t b = (size_t) positions * row_elems * sizeof(uint16_t);
            h2d(k_fp16_[(size_t) i], src.k, b);
            h2d(v_fp16_[(size_t) i], src.v, b);
        }
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        return {model::Status::Error, "qwen35moe: CUDA error in restore_cells"};
    }
    return {};
}

model::ModelSession::ExpertCounts Qwen35MoeSession::expert_counts() const {
    ExpertCounts ec;
    if (model_.tier()) {
        ec.hits = model_.tier()->hits();
        ec.lookups = model_.tier()->lookups();
        ec.offloaded = model_.tier()->offloaded();
        ec.files = model_.tier()->file_lookups();
    }
    return ec;
}

std::vector<model::ModelSession::CardExperts> Qwen35MoeSession::experts_by_card() const {
    std::vector<CardExperts> out;
    if (model_.tier()) {
        for (const auto& cs : model_.tier()->slots_by_card()) {
            out.push_back({cs.device, cs.slots, cs.bytes});
        }
    }
    return out;
}

std::string Qwen35MoeSession::info_words() const {
    std::ostringstream ss;
    ss << "kv=" << (model_.kv_format() == KvFormat::Int8 ? "int8" : "fp16")
       << " ctx=" << model_.context()
       << " mtp=" << (model_.mtp().present ? 1 : 0)
       << " spec=" << max_win_;
    return ss.str();
}

}  // namespace basalt::models::qwen35moe
