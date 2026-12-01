// src/models/qwen35moe/model.cpp - Qwen3.6 / qwen35moe model planning, loading, ExpertTier, MTP, and Vision.
#include "models/qwen35moe/model.hpp"
#include "models/qwen35moe/zha.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/mmproj.hpp"
#include "models/qwen35moe/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::models::qwen35moe {
namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeBf16 = 30;

uint64_t kv_bytes_per_token(const Geometry& g, int n_attn, bool has_mtp, KvFormat kv) {
    const int64_t row_elems = (int64_t) g.n_kv * g.head_dim;
    uint64_t per_layer = 0;
    if (kv == KvFormat::Int8) {
        per_layer = (uint64_t) (2 * (kernels::kv_code_bytes((size_t) row_elems, false) +
                                     kernels::kv_scale_bytes((size_t) row_elems, false)));
    } else if (kv == KvFormat::K8V4) {
        const uint64_t k_b = (uint64_t) (kernels::kv_code_bytes((size_t) row_elems, false) +
                                         kernels::kv_scale_bytes((size_t) row_elems, false));
        const uint64_t v_b = (uint64_t) ((row_elems / 32) * 18);
        per_layer = k_b + v_b;
    } else {
        per_layer = (uint64_t) (2 * row_elems * sizeof(uint16_t));
    }
    return (uint64_t) (n_attn + (has_mtp ? 1 : 0)) * per_layer;
}

}  // namespace

Qwen35MoeModel::Qwen35MoeModel() = default;

Qwen35MoeModel::~Qwen35MoeModel() {
    vision_detach();
    tier_.reset();
    experts_.reset();
    if (tier_rows_) cudaFreeHost(tier_rows_);
    if (embd_host_) cudaFreeHost(embd_host_);
    for (void* p : dev_)
        if (p) cudaFree(p);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* Qwen35MoeModel::device_buf(uint64_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    dev_.push_back(p);
    return p;
}

bool Qwen35MoeModel::load_q8(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                             Q8Mat& m, std::string& err) {
    const TensorEntry* te = pack_.find(name);
    if (!te || te->type != kTypeQ8_0) {
        err = "qwen35moe: tensor " + name + " missing or not Q8_0";
        return false;
    }
    const uint64_t expect = (uint64_t) rows * (uint64_t) (cols / 32) * 34ull;
    if (te->bytes != expect) {
        err = "qwen35moe: tensor " + name + " size mismatch";
        return false;
    }
    m.rows = rows;
    m.cols = cols;
    const uint64_t code_bytes = (uint64_t) rows * (uint64_t) cols;
    const uint64_t sc_bytes = (uint64_t) rows * (uint64_t) (cols / 32) * sizeof(uint16_t);
    uint8_t* planes = (uint8_t*) device_buf(te->bytes);
    m.codes = reinterpret_cast<const int8_t*>(planes);
    m.scales = reinterpret_cast<const uint16_t*>(planes + code_bytes);
    m.scales_t = (const uint16_t*) device_buf(prefill::q8::scale_plane_bytes(rows, cols));
    if (!planes || !m.scales_t) {
        err = "qwen35moe: out of device memory loading " + name;
        return false;
    }
    reads.add({file, te->offset, te->bytes, nullptr, -1, nullptr, planes, device_, core::Conv::Copy, te->bytes});
    return true;
}

float* Qwen35MoeModel::load_f32(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file,
                                std::string& err) {
    const TensorEntry* te = pack_.find(name);
    if (!te || te->type != kTypeF32 || te->bytes != floats * sizeof(float)) {
        err = "qwen35moe: tensor " + name + " missing or not F32[" + std::to_string(floats) + "]";
        return nullptr;
    }
    float* dst = (float*) device_buf(te->bytes);
    if (!dst) {
        err = "qwen35moe: out of device memory loading " + name;
        return nullptr;
    }
    reads.add({file, te->offset, te->bytes, nullptr, -1, nullptr, dst, device_, core::Conv::Copy, te->bytes});
    return dst;
}

uint16_t* Qwen35MoeModel::load_bf16(const std::string& name, uint64_t elems, core::LoadPlan& reads, int file,
                                    std::string& err) {
    const TensorEntry* te = pack_.find(name);
    if (!te || te->type != kTypeBf16 || te->bytes != elems * sizeof(uint16_t)) {
        err = "qwen35moe: tensor " + name + " missing or not BF16[" + std::to_string(elems) + "]";
        return nullptr;
    }
    uint16_t* dst = (uint16_t*) device_buf(te->bytes);
    if (!dst) {
        err = "qwen35moe: out of device memory loading " + name;
        return nullptr;
    }
    reads.add({file, te->offset, te->bytes, nullptr, -1, nullptr, dst, device_, core::Conv::Copy, te->bytes});
    return dst;
}

bool Qwen35MoeModel::vision_attach(int tokens, std::string& err) {
    if (!cuda_enc_) {
        err = "qwen35moe: started without --vision";
        return false;
    }
    const size_t need = cuda_enc_->arena_bytes(tokens);
    if (enc_arena_ && enc_bytes_ >= need) return true;
    vision_detach();

    const core::OnDevice dev_guard(device_);
    size_t free_b = 0, total_b = 0;
    const bool have_mem = (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
    const uint64_t floor = tier_ ? tier_->free_floor() : 0;
    const uint64_t keep_free = floor > 0 ? std::min<uint64_t>(floor, 256ull * kMiB) : 128ull * kMiB;
    const uint64_t want = (uint64_t) need + keep_free;
    const uint64_t lend_req = (floor >= keep_free) ? (uint64_t) need : (want - floor);
    if (tier_ && (!have_mem || free_b < want)) {
        tier_->settle();
        const int64_t before = tier_->slots();
        tier_->shrink();
        size_t free_after = 0, total_after = 0;
        const bool have_after = (core::gpu_mem_info(&free_after, &total_after) == cudaSuccess);
        if (!have_after || (uint64_t) free_after < want) {
            if (!tier_->partial_lend() || !tier_->lend(lend_req)) {
                tier_->lend_all();
            } else {
                size_t free_chk = 0, total_chk = 0;
                if (core::gpu_mem_info(&free_chk, &total_chk) == cudaSuccess && (uint64_t) free_chk < want) {
                    tier_->lend_all();
                }
            }
        }
        vision_lent_ = true;
        basalt::log::info("basalt qwen35moe",
                          "vision: borrowed VRAM from expert tier (%lld -> %lld slots, need %.0f MiB for %d image tokens)",
                          (long long) before, (long long) tier_->slots(), (double) need / (double) kMiB, tokens);
    }

    size_t free_post = 0, total_post = 0;
    if (core::gpu_mem_info(&free_post, &total_post) == cudaSuccess && (uint64_t) free_post < want) {
        vision_detach();
        err = "qwen35moe: insufficient VRAM budget for image encoder (" +
              std::to_string((unsigned long long) (need >> 20)) + " MiB needed + " +
              std::to_string((unsigned long long) (keep_free >> 20)) + " MiB reserve, " +
              std::to_string((unsigned long long) (free_post >> 20)) + " MiB free)";
        return false;
    }

    if (cudaMalloc(&enc_arena_, need) != cudaSuccess) {
        cudaGetLastError();
        enc_arena_ = nullptr;
        vision_detach();
        err = "qwen35moe: no device memory for image encoder (" + std::to_string((unsigned long long) (need >> 20)) +
              " MiB)";
        return false;
    }
    enc_bytes_ = need;
    if (!cuda_enc_->attach(enc_arena_, enc_bytes_, tokens, err)) {
        vision_detach();
        return false;
    }
    return true;
}

void Qwen35MoeModel::vision_detach() {
    if (enc_arena_) {
        const core::OnDevice dev_guard(device_);
        if (cuda_enc_) cuda_enc_->detach();
        cudaFree(enc_arena_);
        enc_arena_ = nullptr;
        enc_bytes_ = 0;
    }
    if (vision_lent_ && tier_) {
        vision_lent_ = false;
        const core::OnDevice dev_guard(device_);
        const int64_t before = tier_->slots();
        std::string rerr;
        if (!tier_->reclaim(rerr, /*restore=*/true)) {
            basalt::log::warn("basalt qwen35moe", "vision reclaim: %s", rerr.c_str());
        }
        tier_->grow();
        basalt::log::info("basalt qwen35moe", "vision: yielded VRAM back to expert tier (%lld -> %lld slots)",
                          (long long) before, (long long) tier_->slots());
    }
}

vision::CpuEncoder* Qwen35MoeModel::ensure_cpu_encoder(std::string& err) {
    if (cpu_enc_) return cpu_enc_.get();
    if (pack_.vision.bytes == 0 || pack_path_.empty()) {
        err = "qwen35moe: no vision/mmproj available for CPU fallback";
        return nullptr;
    }
    auto mp = std::make_unique<vision::Mmproj>();
    if (!mp->open(core::FileRange(pack_path_, pack_.vision.offset, pack_.vision.bytes), err,
                  "qwen3vl_merger", false)) {
        err = "qwen35moe: vision cpu fallback open: " + err;
        return nullptr;
    }
    auto enc = std::make_unique<vision::CpuEncoder>();
    if (!enc->init(*mp, 0, /*round_bf16=*/true, /*f16_quirks=*/false, err)) {
        err = "qwen35moe: vision cpu fallback init: " + err;
        return nullptr;
    }
    mmproj_ = std::move(mp);
    cpu_enc_ = std::move(enc);
    basalt::log::info("basalt qwen35moe", "image encoder: initialized lazy CPU fallback");
    return cpu_enc_.get();
}

model::Result Qwen35MoeModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                   std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    auto fail = [](const std::string& msg) { return model::Result{model::Status::Error, msg}; };
    if (req.paths.size() != 1) return fail("qwen35moe: expected a single .basalt pack");
    std::string err;
    if (!pack_.open(req.paths[0], err)) return fail(err);

    const Geometry& g = pack_.g;
    if (!kernels::dec_gdn_rec_supported(g.n_embd) ||
        !kernels::gdn_prompt_supported(g.gdn_state, g.gdn_k_heads, g.gdn_v_heads, g.gdn_conv)) {
        return fail("qwen35moe: GDN geometry is not supported by kernels");
    }
    if (g.head_dim != 256 || g.n_embd % 256 != 0 || g.n_ff_exp % 64 != 0 || g.n_expert > 256 || g.n_used > 16) {
        return fail("qwen35moe: unsupported attention or MoE geometry");
    }

    flags_ = req;
    device_ = (!req.gpus.cards.empty()) ? req.gpus.cards[0].device : 0;
    const core::OnDevice dev_guard(device_);

    if (req.kv == "k8v4") kv_ = KvFormat::K8V4;
    else if (req.kv == "int8") kv_ = KvFormat::Int8;
    else kv_ = KvFormat::Fp16;
    ctx_ = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (g.context_length > 0) ctx_ = std::min(ctx_, g.context_length);

    desc_.arch = kArch;
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const auto& el : pack_.experts) {
        desc_.expert_gate_up_type.push_back(el.gu_type);
        desc_.expert_down_type.push_back(el.d_type);
    }

    fd_ = platform::open_fd_utf8(req.paths[0]);
    if (fd_ < 0) return fail("qwen35moe: cannot open " + req.paths[0]);
    const int file = reads.file_fd(fd_);

    // Token embedding in pinned, device-mapped host RAM
    const TensorEntry* emb_te = pack_.find("token_embd.weight");
    if (!emb_te || emb_te->type != kTypeBf16 || emb_te->bytes != (uint64_t) g.n_vocab * g.n_embd * 2ull) {
        return fail("qwen35moe: missing or invalid BF16 token_embd.weight");
    }
    if (cudaHostAlloc((void**) &embd_host_, emb_te->bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &embd_dev_, embd_host_, 0) != cudaSuccess) {
        cudaGetLastError();
        return fail("qwen35moe: cannot allocate mapped host memory for token_embd.weight");
    }
    reads.add({file, emb_te->offset, emb_te->bytes, nullptr, -1, (uint8_t*) embd_host_, nullptr, device_,
               core::Conv::Copy, emb_te->bytes});

    if (!(output_norm_ = load_f32("output_norm.weight", (uint64_t) g.n_embd, reads, file, err))) return fail(err);
    if (!load_q8("output.weight", g.n_vocab, g.n_embd, reads, file, head_, err)) return fail(err);

    layers_.resize((size_t) g.n_layers);
    attn_idx_.assign((size_t) g.n_layers, -1);
    gdn_idx_.assign((size_t) g.n_layers, -1);
    n_attn_ = 0;
    n_gdn_ = 0;

    auto load_layer = [&](int il, LayerWeights& lw, bool is_mtp) -> bool {
        const std::string p = "blk." + std::to_string(il) + ".";
        lw.recurrent = !is_mtp && g.recurrent[(size_t) il];
        if (!(lw.attn_norm = load_f32(p + "attn_norm.weight", (uint64_t) g.n_embd, reads, file, err)) ||
            !(lw.post_attn_norm = load_f32(p + "post_attention_norm.weight", (uint64_t) g.n_embd, reads, file, err))) {
            return false;
        }
        if (lw.recurrent) {
            const int64_t C = g.gdn_conv_channels();
            const int64_t V = g.gdn_value_dim();
            if (!load_q8(p + "attn_qkv.weight", C, g.n_embd, reads, file, lw.qkv, err) ||
                !load_q8(p + "attn_gate.weight", V, g.n_embd, reads, file, lw.gate_z, err) ||
                !load_q8(p + "ssm_out.weight", g.n_embd, V, reads, file, lw.ssm_out, err) ||
                !(lw.ssm_ab = load_bf16(p + "ssm_ab.weight", (uint64_t) (2 * g.gdn_v_heads) * g.n_embd, reads, file, err)) ||
                !(lw.ssm_conv1d = load_f32(p + "ssm_conv1d.weight", (uint64_t) g.gdn_conv * C, reads, file, err)) ||
                !(lw.ssm_dt = load_f32(p + "ssm_dt.bias", (uint64_t) g.gdn_v_heads, reads, file, err)) ||
                !(lw.ssm_a = load_f32(p + "ssm_a", (uint64_t) g.gdn_v_heads, reads, file, err)) ||
                !(lw.ssm_norm = load_f32(p + "ssm_norm.weight", (uint64_t) g.gdn_state, reads, file, err))) {
                return false;
            }
            lw.ssm_alpha = lw.ssm_ab;
            lw.ssm_beta = lw.ssm_ab + (size_t) g.gdn_v_heads * g.n_embd;
        } else {
            const int64_t Q = (int64_t) g.n_head * g.head_dim;
            const int64_t KV = (int64_t) g.n_kv * g.head_dim;
            if (!load_q8(p + "attn_q.weight", 2 * Q, g.n_embd, reads, file, lw.q, err) ||
                !load_q8(p + "attn_k.weight", KV, g.n_embd, reads, file, lw.k, err) ||
                !load_q8(p + "attn_v.weight", KV, g.n_embd, reads, file, lw.v, err) ||
                !load_q8(p + "attn_output.weight", g.n_embd, Q, reads, file, lw.o, err) ||
                !(lw.q_norm = load_f32(p + "attn_q_norm.weight", (uint64_t) g.head_dim, reads, file, err)) ||
                !(lw.k_norm = load_f32(p + "attn_k_norm.weight", (uint64_t) g.head_dim, reads, file, err))) {
                return false;
            }
        }
        if (!(lw.gate_inp = load_f32(p + "ffn_gate_inp.weight", (uint64_t) g.n_expert * g.n_embd, reads, file, err)) ||
            !(lw.shexp_gate_inp = load_f32(p + "ffn_gate_inp_shexp.weight", (uint64_t) g.n_embd, reads, file, err)) ||
            !load_q8(p + "ffn_gate_shexp.weight", g.n_ff_shexp, g.n_embd, reads, file, lw.shexp_gate, err) ||
            !load_q8(p + "ffn_up_shexp.weight", g.n_ff_shexp, g.n_embd, reads, file, lw.shexp_up, err) ||
            !load_q8(p + "ffn_down_shexp.weight", g.n_embd, g.n_ff_shexp, reads, file, lw.shexp_down, err)) {
            return false;
        }
        return true;
    };

    for (int il = 0; il < g.n_layers; ++il) {
        if (!load_layer(il, layers_[(size_t) il], false)) return fail(err);
        if (layers_[(size_t) il].recurrent) gdn_idx_[(size_t) il] = n_gdn_++;
        else attn_idx_[(size_t) il] = n_attn_++;
        const auto& el = pack_.experts[(size_t) il];
        layers_[(size_t) il].gu_type = el.gu_type;
        layers_[(size_t) il].d_type = el.d_type;
        layers_[(size_t) il].blob_bytes = el.blob_bytes;
        layers_[(size_t) il].expert_stride = kernels::native_expert_stride(el.gu_type, el.blob_bytes, el.d_type);
    }

    if (req.spec > 1 && g.has_mtp() && !pack_.mtp_experts.empty()) {
        const int ml = g.n_layers;
        const std::string mp = "blk." + std::to_string(ml) + ".";
        mtp_.present = true;
        if (!(mtp_.enorm = load_f32(mp + "nextn.enorm.weight", (uint64_t) g.n_embd, reads, file, err)) ||
            !(mtp_.hnorm = load_f32(mp + "nextn.hnorm.weight", (uint64_t) g.n_embd, reads, file, err)) ||
            !(mtp_.shared_head_norm = load_f32(mp + "nextn.shared_head_norm.weight", (uint64_t) g.n_embd, reads, file, err)) ||
            !load_q8(mp + "nextn.eh_proj.weight", g.n_embd, 2 * g.n_embd, reads, file, mtp_.eh_proj, err) ||
            !load_layer(ml, mtp_.layer, true)) {
            return fail(err);
        }
        const auto& mel = pack_.mtp_experts[0];
        mtp_.layer.gu_type = mel.gu_type;
        mtp_.layer.d_type = mel.d_type;
        mtp_.layer.blob_bytes = mel.blob_bytes;
        mtp_.layer.expert_stride = kernels::native_expert_stride(mel.gu_type, mel.blob_bytes, mel.d_type);
        const uint64_t pad = prefill::mmq::read_past_bytes(mel.gu_type, g.n_embd);
        const uint64_t mtp_bytes = (uint64_t) g.n_expert * mtp_.layer.expert_stride + pad;
        uint8_t* dev_mtp = (uint8_t*) device_buf(mtp_bytes);
        if (!dev_mtp) return fail("qwen35moe: out of device memory for MTP experts");
        cudaMemset(dev_mtp, 0, mtp_bytes);
        mtp_.experts_dev = dev_mtp;
        for (int e = 0; e < g.n_expert; ++e) {
            reads.add({file, pack_.mtp_experts_range.offset + mel.offset + (uint64_t) e * mel.blob_bytes,
                       mel.blob_bytes, nullptr, -1, nullptr, dev_mtp + (uint64_t) e * mtp_.layer.expert_stride,
                       device_, core::Conv::Copy, mel.blob_bytes});
        }
    }

    // Vision staging
    pack_path_ = req.paths[0];
    if (req.vision) {
        if (pack_.vision.bytes == 0) return fail("qwen35moe: --vision needs vision/mmproj in the pack");
        mmproj_ = std::make_unique<vision::Mmproj>();
        if (!mmproj_->open(core::FileRange(req.paths[0], pack_.vision.offset, pack_.vision.bytes), err,
                           "qwen3vl_merger", false)) {
            return fail("qwen35moe: vision: " + err);
        }
        if (mmproj_->hp().proj != g.n_embd) {
            return fail("qwen35moe: vision projector width differs from n_embd");
        }
        const char* vcpu = std::getenv("BASALT_VISION_CPU");
        vision_cpu_ = vcpu && vcpu[0] == '1';
        if (vision_cpu_) {
            cpu_enc_ = std::make_unique<vision::CpuEncoder>();
            if (!cpu_enc_->init(*mmproj_, 0, /*round_bf16=*/true, /*f16_quirks=*/false, err)) {
                return fail("qwen35moe: vision cpu: " + err);
            }
            basalt::log::info("basalt qwen35moe", "image encoder: CPU (lazy on host)");
        } else {
            cuda_enc_ = std::make_unique<vision::CudaEncoder>();
            if (!cuda_enc_->stage(*mmproj_, true, err) || !cuda_enc_->create(err)) {
                return fail("qwen35moe: vision cuda: " + err);
            }
            mmproj_->release();
            basalt::log::info("basalt qwen35moe", "image encoder: %.2f GiB staged in page-locked RAM",
                              (double) cuda_enc_->weights_bytes() / (double) kGiB);
        }
    }

    // Reserve VRAM for KV cache (resident portion), GDN state, and decode scratch; prefill & vision borrow from ExpertTier
    const int n_sess = std::max(1, req.sessions);
    kv_resident_ = (req.kv_resident > 0) ? std::min<int64_t>(req.kv_resident, ctx_) : ctx_;
    zha_ = req.zha && (kv_ == KvFormat::Int8 || kv_ == KvFormat::K8V4) && kv_resident_ < ctx_;
    const uint64_t kv_per_tok = kv_bytes_per_token(g, n_attn_, false, kv_);
    const uint64_t kv_vram_bytes = (uint64_t) n_sess * (uint64_t) kv_resident_ * kv_per_tok;
    const uint64_t kv_far_host_bytes = (uint64_t) n_sess * (uint64_t) (ctx_ - kv_resident_) * kv_per_tok;
    const KvFormat mtp_kv = (kv_ == KvFormat::K8V4) ? KvFormat::Int8 : kv_;
    const uint64_t mtp_kv_bytes =
        mtp_.present ? (uint64_t) n_sess * 4096ull * kv_bytes_per_token(g, 1, false, mtp_kv) : 0;
    const int zha_max_win = (req.spec >= 2) ? std::min(req.spec + 1, 5) : 1;
    const uint64_t zha_vram =
        zha_ ? (uint64_t) n_sess *
                   zha_vram_bytes(ctx_ - kv_resident_, n_attn_, g.n_head, g.n_kv, zha_max_win, kZhaPoolPages,
                                  kZhaDefaultTopK, kv_ == KvFormat::K8V4)
             : 0;
    const uint64_t gdn_bytes = (uint64_t) n_sess * (uint64_t) n_gdn_ *
                               ((uint64_t) g.gdn_state * g.gdn_v_heads * g.gdn_state +
                                (uint64_t) g.gdn_conv_channels() * 3ull) * sizeof(float);
    const uint64_t decode_reserve = kv_vram_bytes + mtp_kv_bytes + gdn_bytes + zha_vram + 224ull * kMiB;

    uint64_t max_gu = 0, max_dn = 0;
    for (const auto& el : pack_.experts) {
        max_gu = std::max<uint64_t>(max_gu, prefill::mmq::gu_slot_bytes(el.gu_type, el.gu_type, g.n_ff_exp, g.n_embd));
        max_dn = std::max<uint64_t>(max_dn, prefill::mmq::matrix_bytes(el.d_type, g.n_embd, g.n_ff_exp));
    }
    stage_slot_ = max_gu + max_dn;
    stage_experts_ = 32;

    size_t vram_free = 0, vram_total = 0;
    core::gpu_mem_info(&vram_free, &vram_total);
    const char* kv_name = kv_ == KvFormat::K8V4 ? "k8v4" : (kv_ == KvFormat::Int8 ? "int8" : "fp16");
    if (kv_far_host_bytes > 0) {
        basalt::log::info("basalt qwen35moe",
                          "VRAM plan: free=%.2f GiB, kv=%.2f GiB VRAM (%lld/%lld cells, %s) + %.2f GiB RAM, gdn=%.0f MiB%s",
                          (double) vram_free / (double) kGiB, (double) kv_vram_bytes / (double) kGiB,
                          (long long) kv_resident_, (long long) ctx_, kv_name,
                          (double) kv_far_host_bytes / (double) kGiB, (double) gdn_bytes / (double) kMiB,
                          zha_ ? " (zha=on)" : "");
    } else {
        basalt::log::info("basalt qwen35moe",
                          "VRAM plan: free=%.2f GiB, kv=%.2f GiB (%s, ctx=%lld), gdn=%.0f MiB",
                          (double) vram_free / (double) kGiB, (double) kv_vram_bytes / (double) kGiB,
                          kv_name, (long long) ctx_, (double) gdn_bytes / (double) kMiB);
    }

    if (cudaHostAlloc((void**) &tier_rows_, (size_t) TierExperts::kMoePairs * g.n_embd * sizeof(float),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        return fail("qwen35moe: cannot allocate mapped host rows for ExpertTier");
    }

    core::ExpertTierSpec spec;
    spec.area = "basalt qwen35moe";
    spec.name = "Qwen3.6-35B-A3B";
    spec.n_layers = g.n_layers;
    spec.n_expert = g.n_expert;
    spec.top_k = g.n_used;
    spec.n_embd = g.n_embd;
    spec.n_ff = g.n_ff_exp;
    spec.path = req.paths[0];
    spec.fd = fd_;
    spec.range = pack_.experts_range;
    spec.gpus = req.gpus;
    spec.diag_tier_ram = req.diag_tier_ram;
    spec.diag_tier_vram = req.diag_tier_vram;
    spec.diag_tier_frozen = req.diag_tier_frozen;
    spec.vram_reserve_mib = req.vram_reserve_mib;
    spec.expert_cache = req.expert_cache;
    spec.resident_budget = req.resident_budget;
    spec.pool_workers = req.pool_workers;
    spec.pool_affinity = req.pool_affinity;
    spec.pool_affinity_given = req.pool_affinity_given;
    spec.route_tail_skip = req.route.tail_skip;
    spec.route_prior = req.route.prior;
    spec.keep_homes = true;
    spec.lend_segment = 0;
    spec.admit_uses = 2;
    spec.claims_per_row = 128;
    spec.victim_half_life = 256;
    spec.admit_margin = 2;
    spec.host_cache_keep = kv_far_host_bytes;
    for (int il = 0; il < g.n_layers; ++il) {
        const auto& el = pack_.experts[(size_t) il];
        spec.layers.push_back({el.gu_type, el.d_type, el.offset, el.blob_bytes, 0.f, 0.f, 0.f, false});
    }

    tier_ = std::make_unique<core::ExpertTier>(std::move(spec));
    core::ExpertTier::Reserve res;
    const uint64_t vision_room = cuda_enc_ ? (uint64_t) cuda_enc_->arena_bytes(2560) + 512ull * kMiB : 0;
    res.copies = decode_reserve;
    res.homes = decode_reserve + std::max<uint64_t>(1024ull * kMiB, vision_room);
    res.beside_homes = decode_reserve;
    res.modules = 128ull * kMiB;
    if (!tier_->open(res, tier_rows_, reads, err)) return fail(err);
    return {model::Status::Ok, {}};
}

model::Result Qwen35MoeModel::attach(const model::LoadRequest& req,
                                     std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const core::OnDevice dev_guard(device_);
    std::string err;

    auto q8_bytes_of = [](const Q8Mat& m) -> uint64_t {
        return (uint64_t) m.rows * (uint64_t) (m.cols / 32) * 34ull;
    };
    uint64_t max_q8_bytes = q8_bytes_of(head_);
    uint64_t max_layer_bytes = 0;
    auto track_layer = [&](const LayerWeights& lw) {
        if (lw.recurrent) {
            max_layer_bytes = std::max({max_layer_bytes, q8_bytes_of(lw.qkv), q8_bytes_of(lw.gate_z), q8_bytes_of(lw.ssm_out)});
        } else {
            max_layer_bytes = std::max({max_layer_bytes, q8_bytes_of(lw.q), q8_bytes_of(lw.k), q8_bytes_of(lw.v), q8_bytes_of(lw.o)});
        }
        max_layer_bytes = std::max({max_layer_bytes, q8_bytes_of(lw.shexp_gate), q8_bytes_of(lw.shexp_up), q8_bytes_of(lw.shexp_down)});
    };
    for (const auto& lw : layers_) track_layer(lw);
    if (mtp_.present) {
        max_layer_bytes = std::max(max_layer_bytes, q8_bytes_of(mtp_.eh_proj));
        track_layer(mtp_.layer);
    }
    max_q8_bytes = std::max(max_q8_bytes, max_layer_bytes);

    void* tmp_dev = nullptr;
    uint64_t tmp_bytes = 0;
    if (max_q8_bytes > 0 && cudaMalloc(&tmp_dev, max_q8_bytes) == cudaSuccess) {
        tmp_bytes = max_q8_bytes;
    } else {
        cudaGetLastError();
        if (max_layer_bytes > 0 && cudaMalloc(&tmp_dev, max_layer_bytes) == cudaSuccess) {
            tmp_bytes = max_layer_bytes;
        } else {
            cudaGetLastError();
        }
    }

    auto prep_q8 = [&](Q8Mat& m) -> bool {
        const uint64_t bytes = q8_bytes_of(m);
        if (tmp_dev && bytes <= tmp_bytes) {
            if (cudaMemcpyAsync(tmp_dev, m.codes, bytes, cudaMemcpyDeviceToDevice, nullptr) != cudaSuccess) return false;
            kernels::wgemm::q8_planes(tmp_dev, (int) m.rows, (int) m.cols, const_cast<int8_t*>(m.codes), nullptr);
        } else {
            if (cudaDeviceSynchronize() != cudaSuccess) return false;
            std::vector<uint8_t> raw_h(bytes);
            std::vector<uint8_t> planes_h(bytes);
            if (cudaMemcpy(raw_h.data(), m.codes, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            const int64_t nb = m.cols / 32;
            const uint64_t code_bytes = (uint64_t) m.rows * (uint64_t) m.cols;
            int8_t* dst_codes = reinterpret_cast<int8_t*>(planes_h.data());
            uint16_t* dst_scales = reinterpret_cast<uint16_t*>(planes_h.data() + code_bytes);
            for (int64_t r = 0; r < m.rows; ++r) {
                for (int64_t b = 0; b < nb; ++b) {
                    const uint8_t* src = raw_h.data() + ((size_t) r * (size_t) nb + (size_t) b) * 34ull;
                    std::memcpy(dst_scales + (size_t) r * (size_t) nb + (size_t) b, src, 2);
                    std::memcpy(dst_codes + (size_t) r * (size_t) m.cols + (size_t) b * 32ull, src + 2, 32);
                }
            }
            if (cudaMemcpy(const_cast<int8_t*>(m.codes), planes_h.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        }
        prefill::q8::transpose_scales(m.scales, m.rows, m.cols, const_cast<uint16_t*>(m.scales_t), nullptr);
        return true;
    };

    bool prep_ok = prep_q8(head_);
    for (auto& lw : layers_) {
        if (!prep_ok) break;
        if (lw.recurrent) {
            prep_ok = prep_q8(lw.qkv) && prep_q8(lw.gate_z) && prep_q8(lw.ssm_out);
        } else {
            prep_ok = prep_q8(lw.q) && prep_q8(lw.k) && prep_q8(lw.v) && prep_q8(lw.o);
        }
        if (prep_ok) prep_ok = prep_q8(lw.shexp_gate) && prep_q8(lw.shexp_up) && prep_q8(lw.shexp_down);
    }
    if (prep_ok && mtp_.present) {
        prep_ok = prep_q8(mtp_.eh_proj) && prep_q8(mtp_.layer.q) && prep_q8(mtp_.layer.k) &&
                  prep_q8(mtp_.layer.v) && prep_q8(mtp_.layer.o) && prep_q8(mtp_.layer.shexp_gate) &&
                  prep_q8(mtp_.layer.shexp_up) && prep_q8(mtp_.layer.shexp_down);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) prep_ok = false;
    if (tmp_dev) cudaFree(tmp_dev);
    if (!prep_ok) {
        return {model::Status::Error, "qwen35moe: CUDA error converting Q8 planes during attach"};
    }

    if (!tier_->attach(err)) return {model::Status::Error, err};
    experts_ = TierExperts::make(*this, *tier_, tier_rows_, err);
    if (!experts_) return {model::Status::Error, err};
    for (int il = 0; il < pack_.g.n_layers; ++il) {
        prefill::mmq::load(layers_[(size_t) il].gu_type, 2 * pack_.g.n_ff_exp);
        prefill::mmq::load(layers_[(size_t) il].d_type, pack_.g.n_embd);
    }
    const int n_sess = std::max(1, req.sessions);
    for (int s = 0; s < n_sess; ++s) {
        auto sess = std::make_unique<Qwen35MoeSession>(*this, s);
        if (!sess->init(err)) return {model::Status::Error, err};
        sessions.push_back(std::move(sess));
    }
    return {model::Status::Ok, {}};
}

}  // namespace basalt::models::qwen35moe
