// src/models/bailingmoe3/model.cpp - bailingmoe3 (Ling-3.2-Air) model loading and ExpertTier setup.
#include "models/bailingmoe3/model.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/bailingmoe3/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::models::bailingmoe3 {
namespace {

float fp16_to_f32_host(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            uint32_t mant = m;
            int shift = 113;
            while ((mant & 0x400u) == 0) { mant <<= 1; --shift; }
            bits = s | ((uint32_t) shift << 23) | ((mant & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint64_t row_bytes_of(int type, int cols) {
    if (type == 0) return (uint64_t) cols * 4;
    if (type == 1) return (uint64_t) cols * 2;
    if (type == 30) return (uint64_t) cols * 2;
    if (type == 8) return (uint64_t) (cols / 32) * 34;
    return 0;
}

}  // namespace

BailingMoe3Model::BailingMoe3Model() = default;

BailingMoe3Model::~BailingMoe3Model() {
    if (shared_tier_.h_x) cudaFreeHost(shared_tier_.h_x);
    if (shared_tier_.h_rows) cudaFreeHost(shared_tier_.h_rows);
    if (fd_ >= 0) platform::close_fd(fd_);
    cudaSetDevice(device_);
    for (auto& [_, t] : dev_)
        if (t.ptr) cudaFree(t.ptr);
    for (auto& [_, t] : mtp_dev_)
        if (t.ptr) cudaFree(t.ptr);
}

const DevTensor* BailingMoe3Model::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

const DevTensor* BailingMoe3Model::mtp_tensor(const char* suffix) const {
    if (!mtp_enabled_ || pack_.mtp.layer < 0) return nullptr;
    auto it = mtp_dev_.find("blk." + std::to_string(pack_.mtp.layer) + "." + suffix);
    return it == mtp_dev_.end() ? nullptr : &it->second;
}

bool BailingMoe3Model::embedding_row(int32_t token, float* out) const {
    if (!embd_ || token < 0 || token >= pack_.geo.n_vocab) return false;
    const int E = pack_.geo.n_embd;
    const uint8_t* src = embd_ + (size_t) token * embd_row_bytes_;
    if (embd_type_ == 8) {   // Q8_0: 34 bytes per 32 values (fp16 d + 32 int8 qs)
        const int nb = E / 32;
        for (int b = 0; b < nb; ++b) {
            uint16_t dh = 0;
            std::memcpy(&dh, src + b * 34, 2);
            const float d = fp16_to_f32_host(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(src + b * 34 + 2);
            for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * (float) qs[i];
        }
        return true;
    }
    if (embd_type_ == 30) {   // BF16
        for (int i = 0; i < E; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, src + i * 2, 2);
            uint32_t u = (uint32_t) b << 16;
            std::memcpy(out + i, &u, 4);
        }
        return true;
    }
    if (embd_type_ == 1) {   // F16
        for (int i = 0; i < E; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, src + i * 2, 2);
            out[i] = fp16_to_f32_host(h);
        }
        return true;
    }
    if (embd_type_ == 0) {   // F32
        std::memcpy(out, src, (size_t) E * 4);
        return true;
    }
    return false;
}

core::ExpertTierSpec BailingMoe3Model::tier_spec() const {
    const Geometry& g = pack_.geo;
    core::ExpertTierSpec s;
    s.area = "basalt bailingmoe3";
    s.name = "Ling-3.2-Air";
    s.n_layers = g.n_layers - g.n_dense;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_embd;
    s.n_ff = g.n_ff_exp;
    for (int l = g.n_dense; l < g.n_layers; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        const float clamp = (l < (int) g.swiglu_clamp_exp.size()) ? g.swiglu_clamp_exp[(size_t) l] : 0.f;
        s.layers.push_back({e.gu_type, e.d_type, e.offset, e.blob_bytes, clamp, 0.f, 0.f, false, e.up_type});
    }
    s.path = path_;
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.gpus = flags_.gpus;
    s.diag_tier_ram = flags_.diag_tier_ram;
    s.diag_tier_vram = flags_.diag_tier_vram;
    s.diag_tier_frozen = flags_.diag_tier_frozen;
    s.vram_reserve_mib = flags_.vram_reserve_mib;
    s.expert_cache = flags_.expert_cache;
    s.resident_budget = flags_.resident_budget;
    s.pool_workers = flags_.pool_workers;
    s.pool_affinity = flags_.pool_affinity;
    s.pool_affinity_given = flags_.pool_affinity_given;
    s.expert_profile = flags_.expert_profile;
    s.route_tail_skip = flags_.route.tail_skip;
    s.route_prior = flags_.route.prior;
    s.lend_segment = 64ull << 20;
    return s;
}

model::Result BailingMoe3Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                     std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "bailingmoe3: missing model path"};
    flags_ = req;
    path_ = req.paths.front();
    std::string err;
    if (!open_pack(path_, pack_, err)) return {model::Status::Error, err};
    fd_ = platform::open_fd_utf8(path_);
    if (fd_ < 0) return {model::Status::Error, "bailingmoe3: cannot open " + path_};

    const Geometry& g = pack_.geo;
    for (int l = g.n_dense; l < g.n_layers; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        if (!basalt::kernels::native_expert_supported(e.gu_type, e.d_type, g.n_embd, g.n_ff_exp, e.up_type)) {
            return {model::Status::Error, "bailingmoe3: unsupported expert type at layer " + std::to_string(l)};
        }
    }

    cudaGetDevice(&device_);
    fp8_ = req.kv.empty() || req.kv == "fp8";
    ctx_ = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (g.context_length > 0 && ctx_ > g.context_length) ctx_ = g.context_length;
    spec_ = (req.spec >= 2) ? std::min(req.spec, 8) : 1;
    if (!zha_cfg_.load_from_env(g, err)) return {model::Status::Error, err};

    desc_.arch = "bailingmoe3";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    desc_.n_vocab = g.n_vocab;

    // Map token_embd.weight on host RAM to save ~425 MiB VRAM.
    const TensorRef* emb_ref = pack_.find("token_embd.weight");
    if (!emb_ref) return {model::Status::Error, "bailingmoe3: missing token_embd.weight"};
    embd_type_ = emb_ref->type;
    embd_row_bytes_ = row_bytes_of(embd_type_, g.n_embd);
    if (embd_row_bytes_ == 0) return {model::Status::Error, "bailingmoe3: unsupported token_embd.weight type"};
    std::optional<platform::MappedFile> mf = platform::MappedFile::open_ro(path_, &err);
    if (!mf) return {model::Status::Error, "bailingmoe3: " + err};
    embd_map_ = std::move(*mf);
    if (emb_ref->offset + emb_ref->bytes > embd_map_.size())
        return {model::Status::Error, "bailingmoe3: token_embd.weight past EOF"};
    embd_ = embd_map_.data() + emb_ref->offset;

    // Allocate & queue all non-expert GPU tensors on device 0.
    cudaSetDevice(device_);
    const int file_idx = reads.file_fd(fd_);
    uint64_t gpu_bytes = 0;
    for (const auto& [name, tr] : pack_.tensors) {
        if (name == "token_embd.weight") continue;
        void* p = nullptr;
        const size_t alloc_b = std::max<size_t>((size_t) tr.bytes, 16);
        if (cudaMalloc(&p, alloc_b) != cudaSuccess)
            return {model::Status::Error, "bailingmoe3: OOM allocating " + name};
        dev_[name] = DevTensor{p, tr.type, tr.bytes, tr.shape};
        core::LoadItem item;
        item.file = file_idx;
        item.off = tr.offset;
        item.bytes = tr.bytes;
        item.dev = p;
        item.device = device_;
        reads.add(item);
        gpu_bytes += tr.bytes;
    }

    // Optional native 1-layer MTP drafter: dense weights on GPU 0, 512 routed experts in host RAM.
    if (req.draft && spec_ >= 2 && pack_.mtp.present) {
        for (const auto& [name, tr] : pack_.mtp.tensors) {
            void* p = nullptr;
            const size_t alloc_b = std::max<size_t>((size_t) tr.bytes, 16);
            if (cudaMalloc(&p, alloc_b) != cudaSuccess)
                return {model::Status::Error, "bailingmoe3: OOM allocating MTP " + name};
            mtp_dev_[name] = DevTensor{p, tr.type, tr.bytes, tr.shape};
            core::LoadItem item;
            item.file = file_idx;
            item.off = tr.offset;
            item.bytes = tr.bytes;
            item.dev = p;
            item.device = device_;
            reads.add(item);
            gpu_bytes += tr.bytes;
        }
        const uint64_t exp_bytes = pack_.mtp.experts.blob_bytes * (uint64_t) g.n_expert;
        mtp_experts_ram_.resize((size_t) exp_bytes);
        constexpr uint64_t kChunk = 64ull << 20;
        uint64_t done = 0;
        while (done < exp_bytes) {
            const uint64_t take = std::min(kChunk, exp_bytes - done);
            core::LoadItem item;
            item.file = file_idx;
            item.off = pack_.mtp.experts.offset + done;
            item.bytes = take;
            item.host = mtp_experts_ram_.data() + done;
            reads.add(item);
            done += take;
        }
        mtp_gpu_lay_ = kernels::native_expert_layout(pack_.mtp.experts.gu_type, pack_.mtp.experts.d_type,
                                                     g.n_embd, g.n_ff_exp, 0.0f);
        mtp_enabled_ = true;
        basalt::log::info("basalt bailingmoe3",
                          "MTP drafter (layer %d): %.1f MiB VRAM dense + %.2f GiB RAM experts (%d GPU cache slots)",
                          pack_.mtp.layer, (double) 33969152 / (double) (1ull << 20),
                          (double) exp_bytes / (double) (1ull << 30), draft_experts());
    }

    // Create session up front so its KDA states + MLA KV caches are allocated before ExpertTier sizes VRAM!
    SessionReserve sr;
    auto sess = make_session(*this, sr, err);
    if (!sess) return {model::Status::Error, err};
    sessions.push_back(std::move(sess));

    // Host pinned buffers for CPU ExpertTier.
    const size_t max_rows = 512;
    if (cudaHostAlloc((void**) &shared_tier_.h_x, max_rows * (size_t) g.n_embd * sizeof(float),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &shared_tier_.h_rows, max_rows * (size_t) g.n_used * (size_t) g.n_embd * sizeof(float),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        return {model::Status::Error, "bailingmoe3: cannot allocate pinned host buffers for ExpertTier"};
    }

    core::ExpertTierSpec ts = tier_spec();
    auto tier = std::make_shared<core::ExpertTier>(ts);
    core::ExpertTier::Reserve res;
    res.copies = kCardSpare + sr.growth_bytes;
    res.beside_homes = kCardSpare + sr.growth_bytes;
    res.homes = res.beside_homes + sr.prompt_bytes + (32ull << 20);
    if (!tier->open(res, shared_tier_.h_rows, reads, err)) return {model::Status::Error, err};
    shared_tier_.tier = std::move(tier);

    basalt::log::info("basalt bailingmoe3",
                      "Ling-3.2-Air: %d layers (%d KDA, %d MLA), %d MoE layers x %d experts (top-%d), dense GPU %.2f GiB, kv=%s ctx=%lld, prompt_loan=%.1f MiB",
                      g.n_layers, g.num_kda_layers(), g.num_mla_layers(), ts.n_layers, g.n_expert, g.n_used,
                      (double) gpu_bytes / (double) (1ull << 30), fp8_ ? "fp8" : "fp16", (long long) ctx_,
                      (double) sr.prompt_bytes / (double) (1ull << 20));
    return {};
}

model::Result BailingMoe3Model::attach(const model::LoadRequest& req,
                                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    (void) req;
    std::string err;
    if (shared_tier_.tier && !shared_tier_.tier->attach(err)) return {model::Status::Error, err};
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;
    return {};
}

}  // namespace basalt::models::bailingmoe3
