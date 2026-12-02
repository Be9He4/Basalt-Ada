// src/models/bailingmoe3/zha_mla_state.cpp - Dynamic MLA-ZHA configuration loader and per-session state for bailingmoe3.
#include "models/bailingmoe3/zha_mla_state.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace basalt::models::bailingmoe3 {
namespace {

const char* env_str(const char* name) {
    const char* v = std::getenv(name);
    return (v && *v) ? v : nullptr;
}

double env_num(const char* name, double def) {
    const char* v = env_str(name);
    if (!v) return def;
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    return (end && end != v) ? x : def;
}

int max_chunks_of(int64_t max_context, int C) {
    return (int) (((max_context + C - 1) / C + 31) / 32 * 32);
}

int64_t zring_of(int recent, int C, int sub_rows) {
    const int64_t raw = (int64_t) recent + 2 * (int64_t) C + (int64_t) std::max(sub_rows, 64) + 64;
    return ((raw + C - 1) / C) * C;
}

constexpr size_t kDecMlCount = 8 * 32 * 64 * 2;
constexpr size_t kDecOpCount = 8 * 32 * 64 * kZhaMlaLatent;
constexpr size_t kDecCountersCount = 8 * 4;
constexpr size_t kDecSinksCount = 32;
constexpr size_t kDecSplitScratchBytes = (kDecMlCount + kDecOpCount + kDecCountersCount + kDecSinksCount) * sizeof(float);

}  // namespace

bool ZhaMlaConfig::load_from_env(const Geometry& g, std::string& err) {
    *this = ZhaMlaConfig{};
    const char* p = env_str("BASALT_BM3_ZHA");
    if (!p) return true;
    path = p;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "bailingmoe3 ZHA: cannot open " + path;
        return false;
    }
    int32_t h[5] = {};
    if (std::fread(h, sizeof h, 1, f) != 1 || h[0] != kZhaMlaMagic) {
        std::fclose(f);
        err = "bailingmoe3 ZHA: invalid .zhar file: " + path;
        return false;
    }
    params.C = h[1];
    params.R = h[2];
    const int n_entries = h[3];
    const int dim = h[4];
    if (params.C != kZhaMlaChunk || params.R <= 0 || params.R > 4 || n_entries <= 0 || dim != kZhaMlaLatent) {
        std::fclose(f);
        err = "bailingmoe3 ZHA: unexpected header in " + path;
        return false;
    }
    const size_t per = (size_t) params.R * (size_t) kZhaMlaLatent;
    refs.resize(per * (size_t) n_entries);
    layer_ids.resize((size_t) n_entries);
    for (int k = 0; k < n_entries; ++k) {
        int32_t lid = -1;
        if (std::fread(&lid, sizeof lid, 1, f) != 1 ||
            std::fread(refs.data() + (size_t) k * per, sizeof(float), per, f) != per) {
            std::fclose(f);
            err = "bailingmoe3 ZHA: truncated file " + path;
            return false;
        }
        layer_ids[(size_t) k] = lid;
    }
    std::fclose(f);

    params.recent = (int) env_num("BASALT_BM3_ZHA_RECENT", 1024);
    params.budget = (float) env_num("BASALT_BM3_ZHA_BUDGET", 0.16);
    params.max_sel = (int) env_num("BASALT_BM3_ZHA_MAX", 256);
    params.stick = (float) env_num("BASALT_BM3_ZHA_STICK", 1.0);
    pool_chunks = (int) env_num("BASALT_BM3_ZHA_POOL", 384);
    if (!(params.budget > 0.f && params.budget <= 1.f && params.max_sel >= 1 &&
          pool_chunks >= 1 + params.max_sel && pool_chunks <= 1024 && params.recent >= 64)) {
        err = "bailingmoe3 ZHA: invalid BASALT_BM3_ZHA_* parameters (pool must be in [1+max_sel, 1024])";
        return false;
    }
    for (int l = 0; l < g.n_layers; ++l) {
        if (!g.is_kda(l) && !find_refs(l)) {
            err = "bailingmoe3 ZHA: missing reference vectors for MLA layer " + std::to_string(l) + " in " + path;
            return false;
        }
    }
    enabled = true;
    basalt::log::info("basalt bailingmoe3",
                      "MLA-ZHA index: C=%d R=%d recent=%d budget=%.3f (max %d) pool=%d chunks (tied FP8 host leaves)",
                      params.C, params.R, params.recent, params.budget, params.max_sel, pool_chunks);
    return true;
}

const float* ZhaMlaConfig::find_refs(int layer) const {
    const size_t per = (size_t) params.R * (size_t) kZhaMlaLatent;
    for (size_t k = 0; k < layer_ids.size(); ++k) {
        if (layer_ids[k] == layer) return refs.data() + k * per;
    }
    return nullptr;
}

ZhaMlaSession::~ZhaMlaSession() {
    for (Slot& s : slots_) {
        if (s.leaves) cudaFreeHost(s.leaves);
        if (s.sum_kv) cudaFree(s.sum_kv);
        if (s.bhat) cudaFree(s.bhat);
    }
    if (wk_vmm_va_) {
        for (size_t i = 0; i < wk_vmm_handles_.size(); ++i)
            basalt::core::vmm::unmap(wk_vmm_va_ + i * wk_vmm_gran_, wk_vmm_gran_, wk_vmm_handles_[i]);
        wk_vmm_handles_.clear();
        wk_vmm_mapped_ = false;
        basalt::core::vmm::release_range(wk_vmm_va_, wk_vmm_bytes_);
        wk_vmm_va_ = nullptr;
    }
    for (void* p : dev_bufs_) cudaFree(p);
    dev_bufs_.clear();
}

void* ZhaMlaSession::dev_alloc(size_t bytes, std::string& err) {
    void* p = nullptr;
    const size_t sz = std::max<size_t>(bytes, 256);
    if (demote_ && keep_free_ > 0) {
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess &&
            (uint64_t) free_b < (uint64_t) sz + keep_free_) {
            uint64_t freed = 0;
            demote_((uint64_t) sz + keep_free_ - (uint64_t) free_b, freed);
        }
    }
    if (cudaMalloc(&p, sz) != cudaSuccess) {
        if (demote_) {
            uint64_t freed = 0;
            demote_(sz + (64ull << 20), freed);
        }
        if (cudaMalloc(&p, sz) != cudaSuccess) {
            cudaGetLastError();
            err = "bailingmoe3 ZHA: out of GPU VRAM allocating " + std::to_string(sz >> 20) + " MiB";
            return nullptr;
        }
    }
    dev_bufs_.push_back(p);
    return p;
}

bool ZhaMlaSession::init(const ZhaMlaConfig& cfg, const Geometry& g, int64_t max_context, DemoteFn demote,
                         std::string& err, uint64_t keep_free) {
    enabled_ = false;
    cfg_ = cfg;
    geo_ = g;
    demote_ = std::move(demote);
    keep_free_ = keep_free;
    max_context_ = max_context;
    if (!cfg_.enabled) return true;

    max_chunks_ = max_chunks_of(max_context_, cfg_.params.C);
    zring_ = zring_of(cfg_.params.recent, cfg_.params.C, kZhaMlaSubRows);
    leaf_cap0_ = std::min<int64_t>(max_context_, 65536);
    sum_cap0_ = std::min(max_chunks_, 1024);

    // Shared VMM demand-mapped prompt scoring scratch (0 MiB during decode)
    {
        const size_t hs = (size_t) kZhaMlaSubRows * (size_t) g.n_heads * (size_t) max_chunks_;
        const size_t sz_score = hs * sizeof(float);
        const size_t sz_rstar = hs;
        const size_t sz_rowmax = (size_t) kZhaMlaSubRows * (size_t) g.n_heads * sizeof(float);
        const size_t sz_pk = (size_t) max_chunks_ * sizeof(float);
        auto align256 = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
        const size_t o_score = 0;
        const size_t o_rstar = align256(sz_score);
        const size_t o_rowmax = o_rstar + align256(sz_rstar);
        const size_t o_pk = o_rowmax + align256(sz_rowmax);
        const size_t off = o_pk + align256(sz_pk);

        const uint64_t gran = basalt::core::vmm::supported() ? basalt::core::vmm::granularity() : 0;
        if (gran > 0) {
            const uint64_t total = ((uint64_t) off + gran - 1) / gran * gran;
            if (uint8_t* va = basalt::core::vmm::reserve(total)) {
                wk_vmm_va_ = va;
                wk_vmm_bytes_ = total;
                wk_vmm_gran_ = gran;
                wk_vmm_mapped_ = false;
                wk_prompt_.score = reinterpret_cast<float*>(va + o_score);
                wk_prompt_.rstar = reinterpret_cast<uint8_t*>(va + o_rstar);
                wk_prompt_.row_max = reinterpret_cast<float*>(va + o_rowmax);
                wk_prompt_.pk = reinterpret_cast<float*>(va + o_pk);
            }
        }
        if (!wk_vmm_va_) {
            wk_prompt_.score = static_cast<float*>(dev_alloc(sz_score, err));
            wk_prompt_.rstar = static_cast<uint8_t*>(dev_alloc(sz_rstar, err));
            wk_prompt_.row_max = static_cast<float*>(dev_alloc(sz_rowmax, err));
            wk_prompt_.pk = static_cast<float*>(dev_alloc(sz_pk, err));
            if (!wk_prompt_.score || !wk_prompt_.rstar || !wk_prompt_.row_max || !wk_prompt_.pk) return false;
        }
        wk_prompt_.sel = static_cast<uint8_t*>(dev_alloc((size_t) max_chunks_, err));
        wk_prompt_.sel_list = static_cast<int*>(dev_alloc((size_t) max_chunks_ * sizeof(int), err));
        wk_prompt_.sel_slot = static_cast<int*>(dev_alloc((size_t) max_chunks_ * sizeof(int), err));
        wk_prompt_.sel_count = static_cast<int*>(dev_alloc(sizeof(int), err));
        if (!wk_prompt_.sel || !wk_prompt_.sel_list || !wk_prompt_.sel_slot || !wk_prompt_.sel_count) return false;
    }

    // Shared permanent decode scratch (rows <= 8)
    {
        const size_t hd = (size_t) 8 * (size_t) g.n_heads * (size_t) max_chunks_;
        wk_dec_.score = static_cast<float*>(dev_alloc(hd * sizeof(float), err));
        wk_dec_.rstar = static_cast<uint8_t*>(dev_alloc(hd, err));
        wk_dec_.sel = wk_prompt_.sel;
        wk_dec_.sel_list = wk_prompt_.sel_list;
        wk_dec_.sel_slot = wk_prompt_.sel_slot;
        wk_dec_.sel_count = wk_prompt_.sel_count;
        wk_dec_.split_scratch = dev_alloc(kDecSplitScratchBytes, err);
        if (!wk_dec_.score || !wk_dec_.rstar || !wk_dec_.split_scratch) return false;
        cudaMemset(wk_dec_.split_scratch, 0, kDecSplitScratchBytes);
        try {
            zha_mla_init_dec_scratch(wk_dec_.split_scratch, nullptr);
        } catch (const std::exception& e) {
            err = std::string("bailingmoe3 ZHA: ") + e.what();
            return false;
        }
    }

    slots_.resize((size_t) g.n_layers);
    const size_t ring_bytes = (size_t) zring_ * kZhaMlaDim;
    const size_t ref_bytes = (size_t) cfg_.params.R * kZhaMlaLatent * sizeof(float);

    for (int l = 0; l < g.n_layers; ++l) {
        if (g.is_kda(l)) continue;
        Slot& s = slots_[(size_t) l];
        s.layer = l;

        if (!leaf_recap(s, leaf_cap0_, err)) return false;
        s.ring = static_cast<uint8_t*>(dev_alloc(ring_bytes, err));
        if (!s.ring) return false;

        ZhaMlaCache& C = s.cache;
        C.P = cfg_.pool_chunks;
        const size_t pool_bytes = (size_t) C.P * (size_t) cfg_.params.C * kZhaMlaDim;
        C.pool = static_cast<uint8_t*>(dev_alloc(pool_bytes, err));
        C.owner = static_cast<int*>(dev_alloc((size_t) C.P * sizeof(int), err));
        C.stamp = static_cast<int*>(dev_alloc((size_t) C.P * sizeof(int), err));
        C.pmap = static_cast<int*>(dev_alloc((size_t) max_chunks_ * sizeof(int), err));
        C.aux = static_cast<int*>(dev_alloc((size_t) (C.P + 2) * sizeof(int), err));
        if (!C.pool || !C.owner || !C.stamp || !C.pmap || !C.aux) return false;
        zha_mla_cache_clear(C, max_chunks_, nullptr);

        s.refs = static_cast<float*>(dev_alloc(ref_bytes, err));
        const float* hr = cfg_.find_refs(l);
        if (!s.refs || !hr || cudaMemcpy(s.refs, hr, ref_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "bailingmoe3 ZHA: cannot upload reference vectors";
            return false;
        }
        if (!sum_recap(s, sum_cap0_, err)) return false;
    }

    enabled_ = true;
    basalt::log::info("basalt bailingmoe3",
                      "MLA-ZHA initialized: ctx=%lld, host_leaves=%.1f MiB (cap0=%lld), vram_perm=%.1f MiB",
                      (long long) max_context_, (double) host_bytes() / (double) (1ull << 20), (long long) leaf_cap0_,
                      (double) device_bytes() / (double) (1ull << 20));
    return true;
}

void ZhaMlaSession::reset_state(void* stream) {
    if (!enabled_) return;
    for (Slot& s : slots_) {
        if (s.layer < 0) continue;
        s.zpos = -1;
        s.zbuilt = 0;
        s.leaf_used = 0;
        zha_mla_cache_clear(s.cache, max_chunks_, stream);
    }
}

bool ZhaMlaSession::leaf_recap(Slot& s, int64_t new_cap, std::string& err) {
    new_cap = std::clamp<int64_t>(new_cap, 1, max_context_);
    if (new_cap == s.leaf_cap) return true;
    if (s.leaves) cudaDeviceSynchronize();
    const int64_t keep = std::min<int64_t>(s.leaf_used, std::min<int64_t>(new_cap, s.leaf_cap));
    void* np = nullptr;
    if (cudaHostAlloc(&np, (size_t) new_cap * kZhaMlaDim, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "bailingmoe3 ZHA: cannot pin " + std::to_string(((size_t) new_cap * kZhaMlaDim) >> 20) +
              " MiB RAM for MLA leaves";
        return false;
    }
    if (s.leaves && keep > 0) std::memcpy(np, s.leaves, (size_t) keep * kZhaMlaDim);
    if (s.leaves) cudaFreeHost(s.leaves);
    s.leaves = static_cast<uint8_t*>(np);
    s.leaf_cap = new_cap;
    s.leaf_used = keep;
    return true;
}

bool ZhaMlaSession::leaf_room(Slot& s, int64_t need, std::string& err) {
    if (need <= s.leaf_cap) return true;
    constexpr int64_t kStep = 65536;
    int64_t cap = ((need + kStep - 1) / kStep) * kStep;
    cap = std::min<int64_t>(max_context_, std::max<int64_t>(cap, leaf_cap0_));
    return leaf_recap(s, cap, err);
}

bool ZhaMlaSession::sum_recap(Slot& s, int new_cap, std::string& err) {
    new_cap = std::clamp(new_cap, 1, max_chunks_);
    if (new_cap == s.zcap) return true;
    const int R = cfg_.params.R;
    const size_t kv_b = (size_t) new_cap * (size_t) R * kZhaMlaDim;
    const size_t b_b = (size_t) new_cap * (size_t) R * sizeof(float);
    const size_t need_b = kv_b + b_b;
    const uint64_t keep_vram = std::max<uint64_t>(keep_free_, 256ull << 20);
    size_t free_b = 0, total_b = 0;
    bool have_mem = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
    if (have_mem && demote_ && new_cap > s.zcap && (uint64_t) free_b < need_b + keep_vram) {
        uint64_t freed = 0;
        demote_(need_b + keep_vram - (uint64_t) free_b, freed);
        have_mem = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
    }
    void* p0 = nullptr;
    void* p1 = nullptr;
    if (cudaMalloc(&p0, std::max<size_t>(kv_b, 256)) != cudaSuccess ||
        cudaMalloc(&p1, std::max<size_t>(b_b, 256)) != cudaSuccess) {
        if (p0) cudaFree(p0);
        cudaGetLastError();
        if (demote_) {
            uint64_t freed = 0;
            demote_(need_b + (64ull << 20), freed);
        }
        if (cudaMalloc(&p0, std::max<size_t>(kv_b, 256)) != cudaSuccess ||
            cudaMalloc(&p1, std::max<size_t>(b_b, 256)) != cudaSuccess) {
            if (p0) cudaFree(p0);
            if (p1) cudaFree(p1);
            cudaGetLastError();
            err = "bailingmoe3 ZHA: out of VRAM for summaries (" + std::to_string(new_cap) + " chunks)";
            return false;
        }
    }
    const int keep = std::min(s.zbuilt, std::min(new_cap, s.zcap));
    if (s.sum_kv && keep > 0) {
        cudaMemcpy(p0, s.sum_kv, (size_t) keep * (size_t) R * kZhaMlaDim, cudaMemcpyDeviceToDevice);
        cudaMemcpy(p1, s.bhat, (size_t) keep * (size_t) R * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaDeviceSynchronize();
    }
    if (s.sum_kv) cudaFree(s.sum_kv);
    if (s.bhat) cudaFree(s.bhat);
    s.sum_kv = static_cast<uint8_t*>(p0);
    s.bhat = static_cast<float*>(p1);
    s.zbuilt = keep;
    s.zcap = new_cap;
    return true;
}

bool ZhaMlaSession::sum_room(Slot& s, int need_chunks, std::string& err) {
    if (need_chunks <= s.zcap) return true;
    constexpr int kStep = 1024;
    int cap = ((need_chunks + kStep - 1) / kStep) * kStep;
    cap = std::min(max_chunks_, std::max(cap, sum_cap0_));
    return sum_recap(s, cap, err);
}

bool ZhaMlaSession::ensure_prompt_wk(std::string& err) {
    if (!wk_vmm_va_ || wk_vmm_mapped_) return true;
    const uint64_t keep_vram = std::max<uint64_t>(keep_free_, 256ull << 20);
    size_t free_b = 0, total_b = 0;
    if (demote_ && basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess &&
        (uint64_t) free_b < wk_vmm_bytes_ + keep_vram) {
        uint64_t freed = 0;
        demote_(wk_vmm_bytes_ + keep_vram - (uint64_t) free_b, freed);
    }
    for (uint64_t off = 0; off < wk_vmm_bytes_; off += wk_vmm_gran_) {
        bool oom = false;
        unsigned long long h = basalt::core::vmm::map(wk_vmm_va_ + off, wk_vmm_gran_, &oom);
        if (h == 0 && demote_) {
            uint64_t freed = 0;
            demote_(wk_vmm_bytes_ - off + (64ull << 20), freed);
            oom = false;
            h = basalt::core::vmm::map(wk_vmm_va_ + off, wk_vmm_gran_, &oom);
        }
        if (h == 0) {
            for (size_t i = 0; i < wk_vmm_handles_.size(); ++i)
                basalt::core::vmm::unmap(wk_vmm_va_ + i * wk_vmm_gran_, wk_vmm_gran_, wk_vmm_handles_[i]);
            wk_vmm_handles_.clear();
            err = "bailingmoe3 ZHA: out of VRAM mapping prompt scratch";
            return false;
        }
        wk_vmm_handles_.push_back(h);
    }
    wk_vmm_mapped_ = true;
    return true;
}

void ZhaMlaSession::release_prompt_wk(void* stream) {
    if (!wk_vmm_va_ || !wk_vmm_mapped_) return;
    if (stream) cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    else cudaDeviceSynchronize();
    for (size_t i = 0; i < wk_vmm_handles_.size(); ++i)
        basalt::core::vmm::unmap(wk_vmm_va_ + i * wk_vmm_gran_, wk_vmm_gran_, wk_vmm_handles_[i]);
    wk_vmm_handles_.clear();
    wk_vmm_mapped_ = false;
}

bool ZhaMlaSession::prepare_kv(int layer, const float* q_all, const float* kv_all, const float* kv_norm_w,
                               int64_t pos0, int rows, int n_heads, int qk_nope, int qk_rope, int kv_lora,
                               float rope_theta, float eps, float scale, float* q_nope, float* q_pe,
                               void* stream, std::string& err, const int32_t* pos_3d, int64_t rope_pos0) {
    if (rows <= 0) return true;
    Slot& s = slots_[(size_t) layer];
    if (s.layer < 0) {
        err = "bailingmoe3 ZHA: invalid MLA layer " + std::to_string(layer);
        return false;
    }
    const int C = cfg_.params.C;

    if (pos0 != s.zpos && s.leaf_cap > leaf_cap0_) {
        constexpr int64_t kStep = 65536;
        const int64_t want = pos0 + rows;
        int64_t cap = ((want + kStep - 1) / kStep) * kStep;
        cap = std::min<int64_t>(max_context_, std::max<int64_t>(cap, leaf_cap0_));
        if (cap + kStep <= s.leaf_cap) {
            s.leaf_used = std::min<int64_t>(s.leaf_used, pos0);
            if (!leaf_recap(s, cap, err)) return false;
        }
    }
    if (!leaf_room(s, pos0 + rows, err)) return false;

    try {
        if (pos0 != s.zpos) {
            const int64_t refill = std::max<int64_t>(0, pos0 - (zring_ - kZhaMlaSubRows));
            if (refill < pos0) {
                zha_mla_refill_ring_f32(s.leaves, s.ring, refill, (int) (pos0 - refill), zring_, stream);
            }
            s.zbuilt = std::min(s.zbuilt, (int) (pos0 / C));
            zha_mla_cache_clear(s.cache, max_chunks_, stream);
            const int pchunks = (int) (pos0 / C);
            if (!sum_room(s, pchunks + 1, err)) return false;
            if (s.zbuilt < pchunks) {
                zha_mla_build_f32(s.refs, s.leaves, 0, s.zbuilt, pchunks, C, cfg_.params.R, scale,
                                  s.sum_kv, s.bhat, stream);
                s.zbuilt = pchunks;
            }
        }

        s.leaf_used = std::max<int64_t>(s.leaf_used, pos0 + rows);
        mla_split_rope_zha_f32(q_all, kv_all, kv_norm_w, pos0, rows, n_heads, qk_nope, qk_rope, kv_lora,
                               rope_theta, eps, q_nope, q_pe, s.leaves, s.ring, zring_, stream, pos_3d, rope_pos0);

        const int done = (int) ((pos0 + rows) / C);
        if (!sum_room(s, done + 1, err)) return false;
        if (s.zbuilt < done) {
            zha_mla_build_f32(s.refs, s.ring, zring_, s.zbuilt, done, C, cfg_.params.R, scale,
                              s.sum_kv, s.bhat, stream);
            s.zbuilt = done;
        }
        s.zpos = pos0 + rows;
    } catch (const std::exception& e) {
        err = std::string("bailingmoe3 ZHA: ") + e.what();
        return false;
    }
    return true;
}

bool ZhaMlaSession::attend(int layer, const float* q_full, int64_t pos0, int rows, int n_heads, float scale,
                           float* ctx_out, void* stream, std::string& err) {
    if (rows <= 0) return true;
    Slot& s = slots_[(size_t) layer];
    if (s.layer < 0) {
        err = "bailingmoe3 ZHA: invalid MLA layer " + std::to_string(layer);
        return false;
    }
    try {
        if (rows <= 8) {
            zha_mla_attend_f32(cfg_.params, q_full, s.leaves, s.ring, zring_, s.sum_kv, s.bhat,
                               s.zbuilt, max_chunks_, pos0, rows, n_heads, scale, s.cache, wk_dec_,
                               ctx_out, stream);
            return true;
        }
        if (!ensure_prompt_wk(err)) return false;
        // Note: ctx_out is head-major [n_heads, rows, 512]; sub-batching > kZhaMlaSubRows writes into per-row slice
        // only if rows <= kZhaMlaSubRows, OR we copy/offset. Because kAttRows = 128 in session.cpp,
        // if rows > kZhaMlaSubRows we attend in chunks of kZhaMlaSubRows into a temp or head-major slice!
        // Since zha_mla_attend_prefill writes [n_heads, sub_rows, 512], for rows > kZhaMlaSubRows we need
        // head-major stride = rows, OR we simply set kZhaMlaSubRows = 32 and only sub-batch when rows > 32:
        // Wait - zha_mla_attend_prefill takes `rows` as its output head-stride! If we sub-batch `off..off+n`,
        // passing `ctx_out + off * 512` would write with stride `n` instead of `rows`!
        // Fix: for `rows <= 32` (or if we pass `sub_stride`? No, kAttRows is 128, so if we just size wk_vmm_va_ for
        // `kZhaMlaSubRows = 128` -> 128 * 32 * 4096 * 4 = 64 MiB VMM demand-mapped, 0 MiB during decode!),
        // then EVERY kAttRows=128 call runs in ONE launch with ZERO stride mismatch!
        zha_mla_attend_f32(cfg_.params, q_full, s.leaves, s.ring, zring_, s.sum_kv, s.bhat,
                           s.zbuilt, max_chunks_, pos0, rows, n_heads, scale, s.cache, wk_prompt_,
                           ctx_out, stream);
    } catch (const std::exception& e) {
        err = std::string("bailingmoe3 ZHA: ") + e.what();
        return false;
    }
    return true;
}

uint64_t ZhaMlaSession::host_bytes() const {
    uint64_t n = 0;
    for (const Slot& s : slots_)
        if (s.layer >= 0) n += (uint64_t) s.leaf_cap * kZhaMlaDim;
    return n;
}

uint64_t ZhaMlaSession::device_bytes() const {
    if (!enabled_) return 0;
    uint64_t n = kDecSplitScratchBytes;
    const size_t ring_bytes = (size_t) zring_ * kZhaMlaDim;
    const size_t pool_bytes = (size_t) cfg_.pool_chunks * (size_t) cfg_.params.C * kZhaMlaDim;
    for (const Slot& s : slots_) {
        if (s.layer < 0) continue;
        n += ring_bytes + pool_bytes + (uint64_t) s.zcap * (uint64_t) cfg_.params.R * (kZhaMlaDim + sizeof(float));
    }
    return n;
}

uint64_t ZhaMlaSession::max_sum_growth_bytes() const {
    if (!enabled_ || max_chunks_ <= sum_cap0_) return 0;
    const uint64_t per_chunk = (uint64_t) cfg_.params.R * (kZhaMlaDim + sizeof(float));
    return (uint64_t) geo_.num_mla_layers() * (uint64_t) (max_chunks_ - sum_cap0_) * per_chunk;
}

}  // namespace basalt::models::bailingmoe3
