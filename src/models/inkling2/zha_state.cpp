// src/models/inkling2/zha_state.cpp - ZHA configuration loader and per-session host/VRAM state for Inkling 2.
#include "models/inkling2/zha_state.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace basalt::models::inkling2 {
namespace {

const char* env_or(const char* a, const char* b) {
    if (const char* v = std::getenv(a); v && *v) return v;
    if (const char* v = std::getenv(b); v && *v) return v;
    return nullptr;
}

double env_num_or(const char* a, const char* b, double def) {
    const char* v = env_or(a, b);
    if (!v) return def;
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    return end && end != v ? x : def;
}

size_t leaf_code_bytes() { return (size_t) kKvHeads * kHeadDim / 2; }
size_t leaf_scale_bytes() { return (size_t) kKvHeads * (kHeadDim / 32) * sizeof(uint16_t); }

size_t sum_array_bytes(int cap, int R) {
    const size_t rows = (size_t) kKvHeads * (size_t) cap * (size_t) R;
    return rows * (kHeadDim / 2) + rows * (kHeadDim / 32) * sizeof(uint16_t);
}

int max_chunks_of(int64_t max_context, int C) {
    return (int) (((max_context + C - 1) / C + 31) / 32 * 32);
}

int64_t zring_of(int recent, int C, int sub_rows) {
    const int64_t raw = (int64_t) recent + 2 * (int64_t) C + (int64_t) std::max(sub_rows, 64) + 64;
    return ((raw + C - 1) / C) * C;
}

size_t work_s_floats(int sub_rows, int max_chunks) {
    const size_t per = (size_t) (kHeads / kKvHeads);
    const size_t sub = (size_t) sub_rows;
    const size_t need = per * sub * (size_t) kExtent + 65536 + (sub / 64 + 1) * (size_t) max_chunks +
                        sub * per * 9 * (size_t) (kHeadDim + 2) + (size_t) kHeads * 128 * (size_t) (kHeadDim + 2);
    return std::max<size_t>(size_t(4) << 20, need + (size_t(1) << 20));
}

}  // namespace

bool ZhaConfig::load_from_env(const Geometry& g, std::string& err) {
    *this = ZhaConfig{};
    const char* p = env_or("BASALT_INK_ZHA", "STRATA_INK_ZHA");
    if (!p) return true;
    path = p;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "ZHA: cannot open " + path;
        return false;
    }
    int32_t h[4] = {};
    if (std::fread(h, sizeof h, 1, f) != 1 || h[0] != 0x5A484152) {
        std::fclose(f);
        err = "ZHA: not a valid ZHAR file: " + path;
        return false;
    }
    params.C = h[1];
    params.R = h[2];
    const int n_entries = h[3];
    if (params.C != 64 || params.R != 4 || n_entries <= 0) {
        std::fclose(f);
        err = "ZHA: expected C=64, R=4 in " + path;
        return false;
    }
    const size_t per = (size_t) kKvHeads * (size_t) params.R * (size_t) kHeadDim;
    refs.resize(per * (size_t) n_entries);
    for (int k = 0; k < n_entries; ++k) {
        int32_t id[2] = {};
        if (std::fread(id, sizeof id, 1, f) != 1 ||
            std::fread(refs.data() + (size_t) k * per, sizeof(float), per, f) != per) {
            std::fclose(f);
            err = "ZHA: truncated file " + path;
            return false;
        }
        slot_ids.emplace_back(id[0], id[1]);
    }
    std::fclose(f);
    params.recent = kExtent;
    params.budget = (float) env_num_or("BASALT_INK_ZHA_BUDGET", "STRATA_INK_ZHA_BUDGET", 0.16);
    params.max_sel = (int) env_num_or("BASALT_INK_ZHA_MAX", "STRATA_INK_ZHA_MAX", 512);
    pool_chunks = (int) env_num_or("BASALT_INK_ZHA_POOL", "STRATA_INK_ZHA_POOL", 600);
    if (!(params.budget > 0.f && params.budget <= 1.f && params.max_sel >= 1 && pool_chunks >= 0)) {
        err = "ZHA: invalid BASALT_INK_ZHA_BUDGET / _MAX / _POOL";
        return false;
    }
    for (const Visit& v : g.visits) {
        if (g.swa[(size_t) v.layer]) continue;
        if (!find_refs(v.layer, v.pass)) {
            err = "ZHA: missing reference vectors for layer " + std::to_string(v.layer) +
                  " pass " + std::to_string(v.pass) + " in " + path;
            return false;
        }
    }
    enabled = true;
    basalt::log::info("basalt inkling2",
                      "ZHA index: chunks of %d, %d refs, budget %.3f (max %d), GPU chunk pool %d/head (host Q4_0 leaves)",
                      params.C, params.R, params.budget, params.max_sel, pool_chunks);
    return true;
}

const float* ZhaConfig::find_refs(int layer, int pass) const {
    const size_t per = (size_t) kKvHeads * (size_t) params.R * (size_t) kHeadDim;
    for (size_t k = 0; k < slot_ids.size(); ++k) {
        if (slot_ids[k].first == layer && slot_ids[k].second == pass)
            return refs.data() + k * per;
    }
    return nullptr;
}

uint64_t ZhaConfig::vram_estimate_bytes(int64_t max_context) const {
    if (!enabled) return 0;
    const int mc = max_chunks_of(max_context, params.C);
    const int cap0 = std::min(mc, 1024);
    const int64_t ring_rows = zring_of(params.recent, params.C, kZhaSubRows);
    const uint64_t ring_b = 2ull * (uint64_t) ring_rows * ((uint64_t) kKvHeads * kHeadDim + (uint64_t) kKvHeads * 4 * 2);
    const uint64_t pool_b =
        pool_chunks > 0 ? 2ull * (uint64_t) kKvHeads * (uint64_t) pool_chunks * (uint64_t) params.C * (kHeadDim / 2 + 8) +
                              (uint64_t) kKvHeads * (uint64_t) (2 * pool_chunks + mc + pool_chunks + 2) * 4
                        : 0;
    const uint64_t sum_b = 2ull * sum_array_bytes(cap0, params.R) +
                           (uint64_t) kKvHeads * (uint64_t) cap0 * (uint64_t) params.R * 4;
    const uint64_t slot_total = 8ull * (ring_b + pool_b + sum_b + (uint64_t) kKvHeads * (uint64_t) params.R * kHeadDim * 4);
    const uint64_t per = (uint64_t) (kHeads / kKvHeads);
    const uint64_t hs = (uint64_t) kZhaSubRows * (uint64_t) mc;
    const uint64_t stage_keys = (uint64_t) mc * (uint64_t) params.C;
    const uint64_t wk_b = (uint64_t) work_s_floats(kZhaSubRows, mc) * 4 + (per + 1) * hs * 4 + 2 * per * hs +
                          2 * stage_keys * (kHeadDim / 2 + (kHeadDim / 32) * 2) + (uint64_t) kKvHeads * (uint64_t) (2 * mc + 2) * 4 +
                          (4ull << 20);
    return slot_total + wk_b + (64ull << 20);   // include cuBLAS handle + alignment margin
}

ZhaSession::~ZhaSession() {
    for (Slot& s : slots_) {
        if (s.kc) cudaFreeHost(s.kc);
        if (s.vc) cudaFreeHost(s.vc);
        if (s.ksc) cudaFreeHost(s.ksc);
        if (s.vsc) cudaFreeHost(s.vsc);
        if (s.zk) cudaFree(s.zk);
        if (s.zv) cudaFree(s.zv);
        if (s.zb) cudaFree(s.zb);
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
    if (blas_) cublasDestroy(reinterpret_cast<cublasHandle_t>(blas_));
}

void* ZhaSession::dev_alloc(size_t bytes, std::string& err) {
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
            demote_(sz, freed);
        }
        if (cudaMalloc(&p, sz) != cudaSuccess) {
            cudaGetLastError();
            err = "ZHA: out of GPU VRAM allocating " + std::to_string(sz >> 20) + " MiB";
            return nullptr;
        }
    }
    dev_bufs_.push_back(p);
    return p;
}

bool ZhaSession::init(const ZhaConfig& cfg, const Geometry& g, int64_t max_context, DemoteFn demote, std::string& err,
                      uint64_t keep_free, ReleaseFn on_release) {
    cfg_ = cfg;
    demote_ = std::move(demote);
    on_release_ = std::move(on_release);
    keep_free_ = keep_free;
    max_context_ = max_context;
    max_chunks_ = max_chunks_of(max_context, cfg_.params.C);
    zring_ = zring_of(cfg_.params.recent, cfg_.params.C, kZhaSubRows);
    zleaf_cap0_ = std::min<int64_t>(max_context_, 65536);
    zcap0_ = std::min(max_chunks_, 1024);

    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "ZHA: cublasCreate failed";
        return false;
    }
    blas_ = h;

    // Shared prompt work buffer (up to kZhaSubRows, heads = 1)
    {
        const int per = kHeads / kKvHeads;
        const size_t hs = (size_t) kZhaSubRows * (size_t) max_chunks_;
        wk_.s_floats = work_s_floats(kZhaSubRows, max_chunks_);
        wk_.cmap = static_cast<int*>(dev_alloc((size_t) kKvHeads * (size_t) max_chunks_ * sizeof(int), err));
        wk_.count = static_cast<int*>(dev_alloc((size_t) kKvHeads * sizeof(int), err));
        wk_.glist = static_cast<int*>(dev_alloc((size_t) kKvHeads * (size_t) (max_chunks_ + 1) * sizeof(int), err));
        if (!wk_.cmap || !wk_.count || !wk_.glist) return false;
        wk_.heads = 1;
        const size_t stage_keys = (size_t) max_chunks_ * (size_t) cfg_.params.C;
        wk_.stage.row = kHeadDim;
        wk_.stage.headed = 0;
        wk_.stage.q4 = 1;

        const size_t sz_s = wk_.s_floats * sizeof(float);
        const size_t sz_score = (size_t) (per + 1) * hs * sizeof(float);
        const size_t sz_rstar = (size_t) per * hs;
        const size_t sz_sel = (size_t) per * hs;
        const size_t sz_kc = stage_keys * (kHeadDim / 2);
        const size_t sz_vc = stage_keys * (kHeadDim / 2);
        const size_t sz_ks = stage_keys * (kHeadDim / 32) * sizeof(uint16_t);
        const size_t sz_vs = stage_keys * (kHeadDim / 32) * sizeof(uint16_t);

        const auto align256 = [](size_t b) -> size_t { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
        size_t off = 0;
        const size_t o_s = off;      off += align256(sz_s);
        const size_t o_score = off;  off += align256(sz_score);
        const size_t o_rstar = off;  off += align256(sz_rstar);
        const size_t o_sel = off;    off += align256(sz_sel);
        const size_t o_kc = off;     off += align256(sz_kc);
        const size_t o_vc = off;     off += align256(sz_vc);
        const size_t o_ks = off;     off += align256(sz_ks);
        const size_t o_vs = off;     off += align256(sz_vs);

        const uint64_t gran = (cfg_.pool_chunks > 0 && basalt::core::vmm::supported()) ? basalt::core::vmm::granularity() : 0;
        if (gran > 0) {
            const uint64_t total = ((uint64_t) off + gran - 1) / gran * gran;
            if (uint8_t* va = basalt::core::vmm::reserve(total)) {
                wk_vmm_va_ = va;
                wk_vmm_bytes_ = total;
                wk_vmm_gran_ = gran;
                wk_vmm_mapped_ = false;
                wk_.S = reinterpret_cast<float*>(va + o_s);
                wk_.score = reinterpret_cast<float*>(va + o_score);
                wk_.rstar = reinterpret_cast<uint8_t*>(va + o_rstar);
                wk_.sel = reinterpret_cast<uint8_t*>(va + o_sel);
                wk_.stage.kc = reinterpret_cast<int8_t*>(va + o_kc);
                wk_.stage.vc = reinterpret_cast<int8_t*>(va + o_vc);
                wk_.stage.ks = reinterpret_cast<uint16_t*>(va + o_ks);
                wk_.stage.vs = reinterpret_cast<uint16_t*>(va + o_vs);
                basalt::log::info("basalt inkling2", "ZHA prompt scratch: %.1f MiB VMM demand-mapped (0 MiB during decode)",
                                  (double) wk_vmm_bytes_ / (double) (1ull << 20));
            }
        }
        if (!wk_vmm_va_) {
            wk_.S = static_cast<float*>(dev_alloc(sz_s, err));
            wk_.score = static_cast<float*>(dev_alloc(sz_score, err));
            wk_.rstar = static_cast<uint8_t*>(dev_alloc(sz_rstar, err));
            wk_.sel = static_cast<uint8_t*>(dev_alloc(sz_sel, err));
            wk_.stage.kc = static_cast<int8_t*>(dev_alloc(sz_kc, err));
            wk_.stage.vc = static_cast<int8_t*>(dev_alloc(sz_vc, err));
            wk_.stage.ks = static_cast<uint16_t*>(dev_alloc(sz_ks, err));
            wk_.stage.vs = static_cast<uint16_t*>(dev_alloc(sz_vs, err));
            if (!wk_.S || !wk_.score || !wk_.rstar || !wk_.sel ||
                !wk_.stage.kc || !wk_.stage.vc || !wk_.stage.ks || !wk_.stage.vs)
                return false;
        }
    }

    // Shared decode work buffer (rows <= 4, heads = 1)
    {
        const size_t hd = (size_t) 4 * (size_t) max_chunks_;
        wk_dec_ = wk_;
        wk_dec_.s_floats = size_t(2) << 20;
        wk_dec_.S = static_cast<float*>(dev_alloc(wk_dec_.s_floats * sizeof(float), err));
        wk_dec_.score = static_cast<float*>(dev_alloc((size_t) (kHeads + kKvHeads) * hd * sizeof(float), err));
        wk_dec_.rstar = static_cast<uint8_t*>(dev_alloc((size_t) kHeads * hd, err));
        wk_dec_.sel = static_cast<uint8_t*>(dev_alloc((size_t) kHeads * hd, err));
        wk_dec_.heads = 1;
        if (!wk_dec_.S || !wk_dec_.score || !wk_dec_.rstar || !wk_dec_.sel) return false;
    }

    int max_slot = 0;
    for (const Visit& v : g.visits) max_slot = std::max(max_slot, v.slot);
    slots_.resize((size_t) max_slot + 1);

    const size_t ring_codes = (size_t) zring_ * (size_t) kKvHeads * (size_t) kHeadDim;
    const size_t ring_scales = (size_t) zring_ * (size_t) kKvHeads * (size_t) (kHeadDim / 32) * sizeof(uint16_t);
    const size_t ref_bytes = (size_t) kKvHeads * (size_t) cfg_.params.R * (size_t) kHeadDim * sizeof(float);

    for (const Visit& v : g.visits) {
        if (g.swa[(size_t) v.layer]) continue;
        Slot& s = slots_[(size_t) v.slot];
        if (s.layer >= 0) continue;
        s.layer = v.layer;
        s.pass = v.pass;

        if (!leaf_recap(s, zleaf_cap0_, err)) return false;

        s.rkc = static_cast<int8_t*>(dev_alloc(ring_codes, err));
        s.rvc = static_cast<int8_t*>(dev_alloc(ring_codes, err));
        s.rks = static_cast<uint16_t*>(dev_alloc(ring_scales, err));
        s.rvs = static_cast<uint16_t*>(dev_alloc(ring_scales, err));
        if (!s.rkc || !s.rvc || !s.rks || !s.rvs) return false;

        if (cfg_.pool_chunks > 0) {
            zha::ZhaCache& Z = s.zcache;
            Z.P = cfg_.pool_chunks;
            Z.pool.row = kHeadDim;
            Z.pool.headed = 0;
            Z.pool.q4 = 1;
            const size_t pkeys = (size_t) kKvHeads * (size_t) Z.P * (size_t) cfg_.params.C;
            Z.pool.kc = static_cast<int8_t*>(dev_alloc(pkeys * (kHeadDim / 2), err));
            Z.pool.vc = static_cast<int8_t*>(dev_alloc(pkeys * (kHeadDim / 2), err));
            Z.pool.ks = static_cast<uint16_t*>(dev_alloc(pkeys * (kHeadDim / 32) * sizeof(uint16_t), err));
            Z.pool.vs = static_cast<uint16_t*>(dev_alloc(pkeys * (kHeadDim / 32) * sizeof(uint16_t), err));
            Z.owner = static_cast<int*>(dev_alloc((size_t) kKvHeads * (size_t) Z.P * sizeof(int), err));
            Z.stamp = static_cast<int*>(dev_alloc((size_t) kKvHeads * (size_t) Z.P * sizeof(int), err));
            Z.pmap = static_cast<int*>(dev_alloc((size_t) kKvHeads * (size_t) max_chunks_ * sizeof(int), err));
            Z.aux = static_cast<int*>(dev_alloc((size_t) kKvHeads * (size_t) (Z.P + 2) * sizeof(int), err));
            if (!Z.pool.kc || !Z.pool.vc || !Z.pool.ks || !Z.pool.vs || !Z.owner || !Z.stamp || !Z.pmap || !Z.aux)
                return false;
            zha::zha_cache_clear(Z, kKvHeads, max_chunks_, nullptr);
        }

        s.zrefs = static_cast<float*>(dev_alloc(ref_bytes, err));
        const float* hr = cfg_.find_refs(v.layer, v.pass);
        if (!s.zrefs || !hr || cudaMemcpy(s.zrefs, hr, ref_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "ZHA: cannot upload reference vectors";
            return false;
        }
        if (!sum_recap(s, zcap0_, err)) return false;
    }
    return true;
}

bool ZhaSession::leaf_recap(Slot& s, int64_t new_cap, std::string& err) {
    new_cap = std::clamp<int64_t>(new_cap, 1, max_context_);
    if (new_cap == s.leaf_cap) return true;
    if (s.kc) cudaDeviceSynchronize();
    const int64_t keep = std::min<int64_t>(s.leaf_used, std::min<int64_t>(new_cap, s.leaf_cap));
    const size_t cbytes = leaf_code_bytes(), sbytes = leaf_scale_bytes();
    auto realloc_pinned = [&](auto*& ptr, size_t rbytes) -> bool {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
        void* np = nullptr;
        if (cudaHostAlloc(&np, (size_t) new_cap * rbytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            err = "ZHA: cannot pin " + std::to_string(((size_t) new_cap * rbytes) >> 20) + " MiB of RAM for KV leaves";
            return false;
        }
        if (ptr && keep > 0) std::memcpy(np, ptr, (size_t) keep * rbytes);
        if (ptr) cudaFreeHost(ptr);
        ptr = static_cast<T*>(np);
        return true;
    };
    if (!realloc_pinned(s.kc, cbytes) || !realloc_pinned(s.ksc, sbytes) ||
        !realloc_pinned(s.vc, cbytes) || !realloc_pinned(s.vsc, sbytes))
        return false;
    s.leaf_cap = new_cap;
    s.leaf_used = keep;
    return true;
}

bool ZhaSession::leaf_room(Slot& s, int64_t need, std::string& err) {
    if (need <= s.leaf_cap) return true;
    constexpr int64_t kZhaLeafStep = 65536;   // +64k tokens (+576 MiB across all 8 global slots)
    int64_t cap = ((need + kZhaLeafStep - 1) / kZhaLeafStep) * kZhaLeafStep;
    cap = std::min<int64_t>(max_context_, std::max<int64_t>(cap, zleaf_cap0_));
    return leaf_recap(s, cap, err);
}

bool ZhaSession::sum_recap(Slot& s, int new_cap, std::string& err) {
    new_cap = std::clamp(new_cap, 1, max_chunks_);
    if (new_cap == s.zcap) return true;
    const int R = cfg_.params.R;
    const size_t arr_b = sum_array_bytes(new_cap, R);
    const size_t bhat_b = (size_t) kKvHeads * (size_t) new_cap * (size_t) R * sizeof(float);
    const size_t need_b = 2 * arr_b + bhat_b;
    const uint64_t keep_vram = std::max<uint64_t>(keep_free_, 512ull << 20);
    size_t free_b = 0, total_b = 0;
    bool have_mem = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
    if (have_mem && demote_ && new_cap > s.zcap && (uint64_t) free_b < need_b + keep_vram) {
        uint64_t freed = 0;
        demote_(need_b + keep_vram - (uint64_t) free_b, freed);
        have_mem = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
    }
    if (s.zk && have_mem && (uint64_t) free_b < need_b + (256ull << 20)) {
        err = "ZHA: low VRAM for summaries (" + std::to_string(new_cap) + " chunks/head, " +
              std::to_string(free_b >> 20) + " MiB free, " + std::to_string(need_b >> 20) +
              " MiB needed; preventing WDDM overcommit)";
        return false;
    }
    void* p[3] = {};
    const size_t sizes[3] = {arr_b, arr_b, bhat_b};
    for (int i = 0; i < 3; ++i) {
        if (cudaMalloc(&p[i], std::max<size_t>(sizes[i], 256)) != cudaSuccess) {
            cudaGetLastError();
            if (demote_) {
                uint64_t freed = 0;
                demote_(need_b + (64ull << 20), freed);
            }
            if (cudaMalloc(&p[i], std::max<size_t>(sizes[i], 256)) != cudaSuccess) {
                cudaGetLastError();
                for (int k = 0; k < i; ++k) cudaFree(p[k]);
                err = "ZHA: out of VRAM for summaries (" + std::to_string(new_cap) + " chunks/head)";
                return false;
            }
        }
    }
    const int keep = std::min(s.zbuilt, std::min(new_cap, s.zcap));
    if (s.zk && keep > 0) {
        const size_t w = (size_t) keep * (size_t) R;
        const size_t code = kHeadDim / 2;
        const size_t scale = (kHeadDim / 32) * sizeof(uint16_t);
        const size_t old_rows = (size_t) kKvHeads * (size_t) s.zcap * (size_t) R;
        const size_t new_rows = (size_t) kKvHeads * (size_t) new_cap * (size_t) R;
        uint16_t* const olds[2] = {s.zk, s.zv};
        for (int i = 0; i < 2; ++i) {
            auto* d = static_cast<uint8_t*>(p[i]);
            const auto* src = reinterpret_cast<const uint8_t*>(olds[i]);
            cudaMemcpy2D(d, (size_t) new_cap * (size_t) R * code, src, (size_t) s.zcap * (size_t) R * code,
                         w * code, kKvHeads, cudaMemcpyDeviceToDevice);
            cudaMemcpy2D(d + new_rows * code, (size_t) new_cap * (size_t) R * scale, src + old_rows * code,
                         (size_t) s.zcap * (size_t) R * scale, w * scale, kKvHeads, cudaMemcpyDeviceToDevice);
        }
        cudaMemcpy2D(p[2], (size_t) new_cap * (size_t) R * sizeof(float), s.zb,
                     (size_t) s.zcap * (size_t) R * sizeof(float), w * sizeof(float), kKvHeads, cudaMemcpyDeviceToDevice);
        cudaDeviceSynchronize();
    }
    if (s.zk) cudaFree(s.zk);
    if (s.zv) cudaFree(s.zv);
    if (s.zb) cudaFree(s.zb);
    s.zk = static_cast<uint16_t*>(p[0]);
    s.zv = static_cast<uint16_t*>(p[1]);
    s.zb = static_cast<float*>(p[2]);
    s.zbuilt = keep;
    s.zcap = new_cap;
    return true;
}

bool ZhaSession::sum_room(Slot& s, int need_chunks, std::string& err) {
    if (need_chunks <= s.zcap) return true;
    constexpr int kZhaSumStep = 1024;   // +64k tokens (+78 MiB across all 8 global slots)
    int cap = ((need_chunks + kZhaSumStep - 1) / kZhaSumStep) * kZhaSumStep;
    cap = std::min(max_chunks_, std::max(cap, zcap0_));
    return sum_recap(s, cap, err);
}

bool ZhaSession::attend(int visit_slot, const float* q, const float* r, const float* sink,
                        const void* k_f16, const void* v_f16, int64_t src_cap, int64_t pos0, int rows,
                        const float* rel_table_t, float* out, void* stream, std::string& err) {
    if (rows <= 0) return true;
    if (visit_slot < 0 || (size_t) visit_slot >= slots_.size() || slots_[(size_t) visit_slot].layer < 0) {
        err = "ZHA: invalid global visit slot " + std::to_string(visit_slot);
        return false;
    }
    Slot& s = slots_[(size_t) visit_slot];
    const int hk = kKvHeads * kHeadDim;
    const int C = cfg_.params.C;

    if (!rel_table_t) {
        err = "ZHA: transposed relative bias table is missing";
        return false;
    }
    // Shrink host leaves in 64k steps if we jumped back to a much shorter conversation.
    if (pos0 != s.zpos && s.leaf_cap > zleaf_cap0_) {
        constexpr int64_t kZhaLeafStep = 65536;
        const int64_t want = pos0 + rows;
        int64_t cap = ((want + kZhaLeafStep - 1) / kZhaLeafStep) * kZhaLeafStep;
        cap = std::min<int64_t>(max_context_, std::max<int64_t>(cap, zleaf_cap0_));
        if (cap + kZhaLeafStep <= s.leaf_cap) {
            s.leaf_used = std::min<int64_t>(s.leaf_used, pos0);
            if (!leaf_recap(s, cap, err)) return false;
        }
    }
    if (!leaf_room(s, pos0 + rows, err)) return false;

    try {
        for (int off = 0; off < rows; off += kZhaSubRows) {
            const int n = std::min(kZhaSubRows, rows - off);
            const int64_t p = pos0 + off;
            s.leaf_used = std::max<int64_t>(s.leaf_used, p + n);

            zha::ZhaKv leaves{}, ring{};
            leaves.kc = s.kc;
            leaves.ks = s.ksc;
            leaves.vc = s.vc;
            leaves.vs = s.vsc;
            leaves.row = hk;
            leaves.headed = 1;
            leaves.q4 = 1;

            ring.kc = s.rkc;
            ring.ks = s.rks;
            ring.vc = s.rvc;
            ring.vs = s.rvs;
            ring.row = hk;
            ring.headed = 1;
            ring.q4 = 0;

            if (p != s.zpos) {
                const int64_t refill = std::max<int64_t>(0, p - (zring_ - kZhaSubRows));
                if (refill < p) {
                    zha::q4_to_q8(s.kc, s.ksc, refill, s.rkc, s.rks, refill, zring_, hk, (int) (p - refill), stream);
                    zha::q4_to_q8(s.vc, s.vsc, refill, s.rvc, s.rvs, refill, zring_, hk, (int) (p - refill), stream);
                }
                s.zbuilt = std::min(s.zbuilt, (int) (p / C));
                zha::zha_cache_clear(s.zcache, kKvHeads, max_chunks_, stream);
                if (s.zcap > zcap0_) {
                    constexpr int kZhaSumStep = 1024;
                    const int want_chunks = (int) ((pos0 + rows) / C) + 1;
                    int cap = ((want_chunks + kZhaSumStep - 1) / kZhaSumStep) * kZhaSumStep;
                    cap = std::min(max_chunks_, std::max(cap, zcap0_));
                    if (cap + kZhaSumStep <= s.zcap) {
                        const int R = cfg_.params.R;
                        const size_t need_b = 2 * sum_array_bytes(cap, R) +
                                              (size_t) kKvHeads * (size_t) cap * (size_t) R * sizeof(float);
                        size_t free_b = 0, total_b = 0;
                        if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess &&
                            (uint64_t) free_b >= need_b + (256ull << 20)) {
                            std::string shrink_err;
                            (void) sum_recap(s, cap, shrink_err);
                        }
                    }
                }
                const int pchunks = (int) (p / C);
                if (!sum_room(s, pchunks + 1, err)) return false;
                if (s.zbuilt < pchunks) {
                    zha::zha_build(s.zrefs, leaves, max_context_ + 1, s.zbuilt, pchunks, C, cfg_.params.R, kKvHeads,
                                   max_chunks_, s.zk, s.zv, s.zb, stream, zha::zha_q8n_make((size_t) kKvHeads * s.zcap * cfg_.params.R, s.zcap, true));
                    s.zbuilt = pchunks;
                }
            }

            zha::store_f16_to_q4_q8(k_f16, v_f16, src_cap, p, n, hk, s.kc, s.ksc, s.vc, s.vsc,
                                    s.rkc, s.rks, s.rvc, s.rvs, zring_, stream);

            const int done = (int) ((p + n) / C);
            if (!sum_room(s, done + 1, err)) return false;
            if (s.zbuilt < done) {
                zha::zha_build(s.zrefs, ring, zring_, s.zbuilt, done, C, cfg_.params.R, kKvHeads, max_chunks_,
                               s.zk, s.zv, s.zb, stream,
                               zha::zha_q8n_make((size_t) kKvHeads * s.zcap * cfg_.params.R, s.zcap, true));
                s.zbuilt = done;
            }
            s.zpos = p + n;

            const bool use_prompt_wk = !(cfg_.pool_chunks > 0 && n <= 4 &&
                                         1 + std::min(cfg_.params.max_sel, max_chunks_) <= cfg_.pool_chunks);
            if (use_prompt_wk && !ensure_prompt_wk(err)) return false;
            const zha::ZhaWork& wk = n <= 4 ? wk_dec_ : wk_;
            zha::zha_attend(blas_, cfg_.params, q + (size_t) off * (size_t) (kHeads * kHeadDim),
                            leaves, ring, zring_, s.zk, s.zv, s.zb, s.zbuilt, max_chunks_, p, n,
                            kHeads, kKvHeads, r + (size_t) off * (size_t) (kHeads * kRel),
                            rel_table_t, kExtent, kRel, sink + (size_t) off * (size_t) kHeads,
                            wk, out + (size_t) off * (size_t) (kHeads * kHeadDim), stream,
                            &s.zcache, false, s.zcap);
        }
    } catch (const std::exception& e) {
        err = std::string("ZHA: ") + e.what();
        return false;
    }
    return true;
}

bool ZhaSession::ensure_prompt_wk(std::string& err) {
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
            err = "ZHA: out of GPU VRAM mapping prompt scratch (" + std::to_string(wk_vmm_bytes_ >> 20) + " MiB)";
            return false;
        }
        wk_vmm_handles_.push_back(h);
    }
    wk_vmm_mapped_ = true;
    return true;
}

void ZhaSession::release_prompt_wk(void* stream) {
    if (!wk_vmm_va_ || !wk_vmm_mapped_) return;
    if (stream) cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    else cudaDeviceSynchronize();
    for (size_t i = 0; i < wk_vmm_handles_.size(); ++i)
        basalt::core::vmm::unmap(wk_vmm_va_ + i * wk_vmm_gran_, wk_vmm_gran_, wk_vmm_handles_[i]);
    wk_vmm_handles_.clear();
    wk_vmm_mapped_ = false;
    if (on_release_) on_release_();
}

void ZhaSession::commit_decode(int64_t committed) {
    const int C = cfg_.params.C;
    for (Slot& s : slots_) {
        if (s.layer >= 0 && s.zpos > committed) {
            const int next_built = (int) (committed / C);
            if (next_built < s.zbuilt) {
                zha::zha_cache_clear(s.zcache, kKvHeads, max_chunks_, nullptr);
                s.zbuilt = next_built;
            }
            s.zpos = committed;
            s.leaf_used = std::min<int64_t>(s.leaf_used, committed);
        }
    }
}

uint64_t ZhaSession::host_bytes() const {
    uint64_t n = 0;
    const size_t per_row = 2 * (leaf_code_bytes() + leaf_scale_bytes());
    for (const Slot& s : slots_)
        if (s.layer >= 0) n += (uint64_t) s.leaf_cap * per_row;
    return n;
}

uint64_t ZhaSession::device_bytes() const {
    uint64_t n = cfg_.vram_estimate_bytes(max_context_);
    return n;
}

}  // namespace basalt::models::inkling2
