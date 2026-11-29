// src/models/inkling2/zha_state.hpp - ZHA index configuration and per-session state for Inkling 2 global layers.
#pragma once

#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/zha.hpp"
#include "models/inkling2/pack.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::inkling2 {

/// Prompt sub-batch width processed by ZHA per launch (saturates SMs while bounding scratch VRAM).
constexpr int kZhaSubRows = 512;

/// Model-wide ZHA reference configuration loaded from `BASALT_INK_ZHA` (or `STRATA_INK_ZHA`).
struct ZhaConfig {
    bool enabled = false;
    zha::Zha params;
    int pool_chunks = 600;
    std::string path;
    std::vector<float> refs;                   ///< [n_slots][kKvHeads * R * kHeadDim]
    std::vector<std::pair<int, int>> slot_ids; ///< (physical layer, pass) per entry

    bool load_from_env(const Geometry& g, std::string& err);
    const float* find_refs(int layer, int pass) const;
    /// Estimated initial GPU VRAM footprint per session (8 global slots + shared scratch).
    uint64_t vram_estimate_bytes(int64_t max_context) const;
};

/// Per-session ZHA state: pinned host Q4_0 leaves, VRAM Q8_0 ring, VRAM chunk pool, and 4-bit summaries.
class ZhaSession {
public:
    using DemoteFn = std::function<bool(uint64_t need_bytes, uint64_t& freed)>;
    using ReleaseFn = std::function<void()>;

    ZhaSession() = default;
    ~ZhaSession();
    ZhaSession(const ZhaSession&) = delete;
    ZhaSession& operator=(const ZhaSession&) = delete;

    bool init(const ZhaConfig& cfg, const Geometry& g, int64_t max_context, DemoteFn demote, std::string& err,
              uint64_t keep_free = 0, ReleaseFn on_release = {});

    void release_prompt_wk(void* stream);
    bool prompt_wk_mapped() const { return wk_vmm_mapped_; }

    /// Append FP16 K/V rows (`[src_cap][kKvHeads * kHeadDim]` indexed by `(pos0 + r) % src_cap`) into ZHA leaves
    /// and compute attention output (`[rows][kHeads * kHeadDim]` FP32) using ZHA.
    bool attend(int visit_slot, const float* q, const float* r, const float* sink,
                const void* k_f16, const void* v_f16, int64_t src_cap, int64_t pos0, int rows,
                const float* rel_table_t, float* out, void* stream, std::string& err);

    void commit_decode(int64_t committed);

    uint64_t host_bytes() const;
    uint64_t device_bytes() const;

private:
    struct Slot {
        int layer = -1, pass = 0;
        // Host Q4_0 leaves (pinned + mapped): [cap][kKvHeads * kHeadDim / 2] codes, [cap][kKvHeads * 4] fp16 scales
        int8_t* kc = nullptr;
        int8_t* vc = nullptr;
        uint16_t* ksc = nullptr;
        uint16_t* vsc = nullptr;
        int64_t leaf_cap = 0;
        int64_t leaf_used = 0;
        // VRAM Q8_0 recent ring: [zring][kKvHeads * kHeadDim] codes, [zring][kKvHeads * 4] fp16 scales
        int8_t* rkc = nullptr;
        int8_t* rvc = nullptr;
        uint16_t* rks = nullptr;
        uint16_t* rvs = nullptr;
        // VRAM 4-bit summaries: [kKvHeads][zcap][R][kHeadDim/2] + [kKvHeads * zcap * R * 4] fp16 scales
        uint16_t* zk = nullptr;
        uint16_t* zv = nullptr;
        float* zb = nullptr;
        int zcap = 0;
        int zbuilt = 0;
        int64_t zpos = -1;
        float* zrefs = nullptr;
        zha::ZhaCache zcache;
    };

    bool leaf_recap(Slot& s, int64_t new_cap, std::string& err);
    bool leaf_room(Slot& s, int64_t need, std::string& err);
    bool sum_recap(Slot& s, int new_cap, std::string& err);
    bool sum_room(Slot& s, int need_chunks, std::string& err);
    bool ensure_prompt_wk(std::string& err);
    void* dev_alloc(size_t bytes, std::string& err);

    ZhaConfig cfg_;
    DemoteFn demote_;
    ReleaseFn on_release_;
    uint64_t keep_free_ = 0;
    void* blas_ = nullptr;   // cublasHandle_t
    int64_t max_context_ = 0;
    int64_t zring_ = 0;
    int max_chunks_ = 0;
    int64_t zleaf_cap0_ = 0;
    int zcap0_ = 0;
    std::vector<Slot> slots_;
    zha::ZhaWork wk_;       ///< shared prompt scratch (up to kZhaSubRows, heads = 1)
    zha::ZhaWork wk_dec_;   ///< shared decode scratch (up to 4 rows, heads = 1)
    uint8_t* wk_vmm_va_ = nullptr;
    uint64_t wk_vmm_bytes_ = 0;
    uint64_t wk_vmm_gran_ = 0;
    std::vector<unsigned long long> wk_vmm_handles_;
    bool wk_vmm_mapped_ = false;
    std::vector<void*> dev_bufs_;
};

}  // namespace basalt::models::inkling2
