// src/models/bailingmoe3/zha_mla_state.hpp - Dynamic MLA-ZHA configuration and per-session state for bailingmoe3.
#pragma once

#include "basalt/models/bailingmoe3/zha_mla.hpp"
#include "models/bailingmoe3/pack.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::bailingmoe3 {

struct ZhaMlaConfig {
    bool enabled = false;
    ZhaMlaParams params;
    int pool_chunks = 384;
    std::string path;
    std::vector<float> refs;     ///< [n_mla][R * kZhaMlaLatent]
    std::vector<int> layer_ids;  ///< physical layer id per entry

    bool load_from_env(const Geometry& g, std::string& err);
    const float* find_refs(int layer) const;
};

class ZhaMlaSession {
public:
    using DemoteFn = std::function<bool(uint64_t need_bytes, uint64_t& freed)>;

    ZhaMlaSession() = default;
    ~ZhaMlaSession();
    ZhaMlaSession(const ZhaMlaSession&) = delete;
    ZhaMlaSession& operator=(const ZhaMlaSession&) = delete;

    bool enabled() const { return enabled_; }

    bool init(const ZhaMlaConfig& cfg, const Geometry& g, int64_t max_context, DemoteFn demote, std::string& err,
              uint64_t keep_free = 0);

    void reset_state(void* stream);
    void release_prompt_wk(void* stream);

    bool prepare_kv(int layer, const float* q_all, const float* kv_all, const float* kv_norm_w, int64_t pos0, int rows,
                    int n_heads, int qk_nope, int qk_rope, int kv_lora, float rope_theta, float eps, float scale,
                    float* q_nope, float* q_pe, void* stream, std::string& err,
                    const int32_t* pos_3d = nullptr, int64_t rope_pos0 = -1);

    bool attend(int layer, const float* q_full, int64_t pos0, int rows, int n_heads, float scale, float* ctx_out,
                void* stream, std::string& err);

    uint64_t host_bytes() const;
    uint64_t device_bytes() const;
    uint64_t prompt_wk_bytes() const { return (enabled_ && wk_vmm_va_) ? wk_vmm_bytes_ : 0; }
    uint64_t max_sum_growth_bytes() const;

private:
    struct Slot {
        int layer = -1;
        uint8_t* leaves = nullptr;   // pinned+mapped host FP8 [leaf_cap, 576]
        int64_t leaf_cap = 0;
        int64_t leaf_used = 0;
        uint8_t* ring = nullptr;     // VRAM FP8 [zring, 576]
        uint8_t* sum_kv = nullptr;   // VRAM FP8 [zcap, R, 576]
        float* bhat = nullptr;       // VRAM F32 [zcap, R]
        int zcap = 0;
        int zbuilt = 0;
        int64_t zpos = -1;
        float* refs = nullptr;       // VRAM F32 [R, 512]
        ZhaMlaCache cache;
    };

    bool leaf_recap(Slot& s, int64_t new_cap, std::string& err);
    bool leaf_room(Slot& s, int64_t need, std::string& err);
    bool sum_recap(Slot& s, int new_cap, std::string& err);
    bool sum_room(Slot& s, int need_chunks, std::string& err);
    bool ensure_prompt_wk(std::string& err);
    void* dev_alloc(size_t bytes, std::string& err);

    bool enabled_ = false;
    ZhaMlaConfig cfg_;
    Geometry geo_;
    DemoteFn demote_;
    uint64_t keep_free_ = 0;
    int64_t max_context_ = 0;
    int64_t zring_ = 0;
    int max_chunks_ = 0;
    int64_t leaf_cap0_ = 0;
    int sum_cap0_ = 0;
    std::vector<Slot> slots_;      // indexed by physical layer l (slot.layer >= 0 for MLA layers)
    ZhaMlaWork wk_prompt_;
    ZhaMlaWork wk_dec_;
    uint8_t* wk_vmm_va_ = nullptr;
    uint64_t wk_vmm_bytes_ = 0;
    uint64_t wk_vmm_gran_ = 0;
    std::vector<unsigned long long> wk_vmm_handles_;
    bool wk_vmm_mapped_ = false;
    std::vector<void*> dev_bufs_;
};

}  // namespace basalt::models::bailingmoe3
