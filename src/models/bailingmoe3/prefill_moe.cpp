// src/models/bailingmoe3/prefill_moe.cpp - batched MoE prefill via prefill::mmq.
#include "models/bailingmoe3/prefill_moe.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/bailingmoe3/kernels.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <set>
#include <thread>
#include <utility>

namespace basalt::models::bailingmoe3 {
namespace {

constexpr int kStageExperts = 16;
constexpr int kLaunchRows = 1024;
constexpr int kMaxCpuRows = 4096;
constexpr int kMaxCpuRowsPerExpert = 8;
constexpr int kReadThreads = 4;
constexpr size_t kMmqTail = 4096;

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("bailingmoe3 prefill_moe: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

template <typename T>
bool dalloc(T*& p, size_t count, const char* what, std::string& err) {
    p = nullptr;
    if (count == 0) return true;
    return ck(cudaMalloc(&p, count * sizeof(T)), what, err);
}

template <typename T>
bool halloc(T*& p, size_t count, const char* what, std::string& err) {
    p = nullptr;
    if (count == 0) return true;
    return ck(cudaMallocHost((void**) &p, count * sizeof(T)), what, err);
}

template <typename T>
void dfree(T*& p) {
    if (p) { cudaFree(p); p = nullptr; }
}

template <typename T>
void hfree(T*& p) {
    if (p) { cudaFreeHost(p); p = nullptr; }
}

struct ThreadJoinGuard {
    std::thread th;
    ~ThreadJoinGuard() {
        if (th.joinable()) th.join();
    }
    void join() {
        if (th.joinable()) th.join();
    }
};

}  // namespace

int mmq_ds_layout(int ggml_type) noexcept {
    switch (ggml_type) {
    case 10:   // GGML_TYPE_Q2_K
        return 2;   // D2S6
    case 7:    // GGML_TYPE_Q5_1
    case 12:   // GGML_TYPE_Q4_K
    case 13:   // GGML_TYPE_Q5_K
    case 19:   // GGML_TYPE_IQ1_S
        return 1;   // DS4
    default:
        return 0;   // D4
    }
}

bool PrefillMoe::init_host(BailingMoe3Model& m, int max_rows, std::string& err) {
    release();
    m_ = &m;
    max_rows_ = max_rows;
    device_bytes_ = 0;
    const Geometry& g = m.geo();
    const int H = g.n_embd;
    const int F = g.n_ff_exp;
    const int K = g.n_used;
    const int NE = g.n_expert;

    namespace mmq = basalt::prefill::mmq;
    layer_ok_.assign((size_t) g.n_layers, 0);
    if (!mmq::built() || max_rows <= 0 || (H % 256) != 0 || (F % 256) != 0) {
        host_ready_ = false;
        return true;
    }

    bool any_layer = false;
    std::set<std::pair<int, int>> to_load;
    for (int l = g.n_dense; l < g.n_layers; ++l) {
        const ExpertLayer& el = m.pack().experts[(size_t) l];
        if (!el.present) continue;
        const int up_type = (el.up_type >= 0) ? el.up_type : el.gu_type;
        const bool gu_ok = (up_type == el.gu_type)
                               ? (mmq::fits(el.gu_type, 2 * F) && mmq::read_past_bytes(el.gu_type, H) <= kMmqTail)
                               : (mmq::fits(el.gu_type, F) && mmq::fits(up_type, F) &&
                                  mmq::read_past_bytes(el.gu_type, H) <= kMmqTail &&
                                  mmq::read_past_bytes(up_type, H) <= kMmqTail);
        const bool d_ok = mmq::fits(el.d_type, H) && mmq::read_past_bytes(el.d_type, F) <= kMmqTail;
        if (!gu_ok || !d_ok) continue;

        layer_ok_[(size_t) l] = 1;
        any_layer = true;
        const size_t gu_stride = mmq::gu_slot_bytes(el.gu_type, up_type, F, H);
        const size_t d_stride = kernels::native_expert_stride(el.d_type, mmq::matrix_bytes(el.d_type, H, F));
        max_gu_stride_ = std::max(max_gu_stride_, gu_stride);
        max_d_stride_ = std::max(max_d_stride_, d_stride);
        max_blob_bytes_ = std::max(max_blob_bytes_, (size_t) el.blob_bytes);

        if (up_type == el.gu_type) {
            to_load.insert({el.gu_type, 2 * F});
        } else {
            to_load.insert({el.gu_type, F});
            to_load.insert({up_type, F});
        }
        to_load.insert({el.d_type, H});
    }

    if (!any_layer) {
        host_ready_ = false;
        return true;
    }

    for (const auto& kv : to_load) mmq::load(kv.first, kv.second);

    if (!ck(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), "copy_stream", err) ||
        !ck(cudaEventCreateWithFlags(&ev_ids_, cudaEventDisableTiming), "ev_ids", err) ||
        !ck(cudaEventCreateWithFlags(&ev_xnorm_, cudaEventDisableTiming), "ev_xnorm", err) ||
        !ck(cudaEventCreateWithFlags(&ev_cpu_pairs_, cudaEventDisableTiming), "ev_cpu_pairs", err)) {
        release();
        return false;
    }

    for (int s = 0; s < 2; ++s) {
        auto& st = stage_[s];
        if (!ck(cudaEventCreateWithFlags(&st.copied, cudaEventDisableTiming), "stage copied", err) ||
            !ck(cudaEventCreateWithFlags(&st.done, cudaEventDisableTiming), "stage done", err)) {
            release();
            return false;
        }
    }

    const size_t gu_buf_bytes = (size_t) kStageExperts * max_gu_stride_ + kMmqTail;
    const size_t d_buf_bytes = (size_t) kStageExperts * max_d_stride_ + kMmqTail;
    const size_t max_pairs = (size_t) max_rows * (size_t) K;
    device_bytes_ =
        2ull * (gu_buf_bytes + d_buf_bytes + 2ull * (size_t) kLaunchRows * sizeof(int32_t) +
                (size_t) (kStageExperts + 1) * sizeof(int32_t)) +
        (size_t) kLaunchRows * (size_t) H * sizeof(float) +
        (size_t) kLaunchRows * sizeof(int32_t) +
        mmq::q8_bytes(max_rows, H) +
        mmq::q8_bytes(kLaunchRows, H) +
        (size_t) kLaunchRows * 2 * (size_t) F * sizeof(float) +
        (size_t) kLaunchRows * (size_t) F * sizeof(float) +
        mmq::q8_bytes(kLaunchRows, F);

    if (!halloc(h_ids_, max_pairs, "h_ids", err) ||
        !halloc(h_launch_tok_, max_pairs, "h_launch_tok", err) ||
        !halloc(h_launch_pairs_, max_pairs, "h_launch_pairs", err) ||
        !halloc(h_launch_bounds_, max_pairs + (size_t) NE + 64, "h_launch_bounds", err) ||
        !halloc(h_cpu_pairs_, kMaxCpuRows, "h_cpu_pairs", err) ||
        !halloc(cpu_x_, (size_t) max_rows * (size_t) H, "cpu_x", err) ||
        !halloc(cpu_rows_, (size_t) kMaxCpuRows * (size_t) H, "cpu_rows", err)) {
        release();
        return false;
    }

    cpu_act_.resize((size_t) max_rows * kernels::cpu::kNativeActBytes);
    h_cnt_.resize((size_t) NE);
    h_off_.resize((size_t) NE + 1);
    h_pairs_.resize(max_pairs);

    host_ready_ = true;
    device_ready_ = false;
    return true;
}

bool PrefillMoe::acquire_device(std::string& err) {
    if (!host_ready_ || device_ready_) return true;
    const Geometry& g = m_->geo();
    const int H = g.n_embd;
    const int F = g.n_ff_exp;
    const int K = g.n_used;
    namespace mmq = basalt::prefill::mmq;

    const size_t gu_buf_bytes = (size_t) kStageExperts * max_gu_stride_ + kMmqTail;
    const size_t d_buf_bytes = (size_t) kStageExperts * max_d_stride_ + kMmqTail;
    for (int s = 0; s < 2; ++s) {
        auto& st = stage_[s];
        if (!dalloc(st.gu, gu_buf_bytes, "stage gu", err) ||
            !dalloc(st.down, d_buf_bytes, "stage down", err) ||
            !dalloc(st.tok, kLaunchRows, "stage tok", err) ||
            !dalloc(st.pairs, kLaunchRows, "stage pairs", err) ||
            !dalloc(st.bounds, kStageExperts + 1, "stage bounds", err) ||
            !ck(cudaMemsetAsync(st.gu, 0, gu_buf_bytes, copy_stream_), "memset stage gu", err) ||
            !ck(cudaMemsetAsync(st.down, 0, d_buf_bytes, copy_stream_), "memset stage down", err)) {
            release_device();
            return false;
        }
    }

    if (!dalloc(plan_out_, (size_t) kLaunchRows * (size_t) H, "plan_out", err) ||
        !dalloc(pair_ident_, kLaunchRows, "pair_ident", err) ||
        !ck(cudaMalloc(&xq_all_, mmq::q8_bytes(max_rows_, H)), "xq_all", err) ||
        !ck(cudaMalloc(&xq1_, mmq::q8_bytes(kLaunchRows, H)), "xq1", err) ||
        !dalloc(gu_, (size_t) kLaunchRows * 2 * (size_t) F, "gu", err) ||
        !dalloc(h_, (size_t) kLaunchRows * (size_t) F, "h", err) ||
        !ck(cudaMalloc(&xq2_, mmq::q8_bytes(kLaunchRows, F)), "xq2", err)) {
        release_device();
        return false;
    }
    mmq::iota(pair_ident_, (int64_t) kLaunchRows, copy_stream_);
    if (!ck(cudaStreamSynchronize(copy_stream_), "acquire sync", err)) {
        release_device();
        return false;
    }
    device_ready_ = true;
    return true;
}

void PrefillMoe::release_device() {
    device_ready_ = false;
    if (copy_stream_) cudaStreamSynchronize(copy_stream_);
    for (int s = 0; s < 2; ++s) {
        dfree(stage_[s].gu);
        dfree(stage_[s].down);
        dfree(stage_[s].tok);
        dfree(stage_[s].pairs);
        dfree(stage_[s].bounds);
    }
    dfree(plan_out_);
    dfree(pair_ident_);
    dfree(xq_all_);
    dfree(xq1_);
    dfree(gu_);
    dfree(h_);
    dfree(xq2_);
}

void PrefillMoe::release() {
    host_ready_ = false;
    release_device();
    for (int s = 0; s < 2; ++s) {
        hfree(stage_[s].host);
        if (stage_[s].copied) { cudaEventDestroy(stage_[s].copied); stage_[s].copied = nullptr; }
        if (stage_[s].done) { cudaEventDestroy(stage_[s].done); stage_[s].done = nullptr; }
    }
    hfree(h_ids_);
    hfree(h_launch_tok_);
    hfree(h_launch_pairs_);
    hfree(h_launch_bounds_);
    hfree(h_cpu_pairs_);
    hfree(cpu_x_);
    hfree(cpu_rows_);
    if (ev_ids_) { cudaEventDestroy(ev_ids_); ev_ids_ = nullptr; }
    if (ev_xnorm_) { cudaEventDestroy(ev_xnorm_); ev_xnorm_ = nullptr; }
    if (ev_cpu_pairs_) { cudaEventDestroy(ev_cpu_pairs_); ev_cpu_pairs_ = nullptr; }
    if (copy_stream_) { cudaStreamDestroy(copy_stream_); copy_stream_ = nullptr; }
    device_bytes_ = 0;
    layer_ok_.clear();
}

bool PrefillMoe::can_run(int layer) const {
    return host_ready_ && device_ready_ && layer >= 0 && layer < (int) layer_ok_.size() &&
           layer_ok_[(size_t) layer] != 0;
}

bool PrefillMoe::run(int l, int rows, const float* d_norm, const int32_t* d_ids, const float* d_weights,
                     const float* d_shared, float* d_x, cudaStream_t stream, prefill::mmq::Context& mmq_ctx,
                     std::string& err) {
    if (!can_run(l) || rows <= 0 || rows > max_rows_) {
        err = "bailingmoe3 prefill_moe: invalid run arguments";
        return false;
    }

    auto* tier = m_->shared_tier().tier.get();
    if (!tier) {
        err = "bailingmoe3 prefill_moe: ExpertTier not initialized";
        return false;
    }

    const Geometry& g = m_->geo();
    const int H = g.n_embd;
    const int F = g.n_ff_exp;
    const int K = g.n_used;
    const int NE = g.n_expert;
    const int moe_l = l - g.n_dense;
    const int n_pairs = rows * K;
    const ExpertLayer& el = m_->pack().experts[(size_t) l];
    const int up_type = (el.up_type >= 0) ? el.up_type : el.gu_type;
    const float exp_clamp = (l < (int) g.swiglu_clamp_exp.size()) ? g.swiglu_clamp_exp[(size_t) l] : 0.0f;

    namespace mmq = basalt::prefill::mmq;
    const auto lay = kernels::native_expert_layout(el.gu_type, el.d_type, H, F, exp_clamp, el.up_type);
    const size_t gu_stride = mmq::gu_slot_bytes(el.gu_type, up_type, F, H);
    const size_t d_stride = kernels::native_expert_stride(el.d_type, mmq::matrix_bytes(el.d_type, H, F));
    const size_t gu_copy_bytes = lay.down_off;
    const size_t d_copy_bytes = lay.bytes - lay.down_off;

    // 1. Copy routed expert IDs to host on copy_stream_
    if (!ck(cudaEventRecord(ev_ids_, stream), "record ev_ids", err) ||
        !ck(cudaStreamWaitEvent(copy_stream_, ev_ids_, 0), "wait ev_ids", err) ||
        !ck(cudaMemcpyAsync(h_ids_, d_ids, (size_t) n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, copy_stream_),
            "ids d2h", err) ||
        !ck(cudaStreamSynchronize(copy_stream_), "ids sync", err))
        return false;

    // 2. CSR counting sort over experts 0..NE-1
    std::fill(h_cnt_.begin(), h_cnt_.end(), 0);
    for (int p = 0; p < n_pairs; ++p) ++h_cnt_[(size_t) h_ids_[p]];
    h_off_[0] = 0;
    for (int e = 0; e < NE; ++e) h_off_[(size_t) e + 1] = h_off_[(size_t) e] + h_cnt_[(size_t) e];
    std::vector<int32_t> write_pos = h_off_;
    for (int p = 0; p < n_pairs; ++p) {
        const int e = h_ids_[p];
        h_pairs_[(size_t) write_pos[(size_t) e]++] = p;
    }

    // 3. Partition active experts by tier location
    std::vector<int> vram_used;
    std::vector<int> ram_cand;
    std::vector<int> file_used;
    vram_used.reserve((size_t) NE);
    ram_cand.reserve((size_t) NE);
    file_used.reserve((size_t) NE);
    for (int e = 0; e < NE; ++e) {
        if (h_cnt_[(size_t) e] <= 0) continue;
        const auto src = tier->locate(moe_l, e);
        if (src.dev) vram_used.push_back(e);
        else if (src.pinned) ram_cand.push_back(e);
        else file_used.push_back(e);
    }

    // 4. Offload low-multiplicity RAM experts (1..4 rows) to CPU pool in parallel with GPU MMQ
    std::vector<int> cpu_cand;
    cpu_cand.reserve(ram_cand.size());
    for (int e : ram_cand) {
        if (h_cnt_[(size_t) e] <= kMaxCpuRowsPerExpert) cpu_cand.push_back(e);
    }
    std::sort(cpu_cand.begin(), cpu_cand.end(), [&](int a, int b) {
        return h_cnt_[(size_t) a] < h_cnt_[(size_t) b];
    });

    std::vector<kernels::cpu::ExpertJobMulti> cpu_jobs;
    std::vector<int32_t> cpu_pairs;
    std::vector<int32_t> act_tok;
    ThreadJoinGuard cpu_guard;
    if (!cpu_cand.empty()) {
        const int max_cpu_exp = (int) ram_cand.size() / 4;
        int take = 0, rsum = 0;
        while (take < max_cpu_exp && take < (int) cpu_cand.size()) {
            const int c = h_cnt_[(size_t) cpu_cand[(size_t) take]];
            if (rsum + c > kMaxCpuRows) break;
            rsum += c;
            ++take;
        }
        if (take > 0) {
            std::vector<uint8_t> taken((size_t) NE, 0);
            std::vector<int32_t> tok_slot((size_t) rows, -1);
            int out_row = 0;
            cpu_jobs.reserve((size_t) take);
            cpu_pairs.reserve((size_t) rsum);
            for (int ci = 0; ci < take; ++ci) {
                const int e = cpu_cand[(size_t) ci];
                const int c = h_cnt_[(size_t) e];
                const auto src = tier->locate(moe_l, e);
                kernels::cpu::ExpertJobMulti j;
                j.blob = src.pinned;
                j.nt = c;
                const int32_t* ep = h_pairs_.data() + h_off_[(size_t) e];
                for (int i = 0; i < c; ++i) {
                    const int32_t p = ep[i];
                    const int32_t t = p / K;
                    if (tok_slot[(size_t) t] < 0) {
                        tok_slot[(size_t) t] = (int32_t) act_tok.size();
                        act_tok.push_back(t);
                    }
                    j.nact[i] = cpu_act_.data() + (size_t) tok_slot[(size_t) t] * kernels::cpu::kNativeActBytes;
                    j.out[i] = cpu_rows_ + (size_t) out_row * (size_t) H;
                    cpu_pairs.push_back(p);
                    ++out_row;
                }
                cpu_jobs.push_back(j);
                taken[(size_t) e] = 1;
            }
            ram_cand.erase(
                std::remove_if(ram_cand.begin(), ram_cand.end(), [&](int e) { return taken[(size_t) e] != 0; }),
                ram_cand.end());

            if (!ck(cudaEventRecord(ev_xnorm_, stream), "record ev_xnorm", err) ||
                !ck(cudaStreamWaitEvent(copy_stream_, ev_xnorm_, 0), "wait ev_xnorm", err) ||
                !ck(cudaMemcpyAsync(cpu_x_, d_norm, (size_t) rows * (size_t) H * sizeof(float),
                                    cudaMemcpyDeviceToHost, copy_stream_),
                    "cpu_x d2h", err) ||
                !ck(cudaStreamSynchronize(copy_stream_), "cpu_x sync", err))
                return false;

            cpu_guard.th = std::thread([this, tier, moe_l, H, &act_tok, &cpu_jobs] {
                const kernels::cpu::NativeFmt& f = tier->fmt(moe_l);
                for (size_t i = 0; i < act_tok.size(); ++i) {
                    kernels::cpu::native_quant_act(
                        f, cpu_x_ + (size_t) act_tok[i] * (size_t) H,
                        cpu_act_.data() + i * kernels::cpu::kNativeActBytes);
                }
                tier->pool()->run_split_multi_native(f, cpu_jobs.data(), (int) cpu_jobs.size());
            });
        }
    }

    // 5. Remaining GPU experts: VRAM first, then pinned RAM, then file-only
    std::vector<int> used;
    used.reserve(vram_used.size() + ram_cand.size() + file_used.size());
    used.insert(used.end(), vram_used.begin(), vram_used.end());
    used.insert(used.end(), ram_cand.begin(), ram_cand.end());
    used.insert(used.end(), file_used.begin(), file_used.end());

    // 6. Add shared expert + residual into d_x before scattering routed expert outputs
    add_residual_f32(d_x, d_shared, d_x, (int64_t) rows * (int64_t) H, stream);

    // 7. Quantize d_norm ONCE for all rows on stream
    if (!used.empty()) mmq::quantize(d_norm, nullptr, xq_all_, el.gu_type, H, H, rows, stream);

    // 8. Slice experts to <= kLaunchRows and pack launch plans
    struct UsedSlice {
        int e;
        int32_t off;
        int32_t n;
    };
    std::vector<UsedSlice> slices;
    slices.reserve(used.size());
    for (int e : used) {
        const int32_t total_c = h_cnt_[(size_t) e];
        for (int32_t off = 0; off < total_c; off += kLaunchRows) {
            slices.push_back({e, off, std::min<int32_t>(kLaunchRows, total_c - off)});
        }
    }

    struct LaunchPlan {
        size_t b0;
        int nb;
        int64_t rows, max_rows;
        int32_t tok_off, bnd_off;
    };
    std::vector<LaunchPlan> plans;
    plans.reserve((slices.size() + kStageExperts - 1) / kStageExperts + 2);
    int32_t tok_cur = 0, bnd_cur = 0;
    for (size_t b0 = 0; b0 < slices.size();) {
        int nb = 0;
        int64_t lrows = 0, max_rows = 0;
        while (b0 + (size_t) nb < slices.size() && nb < kStageExperts) {
            const int64_t c = slices[b0 + (size_t) nb].n;
            if (nb > 0 && lrows + c > kLaunchRows) break;
            lrows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        const int32_t tok_off = tok_cur, bnd_off = bnd_cur;
        int32_t ntok = 0;
        h_launch_bounds_[bnd_cur++] = 0;
        for (int q = 0; q < nb; ++q) {
            const UsedSlice& sl = slices[b0 + (size_t) q];
            const int32_t* ep = h_pairs_.data() + h_off_[(size_t) sl.e] + sl.off;
            for (int32_t j = 0; j < sl.n; ++j) {
                const int32_t p = ep[j];
                h_launch_pairs_[tok_cur] = p;
                h_launch_tok_[tok_cur++] = p / K;
                ++ntok;
            }
            h_launch_bounds_[bnd_cur++] = ntok;
        }
        plans.push_back({b0, nb, lrows, max_rows, tok_off, bnd_off});
        b0 += (size_t) nb;
    }

    // 9. Double-buffered async staging on copy_stream_ overlapped with MMQ on stream
    int launch_idx = 0;
    for (const LaunchPlan& lp : plans) {
        Stage& B = stage_[launch_idx++ & 1];
        if (!ck(cudaStreamWaitEvent(copy_stream_, B.done, 0), "wait B.done", err)) return false;

        std::vector<int> file_slots;
        for (int q = 0; q < lp.nb; ++q) {
            const int e = slices[lp.b0 + (size_t) q].e;
            const auto src = tier->locate(moe_l, e);
            if (!src.dev && !src.pinned) file_slots.push_back(q);
        }
        if (!file_slots.empty()) {
            if (!B.host && !halloc(B.host, (size_t) kStageExperts * max_blob_bytes_, "stage host", err))
                return false;
            if (!ck(cudaEventSynchronize(B.copied), "sync B.copied", err)) return false;
            std::atomic<size_t> next_idx{0};
            std::atomic<bool> read_ok{true};
            auto worker = [&] {
                for (;;) {
                    const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= file_slots.size()) break;
                    const int q = file_slots[i];
                    const int e = slices[lp.b0 + (size_t) q].e;
                    const uint64_t off = m_->pack().experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
                    if (!platform::pread_all(m_->fd(), B.host + (size_t) q * max_blob_bytes_, el.blob_bytes, off)) {
                        read_ok.store(false, std::memory_order_relaxed);
                        break;
                    }
                }
            };
            std::vector<std::thread> threads;
            const int nt = std::min<int>(kReadThreads, (int) file_slots.size());
            for (int i = 1; i < nt; ++i) threads.emplace_back(worker);
            worker();
            for (auto& t : threads) t.join();
            if (!read_ok.load(std::memory_order_relaxed)) {
                err = "bailingmoe3 prefill_moe: short read of expert blob from pack";
                return false;
            }
        }

        for (int q = 0; q < lp.nb; ++q) {
            const int e = slices[lp.b0 + (size_t) q].e;
            const auto src = tier->locate(moe_l, e);
            uint8_t* dst_gu = B.gu + (size_t) q * gu_stride;
            uint8_t* dst_d = B.down + (size_t) q * d_stride;
            if (src.dev) {
                cudaMemcpyAsync(dst_gu, src.dev, gu_copy_bytes, cudaMemcpyDeviceToDevice, copy_stream_);
                cudaMemcpyAsync(dst_d, src.dev + lay.down_off, d_copy_bytes, cudaMemcpyDeviceToDevice, copy_stream_);
            } else {
                const uint8_t* host_src = src.pinned ? src.pinned : (B.host + (size_t) q * max_blob_bytes_);
                cudaMemcpyAsync(dst_gu, host_src, gu_copy_bytes, cudaMemcpyHostToDevice, copy_stream_);
                cudaMemcpyAsync(dst_d, host_src + lay.down_off, d_copy_bytes, cudaMemcpyHostToDevice, copy_stream_);
            }
        }
        if (!ck(cudaEventRecord(B.copied, copy_stream_), "record B.copied", err)) return false;

        if (!ck(cudaStreamWaitEvent(stream, B.copied, 0), "wait B.copied", err)) return false;
        cudaMemcpyAsync(B.tok, h_launch_tok_ + lp.tok_off, (size_t) lp.rows * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(B.pairs, h_launch_pairs_ + lp.tok_off, (size_t) lp.rows * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(B.bounds, h_launch_bounds_ + lp.bnd_off, (size_t) (lp.nb + 1) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream);

        mmq::gather_q8(xq_all_, rows, B.tok, xq1_, lp.rows, H, stream);

        mmq::Product p;
        p.w = B.gu;
        p.type = el.gu_type;
        p.w_rows = 2 * (int64_t) F;
        p.w_cols = H;
        p.expert_bytes = gu_stride;
        p.n = lp.nb;
        p.xq = xq1_;
        p.bounds = B.bounds;
        p.ids = pair_ident_;
        p.total_rows = lp.rows;
        p.max_rows = lp.max_rows;
        p.dst = gu_;
        p.ld_dst = 2 * (int64_t) F;

        if (up_type == el.gu_type) {
            mmq_ctx.run(p, stream);
        } else {
            p.w_rows = F;
            mmq_ctx.run(p, stream);
            if (!same_mmq_ds_layout(el.gu_type, up_type)) {
                mmq::quantize(d_norm, B.tok, xq1_, up_type, H, H, lp.rows, stream);
            }
            p.w = B.gu + lay.up_off;
            p.type = up_type;
            p.dst = gu_ + F;
            mmq_ctx.run(p, stream);
        }

        swiglu_split_clamped_f32(gu_, h_, (int) lp.rows, F, exp_clamp, stream);
        mmq::quantize(h_, nullptr, xq2_, el.d_type, F, F, lp.rows, stream);

        mmq::Product d;
        d.w = B.down;
        d.type = el.d_type;
        d.w_rows = H;
        d.w_cols = F;
        d.expert_bytes = d_stride;
        d.n = lp.nb;
        d.xq = xq2_;
        d.bounds = B.bounds;
        d.ids = pair_ident_;
        d.total_rows = lp.rows;
        d.max_rows = lp.max_rows;
        d.dst = plan_out_;
        d.ld_dst = H;
        mmq_ctx.run(d, stream);

        moe_scatter_add_f32(plan_out_, B.pairs, d_weights, d_x, (int) lp.rows, K, H, stream);

        if (!ck(cudaEventRecord(B.done, stream), "record B.done", err)) return false;
    }

    // 10. Join CPU pool & scatter-add CPU rows into d_x
    cpu_guard.join();
    if (!cpu_pairs.empty()) {
        if (!ck(cudaEventSynchronize(ev_cpu_pairs_), "ev_cpu_pairs sync", err)) return false;
        std::memcpy(h_cpu_pairs_, cpu_pairs.data(), cpu_pairs.size() * sizeof(int32_t));
        for (size_t off = 0; off < cpu_pairs.size(); off += kLaunchRows) {
            const int take = (int) std::min<size_t>(kLaunchRows, cpu_pairs.size() - off);
            if (!ck(cudaMemcpyAsync(plan_out_, cpu_rows_ + off * (size_t) H,
                                    (size_t) take * (size_t) H * sizeof(float), cudaMemcpyHostToDevice, stream),
                    "cpu_rows h2d", err) ||
                !ck(cudaMemcpyAsync(stage_[0].pairs, h_cpu_pairs_ + off, (size_t) take * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream),
                    "cpu_pairs h2d", err))
                return false;
            moe_scatter_add_f32(plan_out_, stage_[0].pairs, d_weights, d_x, take, K, H, stream);
        }
        if (!ck(cudaEventRecord(ev_cpu_pairs_, stream), "record ev_cpu_pairs", err)) return false;
    }

    return true;
}

}  // namespace basalt::models::bailingmoe3
