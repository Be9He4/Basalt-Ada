// include/basalt/core/gpu_mem_info.hpp - the current device's free and total memory, as a plan may spend it.
//
// Header-only, like device_copy.hpp; the host's available memory comes from `platform`.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace basalt::core {

/// Whether the current device is an integrated GPU (cudaDevAttrIntegrated); false when the runtime cannot say.
inline bool current_device_integrated() {
    if (!any_integrated_device()) return false;
    int d = 0, integrated = 0;
    if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, d) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return integrated != 0;
}

/// cudaMemGetInfo, with an integrated GPU's free memory as the host's MemAvailable (at most the total),
/// and on Windows WDDM discrete GPUs capped by DXGI LOCAL (Budget - CurrentUsage) to prevent silent shared-RAM paging.
inline cudaError_t gpu_mem_info(size_t* free_bytes, size_t* total_bytes) {
    const cudaError_t e = cudaMemGetInfo(free_bytes, total_bytes);
    if (e != cudaSuccess) return e;
    if (current_device_integrated()) {
        *free_bytes = std::min(*total_bytes, std::max<size_t>(*free_bytes, (size_t) basalt::platform::available_memory()));
        return e;
    }
#if defined(_WIN32)
    static const bool wddm_budget_on = [] {
        const char* v = std::getenv("BASALT_WDDM_BUDGET");
        return !(v && v[0] == '0');
    }();
    if (wddm_budget_on && free_bytes) {
        struct LuidEntry {
            std::atomic<int> state{0};  // 0=unchecked, 1=init, 2=ready, -1=none
            char luid[8]{};
            uint32_t mask = 0;
        };
        static std::array<LuidEntry, 64> luids;
        int d = 0;
        if (cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < 64) {
            LuidEntry& ent = luids[(size_t) d];
            int st = ent.state.load(std::memory_order_acquire);
            if (st == 0) {
                int expected = 0;
                if (ent.state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
                    cudaDeviceProp p{};
                    if (cudaGetDeviceProperties(&p, d) == cudaSuccess && p.luidDeviceNodeMask != 0) {
                        std::memcpy(ent.luid, p.luid, sizeof(ent.luid));
                        ent.mask = (uint32_t) p.luidDeviceNodeMask;
                        ent.state.store(2, std::memory_order_release);
                    } else {
                        (void) cudaGetLastError();
                        ent.state.store(-1, std::memory_order_release);
                    }
                }
                while ((st = ent.state.load(std::memory_order_acquire)) == 1) {}
            }
            if (st == 2) {
                uint64_t dxgi_free = 0;
                if (basalt::platform::gpu_local_free_budget(ent.luid, ent.mask, dxgi_free)) {
                    *free_bytes = std::min<size_t>(*free_bytes, (size_t) dxgi_free);
                }
            }
        }
    }
#endif
    return e;
}

}  // namespace basalt::core
