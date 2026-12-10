# Basalt-Ada Code Review Style Guide

Review pull requests against `AGENTS.md` and `CONTRIBUTING.md`, keeping in mind that **Basalt-Ada** supports NVIDIA Ada Lovelace (`sm_89`) alongside Blackwell (`sm_120`, `sm_121`).

## 1. CUDA Architecture Guards & Compatibility
- **`sm_89` (Ada) safety:** Flag any unguarded `sm_90+`, `sm_100+`, or `sm_120+` PTX/intrinsics (e.g., TMA `cp.async.bulk*`, thread-block clusters, `mul.rn.bf16x2`, `cvt.rn.*.e2m1x2`, `griddepcontrol.*`, FP4 block-scaled tensor cores) in code compiled for `sm_89`.
- **Native `sm_89` vs `< sm_89`:** `cvt.rn.f16x2.e4m3x2` is supported on `sm_89+` (PTX 8.1); any code targeting `< sm_89` (e.g. `sm_86`) must guard it or provide a software fallback.
- **FP16/BF16 overflow & underflow:** On `sm_89` paths that convert FP32 activations to FP16 before Tensor Core MMA, check for extreme-magnitude handling (`NaN` on `> 65504`, underflow on `< 6e-8`) and ensure per-row scaling (`gs`) is applied consistently.
- **Optional peer tiers:** Build options for non-native peer GPUs (e.g., `-DPEER_ADA=ON`, `-DPEER_AMPERE=ON`) must default to `OFF` and must not alter or regress the primary `sm_89` / `sm_120` fast path.

## 2. Build & Kernel Structure
- **No `.cu` including `.cu`:** Flag any new `#include "*.cu"` not listed in `tools/cu_includes.allow` (`tools/check_cu_includes.sh` enforces this).
- **No slow translation units:** Large template/variant kernels should be split across `.cu` files behind getters rather than bloated into a single TU.
- **Kernel style:** Prefer `__device__` stage functions taking block/warp indices with thin `__global__` wrappers. Never use `cp.async.bulk.shared::cluster`.
- **Platform neutrality:** Flag raw OS calls or OS/compiler `#ifdef`s in engine code outside the platform layer.

## 3. Engine & Server Rules
- **Logging:** Engine stderr output must go through `include/basalt/log.hpp` (`basalt::log::info`, `warn`, `error`), not raw `stderr` / `fprintf(stderr, ...)`.
- **No env-var knobs or run scripts:** Settings belong in CLI flags or config, not environment variables. Do not ship `.sh`, `.bat`, or `.ps1` run wrappers (checks under `tools/` excepted).
- **One fast path & no dead code:** Flag redundant runtime kernel-selection flags, compatibility shims, or unused code.
- **Decode first:** Prefill optimizations must not regress decode latency or throughput.
- **Model layering:** Shared code must stay model-agnostic; model-specific logic belongs under `src/models/<model>/`.
- **Stateless comments:** Comments should briefly explain *what* and *why*—flag hardware names, dates, or benchmark numbers in code comments.

## 4. Verification & Evidence
- **Kernel changes:** Expect a parity test (vs existing Basalt kernel and double-precision CPU reference) plus microbench and `basalt-bench` numbers with GPU power limit stated.
- **Numeric/quantization changes:** Require quality-suite metrics (mean KLD, top-1 agreement, PPL ratio) rather than smoke-test claims alone.
- **CTest skips:** Tests that exercise `sm_90+`-only hardware features (TMA, clusters) should cleanly return `77` (SKIP) on `sm_89` instead of failing.
