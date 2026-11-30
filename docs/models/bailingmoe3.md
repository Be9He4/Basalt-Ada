# Ling-3.2-Air (`bailingmoe3`)

`bailingmoe3` implements inclusionAI's Ling-3.2-Air (124B total / 5.1B active parameters) in Basalt-Ada.

## Architecture Summary

- **Trunk:** 42 layers (`blk.0`..`blk.41`; `blk.42` is the MTP layer, separated into `mtp/*` sections by `tools/convert/convert.py`).
- **Attention:** 35 Kimi Delta Attention (KDA) linear layers (`head_count_kv == 0`) + 7 Gated Multi-Head Latent Attention (MLA) layers (`5, 11, 17, 23, 29, 35, 41`, `head_count_kv == 1`).
- **Feed-Forward / MoE:** 2 leading dense SwiGLU layers (`0, 1`, `n_ff = 6144`) + 40 MoE layers (`2..41`, `512` routed experts, `top_k = 8`, `n_group = 8`, `topk_group = 4`, `n_ff_exp = 768`, 1 shared expert `n_ff_shexp = 768`).
- **Mixed Expert Quantizations:** Per-layer gate/up/down quantizations (e.g. `IQ1_M` gate with `IQ2_XS` up/down, or `IQ2_S` with `IQ3_XXS`) are preserved in `experts.layout` and handled natively by `ExpertTier` and `native_expert_grouped`.
- **KV / State:** `--kv fp8` (default, FP8 MLA latent+rope cache) or `--kv fp16`. KDA layers keep fixed-size per-head recurrent state (`32 × 128 × 128` F32) and causal `conv1d` history (`~75 MiB` total across 35 layers) and support multi-turn checkpointing (`running_bytes` / `running_state`).

## Converting & Running

```powershell
# Convert a GGUF (e.g., bartowski/Ling-3.2-air-GGUF) to a .basalt pack
python tools/convert/convert.py --gguf models/gguf/Ling-3.2-air-IQ1_M.gguf --out models/Ling-3.2-air-IQ1_M.basalt

# Serve with OpenAI/Anthropic-compatible API
.\bin\basalt.exe serve models\Ling-3.2-air-IQ1_M.basalt --max-context 32768 --kv fp8
```

## Reusable Multi-Turn Benchmark (`tools/bench_multiturn.py`)

[tools/bench_multiturn.py](../../tools/bench_multiturn.py) benchmarks sequential multi-turn `GEN` requests inside a single persistent `basalt --serve` process, appending each turn's reply tokens and fresh prose tokens so Turn 2+ exercise exact live prefix reuse and KDA state checkpointing.

A background watchdog samples host RAM (`GlobalMemoryStatusEx` on Windows, `/proc/meminfo` on Linux), commit/swap headroom, and `nvidia-smi` (VRAM, GPU temperature, power) every 2 seconds and terminates the engine immediately if thresholds are breached.

```powershell
python tools/bench_multiturn.py `
  --model d:\Basalt-Ada\models\Ling-3.2-air-IQ1_M.basalt `
  --depths 4096,8192,16384,32768 `
  --decode-tokens 128 `
  --kv fp8 `
  --min-ram-gib 2.0 `
  --min-commit-gib 2.0 `
  --max-gpu-temp 85.0
```

Useful flags:
- `--depths`: comma-separated target context lengths (`4k,8k,16k,32k` or integer token counts).
- `--decode-tokens`: tokens generated per turn (default `128`).
- `--max-context`: override engine `--max-context` (defaults to `max(depths) + len(depths) * decode_tokens + 2048`).
- `--extra-arg`: forward additional flags to `basalt --serve` (repeatable, e.g. `--extra-arg=--vram-reserve-mib --extra-arg=700`).
- `--json-out`: write structured per-turn timings and health metrics to JSON.

## Baseline Multi-Turn Results (`Ling-3.2-air-IQ1_M.basalt`)

- **Commit:** `5b3f76de`
- **Hardware:** NVIDIA RTX 4070 SUPER (12 GiB VRAM, `sm_89`), AMD Ryzen 9 7900X (11 CPU pool workers), 32 GiB DDR5-6000
- **Model Split:** Dense GPU `2.35 GiB`, VRAM expert tier `7.22 GiB` (140 / 512 experts per layer, 27%), pinned RAM expert tier `12.49 GiB` (241 / 512 experts per layer), SSD `131 / 512` (1.3% of final lookups), `--kv fp8`, `--max-context 36864`

| Context | Reused | New Prefill | PP Time (ms) | PP (tok/s) | Decode Tokens | TG Time (ms) | TG (tok/s) | VRAM Hit % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 0 | 4096 | 35785.6 | 114.5 | 128 | 7954.5 | 16.1 | 79.4% |
| 8192 | 4223 | 3969 | 33011.7 | 120.2 | 128 | 11129.7 | 11.5 | 76.1% |
| 16384 | 8319 | 8065 | 87344.6 | 92.3 | 128 | 17963.1 | 7.1 | 74.7% |
| 32768 | 16511 | 16257 | 278163.0 | 58.4 | 128 | 32524.5 | 3.9 | 77.3% |

### System Health & Bottleneck Notes

- **Watchdog Telemetry:** `min_avail_ram=3.14 GiB`, `min_avail_commit=15.38 GiB`, `peak_vram=11904 MiB`, `peak_gpu_temp=68.4°C`, `peak_power=196.4 W`.
- **Context Scaling:** Decode latency scaled linearly at `~6.7 ms/tok` per 1k context (`62.1 ms` at 4k → `86.9 ms` at 8k → `140.3 ms` at 16k → `254.1 ms` at 32k) because the initial `mla_attend_kernel` launched 1 block per `(row, head)` (32 blocks total) and looped serially over the KV cache without FlashDecoding split-K.

## Phase 1 Results: Lossless Absorbed MLA Fast Paths (`Ling-3.2-air-IQ1_M.basalt`)

Phase 1 adds:
- Single-launch self-merging split-K MLA decode (`mla_attend_split_kernel` on `mqa_chunk.cuh`, `kMaxTotalSplits = 64`, 8 heads/block).
- `sm_89` FP16 Tensor-Core MLA prefill (`mla_attend_mma_kernel`, `mma.m16n8k16`).
- Batched per-head `wk_b`/`wv_b` projections (`heads_mm`, `prefill::mmq` for `wv_b` when `rows > 8`, `cublasGemmStridedBatchedEx` otherwise).
- Hoisted `native_quantize_q8_1` across shared-input decode projections (`linear_mm_q8`) and `reading=true` SSD-expert completion in `run_moe_layer`.

| Context | Reused | New Prefill | PP Time (ms) | PP (tok/s) | Decode Tokens | TG Time (ms) | TG (tok/s) | VRAM Hit % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 0 | 4096 | 27293.1 | 150.1 | 128 | 3970.7 | 32.2 | 75.3% |
| 8192 | 4223 | 3969 | 18210.6 | 217.9 | 128 | 3984.9 | 32.1 | 70.8% |
| 16384 | 8319 | 8065 | 38983.1 | 206.9 | 128 | 4296.9 | 29.8 | 72.5% |
| 32768 | 16511 | 16257 | 92577.3 | 175.6 | 128 | 4474.4 | 28.6 | 70.6% |

- **Watchdog Telemetry:** `min_avail_ram=2.08 GiB`, `min_avail_commit=13.36 GiB`, `peak_vram=11895 MiB`, `peak_gpu_temp=57.2°C`, `peak_power=123.3 W`.
- **Speedup vs Baseline (`5b3f76de`):** 32k decode jumped **7.33×** (`3.9 → 28.6 tok/s`, only `~0.12 ms/tok` per 1k context) and 32k prefill jumped **3.01×** (`58.4 → 175.6 tok/s`).

## Phase 2 Results: Batched MoE & Dense `prefill::mmq` (`Ling-3.2-air-IQ1_M.basalt`)

Phase 2 adds:
- `PrefillMoe` (`src/models/bailingmoe3/prefill_moe.{hpp,cpp}`): `kPrefillChunk = 1024`, CSR expert counting sort, single `mmq::quantize` + `mmq::gather_q8`, double-buffered async `copy_stream_` staging, native `IQ1_M`/`IQ2_XS` int8 Tensor-Core `prefill::mmq` (with mixed `up_type != gu_type` handling), parallel `pread_all` for SSD-only experts, and Ryzen CPU pool offload for low-multiplicity (`<= 4` rows) RAM experts.
- Single-matrix dense `prefill::mmq` (`n = 1`) in `linear_mm_raw` / `linear_mm_q8` with Q8_1 layout-aware activation reuse, attention/dense-FFN `kAttRows = 128` tiling, and dynamic `d_w16_` sizing.

| Context | Reused | New Prefill | PP Time (ms) | PP (tok/s) | Decode Tokens | TG Time (ms) | TG (tok/s) | VRAM Hit % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 0 | 4096 | 12322.6 | 332.4 | 128 | 4682.1 | 27.3 | 69.1% |
| 8192 | 4223 | 3969 | 10841.0 | 366.1 | 128 | 4658.7 | 27.5 | 71.4% |
| 16384 | 8319 | 8065 | 21121.3 | 381.8 | 128 | 4807.7 | 26.6 | 55.8% |
| 32768 | 16511 | 16257 | 38107.5 | 426.6 | 128 | 4308.7 | 29.7 | 85.5% |

- **Watchdog Telemetry:** `min_avail_ram=4.55 GiB`, `min_avail_commit=15.36 GiB`, `peak_vram=11615 MiB`, `peak_gpu_temp=56.2°C`, `peak_power=128.6 W`.
- **Speedup vs Baseline (`5b3f76de`):** 32k prefill jumped **7.30×** (`58.4 → 426.6 tok/s`), 16k prefill **4.14×** (`92.3 → 381.8 tok/s`), 8k prefill **3.05×** (`120.2 → 366.1 tok/s`), 4k prefill **2.90×** (`114.5 → 332.4 tok/s`).

## Phase 4 Results: KDA `sm_89` Split-Row Recurrence, Tiled Conv1d & Decode Fusion (`Ling-3.2-air-IQ1_M.basalt`)

Phase 4 adds:
- Single-launch fused decode KDA (`kda_decode_fused_f32`: `32 × 512` threads, `RG=4`, `s[32]` in registers — replacing 6 kernel launches per layer with 1 across all 35 KDA layers).
- 128-block split-row + column-tiled KDA recurrence (`kda_recurrent_split_kernel`: `grid = (n_heads, 4)`, `col[32]` in registers, eliminating `col[128]` register spilling across all 56 `sm_89` SMs).
- Race-free 2-step tiled `conv1d` (`kda_conv1d_silu_tiled_kernel` + `kda_conv1d_shift_hist_kernel`) for `rows > 8`.
- *(Note: Phase 3 `DecodeMoe` + CUDA graphs was A/B profiled and rolled back because ~24% SSD-backed experts on 32 GiB Windows RAM made it net negative: `51.5 ms/tok` vs `42.8 ms/tok`.)*

| Context | Reused | New Prefill | PP Time (ms) | PP (tok/s) | Decode Tokens | TG Time (ms) | TG (tok/s) | VRAM Hit % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 0 | 4096 | 7656.7 | 535.0 | 128 | 5012.4 | 25.5 | 51.2% |
| 8192 | 4223 | 3969 | 6776.2 | 585.7 | 128 | 4910.3 | 26.1 | 49.8% |
| 16384 | 8319 | 8065 | 12536.0 | 643.3 | 128 | 4467.0 | 28.7 | 58.3% |
| 32768 | 16511 | 16257 | 26764.6 | 607.4 | 128 | 4463.3 | 28.7 | 61.2% |

- **Watchdog Telemetry:** `min_avail_ram=4.03 GiB`, `min_avail_commit=13.64 GiB`, `peak_vram=11577 MiB`, `peak_gpu_temp=59.2°C`, `peak_power=137.4 W`.
- **Speedup vs Phase 2 / Baseline:** Prefill jumped **+42% to +68%** over Phase 2 (`332–427 → 535–643 tok/s`, **10.4×** baseline at 32k). Decode at matched VRAM hit improved ~8% (`28.7 tok/s` at 58.3% hit vs `26.6 tok/s` at 55.8% hit, **7.4×** baseline at 32k).

### Phase 5 — Opt-in Dynamic MLA-ZHA Leaves (`BASALT_BM3_ZHA`)

For 128k–262k context on 12 GiB VRAM, exact `--kv fp8` across all 7 MLA layers takes `1,008 MiB` VRAM at 262k. Phase 5 adds opt-in **Dynamic MLA-ZHA Leaves**:
- **Calibration (`tools/calibrate_zha_mla.py`):** extracts `blk.{l}.attn_k_b.weight` for the 7 MLA layers (`5,11,17,23,29,35,41`), computes SVD reference vectors in `c_KV` space, and writes a `.zhar` profile (pre-calibrated: [ling-3.2-air-mla.zhar](file:///d:/Basalt-Ada/data/profiles/ling-3.2-air-mla.zhar)).
- **Dynamic Host Leaves + VRAM Pool (`zha_mla.cu`, `zha_mla_state.cpp`):** stores compressed FP8 leaves (`576` B/tok/layer) in dynamically growing 64k pinned host steps (`252 MiB` at ≤64k → `504 MiB` at 128k → `1,008 MiB` at 262k), keeps a `1,728`-row VRAM ring + `384`-chunk clock-cache pool + dynamic `1,024`-chunk VRAM summaries (`~192 MiB` VRAM at 262k, saving `~816 MiB` vs exact FP8) with VMM demand-mapped prompt scoring scratch (`0 MiB` during decode).
- **Opt-in Environment Variables:**
  - `BASALT_BM3_ZHA=d:\Basalt-Ada\data\profiles\ling-3.2-air-mla.zhar`
  - Tunables: `BASALT_BM3_ZHA_BUDGET` (default `0.16`), `BASALT_BM3_ZHA_MAX` (`256`), `BASALT_BM3_ZHA_POOL` (`384`), `BASALT_BM3_ZHA_RECENT` (`1024`), `BASALT_BM3_ZHA_STICK` (`1.0`).

**32k Needle-in-a-Haystack Parity:**
- Prompt: 32,768 tokens with secret passkey `849271` at token ~2,000 (far-chunk region, outside the 1,024-token recent window).
- Both **Exact FP8** and **MLA-ZHA** produced token-for-token identical output: `' 849271.\n\nThe secret vault code is 849271.<|role_end|>'`.

**4k–32k Multi-Turn (`BASALT_BM3_ZHA`, `--decode-tokens 128 --kv fp8`):**

| Context | Reused | New Prefill | PP Time (ms) | PP (tok/s) | Decode Tokens | TG Time (ms) | TG (tok/s) | VRAM Hit % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 0 | 4096 | 7391.0 | 554.2 | 128 | 5197.2 | 24.6 | 44.0% |
| 8192 | 4223 | 3969 | 6883.5 | 576.6 | 128 | 4431.2 | 28.9 | 53.5% |
| 16384 | 8319 | 8065 | 12983.9 | 621.2 | 128 | 4236.7 | 30.2 | 61.1% |
| 32768 | 16511 | 16257 | 27093.3 | 600.0 | 128 | 4287.7 | 29.9 | 62.3% |

- **Watchdog Telemetry:** `min_avail_ram=4.15 GiB`, `min_avail_commit=14.37 GiB`, `peak_vram=11566 MiB`, `peak_gpu_temp=54.9°C`, `peak_power=138.4 W`.

**32k–128k Long-Context Multi-Turn (`BASALT_BM3_ZHA`, `--max-context 262144 --decode-tokens 64 --kv fp8`, 260k skipped for wall-clock time):**

| Context | Reused | New Prefill | PP Time (ms) | PP (tok/s) | Decode Tokens | TG Time (ms) | TG (tok/s) | VRAM Hit % | Free RAM | VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32768 | 0 | 32768 | 64379.9 | 509.0 | 64 | 2777.6 | 23.0 | 35.2% | 4.25 GiB | 11470 MiB |
| 65536 | 32831 | 32705 | 72826.3 | 449.1 | 64 | 2794.0 | 22.9 | 43.9% | 3.99 GiB | 11449 MiB |
| 131072 | 65599 | 65473 | 171851.2 | 381.0 | 64 | 2778.9 | 23.0 | 63.7% | 3.99 GiB | 11479 MiB |

### Phase 6 — Prompt-Workspace VRAM Loan via `ExpertTier`

Phase 6 moves `~277.5 MiB` of prefill-only VRAM (`PrefillMoe` device buffers + `kPrefillChunk=1024` / `kAttRows=128` activation & MMQ buffers + ZHA VMM prompt scratch) out of permanent `BailingMoe3Session::init()` into a demand-allocated prompt workspace (`acquire_prompt()` / `release_prompt()`):
- **During decode (`rows <= 8`):** only `dec_bufs_` (`~5.5 MiB`) is resident; `ExpertTier::reclaim(true)` + `grow()` fills the freed `~277.5 MiB` with extra VRAM expert slots.
- **During prefill (`rows > 8`):** `ExpertTier::shrink()` (and segmented `lend()` when `partial_lend()` is active) releases the borrowed slots cleanly before `prompt_bufs_` + `PrefillMoe` device buffers are allocated, while preserving `kCardSpare = 512 MiB` safety margin.

**4k–32k Multi-Turn (Exact FP8, `--decode-tokens 128 --kv fp8`):**

| Context | Reused | New Prefill | PP Time (ms) | PP (tok/s) | Decode Tokens | TG Time (ms) | TG (tok/s) | VRAM Hit % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 0 | 4096 | 7304.9 | 560.7 | 128 | 4696.7 | 27.3 | 51.9% |
| 8192 | 4223 | 3969 | 6831.4 | 581.0 | 128 | 4798.6 | 26.7 | 49.5% |
| 16384 | 8319 | 8065 | 12658.7 | 637.1 | 128 | 4330.9 | 29.6 | 58.3% |
| 32768 | 16511 | 16257 | 30066.7 | 540.7 | 128 | 4230.1 | **30.3** | 63.0% |

- **Watchdog Telemetry (Exact FP8):** `min_avail_ram=4.03 GiB`, `min_avail_commit=14.06 GiB`, `peak_vram=11553 MiB`, `peak_gpu_temp=58.2°C`, `peak_power=132.5 W`.

**4k–32k Multi-Turn (`BASALT_BM3_ZHA`, `--decode-tokens 128 --kv fp8`):**

| Context | Reused | New Prefill | PP Time (ms) | PP (tok/s) | Decode Tokens | TG Time (ms) | TG (tok/s) | VRAM Hit % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 0 | 4096 | 7157.0 | 572.3 | 128 | 4003.7 | **32.0** | 72.6% |
| 8192 | 4223 | 3969 | 6828.3 | 581.3 | 128 | 3822.0 | **33.5** | 78.3% |
| 16384 | 8319 | 8065 | 13971.3 | 577.3 | 128 | 4697.0 | 27.3 | 52.7% |
| 32768 | 16511 | 16257 | 36084.2 | 450.5 | 128 | 4463.8 | 28.7 | 59.5% |

- **Watchdog Telemetry (MLA-ZHA):** `min_avail_ram=3.39 GiB`, `min_avail_commit=13.22 GiB`, `peak_vram=11614 MiB`, `peak_gpu_temp=54.7°C`, `peak_power=133.9 W`.

### Phase 7 — Lossy Routing (`--route-prior` / `--route-tail-skip` with `ResidentTabs`)

Wired `ExpertTier::publish_held()` + `held_tabs()` into `group_router_select_f32()` and `kernels::route_tail_skip()` for decode windows (`rows <= 8`), replacing the unwired `nullptr` placeholder.

**4k–32k Multi-Turn (`BASALT_BM3_ZHA` + `--route-prior 0.08 --decode-tokens 128 --kv fp8`):**

| Context | Reused | New Prefill | PP Time (ms) | PP (tok/s) | Decode Tokens | TG Time (ms) | TG (tok/s) | VRAM Hit % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 0 | 4096 | 10968.3 | 373.4 | 128 | 3887.9 | 32.9 | **97.4%** |
| 8192 | 4223 | 3969 | 12515.9 | 317.1 | 128 | 3484.0 | **36.7** | **98.6%** |
| 16384 | 8319 | 8065 | 24491.0 | 329.3 | 128 | 3839.4 | 33.3 | **95.9%** |
| 32768 | 16511 | 16257 | 51294.2 | 316.9 | 128 | 3955.4 | 32.4 | **97.4%** |

- **Watchdog Telemetry:** `min_avail_ram=4.06 GiB`, `min_avail_commit=13.60 GiB`, `peak_vram=11616 MiB`, `peak_gpu_temp=51.8°C`, `peak_power=105.7 W`.

### Phase 8 — Native 1-Layer MTP Speculative Decoding (`--spec`)

`Ling-3.2-Air` ships a 1-layer native Multi-Token Prediction (`blk.42`, MLA + 512 Q4_0 experts) block:
- **Converter (`tools/convert/convert.py`):** preserves quantized non-expert `blk.42.*` tensors in `mtp/gguf` + `meta["mtp"]["tensors"]` alongside `mtp/dense` (F32 norms/biases/router) and `mtp/experts` (`1.58 GiB` Q4_0 routed experts); supports in-place patching via `--into PACK.basalt --mtp-gguf SOURCE.gguf --undo-dir DIR`.
- **Engine (`src/models/bailingmoe3/`):**
  - Non-mutating KDA verification (`kda_conv1d_silu_w_f32(..., commit=false)` / `kda_recurrent_f32(..., commit=false)`) + `kda_commit_window_f32()` rollback/commit in `settle()` and `decode_kept()`.
  - GPU-resident dense `blk.42` weights (`32.4 MiB`) + `1.58 GiB` RAM `mtp/experts` with LRU GPU expert cache (`--draft-experts`, default `32`, tested at `64`), pinned `26.5 MiB` host bounce buffer with hit-first pipelining and direct-to-victim promotion, KV-only fast path for prefill/settle, and post-`output_norm` / post-`layer_output_norm` hidden-state chaining.

**4k–32k Multi-Turn (`BASALT_BM3_ZHA` + `--route-prior 0.08 --draft-experts 64 --decode-tokens 128 --kv fp8`):**

| Mode | 4k PP / TG | 8k PP / TG | 16k PP / TG | 32k PP / TG | Peak VRAM / Min RAM |
|---|---:|---:|---:|---:|---|
| `--spec 3` | 375.0 / **53.3** | 368.2 / **46.2** | 350.3 / **53.6** | 330.6 / **46.0** | `11858 MiB` / `5.09 GiB` |
| `--spec 4` | **417.9** / **83.7** | **422.8** / **45.3** | **469.9** / **47.6** | **418.2** / **44.5** | `11821 MiB` / `5.03 GiB` |

- **Speedup vs Phase 7 (`--spec 0`, `32.4–36.7 tok/s`):** **+26% to +154% TG** (`peak_gpu_temp=54.1°C`).

### Phase 9 — Native Vision (`--vision`) & M-RoPE

`Ling-3.2-Air` (`BailingMoeV3VL`) uses a 27-layer `qwen3_moe_vit` vision tower (`hidden=1152`, `ffn=4304`, `heads=16`, `patch=16`, `merge=2`) with a `ling3vl` projector (`mm.input_norm` + `4608 -> 2560` GELU-erf + `2560 -> 2560`):
- **Pack & Converter (`tools/convert/arch/bailingmoe3.py`, `tools/convert/convert.py`):** bundles the projector GGUF as `vision/mmproj` via `--into PACK.basalt --mmproj FILE.gguf --undo-dir DIR`.
- **Encoder (`src/vision/encoder_cuda.cu`):** adds `ling3vl` merger dimensions and F16-to-BF16/F32 weight staging alongside dynamic VRAM borrowing from `ExpertTier` (`shrink` / `lend` / `reclaim` / `grow`).
- **M-RoPE (`mla.cu`, `zha_mla.cu`, `session.cpp`):** implements `[24 H/W interleaved, 8 T]` 3D rotary positions (`rope.dimension_sections = [8, 12, 12, 0]`) across both exact and MLA-ZHA KV paths plus `rope_delta_` tracking for post-image text and MTP, and sets `in_engine_vision = True` in [serve/models/bailingmoe3.py](file:///d:/Basalt-Ada/serve/models/bailingmoe3.py).
- **Verification:** `bailingmoe3_kernels_parity` (`41/41`, including `mla_mrope_3d_parity: max_err=3.8e-7`), `bailingmoe3_meta_test`, `bailingmoe3_math_test`, and end-to-end `--vision --spec 3 --draft-experts 64 --route-prior 0.08` on a synthetic 256×256 PNG (encoded 64 rows in `305 ms`, accurately identifying `"A red circle on the left"` and `"A blue square on the right"`).




