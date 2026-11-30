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
