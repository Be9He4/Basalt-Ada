"""Multi-turn context prefill & decode benchmark for Basalt packs (`--serve` live prefix reuse).

Runs sequential `GEN` requests at increasing context depths (default: 4096, 8192, 16384, 32768)
within a single persistent `basalt --serve` process, appending each turn's generated tokens and
fresh prose tokens so Turn 2+ exercise exact live-session/checkpoint prefix reuse. Includes a
2-second system health watchdog (RAM, commit/swap, GPU temperature, driver responsiveness) that
terminates the engine immediately if thresholds are breached.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
from model_file import ModelFile  # noqa: E402


class _MEM(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _sample_host_mem() -> tuple[float, float, int, float]:
    """Return (avail_ram_gib, total_ram_gib, mem_load_pct, avail_commit_gib)."""
    G = 1 << 30
    if sys.platform == "win32":
        m = _MEM()
        m.dwLength = ctypes.sizeof(_MEM)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / G, m.ullTotalPhys / G, int(m.dwMemoryLoad), m.ullAvailPageFile / G
    info: dict[str, int] = {}
    try:
        for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            parts = v.strip().split()
            if parts:
                info[k] = int(parts[0]) * 1024
    except OSError:
        return 0.0, 0.0, 0, 0.0
    total = info.get("MemTotal", 0)
    avail = info.get("MemAvailable", info.get("MemFree", 0))
    commit_avail = avail + info.get("SwapFree", 0)
    load = int(100 * (total - avail) / total) if total > 0 else 0
    return avail / G, total / G, load, commit_avail / G


def sample_health() -> dict:
    avail_ram, total_ram, mem_load, avail_commit = _sample_host_mem()
    out = {
        "avail_ram_gib": avail_ram,
        "total_ram_gib": total_ram,
        "mem_load_pct": mem_load,
        "avail_commit_gib": avail_commit,
        "gpu_ok": False,
        "gpu_temp": 0.0,
        "gpu_util": 0.0,
        "vram_used_mib": 0.0,
        "vram_free_mib": 0.0,
        "power_w": 0.0,
    }
    try:
        cp = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.free,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if cp.returncode == 0 and cp.stdout.strip():
            parts = [float(x.strip()) for x in cp.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 5:
                out.update(
                    {
                        "gpu_ok": True,
                        "gpu_temp": parts[0],
                        "gpu_util": parts[1],
                        "vram_used_mib": parts[2],
                        "vram_free_mib": parts[3],
                        "power_w": parts[4],
                    }
                )
    except Exception:
        pass
    return out


def format_health(h: dict) -> str:
    gpu_s = (
        f"VRAM={h['vram_used_mib']:.0f}/{h['vram_used_mib'] + h['vram_free_mib']:.0f} MiB, "
        f"GPU={h['gpu_temp']:.1f}C, {h['power_w']:.1f}W"
        if h["gpu_ok"]
        else "GPU=UNAVAILABLE"
    )
    return (
        f"RAM={h['avail_ram_gib']:.2f}/{h['total_ram_gib']:.2f} GiB free ({h['mem_load_pct']}%), "
        f"CommitFree={h['avail_commit_gib']:.2f} GiB, {gpu_s}"
    )


def parse_depth(s: str) -> int:
    s = s.strip().lower()
    if s.endswith("k"):
        return int(float(s[:-1]) * 1024)
    return int(s)


def build_token_pool(vocab: dict[str, int], need: int, corpus_file: pathlib.Path | None) -> list[int]:
    texts: list[str] = []
    if corpus_file is not None:
        texts.append(corpus_file.read_text(encoding="utf-8", errors="ignore"))
    else:
        for p in [REPO / "README.md", REPO / "CONTRIBUTING.md", *sorted((REPO / "docs").rglob("*.md"))]:
            try:
                texts.append(p.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                pass
    corpus = "\n".join(texts)
    pieces = re.findall(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]", corpus)
    base_ids: list[int] = []
    for w in pieces:
        tid = vocab.get("Ġ" + w)
        if tid is None:
            tid = vocab.get(w)
        if tid is not None:
            base_ids.append(int(tid))
        if len(base_ids) >= need:
            break
    if not base_ids:
        raise RuntimeError("Failed to build token pool from tokenizer/vocab.json")
    pool: list[int] = []
    while len(pool) < need:
        pool.extend(base_ids)
    return pool[:need]


def default_engine() -> pathlib.Path:
    name = "basalt.exe" if sys.platform == "win32" else "basalt"
    return REPO / "bin" / name


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark multi-turn prefill and decode speeds via basalt --serve.")
    p.add_argument("--model", required=True, type=pathlib.Path, help="Path to .basalt model file")
    p.add_argument("--engine", type=pathlib.Path, default=default_engine(), help="Path to basalt binary")
    p.add_argument("--depths", default="4096,8192,16384,32768", help="Comma-separated context depths (e.g. 4k,8k,16k,32k)")
    p.add_argument("--decode-tokens", type=int, default=128, help="Tokens to generate per turn (default 128)")
    p.add_argument("--max-context", type=int, default=0, help="Engine --max-context (default: auto from max depth)")
    p.add_argument("--kv", default="fp8", help="Engine --kv cache mode (default: fp8)")
    p.add_argument("--corpus", type=pathlib.Path, default=None, help="Optional text file to build prompt tokens from")
    p.add_argument("--min-ram-gib", type=float, default=2.0, help="Watchdog abort below this free RAM GiB (default 2.0)")
    p.add_argument("--min-commit-gib", type=float, default=2.0, help="Watchdog abort below this free commit GiB (default 2.0)")
    p.add_argument("--max-gpu-temp", type=float, default=85.0, help="Watchdog abort at or above GPU temp C (default 85.0)")
    p.add_argument("--extra-arg", action="append", default=[], help="Extra engine flag forwarded to basalt --serve")
    p.add_argument("--json-out", type=pathlib.Path, default=None, help="Optional path to write JSON results")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    depths = sorted(parse_depth(x) for x in args.depths.split(",") if x.strip())
    if not depths:
        print("ERROR: no depths given", file=sys.stderr)
        return 2
    max_ctx = args.max_context or (max(depths) + len(depths) * args.decode_tokens + 2048)

    mf = ModelFile(str(args.model))
    vocab = json.loads(mf.read("tokenizer/vocab.json"))
    pool = build_token_pool(vocab, max(depths) + 1024, args.corpus)
    pool_pos = 0

    def take_tokens(n: int) -> list[int]:
        nonlocal pool_pos
        out = pool[pool_pos : pool_pos + n]
        pool_pos += n
        return out

    fd, log_path = tempfile.mkstemp(prefix="basalt_multiturn_", suffix=".log")
    os.close(fd)
    stderr_log = pathlib.Path(log_path)

    cmd = [
        str(args.engine),
        "--serve",
        "--model",
        str(args.model),
        "--max-context",
        str(max_ctx),
        "--kv",
        args.kv,
        *args.extra_arg,
    ]

    with open(stderr_log, "w", encoding="utf-8") as err_f:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err_f,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=str(REPO),
        )

        stop_wd = threading.Event()
        abort_reason: list[str] = []
        stats = {
            "min_ram_gib": 999.0,
            "min_commit_gib": 999.0,
            "peak_vram_mib": 0.0,
            "peak_temp_c": 0.0,
            "peak_power_w": 0.0,
        }

        def watchdog() -> None:
            low_ram_streak = 0
            gpu_fail_streak = 0
            while not stop_wd.is_set() and proc.poll() is None:
                h = sample_health()
                stats["min_ram_gib"] = min(stats["min_ram_gib"], h["avail_ram_gib"])
                stats["min_commit_gib"] = min(stats["min_commit_gib"], h["avail_commit_gib"])
                if h["gpu_ok"]:
                    gpu_fail_streak = 0
                    stats["peak_vram_mib"] = max(stats["peak_vram_mib"], h["vram_used_mib"])
                    stats["peak_temp_c"] = max(stats["peak_temp_c"], h["gpu_temp"])
                    stats["peak_power_w"] = max(stats["peak_power_w"], h["power_w"])
                else:
                    gpu_fail_streak += 1

                low_ram_streak = low_ram_streak + 1 if h["avail_ram_gib"] < args.min_ram_gib else 0
                reason = None
                if low_ram_streak >= 2:
                    reason = f"Available RAM < {args.min_ram_gib:.1f} GiB for 2 samples ({h['avail_ram_gib']:.2f} GiB)"
                elif h["avail_commit_gib"] < args.min_commit_gib:
                    reason = f"Available commit < {args.min_commit_gib:.1f} GiB ({h['avail_commit_gib']:.2f} GiB)"
                elif h["gpu_ok"] and h["gpu_temp"] >= args.max_gpu_temp:
                    reason = f"GPU temp >= {args.max_gpu_temp:.1f}C ({h['gpu_temp']:.1f}C)"
                elif gpu_fail_streak >= 2:
                    reason = "nvidia-smi failed/timed out twice in a row"

                if reason:
                    abort_reason.append(f"{reason} | {format_health(h)}")
                    try:
                        proc.terminate()
                        proc.wait(timeout=3)
                    except Exception:
                        proc.kill()
                    return
                stop_wd.wait(2.0)

        wd = threading.Thread(target=watchdog, daemon=True)
        wd.start()

        results = []
        try:
            assert proc.stdin is not None and proc.stdout is not None
            while True:
                line = proc.stdout.readline()
                if not line:
                    if abort_reason:
                        print("WATCHDOG ABORT:", abort_reason[0], file=sys.stderr)
                        return 2
                    print("ERROR: engine exited before READY", file=sys.stderr)
                    return 1
                line = line.strip()
                if line.startswith("READY"):
                    print(f"READY | {format_health(sample_health())}", flush=True)
                    break
                if line.startswith("ERR"):
                    print("ERROR:", line, file=sys.stderr)
                    return 1

            conv: list[int] = []
            for turn_idx, target_ctx in enumerate(depths, 1):
                need_new = target_ctx - len(conv)
                if need_new <= 0:
                    raise RuntimeError(f"Turn {turn_idx} depth {target_ctx} <= current conv length {len(conv)}")
                conv.extend(take_tokens(need_new))

                proc.stdin.write(f"GEN {args.decode_tokens} {','.join(map(str, conv))}\n")
                proc.stdin.flush()

                gen_ids: list[int] = []
                done_parts: list[str] = []
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        if abort_reason:
                            print(f"WATCHDOG ABORT during turn {turn_idx}: {abort_reason[0]}", file=sys.stderr)
                            return 2
                        print(f"ERROR: EOF during turn {turn_idx}", file=sys.stderr)
                        return 1
                    line = line.strip()
                    if line.startswith("T "):
                        gen_ids.append(int(line[2:]))
                    elif line.startswith("DONE "):
                        done_parts = line.split()
                        break
                    elif line.startswith("ERR"):
                        print(f"ERROR turn {turn_idx}: {line}", file=sys.stderr)
                        proc.stdin.write("QUIT\n")
                        proc.stdin.flush()
                        return 1

                gen_n = int(done_parts[1])
                prompt_n = int(done_parts[2])
                prompt_ms = float(done_parts[3])
                decode_ms = float(done_parts[4])
                finish = done_parts[5]
                reused = int(done_parts[8])
                hits = int(done_parts[9])
                lookups = int(done_parts[10])

                if turn_idx > 1 and reused <= 0:
                    print(f"ERROR turn {turn_idx}: expected reused > 0, got {reused}", file=sys.stderr)
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    return 1

                new_pp = prompt_n - reused
                pp_tps = (new_pp / (prompt_ms / 1000.0)) if prompt_ms > 0 else 0.0
                tg_tps = (gen_n / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0
                hit_pct = (100.0 * hits / lookups) if lookups > 0 else 0.0
                results.append(
                    {
                        "context": target_ctx,
                        "reused": reused,
                        "new_prefill": new_pp,
                        "prompt_ms": prompt_ms,
                        "pp_tps": pp_tps,
                        "decode_tokens": gen_n,
                        "decode_ms": decode_ms,
                        "tg_tps": tg_tps,
                        "vram_hit_pct": hit_pct,
                        "finish": finish,
                    }
                )
                print(
                    f"Turn {turn_idx} ({target_ctx}): reused={reused} new_pp={new_pp} "
                    f"pp={prompt_ms:.1f}ms ({pp_tps:.1f} tok/s) | "
                    f"tg={gen_n} in {decode_ms:.1f}ms ({tg_tps:.1f} tok/s) | "
                    f"vram_hit={hit_pct:.1f}% finish={finish} | {format_health(sample_health())}",
                    flush=True,
                )
                conv.extend(gen_ids)

            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=30)
        finally:
            stop_wd.set()
            wd.join(timeout=3)
            try:
                stderr_log.unlink(missing_ok=True)
            except OSError:
                pass

    print("\n--- HEALTH SUMMARY ---")
    print(
        f"min_avail_ram={stats['min_ram_gib']:.2f} GiB | min_avail_commit={stats['min_commit_gib']:.2f} GiB | "
        f"peak_vram={stats['peak_vram_mib']:.0f} MiB | peak_gpu_temp={stats['peak_temp_c']:.1f}C | "
        f"peak_power={stats['peak_power_w']:.1f}W"
    )
    print("\n| Context | Reused | New Prefill | PP Time (ms) | PP (tok/s) | Decode Tokens | TG Time (ms) | TG (tok/s) | VRAM Hit % |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        print(
            f"| {r['context']} | {r['reused']} | {r['new_prefill']} | {r['prompt_ms']:.1f} | "
            f"{r['pp_tps']:.1f} | {r['decode_tokens']} | {r['decode_ms']:.1f} | {r['tg_tps']:.1f} | "
            f"{r['vram_hit_pct']:.1f}% |"
        )

    if args.json_out is not None:
        args.json_out.write_text(json.dumps({"results": results, "health": stats}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
