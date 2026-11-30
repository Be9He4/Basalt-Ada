"""Offline MLA-ZHA reference vector calibrator for Ling-3.2-Air (`bailingmoe3`).

Extracts `blk.{l}.attn_k_b.weight` (`[128, 512, 32]`, `IQ4_NL` / `F16` / `F32` / `Q8_0`)
from each MLA layer in a `.basalt` pack, reshapes to `(n_heads * qk_nope, kv_lora_rank)`,
computes the top `R // 2` right singular vectors in position-invariant `c_KV` space,
and emits signed +/- pairs scaled for `1 / sqrt(192)` softmax sharpness into a `.zhar` file.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
from model_file import ModelFile  # noqa: E402

ZHA_MLA_MAGIC = 0x5A48414D  # "ZHAM"

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def dequant_tensor(raw: bytes, type_id: int, shape: list[int]) -> np.ndarray:
    """Dequantize ggml tensor payload to float32 in row-major `(outer, inner)` order."""
    n_elems = 1
    for d in shape:
        n_elems *= int(d)

    if type_id == 0:  # F32
        arr = np.frombuffer(raw, dtype="<f4", count=n_elems).astype(np.float32)
    elif type_id == 1:  # F16
        arr = np.frombuffer(raw, dtype="<f2", count=n_elems).astype(np.float32)
    elif type_id == 8:  # Q8_0 (34 bytes / 32 elems)
        n_blk = n_elems // 32
        dt = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
        blk = np.frombuffer(raw, dtype=dt, count=n_blk)
        arr = (blk["d"].astype(np.float32)[:, None] * blk["qs"].astype(np.float32)).reshape(-1)
    elif type_id == 20:  # IQ4_NL (18 bytes / 32 elems: fp16 d + 16 nibbles)
        n_blk = n_elems // 32
        dt = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
        blk = np.frombuffer(raw, dtype=dt, count=n_blk)
        d = blk["d"].astype(np.float32)[:, None]
        qs = blk["qs"]
        lo = KVALUES_IQ4NL[qs & 0x0F]
        hi = KVALUES_IQ4NL[qs >> 4]
        vals = np.concatenate([lo, hi], axis=1)
        arr = (d * vals).reshape(-1)
    else:
        raise ValueError(f"Unsupported attn_k_b type_id={type_id}")

    # GGUF shape is innermost-first: [qk_nope, kv_lora_rank, n_heads] -> reshape reversed
    return arr.reshape(tuple(reversed(shape)))


def calibrate(model_path: pathlib.Path, out_path: pathlib.Path, R: int, C: int) -> None:
    if R < 2 or (R % 2) != 0:
        raise ValueError(f"R must be even and >= 2, got {R}")

    mf = ModelFile(str(model_path))
    meta = json.loads(mf.read("meta"))
    geo = meta["geometry"]
    tensors = meta["tensors"]

    head_kv = geo["attention.head_count_kv"]
    n_trunk = int(geo["block_count"]) - int(geo.get("nextn_predict_layers", 0))
    mla_layers = [l for l in range(n_trunk) if head_kv[l] > 0]
    kv_lora = int(geo["attention.kv_lora_rank"])
    qk_head = int(geo["attention.key_length_mla"])

    gguf_off = mf.sections["gguf"][0]
    target_norm = float(np.sqrt(float(qk_head)) * 0.5)
    half_r = R // 2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "rb") as fin, open(out_path, "wb") as fout:
        fout.write(struct.pack("<5i", ZHA_MLA_MAGIC, C, R, len(mla_layers), kv_lora))
        for l in mla_layers:
            name = f"blk.{l}.attn_k_b.weight"
            tr = tensors[name]
            fin.seek(gguf_off + int(tr["offset"]))
            raw = fin.read(int(tr["bytes"]))
            w = dequant_tensor(raw, int(tr["type_id"]), tr["shape"])
            # w shape is (n_heads, kv_lora, qk_nope) or (n_heads, qk_nope, kv_lora)
            if w.shape[1] == kv_lora:
                w = np.transpose(w, (0, 2, 1))
            w2d = w.reshape(-1, kv_lora).astype(np.float32)
            _, s, vt = np.linalg.svd(w2d, full_matrices=False)
            refs = np.zeros((R, kv_lora), dtype=np.float32)
            for k in range(half_r):
                v = vt[k]
                norm = float(np.linalg.norm(v))
                if norm > 0.0:
                    v = v * (target_norm / norm)
                refs[2 * k] = v
                refs[2 * k + 1] = -v
            fout.write(struct.pack("<i", l))
            fout.write(refs.tobytes())
            top_sv = ", ".join(f"{x:.3f}" for x in s[:half_r])
            print(f"  layer {l:2d}: w={w2d.shape} top_sv=[{top_sv}]")

    print(f"Wrote {out_path} ({len(mla_layers)} MLA layers, C={C}, R={R}, kv_lora={kv_lora})")


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate MLA-ZHA reference vectors for bailingmoe3.")
    p.add_argument("--model", required=True, type=pathlib.Path)
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--R", type=int, default=4)
    p.add_argument("--C", type=int, default=64)
    args = p.parse_args()
    calibrate(args.model, args.out, args.R, args.C)


if __name__ == "__main__":
    main()
