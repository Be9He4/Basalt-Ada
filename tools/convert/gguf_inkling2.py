"""Build an Inkling 2 Mini .basalt pack from an Inkling-2-Mini GGUF, DSpark GGUF, and optional mmproj GGUF.

    python tools/convert/gguf_inkling2.py --gguf MODEL.gguf --dspark DSPARK.gguf --mmproj MMPROJ.gguf --out MODEL.basalt
"""
from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing
import os
import pathlib
import re
import struct
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_inkling2 as CI  # noqa: E402
import convert as _conv  # noqa: E402
import model_sections as S  # noqa: E402
import tokenizer as tok_mod  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelWriter, Stream, TENSOR_ALIGN  # noqa: E402

TYPE_ID = {
    "F32": 0, "F16": 1, "Q4_0": 2, "Q5_0": 6, "Q5_1": 7, "Q8_0": 8,
    "Q4_K": 12, "Q5_K": 13, "Q6_K": 14,
    "IQ2_XXS": 16, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ1_S": 19,
    "IQ4_NL": 20, "IQ3_S": 21, "IQ2_S": 22, "IQ4_XS": 23,
    "IQ1_M": 29, "BF16": 30, "MXFP4": 39, "NVFP4": 40, "Q2_0": 42,
}
SUPPORTED_EXPERT_TYPES = {
    "Q5_0", "Q5_1", "Q8_0", "Q4_K", "Q5_K", "Q6_K",
    "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S",
    "IQ4_NL", "IQ3_S", "IQ2_S", "IQ4_XS",
    "IQ1_M", "MXFP4", "NVFP4", "Q2_0",
}


def _scale_min_k4(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack 8 (6-bit scale, 6-bit min) pairs from [N, 12] Q4_K/Q5_K scale bytes."""
    sc = np.empty((q.shape[0], 8), dtype=np.int32)
    mn = np.empty((q.shape[0], 8), dtype=np.int32)
    sc[:, :4] = q[:, :4] & 63
    mn[:, :4] = q[:, 4:8] & 63
    sc[:, 4:] = (q[:, 8:12] & 0xF) | ((q[:, :4] >> 6) << 4)
    mn[:, 4:] = (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)


def _q4_k_values(raw: np.ndarray) -> np.ndarray:
    """Dequantize ggml Q4_K blocks (144 B per 256 values) to float32."""
    b = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, 144)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32)
    dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)
    sc, mn = _scale_min_k4(b[:, 4:16])
    ql = b[:, 16:144].astype(np.int32)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for gi in range(8):
        j64 = gi // 2
        hi = gi % 2
        qls = ql[:, 32 * j64:32 * (j64 + 1)]
        nib = (qls >> 4) if hi else (qls & 0xF)
        d1 = d * sc[:, gi:gi + 1]
        m1 = dmin * mn[:, gi:gi + 1]
        out[:, gi * 32:(gi + 1) * 32] = d1 * nib.astype(np.float32) - m1
    return out


def _q5_k_values(raw: np.ndarray) -> np.ndarray:
    """Dequantize ggml Q5_K blocks (176 B per 256 values) to float32."""
    b = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, 176)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32)
    dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)
    sc, mn = _scale_min_k4(b[:, 4:16])
    qh = b[:, 16:48].astype(np.int32)
    ql = b[:, 48:176].astype(np.int32)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for gi in range(8):
        j64 = gi // 2
        hi = gi % 2
        qls = ql[:, 32 * j64:32 * (j64 + 1)]
        nib = (qls >> 4) if hi else (qls & 0xF)
        hb = np.where((qh & (1 << gi)) != 0, 16, 0)
        d1 = d * sc[:, gi:gi + 1]
        m1 = dmin * mn[:, gi:gi + 1]
        out[:, gi * 32:(gi + 1) * 32] = d1 * (nib + hb).astype(np.float32) - m1
    return out


def _q6_k_values(raw: np.ndarray) -> np.ndarray:
    """Dequantize ggml Q6_K blocks (210 B per 256 values) to float32."""
    b = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, 210)
    ql = b[:, 0:128].astype(np.int32)
    qh = b[:, 128:192].astype(np.int32)
    sc = b[:, 192:208].view(np.int8).astype(np.float32)
    d = b[:, 208:210].copy().view("<f2").astype(np.float32)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for gi in range(8):
        n = gi // 4
        qu = gi % 4
        ql_part = ql[:, 64 * n + 32 * (qu & 1):64 * n + 32 * (qu & 1) + 32]
        qh_part = qh[:, 32 * n:32 * n + 32]
        ql_nib = (ql_part >> 4) if (qu >= 2) else (ql_part & 0xF)
        q = ql_nib | (((qh_part >> (2 * qu)) & 3) << 4)
        qf = (q - 32).astype(np.float32)
        s0 = d * sc[:, 8 * n + 2 * qu:8 * n + 2 * qu + 1]
        s1 = d * sc[:, 8 * n + 2 * qu + 1:8 * n + 2 * qu + 2]
        out[:, gi * 32:gi * 32 + 16] = s0 * qf[:, :16]
        out[:, gi * 32 + 16:(gi + 1) * 32] = s1 * qf[:, 16:]
    return out


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round finite float32 values to nearest-even BF16 bytes."""
    a = np.ascontiguousarray(arr, dtype="<f4")
    if not np.isfinite(a).all():
        raise S.ConvertError("non-finite values in tensor converted to BF16")
    u = a.view("<u4")
    rounded = u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))
    return (rounded >> 16).astype("<u2").tobytes()


def _read_gguf_raw(path: pathlib.Path, data_start: int, offset: int, nbytes: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(data_start + offset)
        data = f.read(nbytes)
    if len(data) != nbytes:
        raise S.ConvertError(f"{path}: short read ({len(data)} of {nbytes} bytes)")
    return data


def _stream_quant_to_bf16(path: pathlib.Path, abs_offset: int, n_rows: int, ne0: int,
                          row_bytes: int, dequant_fn, chunk_rows: int = 4096):
    """Stream `n_rows` of a quantized [ne0, ...] tensor into RNE BF16 chunks."""
    with open(path, "rb") as f:
        f.seek(abs_offset)
        done = 0
        while done < n_rows:
            take = min(chunk_rows, n_rows - done)
            raw = np.fromfile(f, dtype=np.uint8, count=take * row_bytes)
            if raw.size != take * row_bytes:
                raise S.ConvertError(f"{path}: short quantized read while converting to BF16")
            yield _f32_to_bf16_bytes(dequant_fn(raw))
            done += take


def _scalar(v):
    return v[0] if isinstance(v, list) else v


def _build_kv(main_md: dict, dspark_md: dict | None, name: str) -> tuple[dict, int]:
    """Map inkling2_loop.* + tokenizer.* (+ inkling2_dspark.*) GGUF metadata into pack gguf_kv."""
    A = "inkling2."
    if main_md.get("general.architecture") not in ("inkling2_loop", "inkling2"):
        raise S.ConvertError(f"unexpected general.architecture={main_md.get('general.architecture')!r}")
    src = "inkling2_loop." if "inkling2_loop.block_count" in main_md else "inkling2."

    tokens = main_md.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or not tokens:
        raise S.ConvertError("GGUF metadata lacks tokenizer.ggml.tokens")
    n_vocab = len(tokens)

    def req(key: str):
        full = src + key
        if full not in main_md:
            raise S.ConvertError(f"GGUF metadata missing {full}")
        return main_md[full]

    kv: dict = {
        "general.architecture": "inkling2",
        "general.type": "model",
        "general.name": name,
        "general.file_type": 40,
        "general.quantization_version": 2,
        A + "block_count": int(req("block_count")),
        A + "context_length": int(req("context_length")),
        A + "embedding_length": int(req("embedding_length")),
        A + "vocab_size": int(req("vocab_size")),
        A + "attention.head_count": int(_scalar(req("attention.head_count"))),
        A + "attention.head_count_kv": int(_scalar(req("attention.head_count_kv"))),
        A + "attention.key_length": int(req("attention.key_length")),
        A + "attention.layer_norm_rms_epsilon": float(req("attention.layer_norm_rms_epsilon")),
        A + "attention.sliding_window": int(req("attention.sliding_window")),
        A + "attention.sliding_window_pattern": [bool(x) for x in req("attention.sliding_window_pattern")],
        A + "attention.relative_length": int(req("attention.relative_length")),
        A + "attention.relative_extent": int(req("attention.relative_extent")),
        A + "attention.qk_clip": float(req("attention.qk_clip")),
        A + "attention.relative_clip": float(req("attention.relative_clip")),
        A + "attention.log_scale_floor": int(req("attention.log_scale_floor")),
        A + "attention.log_scale_alpha": float(req("attention.log_scale_alpha")),
        A + "shortconv.l_cache": int(req("shortconv.l_cache")),
        A + "attn_res.block_size": int(req("attn_res.block_size")),
        A + "expert_count": int(req("expert_count")),
        A + "expert_used_count": int(req("expert_used_count")),
        A + "expert_feed_forward_length": int(req("expert_feed_forward_length")),
        A + "expert_weights_scale": float(req("expert_weights_scale")),
        A + "expert_gate_softcap": float(main_md.get(src + "activation.situ_beta", main_md.get(src + "expert_gate_softcap", 4.0))),
        A + "expert_up_softcap": float(main_md.get(src + "activation.situ_linear_beta", main_md.get(src + "expert_up_softcap", 25.0))),
        A + "final_logit_softcapping": float(req("final_logit_softcapping")),
        A + "loop.start": int(req("loop.start")),
        A + "loop.end": int(req("loop.end")),
        A + "loop.count": int(req("loop.count")),
        A + "loop.gate_rank": int(req("loop.gate_rank")),
        A + "image_token_id": int(main_md.get(src + "image_token_id", 200054)),
    }

    for k, v in main_md.items():
        if k.startswith("tokenizer."):
            kv[k] = v

    if dspark_md is not None:
        D = A + "dspark."
        ds = "inkling2_dspark."
        d_layers = int(dspark_md[ds + "block_count"])
        local_ids = set(int(x) for x in dspark_md[ds + "local_layer_ids"])
        kv.update({
            D + "block_count": d_layers,
            D + "block_size": int(dspark_md[ds + "block_size"]),
            D + "target_layers": [int(x) for x in dspark_md[ds + "target_layer_ids"]],
            D + "sliding_window_pattern": [l in local_ids for l in range(d_layers)],
            D + "sliding_window": int(dspark_md[ds + "attention.sliding_window"]),
            D + "attention.head_count": int(dspark_md[ds + "attention.head_count"]),
            D + "attention.head_count_kv": int(dspark_md[ds + "attention.head_count_kv"]),
            D + "attention.key_length": int(dspark_md[ds + "attention.key_length"]),
            D + "feed_forward_length": int(dspark_md[ds + "feed_forward_length"]),
            D + "rope.freq_base": float(dspark_md[ds + "rope.freq_base"]),
            D + "attention.layer_norm_rms_epsilon": float(dspark_md[ds + "attention.layer_norm_rms_epsilon"]),
            D + "markov_rank": int(dspark_md[ds + "markov_rank"]),
        })

    return kv, n_vocab


class _GGUFExperts:
    """Repackage per-layer ffn_gate_up_exps / ffn_down_exps tensors into Basalt's `experts` section."""

    def __init__(self, gguf: GGUFFile, n_layers: int, n_expert: int):
        self.gguf = gguf
        self.n_layers = n_layers
        self.n_expert = n_expert
        by_name = {t.name: t for t in gguf.tensors}
        self.layers = []
        offset = 0
        for l in range(n_layers):
            gu = by_name[f"blk.{l}.ffn_gate_up_exps.weight"]
            dn = by_name[f"blk.{l}.ffn_down_exps.weight"]
            if gu.type_name not in SUPPORTED_EXPERT_TYPES or dn.type_name not in SUPPORTED_EXPERT_TYPES:
                raise S.ConvertError(f"layer {l}: unsupported expert types {gu.type_name}/{dn.type_name}")
            if gu.shape[2] != n_expert or dn.shape[2] != n_expert:
                raise S.ConvertError(f"layer {l}: unexpected expert shapes {gu.shape} / {dn.shape}")
            gu_b = gu.expected_bytes()
            dn_b = dn.expected_bytes()
            assert gu_b is not None and dn_b is not None
            gu_exp = gu_b // n_expert
            dn_exp = dn_b // n_expert
            sgu = None
            sdn = None
            if gu.type_name == "NVFP4":
                sgu_t = by_name[f"blk.{l}.ffn_gate_up_exps.scale"]
                sgu = np.frombuffer(_read_gguf_raw(gguf.path, gguf.data_start, sgu_t.offset, sgu_t.expected_bytes()), dtype="<f4")
            if dn.type_name == "NVFP4":
                sdn_t = by_name[f"blk.{l}.ffn_down_exps.scale"]
                sdn = np.frombuffer(_read_gguf_raw(gguf.path, gguf.data_start, sdn_t.offset, sdn_t.expected_bytes()), dtype="<f4")
            has_tail = gu.type_name == "NVFP4" or dn.type_name == "NVFP4"
            tail_b = 16 if has_tail else 0
            blob = gu_exp + dn_exp + tail_b
            self.layers.append((l, TYPE_ID[gu.type_name], TYPE_ID[dn.type_name], offset, blob, gu, gu_exp, dn, dn_exp, has_tail, sgu, sdn))
            offset += blob * n_expert
        self.total = offset

    def layout_text(self) -> bytes:
        head = ("# experts v6: layer gu_type d_type offset blob_bytes (n_expert %d, total %d); "
                "an NVFP4 blob ends in FP32 {s_gate, s_up, s_down, 0}\n" % (self.n_expert, self.total))
        return (head + "".join("%d %d %d %d %d\n" % (l, gu_tid, dn_tid, off, blob)
                               for l, gu_tid, dn_tid, off, blob, *_ in self.layers)).encode()

    def chunks(self):
        E = self.n_expert
        ds = self.gguf.data_start
        batch = 16
        with open(self.gguf.path, "rb") as f:
            for l, _, _, _, _, gu, gu_exp, dn, dn_exp, has_tail, sgu, sdn in self.layers:
                for e0 in range(0, E, batch):
                    n = min(batch, E - e0)
                    f.seek(ds + gu.offset + e0 * gu_exp)
                    gu_buf = f.read(n * gu_exp)
                    f.seek(ds + dn.offset + e0 * dn_exp)
                    dn_buf = f.read(n * dn_exp)
                    parts = []
                    for i in range(n):
                        parts.append(gu_buf[i * gu_exp:(i + 1) * gu_exp])
                        parts.append(dn_buf[i * dn_exp:(i + 1) * dn_exp])
                        if has_tail:
                            e = e0 + i
                            sg = float(sgu[e]) if sgu is not None else 1.0
                            sd = float(sdn[e]) if sdn is not None else 1.0
                            parts.append(struct.pack("<4f", sg, sg, sd, 0.0))
                    yield b"".join(parts)


def build(a) -> None:
    gguf_path = pathlib.Path(a.gguf)
    dspark_path = pathlib.Path(a.dspark) if a.dspark else None
    dflash2_dir = pathlib.Path(a.dflash2) if a.dflash2 else None
    if dspark_path and dflash2_dir:
        _conv.die("--dspark and --dflash2 are mutually exclusive")
    mmproj_path = pathlib.Path(a.mmproj) if a.mmproj else None
    out_path = pathlib.Path(a.out)
    partial = pathlib.Path(str(out_path) + ".partial")
    if out_path.exists() and not a.force:
        _conv.die(f"{out_path} exists (use --force to overwrite)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial.unlink(missing_ok=True)

    main_g = GGUFFile(gguf_path)
    dspark_g = GGUFFile(dspark_path) if dspark_path else None
    name = a.name or main_g.metadata.get("general.name") or "Inkling 2 Mini"
    kv, n_vocab = _build_kv(main_g.metadata, dspark_g.metadata if dspark_g else None, name)
    n_layers = int(kv["inkling2.block_count"])
    n_expert = int(kv["inkling2.expert_count"])
    dflash2 = None
    if dflash2_dir is not None:
        df_cfg = json.loads((dflash2_dir / "config.json").read_text(encoding="utf-8"))
        ck_stub = SimpleNamespace(text={
            "unpadded_vocab_size": n_vocab,
            "hidden_size": int(kv["inkling2.embedding_length"]),
            "vocab_size": int(df_cfg.get("vocab_size", n_vocab)),
            "num_hidden_layers": n_layers,
            "loop_config": {
                "core_start": int(kv["inkling2.loop.start"]),
                "core_end": int(kv["inkling2.loop.end"]),
                "num_passes": int(kv["inkling2.loop.count"]),
            },
        })
        dflash2 = CI.Dflash2(dflash2_dir, ck_stub)
        kv.update(dflash2.kv())
    experts = _GGUFExperts(main_g, n_layers, n_expert)

    w = ModelWriter(str(partial))
    job = _conv.Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tok_mod.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("experts", experts.chunks())
            job.bytes("experts.layout", experts.layout_text())

            t0 = time.time()
            parts: list = []
            meta_tensors: dict[str, dict] = {}
            spec_list: list[tuple[str, str, list[int], int]] = []

            for t in main_g.tensors:
                if ".ffn_gate_up_exps." in t.name or ".ffn_down_exps." in t.name:
                    continue
                nbytes = t.expected_bytes()
                assert nbytes is not None
                abs_off = main_g.data_start + t.offset
                if t.name in ("token_embd.weight", "output.weight"):
                    assert t.shape[1] >= n_vocab
                    ne0 = int(t.shape[0])
                    out_bytes = ne0 * n_vocab * 2
                    if t.type_name == "Q8_0":
                        parts.append(Stream(out_bytes, _stream_quant_to_bf16(
                            gguf_path, abs_off, n_vocab, ne0, (ne0 // 32) * 34, S.q8_0_values)))
                    elif t.type_name == "Q4_K":
                        parts.append(Stream(out_bytes, _stream_quant_to_bf16(
                            gguf_path, abs_off, n_vocab, ne0, (ne0 // 256) * 144, _q4_k_values)))
                    elif t.type_name == "Q5_K":
                        parts.append(Stream(out_bytes, _stream_quant_to_bf16(
                            gguf_path, abs_off, n_vocab, ne0, (ne0 // 256) * 176, _q5_k_values)))
                    elif t.type_name == "Q6_K":
                        parts.append(Stream(out_bytes, _stream_quant_to_bf16(
                            gguf_path, abs_off, n_vocab, ne0, (ne0 // 256) * 210, _q6_k_values)))
                    elif t.type_name == "BF16":
                        parts.append((str(gguf_path), abs_off, out_bytes))
                    else:
                        raise S.ConvertError(f"{t.name}: unsupported type {t.type_name} for embedding/head")
                    spec_list.append((t.name, "BF16", [ne0, n_vocab], out_bytes))
                elif t.name.endswith(".attn_sink_proj.weight"):
                    gname = t.name[:-len("attn_sink_proj.weight")] + "attn_sink.weight"
                    raw = _read_gguf_raw(gguf_path, main_g.data_start, t.offset, nbytes)
                    if t.type_name == "Q8_0":
                        q8 = raw
                    else:
                        if t.type_name == "F32":
                            f32 = np.frombuffer(raw, dtype="<f4")
                        elif t.type_name == "F16":
                            f32 = np.frombuffer(raw, dtype="<f2").astype(np.float32)
                        elif t.type_name == "BF16":
                            f32 = S._bf16_to_f32(np.frombuffer(raw, dtype="<u2"))
                        elif t.type_name == "Q4_K":
                            f32 = _q4_k_values(np.frombuffer(raw, dtype=np.uint8))
                        else:
                            raise S.ConvertError(f"{t.name}: unsupported type {t.type_name}")
                        q8 = S.q8_0(f32)
                    parts.append(q8)
                    spec_list.append((gname, "Q8_0", [int(d) for d in t.shape], len(q8)))
                elif t.name.endswith((".attn_k_conv_proj.weight", ".attn_v_conv_proj.weight")):
                    raw = _read_gguf_raw(gguf_path, main_g.data_start, t.offset, nbytes)
                    if t.type_name == "Q8_0":
                        q8 = raw
                    else:
                        if t.type_name == "F32":
                            f32 = np.frombuffer(raw, dtype="<f4")
                        elif t.type_name == "F16":
                            f32 = np.frombuffer(raw, dtype="<f2").astype(np.float32)
                        elif t.type_name == "BF16":
                            f32 = S._bf16_to_f32(np.frombuffer(raw, dtype="<u2"))
                        elif t.type_name == "Q4_K":
                            f32 = _q4_k_values(np.frombuffer(raw, dtype=np.uint8))
                        else:
                            raise S.ConvertError(f"{t.name}: unsupported type {t.type_name}")
                        q8 = S.q8_0(f32)
                    parts.append(q8)
                    spec_list.append((t.name, "Q8_0", [int(d) for d in t.shape], len(q8)))
                elif re.fullmatch(r"blk\.\d+\.loop_(?:q|k|v|ffn)_ctrl_(?:down|gain|forget)\.weight", t.name):
                    raw = _read_gguf_raw(gguf_path, main_g.data_start, t.offset, nbytes)
                    if t.type_name == "F32":
                        f32 = np.frombuffer(raw, dtype="<f4")
                    elif t.type_name == "F16":
                        f32 = np.frombuffer(raw, dtype="<f2").astype(np.float32)
                    elif t.type_name == "BF16":
                        f32 = S._bf16_to_f32(np.frombuffer(raw, dtype="<u2"))
                    elif t.type_name == "Q8_0":
                        from ggufq import GGMLQuantizationType, dequantize
                        f32 = dequantize(np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34),
                                         GGMLQuantizationType.Q8_0).reshape(-1)
                    else:
                        raise S.ConvertError(f"{t.name}: unsupported loop ctrl type {t.type_name}")
                    bf16 = _f32_to_bf16_bytes(f32)
                    parts.append(bf16)
                    spec_list.append((t.name, "BF16", [int(d) for d in t.shape], len(bf16)))
                elif t.name.endswith(".attn_rel_bias.weight"):
                    # GGUF has [16, 1024] (numpy (1024, 16)); Basalt indexes rel_table[ri * 1024 + dist], i.e. [1024, 16].
                    f32 = np.frombuffer(_read_gguf_raw(gguf_path, main_g.data_start, t.offset, nbytes), dtype="<f4")
                    ne0, ne1 = int(t.shape[0]), int(t.shape[1])
                    arr = np.ascontiguousarray(f32.reshape(ne1, ne0).T, dtype="<f4").tobytes()
                    parts.append(arr)
                    spec_list.append((t.name, "F32", [ne1, ne0], len(arr)))
                elif t.type_name == "Q6_K":
                    raw = np.frombuffer(_read_gguf_raw(gguf_path, main_g.data_start, t.offset, nbytes), dtype=np.uint8)
                    q8 = S.q8_0(_q6_k_values(raw))
                    parts.append(q8)
                    spec_list.append((t.name, "Q8_0", [int(d) for d in t.shape], len(q8)))
                elif t.type_name == "Q5_K":
                    raw = np.frombuffer(_read_gguf_raw(gguf_path, main_g.data_start, t.offset, nbytes), dtype=np.uint8)
                    q8 = S.q8_0(_q5_k_values(raw))
                    parts.append(q8)
                    spec_list.append((t.name, "Q8_0", [int(d) for d in t.shape], len(q8)))
                elif t.type_name == "Q4_K":
                    raw = np.frombuffer(_read_gguf_raw(gguf_path, main_g.data_start, t.offset, nbytes), dtype=np.uint8)
                    q8 = S.q8_0(_q4_k_values(raw))
                    parts.append(q8)
                    spec_list.append((t.name, "Q8_0", [int(d) for d in t.shape], len(q8)))
                else:
                    parts.append((str(gguf_path), abs_off, nbytes))
                    spec_list.append((t.name, t.type_name, [int(d) for d in t.shape], nbytes))

            if dspark_g is not None:
                for t in dspark_g.tensors:
                    m = re.fullmatch(r"layers\.(\d+)\.(.+)", t.name)
                    rule = CI.DRAFTER_LAYER.get(m.group(2)) if m else CI.DRAFTER_GLOBAL.get(t.name)
                    if rule is None:
                        raise S.ConvertError(f"{dspark_path}: drafter tensor {t.name} has no Basalt counterpart")
                    gname = "dspark." + (f"blk.{m.group(1)}.{rule[0]}" if m else rule[0])
                    dst_type = rule[1]
                    nbytes = t.expected_bytes()
                    assert nbytes is not None
                    abs_off = dspark_g.data_start + t.offset
                    if t.type_name != "BF16":
                        raise S.ConvertError(f"{t.name}: expected BF16 in DSpark GGUF, got {t.type_name}")
                    if t.name == "markov_head.markov_w1.weight":
                        ne0 = int(t.shape[0])
                        out_bytes = ne0 * n_vocab * 2
                        parts.append((str(dspark_path), abs_off, out_bytes))
                        spec_list.append((gname, "BF16", [ne0, n_vocab], out_bytes))
                    elif dst_type == "F32":
                        raw_u16 = np.frombuffer(_read_gguf_raw(dspark_path, dspark_g.data_start, t.offset, nbytes), dtype="<u2")
                        f32 = S._bf16_to_f32(raw_u16).astype("<f4").tobytes()
                        parts.append(f32)
                        spec_list.append((gname, "F32", [int(d) for d in t.shape], len(f32)))
                    else:
                        parts.append((str(dspark_path), abs_off, nbytes))
                        spec_list.append((gname, "BF16", [int(d) for d in t.shape], nbytes))

            with (multiprocessing.Pool() if dflash2 is not None else contextlib.nullcontext()) as pool:
                if dflash2 is not None:
                    for n, info in dflash2.tensors.items():
                        parts.append(Stream(info.expected_bytes(), dflash2.chunks(n, pool)) if info.type_name == "Q8_0" else dflash2.float_bytes(n))
                        spec_list.append((n, info.type_name, [int(d) for d in info.ne], info.expected_bytes()))

                offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t0)
            for (tname, ttype, tshape, tbytes), off in zip(spec_list, offs):
                meta_tensors[tname] = {
                    "type": ttype,
                    "type_id": TYPE_ID[ttype],
                    "shape": tshape,
                    "bytes": int(tbytes),
                    "offset": int(off),
                }

            if mmproj_path is not None:
                job.file("vision/mmproj", mmproj_path)

            src_paths = ([gguf_path]
                         + ([dspark_path] if dspark_path else [])
                         + (dflash2.files if dflash2 else [])
                         + ([mmproj_path] if mmproj_path else []))
            meta = {
                "format": "basalt",
                "version": 2,
                "name": name,
                "arch": "inkling2",
                "converter": {"tool": "tools/convert/gguf_inkling2.py"},
                "sources": [
                    {
                        "path": p.name,
                        "size": p.stat().st_size,
                        "fingerprint_sha256_first_last_64mib_and_size": _conv.fingerprint(p),
                    }
                    for p in src_paths
                ],
                "gguf_kv": kv,
                "tensors": meta_tensors,
                **({"vision": {"projector": "inkling2v", "source": mmproj_path.name}} if mmproj_path else {}),
                **({"dspark": {"source": dspark_path.name, "form": "BF16 and F32"}} if dspark_path else {}),
                **({"dflash2": {"source": dflash2_dir.name, "form": "Q8_0 projections, F32 norms/conv, BF16 selector"}} if dflash2 else {}),
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        _conv.die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    os.replace(partial, out_path)
    print(f"done: {len(job.rows)} sections, {out_path.stat().st_size / (1 << 30):.3f} GiB, "
          f"{time.time() - job.t0:.1f} s -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="Inkling-2-Mini GGUF file")
    ap.add_argument("--dspark", help="DSpark drafter GGUF file")
    ap.add_argument("--dflash2", help="DFlash2 drafter directory (DFlash2DraftModel)")
    ap.add_argument("--mmproj", help="Vision mmproj GGUF file")
    ap.add_argument("--out", required=True, help="Output .basalt pack path")
    ap.add_argument("--name", help="Display name stored in pack metadata")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output file")
    build(ap.parse_args())
