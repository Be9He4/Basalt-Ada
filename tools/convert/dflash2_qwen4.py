"""Attach a DFlash 2 block-diffusion drafter (DFlash2DraftModel) to a qwen4exp .basalt pack."""
from __future__ import annotations

import json
import pathlib
import re
import sys
import tempfile

import numpy as np

import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import ModelFile, TENSOR_ALIGN, append_section  # noqa: E402

TYPE_F32 = 0
TYPE_Q8_0 = 8
TYPE_BF16 = 30

LAYER_RULES = {
    "self_attn.q_proj.weight": ("attn_q.weight", "Q8_0"),
    "self_attn.k_proj.weight": ("attn_k.weight", "Q8_0"),
    "self_attn.v_proj.weight": ("attn_v.weight", "Q8_0"),
    "self_attn.o_proj.weight": ("attn_output.weight", "Q8_0"),
    "mlp.gate_proj.weight": ("ffn_gate.weight", "Q8_0"),
    "mlp.up_proj.weight": ("ffn_up.weight", "Q8_0"),
    "mlp.down_proj.weight": ("ffn_down.weight", "Q8_0"),
    "attention_conv.kernel_projection.weight": ("attn_conv.weight", "Q8_0"),
    "mlp_conv.kernel_projection.weight": ("ffn_conv.weight", "Q8_0"),
    "input_layernorm.weight": ("attn_norm.weight", "F32"),
    "post_attention_layernorm.weight": ("ffn_norm.weight", "F32"),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", "F32"),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", "F32"),
    "attention_conv.base_kernel": ("attn_conv.base", "F32"),
    "mlp_conv.base_kernel": ("ffn_conv.base", "F32"),
}

GLOBAL_RULES = {
    "hidden_norm.weight": ("hidden_norm.weight", "F32"),
    "norm.weight": ("norm.weight", "F32"),
    "candidate_selector.hidden_projection.weight": ("selector.hidden.weight", "BF16"),
    "candidate_selector.predecessor_codebook": ("selector.pred", "BF16"),
    "candidate_selector.successor_codebook": ("selector.succ", "BF16"),
}


def _read_bf16_u16(src_file: pathlib.Path, off: int, nbytes: int, shape: list[int]) -> np.ndarray:
    u = np.fromfile(src_file, dtype="<u2", count=nbytes // 2, offset=off)
    return u.reshape(shape)


def _encode_tensor(arr_u16: np.ndarray, dtype_out: str, name: str) -> bytes:
    if dtype_out == "BF16":
        return np.ascontiguousarray(arr_u16, dtype="<u2").tobytes()
    f32 = S._bf16_to_f32(arr_u16)
    if not np.isfinite(f32).all():
        raise S.ConvertError(f"dflash2 tensor {name} contains non-finite values")
    if dtype_out == "F32":
        return np.ascontiguousarray(f32, dtype="<f4").tobytes()
    if dtype_out == "Q8_0":
        if f32.ndim != 2 or f32.shape[1] % 32 != 0:
            raise S.ConvertError(f"dflash2 tensor {name} shape {list(f32.shape)} cannot be Q8_0 quantized")
        return S.q8_0(f32)
    raise ValueError(f"unsupported dtype {dtype_out}")


def add_dflash2_qwen4(a, die) -> None:
    pack = pathlib.Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    df_dir = pathlib.Path(a.dflash2)
    cfg_path = df_dir / "config.json"
    if not cfg_path.is_file():
        die(f"missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if "DFlash2DraftModel" not in (cfg.get("architectures") or []):
        die(f"{df_dir}: architectures must include DFlash2DraftModel")
    dc = cfg.get("dflash_config") or {}
    targets = [int(x) for x in (dc.get("target_layer_ids") or [])]
    if not targets:
        die(f"{df_dir}: missing dflash_config.target_layer_ids")

    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    gk = meta.get("gguf_kv") or {}
    arch = gk.get("general.architecture")
    if arch != "qwen4exp":
        die(f"{pack}: --into --dflash2 currently supports qwen4exp packs (got {arch!r})")
    n_vocab = int(gk.get("qwen4exp.vocab_size") or len(gk.get("tokenizer.ggml.tokens") or []))
    h_model = int(gk.get("qwen4exp.embedding_length") or 0)
    h_df = int(cfg["hidden_size"])
    if h_model and h_model != h_df:
        die(f"{df_dir}: hidden_size {h_df} != pack embedding_length {h_model}")
    if int(cfg["vocab_size"]) < n_vocab:
        die(f"{df_dir}: vocab_size {cfg['vocab_size']} < pack vocab {n_vocab}")

    st_files = sorted(df_dir.glob("*.safetensors"))
    if not st_files:
        die(f"{df_dir}: no .safetensors files found")
    src_tensors: dict[str, tuple[pathlib.Path, int, str, list[int], int]] = {}
    for sf in st_files:
        hdr, base = S.read_safetensors_header(sf)
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a_, b_ = v["data_offsets"]
            src_tensors[k] = (sf, base + a_, v["dtype"], list(v["shape"]), b_ - a_)

    n_layers = int(cfg["num_hidden_layers"])
    type_id_map = {"F32": TYPE_F32, "Q8_0": TYPE_Q8_0, "BF16": TYPE_BF16}

    packed_items: list[tuple[str, str, list[int], bytes]] = []
    for k, (sf, off, dt, shape, nbytes) in sorted(src_tensors.items()):
        if dt != "BF16":
            die(f"{k}: expected BF16, got {dt}")
        if k == "fc.weight":
            if shape != [h_df, h_df * len(targets)]:
                die(f"fc.weight shape {shape} != {[h_df, h_df * len(targets)]}")
            arr = _read_bf16_u16(sf, off, nbytes, shape)
            for j in range(len(targets)):
                sl = arr[:, j * h_df : (j + 1) * h_df]
                name = f"fc.{j}.weight"
                packed_items.append((name, "Q8_0", [h_df, h_df], _encode_tensor(sl, "Q8_0", name)))
            continue
        mm = re.fullmatch(r"layers\.(\d+)\.(.+)", k)
        if mm:
            lid = int(mm.group(1))
            if lid < 0 or lid >= n_layers:
                die(f"{k}: layer index {lid} out of range 0..{n_layers - 1}")
            rule = LAYER_RULES.get(mm.group(2))
            if rule is None:
                die(f"{df_dir}: unexpected layer tensor {k}")
            out_name, dtype_out = f"blk.{lid}.{rule[0]}", rule[1]
            arr = _read_bf16_u16(sf, off, nbytes, shape)
            packed_items.append((out_name, dtype_out, shape, _encode_tensor(arr, dtype_out, out_name)))
            continue
        rule = GLOBAL_RULES.get(k)
        if rule is None:
            die(f"{df_dir}: unexpected tensor {k}")
        out_name, dtype_out = rule
        arr = _read_bf16_u16(sf, off, nbytes, shape)
        if k in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
            arr = arr[:n_vocab]
            shape = [n_vocab, shape[1]]
        packed_items.append((out_name, dtype_out, shape, _encode_tensor(arr, dtype_out, out_name)))

    rope_p = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    theta = float(rope_p.get("rope_theta", cfg.get("rope_theta", 10000000.0)))
    softcap = dc.get("final_logit_softcapping")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp) / "dflash2_data.bin"
        tensors_meta = {}
        pos = 0
        with open(tmp_path, "wb") as out_f:
            for name, dtype_out, shape, raw in packed_items:
                pad = (-pos) % TENSOR_ALIGN
                if pad:
                    out_f.write(b"\0" * pad)
                    pos += pad
                out_f.write(raw)
                tensors_meta[name] = {
                    "type": dtype_out,
                    "type_id": type_id_map[dtype_out],
                    "shape": shape,
                    "bytes": len(raw),
                    "offset": pos,
                }
                pos += len(raw)

        meta["dflash2"] = {
            "section": "dflash2/data",
            "n_layers": n_layers,
            "hidden_size": h_df,
            "intermediate_size": int(cfg["intermediate_size"]),
            "n_head": int(cfg["num_attention_heads"]),
            "n_head_kv": int(cfg["num_key_value_heads"]),
            "head_dim": int(cfg["head_dim"]),
            "sliding_window": int(cfg["sliding_window"]),
            "block_size": int(dc["block_size"]),
            "is_causal": bool(cfg.get("is_causal", True)),
            "rope_theta": theta,
            "rms_norm_eps": float(cfg["rms_norm_eps"]),
            "mask_token_id": int(dc["mask_token_id"]),
            "conv_kernel_size": int(dc["conv_kernel_size"]),
            "conv_group_size": int(dc["conv_group_size"]),
            "selector_rank": int(dc["selector_rank"]),
            "selector_top_k": int(dc["selector_top_k"]),
            "logit_softcap": 0.0 if softcap is None else float(softcap),
            "target_layer_ids": targets,
            "tensors": tensors_meta,
        }
        try:
            append_section(
                str(pack),
                "dflash2/data",
                str(tmp_path),
                json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                a.undo_dir,
            )
        except (ValueError, FileExistsError) as e:
            die(str(e))

    m = ModelFile(str(pack))
    if not m.verify("dflash2/data") or not m.verify("meta"):
        die(f"{pack}: dflash2/data verification failed; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections, {len(tensors_meta)} dflash2 tensors ({pos / (1 << 20):.1f} MiB)")
