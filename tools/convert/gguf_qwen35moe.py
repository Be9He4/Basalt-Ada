"""Build a Qwen3.6 / qwen35moe .basalt pack from a qwen35moe GGUF (with optional MTP nextn layer) and mmproj GGUF.

    python tools/convert/gguf_qwen35moe.py --gguf MODEL.gguf [--mmproj MMPROJ.gguf] --out MODEL.basalt
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import convert as _conv  # noqa: E402
import model_sections as S  # noqa: E402
import tokenizer as tok_mod  # noqa: E402
from gguf_inkling2 import TYPE_ID as _BASE_TYPE_ID, _f32_to_bf16_bytes, _q5_k_values, _q6_k_values, _read_gguf_raw, _stream_quant_to_bf16  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelWriter, Stream, TENSOR_ALIGN  # noqa: E402

TYPE_ID = {**_BASE_TYPE_ID, "Q5_1": 7, "Q3_K": 11}

SUPPORTED_EXPERT_TYPES = {
    "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q5_0", "Q8_0",
    "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S", "IQ2_S", "IQ4_XS", "IQ1_M", "MXFP4",
}


def _stream_q6k_to_q8_0(path: pathlib.Path, abs_offset: int, n_rows: int, ne0: int, chunk_rows: int = 2048):
    row_bytes = (ne0 // 256) * 210
    with open(path, "rb") as f:
        f.seek(abs_offset)
        done = 0
        while done < n_rows:
            take = min(chunk_rows, n_rows - done)
            raw = np.fromfile(f, dtype=np.uint8, count=take * row_bytes)
            if raw.size != take * row_bytes:
                raise S.ConvertError(f"{path}: short Q6_K read while converting to Q8_0")
            yield S.q8_0(_q6_k_values(raw))
            done += take


class _GGUFExperts:
    """Repackage separate ffn_gate_exps / ffn_up_exps / ffn_down_exps tensors into Basalt's [gate|up|down] blobs."""

    def __init__(self, gguf: GGUFFile, layer_ids: list[int], n_expert: int):
        self.gguf = gguf
        self.n_expert = n_expert
        by_name = {t.name: t for t in gguf.tensors}
        self.layers = []
        offset = 0
        for out_l, src_l in enumerate(layer_ids):
            gt = by_name[f"blk.{src_l}.ffn_gate_exps.weight"]
            up = by_name[f"blk.{src_l}.ffn_up_exps.weight"]
            dn = by_name[f"blk.{src_l}.ffn_down_exps.weight"]
            if gt.type_name != up.type_name:
                raise S.ConvertError(f"layer {src_l}: gate/up expert type mismatch ({gt.type_name} vs {up.type_name})")
            if gt.type_name not in SUPPORTED_EXPERT_TYPES or dn.type_name not in SUPPORTED_EXPERT_TYPES:
                raise S.ConvertError(f"layer {src_l}: unsupported expert types {gt.type_name}/{dn.type_name}")
            if gt.shape[2] != n_expert or up.shape[2] != n_expert or dn.shape[2] != n_expert:
                raise S.ConvertError(f"layer {src_l}: unexpected expert count in shapes")
            gt_exp = gt.expected_bytes() // n_expert
            up_exp = up.expected_bytes() // n_expert
            dn_exp = dn.expected_bytes() // n_expert
            blob = gt_exp + up_exp + dn_exp
            self.layers.append((out_l, TYPE_ID[gt.type_name], TYPE_ID[dn.type_name], offset, blob, gt, gt_exp, up, up_exp, dn, dn_exp))
            offset += blob * n_expert
        self.total = offset

    def layout_text(self) -> bytes:
        head = "# experts v6: layer gu_type d_type offset blob_bytes (n_expert %d, total %d)\n" % (self.n_expert, self.total)
        return (head + "".join("%d %d %d %d %d\n" % (l, gu_tid, dn_tid, off, blob)
                               for l, gu_tid, dn_tid, off, blob, *_ in self.layers)).encode()

    def chunks(self):
        E = self.n_expert
        ds = self.gguf.data_start
        batch = 32
        with open(self.gguf.path, "rb") as f:
            for _, _, _, _, _, gt, gt_exp, up, up_exp, dn, dn_exp in self.layers:
                for e0 in range(0, E, batch):
                    n = min(batch, E - e0)
                    f.seek(ds + gt.offset + e0 * gt_exp)
                    gt_buf = f.read(n * gt_exp)
                    f.seek(ds + up.offset + e0 * up_exp)
                    up_buf = f.read(n * up_exp)
                    f.seek(ds + dn.offset + e0 * dn_exp)
                    dn_buf = f.read(n * dn_exp)
                    parts = []
                    for i in range(n):
                        parts.append(gt_buf[i * gt_exp:(i + 1) * gt_exp])
                        parts.append(up_buf[i * up_exp:(i + 1) * up_exp])
                        parts.append(dn_buf[i * dn_exp:(i + 1) * dn_exp])
                    yield b"".join(parts)


def build(a) -> None:
    gguf_path = pathlib.Path(a.gguf)
    mmproj_path = pathlib.Path(a.mmproj) if a.mmproj else None
    out_path = pathlib.Path(a.out)
    partial = pathlib.Path(str(out_path) + ".partial")
    if out_path.exists() and not a.force:
        _conv.die(f"{out_path} exists (use --force to overwrite)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial.unlink(missing_ok=True)

    g = GGUFFile(gguf_path)
    md = g.metadata
    if md.get("general.architecture") != "qwen35moe":
        _conv.die(f"expected general.architecture='qwen35moe', got {md.get('general.architecture')!r}")

    tokens = md.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or not tokens:
        _conv.die("GGUF metadata lacks tokenizer.ggml.tokens")
    n_vocab = len(tokens)
    total_blocks = int(md["qwen35moe.block_count"])
    n_nextn = int(md.get("qwen35moe.nextn_predict_layers", 0))
    n_trunk = total_blocks - n_nextn
    n_expert = int(md["qwen35moe.expert_count"])
    if n_nextn not in (0, 1):
        _conv.die(f"unsupported qwen35moe.nextn_predict_layers={n_nextn} (expected 0 or 1)")

    kv = dict(md)
    kv["general.architecture"] = "qwen35moe"
    kv["general.type"] = "model"
    kv["general.name"] = a.name or md.get("general.name") or "Qwen3.6-35B-A3B"
    kv["qwen35moe.block_count"] = n_trunk
    kv["qwen35moe.nextn_predict_layers"] = n_nextn

    trunk_experts = _GGUFExperts(g, list(range(n_trunk)), n_expert)
    mtp_experts = _GGUFExperts(g, [n_trunk], n_expert) if n_nextn == 1 else None

    w = ModelWriter(str(partial))
    job = _conv.Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tok_mod.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("experts", trunk_experts.chunks())
            job.bytes("experts.layout", trunk_experts.layout_text())
            if mtp_experts is not None:
                job.chunks("mtp_experts", mtp_experts.chunks())
                job.bytes("mtp_experts.layout", mtp_experts.layout_text())

            t0 = time.time()
            parts: list = []
            spec_list: list[tuple[str, str, list[int], int]] = []
            ab_by_layer: dict[int, dict[str, bytes]] = {}

            for t in g.tensors:
                if ".ffn_gate_exps." in t.name or ".ffn_up_exps." in t.name or ".ffn_down_exps." in t.name:
                    continue
                nbytes = t.expected_bytes()
                assert nbytes is not None
                abs_off = g.data_start + t.offset

                if t.name == "token_embd.weight":
                    ne0 = int(t.shape[0])
                    out_bytes = ne0 * n_vocab * 2
                    if t.type_name == "Q8_0":
                        parts.append(Stream(out_bytes, _stream_quant_to_bf16(
                            gguf_path, abs_off, n_vocab, ne0, (ne0 // 32) * 34, S.q8_0_values)))
                    elif t.type_name == "BF16":
                        parts.append((str(gguf_path), abs_off, out_bytes))
                    else:
                        raise S.ConvertError(f"token_embd.weight: unsupported type {t.type_name}")
                    spec_list.append((t.name, "BF16", [ne0, n_vocab], out_bytes))
                elif t.name == "output.weight":
                    ne0 = int(t.shape[0])
                    out_bytes = (ne0 // 32) * 34 * n_vocab
                    if t.type_name == "Q8_0":
                        parts.append((str(gguf_path), abs_off, nbytes))
                        spec_list.append((t.name, "Q8_0", [ne0, n_vocab], nbytes))
                    elif t.type_name == "Q6_K":
                        parts.append(Stream(out_bytes, _stream_q6k_to_q8_0(gguf_path, abs_off, n_vocab, ne0)))
                        spec_list.append((t.name, "Q8_0", [ne0, n_vocab], out_bytes))
                    else:
                        raise S.ConvertError(f"output.weight: unsupported type {t.type_name}")
                elif t.name.endswith((".ssm_alpha.weight", ".ssm_beta.weight")):
                    raw = _read_gguf_raw(gguf_path, g.data_start, t.offset, nbytes)
                    if t.type_name == "F32":
                        bf16 = _f32_to_bf16_bytes(np.frombuffer(raw, dtype="<f4"))
                    elif t.type_name == "BF16":
                        bf16 = raw
                    else:
                        raise S.ConvertError(f"{t.name}: unsupported type {t.type_name}")
                    parts.append(bf16)
                    spec_list.append((t.name, "BF16", [int(d) for d in t.shape], len(bf16)))
                    m = re.match(r"blk\.(\d+)\.ssm_(alpha|beta)\.weight$", t.name)
                    if m:
                        ab_by_layer.setdefault(int(m.group(1)), {})[m.group(2)] = bf16
                elif t.name.endswith((".ffn_gate_inp.weight", ".ffn_gate_inp_shexp.weight")):
                    raw = _read_gguf_raw(gguf_path, g.data_start, t.offset, nbytes)
                    if t.type_name == "F32":
                        f32 = raw
                    elif t.type_name == "BF16":
                        f32 = S._bf16_to_f32(np.frombuffer(raw, dtype="<u2")).astype("<f4").tobytes()
                    else:
                        raise S.ConvertError(f"{t.name}: unsupported type {t.type_name}")
                    parts.append(f32)
                    spec_list.append((t.name, "F32", [int(d) for d in t.shape], len(f32)))
                elif t.type_name == "Q6_K":
                    raw = np.frombuffer(_read_gguf_raw(gguf_path, g.data_start, t.offset, nbytes), dtype=np.uint8)
                    q8 = S.q8_0(_q6_k_values(raw))
                    parts.append(q8)
                    spec_list.append((t.name, "Q8_0", [int(d) for d in t.shape], len(q8)))
                elif t.type_name == "Q5_K":
                    raw = np.frombuffer(_read_gguf_raw(gguf_path, g.data_start, t.offset, nbytes), dtype=np.uint8)
                    q8 = S.q8_0(_q5_k_values(raw))
                    parts.append(q8)
                    spec_list.append((t.name, "Q8_0", [int(d) for d in t.shape], len(q8)))
                else:
                    parts.append((str(gguf_path), abs_off, nbytes))
                    spec_list.append((t.name, t.type_name, [int(d) for d in t.shape], nbytes))

            for il, pair in sorted(ab_by_layer.items()):
                # GGUF ssm_alpha/beta are [n_embd, h_v] (h_v rows of n_embd). Concatenate to [n_embd, 2*h_v].
                a_b = pair["alpha"]
                b_b = pair["beta"]
                ab = a_b + b_b
                n_embd_val = int(md["qwen35moe.embedding_length"])
                hv = int(md["qwen35moe.ssm.time_step_rank"])
                parts.append(ab)
                spec_list.append((f"blk.{il}.ssm_ab.weight", "BF16", [n_embd_val, 2 * hv], len(ab)))

            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t0)
            meta_tensors = {
                tname: {"type": ttype, "type_id": TYPE_ID[ttype], "shape": tshape, "bytes": int(tbytes), "offset": int(off)}
                for (tname, ttype, tshape, tbytes), off in zip(spec_list, offs)
            }

            if mmproj_path is not None:
                job.file("vision/mmproj", mmproj_path)

            src_paths = [gguf_path] + ([mmproj_path] if mmproj_path else [])
            meta = {
                "format": "basalt",
                "version": 2,
                "name": kv["general.name"],
                "arch": "qwen35moe",
                "converter": {"tool": "tools/convert/gguf_qwen35moe.py"},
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
            }
            job.bytes("meta", json.dumps(meta, indent=2).encode("utf-8"))
        w.close()
        partial.replace(out_path)
        ok = True
        tot_gib = out_path.stat().st_size / (1024 ** 3)
        print(f"done: {len(w.entries)} sections, {tot_gib:.3f} GiB -> {out_path}", flush=True)
    finally:
        if not ok:
            try:
                w.close()
            except Exception:
                pass
            partial.unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Convert a qwen35moe GGUF (+ mmproj) into a .basalt pack.")
    p.add_argument("--gguf", required=True)
    p.add_argument("--mmproj")
    p.add_argument("--out", required=True)
    p.add_argument("--name")
    p.add_argument("--force", action="store_true")
    build(p.parse_args())


if __name__ == "__main__":
    main()
