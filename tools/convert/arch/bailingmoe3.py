"""Ling-3.2-Air / BailingMoE3 (GGUF architecture `bailingmoe3`).

Every tensor keeps the GGUF's native type: float tensors in `dense`, quantized non-expert tensors in `gguf`, and routed
experts in `experts` (with per-layer gate/up/down types). Any trailing `nextn_predict_layers` blocks are placed in
`mtp/*` sections so the trunk stays compact.
"""
from __future__ import annotations

from . import Arch, gguf_stem, register

P = "bailingmoe3."

MIT = """MIT License

Copyright (c) 2025 inclusionAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

REQUIRED_KEYS = (
    "block_count",
    "embedding_length",
    "expert_count",
    "expert_used_count",
    "kda.head_dim",
    "attention.kv_lora_rank",
    "attention.key_length_mla",
    "attention.value_length_mla",
)


class BailingMoe3(Arch):
    name = "bailingmoe3"
    side_sections = False
    mmproj_only = True
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20}

    def mtp_layers(self, kv: dict) -> list[int]:
        n = int(kv.get(P + "block_count", 0))
        k = int(kv.get(P + "nextn_predict_layers", 0))
        if k <= 0 or k >= n:
            return []
        return list(range(n - k, n))

    def license(self, kv: dict) -> dict:
        lic = {"name": "MIT", "text": MIT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv: dict, sections_from: bool = False) -> str:
        base = "Ling-3.2-Air"
        stem = gguf_stem(first_gguf)
        for prefix in ("Ling-3.2-air", "Ling-3.2-Air", base):
            if stem.startswith(prefix):
                tail = stem[len(prefix):].strip("-_. ")
                return f"{base} {tail}" if tail else base
        return kv.get("general.name") or base

    def check(self, kv: dict, own: dict) -> None:
        from model_sections import ConvertError
        for k in REQUIRED_KEYS:
            v = kv.get(P + k)
            if v is None or int(v) <= 0:
                raise ConvertError(f"missing or zero {P}{k}")

    def meta_extra(self, kv: dict, tensors: dict, own: dict) -> dict:
        return {
            "arch": self.name,
            "geometry": {k[len(P):]: v for k, v in kv.items() if k.startswith(P)},
        }


register(BailingMoe3(), "bailingmoe3")
