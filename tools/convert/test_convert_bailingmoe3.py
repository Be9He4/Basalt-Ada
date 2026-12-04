"""Unit tests for the bailingmoe3 converter architecture rules."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arch as A  # noqa: E402
from model_sections import ConvertError  # noqa: E402


def _sample_kv() -> dict:
    return {
        "general.architecture": "bailingmoe3",
        "general.name": "Ling 3.2 Air",
        "bailingmoe3.block_count": 43,
        "bailingmoe3.nextn_predict_layers": 1,
        "bailingmoe3.embedding_length": 2560,
        "bailingmoe3.expert_count": 512,
        "bailingmoe3.expert_used_count": 8,
        "bailingmoe3.kda.head_dim": 128,
        "bailingmoe3.attention.kv_lora_rank": 512,
        "bailingmoe3.attention.key_length_mla": 192,
        "bailingmoe3.attention.value_length_mla": 128,
    }


class BailingMoe3ConvertTest(unittest.TestCase):
    def test_registration_and_mtp(self):
        a = A.for_architecture("bailingmoe3")
        self.assertEqual(a.name, "bailingmoe3")
        kv = _sample_kv()
        self.assertEqual(a.mtp_layers(kv), [42])
        self.assertEqual(a.default_name("Ling-3.2-air-IQ1_M.gguf", kv), "Ling-3.2-Air IQ1_M")

    def test_check_and_meta_extra(self):
        a = A.for_architecture("bailingmoe3")
        kv = _sample_kv()
        a.check(kv, {})
        extra = a.meta_extra(kv, {}, {})
        self.assertEqual(extra["arch"], "bailingmoe3")
        self.assertEqual(extra["geometry"]["block_count"], 43)
        self.assertEqual(extra["geometry"]["expert_count"], 512)

        bad = dict(kv)
        del bad["bailingmoe3.kda.head_dim"]
        with self.assertRaises(ConvertError):
            a.check(bad, {})


if __name__ == "__main__":
    unittest.main()
