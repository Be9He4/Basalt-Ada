"""Unit tests for the bailingmoe3 (Ling-3.2-Air) serve dialect."""
from __future__ import annotations

import unittest

from serve.models import dialect_for


class BailingMoe3DialectTest(unittest.TestCase):
    def test_dialect_lookup_and_parser(self):
        d = dialect_for("bailingmoe3")
        self.assertEqual(d.name, "bailingmoe3")
        self.assertIn("<|role_end|>", d.stop_texts)

        p = d.parser(thinking=True, tools=[{"type": "function", "function": {"name": "calc"}}], stream_tools=True)
        self.assertEqual(p.state, "reasoning")
        ev = p.feed("step 1")
        self.assertEqual(p.state, "reasoning")
        ev += p.feed("</think>answer<tool_call>calc\n<arg_key>x</arg_key>\n<arg_value>42</arg_value>\n</tool_call>")
        self.assertEqual(p.state, "content")
        ev += p.finish()
        kinds = [e.kind for e in ev]
        self.assertIn("reasoning", kinds)
        self.assertIn("content", kinds)
        self.assertIn("tool_start", kinds)
        self.assertIn("tool_args", kinds)
        self.assertIn("tool_call", kinds)
        for e in ev:
            if e.kind in ("tool_start", "tool_args", "tool_call"):
                self.assertIsNotNone(e.call)
                self.assertTrue(e.call.id)
        tc = [e.call for e in ev if e.kind == "tool_call"][0]
        self.assertEqual(tc.name, "calc")
        self.assertEqual(tc.arguments, {"x": 42})


if __name__ == "__main__":
    unittest.main()
