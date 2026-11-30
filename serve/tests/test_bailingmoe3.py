"""Unit tests for the bailingmoe3 (Ling-3.2-Air) serve dialect."""
from __future__ import annotations

import unittest

from serve.models import dialect_for


class BailingMoe3DialectTest(unittest.TestCase):
    def test_dialect_lookup_and_parser(self):
        d = dialect_for("bailingmoe3")
        self.assertEqual(d.name, "bailingmoe3")
        self.assertIn("<|role_end|>", d.stop_texts)

        p = d.parser(thinking=True, tools=[{"type": "function", "function": {"name": "calc"}}])
        ev = p.feed("step 1</think>answer<tool_call>calc\n<arg_key>x</arg_key>\n<arg_value>42</arg_value>\n</tool_call>")
        ev += p.finish()
        kinds = [e.kind for e in ev]
        self.assertIn("reasoning", kinds)
        self.assertIn("content", kinds)
        self.assertIn("tool_end", kinds)
        tc = [e.call for e in ev if e.kind == "tool_end"][0]
        self.assertEqual(tc.name, "calc")
        self.assertEqual(tc.arguments, {"x": 42})


if __name__ == "__main__":
    unittest.main()
