"""The BailingMoE3 (Ling-3.2-Air) dialect: Jinja chat template, `<think>` reasoning, and `<tool_call>` XML args."""
from __future__ import annotations

import json
import re

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

ROLE_END = "<|role_end|>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
ARG_KEY_OPEN = "<arg_key>"
ARG_KEY_CLOSE = "</arg_key>"
ARG_VAL_OPEN = "<arg_value>"
ARG_VAL_CLOSE = "</arg_value>"
THINK_START = "<think>"
THINK_END = "</think>"

ARG_KEY_RE = re.compile(r"^\s*<arg_key>(.*?)</arg_key>\s*<arg_value>", re.DOTALL)


class BailingMoe3Parser:
    """Incremental parser for BailingMoE3 `<think>...</think>` and `<tool_call>name\\n<arg_key>...</arg_key>\\n<arg_value>...</arg_value>\\n</tool_call>`."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "reasoning" if thinking else "content"
        self.tools = tools or []
        self.stream_tools = stream_tools
        self.buf = ""
        self.sub = "head"
        self.call: ToolCall | None = None
        self.args: dict = {}
        self.key = ""
        self.first = True
        self.calls_seen = False

    def feed(self, text: str) -> list[Event]:
        self.buf += text
        out: list[Event] = []
        while self._step(out):
            pass
        return out

    def finish(self) -> list[Event]:
        out: list[Event] = []
        if self.buf:
            if self.state == "reasoning":
                out.append(Event("reasoning", self.buf))
            elif self.state == "content":
                out.append(Event("content", self.buf))
            elif self.state == "call" and self.call is not None:
                self.call.arguments = self.args
                if self.stream_tools:
                    out.append(Event("tool_args", text="}", call=self.call))
                out.append(Event("tool_call", call=self.call))
                self.calls_seen = True
            self.buf = ""
        return out

    def _step(self, out: list[Event]) -> bool:
        if self.state == "reasoning":
            end = self.buf.find(THINK_END)
            if end >= 0:
                if end > 0:
                    out.append(Event("reasoning", self.buf[:end]))
                self.buf = self.buf[end + len(THINK_END):].lstrip("\n")
                self.state = "content"
                return True
            keep = frontend.hold_back(self.buf, (THINK_END,))
            if len(self.buf) > keep:
                out.append(Event("reasoning", self.buf[: len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep :]
            return False

        if self.state == "content":
            if self.tools:
                idx = self.buf.find(CALL_START)
                if idx >= 0:
                    if idx > 0:
                        out.append(Event("content", self.buf[:idx]))
                    self.buf = self.buf[idx + len(CALL_START):]
                    self.state = "call"
                    self.sub = "head"
                    return True
                keep = frontend.hold_back(self.buf, (CALL_START,))
            else:
                keep = 0
            if len(self.buf) > keep:
                out.append(Event("content", self.buf[: len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep :]
            return False

        # self.state == "call"
        if self.sub == "head":
            nl = self.buf.find("\n")
            end = self.buf.find(CALL_END)
            if nl >= 0 and (end < 0 or nl < end):
                name = self.buf[:nl].strip()
                self.buf = self.buf[nl + 1:]
                self.call = ToolCall(name=name, arguments={})
                self.args = {}
                self.first = True
                self.sub = "args"
                if self.stream_tools:
                    out.append(Event("tool_start", call=self.call))
                    out.append(Event("tool_args", text="{", call=self.call))
                return True
            if end >= 0:
                name = self.buf[:end].strip()
                self.buf = self.buf[end + len(CALL_END):]
                tc = ToolCall(name=name, arguments={})
                if self.stream_tools:
                    out.append(Event("tool_start", call=tc))
                    out.append(Event("tool_args", text="{}", call=tc))
                out.append(Event("tool_call", call=tc))
                self.calls_seen = True
                self.state = "content"
                return True
            return False

        if self.sub == "args":
            s = self.buf.lstrip()
            if s.startswith(CALL_END):
                self.buf = s[len(CALL_END):]
                assert self.call is not None
                self.call.arguments = self.args
                if self.stream_tools:
                    out.append(Event("tool_args", text="}", call=self.call))
                out.append(Event("tool_call", call=self.call))
                self.call = None
                self.calls_seen = True
                self.state = "content"
                return True
            m = ARG_KEY_RE.match(s)
            if m:
                self.key = m.group(1)
                self.buf = s[m.end():]
                self.sub = "val"
                return True
            return False

        # self.sub == "val"
        end = self.buf.find(ARG_VAL_CLOSE)
        if end >= 0:
            raw = self.buf[:end]
            self.buf = self.buf[end + len(ARG_VAL_CLOSE):]
            try:
                val = json.loads(raw)
            except Exception:
                val = raw
            self.args[self.key] = val
            if self.stream_tools:
                piece = ("" if self.first else ",") + json.dumps(self.key, ensure_ascii=False) + ":" + json.dumps(val, ensure_ascii=False)
                self.first = False
                out.append(Event("tool_args", text=piece, call=self.call))
            self.sub = "args"
            return True
        return False


class BailingMoe3(Dialect):
    name = "bailingmoe3"
    in_engine_vision = True
    stop_texts = (ROLE_END, "<|endoftext|>")
    reasoning_close = "\n</think>"
    call_newlines = 0
    effort_turn = ""
    caps = {
        "supports_tool_calls": True,
        "supports_parallel_tool_calls": True,
        "supports_reasoning_effort": False,
        "supports_system_role": True,
        "supports_preserve_reasoning": True,
    }

    def template(self, source: str):
        return frontend.ChatTemplate(source)

    def parser(self, thinking: bool, tools: list[dict] | None, stream_tools: bool = True):
        return BailingMoe3Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls) -> dict[str, str]:
        return frontend.literal_tags(controls)

    def video_text(self, times: list[float], rows: int) -> str:
        return ""

    def forced_opening(self, name: str | None) -> str:
        return f"{CALL_START}{name}\n" if name else CALL_START
