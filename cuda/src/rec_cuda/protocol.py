import json
import re
import uuid


def parse_tool(text, tools):
    name, _, tail = text.strip().partition("\n")
    if "<arg_key>" in text:
        name = text.split("<arg_key>", 1)[0].strip()
    string_args = set()
    for tool in tools:
        function = tool["function"]
        if function["name"] == name:
            string_args = {
                k
                for k, v in function["parameters"].get("properties", {}).items()
                if v.get("type") == "string"
            }
    if "<arg_key>" in text:
        arguments = {}
        pairs = re.findall(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", text, re.S)
        for key, value in pairs:
            key = key.strip()
            if key not in string_args:
                value = json.loads(value)
            arguments[key] = value
    else:
        arguments = json.loads(tail) if tail.strip() else {}
    return tool_call(name, arguments)


def tool_call(name, arguments):
    return {
        "id": "call_" + uuid.uuid4().hex[:16],
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


def parse_flint_tool(text, tools):
    from .flint_protocol import parse_tool_call

    call = parse_tool_call(text, tools)
    return tool_call(call["name"], call["arguments"])


class Parser:
    markers = (
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "[gMASK]",
        "<sop>",
        "<|assistant|>",
    )

    def __init__(self, *, reasoning, tools, tool_parser=parse_tool):
        self.channel = "reasoning" if reasoning else "content"
        self.tools = tools
        self.tool_parser = tool_parser
        if not tools:
            self.markers = tuple(
                marker for marker in self.markers if marker not in ("<tool_call>", "</tool_call>")
            )
        self.pending = ""
        self.tool_text = ""
        self.tool_count = 0

    def feed(self, text, *, final=False):
        self.pending += text
        events = []
        while self.pending:
            if self.channel == "tool":
                markers = ("</tool_call>",)
            elif self.channel == "reasoning":
                markers = tuple(m for m in self.markers if m not in ("<tool_call>", "</tool_call>"))
            else:
                markers = tuple(m for m in self.markers if m != "</tool_call>")
            matches = [(self.pending.find(m), m) for m in markers if m in self.pending]
            if matches:
                offset, marker = min(matches)
            else:
                offset, marker = len(self.pending), None
                if not final:
                    for length in range(1, min(len(self.pending), max(map(len, markers))) + 1):
                        if any(m.startswith(self.pending[-length:]) for m in markers):
                            offset = min(offset, len(self.pending) - length)
            part, self.pending = self.pending[:offset], self.pending[offset:]
            if part:
                if self.channel == "tool":
                    self.tool_text += part
                else:
                    events.append({self.channel: part})
            if marker is None:
                break
            self.pending = self.pending[len(marker) :]
            if marker == "<think>":
                self.channel = "reasoning"
            elif marker == "</think>":
                self.channel = "content"
            elif marker == "<tool_call>":
                self.channel, self.tool_text = "tool", ""
            elif marker == "</tool_call>":
                call = self.tool_parser(self.tool_text, self.tools)
                events.append({"tool_calls": [{"index": self.tool_count, **call}]})
                self.tool_count += 1
                self.channel = "content"
        return events


class StopMatcher:
    def __init__(self, words):
        self.words = words
        self.pending = ""
        self.stopped = False

    def feed(self, text, *, final=False):
        if self.stopped:
            return ""
        self.pending += text
        matches = [self.pending.find(word) for word in self.words if word in self.pending]
        if matches:
            self.stopped = True
            visible, self.pending = self.pending[: min(matches)], ""
            return visible
        keep = 0
        if not final:
            for word in self.words:
                for size in range(1, min(len(word), len(self.pending) + 1)):
                    if self.pending.endswith(word[:size]):
                        keep = max(keep, size)
        count = len(self.pending) - keep
        visible, self.pending = self.pending[:count], self.pending[count:]
        return visible


class TextDecoder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.tokens = []

    def add(self, token):
        self.tokens.append(token)
        return self._delta(final=False)

    def finish(self):
        return self._delta(final=True)

    def _delta(self, *, final):
        text = self.tokenizer.decode(
            self.tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if not final and text.endswith("\ufffd"):
            return ""

        self.tokens.clear()
        return text
