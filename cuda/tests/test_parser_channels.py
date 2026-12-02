import json
import unittest

from rec_cuda.protocol import Parser, parse_flint_tool, parse_tool


class ParserChannelTests(unittest.TestCase):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                },
            },
        }
    ]

    def check_chunks(self, text, expected, *, reasoning=False):
        for parse in (parse_tool, parse_flint_tool):
            for split in range(len(text) + 1):
                with self.subTest(parser=parse.__name__, split=split):
                    parser = Parser(reasoning=reasoning, tools=self.tools, tool_parser=parse)
                    events = parser.feed(text[:split])
                    events += parser.feed(text[split:], final=True)
                    actual = {"reasoning": "", "content": "", "calls": []}
                    for event in events:
                        for channel in ("reasoning", "content"):
                            actual[channel] += event.get(channel, "")
                        for call in event.get("tool_calls", []):
                            actual["calls"].append(
                                (
                                    call["function"]["name"],
                                    json.loads(call["function"]["arguments"]),
                                )
                            )
                    self.assertEqual(actual, expected)
                    self.assertEqual(parser.tool_count, len(expected["calls"]))

    def test_unmatched_close_in_reasoning_is_not_a_call(self):
        text = "Thought text.</arg_value></tool_call>"
        self.check_chunks(text, {"reasoning": text, "content": "", "calls": []}, reasoning=True)

    def test_example_inside_reasoning_is_not_executed(self):
        example = (
            "<tool_call>bash<arg_key>command</arg_key><arg_value>exit 1</arg_value></tool_call>"
        )
        command = "printf 'hello'"
        real = (
            f"<tool_call>bash<arg_key>command</arg_key><arg_value>{command}</arg_value></tool_call>"
        )
        self.check_chunks(
            f"<think>Consider {example} first.</think>{real}",
            {
                "reasoning": f"Consider {example} first.",
                "content": "",
                "calls": [("bash", {"command": command})],
            },
        )

    def test_unmatched_close_in_content_is_literal(self):
        text = "This ends with </tool_call>."
        self.check_chunks(text, {"reasoning": "", "content": text, "calls": []})

    def test_reasoning_markers_in_arguments_are_preserved(self):
        command = "printf '<think>literal</think>[gMASK]<sop><|assistant|> café'"
        text = f"<tool_call>bash<arg_key>command</arg_key><arg_value>{command}</arg_value></tool_call>done"
        self.check_chunks(
            text,
            {"reasoning": "", "content": "done", "calls": [("bash", {"command": command})]},
        )


if __name__ == "__main__":
    unittest.main()
