import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from rec_cuda.engine import Engine, Sampling
from rec_cuda.protocol import Parser, parse_tool
from rec_cuda.server import make_server, prepare


class Tokenizer:
    def decode(self, ids, **kwargs):
        return "".join(chr(t) for t in ids)


class Model:
    context_limit = 8192
    _flint_template = False
    tokenizer = Tokenizer()
    identity = {"model_id": "fixture"}
    eos = {0}
    text = "<think>reason</think>answer"

    def prompt(self, messages, *, tools=None):
        return list(map(ord, "prompt"))

    def generate_tokens(self, ids, sampling, *, should_stop=lambda: False):
        generated = 0
        for token in list(map(ord, self.text)) + [0]:
            if should_stop():
                break
            generated += 1
            yield {"token": token, "finish_reason": None}
        yield {
            "metrics": {
                "prompt_tokens": len(ids),
                "cached_prompt_tokens": 0,
                "generated_tokens": generated,
                "finish_reason": "stop",
            }
        }


class HTTPFixture(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.model = Model()
        self.server = make_server(
            self.model,
            ("127.0.0.1", 0),
            Path(self.directory.name) / "metrics.jsonl",
            api_key="test-key",
            grammar_mode="none",
        )
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.stopping.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.directory.cleanup()

    def post(self, body):
        return urllib.request.urlopen(
            urllib.request.Request(
                self.url + "/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
            ),
            timeout=5,
        )


class ServingTests(HTTPFixture):
    def test_authentication(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(self.url + "/health")
        self.assertEqual(error.exception.code, 401)

    def test_reasoning_and_content(self):
        with self.post({"messages": [{"role": "user", "content": "hi"}]}) as response:
            result = json.load(response)
        self.assertEqual(
            result["choices"][0]["message"],
            {"role": "assistant", "reasoning": "reason", "content": "answer"},
        )
        self.assertEqual(result["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

    def test_streaming_usage(self):
        with self.post(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        ) as response:
            data = response.read().decode()
        self.assertIn('"reasoning":', data)
        self.assertIn('"usage":', data)
        self.assertTrue(data.endswith("data: [DONE]\n\n"))

    def test_tool_round_trip(self):
        self.model.text = (
            "<tool_call>weather\n<arg_key>city</arg_key><arg_value>London</arg_value></tool_call>"
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]
        with self.post(
            {"messages": [{"role": "user", "content": "weather?"}], "tools": tools}
        ) as response:
            result = json.load(response)
        call = result["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "London"})
        self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
        with self.post(
            {
                "messages": [
                    {"role": "assistant", "tool_calls": [call], "content": ""},
                    {"role": "tool", "tool_call_id": call["id"], "content": "Sunny"},
                ],
                "tools": tools,
            }
        ) as response:
            self.assertEqual(response.status, 200)

    def test_unsupported_sampling_rejected_before_headers(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post({"messages": [{"role": "user", "content": "hi"}], "top_p": 1.1})
        self.assertEqual(error.exception.code, 400)

    def test_stopped_server_rejects(self):
        self.server.stopping.set()
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(error.exception.code, 503)

    def test_disconnected_stream_releases_gpu_owner(self):
        stopped = threading.Event()
        original = self.model.generate_tokens

        def slow(ids, sampling, *, should_stop):
            try:
                while not should_stop():
                    yield {"token": ord("x"), "finish_reason": None}
                    time.sleep(0.01)
                yield {
                    "metrics": {
                        "generated_tokens": 1,
                        "cached_prompt_tokens": 0,
                        "finish_reason": "cancelled",
                    }
                }
            finally:
                stopped.set()

        self.model.generate_tokens = slow
        with self.post(
            {"messages": [{"role": "user", "content": "hi"}], "stream": True}
        ) as response:
            self.assertTrue(response.readline().startswith(b"data: "))
        self.assertTrue(stopped.wait(3), "Client disconnect did not cancel generation")
        self.model.generate_tokens = original
        with self.post({"messages": [{"role": "user", "content": "hi"}]}) as response:
            self.assertEqual(response.status, 200)


class ProtocolTests(unittest.TestCase):
    def test_tool_arguments_with_and_without_newline(self):
        tools = [
            {
                "function": {
                    "name": "weather",
                    "parameters": {
                        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}
                    },
                }
            }
        ]
        for separator in ("", "\n"):
            call = parse_tool(
                "weather"
                + separator
                + "<arg_key>city</arg_key><arg_value>London</arg_value><arg_key>days</arg_key><arg_value>3</arg_value>",
                tools,
            )
            self.assertEqual(
                json.loads(call["function"]["arguments"]), {"city": "London", "days": 3}
            )

    def test_openai_arguments_are_normalized_for_export_template(self):
        class Template:
            def apply_chat_template(self, messages, **kwargs):
                return messages[0]["tool_calls"][0]["function"]["arguments"]

        engine = Engine.__new__(Engine)
        engine.tokenizer = Template()
        engine._normalize_flint_inputs = False
        message = {
            "role": "assistant",
            "tool_calls": [{"function": {"name": "weather", "arguments": '{"city":"London"}'}}],
        }
        self.assertEqual(engine.prompt([message]), {"city": "London"})
        self.assertEqual(message["tool_calls"][0]["function"]["arguments"], '{"city":"London"}')

    def test_tool_string_whitespace_is_preserved(self):
        value = '\n    def example():\n        return "hello"\n'
        tools = [
            {
                "function": {
                    "name": "edit",
                    "parameters": {"properties": {"text": {"type": "string"}}},
                }
            }
        ]
        call = parse_tool(
            "edit\n<arg_key>text</arg_key><arg_value>" + value + "</arg_value>", tools
        )
        self.assertEqual(json.loads(call["function"]["arguments"])["text"], value)

    def test_empty_tool_arguments_and_tools_disabled(self):
        call = parse_tool("clock\n", [{"function": {"name": "clock", "parameters": {}}}])
        self.assertEqual(json.loads(call["function"]["arguments"]), {})
        parser = Parser(reasoning=False, tools=[])
        literal = "<tool_call>clock\n</tool_call>"
        events = parser.feed(literal, final=True)
        self.assertEqual("".join(e["content"] for e in events), literal)

    def test_every_marker_boundary(self):
        text = "<think>abc</think>def"
        for split in range(len(text) + 1):
            parser = Parser(reasoning=False, tools=[])
            events = parser.feed(text[:split]) + parser.feed(text[split:], final=True)
            self.assertEqual("".join(e.get("reasoning", "") for e in events), "abc")
            self.assertEqual("".join(e.get("content", "") for e in events), "def")

    def test_remaining_context_and_request_limit(self):
        model = Model()
        _, sampling, _, _ = prepare(
            model,
            {"messages": [{"role": "user", "content": "hi"}]},
            Sampling(),
            grammar_mode="none",
        )
        self.assertEqual(sampling.max_tokens, 8186)
        _, sampling, _, _ = prepare(
            model,
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 9000},
            Sampling(),
            grammar_mode="none",
        )
        self.assertEqual(sampling.max_tokens, 8186)


if __name__ == "__main__":
    unittest.main()


class MessagesTests(HTTPFixture):
    def messages(self, body, *, path="/v1/messages", headers=None):
        return urllib.request.urlopen(
            urllib.request.Request(
                self.url + path,
                data=json.dumps(body).encode(),
                headers={
                    "Content-Type": "application/json",
                    **(headers or {"x-api-key": "test-key"}),
                },
            ),
            timeout=5,
        )

    def events(self, data):
        parsed = []
        for block in data.decode().split("\n\n"):
            if block:
                name, payload = block.split("\n", 1)
                parsed.append(
                    (name.removeprefix("event: "), json.loads(payload.removeprefix("data: ")))
                )
        return parsed

    def test_api_key_header_only_on_messages(self):
        body = {"model": "flint", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
        with self.messages(body, headers={"Authorization": "Bearer test-key"}) as response:
            self.assertEqual(response.status, 200)
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.messages(body, headers={"x-api-key": "wrong"})
        self.assertEqual(error.exception.code, 401)
        self.assertEqual(json.load(error.exception)["error"]["type"], "authentication_error")
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(
                urllib.request.Request(
                    self.url + "/v1/chat/completions",
                    data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode(),
                    headers={"x-api-key": "test-key"},
                ),
                timeout=5,
            )
        self.assertEqual(error.exception.code, 401)
        self.assertIn("message", json.load(error.exception)["error"])

    def test_message_with_thinking(self):
        body = {"model": "flint", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}
        with self.messages(body, path="/v1/messages?beta=true") as response:
            result = json.load(response)
        self.assertEqual(result["type"], "message")
        self.assertEqual(
            result["content"],
            [
                {"type": "thinking", "thinking": "reason", "signature": ""},
                {"type": "text", "text": "answer"},
            ],
        )
        self.assertEqual(result["stop_reason"], "end_turn")
        self.assertEqual(result["usage"]["input_tokens"], len("prompt"))

    def test_streamed_events(self):
        body = {
            "model": "flint",
            "max_tokens": 64,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }
        with self.messages(body) as response:
            self.assertEqual(response.headers["Content-Type"], "text/event-stream")
            events = self.events(response.read())
        names = [name for name, _ in events]
        self.assertEqual(names[0], "message_start")
        self.assertEqual(names[-2:], ["message_delta", "message_stop"])
        deltas = [payload["delta"] for name, payload in events if name == "content_block_delta"]
        self.assertEqual("".join(d.get("thinking", "") for d in deltas), "reason")
        self.assertEqual("".join(d.get("text", "") for d in deltas), "answer")
        self.assertEqual(events[-2][1]["delta"]["stop_reason"], "end_turn")
        self.assertGreater(events[-2][1]["usage"]["output_tokens"], 0)

    def test_tool_use(self):
        self.model.text = (
            "<tool_call>weather\n<arg_key>city</arg_key><arg_value>London</arg_value></tool_call>"
        )
        body = {
            "model": "flint",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": [
                {
                    "name": "weather",
                    "input_schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                }
            ],
        }
        with self.messages(body) as response:
            result = json.load(response)
        self.assertEqual(result["stop_reason"], "tool_use")
        call = result["content"][-1]
        self.assertEqual(
            (call["type"], call["name"], call["input"]), ("tool_use", "weather", {"city": "London"})
        )
        body["messages"] += [
            {"role": "assistant", "content": [call]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": "Sunny"}],
            },
        ]
        self.model.text = "Sunny in London"
        with self.messages(body) as response:
            self.assertEqual(
                json.load(response)["content"], [{"type": "text", "text": "Sunny in London"}]
            )

    def test_errors_take_the_messages_shape(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.messages({"model": "flint", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(error.exception.code, 400)
        self.assertEqual(
            json.load(error.exception),
            {
                "type": "error",
                "error": {"type": "invalid_request_error", "message": "max_tokens is required"},
            },
        )
        self.server.stopping.set()
        body = {
            "model": "flint",
            "max_tokens": 16,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.messages(body)
        self.assertEqual(error.exception.code, 503)
        self.assertEqual(json.load(error.exception)["error"]["type"], "overloaded_error")

    def test_generation_failure_mid_stream(self):
        def failing(ids, sampling, *, should_stop):
            yield {"token": ord("a"), "finish_reason": None}
            raise RuntimeError("device lost")

        self.model.generate_tokens = failing
        body = {
            "model": "flint",
            "max_tokens": 16,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }
        with self.messages(body) as response:
            events = self.events(response.read())
        self.assertEqual(
            events[-1],
            ("error", {"type": "error", "error": {"type": "api_error", "message": "device lost"}}),
        )
