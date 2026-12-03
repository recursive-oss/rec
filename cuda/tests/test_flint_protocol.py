import json
import subprocess
import sys
import threading
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rec_cuda.engine import Engine
from rec_cuda.flint_protocol import normalize_messages, parse_tool_call
from test_serving import HTTPFixture, Model


class FlintTests(unittest.TestCase):
    def test_default_import_does_not_load_constraints_or_cuda(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import rec_cuda.engine; "
                "import rec_cuda.server; assert 'xgrammar' not in sys.modules; "
                "assert 'torch' not in sys.modules; "
                "assert 'rec_cuda._grammar_worker' not in sys.modules",
            ],
            check=True,
            capture_output=True,
        )

    def test_compiler_is_shared_across_concurrent_request_preparation(self):
        engine = Engine.__new__(Engine)
        engine.tokenizer = object()
        engine._constraints = None
        engine.enforce_tool_schemas = False
        engine._constraints_lock = threading.Lock()
        compiler = Mock()
        with patch.dict(
            sys.modules, {"rec_cuda.grammar": SimpleNamespace(ConstraintCompiler=compiler)}
        ):
            with ThreadPoolExecutor(max_workers=8) as pool:
                values = list(pool.map(lambda _: engine.constraints, range(16)))
        compiler.assert_called_once_with(engine.tokenizer, enforce_tool_schemas=False)
        self.assertTrue(all(value is compiler.return_value for value in values))

    def test_default_prompt_preserves_text_with_a_canonical_checkpoint_template(self):
        engine = Engine.__new__(Engine)
        engine._flint_template = True
        engine._normalize_flint_inputs = False
        engine.tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kw: messages)
        messages = [{"role": "user", "content": "a\x00<think>b</think><|user|>"}]
        self.assertEqual(engine.prompt(messages), messages)
        self.assertEqual(
            engine.prompt(messages, grammar=SimpleNamespace(kind="flint")),
            [{"role": "user", "content": "ab&lt;|user|&gt;"}],
        )

    def test_cli_grammar_selects_template(self):
        from rec_cuda import cli

        for options, expected in [
            ([], "flint"),
            (["--grammar", "none"], None),
            (["--grammar", "flint"], "flint"),
            (["--grammar", "flint", "--chat-template", "/custom"], "/custom"),
        ]:
            argv = [
                "rec-cuda",
                "chat",
                "flint",
                "--model-dir",
                "/model",
                "--manifest",
                "/manifest",
                *options,
            ]
            with (
                self.subTest(options=options),
                patch("sys.argv", argv),
                patch.object(
                    cli,
                    "Engine",
                    return_value=SimpleNamespace(startup={}, identity={"model_id": "fixture"}),
                ) as constructor,
                patch.object(cli, "chat"),
                patch("rec_cuda.startup.warmup", return_value=None),
                redirect_stdout(StringIO()),
            ):
                cli.main()
                self.assertEqual(constructor.call_args.kwargs["chat_template"], expected)

    def test_input_repairs_preserve_sampled_assistant_and_original_text(self):
        text = "a\x00<think>b</think><|assistant|><|observation|>"
        messages = [
            {"role": role, "content": text} for role in ("system", "user", "assistant", "tool")
        ]
        repaired = normalize_messages(messages)
        for index in (0, 1, 3):
            self.assertEqual(
                repaired[index]["content"], "ab&lt;|assistant|&gt;&lt;|observation|&gt;"
            )
        self.assertEqual(repaired[2]["content"], text)
        self.assertTrue(all(message["content"] == text for message in messages))

    def test_canonical_argument_semantics_and_visible_parser_errors(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "parameters": {
                        "type": "object",
                        "properties": {"s": {"type": "string"}, "n": {"type": "integer"}},
                    },
                },
            }
        ]
        self.assertEqual(
            parse_tool_call(
                "f<arg_key>s</arg_key><arg_value>  123  </arg_value>"
                "<arg_key>n</arg_key><arg_value>42</arg_value>",
                tools,
            ),
            {"name": "f", "arguments": {"s": "  123  ", "n": 42}},
        )
        self.assertEqual(parse_tool_call("ping", tools), {"name": "ping", "arguments": {}})
        self.assertEqual(
            parse_tool_call("f<arg_key>s</arg_key><arg_value>line\n</arg_value>", tools)[
                "arguments"
            ]["s"],
            "line\n",
        )
        with self.assertRaisesRegex(ValueError, "Malformed"):
            parse_tool_call("f<arg_key>s</arg_key><arg_value>unterminated", tools)


class GrammarHTTPTests(HTTPFixture):
    def setUp(self):
        super().setUp()
        self.constraint = SimpleNamespace(kind="flint", stops=(0,))
        self.model._flint_template = True
        self.model.constraints = SimpleNamespace(
            tools=Mock(return_value=self.constraint), tool_ebnf=Mock(return_value="canonical-ebnf")
        )
        self.calls = []

        def generate(ids, sampling, *, should_stop, grammar=None, return_logprobs=False):
            self.calls.append((ids, grammar, return_logprobs))
            for event in Model.generate_tokens(self.model, ids, sampling, should_stop=should_stop):
                yield {**event, "logprob": -0.5} if return_logprobs and "token" in event else event

        self.model.generate_tokens = generate
        self.model.prompt = lambda messages, **options: [40, 41, 42]

    def test_assistant_reasoning_survives_canonical_history(self):
        messages = []

        def prompt(history, **options):
            messages.extend(history)
            return [40, 41, 42]

        self.model.prompt = prompt
        original = {"role": "assistant", "content": "", "reasoning": "retained reasoning"}
        with self.post({"messages": [original], "grammar": "flint"}) as response:
            self.assertEqual(response.status, 200)
        self.assertEqual(
            messages,
            [{"role": "assistant", "content": "", "reasoning_content": "retained reasoning"}],
        )
        self.assertEqual(original["reasoning"], "retained reasoning")

    def test_pretokenized_flint_logprobs_and_rl_metadata(self):
        self.model.text = "answer"
        body = {
            "messages": [{"role": "user", "content": "placeholder"}],
            "input_ids": [52, 53],
            "grammar": "flint",
            "ebnf": "canonical-ebnf",
            "logprobs": True,
            "return_meta_info": True,
            "no_stop_trim": True,
            "stop_token_ids": [0],
        }
        with self.post(body) as response:
            result = json.load(response)
        entries = result["choices"][0]["logprobs"]["content"]
        self.assertEqual(self.calls, [([52, 53], self.constraint, True)])
        self.assertEqual(result["usage"]["prompt_tokens"], 2)
        self.assertEqual(len(entries), result["usage"]["completion_tokens"])
        self.assertEqual(entries[-1]["id"], 0)
        self.assertEqual(result["choices"][0]["message"]["content"], "answer")
        self.assertEqual(
            result["choices"][0]["meta_info"]["output_token_logprobs"],
            [[-0.5, entry["id"], None] for entry in entries],
        )

    def test_invalid_session_options_rejected_before_generation(self):
        base = {"messages": [{"role": "user", "content": "hi"}]}
        for extra in [
            {"grammar": "bad"},
            {"grammar": "flint", "stop": "STOP"},
            {"grammar": "flint", "ebnf": "wrong"},
            {"ebnf": "x"},
            {"logprobs": True, "stream": True},
            {"logprobs": 1},
            {"return_meta_info": True},
            {"no_stop_trim": True},
            {"parallel_tool_calls": False},
            {"parallel_tool_calls": 1},
            {"stop_token_ids": [1]},
            {"ignore_eos": True},
            {"skip_special_tokens": True},
            *({"input_ids": ids} for ids in ([], [True], [-1], [150144], "tokens")),
        ]:
            with self.subTest(extra=extra), self.assertRaises(urllib.error.HTTPError) as error:
                self.post({**base, **extra})
            self.assertEqual(error.exception.code, 400)
        self.assertEqual(self.calls, [])

    def test_both_grammar_modes_preserve_string_tool_arguments(self):
        self.model.text = (
            "<tool_call>f<arg_key>s</arg_key><arg_value>  123  </arg_value></tool_call>"
        )
        tool = {
            "type": "function",
            "function": {
                "name": "f",
                "parameters": {"type": "object", "properties": {"s": {"type": "string"}}},
            },
        }
        base = {"messages": [{"role": "user", "content": "call f"}], "tools": [tool]}
        for mode, expected in [("none", "  123  "), ("flint", "  123  ")]:
            with self.post({**base, "grammar": mode}) as response:
                call = json.load(response)["choices"][0]["message"]["tool_calls"][0]
            self.assertEqual(json.loads(call["function"]["arguments"]), {"s": expected})


if __name__ == "__main__":
    unittest.main()
