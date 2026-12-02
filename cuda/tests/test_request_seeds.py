import contextlib
import io
import unittest
from unittest.mock import patch

from rec_cuda.cli import chat
from rec_cuda.engine import Sampling
from rec_cuda.server import prepare
from test_serving import Model


class RequestSeedTests(unittest.TestCase):
    def test_unseeded_requests_use_shared_defaults(self):
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}
        defaults = Sampling(temperature=0.7, top_p=0.95, top_k=20, seed=42)
        first = prepare(Model(), body, defaults, grammar_mode="none")[1]
        second = prepare(Model(), body, defaults, grammar_mode="none")[1]
        self.assertEqual(first, second)
        self.assertEqual(first.seed, 42)
        self.assertEqual((first.temperature, first.top_p, first.top_k), (0.7, 0.95, 20))
        self.assertNotIn("seed", body)

    def test_explicit_seeds_remain_replayable(self):
        for seed in (0, 42, 2**63 + 17):
            body = {"messages": [{"role": "user", "content": "hi"}], "seed": seed}
            with self.subTest(seed=seed):
                first = prepare(Model(), body, Sampling(), grammar_mode="none")[1]
                second = prepare(Model(), body, Sampling(), grammar_mode="none")[1]
            self.assertEqual(first, second)
            self.assertEqual(first.seed, seed)

    def test_invalid_explicit_seed_still_rejected(self):
        for seed in (None, True, -1, 2**64):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                prepare(
                    Model(),
                    {"messages": [{"role": "user", "content": "hi"}], "seed": seed},
                    Sampling(),
                    grammar_mode="none",
                )

    def test_chat_turns_and_metrics_use_shared_seed(self):
        settings = []

        class ChatModel:
            identity = {"model_id": "fixture"}

            def generate(self, messages, sampling):
                settings.append(sampling)
                yield {"text": "answer"}
                yield {"metrics": {"generated_tokens": 1}}

        with (
            patch("builtins.input", side_effect=["first", "second", "/quit"]),
            patch("rec_cuda.cli.record") as record,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            chat(ChatModel(), Sampling(), None, grammar_mode="none")
        self.assertEqual([s.seed for s in settings], [0, 0])
        self.assertEqual([call.args[2] for call in record.call_args_list], settings)


if __name__ == "__main__":
    unittest.main()
