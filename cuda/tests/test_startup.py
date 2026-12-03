import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rec_cuda import cli
from rec_cuda.engine import Sampling
from rec_cuda.startup import warmup


class StartupTests(unittest.TestCase):
    def engine(self, *, context=8192, failure=False):
        engine = SimpleNamespace(
            context_limit=context,
            prompt=Mock(return_value=list(range(2048))),
            reset=Mock(),
            constraints=SimpleNamespace(tools=Mock(return_value="constraint")),
            closed=False,
        )

        def generate(ids, settings, **options):
            engine.request = (ids, settings, options)
            try:
                yield {"token": 7}
                if failure:
                    raise RuntimeError("inference failed")
                yield {"metrics": {"prompt_tokens": len(ids), "generated_tokens": 1}}
            finally:
                engine.closed = True

        engine.generate_tokens = generate
        return engine

    def test_prepares_selected_policy_and_discards_prompt_state(self):
        engine = self.engine()
        settings = Sampling(temperature=0.7, top_p=0.95, top_k=20, seed=42)
        result = warmup(engine, settings, grammar_mode="flint")
        ids, actual, options = engine.request
        self.assertEqual(ids, list(range(1024, 2048)))
        self.assertEqual(options, {"grammar": "constraint"})
        self.assertEqual(
            actual, Sampling(temperature=0.7, top_p=0.95, top_k=20, seed=42, max_tokens=9)
        )
        self.assertEqual(engine.reset.call_count, 2)
        self.assertTrue(engine.closed)
        self.assertEqual(result["prompt_tokens"], 1024)
        self.assertEqual(result["generated_tokens"], 1)
        self.assertGreaterEqual(result["seconds"], 0)
        self.assertEqual(settings.max_tokens, 1024)

    def test_small_context_preserves_space_for_output(self):
        engine = self.engine(context=16)
        warmup(engine, Sampling())
        ids, settings, options = engine.request
        self.assertEqual(len(ids), 15)
        self.assertEqual(settings.max_tokens, 1)
        self.assertEqual(options, {})
        engine.constraints.tools.assert_not_called()

    def test_failure_propagates_after_request_cleanup(self):
        engine = self.engine(failure=True)
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            warmup(engine, Sampling())
        self.assertTrue(engine.closed)
        self.assertEqual(engine.reset.call_count, 2)

    def test_close_failure_still_discards_prompt_state(self):
        engine = self.engine()

        def generate(*args, **kwargs):
            try:
                yield {"metrics": {"prompt_tokens": 1024, "generated_tokens": 1}}
            finally:
                raise RuntimeError("close failed")

        engine.generate_tokens = generate
        with self.assertRaisesRegex(RuntimeError, "close failed"):
            warmup(engine, Sampling())
        self.assertEqual(engine.reset.call_count, 2)

    def invoke_cli(self, *options, failure=False):
        output = StringIO()
        engine = SimpleNamespace(startup={"load_seconds": 2}, identity={"model_id": "test"})
        result = {"seconds": 1, "prompt_tokens": 1024, "generated_tokens": 9}
        with (
            patch(
                "sys.argv",
                [
                    "rec-cuda",
                    "warmup",
                    "flint",
                    "--model-dir",
                    "/model",
                    "--manifest",
                    "/manifest",
                    *options,
                ],
            ),
            patch.object(cli, "Engine", return_value=engine),
            patch(
                "rec_cuda.startup.warmup",
                return_value=result,
                side_effect=RuntimeError("warmup failed") if failure else None,
            ) as prepare,
            patch.object(cli, "chat") as chat,
            redirect_stdout(output),
        ):
            if failure:
                with self.assertRaisesRegex(RuntimeError, "warmup failed"):
                    cli.main()
                self.assertEqual(output.getvalue(), "")
            else:
                cli.main()
            chat.assert_not_called()
        return output.getvalue(), prepare

    def test_warmup_command_reports_preparation_then_exits(self):
        output, prepare = self.invoke_cli()
        prepare.assert_called_once()
        row = json.loads(output)
        self.assertEqual(row["event"], "ready")
        self.assertEqual(row["load_seconds"], 2)
        self.assertEqual(row["warmup"]["seconds"], 1)

    def test_disabled_preparation_does_not_run_a_request(self):
        output, prepare = self.invoke_cli("--warmup-tokens", "0")
        prepare.assert_not_called()
        self.assertIsNone(json.loads(output)["warmup"])

    def test_failure_never_announces_ready(self):
        self.invoke_cli(failure=True)


if __name__ == "__main__":
    unittest.main()
