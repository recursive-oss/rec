import ast
import math
import struct
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from rec_cuda.prefix import PREFILL_CHUNK_SIZE

SOURCE = Path(__file__).resolve().parents[1] / "src/rec_cuda"


def load_definitions(path, names, namespace):
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


def matrix(n=5120, k=2048, bits=4, ndim=2):
    return SimpleNamespace(
        n=n, k=k, storage_bits=bits, packed=SimpleNamespace(ndim=ndim, device="cuda")
    )


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.reciprocal = load_definitions(
            SOURCE / "prefill.py", {"reciprocal_fp32"}, dict(math=math, struct=struct)
        )["reciprocal_fp32"]

    def test_reciprocal_is_rounded_before_kernel_argument_conversion(self):
        self.assertEqual(self.reciprocal(3.0), 0.3333333432674408)
        self.assertEqual(self.reciprocal(0.00390625), 256.0)

    def test_unqualified_calibration_values_are_rejected(self):
        for scale in (0.0, -1.0, math.inf, math.nan, 0.1):
            with self.subTest(scale=scale), self.assertRaises(AssertionError):
                self.reciprocal(scale)


class DispatchTests(unittest.TestCase):
    def setUp(self):
        dense = load_definitions(SOURCE / "_engine/prefill_dense.py", {"eligible"}, {})
        self.dense = SimpleNamespace(eligible=dense["eligible"], project=Mock())
        namespace = load_definitions(
            SOURCE / "_engine/prefill_project.py",
            {"Batch"},
            {"prefill_dense": self.dense},
        )
        self.Batch = namespace["Batch"]
        self.original = Mock()
        self.Batch.project_native = self.original

    def test_dense_shapes_and_threshold(self):
        for n, k, swiglu in [
            (5120, 2048, False),
            (2048, 4096, False),
            (2048, 2048, True),
            (2048, 1024, False),
            (12288, 2048, True),
            (2048, 6144, False),
        ]:
            for count in [1, 31, 32, 33, 2048]:
                self.dense.project.reset_mock()
                self.original.reset_mock()
                self.Batch(count).project(matrix(n, k), "x", "y", swiglu=swiglu)
                self.assertEqual(self.dense.project.call_count, int(count >= 32))
                self.assertEqual(self.original.call_count, int(count < 32))

    def test_unqualified_dense_semantics_use_original(self):
        for weight, flags in [
            (matrix(), {"selected": True}),
            (matrix(), {"per_expert": True}),
            (matrix(), {"order": object()}),
            (matrix(), {"swiglu": True}),
            (matrix(bits=3), {}),
            (matrix(ndim=3), {}),
            (matrix(n=150144), {}),
        ]:
            self.original.reset_mock()
            self.Batch(2048).project(weight, "x", "y", **flags)
            self.original.assert_called_once_with(
                weight,
                "x",
                "y",
                selected=flags.get("selected", False),
                per_expert=flags.get("per_expert", False),
                swiglu=flags.get("swiglu", False),
                order=flags.get("order"),
            )
        self.dense.project.assert_not_called()


class DenseCacheTests(unittest.TestCase):
    def test_unpack_once_per_matrix_and_no_cache_after_failed_launch(self):
        launch = Mock()

        class Unpack:
            def __getitem__(self, grid):
                return launch

        torch = SimpleNamespace(
            empty=Mock(side_effect=lambda *a, **k: object()), bfloat16="bf16", uint8="u8"
        )
        env = load_definitions(
            SOURCE / "_engine/prefill_dense.py",
            {"prepare"},
            {
                "torch": torch,
                "triton": SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
                "unpack_dense": Unpack(),
            },
        )
        first, second = matrix(), matrix()
        first.scales = second.scales = SimpleNamespace(view=lambda dtype: "scales")
        a = env["prepare"](first)
        self.assertIs(a, env["prepare"](first))
        self.assertIsNot(a, env["prepare"](second))
        self.assertEqual(launch.call_count, 2)
        third = matrix()
        third.scales = first.scales
        launch.side_effect = RuntimeError("launch failed")
        with self.assertRaisesRegex(RuntimeError, "launch failed"):
            env["prepare"](third)
        self.assertFalse(hasattr(third, "_prefill_weights"))


def simulate_prefill(cancel=False, callback=True, rotary=False, cancel_after_attention=False):
    events = []

    class Tensor:
        device = "fake"

        def __getitem__(self, key):
            return self

        def copy_(self, value):
            events.append("copy")

        def fill_(self, value):
            events.append(("position", value))

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            return lambda *args, **kwargs: events.append(self.name)

    class Kernels:
        def __getattr__(self, name):
            return Kernel(name)

    class Batch:
        def __init__(self, *args):
            pass

        def project(self, *args, **kwargs):
            events.append("project")

    def sync():
        events.append("sync")

    torch = SimpleNamespace(
        bfloat16=0,
        float32=1,
        int32=2,
        empty=lambda *a, **k: Tensor(),
        zeros=lambda *a, **k: Tensor(),
        tensor=lambda *a, **k: Tensor(),
        cuda=SimpleNamespace(synchronize=sync),
    )
    triton = SimpleNamespace(
        cdiv=lambda n, d: (n + d - 1) // d, next_power_of_2=lambda n: 1 << (n - 1).bit_length()
    )
    env = load_definitions(
        SOURCE / "prefill.py",
        {"run", "reciprocal_fp32"},
        dict(
            math=math,
            PREFILL_CHUNK_SIZE=PREFILL_CHUNK_SIZE,
            struct=struct,
            torch=torch,
            triton=triton,
            Batch=Batch,
            common=Kernels(),
            kernels=Kernels(),
            global_attention=lambda *a: events.append("global_attention"),
            sliding_attention_stream=Kernel("sliding_attention"),
        ),
    )
    layers = []
    for _ in range(49):
        cache = SimpleNamespace(
            grow=lambda n: None,
            write=lambda *a: events.append("kv_write"),
            banked=False,
            span=65536,
        )
        layers.append(
            SimpleNamespace(
                rotary=rotary,
                cache=cache,
                norm=None,
                qkv=None,
                qn=None,
                kn=None,
                native=SimpleNamespace(ks=1, vs=1, block=128, parts=1, split_reduction=False),
                keys=None,
                values=None,
                capacity=65536,
                sinks=None,
                out=None,
                post_norm=None,
                width=1024,
                shared_gu=None,
                shared_down=None,
                moe=False,
            )
        )
    engine = SimpleNamespace(
        hidden=Tensor(),
        normalized=Tensor(),
        embedding=None,
        layers=layers,
        capacity=65536,
        kv_dtype=0,
        final_norm=None,
        logits=None,
        head=SimpleNamespace(project=lambda *a: events.append("head")),
        position=Tensor(),
    )
    committed, polls = 0, 0

    def commit(n):
        nonlocal committed
        sync()
        committed = n
        events.append(("commit", n))

    def should_stop():
        nonlocal polls
        if cancel and committed == 2048:
            polls += 1

            return polls >= (4 if cancel_after_attention else 3)
        return False

    result = env["run"](
        engine,
        list(range(4096)),
        0,
        should_stop=should_stop,
        on_commit=commit if callback else None,
    )
    return result, events


class PrefillCancellationTests(unittest.TestCase):
    def test_normal_path_syncs_at_commits(self):
        result, events = simulate_prefill()
        self.assertEqual(result, 4096)
        self.assertEqual(events.count("sync"), 2)
        self.assertEqual(events.count("kv_write"), 98)
        self.assertEqual(events[-1], ("commit", 4096))

    def test_cancel_after_partial_chunk_drains_and_returns_prior_commit(self):
        result, events = simulate_prefill(cancel=True)
        self.assertEqual(result, 2048)
        self.assertIn(("commit", 2048), events)
        self.assertNotIn(("commit", 4096), events)
        self.assertEqual(events[-2:], ["stage_qk", "sync"])

    def test_direct_caller_keeps_chunk_barriers(self):
        result, events = simulate_prefill(callback=False)
        self.assertEqual(result, 4096)
        self.assertEqual(events[0], "sync")
        self.assertEqual(events.count("sync"), 2)

    def test_attention_dispatch_and_post_submission_cancellation(self):
        for rotary, expected in [(False, "global_attention"), (True, "sliding_attention")]:
            with self.subTest(rotary=rotary):
                result, events = simulate_prefill(rotary=rotary)
                self.assertEqual(result, 4096)
                self.assertEqual(events.count(expected), 98)
                self.assertEqual(events.count("sync"), 2)
                result, events = simulate_prefill(
                    cancel=True, rotary=rotary, cancel_after_attention=True
                )
                self.assertEqual(result, 2048)
                self.assertEqual(events.count("kv_write"), 49)
                self.assertEqual(events[-2:], [expected, "sync"])
                self.assertNotIn(("commit", 4096), events)


if __name__ == "__main__":
    unittest.main()
