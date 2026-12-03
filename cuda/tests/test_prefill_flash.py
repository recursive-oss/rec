import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from test_prefill_gemm import load_definitions, matrix

SOURCE = Path(__file__).resolve().parents[1] / "src/rec_cuda"


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.validate = load_definitions(
            SOURCE / "_engine/prefill_flash_backend.py", {"validate_backend"}, {}
        )["validate_backend"]

    def test_exact_backend_admitted_without_fallback(self):
        result = self.validate("2.11.0+cu130", True, None, "window_size_left window_size_right")
        self.assertTrue(result["direct_aten_op"])
        self.assertFalse(result["fallback"])

    def test_unqualified_version_override_or_interface_rejected(self):
        for version, available, implementation, schema in [
            ("2.11.0+cpu", True, None, "window_size_left window_size_right"),
            ("2.11.0+cu130", False, None, "window_size_left window_size_right"),
            ("2.11.0+cu130", True, "external", "window_size_left window_size_right"),
            ("2.11.0+cu130", True, None, "window_size_left"),
        ]:
            with self.subTest(version=version, implementation=implementation, schema=schema):
                with self.assertRaises(RuntimeError):
                    self.validate(version, available, implementation, schema)


class DenseLaunchTests(unittest.TestCase):
    def test_actual_tile_boundary_and_tail_launch(self):
        class Launch:
            def __getitem__(self, grid):
                self.grid = grid
                return self.call

        kernel = Launch()
        kernel.call = Mock()
        prepare = Mock(return_value="unpacked")
        env = load_definitions(
            SOURCE / "_engine/prefill_dense.py",
            {"project"},
            dict(
                torch=SimpleNamespace(bfloat16="bf16"),
                triton=SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
                prepare=prepare,
                kernel=kernel,
            ),
        )
        for n, k, swiglu in [
            (5120, 2048, False),
            (2048, 4096, False),
            (2048, 2048, True),
            (2048, 1024, False),
            (12288, 2048, True),
            (2048, 6144, False),
        ]:
            weight = matrix(n, k)
            weight.global_scales = "scales"
            for count in (33, 1023, 1024, 1025, 2047, 2048):
                with self.subTest(shape=(n, k), count=count):
                    size = n // 2 if swiglu else n
                    x = SimpleNamespace(
                        dtype="bf16", is_contiguous=lambda: True, numel=lambda: count * k
                    )
                    y = SimpleNamespace(is_contiguous=lambda: True, numel=lambda: count * size)
                    env["project"](weight, x, y, count, swiglu=swiglu)
                    extension = (n, k, swiglu) in {(12288, 2048, True), (2048, 6144, False)}
                    bm, bn = (64, 64) if count >= 1024 and not extension else (16, 32)
                    self.assertEqual(kernel.grid, ((count + bm - 1) // bm, (size + bn - 1) // bn))
                    self.assertEqual(kernel.call.call_args.args[-3:], (bm, bn, 64))
                    self.assertEqual(
                        kernel.call.call_args.kwargs,
                        dict(num_warps=4, num_stages=2, enable_fp_fusion=False),
                    )
        prepare.assert_called()


class DynamicShapeTests(unittest.TestCase):
    def test_prompt_lengths_are_runtime_scalars(self):

        cases = [
            ("prefill_dense.py", "kernel", {"M"}),
            ("prefill_common.py", "router_gemm", {"COUNT"}),
            ("prefill_flash_kernels.py", "gather_kv", {"ORIGIN", "BEGIN", "LENGTH"}),
            ("prefill_flash_kernels.py", "apply_sink", {"Q"}),
        ]
        for filename, name, dynamic in cases:
            with self.subTest(kernel=name):
                tree = ast.parse((SOURCE / "_engine" / filename).read_text())
                function = next(
                    n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name
                )
                keywords = function.decorator_list[0].keywords
                excluded = ast.literal_eval(
                    next(k.value for k in keywords if k.arg == "do_not_specialize")
                )
                self.assertLessEqual(dynamic, set(excluded))
                args = {a.arg: a for a in function.args.args}
                for argument in dynamic:
                    self.assertIsNone(args[argument].annotation)

    def test_persistent_decode_partition_has_no_missing_or_duplicate_parts(self):
        tree = ast.parse((SOURCE / "_engine/attention.py").read_text())
        kernel = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "tensor_parts_kernel"
        )
        stride = next(
            n.value
            for n in kernel.body
            if isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id == "stride"
        )
        attention = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Attention"
        )
        attend = next(
            n for n in attention.body if isinstance(n, ast.FunctionDef) and n.name == "attend"
        )
        launch = next(
            n
            for n in ast.walk(attend)
            if isinstance(n, ast.Subscript)
            and isinstance(n.value, ast.Name)
            and n.value.id == "tensor_parts_kernel"
        )
        grid = launch.slice.elts[1]
        for parts in (1, 255, 256, 257, 511, 512, 513, 2048):
            persistent = parts > 256
            step = eval(
                compile(ast.Expression(stride), "<actual stride>", "eval"),
                {"PERSISTENT": persistent},
            )
            workers = eval(
                compile(ast.Expression(grid), "<actual grid>", "eval"),
                {"self": SimpleNamespace(parts=parts, split_reduction=persistent)},
            )
            self.assertEqual(step, 512 if persistent else 1)
            for active in (1, min(parts, 513), parts):
                visited = [
                    p
                    for worker in range(workers)
                    for p in range(worker, active if persistent else min(worker + 1, active), step)
                ]
                self.assertEqual(sorted(visited), list(range(active)))


if __name__ == "__main__":
    unittest.main()
