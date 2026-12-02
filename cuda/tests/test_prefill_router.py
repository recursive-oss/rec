import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

R = Path(__file__).parents[1] / "src/rec_cuda/_engine"


def function(file, name):
    return next(
        n
        for n in ast.parse((R / file).read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == name
    )


class Tests(unittest.TestCase):
    def test_router_short_rows_and_masked_gemm_tails(self):
        calls = []

        class Kernel:
            def __init__(self, name):
                self.name = name

            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    calls.append((self.name, grid, args, kwargs))

                return launch

        node = function("prefill_common.py", "router_prefill")
        env = dict(
            router=Kernel("row"),
            router_gemm=Kernel("gemm"),
            triton=SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
        )
        exec(
            compile(ast.Module(body=[node], type_ignores=[]), "<actual-router-dispatch>", "exec"),
            env,
        )
        for count in (1, 31, 32, 33, 1024, 1025, 2047, 2048):
            env["router_prefill"]("input", "weights", "output", count)
            name, grid, args, kwargs = calls[-1]
            if count < 32:
                self.assertEqual((name, grid), ("row", (64, count)))
                self.assertEqual(kwargs, dict(num_warps=4, enable_fp_fusion=False))
            else:
                self.assertEqual((name, grid), ("gemm", ((count + 15) // 16, 8)))
                self.assertEqual(args, ("input", "weights", "output", count, 16, 32, 32))
                self.assertEqual(kwargs, dict(num_warps=4, num_stages=2, enable_fp_fusion=False))


if __name__ == "__main__":
    unittest.main()
