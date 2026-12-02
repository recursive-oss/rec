import re
import unittest

import mlx.core as mx

from rec_mlx.kernels import megakernel
from rec_mlx.kernels.kv_teams import function


def rendered(text, group_size):
    return text.replace("__QUANT_GROUP__", str(group_size)).replace(
        "__HIDDEN_GROUPS__", str(2048 // group_size)
    )


@unittest.skipUnless(mx.metal.is_available(), "requires Apple Metal")
class QuantizedProjectionTests(unittest.TestCase):
    def test_head_projection_matches_mlx_for_each_group_size(self):
        matrix = re.search(r"struct Matrix \{.*?\};", megakernel._HEADER, re.S).group(0)
        helpers = [function(megakernel._HEADER, name) for name in ("load16", "dot16")]
        projection = "template<uint K>\n" + function(megakernel._HEADER, "q4")
        head_offset = next(
            line.strip() for line in megakernel._BODY.splitlines() if "m.s+=local*128*" in line
        )
        mx.random.seed(0)
        dense = (mx.random.normal((512, 2048)) * 0.02).astype(mx.bfloat16)
        x = mx.random.normal((2048,)).astype(mx.bfloat16)
        for group_size in (32, 64):
            kernel = megakernel._metal(
                name=f"head_projection_group{group_size}",
                input_names=["w", "s", "b", "x", "head"],
                output_names=["out"],
                header=rendered("\n".join([matrix, *helpers, projection]), group_size),
                source=rendered(
                    "uint lane=thread_index_in_simdgroup,sg=simdgroup_index_in_threadgroup;\n"
                    "uint local=head[0];\n"
                    "Matrix m={(const device uchar*)w,s,b,512u,2048u};\n"
                    f"{head_offset}\n"
                    "q4<2048>(m,x,out,lane,sg,8u);\n",
                    group_size,
                ),
            )
            weight, scales, biases = mx.quantize(dense, group_size=group_size, bits=4)
            for head in (0, 3):
                with self.subTest(group_size=group_size, head=head):
                    out = kernel(
                        inputs=[
                            weight.view(mx.uint8),
                            scales,
                            biases,
                            x,
                            mx.array([head], mx.uint32),
                        ],
                        grid=(256, 1, 1),
                        threadgroup=(256, 1, 1),
                        output_shapes=[(128,)],
                        output_dtypes=[mx.bfloat16],
                    )[0]
                    rows = slice(head * 128, head * 128 + 128)
                    expected = mx.quantized_matmul(
                        x[None],
                        weight[rows],
                        scales[rows],
                        biases[rows],
                        transpose=True,
                        group_size=group_size,
                        bits=4,
                    ).reshape(-1)
                    self.assertTrue(mx.array_equal(out, expected).item())
