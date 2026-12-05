import unittest

import mlx.core as mx
import numpy as np

from rec_mlx.kernels import int4_dot, megakernel
from rec_mlx.kernels.kv_teams import function

SOURCE = """
    uint t=thread_position_in_grid.x;
    float v[16];
    float sum=load16(xs+t*16,v);
    out[2*t]=dot16(ws+t*8,v,float(scales[t]),float(biases[t]),sum);
    out[2*t+1]=dot16_w197_bias23(ws+t*8,v,float(scales[t]),float(biases[t]),sum);
"""


@unittest.skipUnless(mx.metal.is_available(), "requires Apple Metal")
class WideInt4DotTests(unittest.TestCase):
    def test_products_and_sums_are_unchanged(self):
        names = ("load16", "dot16", "dot16_w197_bias23")
        base = "\n".join(function(megakernel._HEADER, name) for name in names)
        alignment = megakernel._LAYOUT["weight_alignment"]
        headers = {"base": base, "wide": int4_dot.transform(base, megakernel._BODY, alignment)}
        count = 1 << 16
        rng = np.random.default_rng(0)
        # BF16 exponents from subnormal to 2^23; half the rows keep all 16 inputs within a
        # narrow band so sums of flushed or underflowing scaled terms stay visible.
        exponent = rng.integers(0, 151, count * 16)
        band = np.repeat(rng.integers(0, 148, count), 16) + rng.integers(0, 4, count * 16)
        exponent[count * 8 :] = band[count * 8 :]
        bits = (rng.integers(0, 2, count * 16) << 15) | (exponent << 7)
        bits |= rng.integers(0, 128, count * 16)
        small = (rng.standard_normal(2 * count) * 0.01).astype(np.float32).view(np.uint32) >> 16
        inputs = [
            mx.array(bits.astype(np.uint16)).view(mx.bfloat16),
            mx.array(rng.integers(0, 256, count * 8, dtype=np.uint8)),
            mx.array(small[:count].astype(np.uint16)).view(mx.bfloat16),
            mx.array(small[count:].astype(np.uint16)).view(mx.bfloat16),
        ]
        results = {}
        for name, header in headers.items():
            kernel = megakernel._metal(
                name=f"int4_dot_{name}",
                input_names=["xs", "ws", "scales", "biases"],
                output_names=["out"],
                header=header,
                source=SOURCE,
                compile_options={"math_mode": "safe"},
            )
            (out,) = kernel(
                inputs=inputs,
                grid=(count, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(2 * count,)],
                output_dtypes=[mx.float32],
            )
            results[name] = np.array(out.view(mx.uint32))
        self.assertNotEqual(headers["base"], headers["wide"])
        self.assertTrue(results["base"].any())
        self.assertTrue(np.array_equal(results["base"], results["wide"]))


if __name__ == "__main__":
    unittest.main()
