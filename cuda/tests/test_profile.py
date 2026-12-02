import json
import struct
import unittest
from pathlib import Path

PROFILE = Path(__file__).resolve().parents[1] / "profiles/flint-nvfp4.json"


class ProfileTests(unittest.TestCase):
    def test_kv_scales_are_float32(self):
        # Prefill takes each scale's float32 reciprocal and asserts the scale is exact.
        for pair in json.loads(PROFILE.read_text())["kv_scales"]:
            for scale in pair:
                self.assertEqual(struct.unpack("<f", struct.pack("<f", scale))[0], scale)


if __name__ == "__main__":
    unittest.main()
