import unittest

from rec_mlx.kernels.device import profile_for_device


class DeviceProfileTests(unittest.TestCase):
    def test_only_ultra_splits_qkv_heads(self):
        chips = {
            ("applegpu_g16s", "Apple M4 Pro"): False,
            ("applegpu_g16s", "Apple M4 Max"): False,
            ("applegpu_g17s", "Apple M5 Pro"): False,
            ("applegpu_g17s", "Apple M5 Max"): False,
            ("applegpu_g17d", "Apple M5 Ultra"): True,
        }
        for (architecture, name), split in chips.items():
            profile = profile_for_device({"architecture": architecture, "device_name": name})
            self.assertEqual(profile.split_qkv, split, name)
