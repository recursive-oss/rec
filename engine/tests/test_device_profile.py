import unittest

from rec_mlx.kernels.device import profile_for_device


class DeviceProfileTests(unittest.TestCase):
    def test_ultra_only_kernel_rewrites(self):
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
            self.assertEqual(profile.wide_int4_dot, split, name)
            self.assertEqual(profile.ultra_attention, split, name)
            self.assertEqual(profile.pipeline_packets, split, name)
            self.assertEqual(profile.window_prefill, split, name)
            self.assertEqual(profile.causal_prefill, split, name)
            self.assertEqual(profile.deferred_kv_writes, split, name)
            self.assertEqual(profile.compact_kv, split, name)
            self.assertEqual(profile.grammar_fast_path, split, name)
