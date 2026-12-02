import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from rec_cuda.checkpoint import validate


class CheckpointIdentityTests(unittest.TestCase):
    def profile(self, root, weight=b"first", **settings):
        config = {
            "num_hidden_layers": 49,
            "hidden_size": 2048,
            "num_experts_per_tok": 6,
            "max_position_embeddings": 262144,
        }
        files = {
            "config.json": json.dumps(config).encode(),
            "model.safetensors.index.json": b'{"weight_map":{"weight":"model.safetensors"}}',
            "tokenizer.json": b"{}",
            "tokenizer_config.json": b"{}",
            "model.safetensors": weight,
        }
        for name, data in files.items():
            (root / name).write_bytes(data)
        manifest = {
            "model_id": "flint",
            "weight_format": "nvfp4",
            "kv_format": "fp8_e4m3",
            "kv_scales": [[1.0, 1.0]] * 49,
            "max_context": 262144,
            "checkpoint_max_context": 262144,
            "checkpoint_files": {
                name: hashlib.sha256(data).hexdigest() for name, data in files.items()
            },
            **settings,
        }
        path = root / "profile.json"
        path.write_text(json.dumps(manifest))
        return path

    def test_same_name_does_not_hide_different_weights_or_cache_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = validate(root, self.profile(root))
            second = validate(root, self.profile(root, weight=b"second"))
            self.assertEqual(first["model_id"], second["model_id"])
            self.assertNotEqual(first["checkpoint_files_sha256"], second["checkpoint_files_sha256"])
            calibrated = validate(
                root, self.profile(root, weight=b"second", kv_scales=[[0.5, 0.25]] * 49)
            )
            self.assertEqual(
                second["checkpoint_files_sha256"], calibrated["checkpoint_files_sha256"]
            )
            self.assertNotEqual(second["profile_sha256"], calibrated["profile_sha256"])

    def test_reported_fingerprints_are_computed_after_file_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = self.profile(
                root, checkpoint_files_sha256="unverified", profile_sha256="label"
            )
            identity = validate(root, profile)
            self.assertNotEqual(identity["checkpoint_files_sha256"], "unverified")
            self.assertNotEqual(identity["profile_sha256"], "label")
            (root / "model.safetensors").write_bytes(b"changed without updating profile")
            with self.assertRaisesRegex(ValueError, "Checkpoint hash mismatch"):
                validate(root, profile)


if __name__ == "__main__":
    unittest.main()
