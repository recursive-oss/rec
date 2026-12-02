import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(directory, manifest_path):
    profile = manifest_path.read_bytes()
    manifest = json.loads(profile)
    if manifest["weight_format"] != "nvfp4" or manifest["kv_format"] != "fp8_e4m3":
        raise ValueError("This profile requires NVFP4 weights and calibrated FP8 E4M3 KV")
    files = manifest["checkpoint_files"]
    config = json.loads((directory / "config.json").read_text())
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    required = {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    }
    required.update(index["weight_map"].values())
    if not required.issubset(files):
        raise ValueError("Manifest must pin configuration, tokenizer, index and all weight shards")
    for name, expected in files.items():
        if Path(name).name != name:
            raise ValueError("Checkpoint filenames must be basenames")
        if digest(directory / name) != expected:
            raise ValueError(f"Checkpoint hash mismatch: {name}")
    if (config["num_hidden_layers"], config["hidden_size"], config["num_experts_per_tok"]) != (
        49,
        2048,
        6,
    ):
        raise ValueError("Expected the 49-layer, hidden-2048, top-6 Flint architecture")
    if len(manifest["kv_scales"]) != 49:
        raise ValueError("Profile must include 49 KV scale pairs")
    if not all(
        len(pair) == 2 and all(value > 0 for value in pair) for pair in manifest["kv_scales"]
    ):
        raise ValueError("KV scales must be positive key/value pairs")
    if config["max_position_embeddings"] != manifest["checkpoint_max_context"]:
        raise ValueError("Checkpoint context metadata does not match the profile")
    if manifest["max_context"] != 262144:
        raise ValueError("Expected a 262144-token runtime capacity")
    return {
        **manifest,
        "profile_sha256": hashlib.sha256(profile).hexdigest(),
        "checkpoint_files_sha256": hashlib.sha256(
            json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
