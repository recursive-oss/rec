#!/usr/bin/env python3
"""Describe a published flat CUDA export and hash-verified profile for rec's CUDA backend."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--profile",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "cuda/profiles/flint-nvfp4.json",
    )
    parser.add_argument(
        "--base-url",
        required=True,
        help="Immutable HTTPS directory with all named files",
    )
    parser.add_argument("--arch", choices=("arm64", "amd64"), required=True)
    parser.add_argument("--gpu-family", action="append", required=True)
    parser.add_argument("--min-driver", required=True)
    parser.add_argument("--unified-memory", action="store_true")
    parser.add_argument("--min-ram-gib", type=int, default=32)
    parser.add_argument(
        "--min-vram-gib",
        type=int,
        required=True,
        help="Available GPU or unified memory required by the qualified context",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--context",
        type=int,
        help="total context tokens; defaults to the engine profile limit",
    )
    args = parser.parse_args()
    if args.min_ram_gib < 1:
        parser.error("min-ram-gib must be positive")
    if args.min_vram_gib < 1:
        parser.error("min-vram-gib must be positive")
    profile = json.loads(args.profile.read_text())
    if "config.json" not in profile["checkpoint_files"]:
        parser.error("profile must include config.json")
    maximum = profile["max_context"]
    if type(maximum) is not int or maximum < 256:
        parser.error("profile must declare an integer max_context of at least 256")
    context = maximum if args.context is None else args.context
    if not 256 <= context <= maximum:
        parser.error(f"context must be between 256 and {maximum}")
    files = []
    if args.profile.name in profile["checkpoint_files"]:
        parser.error("profile basename collides with a model file")
    for name, expected in profile["checkpoint_files"].items():
        if Path(name).name != name:
            parser.error("checkpoint filenames must be basenames")
        path = args.model_dir / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            parser.error(f"checkpoint hash mismatch: {name}")
        files.append(
            dict(
                name=name,
                url=args.base_url.rstrip("/") + "/" + quote(name),
                size=path.stat().st_size,
                sha256=digest,
            )
        )
    files.append(
        dict(
            name=args.profile.name,
            url=args.base_url.rstrip("/") + "/" + quote(args.profile.name),
            size=args.profile.stat().st_size,
            sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(),
        )
    )
    args.output.write_text(
        json.dumps(
            dict(
                schema=1,
                model="flint",
                revision=profile["model_id"],
                development=True,
                engine="cuda",
                os="linux",
                arch=args.arch,
                backend="cuda",
                context=context,
                max_context=maximum,
                min_ram_bytes=args.min_ram_gib * 1024**3,
                min_vram_bytes=args.min_vram_gib * 1024**3,
                gpu_families=args.gpu_family,
                min_driver=args.min_driver,
                unified_memory=args.unified_memory,
                entry=args.profile.name,
                files=files,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
