#!/usr/bin/env python3

import hashlib
import json
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = root / "packaging/flint-int4-mlx.json"
with tempfile.TemporaryDirectory(prefix="rec-cuda-manifest-") as td:
    work = Path(td)
    config = work / "config.json"
    config.write_text("{}\n")
    profile = work / "profile.json"
    profile.write_text(
        json.dumps(
            dict(
                model_id="fixture",
                max_context=262144,
                checkpoint_files={"config.json": hashlib.sha256(config.read_bytes()).hexdigest()},
            )
        )
    )
    output = work / "manifest.json"
    command = [
        sys.executable,
        str(root / "packaging/cuda-model-manifest.py"),
        "--model-dir",
        str(work),
        "--profile",
        str(profile),
        "--base-url",
        "https://example.com/model",
        "--arch",
        "amd64",
        "--gpu-family",
        "NVIDIA test GPU",
        "--min-driver",
        "580.1",
        "--output",
        str(output),
    ]
    for extra in ([], ["--min-vram-gib", "0"]):
        rejected = subprocess.run([*command, *extra], capture_output=True, text=True)
        assert rejected.returncode != 0 and "min-vram-gib" in rejected.stderr
        assert not output.exists()
    for budget in (24, 48):
        subprocess.run([*command, "--min-vram-gib", str(budget)], check=True)
        descriptor = json.loads(output.read_text())
        assert descriptor["min_vram_bytes"] == budget * 1024**3
        assert descriptor["context"] == 262144
    print("CUDA manifests require an explicit qualified memory budget")

with tempfile.TemporaryDirectory(prefix="rec-package-test-") as td:
    work = Path(td)
    m = json.loads(manifest.read_text())
    runtime = work / "runtime"
    (runtime / "python/bin").mkdir(parents=True)
    (runtime / "build.json").write_text(
        json.dumps({k: m[k] for k in ("engine", "os", "arch", "backend")})
    )
    server = runtime / "rec-mlx"
    server.write_text("#!/bin/sh\nexit 0\n")
    server.chmod(0o755)
    (runtime / "python/bin/README").write_text("nested runtime file\n")
    output = work / "rec-darwin-arm64"
    base = [
        sys.executable,
        str(root / "packaging/package.py"),
        "--manifest",
        str(manifest),
        "--version",
        "0.1.0-test",
        "--output",
        str(output),
    ]
    subprocess.run([*base, "--runtime-dir", str(runtime)], check=True)
    descriptor = json.loads(output.with_name(output.name + ".manifest.json").read_text())
    assert {f["name"] for f in descriptor["runtime_files"]} == {
        "rec-mlx",
        "python/bin/README",
    }, descriptor["runtime_files"]
    sha, size = output.with_name(output.name + ".meta").read_text().split()
    assert int(size) == output.stat().st_size
    (runtime / "build.json").write_text(
        json.dumps({**{k: m[k] for k in ("os", "arch", "backend")}, "engine": "other"})
    )
    rejected = subprocess.run(
        [*base, "--runtime-dir", str(runtime)], capture_output=True, text=True
    )
    assert rejected.returncode != 0 and "engine" in rejected.stderr, rejected.stderr
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        result = subprocess.run([str(output), "doctor"], text=True, capture_output=True)
        # CI Macs may fail the hardware requirement after the profile is reported.
        assert re.search(r"Engine +mlx \(metal\)", result.stdout), result.stdout + result.stderr
        assert (
            subprocess.check_output([str(output), "--version"], text=True).strip()
            == "rec 0.1.0-test"
        )
    print("Packaging, archive validation and runtime/manifest mismatch rejection passed")

with tempfile.TemporaryDirectory(prefix="rec-cuda-package-") as td:
    work = Path(td)
    runtime = work / "runtime"
    runtime.mkdir()
    server = runtime / "rec-cuda"
    server.write_text("#!/bin/sh\nexit 0\n")
    server.chmod(0o755)
    for arch in ("arm64", "amd64"):
        m = json.loads(manifest.read_text())
        m.update(
            engine="cuda",
            os="linux",
            arch=arch,
            backend="cuda",
            min_vram_bytes=24 << 30,
            gpu_families=["NVIDIA GB10"],
            min_driver="580.1",
            unified_memory=True,
        )
        source = work / "cuda.json"
        source.write_text(json.dumps(m))
        (runtime / "build.json").write_text(
            json.dumps({k: m[k] for k in ("engine", "os", "arch", "backend")})
        )
        output = work / f"rec-linux-{arch}"
        subprocess.run(
            [
                sys.executable,
                str(root / "packaging/package.py"),
                "--runtime-dir",
                str(runtime),
                "--manifest",
                str(source),
                "--version",
                "0.1.0-test",
                "--output",
                str(output),
                "--chunk-bytes",
                "1048576",
            ],
            check=True,
        )
        import hashlib
        import struct

        data = output.read_bytes()
        assert data[:4] == b"\x7fELF"
        assert data[-8:] == b"RECRT001"
        length = struct.unpack("<Q", data[-16:-8])[0]
        index = json.loads(data[-16 - length : -16])
        descriptor = json.loads(output.with_name(output.name + ".manifest.json").read_text())
        segment = index[descriptor["runtime_sha256"]]
        archive = data[segment["offset"] : segment["offset"] + segment["length"]]
        assert hashlib.sha256(archive).hexdigest() == descriptor["runtime_sha256"]
        reconstructed = bytearray()
        rows = output.with_name(output.name + ".parts").read_text().splitlines()
        assert len(rows) > 1
        for row in rows:
            digest, size, name = row.split()
            part = (work / name).read_bytes()
            assert len(part) == int(size) and hashlib.sha256(part).hexdigest() == digest
            reconstructed.extend(part)
        assert reconstructed == data
    print("CUDA ARM64/AMD64 binaries, appended archives and release part reconstruction passed")
