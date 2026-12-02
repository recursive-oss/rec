#!/usr/bin/env python3
"""Build a rec executable with an embedded runtime and model manifest."""

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tarfile
import tempfile
from pathlib import Path


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def payload(runtime_dir, manifest, archive):
    m = json.loads(manifest.read_text())
    metadata = json.loads((runtime_dir / "build.json").read_text())
    for key in ("engine", "os", "arch", "backend"):
        if metadata[key] != m[key]:
            raise ValueError(f"runtime and model disagree on {key}")
    files = []
    raw = archive.open("wb")
    # Fixed gzip timestamp makes equivalent payloads content-identical.
    compressed = gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="")
    with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for source in sorted(runtime_dir.rglob("*")):
            if source.is_symlink():
                raise ValueError(f"runtime payload cannot contain symlinks: {source}")
            if source == runtime_dir / "build.json" or source.is_dir():
                continue
            if not source.is_file():
                raise ValueError(f"runtime payload must contain regular files: {source}")
            size = source.stat().st_size
            with source.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            executable = bool(source.stat().st_mode & 0o111)
            name = source.relative_to(runtime_dir).as_posix()
            files.append(dict(name=name, size=size, sha256=digest, executable=executable))
            info = tarfile.TarInfo(name)
            info.size = size
            info.mode = 0o700 if executable else 0o600
            with source.open("rb") as stream:
                tar.addfile(info, stream)
    compressed.close()
    raw.close()
    m["runtime_files"] = files
    m["runtime_sha256"] = file_sha(archive)
    return m


def split_release(output, chunk_bytes):
    parts = []
    with output.open("rb") as source:
        number = 0
        while True:
            block = source.read(min(chunk_bytes, 8 * 1024**2))
            if not block:
                break
            part = output.with_name(f"{output.name}.part{number:04d}")
            digest = hashlib.sha256()
            size = 0
            with part.open("wb") as dest:
                while block:
                    dest.write(block)
                    digest.update(block)
                    size += len(block)
                    if size == chunk_bytes:
                        break
                    block = source.read(min(chunk_bytes - size, 8 * 1024**2))
            parts.append(f"{digest.hexdigest()} {size} {part.name}\n")
            number += 1
    output.with_name(output.name + ".parts").write_text("".join(parts))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--runtime-dir",
        type=Path,
        required=True,
        help="runtime directory from packaging/build-mlx-runtime.py",
    )
    p.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="model manifest, such as packaging/flint-int4-mlx.json",
    )
    p.add_argument(
        "--version",
        default="0.1.0-dev",
        help="version reported by rec --version (default: %(default)s)",
    )
    p.add_argument("--output", type=Path, required=True, help="path of the rec executable to write")
    p.add_argument(
        "--chunk-bytes", type=int, default=1024**3, help="CUDA release part size, below 2 GiB"
    )
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", a.version):
        p.error("invalid version")
    if not 1 <= a.chunk_bytes < 2 * 1024**3:
        p.error("chunk-bytes must be positive and below 2 GiB")
    root = Path(__file__).resolve().parents[1]
    output = a.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rec-package-") as td:
        build = Path(td)
        archive = build / "runtime.tar.gz"
        try:
            m = payload(a.runtime_dir, a.manifest, archive)
        except ValueError as error:
            p.error(str(error))
        shutil.copy2(root / "go.mod", build / "go.mod")
        shutil.copy2(root / "go.sum", build / "go.sum")
        shutil.copytree(root / "cli", build / "cli")
        assets = build / "cli/assets"
        shutil.rmtree(assets)
        assets.mkdir()
        (assets / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
        if m["engine"] != "cuda":
            shutil.copy2(archive, assets / "runtime.tar.gz")
        subprocess.run(
            ["go", "test", "./cli", "-run", "TestEmbeddedManifest"],
            cwd=build,
            check=True,
            env={**os.environ, "REC_PACKAGE_ARCHIVE": str(archive)},
        )
        env = dict(os.environ, CGO_ENABLED="0", GOOS=m["os"], GOARCH=m["arch"])
        staged = build / "rec"
        subprocess.run(
            [
                "go",
                "build",
                "-trimpath",
                "-ldflags",
                f"-s -w -X main.Version={a.version}",
                "-o",
                str(staged),
                "./cli",
            ],
            cwd=build,
            env=env,
            check=True,
        )
        if m["engine"] == "cuda":
            with staged.open("ab") as dest, archive.open("rb") as source:
                index = {
                    m["runtime_sha256"]: {"offset": dest.tell(), "length": archive.stat().st_size}
                }
                shutil.copyfileobj(source, dest, 8 * 1024**2)
                encoded = json.dumps(index, separators=(",", ":")).encode()
                dest.write(encoded)
                dest.write(struct.pack("<Q", len(encoded)) + b"RECRT001")
        shutil.copy2(staged, output)
    output.chmod(0o755)
    output.with_name(output.name + ".meta").write_text(
        f"{file_sha(output)} {output.stat().st_size}\n"
    )
    if m["engine"] == "cuda":
        split_release(output, a.chunk_bytes)
    output.with_name(output.name + ".manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
