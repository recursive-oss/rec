#!/usr/bin/env python3
"""Bundle standalone CPython and the local rec-cuda package for offline serving.

Run on Linux using a relocatable CPython distribution (e.g. uv's managed
Python), not a system Python or a virtualenv. The final executable uses -I -B and
resolves all paths relative to itself. Packaging verifies every regular file.
"""

import argparse
import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-root", type=Path, required=True)
    parser.add_argument(
        "--zig-root",
        type=Path,
        required=True,
        help="Verified Zig 0.15.2 distribution for this architecture",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--uv", default="uv")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    source_python = args.python_root / "bin/python3.12"
    information = json.loads(
        subprocess.check_output(
            [
                str(source_python),
                "-I",
                "-c",
                "import json,platform,sys; print(json.dumps([platform.system(),platform.machine(),sys.prefix,sys.base_prefix]))",
            ],
            text=True,
        )
    )
    if (
        information[:2] != ["Linux", platform.machine()]
        or information[2] != information[3]
        or platform.machine() not in ("aarch64", "x86_64")
    ):
        parser.error("build on Linux with standalone CPython 3.12, not a virtualenv")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".cuda-build-") as td:
        wheel_dir = Path(td) / "wheels"
        for package in ("common", "cuda"):
            subprocess.run(
                [
                    args.uv,
                    "build",
                    "--wheel",
                    "--out-dir",
                    str(wheel_dir),
                    str(Path(__file__).resolve().parents[1] / package),
                ],
                check=True,
            )
        wheels = sorted(wheel_dir.glob("*.whl"))
        if len(wheels) != 2:
            parser.error("expected rec-cuda and rec-common wheels")
        stage = Path(td) / "runtime"
        stage.mkdir()
        shutil.copytree(
            args.python_root,
            stage / "python",
            symlinks=False,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        python = stage / "python/bin/python3.12"
        subprocess.run(
            [
                args.uv,
                "pip",
                "install",
                "--python",
                str(python),
                "--break-system-packages",
                "--only-binary",
                ":all:",
                "--extra-index-url",
                "https://download.pytorch.org/whl/cu130",
                *(str(wheel.resolve()) for wheel in wheels),
            ],
            check=True,
        )
        zig_version = subprocess.check_output(
            [str(args.zig_root / "zig"), "version"], text=True
        ).strip()
        if zig_version != "0.15.2":
            parser.error("bundle the pinned Zig 0.15.2 compiler")
        shutil.copytree(args.zig_root, stage / "compiler", symlinks=False)
        target = (
            "aarch64-linux-gnu.2.28" if platform.machine() == "aarch64" else "x86_64-linux-gnu.2.28"
        )
        compiler = stage / "cuda-cc"
        compiler.write_text(
            '#!/bin/sh\nset -eu\nroot=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\n'
            'exec "$root/python/bin/python3.12" -I -B "$root/compiler.py" "$@"\n'
        )
        (stage / "compiler.py").write_text(
            "import os, sys\nfrom pathlib import Path\n"
            "root = Path(__file__).parent\n"
            "args = sys.argv[1:]\n"
            "directories = [Path(arg[2:]) for arg in args if arg.startswith('-L')]\n"
            "# Resolve GNU exact-filename library flags before passing them to Zig.\n"
            "args = [next(str(directory / arg[3:]) for directory in directories if (directory / arg[3:]).is_file()) if arg.startswith('-l:') else arg for arg in args]\n"
            f"os.execv(str(root / 'compiler/zig'), [str(root / 'compiler/zig'), 'cc', '-target', '{target}', '-mcpu=baseline', *args])\n"
        )
        compiler.chmod(0o755)
        launcher = stage / "rec-cuda"
        launcher.write_text(
            '#!/bin/sh\nset -eu\nroot=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\ncache=${TRITON_CACHE_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/rec/triton-cache}\nexport CC="$root/cuda-cc" TRITON_CACHE_DIR="$cache" ZIG_LOCAL_CACHE_DIR="$cache/zig-local" ZIG_GLOBAL_CACHE_DIR="$cache/zig-global"\nexec "$root/python/bin/python3.12" -I -B -m rec_cuda.cli "$@"\n'
        )
        launcher.chmod(0o755)
        (stage / "build.json").write_text(
            json.dumps(
                {
                    "engine": "cuda",
                    "os": "linux",
                    "arch": "arm64" if platform.machine() == "aarch64" else "amd64",
                    "backend": "cuda",
                    "compiler": "zig-0.15.2",
                },
                indent=2,
            )
            + "\n"
        )
        relocated = Path(td) / "relocated"
        stage.rename(relocated)
        subprocess.run([str(relocated.resolve() / "rec-cuda"), "--help"], check=True)
        subprocess.run(
            [
                str(relocated.resolve() / "python/bin/python3.12"),
                "-I",
                "-B",
                "-c",
                "import torch, triton, rec_cuda.protocol",
            ],
            check=True,
        )
        for cached in relocated.rglob("__pycache__"):
            shutil.rmtree(cached)
        for bytecode in relocated.rglob("*.pyc"):
            bytecode.unlink()
        relocated.rename(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
