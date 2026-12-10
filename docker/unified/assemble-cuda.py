# SPDX-License-Identifier: Apache-2.0
"""Materialize the pinned CUDA 13.0 compiler and headers for offline kernel builds."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


def assemble(inputs, root):
    data = json.loads(inputs.read_text())
    for name, release in data["components"].items():
        stem = f"{name}-linux-x86_64-{release['version']}-archive"
        url = f"https://developer.download.nvidia.com/compute/cuda/redist/{name}/linux-x86_64/{stem}.tar.xz"
        with tempfile.TemporaryDirectory() as work:
            archive = Path(work) / f"{stem}.tar.xz"
            subprocess.run(["curl", "-fLSs", "--retry", "4", "--output", str(archive), url], check=True)
            with archive.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != release["sha256"]:
                    raise RuntimeError(f"Unexpected CUDA artifact SHA256: {name}")
            with tarfile.open(archive, "r:xz") as source:
                source.extractall(work, filter="data")
            for path in (Path(work) / stem).iterdir():
                if path.is_dir():
                    target = root / ("lib64" if path.name == "lib" else path.name)
                    shutil.copytree(path, target, symlinks=True, dirs_exist_ok=True)
                elif path.name == "LICENSE":
                    licenses = root / "licenses"
                    licenses.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, licenses / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    assemble(args.inputs, args.root)


if __name__ == "__main__":
    main()
