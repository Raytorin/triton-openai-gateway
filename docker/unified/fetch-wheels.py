# SPDX-License-Identifier: Apache-2.0
"""Fetch the exact hash-pinned wheels without repeated index lookups."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_chunk(folder, url, size, chunk_size, start):
    piece = folder / str(start)
    fragment = piece.with_suffix(".fragment")
    end = min(size, start + chunk_size)
    with piece.open("wb") as output:
        for _ in range(8):
            offset = start + output.tell()
            result = subprocess.run(
                ["curl", "-fLSs", "--connect-timeout", "10", "--speed-time", "12",
                 "--speed-limit", "32768", "--max-time", "30", "--output", str(fragment),
                 "--write-out", "%{http_code}", "--range", f"{offset}-{end - 1}", url],
                capture_output=True, text=True, timeout=40,
            )
            if (result.stdout == "206" and fragment.is_file()
                    and fragment.stat().st_size <= end - offset):
                with fragment.open("rb") as data:
                    shutil.copyfileobj(data, output)
            fragment.unlink(missing_ok=True)
            if start + output.tell() == end:
                return piece
        raise RuntimeError(f"Could not finish bytes {start}-{end - 1} from {url}: {result.stderr.strip()}")


def fetch(destination, expected, size, url):
    size = int(size)
    wheel = destination / unquote(Path(urlsplit(url).path).name)
    if wheel.exists() and wheel.stat().st_size == size and digest(wheel) == expected:
        return
    pending = wheel.with_suffix(".part")
    try:
        # Bound each transfer of large CUDA and engine wheels independently.
        chunk_size = 32 * 1024 * 1024
        if size > 4 * chunk_size:
            with TemporaryDirectory(dir=destination) as chunks, pending.open("wb") as stream:
                fetch_chunk = partial(download_chunk, Path(chunks), url, size, chunk_size)
                with ThreadPoolExecutor(max_workers=4) as workers:
                    parts = workers.map(fetch_chunk, range(0, size, chunk_size))
                    for index, piece in enumerate(parts, 1):
                        with piece.open("rb") as data:
                            shutil.copyfileobj(data, stream)
                        piece.unlink()
                        if index % 8 == 0:
                            print(f"Downloading {wheel.name}: {stream.tell() // 1_000_000} / "
                                  f"{size // 1_000_000} MB", flush=True)
        else:
            subprocess.run(
                ["curl", "-fLSs", "--retry", "4", "--connect-timeout", "15", "--max-time", "120",
                 "--output", str(pending), url],
                check=True, timeout=240,
            )
        if pending.stat().st_size != size or digest(pending) != expected:
            raise RuntimeError(f"Unexpected wheel SHA256: {wheel.name}")
        pending.replace(wheel)
        print(f"Verified {wheel.name} ({size / 1_000_000:.1f} MB)", flush=True)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    sources = json.loads(args.inputs.read_text())
    if digest(args.manifest) != sources["wheel_sources_sha256"]:
        raise RuntimeError("Wheel source manifest differs from runtime inputs")
    rows = [line.split() for line in args.manifest.read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(lambda row: fetch(args.destination, *row), rows))


if __name__ == "__main__":
    main()
