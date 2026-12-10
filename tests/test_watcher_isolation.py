# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def test_failed_alias_publication_does_not_stop_other_models(tmp_path):
    active = tmp_path / "models-active"
    collision = active / "blocked"
    collision.mkdir(parents=True)
    for folder, name in (("folder-first", "blocked"), ("folder-next", "available")):
        model = tmp_path / folder / "1"
        model.mkdir(parents=True)
        (model / "model.py").touch()
        (model.parent / "config.pbtxt").write_text(f'name: "{name}"\nbackend: "python"\n')

    env = {
        **os.environ,
        "WATCHER_MODEL_DIR": str(tmp_path),
        "MODELS_ACTIVE_DIR": str(active),
    }

    def scan():
        return subprocess.run(
            ["bash", "-c", 'source "$1"; scan_once', "bash", str(ROOT / "watch_triton.sh")],
            env=env, capture_output=True, text=True, timeout=5,
        )

    result = scan()
    assert result.returncode == 0, result.stderr
    assert collision.is_dir() and not collision.is_symlink()
    assert (active / "available").resolve(strict=True) == tmp_path / "folder-next" / "1"
    assert "Failed to publish model link" in result.stderr

    collision.rmdir()
    result = scan()
    assert result.returncode == 0, result.stderr
    assert collision.resolve(strict=True) == tmp_path / "folder-first" / "1"
