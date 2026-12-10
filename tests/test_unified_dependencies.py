# SPDX-License-Identifier: Apache-2.0
"""The unified verifier rejects missing, inconsistent and legacy dependencies."""
from hashlib import sha256
from importlib import metadata, util
import json
from pathlib import Path
import re

from packaging.requirements import Requirement
import pytest


ROOT = Path(__file__).resolve().parents[1]
VERIFIER = ROOT / "docker/unified/verify-environment.py"
LOCKS = ROOT / "docker/runtime-locks"
UNIFIED_BASE = LOCKS / "vllm034-cu130.requirements.txt"
UNIFIED_OVERLAY = LOCKS / "unified-vllm034.requirements.txt"


def verifier():
    assert VERIFIER.is_file(), "unified runtime environment verifier is required"
    spec = util.spec_from_file_location("unified_environment_verifier", VERIFIER)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def distributions(tmp_path, entries):
    for name, version in entries:
        info = tmp_path / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
            encoding="utf-8",
        )
    return metadata.distributions(path=[str(tmp_path)])


def test_missing_gateway_client_is_rejected(tmp_path):
    errors = verifier().distribution_errors(
        distributions(tmp_path, [("numpy", "2.3.5")]),
        {"tritonclient": "2.74.0", "numpy": "2.3.5"},
    )
    assert errors == ["tritonclient: missing, expected 2.74.0"]


def test_old_pydantic_and_new_protobuf_are_rejected(tmp_path):
    errors = verifier().distribution_errors(
        distributions(tmp_path, [("pydantic", "2.10.6"), ("protobuf", "7.36.2")]),
        {"pydantic": "2.14.1", "protobuf": "6.33.6"},
    )
    assert errors == [
        "pydantic: found 2.10.6, expected 2.14.1",
        "protobuf: found 7.36.2, expected 6.33.6",
    ]


def test_manual_nvidia_frontends_are_rejected(tmp_path):
    errors = verifier().distribution_errors(
        distributions(tmp_path, [("nvidia_tritonserver", "2.74.0"),
                                  ("tritonfrontend", "2.74.0"),
                                  ("tritonclient", "2.74.0")]),
        {"tritonclient": "2.74.0"},
    )
    assert errors == [
        "nvidia-tritonserver: legacy NVIDIA Python distribution is not supported",
        "tritonfrontend: legacy NVIDIA Python distribution is not supported",
    ]


def test_duplicate_distribution_metadata_is_rejected(tmp_path):
    errors = verifier().distribution_errors(
        distributions(tmp_path, [("ml-dtypes", "0.5.4"), ("ml_dtypes", "0.6.0")]),
        {"ml-dtypes": "0.5.4"},
    )
    assert any("duplicate" in error and "ml-dtypes" in error for error in errors)


def test_coherent_distribution_metadata_is_accepted(tmp_path):
    assert verifier().distribution_errors(
        distributions(tmp_path, [("pydantic", "2.14.1"), ("numpy", "2.3.5"),
                                  ("ml_dtypes", "0.5.4")]),
        {"pydantic": "2.14.1", "numpy": "2.3.5", "ml-dtypes": "0.5.4"},
    ) == []


@pytest.mark.parametrize("line", ["example>=1.0", "example==1.0", "example==1.0 --hash=sha256:bad",
                                          "example==1.* --hash=sha256:" + "a" * 64,
                                          "example===1.0 --hash=sha256:" + "a" * 64])
def test_unpinned_or_unhashed_overlay_is_rejected(tmp_path, line):
    lock = tmp_path / "overlay.txt"
    lock.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exact pin and SHA256"):
        verifier().read_lock(lock)


def test_hashed_overlay_preserves_client_extra(tmp_path):
    lock = tmp_path / "overlay.txt"
    lock.write_text("# public wheel\ntritonclient[grpc]==2.74.0 \\\n    --hash=sha256:" + "a" * 64 + "\n", encoding="utf-8")
    assert verifier().read_lock(lock) == {"tritonclient": "2.74.0"}


def test_overlay_cannot_replace_inference_dependencies(tmp_path):
    base = tmp_path / "base.txt"
    overlay = tmp_path / "overlay.txt"
    base.write_text("torch==2.14.0+cu130 --hash=sha256:" + "a" * 64 + "\n")
    overlay.write_text("torch==2.14.0 --hash=sha256:" + "b" * 64 + "\n")
    with pytest.raises(ValueError, match="cannot replace base runtime pin.*torch"):
        verifier().expected_versions(base, overlay)


def test_missing_gateway_pin_is_rejected(tmp_path):
    base = tmp_path / "base.txt"
    overlay = tmp_path / "overlay.txt"
    base.write_text("torch==2.14.0+cu130 --hash=sha256:" + "a" * 64 + "\n")
    overlay.write_text("accelerate==1.14.0 --hash=sha256:" + "b" * 64 + "\n")
    with pytest.raises(ValueError, match="missing gateway overlay pins.*tritonclient"):
        verifier().expected_versions(base, overlay)


@pytest.mark.parametrize("missing", ["soundfile", "soxr"])
def test_native_audio_dependencies_cannot_be_omitted_from_overlay(tmp_path, missing):
    text = UNIFIED_OVERLAY.read_text().replace("\\\n", " ")
    overlay = tmp_path / "missing-audio.txt"
    overlay.write_text("\n".join(line for line in text.splitlines()
                                  if not line.startswith(missing + "==")) + "\n")
    with pytest.raises(ValueError, match="missing gateway overlay pins.*" + missing):
        verifier().expected_versions(UNIFIED_BASE, overlay)


def test_current_unified_lock_preserves_its_base_versions():
    module = verifier()
    base = module.read_lock(UNIFIED_BASE)
    merged = module.expected_versions(UNIFIED_BASE, UNIFIED_OVERLAY)
    assert base.items() <= merged.items()
    assert {name: merged[name] for name in (
        "vllm", "torch", "cuda-bindings", "numpy", "decord", "openai",
        "pymupdf", "pymupdf-layout", "pymupdf4llm", "tritonclient", "soxr",
    )} == {
        "vllm": "0.34.0", "torch": "2.14.0+cu130", "cuda-bindings": "13.0.3",
        "numpy": "2.3.5", "decord": "0.6.0", "openai": "3.65.0",
        "pymupdf": "2.2", "pymupdf-layout": "2.2", "pymupdf4llm": "2.2",
        "tritonclient": "2.75.0", "soxr": "1.2.0",
    }


def lock_hashes(path):
    hashes = {}
    for line in path.read_text().replace("\\\n", " ").splitlines():
        if line and not line.startswith("#"):
            name = line.split("==", 1)[0].split("[", 1)[0]
            hashes[name] = set(re.findall(r"--hash=sha256:([a-f0-9]{64})", line))
    return hashes


@pytest.mark.parametrize("overlay_track", ["unified-vllm032", "unified-vllm034"])
def test_runtime_provenance_matches_its_pinned_inputs(overlay_track):
    overlay = json.loads((LOCKS / f"{overlay_track}.inputs.json").read_text())
    for name in ("base_requirements", "base_inputs", "requirements"):
        assert sha256((LOCKS / overlay[name]).read_bytes()).hexdigest() == overlay[f"{name}_sha256"]

    module = verifier()
    base = module.read_lock(LOCKS / overlay["base_requirements"])
    assert overlay["inherited_direct_dependencies"].items() <= base.items()
    pins_path = LOCKS / overlay["requirements"]
    pins = module.read_lock(pins_path)
    assert overlay["base_overrides"] == {
        name: {"from": base[name], "to": pins[name]}
        for name in base.keys() & pins.keys() if base[name] != pins[name]
    }
    hashes = lock_hashes(pins_path)
    assert {item["name"] for item in overlay["artifacts"]} == pins.keys()
    for item in overlay["artifacts"]:
        assert pins[item["name"]] == item["version"]
        assert hashes[item["name"]] == {item["sha256"]}


def test_current_base_provenance_covers_compiler_and_kernel_inputs():
    prefix = "vllm034-cu130"
    base = json.loads((LOCKS / f"{prefix}.inputs.json").read_text())
    for suffix, key in (
        ("requirements.txt", "requirements_sha256"),
        ("requirements.in", "requirements_input_sha256"),
        ("kernel-artifacts.json", "kernel_artifacts_sha256"),
        ("toolkit.json", "cuda_toolkit_artifacts_sha256"),
        ("wheels.txt", "wheel_sources_sha256"),
    ):
        assert sha256((LOCKS / f"{prefix}.{suffix}").read_bytes()).hexdigest() == base[key]

    pins = verifier().read_lock(UNIFIED_BASE)
    hashes = lock_hashes(UNIFIED_BASE)
    wheel_sources = [line.split() for line in (LOCKS / f"{prefix}.wheels.txt").read_text().splitlines()
                     if line and not line.startswith("#")]
    assert len(wheel_sources) == len(pins)
    assert {digest for digest, _, _ in wheel_sources} == set().union(*hashes.values())
    assert all(int(size) > 0 and url.startswith("https://") and url.endswith(".whl")
               for _, size, url in wheel_sources)
    kernels = json.loads((LOCKS / f"{prefix}.kernel-artifacts.json").read_text())["artifacts"]
    assert {item["name"] for item in kernels} == {
        name for name in pins if name.startswith("flashinfer-") and name != "flashinfer-python"
    }
    for item in kernels:
        assert pins[item["name"]] == item["version"]
        assert hashes[item["name"]] == {item["sha256"]}


@pytest.mark.parametrize("lock", [UNIFIED_BASE, UNIFIED_OVERLAY])
def test_requirements_inputs_are_satisfied_by_their_locks(lock):
    module = verifier()
    pins = module.read_lock(lock)
    for raw in lock.with_suffix(".in").read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            requirement = Requirement(line)
            version = pins[module.normalize(requirement.name)]
            assert requirement.specifier.contains(version), (requirement, version)
