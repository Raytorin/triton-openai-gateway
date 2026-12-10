# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import posixpath
import shutil
import subprocess

import pytest

yaml = pytest.importorskip("yaml")
HELM = shutil.which("helm")
CHART = Path(__file__).resolve().parents[1] / "helm" / "triton-gateway"
pytestmark = pytest.mark.skipif(HELM is None, reason="Helm is not installed")


def render(*args):
    document = subprocess.check_output(
        [HELM, "template", "fixture", str(CHART), "--show-only", "templates/deployment.yaml", *args],
        text=True, timeout=15, stderr=subprocess.PIPE,
    )
    pod = yaml.safe_load(document)["spec"]["template"]["spec"]
    container = pod["containers"][0]
    env = {entry["name"]: entry["value"] for entry in container["env"] if "value" in entry}
    mounts = {posixpath.normpath(entry["mountPath"]): entry["name"] for entry in container["volumeMounts"]}
    assert len(mounts) == len(container["volumeMounts"]), "Deployment rendered duplicate volume mounts"
    volumes = {entry["name"]: entry for entry in pod["volumes"]}
    return container, env, mounts, volumes


def test_production_example_gates_gateway_traffic_on_boot_models_and_survives_short_outages():
    container, env, _, _ = render("-f", str(CHART / "values.production.example.yaml"))
    required = {argument.split("=", 1)[1] for argument in container["args"] if argument.startswith("--load-model=")}
    assert required
    assert set(json.loads(env["GATEWAY_REQUIRED_MODELS"])) == required
    assert container["readinessProbe"]["httpGet"]["path"] == "/ready"
    assert container["startupProbe"]["httpGet"] == {
        "path": "/v2/health/live", "port": "http", "scheme": "HTTP",
    }
    assert container["startupProbe"]["failureThreshold"] * container["startupProbe"]["periodSeconds"] >= 1800
    assert container["livenessProbe"]["httpGet"]["path"] == "/live"
    assert container["livenessProbe"]["failureThreshold"] * container["livenessProbe"]["periodSeconds"] >= 120


@pytest.mark.parametrize(("strategy", "replicas", "expected_private"), [
    ("Recreate", 1, False),
    ("RollingUpdate", 1, True),
    ("Recreate", 2, True),
])
def test_shared_model_claim_does_not_share_runtime_or_rolling_staging(strategy, replicas, expected_private):
    _, env, mounts, volumes = render(
        "--set", "modelStorage.persistence.enabled=true",
        "--set", "modelStorage.persistence.existingClaim=fixture-storage",
        "--set", f"updateStrategy.type={strategy}",
        "--set", f"replicaCount={replicas}",
    )
    runtime_root = str(Path(env["GATEWAY_RUN_DIR"]).parent)
    assert "emptyDir" in volumes[mounts[runtime_root]]
    assert volumes[mounts["/models"]]["persistentVolumeClaim"]["claimName"] == "fixture-storage"
    assert ("emptyDir" in volumes[mounts["/tmp"]]) is expected_private


def test_rolling_update_keeps_s3_staging_private_when_media_persistence_sets_tmpdir():
    _, env, mounts, volumes = render(
        "--set", "mediaPersistence.enabled=true",
        "--set", "mediaPersistence.existingClaim=fixture-media",
        "--set", "updateStrategy.type=RollingUpdate",
    )
    assert env["TMPDIR"] == "/tmp"
    assert "emptyDir" in volumes[mounts["/tmp"]]
    assert volumes[mounts[env["TRITON_MEDIA_DIR"]]]["persistentVolumeClaim"]["claimName"] == "fixture-media"


def media_claim_on_tmp(*overrides):
    return (
        "--set", "mediaPersistence.enabled=true",
        "--set", "mediaPersistence.existingClaim=fixture-media",
        "--set", "mediaPersistence.mountPath=/tmp",
        "--set", "updateStrategy.type=RollingUpdate",
        *overrides,
    )


@pytest.mark.parametrize("use_as_tmpdir", ["true", "false"])
def test_rolling_update_keeps_media_claim_at_tmp_and_stages_models_separately(use_as_tmpdir):
    _, env, mounts, volumes = render(*media_claim_on_tmp(
        "--set-json", 'modelStorage.mountPaths=["/models"]',
        "--set", f"mediaPersistence.useAsTmpDir={use_as_tmpdir}",
    ))
    assert env["TRITON_MEDIA_DIR"] == env["TRITON_MULTIMODAL_TMPDIR"] == "/tmp"
    assert volumes[mounts["/tmp"]]["persistentVolumeClaim"]["claimName"] == "fixture-media"
    assert env["TMPDIR"] == "/var/run/triton-watcher"
    assert "emptyDir" in volumes[mounts[env["TMPDIR"]]]
    assert mounts["/models"] == "model-storage"


@pytest.mark.parametrize(("strategy", "tmpdir"), [
    ("Recreate", "/tmp"),
    ("RollingUpdate", "/var/run/triton-watcher"),
])
def test_media_claim_at_tmp_does_not_duplicate_default_model_mounts(strategy, tmpdir):
    _, env, mounts, volumes = render(*media_claim_on_tmp(
        "--set", f"updateStrategy.type={strategy}",
        "--set", "modelStorage.persistence.enabled=true",
        "--set", "modelStorage.persistence.existingClaim=fixture-models",
    ))
    assert volumes[mounts["/tmp"]]["persistentVolumeClaim"]["claimName"] == "fixture-media"
    assert volumes[mounts["/models"]]["persistentVolumeClaim"]["claimName"] == "fixture-models"
    assert env["TMPDIR"] == tmpdir
    if strategy == "RollingUpdate":
        assert "emptyDir" in volumes[mounts[tmpdir]]
    else:
        assert "watcher-workspace" not in volumes


def test_private_tmp_workspace_rejects_a_conflicting_extra_mount():
    with pytest.raises(subprocess.CalledProcessError) as error:
        render(
            "--set", "updateStrategy.type=RollingUpdate",
            "--set", "modelStorage.persistence.enabled=true",
            "--set", "extraVolumeMounts[0].name=fixture-extra",
            "--set", "extraVolumeMounts[0].mountPath=/tmp",
        )
    assert "extraVolumeMounts occupies /tmp" in error.value.stderr
    assert "Move that mount" in error.value.stderr


@pytest.mark.parametrize(("owner", "extra_args"), [
    ("extraVolumeMounts", (
        "--set", "extraVolumeMounts[0].name=fixture-extra",
        "--set", "extraVolumeMounts[0].mountPath=/var/run/triton-watcher",
    )),
    ("modelStorage.mountPaths", (
        "--set-json", 'modelStorage.mountPaths=["/models", "/var/run/triton-watcher"]',
    )),
])
def test_rolling_update_rejects_an_occupied_watcher_workspace_with_a_clear_error(owner, extra_args):
    with pytest.raises(subprocess.CalledProcessError) as error:
        render(*media_claim_on_tmp(*extra_args))
    assert owner in error.value.stderr
    assert "Move that mount" in error.value.stderr


@pytest.mark.parametrize("prefix", ["triton.tracing", "gateway.observability.otel"])
@pytest.mark.parametrize("missing", ["", "   "])
def test_enabled_tracing_requires_a_nonblank_endpoint(prefix, missing):
    with pytest.raises(subprocess.CalledProcessError) as error:
        render("--set", f"{prefix}.enabled=true", "--set-string", f"{prefix}.endpoint={missing}")
    assert f"{prefix}.endpoint is required" in error.value.stderr


def test_explicit_tracing_endpoints_reach_both_components():
    engine_endpoint = "http://collector.fixture.test:4318"
    gateway_endpoint = "http://collector.fixture.test:4318/v1/traces"
    container, env, _, _ = render(
        "--set", "triton.tracing.enabled=true",
        "--set-string", f"triton.tracing.endpoint={engine_endpoint}",
        "--set", "gateway.observability.otel.enabled=true",
        "--set-string", f"gateway.observability.otel.endpoint={gateway_endpoint}",
    )
    assert f"--trace-config=opentelemetry,url={engine_endpoint}" in container["args"]
    assert env["GATEWAY_OTEL_ENABLED"] == "true"
    assert env["GATEWAY_OTEL_ENDPOINT"] == gateway_endpoint
