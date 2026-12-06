# SPDX-License-Identifier: Apache-2.0
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import subprocess
import threading
from types import SimpleNamespace

import pytest

from backends.vllm_multimodal.utils import model_recovery as recovery


MODEL = "alpha-vllm"
READY_PATH = "/v2/models/alpha-vllm/versions/1/ready"
REPOSITORY_PATH = "/v2/repository/models/alpha-vllm"
METADATA_PATH = "/v2/models/alpha-vllm"
ACTIVE = {"name": MODEL, "versions": ["1"], "platform": "python"}
UNLOADED = {"error": "Request for unknown model: 'alpha-vllm' has no available versions"}
ABSENT = {"error": "Request for unknown model: 'alpha-vllm' is not found"}
UNREADY = {"error": "Model version not ready"}
PAYLOAD = {"parameters": {"config": '{"name":"alpha-vllm"}', "file:1/model.json": "e30="}}


@pytest.fixture
def run_dir(monkeypatch, tmp_path):
    path = tmp_path / "run"
    monkeypatch.setattr(recovery, "_RUN_DIRECTORY", path)
    return path


def script_requests(monkeypatch, *responses):
    actual = []
    responses = iter(responses)

    def request(port, method, path, payload, *, timeout):
        assert port == 8000
        assert timeout > 0
        actual.append((method, path, payload))
        status, body = next(responses)
        return status, json.dumps(body).encode()

    monkeypatch.setattr(recovery, "_request", request)
    return actual


def test_only_configured_model_can_schedule_a_detached_reload(monkeypatch, tmp_path):
    config = tmp_path / "recovery.json"
    config.write_text(json.dumps({MODEL: PAYLOAD}))
    launched = []

    def launch(*args, **kwargs):
        launched.append((args, kwargs))
        return SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(recovery.subprocess, "Popen", launch)
    monkeypatch.delenv("TRITON_VLLM_RECOVERY_CONFIG", raising=False)

    assert not recovery.reload_enabled(MODEL)
    assert not recovery.schedule_reload(MODEL, model_version="1")
    monkeypatch.setenv("TRITON_VLLM_RECOVERY_CONFIG", str(config))
    assert not recovery.reload_enabled("other")
    assert not recovery.schedule_reload("other", model_version="1")
    assert not launched

    assert recovery.reload_enabled(MODEL)
    assert recovery.schedule_reload(MODEL, model_version="1")
    [(args, kwargs)] = launched
    assert kwargs["start_new_session"] is True
    assert kwargs["stdin"] == subprocess.DEVNULL
    assert str(config) not in args[0]
    assert "e30=" not in args[0]


def test_invalid_replay_config_prevents_scheduling(monkeypatch, tmp_path):
    config = tmp_path / "recovery.json"
    config.write_text(json.dumps({MODEL: {"parameters": {"file:1/model.json": "e30="}}}))
    monkeypatch.setenv("TRITON_VLLM_RECOVERY_CONFIG", str(config))

    assert not recovery.reload_enabled(MODEL)
    assert not recovery.schedule_reload(MODEL)


def test_only_the_failed_model_is_reloaded_and_payload_is_preserved(monkeypatch, run_dir):
    actual = script_requests(
        monkeypatch,
        (200, ACTIVE),
        (400, UNREADY),
        (200, ACTIVE),
        (400, UNREADY),
        (200, {}),
        (404, UNLOADED),
        (200, {}),
        (200, {}),
    )

    assert recovery._recover(MODEL, "1", PAYLOAD, port=8000)
    assert actual == [
        ("GET", METADATA_PATH, None),
        ("GET", READY_PATH, None),
        ("GET", METADATA_PATH, None),
        ("GET", READY_PATH, None),
        ("POST", f"{REPOSITORY_PATH}/unload", {}),
        ("GET", METADATA_PATH, None),
        ("POST", f"{REPOSITORY_PATH}/load", PAYLOAD),
        ("GET", READY_PATH, None),
    ]


@pytest.mark.parametrize(
    "metadata,ready,expected_calls",
    [
        ((404, ABSENT), None, 1),
        ((404, UNLOADED), None, 1),
        ((200, {"name": "other", "versions": ["1"]}), None, 1),
        ((200, {"name": MODEL, "versions": ["2"]}), None, 1),
        ((200, {"name": MODEL, "versions": ["1", "2"]}), None, 1),
        ((200, ACTIVE), (200, {}), 2),
        ((200, ACTIVE), (503, {"error": "Server not ready"}), 2),
        ((200, ACTIVE), (400, {"error": "different error"}), 2),
    ],
)
def test_healthy_unloaded_changed_or_unverified_model_is_untouched(
    monkeypatch, run_dir, metadata, ready, expected_calls,
):
    responses = [metadata]
    if ready:
        responses.append(ready)
    actual = script_requests(monkeypatch, *responses)

    assert not recovery._recover(MODEL, "1", PAYLOAD, port=8000)
    assert len(actual) == expected_calls
    assert all(not path.startswith(REPOSITORY_PATH) for _, path, _ in actual)


def test_runtime_state_is_rechecked_before_unloading(monkeypatch, run_dir):
    actual = script_requests(monkeypatch, (200, ACTIVE), (400, UNREADY), (404, UNLOADED))

    assert not recovery._recover(MODEL, "1", PAYLOAD, port=8000)
    assert all(not path.startswith(REPOSITORY_PATH) for _, path, _ in actual)


def test_failed_unload_is_not_followed_by_load_or_an_immediate_retry(monkeypatch, run_dir):
    actual = script_requests(
        monkeypatch, (200, ACTIVE), (400, UNREADY), (200, ACTIVE), (400, UNREADY),
        (500, {"error": "private body"}),
    )

    assert not recovery._recover(MODEL, "1", PAYLOAD, port=8000)
    assert not recovery._recover(MODEL, "1", PAYLOAD, port=8000)
    assert [call[1] for call in actual][-1] == f"{REPOSITORY_PATH}/unload"
    assert len(actual) == 5


@pytest.mark.parametrize(
    "metadata",
    [
        (200, ACTIVE),
        (404, {"error": "Invalid route"}),
        (503, {"error": "Server not ready"}),
    ],
)
def test_load_is_not_sent_if_model_is_present_or_absence_is_unconfirmed(
    monkeypatch, run_dir, metadata,
):
    actual = script_requests(
        monkeypatch, (200, ACTIVE), (400, UNREADY), (200, ACTIVE), (400, UNREADY),
        (200, {}), metadata,
    )

    assert not recovery._recover(MODEL, "1", PAYLOAD, port=8000)
    assert all(not path.endswith("/load") for _, path, _ in actual)


def test_model_readiness_recovers_after_the_last_metadata_check(monkeypatch, run_dir):
    actual = script_requests(
        monkeypatch, (200, ACTIVE), (400, UNREADY), (200, ACTIVE), (200, {}),
    )

    assert not recovery._recover(MODEL, "1", PAYLOAD, port=8000)
    assert all(not path.startswith(REPOSITORY_PATH) for _, path, _ in actual)


def test_replaced_source_process_never_unloads_model(monkeypatch, run_dir):
    identity = (71, "72710")
    ticks = iter(["72710", "82110"])
    monkeypatch.setattr(recovery.os, "getppid", lambda: identity[0])
    monkeypatch.setattr(recovery, "_process_start", lambda pid: next(ticks))
    actual = script_requests(
        monkeypatch, (200, ACTIVE), (400, UNREADY), (200, ACTIVE), (400, UNREADY),
    )

    assert not recovery._recover(MODEL, "1", PAYLOAD, port=8000, source=identity)
    assert all(not path.startswith(REPOSITORY_PATH) for _, path, _ in actual)


def test_another_controller_with_the_model_lock_cannot_trigger_recovery(monkeypatch, run_dir):
    actual = script_requests(monkeypatch)

    with recovery._model_lock(MODEL, 8000) as held:
        assert held is not None
        assert not recovery._recover(MODEL, "1", PAYLOAD, port=8000)
    assert not actual


def test_disable_during_preflight_prevents_unload(monkeypatch, run_dir):
    actual = script_requests(
        monkeypatch, (200, ACTIVE), (400, UNREADY), (200, ACTIVE), (400, UNREADY),
    )
    monkeypatch.delenv("TRITON_VLLM_RECOVERY_CONFIG", raising=False)

    assert not recovery._recover(MODEL, "1", PAYLOAD, port=8000, digest="old-digest")
    assert all(not path.startswith(REPOSITORY_PATH) for _, path, _ in actual)


def test_file_only_model_recovers_via_metadata_and_replays_exact_overrides(run_dir):
    received = []
    statuses = [
        (200, ACTIVE),
        (400, UNREADY),
        (200, ACTIVE),
        (400, UNREADY),
        (200, {}),
        (404, UNLOADED),
        (200, {}),
        (200, {}),
    ]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def reply(self):
            size = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(size)) if size else None
            received.append((self.command, self.path, payload))
            status, value = statuses[len(received) - 1]
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = reply
        do_GET = reply

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            assert recovery._recover(MODEL, "1", PAYLOAD, port=server.server_port)
        finally:
            server.shutdown()
            thread.join()

    assert [request for request in received if request[1].startswith(REPOSITORY_PATH)] == [
        ("POST", f"{REPOSITORY_PATH}/unload", {}),
        ("POST", f"{REPOSITORY_PATH}/load", PAYLOAD),
    ]

    assert ("GET", METADATA_PATH, None) in received
    assert all(path != "/v2/repository/index" for _, path, _ in received)
