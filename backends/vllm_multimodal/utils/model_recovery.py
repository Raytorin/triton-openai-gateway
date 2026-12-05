# SPDX-License-Identifier: Apache-2.0
"""Opt-in replay of a failed model's Triton Model Control load request.

The helper runs in a separate process because unloading the model terminates
the backend instance that detected the failure.
"""

import base64
from contextlib import contextmanager
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from urllib.parse import quote


_CONFIG_ENV = "TRITON_VLLM_RECOVERY_CONFIG"
_RUN_DIRECTORY = Path(f"/tmp/triton-vllm-recovery-{os.geteuid()}")
_VERSION = re.compile(r"[0-9]+")
_TIMEOUT_SECONDS = 600
_COOLDOWN_SECONDS = 300
_NOT_READY = {"error": "Model version not ready"}


class RecoveryError(Exception):
    """Fixed diagnostic that is safe to write to the service log."""


def _log(event, model, **fields):
    print(json.dumps({"event": f"backend.model_recovery_{event}", "model": model, **fields}),
          file=sys.stderr, flush=True)


def _selection(model):
    value = os.environ.get(_CONFIG_ENV)
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute() or not model or model in {".", ".."} or "/" in model or "\0" in model:
        raise ValueError("invalid recovery configuration path or model name")
    # A Kubernetes ConfigMap can expose this trusted local path through symlinks.
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("recovery configuration must be a regular file")
        raw = stream.read()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("expected a map of model names to load requests")
    if model not in data:
        return None
    payload = data[model]
    if not isinstance(payload, dict) or set(payload) != {"parameters"}:
        raise ValueError("expected a Triton Model Control load request")
    parameters = payload["parameters"]
    if not isinstance(parameters, dict):
        raise ValueError("expected a parameters object")
    for key, value in parameters.items():
        if not isinstance(value, str):
            raise ValueError("load override values must be strings")
        if key == "config":
            config = json.loads(value)
            if not isinstance(config, dict) or config.get("name", model) != model:
                raise ValueError("invalid load configuration override")
            continue
        version, separator, filename = key.removeprefix("file:").partition("/")
        if (not key.startswith("file:") or "config" not in parameters or not separator
                or not _VERSION.fullmatch(version)
                or any(part in {"", ".", ".."} for part in filename.split("/"))
                or "\\" in filename or "\0" in filename):
            raise ValueError("invalid file override")
        base64.b64decode(value, validate=True)
    port = int(os.environ.get("TRITON_HTTP_PORT", "8000"))
    if not 1 <= port <= 65535:
        raise ValueError("invalid loopback port")
    return payload, hashlib.sha256(raw).hexdigest(), port


def reload_enabled(model_name: str) -> bool:
    try:
        return _selection(model_name) is not None
    except (OSError, ValueError, TypeError, RecursionError) as error:
        _log("failed", model_name, stage="configuration", error_type=type(error).__name__)
        return False


def _process_start(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[19] if fields[0] not in {"Z", "X"} else None
    except (OSError, IndexError):
        return None


def _same_parent(identity):
    pid, started = identity
    return os.getppid() == pid and _process_start(pid) == started


def schedule_reload(model_name: str, *, model_version: str | None = None) -> bool:
    """Launch a one-shot recovery worker for an explicitly configured model."""
    try:
        selection = _selection(model_name)
        if selection is None:
            return False
        if model_version is not None and not _VERSION.fullmatch(model_version):
            raise ValueError("invalid model version")
        _, digest, port = selection
        python = shutil.which("python3")
        if not python or not os.path.isabs(python):
            raise OSError("standalone Python is unavailable")
        pid = os.getpid()
        started = _process_start(pid)
        if not started:
            raise OSError("backend process identity is unavailable")
        process = subprocess.Popen(
            [python, "-I", str(Path(__file__).resolve()), model_name, model_version or "", digest,
             str(port), str(pid), started],
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    except (OSError, ValueError, TypeError, RecursionError) as error:
        _log("failed", model_name, stage="schedule", error_type=type(error).__name__)
        return False
    # The backend may remain alive if an operator recovers the model first.
    # Reap the worker in that case without blocking inference.
    try:
        threading.Thread(target=process.wait, daemon=True).start()
    except RuntimeError as error:
        _log("failed", model_name, stage="reap", error_type=type(error).__name__)
    return True


@contextmanager
def _model_lock(model, port):
    _RUN_DIRECTORY.mkdir(mode=0o700, exist_ok=True)
    directory = os.open(_RUN_DIRECTORY, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(directory)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise RecoveryError("unsafe_lock_directory")
        name = hashlib.sha256(f"{port}/{model}".encode()).hexdigest()
        fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600,
                     dir_fd=directory)
        with os.fdopen(fd, "r+", encoding="ascii") as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                    or info.st_nlink != 1 or info.st_mode & 0o077):
                raise RecoveryError("unsafe_model_lock")
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield None
                return
            yield stream
    finally:
        os.close(directory)


def _set_cooldown(stream, earliest):
    stream.seek(0)
    stream.write(str(earliest))
    stream.truncate()
    stream.flush()


def _request(port, method, path, payload, *, timeout):
    # Connect directly to the local Triton server. HTTP proxies/redirects
    # cannot forward Model Control operations outside of the pod.
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        connection.request(method, path, body=body, headers=headers)
        with connection.getresponse() as response:
            return response.status, response.read(2 * 1024 * 1024)
    finally:
        connection.close()


def _active_version(call, metadata_path, model):
    # Unversioned metadata reports lifecycle READY versions even when a
    # Python instance fails readiness. It includes explicitly loaded models
    # supplied through file overrides, which repository index can omit.
    status, raw = call("GET", metadata_path)
    if status != 200:
        return None
    metadata = json.loads(raw)
    if not isinstance(metadata, dict) or metadata.get("name") != model:
        return None
    versions = metadata.get("versions")
    if (isinstance(versions, list) and len(versions) == 1
            and isinstance(versions[0], str) and _VERSION.fullmatch(versions[0])):
        return versions[0]
    return None


def _model_absent(call, metadata_path, model):
    status, raw = call("GET", metadata_path)
    if status not in {400, 404}:
        return False
    missing = {"error": f"Request for unknown model: '{model}' is not found"}
    message = json.loads(raw)
    if message == missing:
        return True
    unavailable = {"error": f"Request for unknown model: '{model}' has no available versions"}
    return status == 404 and message == unavailable


def _engine_unready(call, path):
    status, raw = call("GET", path)
    # r26.10 uses 400 for a READY lifecycle version whose instance
    # reports not ready. Other errors do not confirm a model fault.
    return status == 400 and json.loads(raw) == _NOT_READY


def _recover(model, model_version, load_payload, *, port, source=None, digest=None):
    deadline = time.monotonic() + _TIMEOUT_SECONDS

    def call(method, path, payload=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RecoveryError("deadline_exceeded")
        return _request(port, method, path, payload, timeout=remaining)

    try:
        with _model_lock(model, port) as lock:
            if lock is None or float(lock.read(64) or "0") > time.monotonic():
                _log("skipped", model, reason="already_recovering_or_cooldown")
                return False
            if source is not None and not _same_parent(source):
                _log("skipped", model, reason="source_backend_exited")
                return False
            name = quote(model, safe="")
            metadata_path = f"/v2/models/{name}"
            version = _active_version(call, metadata_path, model)
            if version is None or model_version not in {None, version}:
                _log("skipped", model, reason="model_not_active_or_version_changed")
                return False

            ready_path = f"{metadata_path}/versions/{version}/ready"
            if not _engine_unready(call, ready_path):
                _log("skipped", model, reason="model_failure_not_confirmed")
                return False
            if _active_version(call, metadata_path, model) != version:
                _log("skipped", model, reason="model_state_changed")
                return False

            if not _engine_unready(call, ready_path):
                _log("skipped", model, reason="model_readiness_changed")
                return False
            if digest is not None:
                selection = _selection(model)
                if selection is None or selection[1:] != (digest, port):
                    _log("skipped", model, reason="recovery_configuration_changed")
                    return False
            if source is not None and not _same_parent(source):
                _log("skipped", model, reason="source_backend_exited")
                return False

            _set_cooldown(lock, deadline + _COOLDOWN_SECONDS)
            try:
                _log("started", model, version=version)
                model_path = f"/v2/repository/models/{name}"
                if call("POST", f"{model_path}/unload", {})[0] != 200:
                    raise RecoveryError("unload_failed")
                if not _model_absent(call, metadata_path, model):
                    raise RecoveryError("model_state_changed_after_unload")
                if call("POST", f"{model_path}/load", load_payload)[0] != 200:
                    raise RecoveryError("load_failed")
                while True:
                    status, raw = call("GET", ready_path)
                    if status == 200:
                        _log("succeeded", model, version=version)
                        return True
                    if status != 400 or json.loads(raw) != _NOT_READY:
                        raise RecoveryError("readiness_check_failed")
                    time.sleep(max(0, min(2, deadline - time.monotonic())))
            finally:
                _set_cooldown(lock, time.monotonic() + _COOLDOWN_SECONDS)
    except RecoveryError as error:
        _log("failed", model, reason=str(error))
    except (OSError, http.client.HTTPException, ValueError, TypeError, RecursionError) as error:
        _log("failed", model, error_type=type(error).__name__)
    return False


def main(args):
    model, version, digest, port, parent, started = args
    try:
        selection = _selection(model)
        if selection is None or selection[1:] != (digest, int(port)):
            _log("skipped", model, reason="recovery_configuration_changed")
            return 1
        recovered = _recover(
            model, version or None, selection[0], port=int(port),
            source=(int(parent), started), digest=digest,
        )
        return 0 if recovered else 1
    except (OSError, ValueError, TypeError, RecursionError) as error:
        _log("failed", model, stage="configuration", error_type=type(error).__name__)
        return 1


def _expire(signum, frame):
    raise TimeoutError("recovery deadline exceeded")


if __name__ == "__main__":
    # Socket timeouts alone are per operation. Limit the lifetime of the
    # detached helper even if a local HTTP response sends progress slowly.
    signal.signal(signal.SIGALRM, _expire)
    signal.setitimer(signal.ITIMER_REAL, _TIMEOUT_SECONDS)
    raise SystemExit(main(sys.argv[1:]))
