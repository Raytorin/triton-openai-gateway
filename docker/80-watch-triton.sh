#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

WATCH_TRITON_BIN="${WATCH_TRITON_BIN:-/usr/local/bin/watch_triton.sh}"

fail_startup() {
    echo "$(date '+%F %T') watcher startup failed: $*" >&2
    return 1
}

is_remote_path() {
    [[ "$1" == *"://"* ]]
}

prepare_directory() {
    local path="$1"
    local label="$2"

    if is_remote_path "${path}"; then
        fail_startup "${label} must be a local filesystem path"
        return 1
    fi
    if [[ -e "${path}" && ! -d "${path}" ]]; then
        fail_startup "${label} is not a directory: ${path}"
        return 1
    fi
    if [[ ! -d "${path}" ]]; then
        if ! mkdir -p -- "${path}"; then
            fail_startup "cannot create ${label}: ${path}"
            return 1
        fi
        echo "$(date '+%F %T') created ${label}: ${path}"
    else
        echo "$(date '+%F %T') using existing ${label}: ${path}"
    fi
    if [[ ! -r "${path}" || ! -w "${path}" || ! -x "${path}" ]]; then
        fail_startup "${label} must be readable, writable and searchable: ${path}"
        return 1
    fi
}

resolve_watcher_directories() {
    local model_dir=""
    local model_dir_source=""
    local active_dir=""
    local active_dir_source=""

    if [[ -v WATCHER_MODEL_DIR ]]; then
        if [[ -z "${WATCHER_MODEL_DIR}" ]]; then
            fail_startup "WATCHER_MODEL_DIR is set but empty"
            return 1
        fi
        model_dir="${WATCHER_MODEL_DIR}"
        model_dir_source="WATCHER_MODEL_DIR"
    elif [[ -v TMP_ROOT ]]; then
        if [[ -z "${TMP_ROOT}" ]]; then
            fail_startup "TMP_ROOT is set but empty"
            return 1
        fi
        model_dir="${TMP_ROOT}"
        model_dir_source="TMP_ROOT"
    elif [[ -n "${TMPDIR:-}" ]]; then
        model_dir="${TMPDIR}"
        model_dir_source="TMPDIR"
    else
        model_dir="/tmp"
        model_dir_source="default"
    fi

    if [[ -v MODELS_ACTIVE_DIR ]]; then
        if [[ -z "${MODELS_ACTIVE_DIR}" ]]; then
            fail_startup "MODELS_ACTIVE_DIR is set but empty"
            return 1
        fi
        active_dir="${MODELS_ACTIVE_DIR}"
        active_dir_source="MODELS_ACTIVE_DIR"
    else
        active_dir="${model_dir%/}/models-active"
        active_dir_source="derived"
    fi

    if [[ "${active_dir}" == "${model_dir}" ]]; then
        fail_startup "MODELS_ACTIVE_DIR must differ from watcher model directory"
        return 1
    fi

    export WATCHER_MODEL_DIR="${model_dir}"
    export WATCHER_MODEL_DIR_SOURCE="${model_dir_source}"
    export MODELS_ACTIVE_DIR="${active_dir}"
    export MODELS_ACTIVE_DIR_SOURCE="${active_dir_source}"

    # Compatibility with release 5 watcher scripts.
    export TMP_ROOT="${model_dir}"

    # Keep NVIDIA frontend and the custom gateway on the same active registry.
    export TRITON_FRONTEND_LOCAL_MODEL_REPOSITORY="${active_dir}"
}

if ! resolve_watcher_directories; then
    return 1 2>/dev/null || exit 1
fi

if ! prepare_directory "${WATCHER_MODEL_DIR}" "watcher model directory"; then
    return 1 2>/dev/null || exit 1
fi
if ! prepare_directory "${MODELS_ACTIVE_DIR}" "models-active directory"; then
    return 1 2>/dev/null || exit 1
fi

echo "$(date '+%F %T') selected watcher model directory ${WATCHER_MODEL_DIR} (source=${WATCHER_MODEL_DIR_SOURCE})"
echo "$(date '+%F %T') selected models-active directory ${MODELS_ACTIVE_DIR} (source=${MODELS_ACTIVE_DIR_SOURCE})"

if [[ ! -x "${WATCH_TRITON_BIN}" ]]; then
    fail_startup "watcher is not executable: ${WATCH_TRITON_BIN}"
    return 1 2>/dev/null || exit 1
fi

watcher_restart_delay="${WATCHER_RESTART_DELAY_SECONDS-2}"
if [[ ! "${watcher_restart_delay}" =~ ^[1-9][0-9]?$ ]] || (( watcher_restart_delay > 60 )); then
    fail_startup "WATCHER_RESTART_DELAY_SECONDS must be an integer from 1 to 60"
    return 1 2>/dev/null || exit 1
fi

# The sourced NVIDIA entrypoint replaces itself with Triton. The launcher PID
# stays the same across exec, so supervision ends when that process exits.
watcher_owner_pid="${BASHPID}"
python3 -I - "${watcher_owner_pid}" "${watcher_restart_delay}" "${WATCH_TRITON_BIN}" "$@" <<'PY' &
import os
import signal
import subprocess
import sys
import time

owner_pid, restart_delay = map(int, sys.argv[1:3])
command = sys.argv[3:]
stopping = False


def stop_supervisor(*_):
    global stopping
    stopping = True


def owner_alive():
    return not stopping and os.getppid() == owner_pid


def signal_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return False
    return True


def stop_watcher(process):
    if signal_group(process, signal.SIGTERM):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            process.poll()
            if not signal_group(process, 0):
                break
            time.sleep(0.05)
        else:
            signal_group(process, signal.SIGKILL)
    process.wait()


def supervise():
    while owner_alive():
        try:
            process = subprocess.Popen(command, start_new_session=True)
        except OSError as error:
            failure = str(error)
        else:
            try:
                while owner_alive() and process.poll() is None:
                    time.sleep(0.1)
            finally:
                stop_watcher(process)
            if process.returncode == 0:
                return
            failure = f"exit status {process.returncode}"
        if not owner_alive():
            return
        print(f"watcher failed ({failure}); restarting in {restart_delay}s", file=sys.stderr, flush=True)
        retry_at = time.monotonic() + restart_delay
        while owner_alive() and (remaining := retry_at - time.monotonic()) > 0:
            time.sleep(min(remaining, 0.1))


signal.signal(signal.SIGTERM, stop_supervisor)
signal.signal(signal.SIGINT, stop_supervisor)
supervise()
PY
echo "$(date '+%F %T') started ${WATCH_TRITON_BIN} supervisor in background (pid=$!)"

return 0 2>/dev/null || exit 0
