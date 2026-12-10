# SPDX-License-Identifier: Apache-2.0
"""Capture Python stacks through the pinned vLLM shared-memory warning."""
import faulthandler
import fcntl
import logging
import os
from pathlib import Path
import re
import signal
import stat
import sys
import tempfile
import time


_DIRECTORY = "TRITON_VLLM_STACK_DIR"
_SESSION_ENV = "TRITON_VLLM_STACK_SESSION"
_RINGBUFFER = "vllm.distributed.device_communicators.shm_broadcast"
_WARNING = "No available shared memory broadcast block found "
_CAPTURE_INTERVAL = 300
_MAX_PROCESSES = 256
_SIGNAL = signal.SIGRTMIN + 5  # Reserved for these model-local spawn children.
_IDENTITY = re.compile(r"([1-9][0-9]{0,8})-([0-9]{1,20})")
_LOGGER = logging.getLogger("vllm.triton_stack_diagnostics")
_owner_session = None
_child_fd = None  # faulthandler keeps this descriptor until the child exits.


def _private_directory(path: Path) -> Path:
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError("stack directory must be an absolute path without symlinks")
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("stack directory must be private to the backend UID")
    return path


def _process_identity(pid: int) -> tuple[int, int]:
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[1]), int(fields[19])  # Parent PID and start time (field 22).


def _decode_identity(identity: str) -> tuple[int, int]:
    match = _IDENTITY.fullmatch(identity)
    if not match:
        raise ValueError("invalid stack session process identity")
    return int(match[1]), int(match[2])


def _is_descendant(pid: int, owner: tuple[int, int]) -> bool:
    for _ in range(32):
        if pid <= 1:
            return False
        parent, start = _process_identity(pid)
        if pid == owner[0]:
            return start == owner[1]
        pid = parent
    return False


def _signal_mask(pid: int, field: str) -> bool:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(f"{field}:"):
            return bool(int(line.split()[1], 16) & (1 << (_SIGNAL - 1)))
    raise ValueError("unavailable process signal disposition")


def _check_private_file(fd: int) -> None:
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
            or info.st_mode & 0o077 or info.st_nlink != 1):
        raise ValueError("expected a private stack session file")


def _capture(session: Path, owner: tuple[int, int]) -> None:
    if not (session / "ready").is_file():
        return
    now = time.monotonic()
    lock_fd = os.open(session / "capture.lock",
                      os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(lock_fd, "a+") as lock:
        _check_private_file(lock_fd)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        lock.seek(0)
        previous = lock.read().strip()
        if previous and now - float(previous) < _CAPTURE_INTERVAL:
            return
        # Persist the cooldown even if a child exits while it is being collected.
        lock.seek(0)
        lock.truncate()
        lock.write(str(now))
        lock.flush()
        signaled = []
        for path in sorted(session.glob("*.stack"))[:_MAX_PROCESSES]:
            try:
                pid, start = _decode_identity(path.stem)
                if pid == owner[0]:
                    continue
                pidfd = os.pidfd_open(pid)
                try:
                    if (_process_identity(pid)[1] != start or not _is_descendant(pid, owner)
                            or not _signal_mask(pid, "SigCgt")):
                        continue
                    # Each process has one rolling dump, written by faulthandler
                    # through an append-only descriptor it registered at spawn.
                    fd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                    try:
                        _check_private_file(fd)
                        os.ftruncate(fd, 0)
                    finally:
                        os.close(fd)
                    signal.pidfd_send_signal(pidfd, _SIGNAL)
                    signaled.append(pid)
                finally:
                    os.close(pidfd)
            except (OSError, ValueError):
                continue
    _LOGGER.warning("vllm.stack_capture session=%s signaled_pids=%s", session.name, signaled)


def _try_capture(session: Path, owner: tuple[int, int]) -> None:
    try:
        _capture(session, owner)
    except (OSError, ValueError):
        _LOGGER.warning("vllm.stack_capture_failed session=%s", session.name)


class _RingbufferWarning(logging.Filter):
    def __init__(self, session: Path, owner: tuple[int, int]):
        super().__init__(_RINGBUFFER)
        self.session = session
        self.owner = owner

    def filter(self, record: logging.LogRecord) -> bool:
        # The pinned vLLM emits these warning messages at INFO level.
        if (record.name == _RINGBUFFER and record.levelno >= logging.INFO
                and isinstance(record.msg, str) and record.msg.startswith(_WARNING)):
            _try_capture(self.session, self.owner)
        return True


def start_session(model_name: str) -> None:
    """Enable a model-local stack session before spawning its vLLM engine."""
    global _owner_session
    directory = os.environ.get(_DIRECTORY)
    if not directory or _owner_session is not None:
        return
    try:
        root = _private_directory(Path(directory))
        if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
            raise ValueError("vLLM stack collection requires pidfd support")
        pid = os.getpid()
        os.close(os.pidfd_open(pid))
        owner = (pid, _process_identity(pid)[1])
        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", model_name)[:48]
        session = Path(tempfile.mkdtemp(prefix=f"model-{safe_name}-", dir=root))
        (session / "owner").write_text(f"{owner[0]}-{owner[1]}", encoding="ascii")
        directory = str(Path(__file__).resolve().parent)
        search_paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
        os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys((directory, *filter(None, search_paths))))
        os.environ[_SESSION_ENV] = str(session)
        logging.getLogger(_RINGBUFFER).addFilter(_RingbufferWarning(session, owner))
        _owner_session = (session, owner)
    except (OSError, ValueError) as error:
        _LOGGER.warning("vllm.stack_session_unavailable error_type=%s", type(error).__name__)


def mark_session_ready() -> None:
    """Capture serving stalls after model initialization has completed."""
    if _owner_session is not None:
        session, _ = _owner_session
        try:
            (session / "ready").touch(mode=0o600)
        except OSError:
            _LOGGER.warning("vllm.stack_session_ready_failed session=%s", session.name)


def capture_stream_stall() -> None:
    """Snapshot on the backend's existing no-progress signal as a second trigger."""
    if _owner_session is not None:
        _try_capture(*_owner_session)


def register_child() -> None:
    """Register only model-local multiprocessing spawn interpreters at startup."""
    global _child_fd
    session_path = os.environ.get(_SESSION_ENV)
    if not session_path or _child_fd is not None or "-c" not in sys.orig_argv:
        return
    command = sys.orig_argv[sys.orig_argv.index("-c") + 1:]
    if not command or not command[0].startswith("from multiprocessing.spawn import spawn_main; spawn_main("):
        return
    try:
        root = _private_directory(Path(os.environ.get(_DIRECTORY, "")))
        session = _private_directory(Path(session_path))
        if session.parent != root:
            raise ValueError("stack session must belong to the configured directory")
        owner = _decode_identity((session / "owner").read_text(encoding="ascii"))
        pid = os.getpid()
        if pid == owner[0] or not _is_descendant(pid, owner):
            return
        if _signal_mask(pid, "SigCgt") or _signal_mask(pid, "SigIgn"):
            raise ValueError("vLLM stack signal is already in use")
        start = _process_identity(pid)[1]
        path = session / f"{pid}-{start}.stack"
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            faulthandler.register(_SIGNAL, file=fd, all_threads=True)
        except (OSError, RuntimeError, ValueError):
            os.close(fd)
            path.unlink(missing_ok=True)
            raise
        _child_fd = fd
        logging.getLogger(_RINGBUFFER).addFilter(_RingbufferWarning(session, owner))
    except (OSError, RuntimeError, ValueError) as error:
        _LOGGER.warning("vllm.stack_registration_failed error_type=%s", type(error).__name__)
