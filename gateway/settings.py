# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

import logging
import os
from math import isfinite
from pathlib import Path
from urllib.parse import urlparse


from .observability import configure_logging


configure_logging()
logger = logging.getLogger("triton-chat-gateway")

TRITON_BASE_URL = os.environ.get("TRITON_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def _default_triton_grpc_url() -> str:
    parsed = urlparse(TRITON_BASE_URL)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8000
    if port == 8000:
        port = 8001
    return f"{host}:{port}"


def _normalize_grpc_url(value: str) -> str:
    value = value.rstrip("/")
    if "://" not in value:
        return value

    parsed = urlparse(value)
    if parsed.netloc:
        return parsed.netloc
    return value


TRITON_GRPC_URL = _normalize_grpc_url(
    os.environ.get("TRITON_GRPC_URL", _default_triton_grpc_url())
)
_WATCHER_MODEL_DIR = (
    os.environ.get("WATCHER_MODEL_DIR")
    or os.environ.get("TMP_ROOT")
    or os.environ.get("TMPDIR")
    or "/tmp"
)
MODELS_ACTIVE_DIR = Path(
    os.environ.get(
        "MODELS_ACTIVE_DIR",
        str(Path(_WATCHER_MODEL_DIR) / "models-active"),
    )
)


def _positive_timeout_seconds(name: str, default: str) -> float:
    try:
        value = float(os.environ.get(name, default))
    except ValueError:
        raise ValueError(f"{name} must be a finite positive number of seconds") from None
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number of seconds")
    return value


REQUEST_TIMEOUT_SECONDS = _positive_timeout_seconds("REQUEST_TIMEOUT_SECONDS", "600")
GENERATION_FIRST_TOKEN_TIMEOUT_SECONDS = _positive_timeout_seconds(
    "GATEWAY_GENERATION_FIRST_TOKEN_TIMEOUT_SECONDS", "120",
)
GENERATION_IDLE_TIMEOUT_SECONDS = _positive_timeout_seconds(
    "GATEWAY_GENERATION_IDLE_TIMEOUT_SECONDS", "60",
)
STREAM_SEND_TIMEOUT_SECONDS = _positive_timeout_seconds(
    "GATEWAY_STREAM_SEND_TIMEOUT_SECONDS", "60",
)
EMBEDDING_MAX_CONCURRENCY = max(
    int(os.environ.get("GATEWAY_EMBEDDING_MAX_CONCURRENCY", "8")),
    1,
)
TOKENIZER_PRELOAD = os.environ.get("TOKENIZER_PRELOAD", "true").lower() in {
    "1",
    "true",
    "yes",
}
TRUST_REMOTE_CODE = os.environ.get("TOKENIZER_TRUST_REMOTE_CODE", "true").lower() in {
    "1",
    "true",
    "yes",
}
TRITON_DEFAULT_STOP_SEQUENCE = "<|im_end|>"
STREAM_HOLDBACK_CHARS = int(os.environ.get("STREAM_HOLDBACK_CHARS", "48"))
LOG_PROMPT_PREVIEW = os.environ.get("LOG_PROMPT_PREVIEW", "false").lower() in {
    "1",
    "true",
    "yes",
}
