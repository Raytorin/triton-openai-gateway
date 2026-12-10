# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from pathlib import Path
from typing import Any

import anyio
from fastapi import HTTPException

from .metrics import (
    ADMISSION_INFLIGHT,
    ADMISSION_QUEUED,
    ADMISSION_REJECTED,
    ADMISSION_WAIT,
    ENGINE_ADMISSION_WORK,
)
from .openai_errors import OpenAIHTTPError
from .settings import MODELS_ACTIVE_DIR


@dataclass(frozen=True)
class EngineWork:
    tokens: int = 0
    media_bytes: int = 0

    def __add__(self, other: EngineWork) -> EngineWork:
        return EngineWork(self.tokens + other.tokens, self.media_bytes + other.media_bytes)

    def __sub__(self, other: EngineWork) -> EngineWork:
        return EngineWork(self.tokens - other.tokens, self.media_bytes - other.media_bytes)

    def fits(self, tokens: int | None, media_bytes: int | None) -> bool:
        return (tokens is None or self.tokens <= tokens) and (media_bytes is None or self.media_bytes <= media_bytes)


@dataclass(frozen=True)
class GatePolicy:
    max_inflight: int
    max_queue: int
    queue_timeout_seconds: float
    max_inflight_tokens: int | None = None
    max_queue_tokens: int | None = None
    max_inflight_media_bytes: int | None = None
    max_queue_media_bytes: int | None = None


@dataclass(frozen=True)
class AdmissionPolicy:
    global_gate: GatePolicy
    model_gate: GatePolicy


class _BoundedGate:
    def __init__(self, scope: str, route: str, model: str, policy: GatePolicy):
        self.scope = scope
        self.route = route
        self.model = model
        self.policy = policy
        self._inflight = 0
        self._queued = 0
        self._inflight_work = EngineWork()
        self._queued_work = EngineWork()

    def _set_metrics(self) -> None:
        labels = (self.scope, self.route, self.model)
        ADMISSION_INFLIGHT.labels(*labels).set(self._inflight)
        ADMISSION_QUEUED.labels(*labels).set(self._queued)
        if self.scope == "engine":
            for state, work in (("inflight", self._inflight_work), ("queued", self._queued_work)):
                ENGINE_ADMISSION_WORK.labels(self.model, state, "tokens").set(work.tokens)
                ENGINE_ADMISSION_WORK.labels(self.model, state, "media_bytes").set(work.media_bytes)

    def _reject(self, reason: str, cause: BaseException | None = None) -> None:
        ADMISSION_REJECTED.labels(
            self.scope,
            self.route,
            self.model,
            reason,
        ).inc()
        if reason == "request_too_large":
            raise OpenAIHTTPError(
                413, f"Request exceeds the engine workload limit for model '{self.model}'",
                code="request_too_large",
            )
        error = OpenAIHTTPError(
            status_code=429,
            message=(
                f"Gateway is overloaded for model '{self.model}' and route "
                f"'{self.route}' ({reason})"
            ),
            kind="rate_limit_error",
            code="rate_limit_exceeded",
        )
        error.headers = {"Retry-After": "1"}
        if cause is not None:
            raise error from cause
        raise error


class AdmissionLease:
    def __init__(
        self, gates: list[_BoundedGate], wait_seconds: float = 0.0, *,
        condition: asyncio.Condition | None = None, work: EngineWork = EngineWork(),
    ):
        self._gates = gates
        self._condition = condition or asyncio.Condition()
        self._work = work
        self.wait_seconds = max(float(wait_seconds), 0.0)
        self._released = False

    async def release(self) -> None:
        cancelled = None
        # Return every slot atomically. Even repeated Task.cancel() must wait
        # for accounting to finish once this request owns the lease.
        with anyio.CancelScope(shield=True):
            while not self._released:
                try:
                    async with self._condition:
                        if self._released:
                            break
                        for gate in self._gates:
                            gate._inflight -= 1
                            gate._inflight_work -= self._work
                            gate._set_metrics()
                        self._released = True
                        self._condition.notify_all()
                except asyncio.CancelledError as exc:
                    cancelled = exc
        if cancelled is not None:
            raise cancelled


class AdmissionController:
    def __init__(self) -> None:
        self._gates: dict[tuple[Any, ...], _BoundedGate] = {}
        self._lock = asyncio.Lock()
        self._condition = asyncio.Condition()

    async def acquire(self, route: str, model: str, model_path: Path | None) -> AdmissionLease:
        policy = load_admission_policy(model_path, route)
        global_gate = await self._gate(
            ("global", policy.global_gate),
            "global",
            "all",
            "all",
            policy.global_gate,
        )
        model_gate = await self._gate(
            ("model", route, model, policy.model_gate),
            "model",
            route,
            model,
            policy.model_gate,
        )
        gates = [global_gate, model_gate]
        return await self._acquire(gates)

    async def acquire_engine(self, model: str, *, work: EngineWork = EngineWork()) -> AdmissionLease:
        policy = load_engine_admission_policy(model)
        # Keep the same gate when the sidecar changes while calls are in flight.
        gate = await self._gate(("engine", model), "engine", "all", model, policy)
        return await self._acquire([gate], engine_policy=policy, work=work)

    async def _acquire(
        self, gates: list[_BoundedGate], *, engine_policy: GatePolicy | None = None, work: EngineWork = EngineWork(),
    ) -> AdmissionLease:
        started_at = time.monotonic()
        # Reserve the budgets atomically. A waiter occupies queue capacity only.
        async with self._condition:
            if engine_policy is not None and gates[0].policy != engine_policy:
                gates[0].policy = engine_policy
                self._condition.notify_all()

            def available() -> bool:
                return all(
                    g._inflight < g.policy.max_inflight and (g._inflight_work + work).fits(
                        g.policy.max_inflight_tokens, g.policy.max_inflight_media_bytes,
                    )
                    for g in gates
                )

            for gate in gates:
                if not work.fits(gate.policy.max_inflight_tokens, gate.policy.max_inflight_media_bytes):
                    gate._reject("request_too_large")

            if not available():
                for gate in gates:
                    if gate._queued >= gate.policy.max_queue:
                        gate._reject("queue_full")
                    if not (gate._queued_work + work).fits(gate.policy.max_queue_tokens, gate.policy.max_queue_media_bytes):
                        gate._reject("queue_work_full")
                for gate in gates:
                    gate._queued += 1
                    gate._queued_work += work
                    gate._set_metrics()
                timeout_gate = min(gates, key=lambda g: g.policy.queue_timeout_seconds)
                try:
                    async with asyncio.timeout(timeout_gate.policy.queue_timeout_seconds):
                        await self._condition.wait_for(available)
                except TimeoutError as exc:
                    timeout_gate._reject("queue_timeout", exc)
                finally:
                    for gate in gates:
                        gate._queued -= 1
                        gate._queued_work -= work
                        gate._set_metrics()
            for gate in gates:
                gate._inflight += 1
                gate._inflight_work += work
                gate._set_metrics()
        wait_seconds = time.monotonic() - started_at
        for gate in gates:
            ADMISSION_WAIT.labels(gate.scope, gate.route, gate.model).observe(wait_seconds)
        return AdmissionLease(gates, wait_seconds, condition=self._condition, work=work)

    async def _gate(
        self,
        key: tuple[Any, ...],
        scope: str,
        route: str,
        model: str,
        policy: GatePolicy,
    ) -> _BoundedGate:
        async with self._lock:
            gate = self._gates.get(key)
            if gate is None:
                gate = _BoundedGate(scope, route, model, policy)
                self._gates[key] = gate
            return gate


def load_admission_policy(model_path: Path | None, route: str) -> AdmissionPolicy:
    route_config = _model_admission_config(model_path).get(route, {})
    if not isinstance(route_config, dict):
        route_config = {}

    global_policy = GatePolicy(
        max_inflight=_env_int("GATEWAY_MAX_INFLIGHT_REQUESTS", 256),
        max_queue=_env_int("GATEWAY_MAX_QUEUE_SIZE", 512, allow_zero=True),
        queue_timeout_seconds=_env_float("GATEWAY_QUEUE_TIMEOUT_SECONDS", 30.0),
    )
    prefix = "MEDIA" if route == "media" else route.upper()
    if route == "media":
        default_inflight, default_queue = 4, 16
    elif route == "audio":
        default_inflight, default_queue = 1, 8
    elif route == "rerank":
        # A Python reranker normally owns one GPU model instance.
        default_inflight, default_queue = 1, 64
    else:
        default_inflight, default_queue = 64, 256
    model_policy = GatePolicy(
        max_inflight=_configured_int(
            route_config,
            "max_inflight",
            f"GATEWAY_{prefix}_MAX_INFLIGHT_REQUESTS",
            default_inflight,
        ),
        max_queue=_configured_int(
            route_config,
            "max_queue",
            f"GATEWAY_{prefix}_MAX_QUEUE_SIZE",
            default_queue,
            allow_zero=True,
        ),
        queue_timeout_seconds=_configured_float(
            route_config,
            "queue_timeout_seconds",
            f"GATEWAY_{prefix}_QUEUE_TIMEOUT_SECONDS",
            global_policy.queue_timeout_seconds,
        ),
    )
    return AdmissionPolicy(global_gate=global_policy, model_gate=model_policy)


def load_engine_admission_policy(model: str) -> GatePolicy:
    name = Path(model)
    model_path = None if name.is_absolute() or ".." in name.parts else MODELS_ACTIVE_DIR / name
    configured = _model_admission_config(model_path).get("engine", {})
    if not isinstance(configured, dict):
        raise HTTPException(500, "Invalid model engine admission configuration")
    return GatePolicy(
        max_inflight=_configured_int(configured, "max_inflight", "GATEWAY_ENGINE_MAX_INFLIGHT_REQUESTS", 64),
        max_queue=_configured_int(configured, "max_queue", "GATEWAY_ENGINE_MAX_QUEUE_SIZE", 256, allow_zero=True),
        queue_timeout_seconds=_configured_float(
            configured, "queue_timeout_seconds", "GATEWAY_ENGINE_QUEUE_TIMEOUT_SECONDS", 30.0,
        ),
        max_inflight_tokens=_work_limit(configured, "max_inflight_tokens"),
        max_queue_tokens=_work_limit(configured, "max_queue_tokens", allow_zero=True),
        max_inflight_media_bytes=_work_limit(configured, "max_inflight_media_bytes"),
        max_queue_media_bytes=_work_limit(configured, "max_queue_media_bytes", allow_zero=True),
    )


def _work_limit(configured: dict[str, Any], key: str, *, allow_zero: bool = False) -> int | None:
    value = configured.get(key)
    if key not in configured:
        environment = os.environ.get(f"GATEWAY_ENGINE_{key.upper()}")
        if environment:
            try:
                value = int(environment)
            except ValueError as exc:
                raise HTTPException(500, f"Invalid engine admission setting '{key}'") from exc
    if value is None:
        return None
    if type(value) is not int or value < (0 if allow_zero else 1):
        raise HTTPException(500, f"Invalid engine admission setting '{key}'")
    return value


def _model_admission_config(model_path: Path | None) -> dict[str, Any]:
    if model_path is None:
        return {}
    config_path = model_path / "gateway.json"
    try:
        modified_ns = config_path.stat().st_mtime_ns
    except FileNotFoundError:
        return {}
    return _read_admission_config(str(config_path), modified_ns)


@lru_cache(maxsize=256)
def _read_admission_config(config_path: str, modified_ns: int) -> dict[str, Any]:
    del modified_ns
    path = Path(config_path)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    configured = payload.get("admission", {}) if isinstance(payload, dict) else {}
    return configured if isinstance(configured, dict) else {}


def _configured_int(
    configured: dict[str, Any],
    key: str,
    env_name: str,
    default: int,
    *,
    allow_zero: bool = False,
) -> int:
    try:
        value = int(configured[key])
    except (KeyError, TypeError, ValueError, OverflowError):
        return _env_int(env_name, default, allow_zero=allow_zero)
    minimum = 0 if allow_zero else 1
    return max(value, minimum)


def _configured_float(
    configured: dict[str, Any],
    key: str,
    env_name: str,
    default: float,
) -> float:
    try:
        value = float(configured[key])
    except (KeyError, TypeError, ValueError, OverflowError):
        return _env_float(env_name, default)
    return max(value, 0.001) if isfinite(value) else _env_float(env_name, default)


def _env_int(name: str, default: int, *, allow_zero: bool = False) -> int:
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    minimum = 0 if allow_zero else 1
    return max(value, minimum)


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(value, 0.001) if isfinite(value) else default
