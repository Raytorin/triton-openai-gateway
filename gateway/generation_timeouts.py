# SPDX-License-Identifier: Apache-2.0

"""Deadlines for one upstream generation call."""
import asyncio
import logging
from contextlib import contextmanager
from typing import NoReturn

from fastapi import HTTPException

from .generation_metadata import GenerationMetadata
from .observability import log_event


logger = logging.getLogger("triton-chat-gateway")


class GenerationTimeout(HTTPException):
    def __init__(self, reason: str):
        super().__init__(504, "Generation timed out")
        self.reason = reason
        self.error = {"message": self.detail, "type": "server_error",
                      "param": None, "code": "generation_timeout"}


class GenerationDeadlines:
    def __init__(self, operation, model, transport, *, total, first=None, idle=None):
        self.operation = operation
        self.model = model
        self.transport = transport
        self.loop = asyncio.get_running_loop()
        self.started_at = self.loop.time()
        self.total_at = self.started_at + total
        self.progress_at = self.started_at + first if first is not None else None
        self.idle = idle
        self.completion_tokens = 0
        self.has_progress = False
        self.waiting = False
        self.timeout_reason = None

    def exclude_admission_wait(self, elapsed: float) -> None:
        """Start the upstream budget after the engine slot has been granted."""
        self.started_at += elapsed
        self.total_at += elapsed
        if self.progress_at is not None:
            self.progress_at += elapsed

    def observe(self, has_text: bool, metadata: GenerationMetadata | None) -> None:
        if metadata is not None:
            if metadata.finished:
                self.progress_at = None
                return
            count = metadata.completion_tokens or 0
            has_text = count > self.completion_tokens
            self.completion_tokens = count
        if has_text and self.idle is not None:
            self.has_progress = True
            self.progress_at = self.loop.time() + self.idle

    @contextmanager
    def delivering(self):
        """Exclude downstream backpressure from the token-idle budget."""
        delivery_started = self.loop.time()
        try:
            yield
        finally:
            if self.has_progress and self.progress_at is not None:
                # observe() may have moved the idle deadline during delivery.
                delivery_started = max(delivery_started, self.progress_at - self.idle)
                self.progress_at += self.loop.time() - delivery_started

    def _next_deadline(self) -> tuple[float, str]:
        deadline, reason = self.total_at, "request_timeout"
        if self.progress_at is not None and self.progress_at < deadline:
            deadline = self.progress_at
            reason = "generation_idle_timeout" if self.has_progress else "first_token_timeout"
        return deadline, reason

    def _record_timeout(self, reason: str) -> str:
        if self.timeout_reason is None:
            self.timeout_reason = reason
            log_event(logger, "triton.generation.timeout", f"Upstream generation timed out ({reason})",
                      level=logging.WARNING, model=self.model, transport=self.transport,
                      operation=self.operation, reason=reason,
                      elapsed_seconds=round(self.loop.time() - self.started_at, 3))
        return self.timeout_reason

    def expire_total(self) -> None:
        # If the event loop woke up after both deadlines, keep the earlier
        # limit while reading. During downstream delivery only total applies.
        reason = self._next_deadline()[1] if self.waiting else "request_timeout"
        self._record_timeout(reason)

    def fail(self, reason: str) -> NoReturn:
        raise GenerationTimeout(self._record_timeout(reason))

    async def wait(self, operation, *args, **kwargs):
        if self.timeout_reason is not None:
            raise GenerationTimeout(self.timeout_reason)
        deadline, reason = self._next_deadline()
        if self.loop.time() >= deadline:
            self.fail(reason)

        timer = asyncio.timeout_at(deadline)
        self.waiting = True
        try:
            async with timer:
                result = await operation(*args, **kwargs)
        except Exception:
            if timer.expired() or self.loop.time() >= deadline:
                self.fail(reason)
            raise
        finally:
            self.waiting = False
        if self.loop.time() >= deadline:
            self.fail(reason)
        return result
