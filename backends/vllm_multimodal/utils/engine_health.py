# SPDX-License-Identifier: BSD-3-Clause


class StreamProgress:
    """Observe streams waiting for more engine output on a single event loop."""

    def __init__(self, warning_seconds: int):
        self.warning_seconds = warning_seconds
        self.waiting = 0
        self._last_output_at = 0.0
        self._warned = False

    def started_waiting(self, now: float) -> None:
        if self.waiting == 0:
            self.observed_output(now)
        self.waiting += 1

    def ended_waiting(self) -> None:
        self.waiting -= 1

    def observed_output(self, now: float) -> None:
        self._last_output_at = now
        self._warned = False

    def check_stall(self, now: float) -> float | None:
        if not self.warning_seconds or not self.waiting or self._warned:
            return None
        elapsed = now - self._last_output_at
        if elapsed >= self.warning_seconds:
            self._warned = True
            return elapsed
        return None
