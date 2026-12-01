# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

"""Match caller stops without interpreting model protocol markers."""

from array import array

from .generation_metadata import resolve_finish_reason


def _stops(value):
    return (value,) if isinstance(value, str) and value else tuple(value or ())


def truncate_at_caller_stop(text: str, stop: str | list[str] | None) -> tuple[str, bool]:
    start = None
    end = len(text) + 1
    for pattern in _stops(stop):
        match = text.find(pattern, 0, end)
        if match >= 0 and match + len(pattern) < end:
            start, end = match, match + len(pattern)
    return (text[:start], True) if start is not None else (text, False)


def _prefix_table(pattern: str) -> array:
    table = array("I", [0]) * len(pattern)
    matched = 0
    for offset in range(1, len(pattern)):
        char = pattern[offset]
        while matched and char != pattern[matched]:
            matched = table[matched - 1]
        if char == pattern[matched]:
            matched += 1
        table[offset] = matched
    return table


class CallerStopFilter:
    """Feed each character once and retain only a possible stop prefix."""

    def __init__(self, stop: str | list[str] | None):
        self.patterns = _stops(stop)
        self.tables = [_prefix_table(pattern) for pattern in self.patterns]
        self._snapshot = ""
        self._reset()

    def _reset(self):
        self._matched = [0] * len(self.patterns)
        self._held_pattern = ""
        self._held_length = 0
        self._stopped = False
        self._visible_length = 0

    def feed(self, delta: str, *, final: bool = False) -> tuple[str, bool]:
        if self._stopped:
            return "", True
        if not self.patterns:
            return delta, False

        def visible(count):
            # Any held tail is a prefix of a known stop. Recover it directly
            # rather than growing a text buffer as each character arrives.
            return self._held_pattern[:min(count, self._held_length)] + delta[:max(0, count - self._held_length)]

        for offset, char in enumerate(delta):
            for index, (pattern, table) in enumerate(zip(self.patterns, self.tables)):
                matched = self._matched[index]
                while matched and char != pattern[matched]:
                    matched = table[matched - 1]
                if char == pattern[matched]:
                    matched += 1
                if matched == len(pattern):
                    self._stopped = True
                    return visible(self._held_length + offset + 1 - matched), True
                self._matched[index] = matched

        index = max(range(len(self.patterns)), key=self._matched.__getitem__)
        keep = 0 if final else self._matched[index]
        output = visible(self._held_length + len(delta) - keep)
        self._held_pattern, self._held_length = self.patterns[index], keep
        return output, False

    def apply(self, text: str, *, final: bool = False) -> tuple[str, bool]:
        """Use the same matcher for adapters that expose a growing snapshot."""
        if not self.patterns:
            return text, False
        if not text.startswith(self._snapshot):
            self._snapshot = ""
            self._reset()
        output, stopped = self.feed(text[len(self._snapshot):], final=final)
        self._snapshot = text
        self._visible_length += len(output)
        return text[:self._visible_length], stopped


def resolve_caller_stop_finish(metadata, *, caller_stopped: bool = False,
                               stopped_locally: bool = False,
                               token_limit_reached: bool = False, tool_calls: bool = False) -> str:
    finish = resolve_finish_reason(metadata, token_limit_reached=token_limit_reached,
                                  tool_calls=tool_calls, stopped_locally=stopped_locally or caller_stopped)
    return "stop" if caller_stopped and not tool_calls else finish
