# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

"""Shared function-tool policy, independent of model output syntax.

Parsers decode model formats; this module checks the resulting calls against
the caller's policy. It does not claim to provide constrained generation or
strict JSON Schema enforcement merely by checking a generated result.
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
import re
from typing import Any

import anyio
from fastapi import HTTPException

from .generation_types import GenerationEvent
from .tool_parsers import UnsupportedJsonNumber, load_exact_json


FUNCTION_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")


@dataclass(frozen=True)
class ToolPolicy:
    allowed_names: frozenset[str]
    require_call: bool = False
    allow_parallel: bool = True


def _invalid_request(message: str) -> None:
    raise HTTPException(status_code=400, detail=message)


def _invalid_output() -> None:
    # Neither arbitrary function names nor generated arguments belong in a
    # public diagnostic. The API boundary can safely expose this fixed text.
    raise HTTPException(status_code=502, detail="Model output violated the requested function-tool contract")


def validate_tool_request(
    tools: list[dict[str, Any]] | None,
    tool_choice: Any = None,
    parallel_tool_calls: bool | None = None,
) -> ToolPolicy:
    """Validate request controls before inference and compile output policy."""
    if parallel_tool_calls is not None and type(parallel_tool_calls) is not bool:
        _invalid_request("parallel_tool_calls must be a boolean")
    if tools is not None and not isinstance(tools, list):
        _invalid_request("tools must be a list of function definitions")
    names: set[str] = set()
    for tool in tools or []:
        if (not isinstance(tool, dict) or tool.get("type") != "function"
                or set(tool) - {"type", "function"}):
            _invalid_request("Only client-executed function tools are supported")
        function = tool.get("function")
        if not isinstance(function, dict):
            _invalid_request("tool.function must be an object")
        if set(function) - {"name", "description", "parameters", "strict"}:
            _invalid_request("Unsupported function definition parameter")
        name = function.get("name")
        if not isinstance(name, str) or FUNCTION_NAME.fullmatch(name) is None:
            _invalid_request("Function names must contain 1-64 letters, digits, underscores or hyphens")
        if name in names:
            _invalid_request("Function names must be unique")
        names.add(name)
        description = function.get("description")
        if description is not None and not isinstance(description, str):
            _invalid_request("Function description must be a string")
        strict = function.get("strict")
        if strict is not None and type(strict) is not bool:
            _invalid_request("Function strict must be a boolean")
        if strict is True:
            _invalid_request("Strict function argument generation is not supported; use strict=false or text/response_format for constrained JSON output")
        parameters = function.get("parameters")
        if parameters is not None:
            if not isinstance(parameters, dict) or parameters.get("type", "object") != "object":
                _invalid_request("Function parameters must be a JSON Schema object")
            if "properties" in parameters and not isinstance(parameters["properties"], dict):
                _invalid_request("Function parameter properties must be an object")
            required = parameters.get("required", [])
            if not isinstance(required, list) or any(not isinstance(item, str) for item in required):
                _invalid_request("Function parameter required must be a list of strings")

    require_call = False
    allowed_names = frozenset(names)
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function")
        if (set(tool_choice) != {"type", "function"}
                or tool_choice.get("type") != "function"
                or not isinstance(function, dict) or set(function) != {"name"}):
            _invalid_request("tool_choice must name a function from tools")
        name = function.get("name")
        if not isinstance(name, str) or name not in names:
            _invalid_request("Selected function must be present in tools")
        allowed_names = frozenset({name})
        require_call = True
    elif tool_choice is None or tool_choice == "auto":
        pass
    elif tool_choice == "none":
        allowed_names = frozenset()
    elif tool_choice == "required":
        if not names:
            _invalid_request("tool_choice=required requires tools")
        require_call = True
    else:
        _invalid_request("Unsupported tool_choice")
    return ToolPolicy(allowed_names, require_call, parallel_tool_calls is not False)


def validate_tool_output(
    tool_calls: list[dict[str, Any]],
    policy: ToolPolicy,
    *,
    finish_reason: str | None = None,
) -> None:
    """Reject a successful model result that violates the requested policy.

    Length exhaustion is incomplete output, not proof that a required function
    was refused. Its partial argument strings must remain available to clients.
    Names and parallel limits apply to every call, including incomplete ones.
    """
    if not isinstance(tool_calls, list):
        _invalid_output()
    incomplete = finish_reason == "length"
    if not incomplete and policy.require_call and not tool_calls:
        _invalid_output()
    if not policy.allow_parallel and len(tool_calls) > 1:
        _invalid_output()
    call_ids = set()
    for call in tool_calls:
        if not isinstance(call, dict) or call.get("type") != "function":
            _invalid_output()
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id or call_id in call_ids:
            _invalid_output()
        call_ids.add(call_id)
        function = call.get("function")
        if not isinstance(function, dict):
            _invalid_output()
        name = function.get("name")
        if not isinstance(name, str) or name not in policy.allowed_names:
            _invalid_output()
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            _invalid_output()
        if not incomplete:
            try:
                decoded = load_exact_json(arguments)
            except (ValueError, UnsupportedJsonNumber):
                _invalid_output()
            if not isinstance(decoded, dict):
                _invalid_output()


@dataclass
class _StreamCall:
    identifier: str
    name: str
    arguments: list[str] = field(default_factory=list)

    def completed(self) -> dict[str, Any]:
        return {"id": self.identifier, "type": "function",
                "function": {"name": self.name, "arguments": "".join(self.arguments)}}


def _observe_tool_deltas(calls, call_ids, deltas, policy):
    if not isinstance(deltas, list):
        _invalid_output()
    for delta in deltas:
        if not isinstance(delta, dict):
            _invalid_output()
        index = delta.get("index")
        if type(index) is not int or index < 0 or delta.get("type") not in (None, "function"):
            _invalid_output()
        function = delta.get("function")
        if not isinstance(function, dict):
            _invalid_output()
        name = function.get("name")
        identifier = delta.get("id")
        call = calls.get(index)
        if call is None:
            if (not isinstance(identifier, str) or not identifier or identifier in call_ids
                    or not isinstance(name, str) or name not in policy.allowed_names
                    or not policy.allow_parallel and calls):
                _invalid_output()
            call = calls[index] = _StreamCall(identifier, name)
            call_ids.add(identifier)
        elif identifier not in (None, call.identifier) or name not in (None, call.name):
            _invalid_output()
        arguments = function.get("arguments")
        if arguments is not None:
            if not isinstance(arguments, str):
                _invalid_output()
            call.arguments.append(arguments)


class _ValidatedToolEvents:
    """Own the source even when an HTTP disconnect precedes iteration."""

    def __init__(self, events: AsyncIterator[GenerationEvent], policy: ToolPolicy):
        self._events = events
        self._closed = False
        self._iterator = _validated_tool_events(events, policy, self._close_source)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._closed:
            raise StopAsyncIteration
        return await anext(self._iterator)

    async def _close_source(self):
        if self._closed:
            return
        self._closed = True
        if close := getattr(self._events, "aclose", None):
            with anyio.CancelScope(shield=True):
                await close()

    async def aclose(self):
        try:
            await self._iterator.aclose()
        finally:
            await self._close_source()


def validate_tool_events(
    events: AsyncIterator[GenerationEvent], policy: ToolPolicy,
) -> AsyncIterator[GenerationEvent]:
    """Check a call's identity before emission and its arguments at completion.

    The existing tagged parsers commit to a complete name and ID in their
    first delta. Keep those deltas flowing while retaining only argument
    fragments needed to distinguish valid completion from partial output.
    """
    return _ValidatedToolEvents(events, policy)


async def _validated_tool_events(events, policy, close_source):
    calls: dict[int, _StreamCall] = {}
    call_ids: set[str] = set()
    terminal = None
    try:
        async for event in events:
            if terminal is not None or not isinstance(event.delta, dict):
                _invalid_output()
            deltas = event.delta.get("tool_calls")
            if deltas is not None:
                _observe_tool_deltas(calls, call_ids, deltas, policy)
            if event.finish_reason is not None:
                terminal = event
            else:
                yield event
        if terminal is None:
            _invalid_output()
        validate_tool_output([call.completed() for call in calls.values()], policy,
                             finish_reason=terminal.finish_reason)
        yield terminal
    finally:
        await close_source()
