# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

"""Validate function-tool requests and model outputs at the shared API boundary."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from decimal import Decimal
import json
import re
from typing import Any

import anyio
from fastapi import HTTPException
from jsonschema import Draft202012Validator, validators
from jsonschema.exceptions import SchemaError
from jsonschema.protocols import Validator
from referencing import Registry
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

from .cpu_work import checkpoint, run_cpu
from .generation_types import GenerationEvent
from .openai_errors import OpenAIHTTPError
from .tool_parsers import UnsupportedJsonNumber, load_exact_json


FUNCTION_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_STRICT_SCHEMA_KEYS = frozenset({
    "$defs", "$ref", "type", "properties", "required", "additionalProperties",
    "items", "anyOf", "enum", "const", "minimum", "maximum", "exclusiveMinimum",
    "exclusiveMaximum", "minLength", "maxLength", "minItems", "maxItems",
    "title", "description", "default", "examples",
})
_MAX_STRICT_SCHEMA_DEPTH = 32
_MAX_STRICT_SCHEMA_NODES = 5000
_MAX_STRICT_VALIDATION_STEPS = 50000
_validation_budget = ContextVar("strict_tool_validation_budget", default=0)


class _StrictValidationLimit(Exception):
    pass


def _exact_integer(checker, value):
    if isinstance(value, Decimal):
        return value == value.to_integral_value()
    return Draft202012Validator.TYPE_CHECKER.is_type(value, "integer")


def _limit_keyword(validate):
    def limited(*args):
        remaining = _validation_budget.get()
        if remaining <= 0:
            raise _StrictValidationLimit
        _validation_budget.set(remaining - 1)
        if remaining % 128 == 0:
            checkpoint()
        yield from validate(*args)

    return limited


_StrictValidator = validators.extend(
    Draft202012Validator,
    validators={
        keyword: _limit_keyword(validate)
        for keyword, validate in Draft202012Validator.VALIDATORS.items()
        if keyword in _STRICT_SCHEMA_KEYS
    },
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine("integer", _exact_integer),
)


@dataclass(frozen=True)
class ToolPolicy:
    allowed_names: frozenset[str]
    require_call: bool = False
    allow_parallel: bool = True
    strict_schemas: dict[str, Validator] = field(default_factory=dict)


def _invalid_request(message: str) -> None:
    raise HTTPException(status_code=400, detail=message)


def _invalid_output() -> None:
    # Neither arbitrary function names nor generated arguments belong in a
    # public diagnostic. The API boundary can safely expose this fixed text.
    raise OpenAIHTTPError(502, "Model output violated the requested function-tool contract",
                          kind="server_error", code="invalid_tool_output")


def _invalid_schema(message: str) -> None:
    raise OpenAIHTTPError(400, message, param="tools", code="invalid_tool_schema")


def _strict_schema_nodes(schema: dict) -> dict[int, dict]:
    """Restrict validation to a closed, locally resolvable JSON Schema subset."""
    pending = [(schema, 0)]
    nodes = {}
    while pending:
        checkpoint()
        node, depth = pending.pop()
        if depth > _MAX_STRICT_SCHEMA_DEPTH or len(nodes) == _MAX_STRICT_SCHEMA_NODES:
            _invalid_schema("Strict function schema exceeds the supported complexity")
        if not isinstance(node, dict) or set(node) - _STRICT_SCHEMA_KEYS:
            _invalid_schema("Strict function schema contains an unsupported keyword or schema")
        nodes[id(node)] = node
        types = node.get("type")
        properties = node.get("properties", {})
        definitions = node.get("$defs", {})
        alternatives = node.get("anyOf", [])
        required = node.get("required", [])
        if (not isinstance(properties, dict) or not isinstance(definitions, dict)
                or not isinstance(alternatives, list) or not isinstance(required, list)):
            _invalid_schema("Invalid strict function JSON Schema")
        has_items = "items" in node
        children = len(properties) + len(definitions) + len(alternatives) + has_items
        if len(nodes) + len(pending) + children > _MAX_STRICT_SCHEMA_NODES:
            _invalid_schema("Strict function schema exceeds the supported complexity")
        if (types == "object" or isinstance(types, list) and "object" in types
                or "properties" in node or "required" in node or "additionalProperties" in node):
            if (node.get("additionalProperties") is not False or len(required) != len(properties)
                    or set(required) != set(properties)):
                _invalid_schema("Strict function schema objects must require all properties and forbid extra ones")
        if not node.keys() & {"type", "$ref", "anyOf", "enum", "const"}:
            _invalid_schema("Strict function schema must describe an argument type or value")
        for group in (properties.values(), definitions.values(), alternatives):
            pending.extend((child, depth + 1) for child in group)
        if has_items:
            pending.append((node["items"], depth + 1))
    return nodes


def _validate_strict_references(schema: dict, nodes: dict[int, dict], registry: Registry) -> None:
    resolver = registry.resolver_with_root(DRAFT202012.create_resource(schema))
    same_instance_edges = {}
    for identity, node in nodes.items():
        targets = [id(alternative) for alternative in node.get("anyOf", ())]
        if ref := node.get("$ref"):
            if ref != "#" and not ref.startswith("#/"):
                _invalid_schema("Strict function schema references must use local JSON pointers")
            try:
                target = resolver.lookup(ref).contents
            except Unresolvable:
                _invalid_schema("Strict function schema reference does not resolve")
            if id(target) not in nodes:
                _invalid_schema("Strict function schema reference must point to a schema")
            targets.append(id(target))
        elif "$ref" in node:
            _invalid_schema("Strict function schema references must use local JSON pointers")
        same_instance_edges[identity] = targets

    # Recursion through properties/items consumes part of the argument value.
    # A cycle through only references and unions never makes such progress.
    visited = set()
    active = set()

    def check(identity):
        if identity in active:
            _invalid_schema("Strict function schema contains a reference cycle without a nested value")
        if identity not in visited:
            active.add(identity)
            for target in same_instance_edges[identity]:
                check(target)
            active.remove(identity)
            visited.add(identity)

    for identity in nodes:
        check(identity)


def _compile_strict_schema(parameters: Any) -> Validator:
    if parameters is None:
        parameters = {"type": "object", "additionalProperties": False}
    if not isinstance(parameters, dict) or parameters.get("type") != "object" or "anyOf" in parameters:
        _invalid_schema("Strict function parameters must define a root JSON Schema object")
    try:
        # Normalize schema numbers to the same exact representation as output.
        schema = load_exact_json(json.dumps(parameters, allow_nan=False))
        nodes = _strict_schema_nodes(schema)
        Draft202012Validator.check_schema(parameters)
        registry = Registry()  # An empty registry never retrieves remote resources.
        _validate_strict_references(schema, nodes, registry)
        return _StrictValidator(schema, registry=registry)
    except (SchemaError, RecursionError, TypeError, UnsupportedJsonNumber, ValueError):
        _invalid_schema("Invalid strict function JSON Schema")


def _is_valid_strict_argument(validator: Validator, decoded: dict) -> bool:
    previous_budget = _validation_budget.set(_MAX_STRICT_VALIDATION_STEPS)
    try:
        return validator.is_valid(decoded)
    except _StrictValidationLimit:
        return False
    finally:
        _validation_budget.reset(previous_budget)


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
    strict_schemas = {}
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
        parameters = function.get("parameters")
        if strict is True:
            strict_schemas[name] = _compile_strict_schema(parameters)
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
    return ToolPolicy(allowed_names, require_call, parallel_tool_calls is not False, strict_schemas)


def validate_tool_output(
    tool_calls: list[dict[str, Any]],
    policy: ToolPolicy,
    *,
    finish_reason: str | None = None,
) -> None:
    """Reject a successful model result that violates the requested policy.

    Length exhaustion can still return partial best-effort arguments. A strict
    call must have a complete, schema-valid argument object in every result.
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
        validator = policy.strict_schemas.get(name)
        if not incomplete or validator is not None:
            try:
                decoded = load_exact_json(arguments)
                if validator is not None and not _is_valid_strict_argument(validator, decoded):
                    _invalid_output()
            except (ValueError, UnsupportedJsonNumber, RecursionError):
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
    """Withhold calls in strict requests until the complete arguments validate."""
    return _ValidatedToolEvents(events, policy)


async def _validated_tool_events(events, policy, close_source):
    calls: dict[int, _StreamCall] = {}
    call_ids: set[str] = set()
    terminal = None
    buffer_calls = not policy.allowed_names.isdisjoint(policy.strict_schemas)
    try:
        async for event in events:
            if terminal is not None or not isinstance(event.delta, dict):
                _invalid_output()
            deltas = event.delta.get("tool_calls")
            if deltas is not None:
                _observe_tool_deltas(calls, call_ids, deltas, policy)
                if buffer_calls:
                    event = replace(event, delta={key: value for key, value in event.delta.items() if key != "tool_calls"})
            if event.finish_reason is not None:
                terminal = event
            elif not buffer_calls or deltas is None or event.delta:
                yield event
        if terminal is None:
            _invalid_output()
        completed = [call.completed() for call in calls.values()]
        if buffer_calls and completed:
            await run_cpu(validate_tool_output, completed, policy, finish_reason=terminal.finish_reason)
        else:
            validate_tool_output(completed, policy, finish_reason=terminal.finish_reason)
        if buffer_calls and calls:
            indices = range(len(calls))
            if not all(index in calls for index in indices):
                _invalid_output()
            complete_deltas = [{"index": index, **calls[index].completed()} for index in indices]
            yield replace(terminal, delta={"tool_calls": complete_deltas}, finish_reason=None, usage=None)
        yield terminal
    finally:
        await close_source()
