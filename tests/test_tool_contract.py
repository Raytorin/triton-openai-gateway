# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

"""Request policy and decoded model calls must agree across API adapters."""
import copy
import asyncio
import json

from fastapi import HTTPException
import pytest

from gateway.tool_parsers import extract_tool_calls
from gateway.generation_types import GenerationEvent


TOOLS = [{"type": "function", "function": {
    "name": "weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}}, "required": ["city"],
        "additionalProperties": False}}}]


def policy(tools=TOOLS, choice=None, parallel=None):
    from gateway.tool_contract import validate_tool_request
    return validate_tool_request(tools, choice, parallel)


def check(calls, request_policy, *, finish="stop"):
    from gateway.tool_contract import validate_tool_output
    validate_tool_output(calls, request_policy, finish_reason=finish)


@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "weather"}}])
def test_required_choice_rejects_a_successful_plain_answer(choice):
    with pytest.raises(HTTPException) as caught:
        check([], policy(choice=choice))
    assert caught.value.status_code == 502


def test_named_choice_rejects_an_undeclared_function_from_the_real_parser():
    calls, _ = extract_tool_calls('{"name":"other","arguments":{}}', TOOLS)
    with pytest.raises(HTTPException) as caught:
        check(calls, policy(choice={"type": "function", "function": {"name": "weather"}}))
    assert caught.value.status_code == 502
    assert "other" not in str(caught.value.detail)


def test_auto_choice_rejects_unknown_function_without_exposing_its_arguments():
    calls, _ = extract_tool_calls('{"name":"undeclared","arguments":{"private":"secret"}}', TOOLS)
    with pytest.raises(HTTPException) as caught:
        check(calls, policy())
    assert caught.value.status_code == 502
    assert "secret" not in str(caught.value.detail)


def test_false_parallel_policy_rejects_multiple_calls():
    calls, _ = extract_tool_calls('[{"name":"weather","arguments":{"city":"Paris"}},{"name":"weather","arguments":{"city":"Rome"}}]', TOOLS)
    with pytest.raises(HTTPException) as caught:
        check(calls, policy(parallel=False))
    assert caught.value.status_code == 502


def test_default_parallel_policy_accepts_multiple_calls():
    calls, _ = extract_tool_calls('[{"name":"weather","arguments":{"city":"Paris"}},{"name":"weather","arguments":{"city":"Rome"}}]', TOOLS)
    check(calls, policy())


def test_named_choice_accepts_only_the_selected_declared_function():
    tools = [*TOOLS, {"type": "function", "function": {"name": "clock"}}]
    calls, _ = extract_tool_calls('{"name":"clock","arguments":{}}', tools)
    with pytest.raises(HTTPException) as caught:
        check(calls, policy(tools, {"type": "function", "function": {"name": "weather"}}))
    assert caught.value.status_code == 502


def test_none_choice_rejects_model_calls():
    calls, _ = extract_tool_calls('{"name":"weather","arguments":{}}', TOOLS)
    with pytest.raises(HTTPException) as caught:
        check(calls, policy(choice="none"))
    assert caught.value.status_code == 502


@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "weather"}}])
def test_budget_exhaustion_without_a_call_remains_incomplete(choice):
    check([], policy(choice=choice), finish="length")


def test_budget_exhaustion_preserves_partial_arguments_for_the_client():
    call = {"id": "call_a", "type": "function", "function": {"name": "weather", "arguments": '{"city":"Pa'}}
    check([call], policy(choice="required"), finish="length")


@pytest.mark.parametrize("arguments", ['{"city":', '[]', 'null', '"text"'])
def test_successful_call_requires_json_object_arguments(arguments):
    call = {"id": "call_a", "type": "function", "function": {"name": "weather", "arguments": arguments}}
    with pytest.raises(HTTPException) as caught:
        check([call], policy())
    assert caught.value.status_code == 502


def test_non_strict_arguments_are_not_claimed_to_be_schema_enforced():
    call = {"id": "call_a", "type": "function", "function": {"name": "weather", "arguments": '{"city":7,"extra":true}'}}
    check([call], policy())


def strict_tools(parameters=None):
    tools = copy.deepcopy(TOOLS)
    tools[0]["function"]["strict"] = True
    if parameters is not None:
        tools[0]["function"]["parameters"] = parameters
    return tools


def call(arguments, name="weather", *, index=None):
    result = {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": arguments}}
    if index is not None:
        result["index"] = index
    return result


def test_strict_true_accepts_matching_arguments():
    tools = strict_tools()
    check([call('{"city":"Paris"}')], policy(tools))
    assert tools == strict_tools()


def test_strict_true_without_parameters_accepts_only_empty_arguments():
    request_policy = policy([{"type": "function", "function": {"name": "clock", "strict": True}}])
    check([call("{}", "clock")], request_policy)
    with pytest.raises(HTTPException) as caught:
        check([call('{"extra":true}', "clock")], request_policy)
    assert caught.value.status_code == 502


@pytest.mark.parametrize("arguments", ['{"city":7}', '{"city":"Paris","extra":true}', '{}', '{"city":"private text'])
@pytest.mark.parametrize("finish", ["tool_calls", "length"])
def test_strict_true_rejects_mismatched_or_incomplete_arguments_without_exposing_values(arguments, finish):
    with pytest.raises(HTTPException) as caught:
        check([call(arguments)], policy(strict_tools()), finish=finish)
    assert caught.value.status_code == 502
    assert caught.value.error["code"] == "invalid_tool_output"
    assert "private text" not in caught.value.detail


@pytest.mark.parametrize("parameters", [
    {"type": "object"},
    {"type": "object", "additionalProperties": False, "properties": {"city": {"type": "string"}}},
    {"type": "object", "additionalProperties": False, "properties": {
        "city": {"type": "string", "pattern": ".*"}}, "required": ["city"]},
    {"type": "object", "additionalProperties": False, "properties": {
        "city": {"$ref": "https://example.com/schema"}}, "required": ["city"]},
    {"type": "object", "additionalProperties": False, "properties": {
        "city": {"$ref": "#/$defs/missing"}}, "required": ["city"]},
    {"type": "object", "additionalProperties": False, "properties": {
        "city": {"$ref": "#/$defs/city"}}, "required": ["city"],
        "$defs": {"city": {"anyOf": [{"$ref": "#/$defs/city"}, {"type": "string"}]}}},
])
def test_invalid_or_unsupported_strict_schema_is_rejected_before_inference(parameters):
    with pytest.raises(HTTPException) as caught:
        policy(strict_tools(parameters))
    assert caught.value.status_code == 400
    assert caught.value.error["param"] == "tools"
    assert caught.value.error["code"] == "invalid_tool_schema"
    assert "strict" in str(caught.value.detail).lower()


def test_strict_schema_preserves_exact_decimal_and_resolves_local_nested_schema():
    tools = strict_tools({
        "type": "object", "additionalProperties": False,
        "properties": {"city": {"$ref": "#/$defs/point"}}, "required": ["city"],
        "$defs": {"point": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "x": {"type": "number", "const": 0.1},
                "y": {"type": ["integer", "null"], "minimum": 2},
            },
            "required": ["x", "y"],
        }},
    })
    request_policy = policy(tools)
    check([call('{"city":{"x":0.100000,"y":2.0}}')], request_policy)
    with pytest.raises(HTTPException):
        check([call('{"city":{"x":0.1000000000000000000000001,"y":2.0}}')], request_policy)
    with pytest.raises(HTTPException):
        check([call('{"city":{"x":0.1,"y":2.1}}')], request_policy)


@pytest.mark.parametrize("parameter, value, expected", [
    ({"$ref": "#/$defs/quantity~1limit"}, "2", 2),
    ({"enum": [2, "two"]}, "2", 2),
    ({"enum": [2, "2"]}, "2", "2"),
    ({"const": True}, "true", True),
    ({"type": ["integer", "null"]}, "2.0", 2.0),
])
def test_qwen_strict_parameter_types_follow_local_schema(parameter, value, expected):
    tools = strict_tools({
        "type": "object", "additionalProperties": False,
        "properties": {"city": parameter}, "required": ["city"],
        "$defs": {"quantity/limit": {"type": "integer"}},
    })
    parsed, _ = extract_tool_calls(f"<function=weather><parameter=city>{value}</parameter></function>", tools)
    check(parsed, policy(tools), finish="tool_calls")
    argument = json.loads(parsed[0]["function"]["arguments"])["city"]
    assert type(argument) is type(expected)
    assert argument == expected


def test_strict_schema_allows_structural_recursion():
    tools = strict_tools({
        "type": "object", "additionalProperties": False,
        "properties": {"city": {"anyOf": [{"type": "null"}, {"$ref": "#"}]}}, "required": ["city"],
    })
    check([call('{"city":{"city":null}}')], policy(tools))


def test_strict_schema_fails_closed_when_validation_work_is_exhausted(monkeypatch):
    from gateway import tool_contract

    monkeypatch.setattr(tool_contract, "_MAX_STRICT_VALIDATION_STEPS", 2)
    with pytest.raises(HTTPException) as caught:
        check([call('{"city":"Paris"}')], policy(strict_tools()))
    assert caught.value.status_code == 502
    assert caught.value.error["code"] == "invalid_tool_output"


@pytest.mark.parametrize("strict", [False, None])
def test_explicit_best_effort_tools_are_accepted(strict):
    tools = copy.deepcopy(TOOLS)
    tools[0]["function"]["strict"] = strict
    request_policy = policy(tools)
    calls, _ = extract_tool_calls('{"name":"weather","arguments":{"city":"Paris"}}', tools)
    check(calls, request_policy)


@pytest.mark.parametrize("tools,choice,parallel", [
    (None, "required", None),
    (TOOLS, {"type": "function", "function": {"name": "unknown"}}, None),
    (TOOLS, {"type": "function", "function": "invalid"}, None),
    (TOOLS, "invalid", None),
    (TOOLS, [], None),
    (TOOLS, None, "false"),
    ([{"type": "web_search"}], None, None),
    ([{"type": "function", "function": {"name": ""}}], None, None),
    ([{"type": "function", "function": {"name": "bad name"}}], None, None),
    ([{"type": "function", "function": {"name": "x", "strict": "true"}}], None, None),
    ([{"type": "function", "function": {"name": "x", "parameters": []}}], None, None),
    ([{"type": "function", "function": {"name": "x", "parameters": {"type": "array"}}}], None, None),
    ([{"type": "function", "function": {"name": "x", "description": 1}}], None, None),
    ([*TOOLS, *TOOLS], None, None),
])
def test_invalid_tool_controls_are_client_errors(tools, choice, parallel):
    with pytest.raises(HTTPException) as caught:
        policy(tools, choice, parallel)
    assert caught.value.status_code == 400


def test_input_tool_definitions_are_not_modified():
    tools = copy.deepcopy(TOOLS)
    original = json.dumps(tools, sort_keys=True)
    policy(tools)
    assert json.dumps(tools, sort_keys=True) == original


def test_no_tools_auto_policy_allows_plain_text():
    check([], policy(None))


class EventSource:
    def __init__(self, events):
        self.events = iter(events)
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            event = next(self.events)
        except StopIteration:
            raise StopAsyncIteration
        if isinstance(event, Exception):
            raise event
        return event

    async def aclose(self):
        self.closed = True


def event(delta=None, finish_reason=None):
    return GenerationEvent("response-a", 1, "fixture-model", delta or {}, finish_reason)


def test_strict_stream_buffers_all_call_indices_and_keeps_text_live():
    from gateway.tool_contract import validate_tool_events

    tools = strict_tools() + [{"type": "function", "function": {"name": "clock"}}]

    async def consume():
        source = EventSource([
            event({"tool_calls": [call('{"city":', index=0)]}),
            event({"content": "Looking it up.", "tool_calls": [call("{}", "clock", index=1)]}),
            event({"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]}),
            event(finish_reason="tool_calls"),
        ])
        stream = validate_tool_events(source, policy(tools))
        events = [chunk async for chunk in stream]
        assert source.closed
        assert [chunk.delta for chunk in events] == [
            {"content": "Looking it up."},
            {"tool_calls": [call('{"city":"Paris"}', index=0), call("{}", "clock", index=1)]},
            {},
        ]
        assert events[-1].finish_reason == "tool_calls"

    asyncio.run(consume())


@pytest.mark.parametrize("finish_reason", ["tool_calls", "length"])
def test_strict_stream_never_emits_nonconforming_arguments(finish_reason):
    from gateway.tool_contract import validate_tool_events

    async def consume():
        source = EventSource([
            event({"role": "assistant"}),
            event({"tool_calls": [call('{"city":', index=0)]}),
            event({"tool_calls": [{"index": 0, "function": {"arguments": "42}"}}]}),
            event(finish_reason=finish_reason),
        ])
        stream = validate_tool_events(source, policy(strict_tools()))
        assert (await anext(stream)).delta == {"role": "assistant"}
        with pytest.raises(HTTPException) as caught:
            await anext(stream)
        assert caught.value.status_code == 502
        assert source.closed

    asyncio.run(consume())


def test_best_effort_stream_does_not_wait_until_completion_before_emitting_tool_calls():
    from gateway.tool_contract import validate_tool_events

    async def consume():
        first = event({"tool_calls": [call('{"city":', index=0)]})
        source = EventSource([first, event(finish_reason="length")])
        stream = validate_tool_events(source, policy())
        assert await anext(stream) is first
        assert not source.closed
        assert (await anext(stream)).finish_reason == "length"
        await stream.aclose()
        assert source.closed

    asyncio.run(consume())


def test_duplicate_function_call_ids_are_rejected():
    calls, _ = extract_tool_calls('[{"name":"weather","arguments":{}},{"name":"weather","arguments":{}}]', TOOLS)
    calls[1]["id"] = calls[0]["id"]
    with pytest.raises(HTTPException) as caught:
        check(calls, policy())
    assert caught.value.status_code == 502
