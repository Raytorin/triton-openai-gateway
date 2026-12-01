# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

"""Request policy and decoded model calls must agree across API adapters."""
import copy
import json

from fastapi import HTTPException
import pytest

from gateway.tool_parsers import extract_tool_calls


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
    # Best-effort functions may have schema-invalid arguments. Strict=true
    # is rejected before generation rather than pretending validation forces it.
    call = {"id": "call_a", "type": "function", "function": {"name": "weather", "arguments": '{"city":7,"extra":true}'}}
    check([call], policy())


def test_strict_true_is_rejected_before_backend_execution():
    tools = copy.deepcopy(TOOLS)
    tools[0]["function"]["strict"] = True
    with pytest.raises(HTTPException) as caught:
        policy(tools)
    assert caught.value.status_code == 400
    assert "strict" in str(caught.value.detail).lower()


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


def test_duplicate_function_call_ids_are_rejected():
    calls, _ = extract_tool_calls('[{"name":"weather","arguments":{}},{"name":"weather","arguments":{}}]', TOOLS)
    calls[1]["id"] = calls[0]["id"]
    with pytest.raises(HTTPException) as caught:
        check(calls, policy())
    assert caught.value.status_code == 502
