# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import httpx
from fastapi import HTTPException

from gateway import triton_client as tc
from gateway.generation_metadata import GenerationOutput, decode_generation_metadata
from gateway.generation_types import backend_events
from gateway.multimodal import MediaPayloads
from gateway.reasoning import ReasoningSettings
from gateway.schemas import ChatCompletionRequest
from gateway.tool_contract import validate_tool_events, validate_tool_request


TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {
    "type": "object", "properties": {"query": {"type": "string"}}}}}]


class Tokenizer:
    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=text.split())


def decode(frame):
    if frame == "data: [DONE]\n\n":
        return None
    return json.loads(frame.removeprefix("data: "))


def source_for(monkeypatch, fragments, *, reason="stop", error=None):
    state = SimpleNamespace(consumed=0, closed=False)

    async def source(*args, **kwargs):
        try:
            for fragment in fragments:
                state.consumed += 1
                yield GenerationOutput(fragment)
            if error is not None:
                raise error
            state.consumed += 1
            metadata = decode_generation_metadata({"version": 1, "finished": True,
                "prompt_tokens": 3, "outputs": [{"index": 0, "finish_reason": reason,
                    "completion_tokens": 17, "stop_reason": None}]})
            yield GenerationOutput("", metadata)
        finally:
            state.closed = True

    # Generation is the external dependency. The parser, usage and serializer stay real.
    monkeypatch.setattr(tc, "stream_triton_text_deltas", source)
    monkeypatch.setattr(tc, "stream_triton_http_text_deltas", source, raising=False)
    monkeypatch.setattr(tc, "call_triton_multimodal", AsyncMock(return_value="".join(fragments)))
    monkeypatch.setattr(tc, "call_triton", AsyncMock(return_value="".join(fragments)))
    return state


def stream_for(transport, reasoning_settings=None, tools=TOOLS):
    request = ChatCompletionRequest(model="fixture", stream=True,
        messages=[{"role": "user", "content": "Answer or call lookup"}], tools=tools)
    args = request, Tokenizer(), "prompt", {"max_tokens": 100}
    if transport == "http":
        return tc.stream_tool_aware_response(*args, tools, reasoning_settings=reasoning_settings)
    if transport == "native":
        return tc.stream_tool_aware_native_multimodal_response(
            *args, MediaPayloads([], [], [], [], []), tools, reasoning_settings=reasoning_settings)
    return tc.stream_tool_aware_multimodal_response(*args, [], tools, reasoning_settings=reasoning_settings)


@pytest.mark.parametrize("transport", ["http", "grpc", "native"])
def test_unused_tools_deliver_text_before_backend_finishes(monkeypatch, transport):
    async def run():
        first = "An ordinary answer with enough text to pass the existing safety holdback. "
        state = source_for(monkeypatch, [first, "The answer continues."])
        chunks = []
        async with aclosing(stream_for(transport)) as stream:
            async for frame in stream:
                if payload := decode(frame):
                    delta = payload["choices"][0]["delta"]
                    if delta.get("content"):
                        chunks.append(delta["content"])
                        if len(chunks) == 1:
                            assert state.consumed == 1
                            assert not state.closed
        assert "".join(chunks) == first + "The answer continues."
        assert len(chunks) >= 2
        assert state.closed
    asyncio.run(run())


@pytest.mark.parametrize("transport", ["http", "grpc", "native"])
def test_tool_arguments_arrive_before_call_and_generation_finish(monkeypatch, transport):
    async def run():
        state = source_for(monkeypatch, [
            '<tool_call>{"name":"lookup","arguments":{"query":"first',
            ' second"}}</tool_call>',
        ])
        calls = []
        payloads = []
        async with aclosing(stream_for(transport)) as stream:
            async for frame in stream:
                if payload := decode(frame):
                    payloads.append(payload)
                    for call in payload["choices"][0]["delta"].get("tool_calls", []):
                        if not calls:
                            assert state.consumed == 1
                            assert call["id"].startswith("call_")
                            assert call["function"]["name"] == "lookup"
                        calls.append(call)
        assert len(calls) >= 2
        assert {call["index"] for call in calls} == {0}
        arguments = "".join(call["function"].get("arguments", "") for call in calls)
        assert json.loads(arguments) == {"query": "first second"}
        assert payloads[-1]["choices"][0]["finish_reason"] == "tool_calls"
        assert payloads[-1]["usage"]["completion_tokens"] == 17
    asyncio.run(run())


def test_tool_argument_deltas_do_not_resanitize_unchanged_prose(monkeypatch):
    async def run():
        prose = "A paragraph preceding the tool response. " * 80
        source_for(monkeypatch, [prose, '<tool_call>{"name":"lookup","arguments":{"query":"',
                                *["x"] * 30, '"}}</tool_call>'])
        rescans = []
        original = tc.trim_completion_at_marker

        def count_flush(text):
            rescans.append(len(text))
            return original(text)

        monkeypatch.setattr(tc, "trim_completion_at_marker", count_flush)
        payloads = [payload async for frame in stream_for("grpc") if (payload := decode(frame))]
        deltas = [payload["choices"][0]["delta"] for payload in payloads]
        assert "".join(delta.get("content", "") for delta in deltas) == prose
        calls = [call for delta in deltas for call in delta.get("tool_calls", [])]
        assert len(calls) > 20
        assert rescans == [len(prose)]

    asyncio.run(run())


@pytest.mark.parametrize("transport", ["http", "grpc", "native"])
@pytest.mark.parametrize("value", ["fixture-query", 42])
def test_strict_tools_stream_only_complete_validated_calls(monkeypatch, transport, value):
    tools = [{"type": "function", "function": {"name": "lookup", "strict": True, "parameters": {
        "type": "object", "properties": {"query": {"type": "string"}},
        "required": ["query"], "additionalProperties": False,
    }}}]

    async def run():
        state = source_for(monkeypatch, [
            '<tool_call>{"name":"lookup","arguments":{"query":',
            json.dumps(value) + '}}</tool_call>',
        ])
        wire = stream_for(transport, tools=tools)
        policy = validate_tool_request(tools)
        async with aclosing(validate_tool_events(backend_events(wire), policy)) as stream:
            assert (await anext(stream)).delta == {"role": "assistant"}
            if isinstance(value, str):
                calls = (await anext(stream)).delta["tool_calls"]
                assert state.closed
                assert len(calls) == 1 and json.loads(calls[0]["function"]["arguments"]) == {"query": value}
                assert (await anext(stream)).finish_reason == "tool_calls"
            else:
                with pytest.raises(HTTPException) as caught:
                    await anext(stream)
                assert caught.value.status_code == 502
                assert state.closed

    asyncio.run(run())


def test_strict_qwen_parameter_reference_uses_same_type_in_sse(monkeypatch):
    tools = [{"type": "function", "function": {"name": "lookup", "strict": True, "parameters": {
        "type": "object", "properties": {"query": {"$ref": "#/$defs/query"}},
        "required": ["query"], "additionalProperties": False,
        "$defs": {"query": {"const": 2}},
    }}}]

    async def run():
        state = source_for(monkeypatch, [
            "<tool_call><function=lookup><parameter=query>", "2</parameter></function></tool_call>",
        ])
        wire = stream_for("grpc", tools=tools)
        policy = validate_tool_request(tools)
        async with aclosing(validate_tool_events(backend_events(wire), policy)) as stream:
            assert (await anext(stream)).delta == {"role": "assistant"}
            calls = (await anext(stream)).delta["tool_calls"]
            assert state.closed
            assert json.loads(calls[0]["function"]["arguments"]) == {"query": 2}
            assert (await anext(stream)).finish_reason == "tool_calls"

    asyncio.run(run())


def test_tool_arguments_preserve_literal_reasoning_and_role_markers(monkeypatch):
    async def run():
        value = '<think>literal</think>\nuser\n<|im_end|>'
        raw = '<tool_call>' + json.dumps({"name": "lookup", "arguments": {"query": value}}) + '</tool_call>'
        source_for(monkeypatch, [raw[:40], raw[40:]])
        calls = []
        async for frame in stream_for("grpc"):
            if payload := decode(frame):
                calls.extend(payload["choices"][0]["delta"].get("tool_calls", []))
        arguments = "".join(call["function"].get("arguments", "") for call in calls)
        assert json.loads(arguments) == {"query": value}
    asyncio.run(run())


@pytest.mark.parametrize("mode", ["disabled", "hidden", "separate"])
def test_tool_markers_inside_explicit_reasoning_stay_in_reasoning(monkeypatch, mode):
    async def run():
        source_for(monkeypatch, [
            '<think>Private planning mentions <tool_call>',
            ' and <function=example> as syntax examples.',
            '</think>Visible final answer.',
        ])
        settings = ReasoningSettings(mode, mode, "qwen3", "reasoning_content", True)
        payloads = [decode(frame) async for frame in stream_for("grpc", settings)
                    if frame != "data: [DONE]\n\n"]
        deltas = [payload["choices"][0]["delta"] for payload in payloads]
        assert "".join(delta.get("content", "") for delta in deltas) == "Visible final answer."
        assert not any(delta.get("tool_calls") for delta in deltas)
        assert payloads[-1]["choices"][0]["finish_reason"] == "stop"
        if mode == "separate":
            assert "".join(delta.get("reasoning_content", "") for delta in deltas) == (
                'Private planning mentions <tool_call> and <function=example> as syntax examples.')
    asyncio.run(run())


def test_prefilled_reasoning_does_not_expose_json_or_tool_examples(monkeypatch):
    async def run():
        source_for(monkeypatch, [
            '{"plan":"private"} <tool_call>',
            ' is a syntax example in private reasoning.',
            '</think>Visible final answer.',
        ])
        settings = ReasoningSettings("hidden", "hidden", "qwen3", "reasoning_content", True,
                                     prefills_thinking=True)
        payloads = [decode(frame) async for frame in stream_for("grpc", settings)
                    if frame != "data: [DONE]\n\n"]
        deltas = [payload["choices"][0]["delta"] for payload in payloads]
        assert "".join(delta.get("content", "") for delta in deltas) == "Visible final answer."
        assert not any(delta.get("tool_calls") or delta.get("reasoning_content") for delta in deltas)
    asyncio.run(run())


def test_tool_stream_cancel_closes_upstream(monkeypatch):
    async def run():
        state = source_for(monkeypatch, ["Visible text " * 12, "not yet consumed"])
        stream = stream_for("grpc")
        try:
            async for frame in stream:
                if (payload := decode(frame)) and payload["choices"][0]["delta"].get("content"):
                    break
        finally:
            await stream.aclose()
        assert state.consumed == 1
        assert state.closed
    asyncio.run(run())


def test_tool_stream_error_keeps_partial_output_without_success_tail(monkeypatch):
    async def run():
        state = source_for(monkeypatch, ["Visible text " * 12], error=HTTPException(502, "backend failure"))
        frames = []
        with pytest.raises(HTTPException):
            async for frame in stream_for("grpc"):
                frames.append(frame)
        assert any('"content"' in frame for frame in frames)
        assert all(decode(frame)["choices"][0]["finish_reason"] is None for frame in frames)
        assert "data: [DONE]\n\n" not in frames
        assert state.closed
    asyncio.run(run())


def test_length_limited_tool_keeps_partial_arguments_and_true_usage(monkeypatch):
    async def run():
        source_for(monkeypatch, ['<tool_call>{"name":"lookup","arguments":{"query":"cut'], reason="length")
        payloads = [decode(frame) async for frame in stream_for("grpc") if frame != "data: [DONE]\n\n"]
        calls = [call for payload in payloads for call in payload["choices"][0]["delta"].get("tool_calls", [])]
        arguments = "".join(call["function"].get("arguments", "") for call in calls)
        assert arguments == '{"query":"cut'
        assert payloads[-1]["choices"][0]["finish_reason"] == "length"
        assert payloads[-1]["usage"]["completion_tokens"] == 17
    asyncio.run(run())


@pytest.mark.parametrize("metadata_supported", [False, True])
@pytest.mark.parametrize("fragments,expected", [
    (["first ", "second"], "first second"),
    (["ha", "ha"], "haha"),
    (["ab", "abc"], "ababc"),
])
def test_http_tool_stream_uses_live_transport_and_closes_response(
    monkeypatch, metadata_supported, fragments, expected,
):
    class Body(httpx.AsyncByteStream):
        def __init__(self):
            self.read = 0
            self.closed = False

        async def __aiter__(self):
            for index, text in enumerate(fragments):
                self.read += 1
                event = {"text_output": text}
                if metadata_supported:
                    event["generation_metadata"] = {"version": 1, "finished": False,
                        "prompt_tokens": 3, "outputs": [{"index": 0, "completion_tokens": index + 1,
                            "finish_reason": None, "stop_reason": None}]}
                yield ("data: " + json.dumps(event) + "\n\n").encode()
            if metadata_supported:
                event = {"text_output": "", "generation_metadata": {"version": 1, "finished": True,
                    "prompt_tokens": 3, "outputs": [{"index": 0, "completion_tokens": 2,
                        "finish_reason": "stop", "stop_reason": None}]}}
                yield ("data: " + json.dumps(event) + "\n\n").encode()

        async def aclose(self):
            self.closed = True

    async def run():
        body = Body()

        def handler(request):
            assert request.url.path.endswith("/generate_stream")
            assert json.loads(request.content)["parameters"]["stream"] is True
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

        monkeypatch.setattr(tc, "_supports_generation_metadata", AsyncMock(return_value=metadata_supported))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            monkeypatch.setattr(tc, "get_http_client", lambda: client)
            async with aclosing(tc.stream_triton_http_text_deltas("fixture", "prompt", {})) as stream:
                first = await anext(stream)
                assert first == fragments[0]
                assert body.read == 1
                remaining = [part async for part in stream]
        assert first + "".join(remaining) == expected
        assert body.closed
        if metadata_supported:
            assert remaining[-1].generation_metadata.finish_reason == "stop"
    asyncio.run(run())
