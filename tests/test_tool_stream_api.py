# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

"""Exercise tool SSE delivery through the real HTTP and generation entry points."""

import asyncio
import json
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from tritonclient.utils import InferenceServerException

import gateway.app as gateway_app
from gateway import triton_client
from gateway.admission import AdmissionLease
from test_reasoning import FakeTokenizer


CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"
FUNCTION = {
    "name": "lookup",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
    },
}


def decode_events(body):
    return [json.loads(line[6:]) for line in body.decode().splitlines()
            if line.startswith("data: {")]


class BackendResult:
    def __init__(self, text, *, finished=False, reason=None, count=1):
        metadata = {
            "version": 1,
            "finished": finished,
            "prompt_tokens": 42,
            "outputs": [{
                "index": 0, "finish_reason": reason, "stop_reason": None,
                "completion_tokens": count, "first_token_id": 7, "last_token_id": 8,
            }],
        }
        self.data = {
            "text_output": np.asarray([text.encode()], dtype=object),
            "generation_metadata": np.asarray([json.dumps(metadata).encode()], dtype=object),
        }

    def as_numpy(self, name):
        return self.data.get(name)


class BackendStream:
    """Mirror Triton's unary/decoupled choice and retain terminal delivery timing."""

    def __init__(self, request_iterator, chunks, reason, fail):
        self.request_iterator = request_iterator
        self.chunks = chunks
        self.reason = reason
        self.fail = fail
        self.requested_stream = None
        self.terminal_read = False
        self.cancelled = False
        self.iterator = self.results()

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await anext(self.iterator)

    def cancel(self):
        self.cancelled = True

    async def results(self):
        request = await anext(self.request_iterator)
        flag = next(value for value in request["inputs"] if value.name() == "stream")
        self.requested_stream = bool(np.frombuffer(flag._get_content(), dtype=np.bool_)[0])
        if self.requested_stream:
            for index, chunk in enumerate(self.chunks):
                yield BackendResult(chunk, count=index + 1), None
        if self.fail:
            raise InferenceServerException("synthetic backend-only diagnostic")
        self.terminal_read = True
        text = "" if self.requested_stream else "".join(self.chunks)
        yield BackendResult(text, finished=True, reason=self.reason,
                            count=len(self.chunks) + 1), None


class BackendClient:
    def __init__(self, chunks, *, reason="stop", fail=False):
        self.chunks = chunks
        self.reason = reason
        self.fail = fail
        self.stream = None

    async def get_model_metadata(self, *_args, **_kwargs):
        return {"inputs": [{"name": "return_generation_metadata"}],
                "outputs": [{"name": "generation_metadata"}]}

    def stream_infer(self, request_iterator, **_kwargs):
        self.stream = BackendStream(request_iterator, self.chunks, self.reason, self.fail)
        return self.stream


def prepare_model(monkeypatch, tmp_path, backend):
    (tmp_path / "model.json").write_text('{"max_model_len":4096}')
    monkeypatch.setattr(gateway_app.registry, "resolve", lambda _model: tmp_path)
    monkeypatch.setattr(gateway_app.registry, "validate_route", lambda *_args: None)
    monkeypatch.setattr(gateway_app.registry, "get_backend", lambda _model: "vllm")
    monkeypatch.setattr(gateway_app.registry, "get_tool_parser", lambda _model: None)
    monkeypatch.setattr(gateway_app.registry, "get_tokenizer_async",
                        AsyncMock(return_value=(FakeTokenizer(), tmp_path)))
    monkeypatch.setattr(gateway_app.admission, "acquire",
                        AsyncMock(side_effect=lambda *_args: AdmissionLease([])))
    monkeypatch.setattr(triton_client, "get_grpc_client", AsyncMock(return_value=backend))


def request_body(route):
    body = {"model": "tool-stream-fixture", "stream": True, "tool_choice": "auto"}
    if route == CHAT:
        body.update(messages=[{"role": "user", "content": "Describe the result."}],
                    tools=[{"type": "function", "function": FUNCTION}],
                    max_completion_tokens=512, stream_options={"include_usage": True})
    else:
        body.update(input="Describe the result.",
                    tools=[{"type": "function", **FUNCTION}], max_output_tokens=512)
    return body


async def request_asgi(route, body, backend):
    """Capture sends directly, since HTTPX ASGITransport buffers its response."""
    request_delivered = False
    never_disconnect = asyncio.Event()
    messages = []
    early_events = []
    received_body = bytearray()

    async def receive():
        nonlocal request_delivered
        if not request_delivered:
            request_delivered = True
            return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
        await never_disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)
        if message["type"] == "http.response.body":
            received_body.extend(message.get("body", b""))
            if backend.stream is not None and not backend.stream.terminal_read:
                early_events[:] = decode_events(received_body)

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1", "method": "POST", "scheme": "http", "path": route,
        "raw_path": route.encode(), "query_string": b"", "root_path": "",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 80),
    }
    await asyncio.wait_for(gateway_app.app(scope, receive, send), timeout=10)
    start = next(message for message in messages if message["type"] == "http.response.start")
    return start["status"], decode_events(received_body), early_events


@pytest.mark.parametrize("route", [CHAT, RESPONSES])
def test_unused_tools_deliver_text_before_backend_completion(monkeypatch, tmp_path, route):
    chunks = ["The first part of the answer contains enough text to arrive independently. ",
              "The second part must also arrive while the backend is still generating."]
    backend = BackendClient(chunks)
    prepare_model(monkeypatch, tmp_path, backend)
    status, events, early = asyncio.run(request_asgi(route, request_body(route), backend))
    assert status == 200
    assert backend.stream.requested_stream is True
    if route == CHAT:
        deltas = [event["choices"][0]["delta"].get("content", "")
                  for event in events if event.get("choices")]
        assert len([text for text in deltas if text]) >= 2
        assert "".join(deltas) == "".join(chunks)
        assert any(event.get("choices", [{}])[0].get("delta", {}).get("content") for event in early)
        assert events[-1]["choices"] == []
        assert events[-1]["usage"]["completion_tokens"] == 3
    else:
        deltas = [event["delta"] for event in events if event["type"] == "response.output_text.delta"]
        assert len(deltas) >= 2
        assert "".join(deltas) == "".join(chunks)
        assert any(event["type"] == "response.output_text.delta" for event in early)
        assert events[-1]["type"] == "response.completed"
        assert events[-1]["response"]["usage"]["output_tokens"] == 3


@pytest.mark.parametrize("route", [CHAT, RESPONSES])
@pytest.mark.parametrize("format", ["json", "xml"])
def test_function_arguments_are_delivered_incrementally(monkeypatch, tmp_path, route, format):
    if format == "json":
        chunks = ['<tool_call>{"name":"lookup","arguments":{',
                  '"city":"London",', '"days":3}}</tool_call>']
    else:
        chunks = ['<tool_call><function=lookup>',
                  '<parameter=city>London</parameter>',
                  '<parameter=days>3</parameter></function></tool_call>']
    backend = BackendClient(chunks)
    prepare_model(monkeypatch, tmp_path, backend)
    status, events, early = asyncio.run(request_asgi(route, request_body(route), backend))
    assert status == 200
    assert backend.stream.requested_stream is True
    if route == CHAT:
        calls = [call for event in events for choice in event.get("choices", [])
                 for call in choice["delta"].get("tool_calls", [])]
        assert calls[0]["id"].startswith("call_")
        assert calls[0]["function"]["name"] == "lookup"
        assert {call["index"] for call in calls} == {0}
        arguments = [call["function"].get("arguments", "") for call in calls]
        assert len([text for text in arguments if text]) >= 2
        assert json.loads("".join(arguments)) == {"city": "London", "days": 3}
        assert any(choice["delta"].get("tool_calls") for event in early
                   for choice in event.get("choices", []))
        assert events[-2]["choices"][0]["finish_reason"] == "tool_calls"
    else:
        arguments = [event["delta"] for event in events
                     if event["type"] == "response.function_call_arguments.delta"]
        assert len(arguments) >= 2
        assert json.loads("".join(arguments)) == {"city": "London", "days": 3}
        assert any(event["type"] == "response.function_call_arguments.delta" for event in early)
        assert events[-1]["type"] == "response.completed"
        call = events[-1]["response"]["output"][0]
        assert call["type"] == "function_call"
        assert call["name"] == "lookup"
        assert json.loads(call["arguments"]) == {"city": "London", "days": 3}


@pytest.mark.parametrize("route", [CHAT, RESPONSES])
def test_truncated_function_stream_keeps_partial_arguments(monkeypatch, tmp_path, route):
    backend = BackendClient(['<tool_call>{"name":"lookup","arguments":', '{"city":"Lon'], reason="length")
    prepare_model(monkeypatch, tmp_path, backend)
    status, events, early = asyncio.run(request_asgi(route, request_body(route), backend))
    assert status == 200
    if route == CHAT:
        calls = [call for event in events for choice in event.get("choices", [])
                 for call in choice["delta"].get("tool_calls", [])]
        assert calls
        assert "".join(call["function"].get("arguments", "") for call in calls) == '{"city":"Lon'
        assert events[-2]["choices"][0]["finish_reason"] == "length"
    else:
        assert events[-1]["type"] == "response.incomplete"
        output = events[-1]["response"]["output"][0]
        assert output["type"] == "function_call"
        assert output["arguments"] == '{"city":"Lon'
        assert output["status"] == "incomplete"


@pytest.mark.parametrize("route", [CHAT, RESPONSES])
def test_backend_failure_preserves_partial_text_without_success(monkeypatch, tmp_path, route):
    text = "A partial answer long enough to be delivered before the backend fails unexpectedly."
    backend = BackendClient([text], fail=True)
    prepare_model(monkeypatch, tmp_path, backend)
    status, events, early = asyncio.run(request_asgi(route, request_body(route), backend))
    assert status == 200
    assert "synthetic backend-only diagnostic" not in json.dumps(events)
    if route == CHAT:
        assert any(choice["delta"].get("content") for event in early
                   for choice in event.get("choices", []))
        assert events[-1]["error"]["type"] == "server_error"
        assert not any(choice["finish_reason"] for event in events for choice in event.get("choices", []))
        assert not any(event.get("usage") for event in events)
    else:
        assert any(event["type"] == "response.output_text.delta" for event in early)
        assert events[-1]["type"] == "response.failed"
        assert events[-1]["response"]["usage"] is None
        assert events[-1]["response"]["output"][0]["status"] == "incomplete"


@pytest.mark.parametrize("route", [CHAT, RESPONSES])
@pytest.mark.parametrize("with_tools", [False, True])
def test_text_after_engine_terminal_is_rejected(monkeypatch, tmp_path, route, with_tools):
    async def results(self):
        await anext(self.request_iterator)
        self.requested_stream = True
        yield BackendResult("The initial answer is long enough to reach the client before completion. " * 8,
                            finished=True, reason="stop", count=2), None
        trailing = BackendResult("Unexpected trailing text")
        trailing.data.pop("generation_metadata")
        yield trailing, None
        self.terminal_read = True

    monkeypatch.setattr(BackendStream, "results", results)
    backend = BackendClient([])
    prepare_model(monkeypatch, tmp_path, backend)
    body = request_body(route)
    if not with_tools:
        body.pop("tools")
    status, events, _ = asyncio.run(request_asgi(route, body, backend))
    assert status == 200
    assert "Unexpected trailing text" not in json.dumps(events)
    if route == CHAT:
        assert events[-1]["error"]["type"] == "server_error"
    else:
        assert events[-1]["type"] == "response.failed"


@pytest.mark.parametrize("route", [CHAT, RESPONSES])
def test_split_reasoning_tags_are_removed_before_tool_deltas(monkeypatch, tmp_path, route):
    backend = BackendClient(['<thi', 'nk>Hidden reasoning.</thi',
                             'nk><tool_call>{"name":"lookup","arguments":{"city":"London"}}</tool_call>'])
    prepare_model(monkeypatch, tmp_path, backend)
    (tmp_path / "gateway.json").write_text('{"reasoning":{"mode":"disabled","parser":"think_tags"}}')
    status, events, early = asyncio.run(request_asgi(route, request_body(route), backend))
    assert status == 200
    assert "Hidden reasoning" not in json.dumps(events)
    if route == CHAT:
        assert events[-2]["choices"][0]["finish_reason"] == "tool_calls"
        calls = [call for event in events for choice in event.get("choices", [])
                 for call in choice["delta"].get("tool_calls", [])]
        assert calls[0]["function"]["name"] == "lookup"
    else:
        assert events[-1]["type"] == "response.completed"
        assert events[-1]["response"]["output"][0]["name"] == "lookup"


@pytest.mark.parametrize("route", [CHAT, RESPONSES])
@pytest.mark.parametrize("wrapped", [False, True])
def test_reasoning_parser_preserves_literal_tags_inside_tool_arguments(monkeypatch, tmp_path, route, wrapped):
    call = '{"name":"lookup","arguments":{"city":"<think>keep</think>"}}'
    if wrapped:
        call = "<tool_call>" + call + "</tool_call>"
    backend = BackendClient([call[:30], call[30:]])
    prepare_model(monkeypatch, tmp_path, backend)
    (tmp_path / "gateway.json").write_text('{"reasoning":{"mode":"disabled","parser":"think_tags"}}')
    status, events, early = asyncio.run(request_asgi(route, request_body(route), backend))
    assert status == 200
    if route == CHAT:
        assert events[-2]["choices"][0]["finish_reason"] == "tool_calls"
        calls = [call for event in events for choice in event.get("choices", [])
                 for call in choice["delta"].get("tool_calls", [])]
        arguments = "".join(call["function"].get("arguments", "") for call in calls)
    else:
        assert events[-1]["type"] == "response.completed"
        arguments = events[-1]["response"]["output"][0]["arguments"]
    assert json.loads(arguments) == {"city": "<think>keep</think>"}


@pytest.mark.parametrize("route", [CHAT, RESPONSES])
@pytest.mark.parametrize("raw,expected", [
    ('<tool_call>{"name":"lookup","arguments":{"city":"<think>keep</think>"}}</tool_call>',
     "<think>keep</think>"),
    ("<tool_call><function=lookup><parameter=city>first\nassistant\nlast</parameter>"
     "</function></tool_call>", "first\nassistant\nlast"),
    ('Visible answer.<|im_start|>user\nAnother turn <tool_call>{"name":"lookup","arguments":{}}</tool_call>', None),
])
def test_complete_tool_arguments_preserve_literal_markers(monkeypatch, tmp_path, route, raw, expected):
    prepare_model(monkeypatch, tmp_path, BackendClient([raw]))
    (tmp_path / "gateway.json").write_text('{"reasoning":{"mode":"disabled","parser":"think_tags"}}')
    body = request_body(route)
    body["stream"] = False
    body.pop("stream_options", None)
    response = TestClient(gateway_app.app).post(route, json=body)
    assert response.status_code == 200, response.text
    if route == CHAT:
        calls = [call["function"] for call in response.json()["choices"][0]["message"].get("tool_calls", [])]
    else:
        calls = [item for item in response.json()["output"] if item["type"] == "function_call"]
    if expected is None:
        assert not calls
    else:
        assert len(calls) == 1
        assert json.loads(calls[0]["arguments"]) == {"city": expected}


@pytest.mark.parametrize("route", [CHAT, RESPONSES])
def test_tool_after_sanitizer_stop_is_not_reported_as_a_function_call(monkeypatch, tmp_path, route):
    backend = BackendClient(['Visible answer.<|im_start|>user\nNext turn'
                             '<tool_call>{"name":"lookup","arguments":{}}</tool_call>'])
    prepare_model(monkeypatch, tmp_path, backend)
    status, events, early = asyncio.run(request_asgi(route, request_body(route), backend))
    assert status == 200
    if route == CHAT:
        assert not any(choice["delta"].get("tool_calls") for event in events
                       for choice in event.get("choices", []))
        assert events[-2]["choices"][0]["finish_reason"] == "stop"
    else:
        assert events[-1]["type"] == "response.completed"
        assert [item["type"] for item in events[-1]["response"]["output"]] == ["message"]


@pytest.mark.parametrize("route", [CHAT, RESPONSES])
def test_bare_tool_after_reasoning_preserves_argument_tags(monkeypatch, tmp_path, route):
    backend = BackendClient(['<think>Choose the lookup tool.</think>',
                             '{"name":"lookup","arguments":{"city":"<think>keep</think>"}}'])
    prepare_model(monkeypatch, tmp_path, backend)
    (tmp_path / "gateway.json").write_text('{"reasoning":{"mode":"separate","parser":"think_tags"}}')
    status, events, early = asyncio.run(request_asgi(route, request_body(route), backend))
    assert status == 200
    if route == CHAT:
        assert events[-2]["choices"][0]["finish_reason"] == "tool_calls"
        calls = [call for event in events for choice in event.get("choices", [])
                 for call in choice["delta"].get("tool_calls", [])]
        arguments = "".join(call["function"].get("arguments", "") for call in calls)
        reasoning = "".join(choice["delta"].get("reasoning_content", "") for event in events
                            for choice in event.get("choices", []))
        assert reasoning == "Choose the lookup tool."
    else:
        assert events[-1]["type"] == "response.completed"
        arguments = events[-1]["response"]["output"][0]["arguments"]
    assert json.loads(arguments) == {"city": "<think>keep</think>"}
