# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest

from gateway import generation, triton_client
from gateway.app import app
from gateway.generation_metadata import GenerationMetadata, GenerationOutput
from test_thinking_budget_http import Result, anyio_backend, endpoint, sse


async def generate_json(monkeypatch, *, route, stream, output, finish, stop=None, stop_reason=None,
                        engine="vllm", schema=None, tools=False):
    async def grpc_output(*args, **kwargs):
        # Stream multiple chunks to verify that validation does not buffer the
        # visible deltas. Non-streaming inference returns one full result.
        parts = [output[:2], output[2:]] if stream else [output]
        for index, part in enumerate(parts, 1):
            final = index == len(parts)
            result = Result(part, finished=final, count=index)
            if final:
                metadata = json.loads(result.values["generation_metadata"][0])
                metadata["outputs"][0].update(finish_reason=finish, stop_reason=stop_reason)
                result.values["generation_metadata"] = np.asarray([json.dumps(metadata).encode()], dtype=object)
            yield result

    monkeypatch.setattr(triton_client, "_stream_grpc_results", grpc_output)
    if engine == "python":
        metadata = GenerationMetadata(finished=True, finish_reason=finish, completion_tokens=4)
        monkeypatch.setattr(generation.registry, "get_backend", lambda _model: "python")
        monkeypatch.setattr(triton_client, "call_triton_python_chat",
                            AsyncMock(return_value=GenerationOutput(output, metadata)))
    elif engine == "legacy":
        @asynccontextmanager
        async def http_output(*_args):
            async def events():
                yield {"text_output": output}
            yield SimpleNamespace(status_code=200), events()

        monkeypatch.setattr(generation.registry, "get_backend", lambda _model: "legacy")
        monkeypatch.setattr(triton_client, "_supports_generation_metadata", AsyncMock(return_value=False))
        monkeypatch.setattr(triton_client, "_timed_http_generation_stream", http_output)

    tool = {"name": "noop", "parameters": {"type": "object", "properties": {}}}
    json_schema = {"name": "answer", "schema": schema, "strict": True}
    body = {"model": "fixture", "stream": stream}
    if route == "chat":
        format_ = {"type": "json_schema", "json_schema": json_schema} if schema is not None else {"type": "json_object"}
        body.update(messages=[{"role": "user", "content": "Return a JSON document."}],
                    response_format=format_)
        if tools:
            body["tools"] = [{"type": "function", "function": tool}]
        if stop is not None:
            body["stop"] = stop
    else:
        format_ = {"type": "json_schema", **json_schema} if schema is not None else {"type": "json_object"}
        body.update(input="Return a JSON document.", text={"format": format_})
        if tools:
            body["tools"] = [{"type": "function", **tool}]
    if tools:
        monkeypatch.setattr(generation.registry, "get_tool_parser", lambda _model: None)
    path = "/v1/chat/completions" if route == "chat" else "/v1/responses"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.post(path, json=body)


@pytest.mark.anyio
@pytest.mark.parametrize("route", ["chat", "responses"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("output", ['{"partial":', "[1,2]", '{"value":NaN}', '{"a":1,"a":2}'])
async def test_invalid_completed_document_cannot_succeed(endpoint, monkeypatch, route, stream, output):
    # Merely supplying a stop string does not excuse malformed JSON when the
    # backend reports a normal stop for a different reason.
    response = await generate_json(monkeypatch, route=route, stream=stream, output=output,
                                   finish="stop", stop="HALT", stop_reason=2)
    if not stream:
        assert response.status_code == 502, response.text
        assert response.json()["error"]["code"] == "invalid_structured_output"
        return

    assert response.status_code == 200, response.text
    events = sse(response)
    if route == "chat":
        assert events[-1]["error"]["code"] == "invalid_structured_output"
        choices = [choice for event in events for choice in event.get("choices", [])]
        assert all(choice["finish_reason"] is None for choice in choices)
        assert "".join(choice["delta"].get("content", "") for choice in choices) == output
    else:
        assert [event["type"] for event in events[-2:]] == ["error", "response.failed"]
        assert events[-2]["code"] == "invalid_structured_output"
        assert events[-1]["response"]["error"]["code"] == "server_error"
        assert "".join(event["delta"] for event in events if event["type"] == "response.output_text.delta") == output


@pytest.mark.anyio
@pytest.mark.parametrize("route", ["chat", "responses"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("output,finish", [
    ('{"number":1e999}', "stop"),
    ('{"text":"<|im_end|>"}', "stop"),
    ('{"partial":', "length"),
])
async def test_json_output_preserves_valid_or_token_limited_text(endpoint, monkeypatch, route, stream, output, finish):
    response = await generate_json(monkeypatch, route=route, stream=stream, output=output, finish=finish)
    assert response.status_code == 200, response.text
    if route == "chat":
        if stream:
            choices = [choice for event in sse(response) for choice in event["choices"]]
            assert choices[-1]["finish_reason"] == finish
            actual = "".join(choice["delta"].get("content", "") for choice in choices)
        else:
            choice = response.json()["choices"][0]
            assert choice["finish_reason"] == finish
            actual = choice["message"]["content"]
    else:
        terminal = sse(response)[-1]["response"] if stream else response.json()
        assert terminal["status"] == ("incomplete" if finish == "length" else "completed")
        actual = terminal["output"][0]["content"][0]["text"]
    assert actual == output


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("caller_stop_in_output", [False, True])
async def test_chat_caller_stop_preserves_partial_json(endpoint, monkeypatch, stream, caller_stop_in_output):
    prefix = '{"partial":'
    output = prefix + "HALT ignored" if caller_stop_in_output else prefix
    response = await generate_json(monkeypatch, route="chat", stream=stream, output=output,
                                   finish="stop", stop="HALT", stop_reason=2 if caller_stop_in_output else "HALT")
    assert response.status_code == 200, response.text
    if stream:
        choices = [choice for event in sse(response) for choice in event["choices"]]
        assert choices[-1]["finish_reason"] == "stop"
        assert "".join(choice["delta"].get("content", "") for choice in choices) == prefix
    else:
        choice = response.json()["choices"][0]
        assert choice["finish_reason"] == "stop"
        assert choice["message"]["content"] == prefix


@pytest.mark.anyio
@pytest.mark.parametrize("route", ["chat", "responses"])
@pytest.mark.parametrize("output", ["5", "["])
async def test_streamed_json_schema_with_tools_allows_its_declared_root(endpoint, monkeypatch, route, output):
    response = await generate_json(monkeypatch, route=route, stream=True, output=output,
                                   finish="stop", schema={"type": "integer"}, tools=True)
    assert response.status_code == 200, response.text
    events = sse(response)
    if route == "chat":
        if output == "5":
            assert events[-1]["choices"][0]["finish_reason"] == "stop"
        else:
            assert events[-1]["error"]["code"] == "invalid_structured_output"
    else:
        assert events[-1]["type"] == ("response.completed" if output == "5" else "response.failed")


@pytest.mark.anyio
@pytest.mark.parametrize("engine", ["legacy", "python"])
async def test_other_stream_transports_reject_invalid_completed_json(endpoint, monkeypatch, engine):
    response = await generate_json(monkeypatch, route="chat", stream=True, output="[1,2",
                                   finish="stop", engine=engine)
    assert response.status_code == 200, response.text
    assert sse(response)[-1]["error"]["code"] == "invalid_structured_output"


@pytest.mark.anyio
async def test_legacy_stream_without_stop_metadata_preserves_partial_json(endpoint, monkeypatch):
    output = '{"partial":'
    response = await generate_json(monkeypatch, route="chat", stream=True, output=output,
                                   finish="stop", stop="HALT", engine="legacy")
    assert response.status_code == 200, response.text
    choices = [choice for event in sse(response) for choice in event["choices"]]
    assert choices[-1]["finish_reason"] == "stop"
    assert "".join(choice["delta"].get("content", "") for choice in choices) == output
