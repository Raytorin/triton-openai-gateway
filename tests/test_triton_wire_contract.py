# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

import asyncio
from decimal import Decimal
import json

import httpx
import pytest
from grpc import StatusCode
from grpc.aio import AioRpcError
from tritonclient.utils import InferenceServerException

import gateway.generation as generation
from gateway.app import app
from gateway.generation_types import backend_events
from gateway import triton_client
from test_generation_metadata_transport import envelope
from test_tool_stream_api import BackendClient, prepare_model


@pytest.mark.parametrize("line_end", ["\n", "\r", "\r\n"])
def test_triton_sse_preserves_unicode_in_multiline_events(line_end):
    content = "Part\u0085one\u2028part\u2029two"
    wire = line_end.join(("\ufeff: comment", 'data: {"text_output":',
        f"data: {json.dumps(content, ensure_ascii=False)}}}", "", "data: [DONE]", "", ""))

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            for byte in wire.encode():
                yield bytes([byte])

    async def read():
        response = httpx.Response(200, stream=Body())
        try:
            return [event async for event in triton_client.iter_sse_json_events(response)]
        finally:
            await response.aclose()

    assert asyncio.run(read()) == [{"text_output": content}]


def test_internal_chat_sse_preserves_unicode_in_model_content():
    content = "Part\u0085one\u2028part\u2029two"

    async def source():
        yield triton_client.sse_event(triton_client.build_openai_chunk(
            "stream-id", 1, "test-model", {"content": content}))

    async def read():
        return [event.delta async for event in backend_events(source())]

    assert asyncio.run(read()) == [{"content": content}]


@pytest.mark.parametrize("error", [
    AioRpcError(StatusCode.INVALID_ARGUMENT, None, None, details="backend-only diagnostic"),
    InferenceServerException("backend-only diagnostic", "StatusCode.INVALID_ARGUMENT"),
])
def test_typed_backend_invalid_argument_is_a_public_client_error_without_details(error):
    mapped = triton_client._triton_grpc_error("generate", error)
    assert mapped.status_code == 400
    assert "backend-only diagnostic" not in mapped.detail


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("stops,expected", [
    (["XYZ", "cXY"], "prefix:ab"),
    (["OTHER", "LONG-BOUNDARY"], "prefix:"),
    (["OTHER", "END-JSON"], '{"text":"literal <think>'),
])
def test_legacy_http_applies_each_caller_stop_without_losing_earlier_matches(
    monkeypatch, tmp_path, stream, stops, expected,
):
    prepare_model(monkeypatch, tmp_path, BackendClient([]))
    monkeypatch.setattr(generation.registry, "get_backend", lambda *_: "legacy")

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json={"inputs": [{"name": "return_generation_metadata"}],
                "outputs": [{"name": "generation_metadata"}]})
        sampling = json.loads(request.content)["parameters"]
        generated = {
            "cXY": "prefix:abcXYZtail",
            "LONG-BOUNDARY": "prefix:LONG-BOUNDARYtail",
            "END-JSON": '{"text":"literal <think>END-JSON rest"}',
        }[stops[-1]]
        if scalar_stop := sampling.get("stop"):
            assert isinstance(scalar_stop, str)
            generated = generated.split(scalar_stop, 1)[0]
        if not stream:
            return httpx.Response(200, json={"text_output": generated,
                "generation_metadata": json.dumps(envelope(19, "length"))})
        packets = [{"text_output": generated[i:i + 3],
                    "generation_metadata": json.dumps(envelope(min(i + 3, 19), None, False))}
                   for i in range(0, len(generated), 3)]
        packets.append({"text_output": "", "generation_metadata": json.dumps(envelope(19, "length"))})
        return httpx.Response(200, text="".join(triton_client.sse_event(packet) for packet in packets))

    async def send():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as backend:
            monkeypatch.setattr(triton_client, "get_http_client", lambda: backend)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                body = {"model": "legacy-model",
                    "messages": [{"role": "user", "content": "Show the output"}],
                    "stream": stream, "max_tokens": 64, "stop": stops}
                if stops[-1] == "END-JSON":
                    body["response_format"] = {"type": "json_object"}
                return await client.post("/v1/chat/completions", json=body)

    response = asyncio.run(send())
    assert response.status_code == 200
    if stream:
        chunks = [json.loads(line[6:]) for line in response.text.split("\n") if line.startswith("data: {")]
        assert "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks) == expected
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    else:
        payload = response.json()
        assert payload["choices"][0]["message"]["content"] == expected
        assert payload["choices"][0]["finish_reason"] == "stop"
        assert payload["usage"]["completion_tokens"] == 19


def test_python_chat_preserves_exact_numeric_tool_history_on_wire(monkeypatch):
    exact = Decimal("1.000000000000000000000000001")

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json={"inputs": [], "outputs": []})
        serialized = json.loads(request.content)["inputs"][0]["data"][0]
        chat_request = json.loads(serialized, parse_float=Decimal)
        assert chat_request["messages"][0]["tool_calls"][0]["function"]["arguments"]["value"] == exact
        return httpx.Response(200, json={"text_output": "done"})

    async def send():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as backend:
            monkeypatch.setattr(triton_client, "get_http_client", lambda: backend)
            return await triton_client.call_triton_python_chat("python-model", "prompt", [
                {"role": "assistant", "tool_calls": [{"function": {"arguments": {"value": exact}}}]},
            ], {})

    assert asyncio.run(send()) == "done"


@pytest.mark.parametrize("with_tools", [False, True])
def test_caller_stop_in_terminal_packet_does_not_hide_late_transport_error(monkeypatch, tmp_path, with_tools):
    prepare_model(monkeypatch, tmp_path, BackendClient([]))
    monkeypatch.setattr(generation.registry, "get_backend", lambda *_: "legacy")

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json={"inputs": [{"name": "return_generation_metadata"}],
                "outputs": [{"name": "generation_metadata"}]})
        wire = triton_client.sse_event({"text_output": "visible STOP_AFTER prefix",
            "generation_metadata": json.dumps(envelope(10, "length"))})
        wire += triton_client.sse_event({"error": "backend-only late diagnostic"})
        return httpx.Response(200, text=wire)

    async def send():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as backend:
            monkeypatch.setattr(triton_client, "get_http_client", lambda: backend)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                body = {"model": "legacy-model", "stream": True, "stop": ["UNUSED", "STOP_AFTER"],
                        "messages": [{"role": "user", "content": "Show the output"}]}
                if with_tools:
                    body["tools"] = [{"type": "function", "function": {"name": "lookup"}}]
                return await client.post("/v1/chat/completions", json=body)

    response = asyncio.run(send())
    assert response.status_code == 200
    assert '"error"' in response.text
    assert "backend-only late diagnostic" not in response.text
    chunks = [json.loads(line[6:]) for line in response.text.split("\n") if line.startswith("data: {")]
    assert all(choice["finish_reason"] is None for chunk in chunks for choice in chunk.get("choices", []))
