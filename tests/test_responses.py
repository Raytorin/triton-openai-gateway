# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import pytest

from gateway.app import app
from gateway.generation_types import GenerationResult
from gateway.responses import ResponsesRequest, to_chat


def result(message=None, finish="stop"):
    return GenerationResult("chat-123", 123, "test", message or {"content": "Hello"}, finish,
        {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        headers={"X-Output-Token-Limit": "4096", "X-Token-Usage-Source": "estimated"})


@pytest.mark.parametrize("path", ["/v1/responses", "/responses"])
def test_json_contract_and_defaults(path):
    with patch("gateway.responses.generation.generate", AsyncMock(return_value=result())) as generate:
        response = TestClient(app).post(path, json={"model": "test", "input": "Hello"})
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "response" and data["id"].startswith("resp_")
    assert data["output"][0]["content"][0]["text"] == "Hello"
    assert data["usage"] == {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7,
        "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}
    assert data["store"] is False and data["max_output_tokens"] == 4096
    assert data["reasoning"] == {"effort": None, "summary": None}
    assert response.headers["x-token-usage-source"] == "estimated"
    assert response.headers["x-request-id"]
    assert generate.call_args.kwargs == {"context_mode": "disabled"}
    assert generate.call_args.args[0].max_completion_tokens is None


@pytest.mark.parametrize("reasoning", [None, {}, {"effort": None}])
def test_empty_reasoning_uses_model_default(reasoning):
    with patch("gateway.responses.generation.generate", AsyncMock(return_value=result())) as generate:
        response = TestClient(app).post("/v1/responses",
            json={"model": "test", "input": "Hello", "reasoning": reasoning})
    assert response.status_code == 200
    assert generate.call_args.args[0].reasoning_effort is None
    assert response.json()["reasoning"] == {"effort": None, "summary": None}


@pytest.mark.parametrize("extra", [
    {"store": True}, {"background": True}, {"previous_response_id": "resp_a"},
    {"conversation": "conv_a"}, {"reasoning": {"summary": "auto"}},
    {"reasoning": {"effort": 1}}, {"reasoning": {"effort": True}},
    {"reasoning": {"effort": ""}},
    {"tools": [{"type": "web_search"}]}, {"max_output_tokens": True},
    {"max_output_tokens": 0}, {"max_output_tokens": -1}, {"max_output_tokens": 1.5},
    {"max_output_tokens": "123"}, {"text": {"verbosity": "high"}},
    {"max_tokens": 100}, {"tool_choice": "required"},
    {"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "x"}]}]},
    {"input": [{"role": "user", "content": [{"type": "input_image", "file_id": "x"}]}]},
    {"input": [{"type": "function_call_output", "call_id": "x", "output": "done"}]},
    {"text": {"format": {"type": "json_schema"}}},
    {"input": [{"role": ["user"], "content": "hello"}]},
    {"tool_choice": {"type": "function", "name": "missing"}},
    {"tools": [{"type": "function", "name": "f", "parameters": "invalid"}]},
    {"tools": [{"type": "function", "name": "f", "strict": "false"}]},
])
def test_unsupported_or_invalid_rejected_before_generation(extra):
    with patch("gateway.responses.generation.generate", AsyncMock()) as generate:
        response = TestClient(app).post("/v1/responses", json={"model": "test", "input": "Hi", **extra})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["type"] == "invalid_request_error"
    generate.assert_not_called()


def test_function_roundtrip_and_structured_output_mapping():
    request = ResponsesRequest(model="test", instructions="Be precise", input=[
        {"role": "user", "content": "Weather?"},
        {"type": "function_call", "call_id": "call_a", "name": "weather", "arguments": '{"city":"Paris"}'},
        {"type": "function_call", "call_id": "call_b", "name": "weather", "arguments": '{"city":"London"}'},
        {"type": "function_call_output", "call_id": "call_b", "output": "Rain"},
        {"type": "function_call_output", "call_id": "call_a", "output": "Sun"}],
        tools=[{"type": "function", "name": "weather", "parameters": {"type": "object"}}],
        tool_choice={"type": "function", "name": "weather"}, lora_name="adapter",
        text={"format": {"type": "json_schema", "name": "answer", "schema": {"type": "object"}, "strict": True}})
    chat = to_chat(request)
    assert [m.role for m in chat.messages] == ["system", "user", "assistant", "tool", "tool"]
    assert [t["id"] for t in chat.messages[2].tool_calls] == ["call_a", "call_b"]
    assert [m.tool_call_id for m in chat.messages[3:]] == ["call_b", "call_a"]
    assert chat.response_format.json_schema.json_schema == {"type": "object"}
    assert chat.lora_name == "adapter"


@pytest.mark.parametrize("url", ["https://example.org/a.png", "data:image/png;base64,aGVsbG8="])
def test_image_mapping(url):
    request = ResponsesRequest(model="test", input=[{"role": "user", "content": [
        {"type": "input_text", "text": "Describe"}, {"type": "input_image", "image_url": url}]}])
    assert to_chat(request).messages[0].content[1] == {"type": "image_url", "image_url": {"url": url, "detail": "auto"}}


def test_incomplete_hides_raw_reasoning():
    with patch("gateway.responses.generation.generate", AsyncMock(return_value=result(
        {"content": "", "reasoning_content": "secret chain"}, "length"))):
        response = TestClient(app).post("/responses", json={"model": "test", "input": "Hello"})
    assert response.json()["status"] == "incomplete"
    assert response.json()["incomplete_details"] == {"reason": "max_output_tokens"}
    assert response.json()["output"] == []
    assert "secret chain" not in response.text


def stream_result(events, closed, error=None):
    from gateway.generation_types import GenerationStream
    async def source():
        try:
            for event in events:
                yield event
            if error:
                raise error
        finally:
            closed.append(True)
    return GenerationStream(source(), {"X-Output-Token-Limit": "4096"})


def decoded_events(response):
    import json
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_stream_text_tools_ids_lifecycle_and_hidden_reasoning():
    from gateway.generation_types import GenerationEvent as E
    closed = []
    source = stream_result([
        E("x", 123, "test", {"role": "assistant"}),
        E("x", 123, "test", {"reasoning_content": "secret"}),
        E("x", 123, "test", {"content": "Hello "}), E("x", 123, "test", {"content": "world"}),
        E("x", 123, "test", {"tool_calls": [{"index": 0, "id": "call_a", "function": {"name": "weather", "arguments": '{"city":'}}]}),
        E("x", 123, "test", {"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]}),
        E("x", 123, "test", {}, "tool_calls", {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9})], closed)
    with patch("gateway.responses.generation.generate", AsyncMock(return_value=source)):
        response = TestClient(app).post("/responses", json={"model": "test", "input": "Hello", "stream": True})
    assert response.status_code == 200 and "[DONE]" not in response.text
    events = decoded_events(response)
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    assert events[0]["type"] == "response.created"
    assert events[-1]["type"] == "response.completed"
    final = events[-1]["response"]
    assert events[0]["response"]["id"] == final["id"]
    assert final["output"][0]["content"][0]["text"] == "Hello world"
    assert final["output"][1]["arguments"] == '{"city":"Paris"}'
    assert final["output"][1]["call_id"] == "call_a"
    assert "secret" not in response.text
    for e in events:
        if "item_id" in e:
            assert e["item_id"] == final["output"][e["output_index"]]["id"]
    assert closed == [True]


@pytest.mark.parametrize("after_start", [False, True])
def test_stream_backend_error_and_release(after_start):
    from fastapi import HTTPException
    from gateway.generation_types import GenerationEvent as E
    closed = []
    source = stream_result([E("x", 123, "test", {"content": "Hi"})] if after_start else [], closed,
                           HTTPException(502, "Backend unavailable"))
    with patch("gateway.responses.generation.generate", AsyncMock(return_value=source)):
        response = TestClient(app).post("/responses", json={"model": "test", "input": "Hello", "stream": True})
    if after_start:
        events = decoded_events(response)
        assert [e["type"] for e in events[-2:]] == ["error", "response.failed"]
        assert events[-1]["response"]["status"] == "failed"
    else:
        assert response.status_code == 502
        assert response.json()["error"]["message"] == "Generation failed"
    assert source.closed and closed == [True]


def test_stream_incomplete_and_empty_unterminated_stream():
    from gateway.generation_types import GenerationEvent as E
    for events, status in [([E("x", 123, "test", {}, "length")], 200), ([], 502)]:
        source = stream_result(events, [])
        with patch("gateway.responses.generation.generate", AsyncMock(return_value=source)):
            response = TestClient(app).post("/responses", json={"model": "test", "input": "Hello", "stream": True})
        assert response.status_code == status
        if status == 200:
            last = decoded_events(response)[-1]
            assert last["type"] == "response.incomplete"
            assert last["response"]["output"] == []


def test_media_validation_and_limits(tmp_path):
    import asyncio
    import base64
    import io
    from dataclasses import replace
    from PIL import Image
    from fastapi import HTTPException
    from gateway.media_preprocessing import load_vllm_media_settings
    from gateway.responses_media import prepare_images, validate_vision
    settings = load_vllm_media_settings(tmp_path)
    image = io.BytesIO()
    Image.new("RGB", (4, 4)).save(image, format="PNG")
    encoded = base64.b64encode(image.getvalue()).decode()
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,"+encoded}}]}]
    prepared = asyncio.run(prepare_images(messages, settings))
    assert prepared[0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(prepare_images(messages, replace(settings, max_remote_media_bytes=4)))
    assert exc.value.status_code == 413
    messages[0]["content"][0]["image_url"]["url"] = "data:image/png;base64,aGVsbG8="
    with pytest.raises(HTTPException) as exc:
        asyncio.run(prepare_images(messages, settings))
    assert exc.value.status_code == 400
    with pytest.raises(HTTPException, match="Image capability"):
        validate_vision(tmp_path, tmp_path)
    (tmp_path / "config.json").write_text('{"vision_config": {}}')
    validate_vision(tmp_path, tmp_path)
    (tmp_path / "gateway.json").write_text('{"generation":{"supports_vision":false}}')
    with pytest.raises(HTTPException, match="does not support"):
        validate_vision(tmp_path, tmp_path)


def test_truncation_preserves_latest_tools_and_recalculates_media(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    from gateway.generation import _prepare_responses_context, _additional_media_tokens
    from gateway.context_compression import load_context_compression_settings
    from gateway.media_preprocessing import load_vllm_media_settings
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return " ".join(m.get("role", "") + " " + str(m.get("content", "")) for m in messages)
        def encode(self, text, **kwargs):
            return text.split()
    tokenizer = Tokenizer()
    settings = replace(load_context_compression_settings(tmp_path), mode="truncate", safety_margin_tokens=2)
    media_settings = load_vllm_media_settings(tmp_path)
    history = [{"role": "system", "content": "instructions"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}]},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "latest"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "content": "done", "tool_call_id": "c"}]
    prepared = _prepare_responses_context(tokenizer, history, None, 20, 3, settings, media_settings, False)
    assert prepared.dropped_messages == 2
    assert prepared.conversation == [history[0], *history[3:]]
    assert _additional_media_tokens(tokenizer, prepared.conversation, None, media_settings, False) == 0
    from gateway.context_errors import ContextLengthExceeded
    with pytest.raises(ContextLengthExceeded) as caught:
        _prepare_responses_context(tokenizer, history, None, 20, 3,
            replace(settings, mode="disabled"), media_settings, False)
    assert caught.value.error["details"]["context_limit"] == 20
    assert caught.value.error["details"]["reserved_media_tokens"] > 0


@pytest.mark.parametrize("backend", ["python", "http", "vllm", "native_multimodal"])
def test_mixed_text_tool_stream_can_be_replayed(backend):
    from types import SimpleNamespace
    from gateway import triton_client as tc
    from gateway.generation_types import generation_stream
    from gateway.multimodal import MediaPayloads

    class Tokenizer:
        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=text.split())

    request = ResponsesRequest(model="test", input="Weather?", stream=True,
        tools=[{"type": "function", "name": "weather", "parameters": {"type": "object"}}])
    chat = to_chat(request)
    args = (chat, Tokenizer(), "prompt")
    sampling = {"max_tokens": 128}
    if backend == "python":
        source = tc.stream_python_chat_to_openai(*args, [], sampling, chat.tools)
        infer_name = "call_triton_python_chat"
    elif backend == "http":
        source = tc.stream_tool_aware_response(*args, sampling, chat.tools)
        infer_name = "stream_triton_http_text_deltas"
    elif backend == "vllm":
        source = tc.stream_tool_aware_multimodal_response(*args, sampling, [], chat.tools)
        infer_name = "stream_triton_text_deltas"
    else:
        source = tc.stream_tool_aware_native_multimodal_response(
            *args, sampling, MediaPayloads([], [], [], [], []), chat.tools)
        infer_name = "stream_triton_text_deltas"
    stream = generation_stream(source, media_type="text/event-stream", headers={})
    generated = ('I will check both cities. '
        '<tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>'
        '<tool_call>{"name":"weather","arguments":{"city":"London"}}</tool_call>')
    async def backend_deltas(*args, **kwargs):
        for fragment in (generated[:65], generated[65:110], generated[110:]):
            yield fragment

    infer = AsyncMock(return_value=generated) if backend == "python" else backend_deltas
    client = TestClient(app)
    with (patch.object(tc, infer_name, infer),
          patch("gateway.responses.generation.generate", AsyncMock(return_value=stream))):
        first = client.post("/v1/responses", json=request.model_dump(exclude_none=True))
    assert first.status_code == 200
    events = decoded_events(first)
    assert events[-1]["type"] == "response.completed"
    output = events[-1]["response"]["output"]
    assert [item["type"] for item in output] == ["message", "function_call", "function_call"]
    assert output[0]["content"][0]["text"].rstrip() == "I will check both cities."
    added = [event["item"] for event in events if event["type"] == "response.output_item.added"]
    assert [item["id"] for item in added] == [item["id"] for item in output]
    history = [{"role": "user", "content": "Weather?"}, *output,
        *({"type": "function_call_output", "call_id": item["call_id"], "output": "sunny"}
          for item in reversed(output[1:]))]
    with patch("gateway.responses.generation.generate", AsyncMock(return_value=result())) as generate:
        second = client.post("/v1/responses", json={"model": "test", "input": history, "tools": request.tools})
    assert second.status_code == 200, second.text
    messages = generate.call_args.args[0].messages
    assert [m.role for m in messages] == ["user", "assistant", "assistant", "tool", "tool"]
    assert [m.tool_call_id for m in messages[-2:]] == [item["call_id"] for item in reversed(output[1:])]
    # A new user turn still cannot interrupt outstanding function calls.
    with patch("gateway.responses.generation.generate", AsyncMock()) as generate:
        invalid = client.post("/v1/responses", json={"model": "test", "input": [
            *history[:4], {"role": "user", "content": "Ignore the pending calls"}]})
    assert invalid.status_code == 400
    generate.assert_not_called()
