# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import httpx
import pytest

from gateway.app import app
from gateway.generation_types import GenerationResult
from gateway.responses import ResponsesRequest, to_chat
from test_thinking_budget_http import ANSWER, Tokenizer, anyio_backend, endpoint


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
        "input_tokens_details": {"cached_tokens": 0, "cached_tokens_source": "unavailable",
            "cache_write_tokens": 0, "cache_write_tokens_source": "unavailable"},
        "output_tokens_details": {"reasoning_tokens": 0}}
    assert data["store"] is False and data["max_output_tokens"] == 4096
    assert data["reasoning"] == {"effort": None, "summary": None}
    assert response.headers["x-token-usage-source"] == "estimated"
    assert response.headers["x-request-id"]
    assert generate.call_args.kwargs == {"context_mode": "disabled"}
    assert generate.call_args.args[0].max_completion_tokens is None


@pytest.mark.parametrize("cached_tokens", [0, 4])
def test_responses_usage_preserves_authoritative_cached_count(cached_tokens):
    generated = result()
    generated.usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    with patch("gateway.responses.generation.generate", AsyncMock(return_value=generated)):
        response = TestClient(app).post("/v1/responses", json={"model": "test", "input": "Hello"})
    assert response.json()["usage"]["input_tokens_details"] == {
        "cached_tokens": cached_tokens, "cached_tokens_source": "backend",
        "cache_write_tokens": 0, "cache_write_tokens_source": "unavailable",
    }


@pytest.mark.parametrize("include", [None, []])
def test_agents_sdk_empty_include_is_accepted(include):
    with patch("gateway.responses.generation.generate", AsyncMock(return_value=result())) as generate:
        response = TestClient(app).post("/v1/responses",
            json={"model": "test", "input": "Hello", "include": include, "tools": [], "store": False})
    assert response.status_code == 200, response.text
    generate.assert_awaited_once()


def test_nonempty_include_is_explicitly_unsupported():
    with patch("gateway.responses.generation.generate", AsyncMock()) as generate:
        response = TestClient(app).post("/v1/responses",
            json={"model": "test", "input": "Hello", "include": ["reasoning.encrypted_content"]})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["message"] == "Nonempty include is not supported"
    generate.assert_not_called()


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


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("metadata", [
    pytest.param({}, id="omitted"),
    pytest.param({"phase": None}, id="null"),
    pytest.param({"phase": "commentary"}, id="commentary"),
    pytest.param({"phase": "final_answer"}, id="final-answer"),
])
async def test_refusal_output_message_replays_as_assistant_history(endpoint, stream, mixed, metadata):
    refusal = "Прогноз для Ålesund не опубликован."
    before, after = "The requested station was checked.", "Daily records are available."
    parts = [{"type": "refusal", "refusal": refusal}]
    if mixed:
        parts = [{"type": "output_text", "text": before, "annotations": []}, *parts,
                 {"type": "output_text", "text": after, "annotations": []}]
    history = [
        {"role": "user", "content": "Was there a forecast?"},
        {"type": "message", "id": "msg_previous", "role": "assistant", "status": "completed",
         "content": parts, **metadata},
        {"role": "user", "content": "Summarize the exchange."},
    ]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/responses", json={"model": "budget-http", "input": history, "stream": stream})

    assert response.status_code == 200, response.text
    record, = endpoint.client.records
    expected = "\n".join((before, refusal, after)) if mixed else refusal
    assert "<|im_start|>assistant\n" in record["prompt"]
    assert record["prompt"].count(expected) == 1
    if stream:
        events = decoded_events(response)
        assert events[-1]["type"] == "response.completed"
        assert "".join(event["delta"] for event in events if event["type"] == "response.output_text.delta") == ANSWER
        final = events[-1]["response"]
    else:
        final = response.json()
    assert final["status"] == "completed"
    assert final["output"][0]["content"][0]["text"] == ANSWER


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
async def test_phase_aware_template_receives_assistant_phase_in_history_order(endpoint, monkeypatch, stream):
    from gateway import generation

    tokenizer = Tokenizer()
    phase_header = (
        "{%- for message in messages if message.role == 'assistant' and message.phase is defined -%}"
        "{{- '[phase=' ~ (message.phase | tojson) ~ ']\\n' -}}"
        "{%- endfor -%}"
    )
    tokenizer.chat_template = phase_header + tokenizer.chat_template
    tokenizer.template = tokenizer.template.environment.from_string(tokenizer.chat_template)
    monkeypatch.setattr(generation.registry, "get_tokenizer_async",
                        AsyncMock(return_value=(tokenizer, endpoint.path)))
    refusal = "The registry did not have a forecast."
    history = [
        {"role": "user", "content": "What was available?"},
        {"role": "assistant", "phase": "commentary", "content": "I checked the registry."},
        {"role": "assistant", "content": "No phase was specified for this message."},
        {"role": "assistant", "phase": None, "content": "This message has a null phase."},
        {"role": "assistant", "phase": "final_answer", "content": [{"type": "refusal", "refusal": refusal}]},
        {"role": "user", "content": "Summarize that exchange."},
    ]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/responses", json={"model": "budget-http", "input": history, "stream": stream})

    assert response.status_code == 200, response.text
    record, = endpoint.client.records
    assert record["prompt"].startswith('[phase="commentary"]\n[phase=null]\n[phase="final_answer"]\n')
    assert record["prompt"].count(refusal) == 1


@pytest.mark.parametrize(("role", "phase", "message"), [
    ("user", "commentary", "Only assistant messages support phase"),
    ("developer", None, "Only assistant messages support phase"),
    ("assistant", True, "phase"),
    ("assistant", "analysis", "phase"),
])
def test_invalid_phase_history_rejected_before_generation(role, phase, message):
    history = [{"type": "message", "role": role, "content": "Some text.", "phase": phase}]
    with patch("gateway.responses.generation.generate", AsyncMock()) as generate:
        response = TestClient(app).post("/v1/responses", json={"model": "test", "input": history})
    assert response.status_code == 400, response.text
    assert message in response.json()["error"]["message"]
    generate.assert_not_called()


@pytest.mark.parametrize(("role", "part", "message"), [
    ("user", {"type": "refusal", "refusal": "No forecast."}, "refusal is supported in assistant messages only"),
    ("assistant", {"type": "refusal"}, "Refusal content must be a string"),
    ("assistant", {"type": "refusal", "refusal": 12}, "Refusal content must be a string"),
    ("assistant", {"type": "refusal", "refusal": "No forecast.", "text": "Other"}, "Unsupported refusal: text"),
])
def test_invalid_refusal_history_rejected_before_generation(role, part, message):
    history = [{"type": "message", "role": role, "content": [part]}]
    with patch("gateway.responses.generation.generate", AsyncMock()) as generate:
        response = TestClient(app).post("/v1/responses", json={"model": "test", "input": history})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["message"] == message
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


@pytest.mark.parametrize("parts,supported", [
    ([{"type": "input_text", "text": "first"}, {"type": "input_text", "text": "second"}], True),
    ([{"type": "input_text", "text": "first"}, {"type": "input_image", "image_url": "https://example.org/a.png"}], False),
])
def test_function_output_supports_ordered_text_parts_without_ignoring_media(parts, supported):
    from gateway.prompt import build_conversation

    with patch("gateway.responses.generation.generate", AsyncMock(return_value=result())) as generate:
        response = TestClient(app).post("/v1/responses", json={"model": "test", "input": [
            {"role": "user", "content": "Weather?"},
            {"type": "function_call", "call_id": "call_a", "name": "weather", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_a", "output": parts},
        ]})
    if supported:
        assert response.status_code == 200, response.text
        assert build_conversation(generate.call_args.args[0].messages)[-1] == {
            "role": "tool", "content": "first\nsecond", "tool_call_id": "call_a",
        }
    else:
        assert response.status_code == 400, response.text
        assert response.json()["error"]["message"] == "Only input_text parts are supported in function_call_output.output"
        generate.assert_not_called()


@pytest.mark.parametrize("url", ["https://example.org/a.png", "data:image/png;base64,aGVsbG8="])
def test_image_mapping(url):
    request = ResponsesRequest(model="test", input=[{"role": "user", "content": [
        {"type": "input_text", "text": "Describe"}, {"type": "input_image", "image_url": url}]}])
    assert to_chat(request).messages[0].content[1] == {"type": "image_url", "image_url": {"url": url, "detail": "auto"}}


def _photo_data_url():
    from base64 import b64encode
    from io import BytesIO
    from PIL import Image

    image = BytesIO()
    Image.new("RGB", (8, 6), "blue").save(image, format="PNG")
    return "data:image/png;base64," + b64encode(image.getvalue()).decode()


@pytest.mark.anyio
@pytest.mark.parametrize("protocol", ["chat", "responses"])
@pytest.mark.parametrize("supports_vision,expected_status", [(False, 400), ("false", 500)])
async def test_live_photo_honors_explicit_vision_config(endpoint, protocol, supports_vision, expected_status):
    import json

    settings_path = endpoint.path / "gateway.json"
    settings = json.loads(settings_path.read_text())
    settings["generation"] = {"supports_vision": supports_vision}
    settings_path.write_text(json.dumps(settings))
    photo = _photo_data_url()
    if protocol == "chat":
        path = "/v1/chat/completions"
        request = {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": photo}}]}]}
    else:
        path = "/v1/responses"
        request = {"input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": photo}]}]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(path, json={"model": "budget-http", **request})
    assert response.status_code == expected_status, response.text
    assert endpoint.client.records == []


@pytest.mark.anyio
@pytest.mark.parametrize("historical", [False, True])
async def test_chat_keeps_legacy_images_and_ignores_scoped_out_photos(endpoint, historical):
    import json

    photo = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": _photo_data_url()}}]}
    messages = [photo]
    if historical:
        settings_path = endpoint.path / "gateway.json"
        settings = json.loads(settings_path.read_text())
        settings["generation"] = {"supports_vision": False}
        settings_path.write_text(json.dumps(settings))
        messages += [{"role": "assistant", "content": "An old photo."},
                     {"role": "user", "content": "Answer a text question."}]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/chat/completions", json={"model": "budget-http", "messages": messages})
    assert response.status_code == 200, response.text
    record, = endpoint.client.records
    assert ("<|image_pad|>" in record["prompt"]) is (not historical)


@pytest.mark.anyio
@pytest.mark.parametrize("remove_history", [False, True])
async def test_chat_vision_policy_follows_the_retained_full_history(endpoint, remove_history):
    import json

    settings_path = endpoint.path / "gateway.json"
    settings = json.loads(settings_path.read_text())
    settings["generation"] = {"supports_vision": False}
    settings["vllm_multimodal"] = {"media_history_mode": "all", "focus_current_media": False}
    settings["context_compression"]["mode"] = "truncate" if remove_history else "disabled"
    settings_path.write_text(json.dumps(settings))
    old_text = "old report " * (9000 if remove_history else 1)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/chat/completions", json={"model": "budget-http",
            "max_completion_tokens": 128, "messages": [
                {"role": "user", "content": [{"type": "text", "text": old_text},
                    {"type": "image_url", "image_url": {"url": _photo_data_url()}}]},
                {"role": "assistant", "content": "An old photo."},
                {"role": "user", "content": "Answer a new text question."},
            ]})
    if remove_history:
        assert response.status_code == 200, response.text
        record, = endpoint.client.records
        assert "<|image_pad|>" not in record["prompt"]
    else:
        assert response.status_code == 400, response.text
        assert endpoint.client.records == []


@pytest.mark.anyio
async def test_chat_disabled_photo_cannot_reach_extended_media_preprocessing(endpoint, monkeypatch):
    import json
    from gateway import generation

    settings_path = endpoint.path / "gateway.json"
    settings = json.loads(settings_path.read_text())
    settings["generation"] = {"supports_vision": False}
    settings_path.write_text(json.dumps(settings))
    preprocess = AsyncMock(return_value=[{"role": "user", "content": "Media evidence."}])
    monkeypatch.setattr(generation, "prepare_vllm_media_conversation", preprocess)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/chat/completions", json={"model": "budget-http", "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": _photo_data_url()}},
                {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]}]})
    assert response.status_code == 400, response.text
    preprocess.assert_not_called()
    assert endpoint.client.records == []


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


@pytest.mark.parametrize("backend,tool_first", [
    ("python", False), ("http", False), ("vllm", False), ("native_multimodal", False),
    ("http", True), ("vllm", True), ("native_multimodal", True),
])
def test_mixed_text_tool_stream_can_be_replayed(backend, tool_first):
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
    prose = 'I will check both cities.'
    calls = (
        '<tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>'
        '<tool_call>{"name":"weather","arguments":{"city":"London"}}</tool_call>')
    generated = calls + prose if tool_first else prose + " " + calls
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
    assert [item["type"] for item in output] == (
        ["function_call", "function_call", "message"] if tool_first
        else ["message", "function_call", "function_call"]
    )
    message = output[-1] if tool_first else output[0]
    assert message["content"][0]["text"].rstrip() == prose
    added = [event["item"] for event in events if event["type"] == "response.output_item.added"]
    assert [item["id"] for item in added] == [item["id"] for item in output]
    calls = [item for item in output if item["type"] == "function_call"]
    history = [{"role": "user", "content": "Weather?"}, *output,
        *({"type": "function_call_output", "call_id": item["call_id"], "output": "sunny"}
          for item in reversed(calls))]
    with patch("gateway.responses.generation.generate", AsyncMock(return_value=result())) as generate:
        second = client.post("/v1/responses", json={"model": "test", "input": history, "tools": request.tools})
    assert second.status_code == 200, second.text
    messages = generate.call_args.args[0].messages
    assert [m.role for m in messages] == (
        ["user", "assistant", "tool", "tool"] if tool_first
        else ["user", "assistant", "assistant", "tool", "tool"]
    )
    assert [m.tool_call_id for m in messages[-2:]] == [item["call_id"] for item in reversed(calls)]
    if tool_first:
        assert messages[1].content == [{"type": "text", "text": prose}]
        assert [call["id"] for call in messages[1].tool_calls] == [item["call_id"] for item in calls]
    # A new user turn still cannot interrupt outstanding function calls.
    with patch("gateway.responses.generation.generate", AsyncMock()) as generate:
        invalid = client.post("/v1/responses", json={"model": "test", "input": [
            *history[:4], {"role": "user", "content": "Ignore the pending calls"}]})
    assert invalid.status_code == 400
    generate.assert_not_called()


@pytest.mark.parametrize("strict", ["omitted", None, False])
def test_function_best_effort_fallback_is_explicit_without_mutating_request(strict):
    from gateway.responses import serialize_result
    tool = {"type": "function", "name": "weather", "parameters": {"type": "object"}}
    if strict != "omitted":
        tool["strict"] = strict
    request = ResponsesRequest(model="test", input="Weather?", tools=[tool])
    original = request.model_dump()
    chat = to_chat(request)
    assert chat.tools[0]["function"]["strict"] is False
    assert serialize_result(request, result())["tools"][0]["strict"] is False
    assert request.model_dump() == original


def test_responses_function_strict_is_forwarded_and_echoed():
    from gateway.responses import serialize_result

    tool = {"type": "function", "name": "weather", "strict": True,
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}
    request = ResponsesRequest(model="test", input="Weather?", tools=[tool])
    assert to_chat(request).tools[0]["function"]["strict"] is True
    assert serialize_result(request, result())["tools"] == [tool]


@pytest.mark.parametrize("parallel", [None, True, False])
def test_parallel_tool_policy_is_forwarded_and_echoed(parallel):
    from gateway.responses import serialize_result
    request = ResponsesRequest(model="test", input="Weather?", parallel_tool_calls=parallel,
        tools=[{"type": "function", "name": "weather", "strict": False}])
    chat = to_chat(request)
    assert chat.parallel_tool_calls is parallel
    assert serialize_result(request, result())["parallel_tool_calls"] is (parallel is not False)


def test_responses_null_stream_is_json():
    with patch("gateway.responses.generation.generate", AsyncMock(return_value=result())) as generate:
        response = TestClient(app).post("/v1/responses",
            json={"model": "test", "input": "Hello", "stream": None})
    assert response.status_code == 200, response.text
    assert generate.call_args.args[0].stream is False


@pytest.mark.parametrize("extra", [
    {"temperature": -0.1}, {"temperature": 2.01}, {"temperature": "NaN"},
    {"top_p": -0.01}, {"top_p": 1.01}, {"top_p": "Infinity"},
])
def test_responses_validates_sampling_fields_before_generation(extra):
    from pydantic import ValidationError

    payload = {"model": "test", "input": "Hello", **extra}
    with pytest.raises(ValidationError) as error:
        ResponsesRequest.model_validate(payload)
    field = next(iter(extra))
    assert error.value.errors()[0]["loc"] == (field,)
    with patch("gateway.responses.generation.generate", AsyncMock(return_value=result())) as generate:
        response = TestClient(app).post("/v1/responses", json=payload)
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    generate.assert_not_called()
