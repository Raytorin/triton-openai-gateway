# SPDX-License-Identifier: Apache-2.0

import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from tritonclient.utils import InferenceServerException, deserialize_bytes_tensor

from gateway import app as gateway_app
from gateway import embeddings, multimodal, triton_client
from gateway.multimodal import MediaPayload, MediaPayloads
from gateway.triton_client import _build_grpc_embedding_inputs


RESOURCE_URL = "https://example.com/media"


def test_media_classification_reuses_full_validation_only_within_request(monkeypatch):
    inline = base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(1080)).decode()
    conversation = [{"role": "user", "content": [{"type": "image", "image": inline}]}]
    decode = Mock(wraps=base64.b64decode)
    monkeypatch.setattr(multimodal.base64, "b64decode", decode)
    for expected in (1, 2):
        with multimodal.media_payload_scope():
            classified, first = multimodal.classify_media(conversation)
            assert multimodal.extract_media_payloads(classified) == first
        assert sum(call.args == (inline,) for call in decode.call_args_list) == expected


@pytest.mark.parametrize(("payload", "param"), [
    ({"messages": [{"role": "assistant", "content": "Unsupported role"}]}, "messages"),
    ({"messages": [{"role": "user", "content": "Example"}], "dimensions": "2"}, "dimensions"),
])
def test_embedding_message_validation_reports_the_request_field(payload, param):
    response = TestClient(gateway_app.app).post("/v1/embeddings", json={"model": "fixture", **payload})

    assert response.status_code == 400
    assert response.json()["error"]["param"] == param


@pytest.fixture
def configured_model(tmp_path, monkeypatch):
    (tmp_path / "gateway.json").write_text(json.dumps({
        "embeddings": {"multimodal": {
            "enabled": True,
            "modalities": ["text", "image", "video"],
            "default_instruction": "Represent the input.",
        }},
    }), encoding="utf-8")
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = "rendered checkpoint prompt"
    tokenizer.encode.return_value = [1, 2]
    infer = AsyncMock(return_value=([0.1, 0.2], 18))
    materialize = AsyncMock(side_effect=lambda _path, media: media)
    monkeypatch.setattr(gateway_app.registry, "get_backend", lambda _model: "vllm_multimodal")
    monkeypatch.setattr(gateway_app.registry, "resolve", lambda _model: tmp_path)
    monkeypatch.setattr(gateway_app.registry, "get_tokenizer_async",
                        AsyncMock(return_value=(tokenizer, None)))
    monkeypatch.setattr(gateway_app, "call_triton_embeddings", infer)
    monkeypatch.setattr(embeddings, "materialize_native_remote_media", materialize)
    monkeypatch.setattr(triton_client, "_generation_metadata_capabilities", {})
    metadata = AsyncMock(return_value={
        "inputs": [{"name": name} for name in ("embedding_request", "media_parameters", "image", "video")],
        "outputs": [{"name": "text_output"}],
    })
    monkeypatch.setattr(triton_client, "get_grpc_client", AsyncMock(
        return_value=SimpleNamespace(get_model_metadata=metadata),
    ))
    return tmp_path, tokenizer, infer, materialize


@pytest.mark.parametrize("modality", ["image", "video"])
def test_messages_render_checkpoint_prompt_and_send_actual_media(configured_model, modality):
    path, tokenizer, infer, materialize = configured_model
    client = TestClient(gateway_app.app)
    response = client.post("/v1/embeddings", json={
        "model": "visual-embedder",
        "messages": [{"role": "user", "content": [
            {"type": f"{modality}_url", f"{modality}_url": {"url": RESOURCE_URL}},
            {"type": "text", "text": "Find a match"},
        ]}],
        "dimensions": 2,
        "lora_name": "adapter",
    })
    assert response.status_code == 200, response.text
    assert response.json()["data"] == [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}]
    assert response.json()["usage"] == {"prompt_tokens": 18, "total_tokens": 18}
    args, kwargs = tokenizer.apply_chat_template.call_args
    assert [message["role"] for message in args[0]] == ["system", "user"]
    assert "Represent the input." in str(args[0][0]["content"])
    assert [part["type"] for part in args[0][1]["content"]] == [
        "image_url" if modality == "image" else "video", "text",
    ]
    assert kwargs["add_generation_prompt"] is True
    assert kwargs["tokenize"] is False
    tokenizer.encode.assert_not_called()
    materialize.assert_awaited_once()
    assert materialize.await_args.args[0] == path
    assert materialize.await_args.args[1].order == [modality]
    assert infer.await_args.args == ("visual-embedder", "rendered checkpoint prompt", 2)
    assert infer.await_args.kwargs["lora_name"] == "adapter"
    media = infer.await_args.kwargs["media"]
    assert getattr(media, f"{modality}s")[0].data == RESOURCE_URL


@pytest.mark.parametrize("case", ["input", "audio", "pdf_as_image", "disabled", "stock", "tools"])
def test_invalid_messages_fail_before_any_media_fetch(configured_model, monkeypatch, case):
    path, _, infer, materialize = configured_model
    content = [{"type": "image_url", "image_url": {"url": RESOURCE_URL}}]
    payload = {"model": "visual-embedder", "messages": [{"role": "user", "content": content}]}
    if case == "input":
        payload["input"] = "text"
    elif case == "audio":
        content[0] = {"type": "audio_url", "audio_url": {"url": RESOURCE_URL}}
    elif case == "pdf_as_image":
        content[0]["image_url"]["url"] = "data:application/pdf;base64,JVBERg=="
    elif case == "disabled":
        (path / "gateway.json").unlink()
    elif case == "stock":
        monkeypatch.setattr(gateway_app.registry, "get_backend", lambda _model: "vllm")
    else:
        payload["tools"] = []
    client = TestClient(gateway_app.app)
    response = client.post("/v1/embeddings", json=payload)
    assert response.status_code == 400, response.text
    materialize.assert_not_awaited()
    infer.assert_not_awaited()


def test_embedding_grpc_payload_reuses_media_tensor_layout():
    media = MediaPayloads(
        images=[MediaPayload("aW1hZ2U=", "image/png", "png")],
        videos=[MediaPayload("dmlkZW8=", "video/mp4", "mp4")],
        audios=[], pdfs=[], order=["video", "image"], parameters={"video_max_frames": 4},
    )
    wire = _build_grpc_embedding_inputs("rendered", 2, lora_name="adapter", media=media)
    values = {tensor.name(): tensor for tensor in wire}

    def decode(name):
        return json.loads(deserialize_bytes_tensor(values[name]._raw_content)[0])

    assert decode("embedding_request") == {
        "input": "rendered", "pooling_params": {"dimensions": [2]}, "lora_name": "adapter",
    }
    assert decode("image") == {"data": "aW1hZ2U=", "mime_type": "image/png", "format": "png"}
    assert decode("video") == {"data": "dmlkZW8=", "mime_type": "video/mp4", "format": "mp4"}
    assert decode("media_parameters") == {
        "media_order": ["video", "image"], "image_origins": ["image"], "video_max_frames": 4,
    }


@pytest.mark.parametrize(("request_kind", "text_input"), [
    ("image", "required"), ("image", "optional"), ("image", "absent"),
    ("text", "required"), ("text", "absent"), ("text", "unknown"), ("legacy", "optional"),
])
def test_embedding_endpoint_sends_empty_text_tensor_only_for_messages_when_advertised(
    configured_model, monkeypatch, request_kind, text_input,
):
    names = {"embedding_request", "media_parameters", "image"}
    if text_input in {"required", "optional"}:
        names.add("text_input")
    if text_input == "unknown":
        names.clear()
    metadata = AsyncMock(return_value={
        "inputs": [{"name": name} for name in names],
        "outputs": [{"name": "text_output"}],
    })
    monkeypatch.setattr(gateway_app, "call_triton_embeddings", triton_client.call_triton_embeddings)
    received = []

    async def infer(requests):
        [request] = [request async for request in requests]
        wire = {item.name(): item for item in request["inputs"]}
        received.append(wire)
        if text_input == "required" and "text_input" not in wire:
            raise InferenceServerException("Missing required text_input")
        if text_input == "absent" and "text_input" in wire:
            raise InferenceServerException("Undeclared text_input")
        output = {"text_output": np.asarray([b"[0.1,0.2]"]), "num_input_tokens": np.asarray([2])}
        yield SimpleNamespace(as_numpy=output.get), None

    class Responses:
        def __init__(self, source):
            self.source = source

        def __aiter__(self):
            return self.source

        def cancel(self):
            pass

    monkeypatch.setattr(triton_client, "get_grpc_client", AsyncMock(return_value=SimpleNamespace(
        get_model_metadata=metadata,
        stream_infer=lambda requests, **_kwargs: Responses(infer(requests)),
    )))
    if request_kind == "legacy":
        payload = {"input": "text"}
    else:
        content = [{"type": "image_url", "image_url": {"url": RESOURCE_URL}}] if request_kind == "image" else "text"
        payload = {"messages": [{"role": "user", "content": content}]}

    response = TestClient(gateway_app.app).post("/v1/embeddings", json={"model": "visual-embedder", **payload})
    if text_input == "unknown":
        assert response.status_code == 502, response.text
        assert not received
        metadata.assert_awaited_once()
        return

    assert response.status_code == 200, response.text
    [wire] = received
    if request_kind != "legacy" and text_input in {"required", "optional"}:
        assert deserialize_bytes_tensor(wire["text_input"]._raw_content).tolist() == [b""]
    else:
        assert "text_input" not in wire
    request = json.loads(deserialize_bytes_tensor(wire["embedding_request"]._raw_content)[0])
    if request_kind == "legacy":
        assert request["input"] == [1, 2]
        metadata.assert_not_awaited()
    else:
        assert request["input"] == "rendered checkpoint prompt"
        metadata.assert_awaited_once()


@pytest.mark.parametrize("limits,global_limit,expected", [
    ({"video": 0}, "64", 400),
    ({"video": {"count": 1}}, "64", 400),
    ({"video": {"count": 4}}, "1", 413),
])
def test_media_count_rejected_before_any_download(configured_model, monkeypatch, limits, global_limit, expected):
    path, _tokenizer, infer, materialize = configured_model
    (path / "model.json").write_text(json.dumps({
        "runner": "pooling", "limit_mm_per_prompt": limits,
    }), encoding="utf-8")
    monkeypatch.setenv("VLLM_MULTIMODAL_MAX_MEDIA_ITEMS", global_limit)
    response = TestClient(gateway_app.app).post("/v1/embeddings", json={
        "model": "visual-embedder",
        "messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": RESOURCE_URL}},
            {"type": "video_url", "video_url": {"url": RESOURCE_URL}},
        ]}],
    })
    assert response.status_code == expected, response.text
    materialize.assert_not_awaited()
    infer.assert_not_awaited()


@pytest.mark.parametrize("names,expected", [
    ({"embedding_request", "media_parameters", "image"}, 400),
    (set(), 502),
])
def test_requires_backend_media_inputs_before_any_download(configured_model, monkeypatch, names, expected):
    _path, _tokenizer, infer, materialize = configured_model
    monkeypatch.setattr(triton_client, "_generation_capabilities",
                        AsyncMock(return_value=(names, {"text_output"})))
    response = TestClient(gateway_app.app).post("/v1/embeddings", json={
        "model": "visual-embedder",
        "messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": RESOURCE_URL}},
        ]}],
    })
    assert response.status_code == expected, response.text
    materialize.assert_not_awaited()
    infer.assert_not_awaited()
