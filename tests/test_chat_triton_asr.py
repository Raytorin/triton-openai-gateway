# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

"""Chat transcription using the registered Triton ASR profile and real wire encoding."""

import asyncio
import base64
from io import BytesIO
import json
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock
import wave

import httpx
import numpy as np
import pytest
from PIL import Image
from tritonclient.utils import deserialize_bytes_tensor

from gateway import generation, triton_client
from gateway import media_preprocessing
from gateway.app import app
from test_thinking_budget_http import ANSWER, anyio_backend, endpoint, sse


PROFILE = "speech-fixture"
ASR_MODEL = "standalone_transcriber"


def wav(seconds, *, rate=16000, channels=1):
    output = BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        writer.writeframes(b"\x00\x10" * int(seconds * rate) * channels)
    return {"type": "input_audio", "input_audio": {
        "format": "wav", "data": base64.b64encode(output.getvalue()).decode(),
    }}


def image():
    output = BytesIO()
    Image.new("RGB", (2, 2)).save(output, format="PNG")
    return {"type": "image_url", "image_url": {
        "url": "data:image/png;base64," + base64.b64encode(output.getvalue()).decode(),
    }}


def text(text):
    return {"type": "text", "text": text}


def asr_result(text):
    return SimpleNamespace(as_numpy=lambda name: np.array([text.encode()], dtype=object) if name == "texts" else None)


def configure(monkeypatch, endpoint, *, profile=PROFILE, max_clip_seconds=1, max_total_seconds=3, registry=None):
    for name in ("VLLM_MEDIA_AUDIO_MAX_SECONDS", "VLLM_MEDIA_AUDIO_ASR_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GATEWAY_AUDIO_TRANSCRIPTION_MODELS", json.dumps(registry if registry is not None else {
        PROFILE: {"backend": "triton_asr", "model": ASR_MODEL, "max_duration_seconds": max_clip_seconds},
    }))
    monkeypatch.setattr(generation.registry, "get_backend", lambda *_: "vllm_multimodal")
    path = endpoint.path / "gateway.json"
    data = json.loads(path.read_text())
    data["vllm_multimodal"] = {
        "audio_asr_profile": profile,
        "audio_max_seconds": max_total_seconds,
        "media_history_mode": "all",
        "focus_current_media": False,
    }
    path.write_text(json.dumps(data))
    infer = AsyncMock(return_value=asr_result("Recognized transcript."))
    monkeypatch.setattr(endpoint.client, "infer", infer, raising=False)
    return infer


async def chat(messages, *, stream=False):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.post("/v1/chat/completions", json={
            "model": "budget-http", "messages": messages, "stream": stream,
        }, headers={"x-request-id": "chat-asr-fixture"})


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
async def test_chat_transcribes_at_each_attachment_position_and_uses_profile_over_legacy(
    endpoint, monkeypatch, stream, caplog,
):
    infer = configure(monkeypatch, endpoint)
    monkeypatch.setenv("VLLM_MEDIA_AUDIO_ASR_MODEL", str(endpoint.path / "legacy-whisper"))
    monkeypatch.setattr(generation.logger, "propagate", True)
    caplog.set_level("INFO", logger=generation.logger.name)

    def unexpected_pipeline(_settings):
        raise AssertionError("The explicit Triton profile must bypass the Transformers pipeline")

    monkeypatch.setattr(media_preprocessing, "_get_asr_pipeline", unexpected_pipeline)
    infer.side_effect = [asr_result("Первая запись."), asr_result("Вторая запись.")]
    response = await chat([
        {"role": "user", "content": [text("first-before"), wav(0.5, rate=8000, channels=2), text("first-after")]},
        {"role": "assistant", "content": "original reply"},
        {"role": "user", "content": [text("second-before"), wav(0.25), text("second-after")]},
    ], stream=stream)

    assert response.status_code == 200, response.text
    assert infer.await_count == 2
    for call, expected_samples in zip(infer.await_args_list, [8000, 4000], strict=True):
        sent = call.kwargs
        assert sent["model_name"] == ASR_MODEL
        assert sent["request_id"].startswith("chat-asr-fixture:")
        assert sent["headers"]["x-request-id"] == "chat-asr-fixture"
        audio, lengths = sent["inputs"]
        assert (audio.name(), audio.datatype(), audio.shape()) == ("audio_batch", "FP32", [expected_samples])
        assert (lengths.name(), lengths.datatype(), lengths.shape()) == ("audio_lengths", "INT64", [1])
        assert np.frombuffer(lengths._get_content(), dtype=np.int64).tolist() == [expected_samples]
        assert np.frombuffer(audio._get_content(), dtype=np.float32).any()
        assert [output.name() for output in sent["outputs"]] == ["texts"]

    assert len(endpoint.client.records) == 1
    prompt = endpoint.client.records[0]["prompt"]
    ordered_text = ["first-before", "Первая запись.", "first-after", "original reply",
                    "second-before", "Вторая запись.", "second-after"]
    positions = [prompt.index(value) for value in ordered_text]
    assert positions == sorted(positions)
    assert {record.audio_count for record in caplog.records if getattr(record, "event", None) == "chat.routed"} == {2}
    if stream:
        packets = sse(response)
        assert "".join(packet["choices"][0]["delta"].get("content", "") for packet in packets) == ANSWER
        assert packets[-1]["choices"][0]["finish_reason"] == "stop"
        assert "data: [DONE]" in response.text
    else:
        assert response.json()["choices"][0]["message"]["content"] == ANSWER


@pytest.mark.anyio
async def test_chat_keeps_image_on_native_wire_when_audio_transcription_is_empty(endpoint, monkeypatch):
    infer = configure(monkeypatch, endpoint)
    infer.return_value = asr_result("")
    monkeypatch.setattr(generation, "validate_vision", lambda *_args, **_kwargs: None)
    wires = []
    stream_infer = endpoint.client.stream_infer

    def capture(requests, **kwargs):
        async def record_requests():
            async for wire in requests:
                wires.append({item.name(): item for item in wire["inputs"]})
                yield wire

        return stream_infer(record_requests(), **kwargs)

    monkeypatch.setattr(endpoint.client, "stream_infer", capture)
    visual = image()
    response = await chat([{"role": "user", "content": [text("Describe this."), wav(0.25), visual]}])

    assert response.status_code == 200, response.text
    infer.assert_awaited_once()
    assert len(wires) == 1
    wire, = wires
    assert "audio" not in wire
    image_payload, = deserialize_bytes_tensor(wire["image"]._get_content())
    assert json.loads(image_payload)["data"] == visual["image_url"]["url"].split(",", 1)[1]
    assert "[Audio transcript: no speech recognized]" in endpoint.client.records[0]["prompt"]


@pytest.mark.anyio
@pytest.mark.parametrize("registry", [{}, {PROFILE: {"model": "/fixtures/whisper"}}], ids=["missing", "wrong-backend"])
async def test_unusable_chat_asr_profile_returns_503_without_falling_back(endpoint, monkeypatch, registry):
    infer = configure(monkeypatch, endpoint, registry=registry)
    response = await chat([{"role": "user", "content": [text("Summarize this."), wav(0.25)]}])

    assert response.status_code == 503, response.text
    assert response.json()["error"]["type"] == "server_error"
    infer.assert_not_awaited()
    assert endpoint.client.records == []


@pytest.mark.anyio
@pytest.mark.parametrize(("max_clip", "max_total", "clip_durations"), [
    (1, 3, [0.25, 1.1]),
    (1, 1, [0.6, 0.6]),
], ids=["per-clip", "aggregate"])
async def test_chat_asr_duration_limit_rejects_before_any_inference(endpoint, monkeypatch, max_clip, max_total, clip_durations):
    infer = configure(monkeypatch, endpoint, max_clip_seconds=max_clip, max_total_seconds=max_total)
    response = await chat([{"role": "user", "content": [text("Summarize this."), *map(wav, clip_durations)]}], stream=True)

    assert response.status_code == 413, response.text
    assert response.headers["content-type"].startswith("application/json")
    infer.assert_not_awaited()
    assert endpoint.client.records == []


@pytest.mark.anyio
async def test_malformed_asr_output_returns_502_before_chat_generation(endpoint, monkeypatch):
    infer = configure(monkeypatch, endpoint)
    infer.return_value = SimpleNamespace(as_numpy=lambda _: np.array([b"\xff"], dtype=object))
    response = await chat([{"role": "user", "content": [text("Summarize this."), wav(0.25)]}], stream=True)

    assert response.status_code == 502, response.text
    assert response.headers["content-type"].startswith("application/json")
    infer.assert_awaited_once()
    assert endpoint.client.records == []


@pytest.mark.anyio
async def test_client_disconnect_cancels_triton_asr(endpoint, monkeypatch):
    import grpc
    from tritonclient.grpc import service_pb2_grpc
    from tritonclient.grpc.aio import InferenceServerClient

    configure(monkeypatch, endpoint)
    arrived = asyncio.Event()
    cancelled = asyncio.Event()

    class ASR(service_pb2_grpc.GRPCInferenceServiceServicer):
        async def ModelInfer(self, request, context):
            assert request.model_name == ASR_MODEL
            arrived.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                raise

    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("Unix-domain sockets unavailable")
    socket_path = endpoint.path / "asr.sock"
    with socket.socket(socket.AF_UNIX) as probe:
        try:
            probe.bind(str(socket_path))
        except PermissionError:
            pytest.skip("Unix-domain socket binding is restricted")
    socket_path.unlink()
    target = f"unix:{socket_path}"
    server = grpc.aio.server()
    service_pb2_grpc.add_GRPCInferenceServiceServicer_to_server(ASR(), server)
    assert server.add_insecure_port(target)
    await server.start()
    try:
        async with InferenceServerClient(target) as client:
            monkeypatch.setattr(triton_client, "get_grpc_client", AsyncMock(return_value=client))
            route = "/v1/chat/completions"
            scope = {
                "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                "http_version": "1.1", "scheme": "http", "method": "POST", "path": route,
                "raw_path": route.encode(), "query_string": b"", "root_path": "",
                "headers": [(b"content-type", b"application/json")],
                "client": ("127.0.0.1", 1234), "server": ("127.0.0.1", 80),
            }
            body = json.dumps({
                "model": "budget-http", "stream": True, "messages": [{"role": "user", "content": [wav(0.25)]}],
            }).encode()
            received_request = False
            statuses = []

            async def receive():
                nonlocal received_request
                if not received_request:
                    received_request = True
                    return {"type": "http.request", "body": body, "more_body": False}
                await arrived.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                if message["type"] == "http.response.start":
                    statuses.append(message["status"])

            await asyncio.wait_for(app(scope, receive, send), timeout=5)
            await asyncio.wait_for(cancelled.wait(), timeout=2)
    finally:
        await server.stop(grace=0)

    assert statuses == [499]
    assert endpoint.client.records == []
