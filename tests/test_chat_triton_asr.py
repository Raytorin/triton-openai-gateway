# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

"""Chat transcription using the registered Triton ASR profile and real wire encoding."""

import asyncio
import base64
from fractions import Fraction
from io import BytesIO
import json
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
import wave

import av
import httpx
import numpy as np
import pytest
from PIL import Image
from tritonclient.utils import deserialize_bytes_tensor

from gateway import generation, triton_client, vllm_media
from gateway import media_preprocessing
from gateway.app import app
from gateway.generation_timeouts import GenerationTimeout
from test_thinking_budget_http import ANSWER, anyio_backend, endpoint, sse


PROFILE = "speech-fixture"
ASR_MODEL = "standalone_transcriber"
VIDEO_TRANSCRIPT = "[Video 1 audio transcript]"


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


def video_bytes(seconds=0.3, *, has_audio=True):
    output = BytesIO()
    with av.open(output, mode="w", format="mp4") as container:
        visual = container.add_stream("mpeg4", rate=10)
        visual.width = visual.height = 64
        visual.pix_fmt = "yuv420p"
        if has_audio:
            rate = 48000
            track = container.add_stream("aac", rate=rate)
            track.layout = "stereo"
        pixels = np.zeros((64, 64, 3), dtype=np.uint8)
        for _ in range(max(1, int(seconds * 10))):
            container.mux(visual.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        container.mux(visual.encode())
        if has_audio:
            phase = np.arange(round(seconds * rate)) * (2 * np.pi * 440 / rate)
            tone = (0.125 * np.sin(phase)).astype(np.float32)
            frame = av.AudioFrame.from_ndarray(np.stack((tone, tone)), format="fltp", layout="stereo")
            frame.sample_rate = rate
            frame.time_base = Fraction(1, rate)
            frame.pts = 0
            container.mux(track.encode(frame))
            container.mux(track.encode())
    return output.getvalue()


def video(url):
    return {"type": "video_url", "video_url": {"url": url}}


def video_data_uri(data):
    return "data:video/mp4;base64," + base64.b64encode(data).decode("ascii")


def text(text):
    return {"type": "text", "text": text}


def asr_result(text):
    return SimpleNamespace(as_numpy=lambda name: np.array([text.encode()], dtype=object) if name == "texts" else None)


def configure(monkeypatch, endpoint, *, profile=PROFILE, max_clip_seconds=1, max_total_seconds=3, registry=None,
              video_audio_transcription=None):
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
    if video_audio_transcription is not None:
        data["vllm_multimodal"]["video_audio_transcription"] = video_audio_transcription
    path.write_text(json.dumps(data))
    infer = AsyncMock(return_value=asr_result("Recognized transcript."))
    monkeypatch.setattr(endpoint.client, "infer", infer, raising=False)
    return infer


def enable_video_context_probe(endpoint, *, video_limit=1):
    model_path = endpoint.path / "model.json"
    model = json.loads(model_path.read_text())
    model.update(model=str(endpoint.path), limit_mm_per_prompt={"video": video_limit})
    model_path.write_text(json.dumps(model))

    config_path = endpoint.path / "config.json"
    config = json.loads(config_path.read_text())
    config["vision_config"] = {"patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2}
    config_path.write_text(json.dumps(config))
    (endpoint.path / "video_preprocessor_config.json").write_text(json.dumps({
        "video_processor_type": "Qwen3VLVideoProcessor",
        "size": {"shortest_edge": 131072, "longest_edge": 786432},
    }))


def capture_wires(monkeypatch, endpoint):
    wires = []
    stream_infer = endpoint.client.stream_infer

    def capture(requests, **kwargs):
        async def record_requests():
            async for wire in requests:
                wires.append({item.name(): item for item in wire["inputs"]})
                yield wire

        return stream_infer(record_requests(), **kwargs)

    monkeypatch.setattr(endpoint.client, "stream_infer", capture)
    return wires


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
    wires = capture_wires(monkeypatch, endpoint)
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
@pytest.mark.parametrize("remote", [False, True], ids=["inline", "remote"])
async def test_chat_transcribes_video_sound_and_preserves_native_video(endpoint, monkeypatch, remote):
    infer = configure(monkeypatch, endpoint, video_audio_transcription=True)
    enable_video_context_probe(endpoint)
    wires = capture_wires(monkeypatch, endpoint)
    clip = video_bytes()
    video_url = "https://media.example/clip.mp4" if remote else video_data_uri(clip)

    def download(source, destination, _settings):
        assert source == video_url
        destination.write_bytes(clip)

    download_mock = Mock(side_effect=download)
    monkeypatch.setattr(media_preprocessing, "_download_remote_media", download_mock)
    response = await chat([{"role": "user", "content": [
        text("before-clip"), video(video_url), text("after-clip"),
    ]}], stream=remote)

    assert response.status_code == 200, response.text
    infer.assert_awaited_once()
    assert infer.await_args.kwargs["model_name"] == ASR_MODEL
    audio, lengths = infer.await_args.kwargs["inputs"]
    assert (audio.name(), audio.datatype()) == ("audio_batch", "FP32")
    count, = np.frombuffer(lengths._get_content(), dtype=np.int64).tolist()
    assert 4700 <= count <= 4900
    assert audio.shape() == [count]
    assert np.frombuffer(audio._get_content(), dtype=np.float32).any()

    wire, = wires
    assert "audio" not in wire
    envelope, = deserialize_bytes_tensor(wire["video"]._get_content())
    assert base64.b64decode(json.loads(envelope)["data"]) == clip
    media_parameters, = deserialize_bytes_tensor(wire["media_parameters"]._get_content())
    assert json.loads(media_parameters)["media_order"] == ["video"]
    prompt = endpoint.client.records[0]["prompt"]
    ordinals = [prompt.index(value) for value in (
        "before-clip", "<|video_pad|>", VIDEO_TRANSCRIPT, "Recognized transcript.", "after-clip",
    )]
    assert sorted(ordinals) == ordinals
    assert download_mock.call_count == int(remote)
    if remote:
        packets = sse(response)
        assert "".join(packet["choices"][0]["delta"].get("content", "") for packet in packets) == ANSWER
        assert packets[-1]["choices"][0]["finish_reason"] == "stop"
    else:
        assert response.json()["choices"][0]["message"]["content"] == ANSWER


@pytest.mark.anyio
@pytest.mark.parametrize(("enabled", "has_audio"), [(True, False), (None, True)], ids=["silent", "opt-out"])
async def test_chat_accepts_video_without_using_asr(endpoint, monkeypatch, enabled, has_audio):
    infer = configure(monkeypatch, endpoint, video_audio_transcription=enabled)
    wires = capture_wires(monkeypatch, endpoint)
    clip = video_bytes(has_audio=has_audio)
    response = await chat([{"role": "user", "content": [text("Describe the clip."), video(video_data_uri(clip))]}])

    assert response.status_code == 200, response.text
    infer.assert_not_awaited()
    assert "<|video_pad|>" in endpoint.client.records[0]["prompt"]
    assert VIDEO_TRANSCRIPT not in endpoint.client.records[0]["prompt"]
    wire, = wires
    envelope, = deserialize_bytes_tensor(wire["video"]._get_content())
    assert base64.b64decode(json.loads(envelope)["data"]) == clip


@pytest.mark.anyio
@pytest.mark.parametrize("attach_latest", [False, True], ids=["text-followup", "new-video"])
async def test_chat_transcribes_only_video_from_latest_user_turn(endpoint, monkeypatch, attach_latest):
    infer = configure(monkeypatch, endpoint, video_audio_transcription=True)
    enable_video_context_probe(endpoint, video_limit=2)
    wires = capture_wires(monkeypatch, endpoint)
    history = video_bytes(0.55)
    current = video_bytes(0.3)
    latest = [text("Follow-up question.")]
    if attach_latest:
        latest.append(video(video_data_uri(current)))
    response = await chat([
        {"role": "user", "content": [text("Earlier context."), video(video_data_uri(history))]},
        {"role": "assistant", "content": "Earlier response."},
        {"role": "user", "content": latest},
    ])

    assert response.status_code == 200, response.text
    assert infer.await_count == int(attach_latest)
    prompt = endpoint.client.records[0]["prompt"]
    assert prompt.count(VIDEO_TRANSCRIPT) == int(attach_latest)
    if attach_latest:
        assert 4700 <= infer.await_args.kwargs["inputs"][0].shape()[0] <= 4900
        assert prompt.index("Follow-up question.") < prompt.index(VIDEO_TRANSCRIPT)
    wire, = wires
    envelopes = deserialize_bytes_tensor(wire["video"]._get_content())
    actual = [base64.b64decode(json.loads(payload)["data"]) for payload in envelopes]
    assert actual == ([history, current] if attach_latest else [history])


@pytest.mark.anyio
async def test_chat_video_frame_fallback_uses_original_visual_instruction(endpoint, monkeypatch):
    infer = configure(monkeypatch, endpoint, video_audio_transcription=True)
    monkeypatch.setattr(generation.registry, "get_backend", lambda *_: "vllm")
    monkeypatch.setenv("VLLM_MEDIA_VIDEO_MAX_FRAMES", "1")
    wires = capture_wires(monkeypatch, endpoint)
    instruction = "Describe the colors on screen."
    response = await chat([{"role": "user", "content": [
        text(instruction), video(video_data_uri(video_bytes())),
    ]}])

    assert response.status_code == 200, response.text
    infer.assert_awaited_once()
    visual_wire, final_wire = wires
    assert "image" in visual_wire and "video" not in visual_wire
    assert not {"image", "video", "audio"} & final_wire.keys()
    visual_prompt, final_prompt = [call["prompt"] for call in endpoint.client.records]
    assert f"User request: {instruction}" in visual_prompt
    assert VIDEO_TRANSCRIPT not in visual_prompt
    assert "Recognized transcript." not in visual_prompt
    assert final_prompt.count(VIDEO_TRANSCRIPT) == 1
    assert final_prompt.count("Recognized transcript.") == 1
    assert response.json()["choices"][0]["message"]["content"] == ANSWER


@pytest.mark.anyio
async def test_video_audio_is_split_by_asr_profile_and_transcript_keeps_segment_order(endpoint, monkeypatch):
    infer = configure(monkeypatch, endpoint, video_audio_transcription=True,
                      max_clip_seconds=1, max_total_seconds=2)
    infer.side_effect = [asr_result("First segment."), asr_result("Second segment.")]
    clip = video_bytes(1.5)
    response = await chat([{"role": "user", "content": [video(video_data_uri(clip))]}])

    assert response.status_code == 200, response.text
    assert infer.await_count == 2
    first, second = [call.kwargs["inputs"][0].shape()[0] for call in infer.await_args_list]
    assert max(first, second) <= 16000 and 23900 <= first + second <= 24100
    prompt = endpoint.client.records[0]["prompt"]
    assert prompt.count(VIDEO_TRANSCRIPT) == 1
    assert prompt.index(VIDEO_TRANSCRIPT) < prompt.index("First segment.") < prompt.index("Second segment.")


@pytest.mark.anyio
async def test_video_audio_just_over_clip_limit_avoids_a_too_short_tail(endpoint, monkeypatch):
    infer = configure(monkeypatch, endpoint, video_audio_transcription=True,
                      max_clip_seconds=1, max_total_seconds=2)
    samples = np.arange(16001, dtype=np.float32) / 16001
    monkeypatch.setattr(vllm_media, "decode_audio", lambda *_args, **_kwargs: samples)
    clips = []

    async def transcribe(*, inputs, **_kwargs):
        pcm = np.frombuffer(inputs[0]._get_content(), dtype=np.float32)
        if pcm.size < 320:  # GigaAM's frontend window (n_fft).
            raise ValueError("ASR clip is shorter than the frontend window")
        clips.append(pcm)
        return asr_result(f"Segment {len(clips)}.")

    infer.side_effect = transcribe
    response = await chat([{"role": "user", "content": [video(video_data_uri(video_bytes()))]}])

    assert response.status_code == 200, response.text
    assert len(clips) == 2
    assert all(320 <= clip.size <= 16000 for clip in clips)
    np.testing.assert_array_equal(np.concatenate(clips), samples)
    prompt = endpoint.client.records[0]["prompt"]
    assert prompt.index("Segment 1.") < prompt.index("Segment 2.")


@pytest.mark.anyio
@pytest.mark.parametrize(("duration", "attach_audio"), [(1.5, False), (0.75, True)],
                         ids=["video-alone", "combined-audio"])
async def test_video_audio_counts_against_shared_audio_duration_before_any_inference(
    endpoint, monkeypatch, duration, attach_audio,
):
    infer = configure(monkeypatch, endpoint, video_audio_transcription=True,
                      max_clip_seconds=1, max_total_seconds=1)
    content = [video(video_data_uri(video_bytes(duration)))]
    if attach_audio:
        content.insert(0, wav(0.35))
    response = await chat([{"role": "user", "content": content}], stream=True)

    assert response.status_code == 413, response.text
    assert response.headers["content-type"].startswith("application/json")
    infer.assert_not_awaited()
    assert endpoint.client.records == []


@pytest.mark.anyio
async def test_inline_video_audio_respects_per_file_limit_before_inference(endpoint, monkeypatch):
    infer = configure(monkeypatch, endpoint, video_audio_transcription=True)
    clip = video_bytes()
    monkeypatch.setenv("VLLM_MULTIMODAL_MAX_MEDIA_BYTES", str(len(clip) - 1))
    response = await chat([{"role": "user", "content": [video(video_data_uri(clip))]}])

    assert response.status_code == 413, response.text
    infer.assert_not_awaited()
    assert endpoint.client.records == []


@pytest.mark.anyio
async def test_video_asr_timeout_fails_before_chat_generation_and_sse_headers(endpoint, monkeypatch):
    infer = configure(monkeypatch, endpoint, video_audio_transcription=True)
    infer.side_effect = GenerationTimeout("request_timeout")
    response = await chat([{"role": "user", "content": [video(video_data_uri(video_bytes()))]}], stream=True)

    assert response.status_code == 504, response.text
    assert response.json()["error"]["code"] == "generation_timeout"
    infer.assert_awaited_once()
    assert endpoint.client.records == []


@pytest.mark.anyio
async def test_video_asr_stage_deadline_cancels_inference(endpoint, monkeypatch):
    infer = configure(monkeypatch, endpoint, video_audio_transcription=True)
    monkeypatch.setattr(vllm_media, "REQUEST_TIMEOUT_SECONDS", 0.2)
    cancelled = asyncio.Event()

    async def stall(**_kwargs):
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    infer.side_effect = stall
    messages = [{"role": "user", "content": [video(video_data_uri(video_bytes()))]}]
    response = await asyncio.wait_for(chat(messages, stream=True), timeout=2)

    assert response.status_code == 504, response.text
    assert response.json()["error"]["code"] == "generation_timeout"
    infer.assert_awaited_once()
    assert cancelled.is_set()
    assert endpoint.client.records == []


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
