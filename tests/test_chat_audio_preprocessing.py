# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
from dataclasses import replace
from io import BytesIO
import json
from threading import Event
import wave

import httpx
import pytest

from gateway import media_preprocessing as mp
from gateway import vllm_media as vm
from gateway.app import app
from gateway.multimodal import MediaPayload, MediaPayloads
from test_thinking_budget_http import endpoint


def audio(seconds):
    output = BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes(b"\x00\x00" * int(seconds * 16000))
    return MediaPayload(base64.b64encode(output.getvalue()).decode(), "audio/wav", "wav")


def settings(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_MEDIA_AUDIO_ASR_MODEL", "fixture-asr")
    monkeypatch.setenv("VLLM_MEDIA_AUDIO_MAX_SECONDS", "1")
    return replace(mp.load_vllm_media_settings(tmp_path), temp_dir=tmp_path)


async def prepare(tmp_path, settings, audios, images=()):
    media = MediaPayloads(list(images), [], audios, [], ["audio"] * len(audios) + ["image"] * len(images))
    return await vm.prepare_vllm_media_conversation(
        "fixture", tmp_path, None, [{"role": "user", "content": "Summarize the recording."}],
        media, {}, settings=settings,
    )


@pytest.mark.parametrize("mixed_media", [False, True])
def test_aggregate_decoded_audio_limit_rejects_before_any_inference(monkeypatch, tmp_path, mixed_media):
    loaded = settings(monkeypatch, tmp_path)
    images = [MediaPayload("image fixture", "image/png")] if mixed_media else []

    def unexpected(*args, **kwargs):
        pytest.fail("over-limit audio reached inference or mixed-media preprocessing")

    monkeypatch.setattr(vm, "_transcribe_audio", unexpected)
    monkeypatch.setattr(vm, "_image_payload_to_item", unexpected)

    with pytest.raises(mp.VllmMediaProcessingError) as caught:
        asyncio.run(prepare(tmp_path, loaded, [audio(0.6), audio(0.6)], images))
    assert caught.value.status_code == 413
    assert "total audio duration" in caught.value.detail.lower()


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
async def test_audio_duration_limit_returns_json_413_from_chat(endpoint, monkeypatch, stream):
    monkeypatch.setenv("VLLM_MEDIA_AUDIO_ASR_MODEL", "fixture-asr")
    monkeypatch.setenv("VLLM_MEDIA_AUDIO_MAX_SECONDS", "1")
    monkeypatch.setattr(vm, "_transcribe_audio", lambda *_: pytest.fail("audio reached ASR"))
    clip = audio(0.6).data
    body = {
        "model": "budget-http",
        "stream": stream,
        "messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"format": "wav", "data": clip}},
            {"type": "input_audio", "input_audio": {"format": "wav", "data": clip}},
        ]}],
    }

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/chat/completions", json=body)

    assert response.status_code == 413, response.text
    assert "application/json" in response.headers["content-type"]
    assert "Total audio duration" in response.json()["error"]["message"]
    assert endpoint.client.records == []


@pytest.mark.anyio
@pytest.mark.parametrize("policy", [
    {"reset_history_on_new_media": True},
    {"focus_current_media": True, "media_history_max_tokens": 1},
])
async def test_audio_duration_ignores_history_dropped_before_preprocessing(endpoint, monkeypatch, policy):
    monkeypatch.setenv("VLLM_MEDIA_AUDIO_ASR_MODEL", "fixture-asr")
    monkeypatch.setenv("VLLM_MEDIA_AUDIO_MAX_SECONDS", "1")
    config = endpoint.path / "gateway.json"
    values = json.loads(config.read_text())
    values["multimodal"] = {"media_history_mode": "all", **policy}
    config.write_text(json.dumps(values))
    sample_counts = []

    def transcribe(samples, _settings):
        sample_counts.append(samples.size)
        return "Transcript of the current attachment."

    monkeypatch.setattr(vm, "_transcribe_audio", transcribe)
    messages = [
        {"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"format": "wav", "data": audio(0.8).data}},
        ]},
        {"role": "assistant", "content": "Previous recording."},
        {"role": "user", "content": [
            {"type": "text", "text": "Summarize the current recording."},
            {"type": "input_audio", "input_audio": {"format": "wav", "data": audio(0.6).data}},
        ]},
    ]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/chat/completions", json={"model": "budget-http", "messages": messages})

    assert response.status_code == 200, response.text
    assert sample_counts == [9600]
    assert len(endpoint.client.records) == 1


def test_audio_limit_is_inclusive_and_preserves_compatible_ctc_pipeline(monkeypatch, tmp_path):
    loaded = settings(monkeypatch, tmp_path)
    calls = []

    def transcribe(audio, **kwargs):
        assert audio["sampling_rate"] == 16000
        assert dict(kwargs) == {"chunk_length_s": 30.0, "stride_length_s": 5.0}
        calls.append(audio["raw"].size)
        return {"text": "A valid transcript"}

    monkeypatch.setattr(mp, "_get_asr_pipeline", lambda _: transcribe)
    prepared = asyncio.run(prepare(tmp_path, loaded, [audio(0.4), audio(0.6)]))
    assert calls == [6400, 9600]
    assert "A valid transcript" in prepared[-1]["content"]


def test_audio_fallback_limit_is_clamped_by_native_hard_cap(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_MULTIMODAL_MAX_AUDIO_SECONDS", "10")
    (tmp_path / "gateway.json").write_text('{"vllm_multimodal": {"audio_max_seconds": 4}}')
    assert mp.load_vllm_media_settings(tmp_path).audio_max_seconds == 4
    monkeypatch.setenv("VLLM_MEDIA_AUDIO_MAX_SECONDS", "20")
    assert mp.load_vllm_media_settings(tmp_path).audio_max_seconds == 10


def test_whisper_request_stops_at_its_next_generation_checkpoint(monkeypatch, tmp_path):
    loaded = settings(monkeypatch, tmp_path)
    entered_pipeline = Event()
    resume_pipeline = Event()
    stopped_inside_pipeline = Event()

    class Whisper:
        type = "seq2seq_whisper"

        def __call__(self, audio, *, generate_kwargs, **kwargs):
            entered_pipeline.set()
            assert resume_pipeline.wait(5)
            stop_on_cancel, = generate_kwargs["stopping_criteria"]
            try:
                stop_on_cancel(None, None)
            except asyncio.CancelledError:
                stopped_inside_pipeline.set()
                raise
            return {"text": "A transcript that should be cancelled"}

    monkeypatch.setattr(mp, "_get_asr_pipeline", lambda _: Whisper())

    async def exercise():
        task = asyncio.create_task(prepare(tmp_path, loaded, [audio(0.25)]))
        try:
            assert await asyncio.to_thread(entered_pipeline.wait, 2)
            task.cancel()
            await asyncio.sleep(0)
        finally:
            resume_pipeline.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
        assert stopped_inside_pipeline.is_set()

    asyncio.run(exercise())


def test_audio_cancellation_drains_asr_before_removing_temporary_files(monkeypatch, tmp_path):
    loaded = settings(monkeypatch, tmp_path)
    asr_started = Event()
    asr_can_finish = Event()
    temp_paths = []
    materialize = mp._materialize_payload

    def track_path(*args, **kwargs):
        path = materialize(*args, **kwargs)
        temp_paths.append(path)
        return path

    def block_in_asr(*args, **kwargs):
        asr_started.set()
        assert asr_can_finish.wait(5)
        assert temp_paths[0].exists()
        return "A short transcript"

    monkeypatch.setattr(mp, "_materialize_payload", track_path)
    monkeypatch.setattr(vm, "_transcribe_audio", block_in_asr)

    async def exercise():
        task = asyncio.create_task(prepare(tmp_path, loaded, [audio(0.25)]))
        try:
            assert await asyncio.to_thread(asr_started.wait, 2)
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=0.05)
            assert not done
            assert temp_paths[0].exists()
        finally:
            asr_can_finish.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
        assert not temp_paths[0].exists()

    asyncio.run(exercise())
