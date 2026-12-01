# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from threading import Event
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from gateway.app import app


PATH = "/v1/audio/transcriptions"
MODEL = "openai/whisper-large"
UPLOAD = ("clip.wav", b"audio recording", "audio/wav")
SEGMENT = {
    "text": "Hello world!",
    "start": 0.125,
    "end": 1.5,
    "seek": 8,
    "tokens": [50364, 2425, 1002, 0, 50439],
    "temperature": 0.25,
    "avg_logprob": -0.35,
    "compression_ratio": 1.125,
    "no_speech_prob": 0.012,
}
WORDS = [
    {"word": "Hello", "start": 0.125, "end": 0.85},
    {"word": "world!", "start": 0.85, "end": 1.5},
]


def test_audio_transcriptions_requires_multipart():
    response = TestClient(app).post(PATH, json={"model": MODEL, "file": "clip.wav"})

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


@pytest.fixture
def audio_client(monkeypatch):
    from gateway import audio_transcriptions

    monkeypatch.setenv("GATEWAY_AUDIO_TRANSCRIPTION_MODELS", json.dumps({
        MODEL: {"model": "/models/whisper", "device": "cpu"},
    }))
    observed = []

    def transcribe(file, profile, **options):
        observed.append((file.read(), profile, options))
        timestamps = options["timestamps"]
        segments = (SimpleNamespace(**SEGMENT),) if timestamps in {"segment", "both"} else None
        words = (
            tuple(SimpleNamespace(text=item["word"], start=item["start"], end=item["end"]) for item in WORDS)
            if timestamps in {"word", "both"} else None
        )
        return SimpleNamespace(
            text="Hello world!", duration=1.6, language="en",
            chunks=words if timestamps == "word" else (SimpleNamespace(text="Hello world!", start=0.125, end=1.5),),
            segments=segments, words=words,
        )

    monkeypatch.setattr(audio_transcriptions, "transcribe", transcribe)
    return TestClient(app), observed


def test_audio_transcription_reads_upload_and_forwards_controls(audio_client):
    client, observed = audio_client
    response = client.post(PATH, data={
        "model": MODEL, "language": "EN", "prompt": " NHS ", "temperature": "0.3",
    }, files={"file": UPLOAD})

    assert response.status_code == 200
    assert response.json() == {"text": "Hello world!"}
    assert len(observed) == 1
    media, profile, options = observed[0]
    assert media == b"audio recording"
    assert profile.model == "/models/whisper"
    assert options == {
        "language": "en", "prompt": " NHS ", "temperature": 0.3, "timestamps": None,
    }


@pytest.mark.parametrize(("granularities", "mode", "timestamps"), [
    (None, "segment", {"segments": [{"id": 0, **SEGMENT}]}),
    (["segment"], "segment", {"segments": [{"id": 0, **SEGMENT}]}),
    (["word"], "word", {"words": WORDS}),
    (["word", "segment"], "both", {"words": WORDS, "segments": [{"id": 0, **SEGMENT}]}),
    (["segment", "word"], "both", {"words": WORDS, "segments": [{"id": 0, **SEGMENT}]}),
])
def test_audio_transcription_verbose_uses_backend_timestamps_and_diagnostics(audio_client, granularities, mode, timestamps):
    client, observed = audio_client
    fields = {"model": MODEL, "response_format": "verbose_json"}
    if granularities is not None:
        fields["timestamp_granularities[]"] = granularities
    response = client.post(PATH, data=fields, files={"file": UPLOAD})

    assert response.status_code == 200
    assert response.json() == {
        "text": "Hello world!", "duration": 1.6, "language": "en",
        "usage": {"type": "duration", "seconds": 1.6},
        **timestamps,
    }
    assert len(observed) == 1 and observed[0][2]["timestamps"] == mode


def test_audio_transcription_does_not_invent_segment_diagnostics(audio_client, monkeypatch):
    client, _ = audio_client
    monkeypatch.setattr(
        "gateway.audio_transcriptions.transcribe",
        lambda *args, **kwargs: SimpleNamespace(
            text="Hello world!", duration=1.6, language="en",
            chunks=(SimpleNamespace(text="Hello world!", start=0.125, end=1.5),),
            segments=None, words=None,
        ),
    )

    response = client.post(PATH, data={"model": MODEL, "response_format": "verbose_json"}, files={"file": UPLOAD})

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "server_error"


def test_audio_transcription_openapi_describes_repeated_timestamp_fields():
    operation = app.openapi()["paths"][PATH]["post"]
    schema = operation["requestBody"]["content"]["multipart/form-data"]["schema"]
    granularities = schema["properties"]["timestamp_granularities[]"]
    assert granularities["type"] == "array"
    assert set(granularities["items"]["enum"]) == {"segment", "word"}


def test_audio_transcription_verbose_accepts_silence_without_detected_language(audio_client, monkeypatch):
    client, _ = audio_client
    monkeypatch.setattr(
        "gateway.audio_transcriptions.transcribe",
        lambda *args, **kwargs: SimpleNamespace(text="", duration=1.6, language=None, chunks=(), segments=(), words=None),
    )

    response = client.post(PATH, data={"model": MODEL, "response_format": "verbose_json"}, files={"file": UPLOAD})

    assert response.status_code == 200
    assert response.json() == {
        "text": "", "duration": 1.6, "language": "unknown", "segments": [],
        "usage": {"type": "duration", "seconds": 1.6},
    }


@pytest.mark.parametrize(("format_name", "content_type", "text", "timestamps"), [
    ("text", "text/plain", "Hello world!", None),
    ("srt", "application/x-subrip", "1\n00:00:00,125 --> 00:00:01,500\nHello world!\n", "segment"),
    ("vtt", "text/vtt", "WEBVTT\n\n00:00:00.125 --> 00:00:01.500\nHello world!\n", "segment"),
])
def test_audio_transcription_text_and_subtitle_formats(audio_client, format_name, content_type, text, timestamps):
    client, observed = audio_client
    response = client.post(PATH, data={"model": MODEL, "response_format": format_name}, files={"file": UPLOAD})

    assert response.status_code == 200
    assert response.headers["content-type"].split(";")[0] == content_type
    assert response.text == text
    assert observed[0][2]["timestamps"] == timestamps


@pytest.mark.parametrize(("fields", "param"), [
    ({}, "model"),
    ({"model": " "}, "model"),
    ({"model": [MODEL, MODEL]}, "model"),
    ({"model": MODEL, "stream": "true"}, "stream"),
    ({"model": MODEL, "stream": "maybe"}, "stream"),
    ({"model": MODEL, "language": "English"}, "language"),
    ({"model": MODEL, "temperature": "nan"}, "temperature"),
    ({"model": MODEL, "temperature": "1.001"}, "temperature"),
    ({"model": MODEL, "response_format": "diarized_json"}, "response_format"),
    ({"model": MODEL, "include[]": "logprobs"}, "include[]"),
    ({"model": MODEL, "timestamp_granularities[]": "word"}, "timestamp_granularities[]"),
    ({"model": MODEL, "response_format": "verbose_json", "timestamp_granularities[]": ["word", "word"]},
     "timestamp_granularities[]"),
    ({"model": MODEL, "response_format": "verbose_json", "timestamp_granularities[]": ["word", "sentence"]},
     "timestamp_granularities[]"),
])
def test_audio_transcription_rejects_invalid_controls_before_dispatch(audio_client, fields, param):
    client, observed = audio_client
    response = client.post(PATH, data=fields, files={"file": UPLOAD})

    assert response.status_code == 400
    assert response.json()["error"]["param"] == param
    assert observed == []


@pytest.mark.parametrize(("field", "param"), [("prompt", "prompt"), ("language", None)])
def test_audio_transcription_reports_oversized_prompt_as_bad_parameter(audio_client, field, param):
    client, observed = audio_client
    response = client.post(PATH, data={"model": MODEL, field: "x" * 9000}, files={"file": UPLOAD})

    assert response.status_code == 400
    assert response.json()["error"]["param"] == param
    assert observed == []


def test_audio_transcription_accepts_explicit_stream_false(audio_client):
    client, _ = audio_client
    response = client.post(PATH, data={"model": MODEL, "stream": "false"}, files={"file": UPLOAD})

    assert response.status_code == 200


@pytest.mark.parametrize("files", [
    {"other": UPLOAD},
    {"file": ("empty.wav", b"", "audio/wav")},
    [("file", UPLOAD), ("file", UPLOAD)],
    [("file", (None, "unexpected text field")), ("file", UPLOAD)],
])
def test_audio_transcription_rejects_missing_empty_or_duplicate_upload(audio_client, files):
    client, observed = audio_client
    response = client.post(PATH, data={"model": MODEL}, files=files)

    assert response.status_code == 400
    assert observed == []


def test_audio_transcription_rejects_upload_larger_than_25_mib(audio_client):
    client, observed = audio_client
    response = client.post(PATH, data={"model": MODEL}, files={
        "file": ("large.wav", b"0" * (25 * 1024 * 1024 + 1), "audio/wav"),
    })

    assert response.status_code == 413
    assert response.json()["error"]["param"] == "file"
    assert observed == []


def test_audio_transcription_never_loads_an_unconfigured_model(audio_client):
    client, observed = audio_client
    response = client.post(PATH, data={"model": "unknown"}, files={"file": UPLOAD})

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"
    assert observed == []


def test_audio_transcription_sanitizes_backend_failure(audio_client, monkeypatch):
    from gateway import audio_transcriptions

    def fail(*args, **kwargs):
        raise RuntimeError("unexpected diagnostics")

    monkeypatch.setattr(audio_transcriptions, "transcribe", fail)
    client, _ = audio_client
    response = client.post(PATH, data={"model": MODEL}, files={"file": UPLOAD})

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "server_error"
    assert "unexpected diagnostics" not in response.text


def test_audio_transcription_rejects_an_unfinished_multipart_body(audio_client):
    client, observed = audio_client
    response = client.post(
        PATH,
        content=(
            b'--audio\r\nContent-Disposition: form-data; name="model"\r\n\r\nopenai/whisper-large\r\n'
            b'--audio\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\n\r\nrecording\r\n'
            b'--audio\r\nContent-Disposition: form-data; name="prompt"\r\n\r\nunterminated'
        ),
        headers={"Content-Type": "multipart/form-data; boundary=audio"},
    )

    assert response.status_code == 400
    assert observed == []


def test_audio_transcription_closes_partial_upload_if_chunked_request_exceeds_limit(monkeypatch):
    from starlette import formparsers

    from gateway import observability

    files = []
    spooled_tempfile = formparsers.SpooledTemporaryFile

    def track_file(**kwargs):
        file = spooled_tempfile(**kwargs)
        files.append(file)
        return file

    async def payload():
        yield b'--audio\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\n\r\n' + b"0" * 200
        # By this point the app has parsed the first chunk and opened its upload file.
        assert len(files) == 1 and not files[0].closed
        yield b"0" * 1024

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", track_file)
    monkeypatch.setattr(observability, "MAX_REQUEST_BODY_BYTES", 1024)

    async def post_upload():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.post(
                PATH, content=payload(), headers={"Content-Type": "multipart/form-data; boundary=audio"},
            )

    response = asyncio.run(post_upload())
    assert response.status_code == 413
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert len(files) == 1 and files[0].closed


def test_audio_transcription_releases_admission_after_backend_returns(audio_client, monkeypatch):
    from gateway import audio_transcriptions
    from gateway.admission import AdmissionController

    ready = Event()
    finish = Event()
    transcribe = audio_transcriptions.transcribe

    def block_transcription(file, profile, **kwargs):
        ready.set()
        assert finish.wait(4)
        return transcribe(file, profile, **kwargs)

    monkeypatch.setenv("GATEWAY_AUDIO_MAX_QUEUE_SIZE", "0")
    monkeypatch.setattr(audio_transcriptions, "transcribe", block_transcription)
    monkeypatch.setattr(audio_transcriptions, "admission", AdmissionController())

    async def exercise_admission():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            first = asyncio.create_task(client.post(PATH, data={"model": MODEL}, files={"file": UPLOAD}))
            try:
                assert await asyncio.to_thread(ready.wait, 3)
                second = await client.post(PATH, data={"model": MODEL}, files={"file": UPLOAD})
                assert second.status_code == 429
                assert second.headers["retry-after"] == "1"
                assert second.json()["error"]["type"] == "rate_limit_error"
            finally:
                finish.set()
                first_response = await first
            assert first_response.status_code == 200
            assert (await client.post(PATH, data={"model": MODEL}, files={"file": UPLOAD})).status_code == 200

    asyncio.run(exercise_admission())


@pytest.mark.parametrize(("param", "message"), [
    ("file", "The upload has no audio"),
    ("language", "The selected model does not support this language"),
    ("prompt", "Prompt exceeds the maximum supported length of 224 tokens."),
])
def test_audio_transcription_reports_known_backend_input_errors(audio_client, monkeypatch, param, message):
    from gateway import audio_transcriptions
    from gateway.asr import AudioInputError, AudioOptionError

    def fail(*args, **kwargs):
        if param == "file":
            raise AudioInputError(message)
        raise AudioOptionError(param, message)

    monkeypatch.setattr(audio_transcriptions, "transcribe", fail)
    client, _ = audio_client
    response = client.post(PATH, data={"model": MODEL}, files={"file": UPLOAD})

    assert response.status_code == 400
    assert response.json()["error"]["param"] == param
    assert response.json()["error"]["message"] == message
