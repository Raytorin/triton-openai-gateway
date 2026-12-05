# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from gateway.app import app
from gateway.audio_models import AudioModelConfigurationError, load_audio_transcription_models


ALIAS = "speech-fixture"
TRITON_MODEL = "configured_asr_ensemble"
TRANSCRIPT = "Привет, мир!"


def _audio_upload(*, seconds=1, channels=1, rate=16000):
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x10" * seconds * rate * channels)
    return {"file": ("recording.wav", output.getvalue(), "audio/wav")}


@pytest.fixture
def audio_backend(monkeypatch):
    monkeypatch.setenv("GATEWAY_AUDIO_TRANSCRIPTION_MODELS", json.dumps({
        ALIAS: {
            "backend": "triton_asr", "model": TRITON_MODEL, "max_duration_seconds": 1,
            "language": "ru",
        },
    }))
    result = SimpleNamespace(as_numpy=lambda name: np.array([TRANSCRIPT.encode()], dtype=object) if name == "texts" else None)
    infer = AsyncMock(return_value=result)
    monkeypatch.setattr("gateway.triton_client.get_grpc_client", AsyncMock(return_value=SimpleNamespace(infer=infer)))
    return TestClient(app), infer


def test_triton_asr_sends_mono_pcm_and_sample_count_to_the_configured_ensemble(audio_backend):
    client, infer = audio_backend
    response = client.post("/v1/audio/transcriptions", data={"model": ALIAS, "language": "ru"},
                           files=_audio_upload(channels=2, rate=8000), headers={"x-request-id": "audio-fixture"})

    assert response.status_code == 200, response.json()
    assert response.json() == {"text": TRANSCRIPT}
    infer.assert_awaited_once()
    sent = infer.await_args.kwargs
    assert sent["model_name"] == TRITON_MODEL
    assert sent["request_id"].startswith("audio-fixture:")
    assert sent["headers"]["x-request-id"] == "audio-fixture"
    audio, lengths = sent["inputs"]
    assert (audio.name(), audio.datatype(), audio.shape()) == ("audio_batch", "FP32", [16000])
    assert (lengths.name(), lengths.datatype(), lengths.shape()) == ("audio_lengths", "INT64", [1])
    assert np.frombuffer(audio._get_content(), dtype=np.float32).mean() == pytest.approx(0.1768, abs=0.001)
    assert np.frombuffer(lengths._get_content(), dtype=np.int64).tolist() == [16000]
    assert [output.name() for output in sent["outputs"]] == ["texts"]


def test_triton_asr_accepts_text_format_and_default_controls(audio_backend):
    client, infer = audio_backend
    response = client.post("/v1/audio/transcriptions", data={
        "model": ALIAS, "response_format": "text", "temperature": "0", "stream": "false",
    }, files=_audio_upload())

    assert response.status_code == 200
    assert response.text == TRANSCRIPT
    assert response.headers["content-type"].startswith("text/plain")
    infer.assert_awaited_once()


@pytest.mark.parametrize(("fields", "param"), [
    ({"language": "en"}, "language"),
    ({"temperature": "0.5"}, "temperature"),
    ({"prompt": "Focus on places."}, "prompt"),
    ({"response_format": "srt"}, "response_format"),
    ({"response_format": "vtt"}, "response_format"),
    ({"response_format": "verbose_json"}, "response_format"),
    ({"response_format": "verbose_json", "timestamp_granularities[]": "word"}, "timestamp_granularities[]"),
])
def test_triton_asr_rejects_unsupported_options_before_inference(audio_backend, fields, param):
    client, infer = audio_backend
    response = client.post("/v1/audio/transcriptions", data={"model": ALIAS, **fields}, files=_audio_upload())

    assert response.status_code == 400
    assert response.json()["error"]["param"] == param
    infer.assert_not_awaited()


def test_triton_asr_applies_the_profile_duration_limit_without_sending_partial_audio(audio_backend):
    client, infer = audio_backend
    response = client.post("/v1/audio/transcriptions", data={"model": ALIAS}, files=_audio_upload(seconds=2))

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "file"
    assert "exceeds 1 seconds" in response.json()["error"]["message"]
    infer.assert_not_awaited()


@pytest.mark.parametrize("payload", [None, np.array([], dtype=object), np.array([b"one", b"two"], dtype=object),
                                      np.array([[b"one"]], dtype=object), np.array([b"\xff"], dtype=object)])
def test_triton_asr_reports_malformed_backend_output_as_gateway_error(audio_backend, payload):
    client, infer = audio_backend
    infer.return_value = SimpleNamespace(as_numpy=lambda name: payload)
    response = client.post("/v1/audio/transcriptions", data={"model": ALIAS}, files=_audio_upload())

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "server_error"


@pytest.mark.parametrize("extra", [{}, {"max_duration_seconds": 0}, {"max_duration_seconds": 3601},
                                   {"max_duration_seconds": 25, "device": "cuda:0"}])
def test_triton_asr_config_requires_a_bounded_model_duration(monkeypatch, extra):
    monkeypatch.setenv("GATEWAY_AUDIO_TRANSCRIPTION_MODELS", json.dumps({
        ALIAS: {"backend": "triton_asr", "model": TRITON_MODEL, **extra},
    }))

    with pytest.raises(AudioModelConfigurationError):
        load_audio_transcription_models()
