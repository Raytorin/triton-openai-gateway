# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from gateway.app import app
from gateway.audio_models import (
    AUDIO_TRANSCRIPTIONS_PATH,
    MAX_AUDIO_FILE_BYTES,
    AudioModelConfigurationError,
    load_audio_transcription_models,
)


def test_audio_models_are_opt_in(monkeypatch):
    monkeypatch.delenv("GATEWAY_AUDIO_TRANSCRIPTION_MODELS", raising=False)
    assert load_audio_transcription_models() == {}


@pytest.mark.parametrize("raw", [
    "not json",
    "[]",
    '{"": {"model": "model"}}',
    '{"test": {"model": " "}}',
    '{"test": {"model": "model", "device": " "}}',
    '{"test": {"model": "model", "chunk_length_s": 10, "stride_length_s": 5}}',
    '{"test": {"model": "model", "chunk_length_s": 31}}',
    '{"test": {"model": "model", "temperature": 0.5}}',
])
def test_invalid_audio_model_configuration_is_reported_without_values(monkeypatch, raw):
    monkeypatch.setenv("GATEWAY_AUDIO_TRANSCRIPTION_MODELS", raw)
    with pytest.raises(AudioModelConfigurationError, match="GATEWAY_AUDIO_TRANSCRIPTION_MODELS") as exc:
        load_audio_transcription_models()
    assert raw not in str(exc.value)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_models_exposes_public_audio_aliases_and_deduplicates(monkeypatch):
    monkeypatch.setenv("GATEWAY_AUDIO_TRANSCRIPTION_MODELS", (
        '{"openai/whisper-large":{"model":"/models/asr"}, "shared":{"model":"/models/other"}}'
    ))
    transport = httpx.ASGITransport(app=app)
    ready = AsyncMock(return_value=["text-model", "shared"])
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        with patch("gateway.app.list_ready_triton_models", ready):
            response = await client.get("/v1/models")
    assert response.status_code == 200
    assert [entry["id"] for entry in response.json()["data"]] == ["text-model", "shared", "openai/whisper-large"]
    assert "/models/asr" not in response.text


@pytest.mark.anyio
@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("root_path", ["", "/gateway"])
async def test_audio_body_limit_applies_to_fixed_and_chunked_uploads(monkeypatch, chunked, root_path):
    monkeypatch.setattr("gateway.observability.MAX_AUDIO_REQUEST_BYTES", 4)
    transport = httpx.ASGITransport(app=app, root_path=root_path)

    async def chunks():
        yield b"--te"
        yield b"st\r\n"

    if chunked:
        monkeypatch.setenv("GATEWAY_AUDIO_TRANSCRIPTION_MODELS", '{"test":{"model":"test"}}')
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        response = await client.post(
            root_path + AUDIO_TRANSCRIPTIONS_PATH,
            content=chunks() if chunked else b"123456",
            headers={"content-type": "multipart/form-data; boundary=test"},
        )
    assert MAX_AUDIO_FILE_BYTES == 25 * 1024 * 1024
    assert response.status_code == 413, response.text
    assert response.json()["error"]["type"] == "invalid_request_error"
