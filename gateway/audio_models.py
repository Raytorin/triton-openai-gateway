# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

"""Operator-configured models for the standalone transcription endpoint."""

import os
from functools import lru_cache
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, ValidationError, model_validator


AUDIO_TRANSCRIPTIONS_PATH = "/v1/audio/transcriptions"
MAX_AUDIO_FILE_BYTES = 25 * 1024 * 1024
MAX_AUDIO_DURATION_SECONDS = 3600
_CONFIG_ENV = "GATEWAY_AUDIO_TRANSCRIPTION_MODELS"
_NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_Alias = Annotated[str, StringConstraints(min_length=1, max_length=160, pattern=r"^[a-zA-Z0-9._:/-]+$")]


class AudioModelConfigurationError(ValueError):
    pass


class AudioTranscriptionModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    backend: Literal["whisper"] = "whisper"
    model: _NonEmptyString
    device: _NonEmptyString = "-1"
    chunk_length_s: float = Field(default=30.0, gt=0, le=30.0, allow_inf_nan=False)
    stride_length_s: float = Field(default=5.0, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_stride(self) -> Self:
        if 2 * self.stride_length_s >= self.chunk_length_s:
            raise ValueError("twice stride_length_s must be smaller than chunk_length_s")
        return self


class TritonAudioTranscriptionModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    backend: Literal["triton_asr"]
    model: _NonEmptyString
    max_duration_seconds: int = Field(gt=0, le=MAX_AUDIO_DURATION_SECONDS)
    language: Annotated[str, StringConstraints(pattern=r"^[a-z]{2}$")] | None = None


AudioTranscriptionProfile = AudioTranscriptionModel | TritonAudioTranscriptionModel
_models_adapter = TypeAdapter(dict[_Alias, AudioTranscriptionProfile])


def load_audio_transcription_models() -> dict[str, AudioTranscriptionProfile]:
    return _parse_audio_models(os.environ.get(_CONFIG_ENV, "{}")).copy()


@lru_cache(maxsize=1)
def _parse_audio_models(raw: str) -> dict[str, AudioTranscriptionProfile]:
    try:
        return _models_adapter.validate_json(raw)
    except ValidationError:
        raise AudioModelConfigurationError(
            f"{_CONFIG_ENV} must be a JSON object mapping public aliases to valid ASR settings"
        ) from None
