# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import re
from html import escape
from typing import Literal

import anyio
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from .asr import AudioInputError, AudioOptionError, Transcript, transcribe
from .audio_models import (
    AUDIO_TRANSCRIPTIONS_PATH, MAX_AUDIO_FILE_BYTES, AudioModelConfigurationError,
    TritonAudioTranscriptionModel, load_audio_transcription_models,
)
from .cpu_work import run_cpu
from .generation import admission
from .generation_telemetry import configure_generation_telemetry, get_generation_telemetry
from .generation_types import until_disconnected
from .observability import log_event, set_request_model
from .settings import logger
from .triton_asr import transcribe_with_triton


router = APIRouter()
FORMATS = ("json", "text", "verbose_json", "srt", "vtt")
GRANULARITIES = ("segment", "word")
TIMESTAMPS_FIELD = "timestamp_granularities[]"
FORM_FIELDS = {"file", "model", "language", "prompt", "temperature", "response_format", "stream", TIMESTAMPS_FIELD}


class AudioTranscriptionError(HTTPException):
    def __init__(self, message: str, *, param: str | None = None, code: str | None = None, status_code: int = 400):
        super().__init__(status_code=status_code, detail=message)
        self.error = {
            "message": message,
            "type": "invalid_request_error" if status_code < 500 else "server_error",
            "param": param,
            "code": code,
        }


class _AudioMultipartParser(MultiPartParser):
    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        try:
            super().on_part_data(data, start, end)
        except MultiPartException as exc:
            if self._current_part.field_name == "prompt" and self._current_part.file is None:
                raise AudioTranscriptionError(
                    f"Prompt exceeds the upload limit of {self.max_part_size} bytes.", param="prompt",
                ) from exc
            raise

    def on_end(self) -> None:
        self.complete = True

    async def parse(self) -> FormData:
        self.complete = False
        try:
            form = await super().parse()
            if not self.complete:
                raise MultiPartException("Missing closing multipart boundary")
            return form
        except BaseException:
            # Starlette closes files for parser errors it produces. Also close them
            # when the request body limit, disconnect or cancellation stops parsing.
            for file in self._files_to_close_on_error:
                file.close()
            raise


def _field(form: FormData, name: str) -> str | None:
    values = form.getlist(name)
    if not values:
        return None
    if len(values) != 1 or not isinstance(values[0], str):
        raise AudioTranscriptionError(f"Provide '{name}' once as a text field.", param=name)
    return values[0]


def _language(form: FormData) -> str | None:
    language = _field(form, "language")
    if language is None:
        return None
    if re.fullmatch(r"[A-Za-z]{2}", language) is None:
        raise AudioTranscriptionError("Use a two-letter language code.", param="language")
    return language.lower()


def _temperature(form: FormData) -> float:
    value = _field(form, "temperature")
    if value is None:
        return 0.0
    try:
        temperature = float(value)
    except ValueError:
        temperature = -1.0
    if not 0.0 <= temperature <= 1.0:
        raise AudioTranscriptionError("Temperature must be a number between 0 and 1.", param="temperature")
    return temperature


def _timestamp_mode(form: FormData, response_format: str) -> Literal["segment", "word", "both"] | None:
    granularities = form.getlist(TIMESTAMPS_FIELD)
    if granularities:
        if response_format != "verbose_json":
            raise AudioTranscriptionError("Timestamps require response_format=verbose_json.", param=TIMESTAMPS_FIELD)
        if (
            any(value not in GRANULARITIES for value in granularities)
            or len(set(granularities)) != len(granularities)
        ):
            raise AudioTranscriptionError(
                "Choose word timestamps, segment timestamps, or both once each.", param=TIMESTAMPS_FIELD,
            )
        if len(granularities) == 2:
            return "both"
        return "word" if granularities[0] == "word" else "segment"
    if response_format in {"verbose_json", "srt", "vtt"}:
        return "segment"
    return None


def _timecode(seconds: float, separator: str) -> str:
    seconds, milliseconds = divmod(round(seconds * 1000), 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{milliseconds:03}"


def _subtitle_response(transcript: Transcript, response_format: str) -> PlainTextResponse:
    vtt = response_format == "vtt"
    separator = "." if vtt else ","
    cues = []
    segments = transcript.segments if transcript.segments is not None else transcript.chunks
    for chunk in segments:
        text = chunk.text.strip()
        if not text:
            continue
        timing = f"{_timecode(chunk.start, separator)} --> {_timecode(chunk.end, separator)}"
        cue = [timing, escape(text, quote=False) if vtt else text]
        if not vtt:
            cue.insert(0, str(len(cues) + 1))
        cues.append("\n".join(cue) + "\n")
    if vtt:
        return PlainTextResponse("WEBVTT\n\n" + "\n".join(cues), media_type="text/vtt")
    return PlainTextResponse("\n".join(cues), media_type="application/x-subrip")


def _transcript_response(transcript: Transcript, response_format: str, timestamps: str | None):
    if response_format == "text":
        return PlainTextResponse(transcript.text)
    if response_format in {"srt", "vtt"}:
        return _subtitle_response(transcript, response_format)
    result = {"text": transcript.text}
    if response_format == "verbose_json":
        if not transcript.language and transcript.text:
            raise AudioTranscriptionError("The audio model did not return a language.", status_code=502)
        result.update(
            duration=transcript.duration,
            language=transcript.language or "unknown",
            usage={"type": "duration", "seconds": transcript.duration},
        )
        if timestamps in {"word", "both"}:
            words = transcript.words
            if words is None and timestamps == "word":
                words = transcript.chunks
            if words is None:
                raise AudioTranscriptionError("The audio model did not return word timestamps.", status_code=502)
            result["words"] = [
                {"word": word.text, "start": word.start, "end": word.end} for word in words
            ]
        if timestamps in {"segment", "both"}:
            if transcript.segments is None:
                raise AudioTranscriptionError(
                    "The audio model did not return segment timestamps and diagnostics.", status_code=502,
                )
            result["segments"] = [
                {
                    "id": index,
                    "text": segment.text,
                    "start": segment.start,
                    "end": segment.end,
                    "seek": segment.seek,
                    "tokens": segment.tokens,
                    "temperature": segment.temperature,
                    "avg_logprob": segment.avg_logprob,
                    "compression_ratio": segment.compression_ratio,
                    "no_speech_prob": segment.no_speech_prob,
                }
                for index, segment in enumerate(transcript.segments)
            ]
    return JSONResponse(result)


@router.post(
    AUDIO_TRANSCRIPTIONS_PATH,
    summary="Transcribe an audio file",
    openapi_extra={"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object",
        "required": ["file", "model"],
        "properties": {
            "file": {"type": "string", "format": "binary"},
            "model": {"type": "string"},
            "language": {"type": "string", "description": "Two-letter language code"},
            "prompt": {"type": "string"},
            "temperature": {"type": "number", "minimum": 0, "maximum": 1, "default": 0},
            "response_format": {"type": "string", "enum": list(FORMATS), "default": "json"},
            TIMESTAMPS_FIELD: {
                "type": "array", "items": {"type": "string", "enum": list(GRANULARITIES)},
                "minItems": 1, "maxItems": 2, "uniqueItems": True,
                "description": "One or both with verbose_json. Defaults to segment for verbose_json.",
            },
            "stream": {"type": "boolean", "enum": [False], "default": False},
        },
    }}}}},
)
async def create_transcription(request: Request):
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "multipart/form-data":
        raise AudioTranscriptionError("Provide the file and model as multipart/form-data.")
    try:
        form = await _AudioMultipartParser(
            request.headers, request.stream(), max_files=1, max_fields=10, max_part_size=8192,
        ).parse()
    except (MultiPartException, MultipartParseError) as exc:
        raise AudioTranscriptionError("Invalid multipart audio upload.") from exc
    except ClientDisconnect as exc:
        raise AudioTranscriptionError("Client disconnected.", status_code=499) from exc

    try:
        return await _transcribe_form(form, request)
    finally:
        with anyio.CancelScope(shield=True):
            await form.close()


async def _transcribe_form(form: FormData, request: Request):
    for name in form:
        if name not in FORM_FIELDS:
            param = name if re.fullmatch(r"[a-zA-Z0-9_\[\]-]{1,64}", name) else None
            raise AudioTranscriptionError("Unsupported audio transcription parameter.", param=param)

    files = form.getlist("file")
    if len(files) != 1:
        raise AudioTranscriptionError("Provide exactly one audio file.", param="file")
    file = files[0]
    if not isinstance(file, UploadFile) or not file.size:
        raise AudioTranscriptionError("Upload a non-empty audio file.", param="file")
    if file.size > MAX_AUDIO_FILE_BYTES:
        raise AudioTranscriptionError("The audio file exceeds 25 MiB.", param="file", status_code=413)
    model = _field(form, "model")
    if not model or not model.strip():
        raise AudioTranscriptionError("The model field is required.", param="model")
    stream = _field(form, "stream")
    if stream is not None and stream.lower() != "false":
        raise AudioTranscriptionError("Audio transcription supports only stream=false.", param="stream")
    response_format = _field(form, "response_format")
    if response_format is None:
        response_format = "json"
    if response_format not in FORMATS:
        raise AudioTranscriptionError(
            "Choose json, text, verbose_json, srt or vtt.", param="response_format",
        )
    timestamps = _timestamp_mode(form, response_format)
    language = _language(form)
    prompt = _field(form, "prompt")
    temperature = _temperature(form)

    try:
        profile = load_audio_transcription_models().get(model)
    except AudioModelConfigurationError as exc:
        raise AudioTranscriptionError("Audio transcription is unavailable.", status_code=503) from exc
    if profile is None:
        raise AudioTranscriptionError(
            "The requested audio transcription model is unavailable.",
            param="model", code="model_not_found", status_code=404,
        )
    set_request_model(model)
    if isinstance(profile, TritonAudioTranscriptionModel):
        if response_format not in {"json", "text"}:
            param = TIMESTAMPS_FIELD if form.getlist(TIMESTAMPS_FIELD) else "response_format"
            raise AudioTranscriptionError(
                "This transcription model supports only json and text without timestamps.", param=param,
            )
        if language is not None and language != profile.language:
            raise AudioTranscriptionError("This transcription model cannot select that language.", param="language")
        if prompt:
            raise AudioTranscriptionError("This transcription model does not support prompts.", param="prompt")
        if temperature != 0:
            raise AudioTranscriptionError(
                "This transcription model does not support temperature changes.", param="temperature",
            )
        configure_generation_telemetry(route="audio", model=model, backend=profile.backend, transport="grpc")
    else:
        configure_generation_telemetry(route="audio", model=model, backend="transformers")

    async def run_transcription():
        lease = await admission.acquire("audio", model, None)
        try:
            if telemetry := get_generation_telemetry():
                telemetry.admitted(lease.wait_seconds)
            if isinstance(profile, TritonAudioTranscriptionModel):
                return await transcribe_with_triton(file.file, profile)
            return await run_cpu(
                transcribe, file.file, profile, language=language, prompt=prompt,
                temperature=temperature, timestamps=timestamps,
            )
        finally:
            with anyio.CancelScope(shield=True):
                await lease.release()

    try:
        transcript = await until_disconnected(run_transcription(), request)
        return _transcript_response(transcript, response_format, timestamps)
    except AudioInputError as exc:
        raise AudioTranscriptionError(str(exc), param="file") from exc
    except AudioOptionError as exc:
        raise AudioTranscriptionError(str(exc), param=exc.param) from exc
    except HTTPException:
        raise
    except Exception as exc:
        log_event(
            logger, "audio.transcription.failed", "Audio transcription failed", level=logging.ERROR,
            error_type=type(exc).__name__,
        )
        raise AudioTranscriptionError("The audio model could not transcribe the file.", status_code=502) from exc
