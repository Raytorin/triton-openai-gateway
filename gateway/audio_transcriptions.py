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
    AUDIO_TRANSCRIPTIONS_PATH, MAX_AUDIO_FILE_BYTES, AudioModelConfigurationError, load_audio_transcription_models,
)
from .cpu_work import run_cpu
from .generation import admission
from .generation_telemetry import configure_generation_telemetry, get_generation_telemetry
from .generation_types import until_disconnected
from .observability import log_event, set_request_model
from .settings import logger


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


def _timestamp_mode(form: FormData, response_format: str) -> Literal["segment", "word"] | None:
    granularity = _field(form, TIMESTAMPS_FIELD)
    if granularity is not None:
        if response_format != "verbose_json":
            raise AudioTranscriptionError("Timestamps require response_format=verbose_json.", param=TIMESTAMPS_FIELD)
        if granularity not in GRANULARITIES:
            raise AudioTranscriptionError("Choose word or segment timestamps.", param=TIMESTAMPS_FIELD)
        return "word" if granularity == "word" else "segment"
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
    for chunk in transcript.chunks:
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
        result.update(duration=transcript.duration, language=transcript.language or "unknown")
        if timestamps == "word":
            result["words"] = [
                {"word": chunk.text, "start": chunk.start, "end": chunk.end} for chunk in transcript.chunks
            ]
        else:
            result["segments"] = [
                {"id": index, "text": chunk.text, "start": chunk.start, "end": chunk.end}
                for index, chunk in enumerate(transcript.chunks)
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
            TIMESTAMPS_FIELD: {"type": "string", "enum": list(GRANULARITIES)},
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
    configure_generation_telemetry(route="audio", model=model, backend="transformers")

    async def run_transcription():
        lease = await admission.acquire("audio", model, None)
        try:
            if telemetry := get_generation_telemetry():
                telemetry.admitted(lease.wait_seconds)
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
