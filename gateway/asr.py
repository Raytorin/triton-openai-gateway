# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from math import isfinite
import threading
from typing import TYPE_CHECKING, Any, BinaryIO, Iterator, Literal

from .cpu_work import checkpoint
from .settings import logger

if TYPE_CHECKING:
    import numpy as np

    from .audio_models import AudioTranscriptionModel


MAX_AUDIO_DURATION_SECONDS = 3600
_SAMPLE_RATE = 16000
_AUDIO_DEMUXERS = "aac,flac,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,mp3,mpeg,mpegts,ogg,wav"
_asr_pipelines: dict[tuple[str, str], Any] = {}
_asr_locks = defaultdict(threading.RLock)
_asr_locks_guard = threading.Lock()


class AudioInputError(ValueError):
    """An invalid or oversized audio upload."""


class AudioOptionError(ValueError):
    """An unsupported option for the selected ASR checkpoint."""

    def __init__(self, param: str, message: str):
        super().__init__(message)
        self.param = param


@dataclass(frozen=True)
class Timestamp:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Transcript:
    text: str
    duration: float
    language: str | None
    chunks: tuple[Timestamp, ...]


@contextmanager
def asr_model_lock(model: str, device_name: str) -> Iterator[None]:
    # Whisper generation may change shared model state, for example the attention
    # implementation used for word timestamps. Serialize callers of a cached pipeline.
    with _asr_locks_guard:
        lock = _asr_locks[(model, device_name)]
    while not lock.acquire(timeout=0.1):
        checkpoint()
    try:
        checkpoint()
        yield
    finally:
        lock.release()


def get_asr_pipeline(model: str, device_name: str):
    key = (model, device_name)
    with asr_model_lock(model, device_name):
        cached = _asr_pipelines.get(key)
        if cached is not None:
            return cached

        from transformers import pipeline

        try:
            device: int | str = int(device_name)
        except ValueError:
            device = device_name
        logger.info("Loading gateway ASR model '%s' on device '%s'", model, device)
        asr = pipeline("automatic-speech-recognition", model=model, device=device)
        _asr_pipelines[key] = asr
        return asr


def _decode_audio(audio_file: BinaryIO) -> np.ndarray:
    import av
    import numpy as np

    max_samples = MAX_AUDIO_DURATION_SECONDS * _SAMPLE_RATE
    written_samples = 0
    samples = BytesIO()

    def write_frame(frame):
        nonlocal written_samples
        written_samples += frame.samples
        if written_samples > max_samples:
            raise AudioInputError(f"Decoded audio exceeds {MAX_AUDIO_DURATION_SECONDS} seconds")
        samples.write(frame.to_ndarray().tobytes())

    # Accept only standalone media demuxers and provide no nested filesystem or network protocol.
    try:
        checkpoint()
        audio_file.seek(0)
        with av.open(
            audio_file,
            mode="r",
            options={"format_whitelist": _AUDIO_DEMUXERS, "protocol_whitelist": "pipe"},
        ) as container:
            if not container.streams.audio:
                raise AudioInputError("The file does not contain an audio stream")
            resampler = av.AudioResampler(format="flt", layout="mono", rate=_SAMPLE_RATE)
            for frame in container.decode(audio=0):
                checkpoint()
                for resampled in resampler.resample(frame):
                    write_frame(resampled)
            for resampled in resampler.resample(None):
                write_frame(resampled)
    except (av.FFmpegError, OSError) as exc:
        raise AudioInputError("Could not decode the audio file") from exc

    if not written_samples:
        raise AudioInputError("The file does not contain any audio samples")
    return np.frombuffer(samples.getbuffer(), dtype=np.float32)


def _timestamp_chunks(chunks: list[dict], duration: float) -> tuple[Timestamp, ...]:
    timestamps = []
    for index, chunk in enumerate(chunks):
        text = chunk.get("text", "").strip()
        if not text:
            continue
        start, end = chunk["timestamp"]
        if end is None and index == len(chunks) - 1:
            # Whisper may omit a terminal timestamp when speech ends with the recording.
            end = duration
        if start is None or end is None or not (isfinite(start) and isfinite(end) and 0 <= start <= end):
            raise RuntimeError("ASR model returned invalid timestamps")
        timestamps.append(Timestamp(text, float(min(start, duration)), float(min(end, duration))))
    return tuple(timestamps)


def transcribe(
    audio_file: BinaryIO,
    model: AudioTranscriptionModel,
    *,
    language: str | None,
    prompt: str | None,
    temperature: float,
    timestamps: Literal["segment", "word"] | None,
) -> Transcript:
    audio = _decode_audio(audio_file)
    duration = audio.size / _SAMPLE_RATE
    with asr_model_lock(model.model, model.device):
        result, english_only = _run_whisper(audio, model, language, prompt, temperature, timestamps)

    text = result["text"].strip()
    raw_chunks = result.get("chunks", [])
    detected_language = "english" if english_only else next(
        (chunk["language"] for chunk in raw_chunks if chunk.get("language")),
        language,
    )
    chunks = _timestamp_chunks(raw_chunks, duration) if timestamps else ()
    if timestamps and text and not chunks:
        raise RuntimeError("ASR model did not return timestamps")
    return Transcript(text, duration, detected_language, chunks)


def _run_whisper(
    audio: np.ndarray,
    model: AudioTranscriptionModel,
    language: str | None,
    prompt: str | None,
    temperature: float,
    timestamps: Literal["segment", "word"] | None,
) -> tuple[dict[str, Any], bool]:
    pipeline = get_asr_pipeline(model.model, model.device)
    if pipeline.type != "seq2seq_whisper":
        raise RuntimeError("The configured ASR checkpoint does not implement the Whisper transcription contract")

    config = pipeline.generation_config
    english_only = getattr(config, "is_multilingual", None) is False
    generate_kwargs: dict[str, Any] = {"temperature": temperature, "do_sample": temperature > 0}
    language_tokens = getattr(config, "lang_to_id", None)
    if language:
        if (english_only and language != "en") or (language_tokens and f"<|{language}|>" not in language_tokens):
            raise AudioOptionError("language", "The selected model does not support this language")
        if not english_only:
            generate_kwargs["language"] = language
    if not english_only:
        generate_kwargs["task"] = "transcribe"
    if prompt:
        try:
            prompt_ids = pipeline.tokenizer.get_prompt_ids(prompt, return_tensors="pt")
        except ValueError as exc:
            raise AudioOptionError("prompt", "The prompt contains unsupported Whisper tokens") from exc
        generate_kwargs["prompt_ids"] = prompt_ids.to(pipeline.device)
    if timestamps == "word" and getattr(config, "alignment_heads", None) is None:
        raise AudioOptionError("timestamp_granularities[]", "The selected model does not support word timestamps")

    options: dict[str, Any] = {}
    if timestamps and not english_only:
        options["return_language"] = True
    # Transformers switches to eager attention for word alignment. Restore the
    # shared checkpoint's configuration before a later request can use it.
    model_config = pipeline.model.config if timestamps == "word" else None
    previous_attention = model_config._attn_implementation if model_config is not None else None
    checkpoint()
    try:
        result = pipeline(
            audio,
            chunk_length_s=model.chunk_length_s,
            stride_length_s=model.stride_length_s,
            return_timestamps="word" if timestamps == "word" else timestamps == "segment",
            generate_kwargs=generate_kwargs,
            **options,
        )
    finally:
        if model_config is not None:
            model_config._attn_implementation = previous_attention
    return result, english_only
