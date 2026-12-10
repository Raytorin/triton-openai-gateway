# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
import threading
from typing import TYPE_CHECKING, Any, BinaryIO, Iterator

from .audio_models import MAX_AUDIO_DURATION_SECONDS
from .cpu_work import checkpoint
from .settings import logger
from .whisper_generation import Timestamp, TimestampMode, TranscriptionSegment, transcribe_timed

if TYPE_CHECKING:
    import numpy as np

    from .audio_models import AudioTranscriptionModel


AUDIO_SAMPLE_RATE = 16000
_AUDIO_DEMUXERS = "aac,flac,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,mp3,mpeg,mpegts,ogg,wav"
_asr_pipelines: dict[tuple[str, str], Any] = {}
_asr_locks = defaultdict(threading.RLock)
_asr_locks_guard = threading.Lock()


class AudioInputError(ValueError):
    """An invalid or oversized audio upload."""


class NoAudioStream(AudioInputError):
    """The media container has no audio track."""


class AudioDurationError(AudioInputError):
    """The decoded audio exceeds its allowed number of samples."""


class AudioOptionError(ValueError):
    """An unsupported option for the selected ASR checkpoint."""

    def __init__(self, param: str, message: str):
        super().__init__(message)
        self.param = param


@dataclass(frozen=True)
class Transcript:
    text: str
    duration: float
    language: str | None
    chunks: tuple[Timestamp, ...]
    segments: tuple[TranscriptionSegment, ...] | None = None
    words: tuple[Timestamp, ...] | None = None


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


def decode_audio(audio_file: BinaryIO, *, max_samples: int | None = None) -> np.ndarray:
    import av
    import numpy as np

    if max_samples is None:
        max_samples = MAX_AUDIO_DURATION_SECONDS * AUDIO_SAMPLE_RATE
    written_samples = 0
    samples = BytesIO()

    def write_frame(frame):
        nonlocal written_samples
        written_samples += frame.samples
        if written_samples > max_samples:
            raise AudioDurationError(f"Decoded audio exceeds {max_samples / AUDIO_SAMPLE_RATE:g} seconds")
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
                raise NoAudioStream("The file does not contain an audio stream")
            resampler = av.AudioResampler(format="flt", layout="mono", rate=AUDIO_SAMPLE_RATE)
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


def checkpoint_asr_generation(_input_ids, _scores, **_kwargs) -> bool:
    checkpoint()
    return False


def transcribe(
    audio_file: BinaryIO,
    model: AudioTranscriptionModel,
    *,
    language: str | None,
    prompt: str | None,
    temperature: float,
    timestamps: TimestampMode | None,
) -> Transcript:
    audio = decode_audio(audio_file)
    duration = audio.size / AUDIO_SAMPLE_RATE
    with asr_model_lock(model.model, model.device):
        return _run_whisper(audio, model, duration, language, prompt, temperature, timestamps)


def _run_whisper(
    audio: np.ndarray,
    model: AudioTranscriptionModel,
    duration: float,
    language: str | None,
    prompt: str | None,
    temperature: float,
    timestamps: TimestampMode | None,
) -> Transcript:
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
        limit = min(224, pipeline.model.config.max_target_positions // 2)
        # The Whisper tokenizer inserts its previous-context start marker.
        if prompt_ids.numel() - 1 > limit:
            raise AudioOptionError("prompt", f"Whisper prompts support at most {limit} tokens")
        generate_kwargs["prompt_ids"] = prompt_ids.to(pipeline.device)

    if timestamps in {"word", "both"} and getattr(config, "alignment_heads", None) is None:
        raise AudioOptionError("timestamp_granularities[]", "The selected model does not support word timestamps")

    try:
        if timestamps:
            timed = transcribe_timed(
                pipeline, audio, timestamps=timestamps, duration=duration, generate_kwargs=generate_kwargs,
            )
            segments = timed.segments if timestamps in {"segment", "both"} else None
            words = timed.words if timestamps in {"word", "both"} else None
            chunks = words if timestamps == "word" else segments
            return Transcript(timed.text, duration, timed.language, chunks or (), segments, words)

        checkpoint()
        generate_kwargs["stopping_criteria"] = [checkpoint_asr_generation]
        result = pipeline(
            audio,
            chunk_length_s=model.chunk_length_s,
            stride_length_s=model.stride_length_s,
            return_timestamps=False,
            generate_kwargs=generate_kwargs,
        )
    except ValueError as exc:
        # A checkpoint can reserve part of its decoder context for output.
        # Only translate Transformers' specific prompt/output capacity failure.
        message = str(exc)
        if prompt and all(piece in message for piece in (
            "combined length of", "decoder_input_ids", "max_new_tokens", "max_target_positions",
        )):
            raise AudioOptionError("prompt", "The prompt exceeds the configured Whisper decoder capacity") from exc
        raise
    return Transcript(result["text"].strip(), duration, "english" if english_only else language, ())
