# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

"""Unary transcription for Triton models with a PCM-to-text interface."""

from typing import BinaryIO

import numpy as np
from tritonclient.grpc import InferInput, InferRequestedOutput

from . import triton_client
from .admission import EngineWork
from .asr import AUDIO_SAMPLE_RATE, AudioDurationError, Transcript, decode_audio
from .audio_models import TritonAudioTranscriptionModel
from .cpu_work import run_cpu
from .settings import REQUEST_TIMEOUT_SECONDS


def _prepare_inputs(source: BinaryIO | np.ndarray, max_duration_seconds: int) -> tuple[list[InferInput], float]:
    max_samples = max_duration_seconds * AUDIO_SAMPLE_RATE
    if isinstance(source, np.ndarray):
        audio = source
        if audio.size > max_samples:
            raise AudioDurationError(f"Decoded audio exceeds {max_duration_seconds} seconds")
    else:
        audio = decode_audio(source, max_samples=max_samples)
    lengths = np.array([audio.size], dtype=np.int64)
    audio_input = InferInput("audio_batch", list(audio.shape), "FP32")
    audio_input.set_data_from_numpy(audio)
    lengths_input = InferInput("audio_lengths", list(lengths.shape), "INT64")
    lengths_input.set_data_from_numpy(lengths)
    return [audio_input, lengths_input], audio.size / AUDIO_SAMPLE_RATE


async def transcribe_with_triton(
    audio_file: BinaryIO | np.ndarray, profile: TritonAudioTranscriptionModel,
) -> Transcript:
    """Transcribe an audio file or already decoded mono FP32 PCM at 16 kHz."""
    inputs, duration = await run_cpu(_prepare_inputs, audio_file, profile.max_duration_seconds)
    work = EngineWork(media_bytes=round(duration * AUDIO_SAMPLE_RATE) * np.dtype(np.float32).itemsize)
    async with triton_client.triton_engine_call("audio-transcription", profile.model, "grpc", work=work):
        client = await triton_client.get_grpc_client()
        result = await client.infer(
            model_name=profile.model,
            inputs=inputs,
            outputs=[InferRequestedOutput("texts")],
            request_id=triton_client._new_triton_request_id("audio-transcription"),
            client_timeout=REQUEST_TIMEOUT_SECONDS,
            headers=triton_client._request_headers(grpc=True),
        )
        texts = result.as_numpy("texts")
        if texts is None or texts.shape != (1,) or not isinstance(texts[0], bytes):
            raise ValueError("The Triton ASR response must contain one UTF-8 transcript")
        transcript = texts[0].decode("utf-8")
    return Transcript(text=transcript, duration=duration, language=profile.language, chunks=())
