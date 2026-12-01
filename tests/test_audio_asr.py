# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from asyncio import CancelledError
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import sys
from threading import Event
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from gateway import asr, media_preprocessing


def wav(samples=8000, rate=8000):
    audio = BytesIO()
    with wave.open(audio, "wb") as recording:
        recording.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        recording.writeframes(b"\x10\x00\x10\x00" * samples)
    audio.seek(0)
    return audio


@pytest.fixture
def model():
    return SimpleNamespace(model="/models/fixture-asr", device="cpu", chunk_length_s=30, stride_length_s=5)


def test_transcribe_resamples_audio_and_returns_actual_duration_and_word_timings(monkeypatch, model):
    class Whisper:
        type = "seq2seq_whisper"
        device = "cpu"
        model = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
        generation_config = SimpleNamespace(is_multilingual=True, lang_to_id={"<|en|>": 1}, alignment_heads=[[0, 0]])

        def __call__(self, audio, **kwargs):
            assert audio.shape == (16000,)
            assert audio.dtype == np.float32
            assert np.all(np.isfinite(audio))
            assert kwargs["return_timestamps"] == "word"
            assert kwargs["return_language"]
            assert kwargs["generate_kwargs"] == {"task": "transcribe", "temperature": 0.0, "do_sample": False}
            self.model.config._attn_implementation = "eager"
            return {
                "text": " Hello world. ",
                "chunks": [
                    {"text": " Hello", "timestamp": (0.18, 0.41), "language": "english"},
                    {"text": " world.", "timestamp": (0.47, None)},
                ],
            }

    pipeline = Whisper()
    monkeypatch.setattr(asr, "get_asr_pipeline", lambda *_: pipeline)

    result = asr.transcribe(wav(), model, language=None, prompt=None, temperature=0.0, timestamps="word")

    assert result == asr.Transcript(
        text="Hello world.",
        duration=1.0,
        language="english",
        chunks=(asr.Timestamp("Hello", 0.18, 0.41), asr.Timestamp("world.", 0.47, 1.0)),
    )
    assert pipeline.model.config._attn_implementation == "sdpa"


def test_transcribe_forwards_language_prompt_sampling_and_chunk_settings(monkeypatch, model):
    class PromptTensor:
        def to(self, device):
            assert device == "cpu"
            return "on ASR device"

    class Whisper:
        type = "seq2seq_whisper"
        device = "cpu"
        generation_config = SimpleNamespace(is_multilingual=True, lang_to_id={"<|en|>": 1})

        def __init__(self):
            self.tokenizer = SimpleNamespace(get_prompt_ids=self.prompt_ids)

        def prompt_ids(self, prompt, *, return_tensors):
            assert prompt == "Whisper test vocabulary"
            assert return_tensors == "pt"
            return PromptTensor()

        def __call__(self, audio, *, chunk_length_s, stride_length_s, return_timestamps, generate_kwargs):
            assert chunk_length_s == 30
            assert stride_length_s == 5
            assert return_timestamps is False
            assert generate_kwargs == {
                "task": "transcribe", "temperature": 0.3, "do_sample": True, "language": "en", "prompt_ids": "on ASR device",
            }
            return {"text": "A transcript"}

    monkeypatch.setattr(asr, "get_asr_pipeline", lambda *_: Whisper())

    result = asr.transcribe(
        wav(), model, language="en", prompt="Whisper test vocabulary", temperature=0.3, timestamps=None,
    )

    assert result.text == "A transcript"
    assert result.chunks == ()


@pytest.mark.parametrize("upload", [BytesIO(b"invalid audio"), wav(0)])
def test_invalid_or_empty_upload_does_not_initialize_asr(monkeypatch, model, upload):
    monkeypatch.setattr(asr, "get_asr_pipeline", lambda *_: pytest.fail("initialized ASR on invalid audio"))

    with pytest.raises(asr.AudioInputError, match="audio"):
        asr.transcribe(upload, model, language=None, prompt=None, temperature=0.0, timestamps=None)


def test_decoded_duration_limit_uses_audio_samples_before_loading_the_model(monkeypatch, model):
    monkeypatch.setattr(asr, "MAX_AUDIO_DURATION_SECONDS", 1)
    monkeypatch.setattr(asr, "get_asr_pipeline", lambda *_: pytest.fail("initialized ASR on oversized audio"))

    with pytest.raises(asr.AudioInputError, match="1 seconds"):
        asr.transcribe(wav(8192), model, language=None, prompt=None, temperature=0.0, timestamps=None)


def test_chat_and_transcriptions_share_the_asr_checkpoint_cache(monkeypatch, model):
    loads = []

    def load(task, *, model, device):
        loads.append((task, model, device))
        return object()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(pipeline=load))
    monkeypatch.setattr(asr, "_asr_pipelines", {})

    direct = asr.get_asr_pipeline(model.model, model.device)
    chat = media_preprocessing._get_asr_pipeline(
        SimpleNamespace(audio_asr_model=model.model, audio_asr_device=model.device),
    )

    assert direct is chat
    assert loads == [("automatic-speech-recognition", "/models/fixture-asr", "cpu")]


def test_cancelled_audio_decode_stops_between_frames_before_loading_the_model(monkeypatch, model):
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise CancelledError

    monkeypatch.setattr(asr, "checkpoint", check, raising=False)
    monkeypatch.setattr(asr, "get_asr_pipeline", lambda *_: pytest.fail("initialized ASR after cancellation"))

    with pytest.raises(CancelledError):
        asr.transcribe(wav(), model, language=None, prompt=None, temperature=0.0, timestamps=None)


def test_chat_waits_for_transcriptions_using_same_model_pipeline(monkeypatch, model, tmp_path):
    upload_running = Event()
    upload_can_finish = Event()
    chat_started = Event()
    chat_called_pipeline = Event()

    class Whisper:
        type = "seq2seq_whisper"
        generation_config = SimpleNamespace(is_multilingual=False)

        def __call__(self, audio, **kwargs):
            if not isinstance(audio, str):
                upload_running.set()
                assert upload_can_finish.wait(5)
                return {"text": "An audio upload"}
            chat_called_pipeline.set()
            return {"text": "A chat attachment"}

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(pipeline=lambda *args, **kw: Whisper()))
    monkeypatch.setattr(asr, "_asr_pipelines", {})
    settings = SimpleNamespace(
        audio_asr_model=model.model,
        audio_asr_device=model.device,
        audio_chunk_length_seconds=model.chunk_length_s,
        audio_stride_length_seconds=model.stride_length_s,
    )

    def chat():
        chat_started.set()
        return media_preprocessing._transcribe_audio(tmp_path / "attachment.wav", settings)

    with ThreadPoolExecutor(max_workers=2) as threads:
        direct = threads.submit(asr.transcribe, wav(), model, language=None, prompt=None, temperature=0, timestamps=None)
        try:
            assert upload_running.wait(5)
            via_chat = threads.submit(chat)
            assert chat_started.wait(5)
            assert not chat_called_pipeline.wait(0.25)
        finally:
            upload_can_finish.set()
        assert direct.result(timeout=5).text == "An audio upload"
        assert via_chat.result(timeout=5) == "A chat attachment"
