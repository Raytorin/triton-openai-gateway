# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

import asyncio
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


def mp4(*, with_audio):
    import av

    output = BytesIO()
    with av.open(output, "w", format="mp4") as container:
        video = container.add_stream("mpeg4", rate=10)
        video.width = video.height = 32
        video.pix_fmt = "yuv420p"
        if with_audio:
            audio = container.add_stream("aac", rate=16000)
            audio.layout = "mono"
        frame = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), dtype=np.uint8), format="rgb24")
        container.mux(video.encode(frame))
        container.mux(video.encode(None))
        if with_audio:
            frame = av.AudioFrame.from_ndarray(np.full((1, 1600), 0.2, dtype=np.float32), format="fltp", layout="mono")
            frame.sample_rate = 16000
            container.mux(audio.encode(frame))
            container.mux(audio.encode(None))
    return output


def test_decode_audio_identifies_an_mp4_without_an_audio_stream():
    with pytest.raises(asr.NoAudioStream, match="The file does not contain an audio stream") as error:
        asr.decode_audio(mp4(with_audio=False))

    assert isinstance(error.value, asr.AudioInputError)


def test_decode_audio_extracts_mono_samples_from_an_mp4_with_audio():
    samples = asr.decode_audio(mp4(with_audio=True), max_samples=asr.AUDIO_SAMPLE_RATE)

    assert samples.dtype == np.float32 and samples.ndim == 1
    assert 1600 <= len(samples) <= asr.AUDIO_SAMPLE_RATE
    assert np.all(np.isfinite(samples)) and np.max(samples) > 0.1


@pytest.fixture
def model():
    return SimpleNamespace(model="/models/fixture-asr", device="cpu", chunk_length_s=30, stride_length_s=5)


def test_transcribe_resamples_audio_and_returns_actual_duration_and_word_timings(monkeypatch, model):
    class Whisper:
        type = "seq2seq_whisper"
        device = "cpu"
        model = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
        generation_config = SimpleNamespace(is_multilingual=True, lang_to_id={"<|en|>": 1}, alignment_heads=[[0, 0]])

    pipeline = Whisper()
    monkeypatch.setattr(asr, "get_asr_pipeline", lambda *_: pipeline)

    words = (asr.Timestamp("Hello", 0.18, 0.41), asr.Timestamp("world.", 0.47, 1.0))

    def transcribe_timed(given_pipeline, audio, **kwargs):
        assert given_pipeline is pipeline
        assert audio.shape == (16000,)
        assert audio.dtype == np.float32
        assert np.all(np.isfinite(audio))
        assert kwargs == {
            "timestamps": "word", "duration": 1.0,
            "generate_kwargs": {"task": "transcribe", "temperature": 0.0, "do_sample": False},
        }
        return SimpleNamespace(text="Hello world.", language="english", segments=(), words=words)

    monkeypatch.setattr(asr, "transcribe_timed", transcribe_timed, raising=False)
    result = asr.transcribe(wav(), model, language=None, prompt=None, temperature=0.0, timestamps="word")

    assert result == asr.Transcript(
        text="Hello world.",
        duration=1.0,
        language="english",
        chunks=words,
        words=words,
    )
    assert pipeline.model.config._attn_implementation == "sdpa"


def test_transcribe_forwards_language_prompt_sampling_and_chunk_settings(monkeypatch, model):
    class PromptTensor:
        def numel(self):
            return 5

        def to(self, device):
            assert device == "cpu"
            return "on ASR device"

    class Whisper:
        type = "seq2seq_whisper"
        device = "cpu"
        model = SimpleNamespace(config=SimpleNamespace(max_target_positions=448))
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
            cancel_between_tokens, = generate_kwargs.pop("stopping_criteria")
            assert cancel_between_tokens(None, None) is False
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


@pytest.mark.parametrize(("context_limit", "count", "limit"), [(448, 225, 224), (300, 151, 150), (448, 700, 224)])
def test_long_prompt_is_rejected_before_inference(monkeypatch, model, context_limit, count, limit):
    class Whisper:
        type = "seq2seq_whisper"
        device = "cpu"
        generation_config = SimpleNamespace(is_multilingual=False)
        model = SimpleNamespace(config=SimpleNamespace(max_target_positions=context_limit))
        tokenizer = SimpleNamespace(
            get_prompt_ids=lambda *_args, **_kw: SimpleNamespace(numel=lambda: count + 1, to=lambda _device: "ids"),
        )

        def __call__(self, *_args, **_kw):
            pytest.fail("the gateway called Whisper with a prompt above its token limit")

    monkeypatch.setattr(asr, "get_asr_pipeline", lambda *_: Whisper())

    with pytest.raises(asr.AudioOptionError, match=rf"{limit} tokens") as error:
        asr.transcribe(wav(), model, language=None, prompt="Test prompt", temperature=0, timestamps=None)

    assert error.value.param == "prompt"


def test_224_content_tokens_are_allowed_without_counting_whisper_special_token(monkeypatch, model):
    class Whisper:
        type = "seq2seq_whisper"
        device = "cpu"
        generation_config = SimpleNamespace(is_multilingual=False)
        model = SimpleNamespace(config=SimpleNamespace(max_target_positions=448))
        tokenizer = SimpleNamespace(
            get_prompt_ids=lambda *_args, **_kw: SimpleNamespace(numel=lambda: 225, to=lambda _device: "ids"),
        )

        def __call__(self, *_args, **kwargs):
            assert kwargs["generate_kwargs"]["prompt_ids"] == "ids"
            return {"text": "Transcript"}

    monkeypatch.setattr(asr, "get_asr_pipeline", lambda *_: Whisper())
    assert asr.transcribe(wav(), model, language=None, prompt="Test prompt", temperature=0, timestamps=None).text


@pytest.mark.parametrize("timestamps", [None, "both"])
@pytest.mark.parametrize("exceeds_capacity", [False, True])
def test_only_decoder_prompt_capacity_errors_become_invalid_prompt_errors(
    monkeypatch, model, timestamps, exceeds_capacity,
):
    problem = ValueError(
        "The combined length of decoder_input_ids and max_new_tokens exceeds max_target_positions"
        if exceeds_capacity else "Unrelated decoder error",
    )

    def fail(*_args, **_kwargs):
        raise problem

    class Whisper:
        type = "seq2seq_whisper"
        device = "cpu"
        generation_config = SimpleNamespace(is_multilingual=False, alignment_heads=[[0, 0]])
        model = SimpleNamespace(config=SimpleNamespace(max_target_positions=448))
        tokenizer = SimpleNamespace(
            get_prompt_ids=lambda *_args, **_kw: SimpleNamespace(numel=lambda: 81, to=lambda _device: "ids"),
        )

        __call__ = staticmethod(fail)

    monkeypatch.setattr(asr, "get_asr_pipeline", lambda *_: Whisper())
    monkeypatch.setattr(asr, "transcribe_timed", fail)

    with pytest.raises(asr.AudioOptionError if exceeds_capacity else ValueError) as error:
        asr.transcribe(wav(), model, language=None, prompt="Prompt", temperature=0, timestamps=timestamps)

    if exceeds_capacity:
        assert error.value.param == "prompt"
    else:
        assert error.value is problem


def test_native_word_alignment_does_not_add_a_language_token_to_timed_tokens():
    from gateway.whisper_generation import _assemble_transcription

    class Tokenizer:
        all_special_ids = [50257, 50258, 50265]

        def decode(self, ids, *, skip_special_tokens):
            assert skip_special_tokens
            return "".join({11: " Hello", 21: " world."}[value] for value in ids)

    def collate(tokenizer, tokens, timings, language, _return_language):
        assert language == "russian"
        assert tokens == [11, 21]
        assert len(tokens) == len(timings)
        return [{"text": tokenizer.decode([id], skip_special_tokens=True), "timestamp": span}
                for id, span in zip(tokens, timings, strict=True)]

    native = [{
        "tokens": np.array([50364, 11, 21, 50373]), "start": 0.0, "end": 30.0,
        "token_timestamps": np.array([0.18, 0.41, 0.84, 1.0]),
        "result": {"diagnostics": (12, 0.25, -0.35, 0.6, 0.01)},
    }]
    result = _assemble_transcription(Tokenizer(), native, "russian", 1.0, 50364, "both", collate)

    assert result.text == "Hello world."
    assert result.language == "russian"
    assert result.words == (asr.Timestamp("Hello", 0.18, 0.41), asr.Timestamp("world.", 0.41, 0.84))
    assert result.segments == (asr.TranscriptionSegment("Hello world.", 0.0, 1.0, 12,
                                                        (50364, 11, 21, 50373), 0.25, -0.35, 0.6, 0.01),)


def test_transcript_decodes_utf8_split_between_modeled_segments():
    from gateway.whisper_generation import _assemble_transcription

    def decode(ids, *, skip_special_tokens):
        parts = {13125: b"\xf0\x9f\x98", 225: b"\x83"}
        return b"".join(parts[value] for value in ids).decode("utf-8", errors="replace")

    tokenizer = SimpleNamespace(all_special_ids=[], decode=decode)
    native = [
        {"tokens": np.array([value]), "start": second / 2, "end": (second + 1) / 2,
         "result": {"diagnostics": (0, 0.0, -0.2, 0.8, 0.01)}}
        for second, value in enumerate([13125, 225])
    ]
    result = _assemble_transcription(tokenizer, native, "english", 1.0, 50364, "segment", None)

    assert result.text == "😃"
    assert [segment.tokens for segment in result.segments] == [(13125,), (225,)]


def test_word_without_timestamp_prefix_uses_same_precision_for_both_bounds():
    from gateway.whisper_generation import _assemble_transcription

    def collate(_tokenizer, _tokens, timings, _language, _return_language):
        return [{"text": "speech", "timestamp": timings[0]}]

    native = [{"tokens": np.array([42]), "start": np.float32(0.18), "end": 1.0,
               "token_timestamps": np.array([0.18], dtype=np.float32)}]
    tokenizer = SimpleNamespace(all_special_ids=[], decode=lambda tokens, **_kw: "speech")
    result = _assemble_transcription(tokenizer, native, "english", 1.0, 50364, "word", collate)

    assert result.words == (asr.Timestamp("speech", 0.18, 0.18),)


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


def test_cancelling_plain_whisper_stops_at_next_decoder_step(monkeypatch, model):
    from gateway.cpu_work import run_cpu

    async def exercise():
        loop = asyncio.get_running_loop()
        generating = asyncio.Event()
        resume = Event()
        decoder_steps = []

        class Whisper:
            type = "seq2seq_whisper"
            generation_config = SimpleNamespace(is_multilingual=False)

            def __call__(self, audio, *, generate_kwargs, **_options):
                loop.call_soon_threadsafe(generating.set)
                assert resume.wait(2)
                for token in range(5):
                    for criterion in generate_kwargs.get("stopping_criteria", ()):
                        criterion(None, None)
                    decoder_steps.append(token)
                return {"text": "A transcript"}

        monkeypatch.setattr(asr, "get_asr_pipeline", lambda *_: Whisper())
        task = asyncio.create_task(run_cpu(
            asr.transcribe, wav(), model, language=None, prompt=None, temperature=0.0, timestamps=None,
        ))
        try:
            await asyncio.wait_for(generating.wait(), 1)
            task.cancel()
            await asyncio.sleep(0)
        finally:
            resume.set()
        with pytest.raises(CancelledError):
            await asyncio.wait_for(task, 1)
        assert not decoder_steps

    asyncio.run(exercise())


def test_chat_waits_for_transcriptions_using_same_model_pipeline(monkeypatch, model):
    upload_running = Event()
    upload_can_finish = Event()
    chat_started = Event()
    chat_called_pipeline = Event()

    class Whisper:
        type = "seq2seq_whisper"
        generation_config = SimpleNamespace(is_multilingual=False)

        def __call__(self, audio, **kwargs):
            if not isinstance(audio, dict):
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
        return media_preprocessing._transcribe_audio(asr.decode_audio(wav()), settings)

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
