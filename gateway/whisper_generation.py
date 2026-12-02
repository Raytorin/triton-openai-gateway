# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Any, Literal
import zlib

from .cpu_work import checkpoint

if TYPE_CHECKING:
    import numpy as np


TimestampMode = Literal["segment", "word", "both"]


@dataclass(frozen=True)
class Timestamp:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class TranscriptionSegment(Timestamp):
    seek: int
    tokens: tuple[int, ...]
    temperature: float
    avg_logprob: float
    compression_ratio: float
    no_speech_prob: float


@dataclass(frozen=True)
class _TimedTranscription:
    text: str
    language: str | None
    segments: tuple[TranscriptionSegment, ...]
    words: tuple[Timestamp, ...]


def transcribe_timed(
    pipeline: Any,
    audio: np.ndarray,
    *,
    timestamps: TimestampMode,
    duration: float,
    generate_kwargs: dict[str, Any],
) -> _TimedTranscription:
    import torch
    from transformers.models.whisper.tokenization_whisper import LANGUAGES, _collate_word_timestamps

    model = pipeline.model
    config = pipeline.generation_config
    extractor = pipeline.feature_extractor
    features = extractor(
        audio,
        sampling_rate=extractor.sampling_rate,
        padding="max_length",
        max_length=max(audio.size, extractor.n_samples),
        truncation=False,
        return_attention_mask=True,
        return_tensors="pt",
    )
    capture_words = timestamps in {"word", "both"}
    capture_segments = timestamps in {"segment", "both"}
    native_config = deepcopy(config)
    native_config.return_dict_in_generate = True
    native_config.output_scores = capture_segments
    # Keep the sampled token sequence aligned with its score rows.
    native_config.num_beams = 1
    generate_kwargs = dict(generate_kwargs)
    native_config.do_sample = generate_kwargs.pop("do_sample")
    model_config = model.model.config
    attention_implementation = model_config._attn_implementation
    # The caller holds the shared model lock. Before timestamp splitting the
    # native window has its accepted decode's scores; the ASR pipeline drops them.
    native_fallback = model._need_fallback
    original_instance_fallback = vars(model).get("_need_fallback")
    seek: int | None = None
    no_speech_probability: float | None = None

    def observe_window(position):
        nonlocal seek, no_speech_probability
        checkpoint()
        seek = int(position[0, 0].item())
        no_speech_probability = None

    handle = None
    if capture_segments:
        transcript_start_id = config.decoder_start_token_id
        # Whisper places <|nocaptions|> immediately before <|notimestamps|>.
        # Match the ID used by Transformers' native silence detector.
        silence_id = config.no_timestamps_token_id - 1
        if silence_id < 0 or silence_id in (pipeline.tokenizer.unk_token_id, config.eos_token_id):
            raise RuntimeError("The Whisper checkpoint does not expose its no-speech token")
        output_head = model.get_output_embeddings()

        def observe_prefill(_decoder, _args, kwargs, output):
            nonlocal no_speech_probability
            ids = kwargs.get("input_ids")
            if seek is None or no_speech_probability is not None or ids is None:
                return
            positions = (ids[0] == transcript_start_id).nonzero()
            if positions.numel():
                # The Whisper decoder predicts no speech at the start-of-transcript
                # position, which comes after any user-supplied prompt tokens.
                hidden = output.last_hidden_state[0, int(positions[-1].item())]
                no_speech_probability = float(output_head(hidden).float().softmax(-1)[silence_id])

        handle = model.model.decoder.register_forward_hook(observe_prefill, with_kwargs=True)

    def keep_diagnostics(seek_sequence, seek_outputs, index, processors, generation_config, vocab_size, temperature):
        decision = native_fallback(
            seek_sequence, seek_outputs, index, processors, generation_config, vocab_size, temperature,
        )
        checkpoint()
        result = seek_outputs[index]
        if capture_segments:
            if seek is None or no_speech_probability is None:
                raise RuntimeError("Whisper did not expose its native segment diagnostics")
            # Whisper's diagnostics describe the complete accepted decode window;
            # multiple segments from the window share these measured values.
            avg_logprob = float(model._retrieve_avg_logprobs(result["scores"], seek_sequence, temperature))
            text = pipeline.tokenizer.decode(seek_sequence.tolist(), skip_special_tokens=True).strip().encode("utf-8")
            ratio = len(text) / len(zlib.compress(text))
            if not isfinite(avg_logprob) or not 0.0 <= no_speech_probability <= 1.0:
                raise RuntimeError("Whisper returned invalid segment diagnostics")
            result["diagnostics"] = (seek, float(temperature), avg_logprob, ratio, no_speech_probability)

        # Attention maps, scores and caches can be large. Timestamp alignment
        # already consumed them and later windows only need compact token data.
        for name in tuple(result):
            if name not in {"sequences", "token_timestamps", "diagnostics"}:
                del result[name]
        return decision

    model._need_fallback = keep_diagnostics
    try:
        checkpoint()
        with torch.inference_mode():
            native = model.generate(
                input_features=features.input_features.to(model.device, dtype=model.dtype),
                attention_mask=features.attention_mask.to(model.device),
                generation_config=native_config,
                return_timestamps=True,
                return_token_timestamps=capture_words,
                return_segments=True,
                return_dict_in_generate=True,
                force_unique_generate_call=False,
                monitor_progress=observe_window,
                **generate_kwargs,
            )
    finally:
        if handle is not None:
            handle.remove()
        if original_instance_fallback is None:
            del model._need_fallback
        else:
            model._need_fallback = original_instance_fallback
        model_config._attn_implementation = attention_implementation

    segments = native["segments"][0]
    if getattr(config, "is_multilingual", None) is False:
        language = "english"
    else:
        code = generate_kwargs.get("language")
        if code is None and segments:
            language_ids = {value: key[2:-2] for key, value in (getattr(config, "lang_to_id", None) or {}).items()}
            first = segments[0]
            prefix = first["result"]["sequences"][:first["idxs"][0]].tolist()
            code = next((language_ids[value] for value in reversed(prefix) if value in language_ids), None)
        language = LANGUAGES.get(code, code)

    return _assemble_transcription(
        pipeline.tokenizer, segments, language, duration, config.no_timestamps_token_id + 1,
        timestamps, _collate_word_timestamps,
    )


def _bounded_time(start: float, end: float, duration: float) -> tuple[float, float]:
    if not (isfinite(start) and isfinite(end) and 0 <= start <= end):
        raise RuntimeError("Whisper returned invalid timestamps")
    return min(start, duration), min(end, duration)


def _assemble_transcription(tokenizer, segments, language, duration, timestamp_begin, mode, collate):
    transcript_ids = []
    segment_times = []
    word_times = []
    specials = set(tokenizer.all_special_ids)
    for native in segments:
        tokens = native["tokens"].tolist()
        indices = [i for i, value in enumerate(tokens) if value < timestamp_begin and value not in specials]
        text_ids = [tokens[i] for i in indices]
        transcript_ids.extend(text_ids)
        text = tokenizer.decode(text_ids, skip_special_tokens=True)
        if not text.strip():
            continue
        start, end = _bounded_time(float(native["start"]), float(native["end"]), duration)

        if mode in {"segment", "both"}:
            seek, temperature, avg_logprob, ratio, probability = native["result"]["diagnostics"]
            segment_times.append(TranscriptionSegment(
                text.strip(), start, end, seek, tuple(tokens), temperature, avg_logprob, ratio, probability,
            ))

        if mode in {"word", "both"}:
            # The returned times align one-to-one with original token IDs.
            # Decode the language separately so it cannot shift that alignment.
            times = [round(value, 2) for value in native["token_timestamps"].tolist()]
            if len(times) != len(tokens):
                raise RuntimeError("Whisper returned an inconsistent token alignment")
            intervals = [(times[i - 1] if i else round(start, 2), times[i]) for i in indices]
            for word in collate(tokenizer, text_ids, intervals, language, False):
                label = word["text"].strip()
                if label:
                    word_times.append(Timestamp(label, *_bounded_time(*word["timestamp"], duration)))

    # Byte-pair tokens on opposite sides of a segment boundary can form one
    # character. Decode the full transcript from the original token order.
    transcript = tokenizer.decode(transcript_ids, skip_special_tokens=True).strip()
    return _TimedTranscription(transcript, language, tuple(segment_times), tuple(word_times))
