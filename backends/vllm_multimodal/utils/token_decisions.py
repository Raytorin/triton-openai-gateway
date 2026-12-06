# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
import math
from collections import OrderedDict
from contextlib import aclosing
from dataclasses import dataclass, field
from string import Formatter
from sys import getsizeof
from threading import Event, Lock
from uuid import uuid4
from weakref import WeakKeyDictionary


_MAX_PROFILE_LABELS = 256
_MAX_ENGINE_LABELS = 128
_TOKENIZER_LABEL_BATCH = 16
_MAX_LABEL_TOKEN_CACHE_BYTES = 16 * 1024 * 1024
_PROMPT_TEMPLATE = (
    "Decide using the state below. Return only the label of the best option.\n"
    "State:\n{state}\nQuestion:\n{instructions}\nOptions:\n{options}"
)
_PROMPT_FIELDS = {"state", "instructions", "options"}
_TOKENIZER_STATES = WeakKeyDictionary()
_TOKENIZER_STATES_GUARD = Lock()


@dataclass(frozen=True)
class _Profile:
    labels: tuple[str, ...]
    token_ids: tuple[int, ...] | None
    prompt_template: str
    max_questions: int
    max_options: int
    cache_bytes: int


@dataclass(frozen=True)
class _Decision:
    question_id: str
    kind: str
    options: dict
    prompt: list[int]
    label_ids: tuple[int, ...]


@dataclass
class _TokenizerState:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    tokenizer: object | None = None
    entries: OrderedDict[tuple[str, tuple[str, ...]], tuple[tuple[int, ...], int]] = field(
        default_factory=OrderedDict,
    )
    size: int = 0
    budget: int = 0

    def configure(self, tokenizer, budget: int) -> None:
        if self.tokenizer is not tokenizer:
            self.tokenizer = tokenizer
            self.entries.clear()
            self.size = 0
        self.budget = budget
        self._evict()

    def _evict(self) -> None:
        while self.size > self.budget:
            _, (_, size) = self.entries.popitem(last=False)
            self.size -= size
        if not self.entries:
            self.entries.clear()

    def label_ids(self, tokenizer, prompt, tokens, labels, cancelled) -> tuple[int, ...]:
        key = (prompt, labels)
        if cached := self.entries.get(key):
            self.entries.move_to_end(key)
            return cached[0]
        ids = _encode_labels(tokenizer, prompt, tokens, labels, cancelled)
        if self.budget:
            # Charge referenced objects too, even when shared with the profile.
            size = 128 + getsizeof(key) + getsizeof(ids) + getsizeof(prompt)
            size += getsizeof(labels) + sum(getsizeof(label) for label in labels)
            size += sum(getsizeof(token) for token in ids)
            if size <= self.budget:
                self.entries[key] = (ids, size)
                self.size += size
                self._evict()
        return ids


def _read_profile(settings: dict) -> _Profile:
    if settings.get("profile") != "new256":
        raise RuntimeError("Unsupported token decision profile")

    labels = settings.get("labels")
    if (not isinstance(labels, list) or not 2 <= len(labels) <= _MAX_PROFILE_LABELS
            or any(not isinstance(label, str) or not label or label != label.strip()
                   for label in labels) or len(set(labels)) != len(labels)):
        raise RuntimeError("Token decision profile needs 2 to 256 distinct nonempty labels")

    token_ids = settings.get("label_token_ids")
    if token_ids is not None and (
        not isinstance(token_ids, list) or len(token_ids) != len(labels)
        or any(type(token) is not int or token < 0 for token in token_ids)
        or len(set(token_ids)) != len(token_ids)
    ):
        raise RuntimeError("Token decision profile has an invalid expected label ID mapping")

    template = settings.get("prompt_template", _PROMPT_TEMPLATE)
    if not isinstance(template, str):
        raise RuntimeError("Token decision prompt template must be a string")
    fields = set()
    try:
        for _, field, spec, conversion in Formatter().parse(template):
            if field is None:
                continue
            if field not in _PROMPT_FIELDS or spec or conversion is not None:
                raise RuntimeError("Token decision prompt template contains an unsupported placeholder")
            fields.add(field)
    except ValueError as exc:
        raise RuntimeError("Token decision prompt template has invalid braces") from exc
    if fields != _PROMPT_FIELDS:
        raise RuntimeError("Token decision prompt template must include state, instructions and options")

    max_questions = settings.get("max_questions", 32)
    max_options = settings.get("max_options_per_question", _MAX_PROFILE_LABELS)
    if type(max_questions) is not int or max_questions < 1 or type(max_options) is not int or max_options < 2:
        raise RuntimeError("Token decision profile has invalid question or option limits")
    cache_bytes = settings.get("label_token_cache_bytes", 0)
    if type(cache_bytes) is not int or not 0 <= cache_bytes <= _MAX_LABEL_TOKEN_CACHE_BYTES:
        raise RuntimeError("Token decision profile has an invalid label token cache byte budget")

    return _Profile(
        tuple(labels), tuple(token_ids) if token_ids is not None else None, template,
        max_questions, min(max_options, len(labels)), cache_bytes,
    )


def _options(kind: str, criteria) -> dict:
    if kind == "noul":
        if criteria is not None and (not isinstance(criteria, dict) or criteria.keys() - {"true", "false"}):
            raise ValueError("Noul criteria must be an object with true and false descriptions")
        options = dict(criteria or {"false": "False", "true": "True"})
        options.setdefault("false", "False")
        options.setdefault("true", "True")
        return options
    if kind == "choice" and isinstance(criteria, dict) and all(
        isinstance(key, str) and key for key in criteria
    ):
        return criteria
    if kind == "score" and isinstance(criteria, list):
        return {str(i): description for i, description in enumerate(criteria)}
    raise ValueError("Token decisions support choice, noul and score with their matching criteria")


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _check_cancelled(cancelled: Event) -> None:
    if cancelled.is_set():
        raise asyncio.CancelledError


def _encode_labels(
    tokenizer, prompt: str, tokens: list[int], labels: tuple[str, ...], cancelled: Event,
) -> tuple[int, ...]:
    label_ids = []
    for offset in range(0, len(labels), _TOKENIZER_LABEL_BATCH):
        _check_cancelled(cancelled)
        subset = labels[offset:offset + _TOKENIZER_LABEL_BATCH]
        extensions = tokenizer([prompt + label for label in subset], add_special_tokens=False)["input_ids"]
        _check_cancelled(cancelled)
        if len(extensions) != len(subset) or any(not ids or ids[:-1] != tokens for ids in extensions):
            raise RuntimeError("A decision label in the profile is not one token after the answer prefix")
        label_ids.extend(ids[-1] for ids in extensions)
    if len(set(label_ids)) != len(label_ids):
        raise RuntimeError("Token decision profile labels resolve to duplicate token IDs")
    return tuple(label_ids)


def _build_plans(
    tokenizer, request: dict, profile: _Profile, max_model_len: int, cache: _TokenizerState, cancelled: Event,
) -> list[_Decision]:
    _check_cancelled(cancelled)
    state = request.get("state")
    questions = request.get("questions")
    if not isinstance(state, str) or not isinstance(questions, dict) or not questions:
        raise ValueError("A token decision requires a text state and a nonempty questions object")
    if len(questions) > profile.max_questions:
        raise ValueError(f"At most {profile.max_questions} questions are allowed")

    state_json = _json(state)
    decisions = []
    for question_id, question in questions.items():
        _check_cancelled(cancelled)
        if not isinstance(question_id, str) or not question_id or not isinstance(question, dict):
            raise ValueError("Questions must be objects with nonempty IDs")
        kind = question.get("type")
        if kind not in ("choice", "noul", "score"):
            raise ValueError(f"Unsupported token decision question type: {kind}")
        instructions = question.get("instructions", "")
        if not isinstance(instructions, str):
            raise ValueError("Decision instructions must be text")
        options = _options(kind, question.get("criteria"))
        if not 2 <= len(options) <= profile.max_options:
            raise ValueError(f"Token decisions require 2 to {profile.max_options} options")
        labels = profile.labels[:len(options)]
        descriptions = (
            key if value is None or value == "" else value if isinstance(value, str) else _json(value)
            for key, value in options.items()
        )
        content = profile.prompt_template.format(
            state=state_json,
            instructions=instructions,
            options="\n".join(f"{label}: {description}" for label, description in zip(labels, descriptions, strict=True)),
        )
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        _check_cancelled(cancelled)
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        _check_cancelled(cancelled)
        if len(tokens) + 1 > max_model_len:
            raise ValueError("Token decision prompt exceeds the model context limit")

        label_ids = cache.label_ids(tokenizer, prompt, tokens, labels, cancelled)
        if profile.token_ids is not None and label_ids != profile.token_ids[:len(label_ids)]:
            raise RuntimeError("Decision label IDs do not match the checkpoint profile")
        decisions.append(_Decision(question_id, kind, options, tokens, label_ids))
    return decisions


def _sampling_params(token_ids: list[int]):
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    return SamplingParams(
        max_tokens=1,
        temperature=0.0,
        ignore_eos=True,
        detokenize=False,
        logprob_token_ids=token_ids,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )


def _validate_engine(engine) -> int:
    config = engine.model_config
    if config.logprobs_mode != "raw_logprobs":
        raise RuntimeError("Token decisions require the engine logprobs_mode raw_logprobs")
    if getattr(getattr(config, "hf_text_config", None), "is_causal", True) is False:
        if (engine.vllm_config.scheduler_config.enable_chunked_prefill
                or engine.vllm_config.cache_config.enable_prefix_caching):
            raise RuntimeError("Bidirectional decision prefill requires prefix caching and chunked prefill off")
    return config.max_model_len


def _read_scores(result, prompt: list[int], label_ids: list[int]) -> list[float]:
    if result.prompt_token_ids != prompt:
        raise RuntimeError("Decision engine changed the scored prompt tokens")
    if len(result.outputs) != 1:
        raise RuntimeError("Decision engine must return exactly one output")
    output = result.outputs[0]
    if len(output.token_ids) != 1 or output.logprobs is None or len(output.logprobs) != 1:
        raise RuntimeError("Decision engine must return scores for exactly one next token")
    scores = output.logprobs[0]
    # vLLM includes the sampled token alongside the explicitly requested IDs.
    label_set = set(label_ids)
    if not isinstance(scores, dict) or not label_set <= scores.keys() <= label_set | set(output.token_ids):
        raise RuntimeError("Decision engine returned incomplete or unexpected token scores")
    values = [float(scores[token].logprob) for token in label_ids]
    if any(not math.isfinite(value) or value > 1e-6 for value in values):
        raise RuntimeError("Decision engine returned invalid raw logprobs for label scores")
    return values


async def _evaluate_decision(engine, decision: _Decision, request_id: str) -> list[float]:
    scores: list[float] = []
    for offset in range(0, len(decision.label_ids), _MAX_ENGINE_LABELS):
        prompt = {"prompt_token_ids": decision.prompt.copy()}
        ids = list(decision.label_ids[offset:offset + _MAX_ENGINE_LABELS])
        engine_id = f"{request_id}:decision:{uuid4().hex}"
        result = None
        async with aclosing(engine.generate(prompt, _sampling_params(ids), engine_id)) as results:
            async for output in results:
                if output.finished:
                    if result is not None:
                        raise RuntimeError("Decision engine returned multiple final outputs")
                    result = output
        if result is None:
            raise RuntimeError("Decision engine ended before returning final scores")
        scores.extend(_read_scores(result, decision.prompt, ids))
    return scores


def _answer(decision: _Decision, scores: list[float]) -> dict:
    peak = max(scores)
    weights = [math.exp(score - peak) for score in scores]
    total = math.fsum(weights)
    probabilities = [weight / total for weight in weights]
    distribution = dict(zip(decision.options, probabilities, strict=True))
    label_mass = math.exp(peak) * total
    if label_mass > 1 + 1e-5:
        raise RuntimeError("Decision engine returned an invalid raw label probability mass")
    answer = {"type": decision.kind, "x_label_mass": min(label_mass, 1.0)}
    if decision.kind == "noul":
        return {**answer, "noul": distribution["true"]}

    count = len(probabilities)
    top = probabilities.index(max(probabilities))
    if decision.kind == "choice":
        confidence = (count * probabilities[top] - 1) / (count - 1)
        return {
            **answer,
            "choice": list(decision.options)[top],
            "probabilities": distribution,
            "confidence": max(0.0, confidence),
        }
    uniform_spread = math.fsum(abs(i - (count - 1) / 2) for i in range(count)) / count
    spread = math.fsum(abs(i - top) * value for i, value in enumerate(probabilities))
    return {
        **answer,
        "score": math.fsum(i * value for i, value in enumerate(probabilities)),
        "probabilities": distribution,
        "legend": decision.options,
        "confidence": max(0.0, 1 - spread / uniform_spread),
    }


async def evaluate_token_decision(engine, request: dict, settings: dict, request_id: str) -> dict:
    """Score the next-token labels of configured text decision prompts in vLLM."""
    if request.get("images"):
        raise ValueError("Token decision adapter does not support images")
    profile = _read_profile(settings)
    max_model_len = _validate_engine(engine)
    with _TOKENIZER_STATES_GUARD:
        state = _TOKENIZER_STATES.get(engine)
        if state is None:
            _TOKENIZER_STATES[engine] = state = _TokenizerState()
    async with state.lock:
        tokenizer = engine.get_tokenizer()
        state.configure(tokenizer, profile.cache_bytes)
        cancelled = Event()
        worker = asyncio.create_task(asyncio.to_thread(
            _build_plans, tokenizer, request, profile, max_model_len, state, cancelled,
        ))
        try:
            decisions = await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancelled.set()
            drained = asyncio.gather(worker, return_exceptions=True)
            # The native tokenizer call already in progress retains the lock.
            while not drained.done():
                try:
                    await asyncio.shield(drained)
                except asyncio.CancelledError:
                    continue
            raise
    answers = {}
    for decision in decisions:
        scores = await _evaluate_decision(engine, decision, request_id)
        answers[decision.question_id] = _answer(decision, scores)
    return {
        "answers": answers,
        "usage": {"input_tokens": sum(len(decision.prompt) for decision in decisions), "output_tokens": 0},
    }
