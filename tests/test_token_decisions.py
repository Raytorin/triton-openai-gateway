# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

import asyncio
import math
from threading import Event
from types import SimpleNamespace

import pytest


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        assert len(messages) == 1 and messages[0]["role"] == "user"
        return messages[0]["content"] + "\nASSISTANT:"

    def encode(self, prompt, *, add_special_tokens):
        assert add_special_tokens is False
        state, _, label = prompt.rpartition("ASSISTANT:")
        assert state and _
        return [1, 2] + ([100 + int(label[1:])] if label else [])

    def __call__(self, prompts, **kwargs):
        return {"input_ids": [self.encode(prompt, **kwargs) for prompt in prompts]}


class Engine:
    def __init__(self):
        self.tokenizer = Tokenizer()
        self.model_config = SimpleNamespace(max_model_len=10, logprobs_mode="raw_logprobs")
        self.calls = []
        self.completed = []
        self.scores = {100: -3, 101: -1, 102: -2}
        self.missing = None

    def get_tokenizer(self):
        return self.tokenizer

    async def generate(self, prompt, params, request_id):
        self.calls.append((prompt, params, request_id))
        logprobs = {
            label_id: SimpleNamespace(logprob=self.scores.get(label_id, -8))
            for label_id in params.logprob_token_ids if label_id != self.missing
        }
        logprobs[999] = SimpleNamespace(logprob=-1)
        yield SimpleNamespace(
            finished=True,
            prompt_token_ids=prompt["prompt_token_ids"],
            outputs=[SimpleNamespace(token_ids=[999], logprobs=[logprobs])],
        )
        self.completed.append(request_id)


@pytest.fixture
def evaluator(monkeypatch):
    from backends.vllm_multimodal.utils import token_decisions

    monkeypatch.setattr(token_decisions, "_sampling_params", lambda ids: SimpleNamespace(logprob_token_ids=ids))
    return token_decisions.evaluate_token_decision


def test_selective_scores_are_normalized_once_across_slices(evaluator):
    engine = Engine()
    options = {f"choice-{i}": str(i) for i in range(130)}
    settings = {
        "profile": "new256",
        "labels": [f"L{i}" for i in range(len(options))],
    }
    engine.scores[101] = -1.4
    engine.scores[229] = -0.7

    response = asyncio.run(evaluator(engine, {
        "state": "plain text",
        "questions": {"route": {"type": "choice", "instructions": "Choose", "criteria": options}},
    }, settings, "request"))

    answer = response["answers"]["route"]
    assert answer["choice"] == "choice-129"
    expected = math.exp(-0.7) / (sum(math.exp(s) for s in engine.scores.values()) + 126 * math.exp(-8))
    assert answer["probabilities"]["choice-129"] == pytest.approx(expected)
    assert math.fsum(answer["probabilities"].values()) == pytest.approx(1)
    assert answer["x_label_mass"] == pytest.approx(math.exp(-0.7) / expected)
    assert response["usage"] == {"input_tokens": 2, "output_tokens": 0}
    assert [len(call[1].logprob_token_ids) for call in engine.calls] == [128, 2]
    assert [call[0] for call in engine.calls] == [{"prompt_token_ids": [1, 2]}] * 2
    assert len({call[2] for call in engine.calls}) == 2
    assert engine.completed == [call[2] for call in engine.calls]


def settings():
    return {"profile": "new256", "labels": ["L0", "L1", "L2"], "label_token_ids": [100, 101, 102]}


def test_noul_and_score_preserve_distinct_semantics(evaluator):
    engine = Engine()
    request = {
        "state": "sample",
        "questions": {
            "yes": {"type": "noul", "instructions": ""},
            "score": {"type": "score", "instructions": "", "criteria": ["low", "medium", "high"]},
        },
    }

    response = asyncio.run(evaluator(engine, request, settings(), "request"))

    assert response["answers"]["yes"]["noul"] == pytest.approx(1 / (1 + math.exp(-2)))
    answer = response["answers"]["score"]
    assert answer["legend"] == {"0": "low", "1": "medium", "2": "high"}
    assert answer["score"] == pytest.approx(answer["probabilities"]["1"] + 2 * answer["probabilities"]["2"])
    assert response["usage"]["input_tokens"] == 4


@pytest.mark.parametrize("request_change, message", [
    ({"images": ["data:image/png;base64,AAAA"]}, "support image"),
    ({"questions": {"q": {"type": "ranking", "instructions": ""}}}, "ranking"),
])
def test_unsupported_requests_do_not_start_inference(evaluator, request_change, message):
    engine = Engine()
    request = {"state": "text", "questions": {"q": {"type": "noul", "instructions": ""}}, **request_change}

    with pytest.raises(ValueError, match=message):
        asyncio.run(evaluator(engine, request, settings(), "request"))
    assert engine.calls == []


def test_verified_label_ids_must_match_checkpoint(evaluator):
    engine = Engine()
    profile = settings() | {"label_token_ids": [100, 999, 102]}
    request = {"state": "text", "questions": {"q": {"type": "noul", "instructions": ""}}}

    with pytest.raises(RuntimeError, match="label.*profile"):
        asyncio.run(evaluator(engine, request, profile, "request"))
    assert engine.calls == []


class CountedTokenizer(Tokenizer):
    def __init__(self):
        self.label_batches = 0

    def __call__(self, prompts, **kwargs):
        self.label_batches += 1
        return super().__call__(prompts, **kwargs)


def test_label_cache_reuses_only_exact_prompt_and_labels_on_the_same_tokenizer(evaluator):
    engine = Engine()
    original = engine.tokenizer = CountedTokenizer()
    request = {"state": "same", "questions": {"q": {"type": "noul"}}}
    profile = settings() | {"label_token_cache_bytes": 4096}

    first = asyncio.run(evaluator(engine, request, profile, "first"))
    second = asyncio.run(evaluator(engine, request, profile, "second"))
    assert first == second
    assert original.label_batches == 1
    assert len(engine.calls) == 2

    wrong_ids = profile | {"label_token_ids": [100, 999, 102]}
    with pytest.raises(RuntimeError, match="label.*profile"):
        asyncio.run(evaluator(engine, request, wrong_ids, "wrong-ids"))
    assert original.label_batches == 1
    assert len(engine.calls) == 2

    asyncio.run(evaluator(engine, request | {"state": "new"}, profile, "new-prompt"))
    reversed_labels = profile | {"labels": ["L1", "L0", "L2"], "label_token_ids": [101, 100, 102]}
    asyncio.run(evaluator(engine, request, reversed_labels, "new-label-order"))
    assert original.label_batches == 3

    replacement = engine.tokenizer = CountedTokenizer()
    assert asyncio.run(evaluator(engine, request, profile, "new-tokenizer")) == first
    assert replacement.label_batches == 1

    other_checkpoint = Engine()
    other_checkpoint.tokenizer = replacement
    assert asyncio.run(evaluator(other_checkpoint, request, profile, "new-checkpoint")) == first
    assert replacement.label_batches == 2


@pytest.mark.parametrize("cache_bytes", [None, 1])
def test_label_cache_is_opt_in_and_skips_entries_over_budget(evaluator, cache_bytes):
    engine = Engine()
    tokenizer = engine.tokenizer = CountedTokenizer()
    request = {"state": "same", "questions": {"q": {"type": "noul"}}}
    profile = settings() if cache_bytes is None else settings() | {"label_token_cache_bytes": cache_bytes}
    for request_id in ("first", "second"):
        asyncio.run(evaluator(engine, request, profile, request_id))
    assert tokenizer.label_batches == 2


def test_label_cache_evicts_entries_within_its_byte_budget(evaluator):
    engine = Engine()
    tokenizer = engine.tokenizer = CountedTokenizer()
    questions = {"q": {"type": "noul"}}
    profile = settings() | {"label_token_cache_bytes": 4096}

    for request_id, state in enumerate(("a", "a", "b", "b", "a")):
        request = {"state": state * 3000, "questions": questions}
        asyncio.run(evaluator(engine, request, profile, str(request_id)))

    assert tokenizer.label_batches == 3


@pytest.mark.parametrize(("limits", "message"), [
    ({"max_questions": 1}, "At most 1 questions"),
    ({"max_options_per_question": 2}, "require 2 to 2 options"),
])
def test_backend_enforces_configured_question_and_option_limits(evaluator, limits, message):
    engine = Engine()
    options = {"a": "A", "b": "B", "c": "C"}
    question = {"type": "choice", "criteria": options}
    request = {"state": "same", "questions": {"q1": question, "q2": question}}

    with pytest.raises(ValueError, match=message):
        asyncio.run(evaluator(engine, request, settings() | limits, "over-limit"))
    assert not engine.calls


def test_cancelling_label_preparation_drains_current_batch_and_skips_remaining_batches(evaluator):
    async def exercise():
        entered = Event()
        leave = Event()

        class BlockingTokenizer(CountedTokenizer):
            def __call__(self, prompts, **kwargs):
                entered.set()
                assert leave.wait(timeout=2)
                return super().__call__(prompts, **kwargs)

        engine = Engine()
        tokenizer = engine.tokenizer = BlockingTokenizer()
        criteria = {str(index): str(index) for index in range(40)}
        request = {"state": "text", "questions": {"q": {"type": "choice", "criteria": criteria}}}
        profile = {"profile": "new256", "labels": [f"L{i}" for i in range(len(criteria))]}
        task = asyncio.create_task(evaluator(engine, request, profile, "cancelled"))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            leave.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert tokenizer.label_batches == 1
        assert not engine.calls

    asyncio.run(exercise())


def test_missing_requested_raw_score_is_a_backend_error(evaluator):
    engine = Engine()
    engine.missing = 101
    request = {"state": "text", "questions": {"q": {"type": "noul", "instructions": ""}}}

    with pytest.raises(RuntimeError, match="scores"):
        asyncio.run(evaluator(engine, request, settings(), "request"))


def test_prompt_matches_the_new256_text_format(evaluator):
    class RecordingTokenizer(Tokenizer):
        def apply_chat_template(self, messages, **kwargs):
            self.rendered = messages[0]["content"]
            return super().apply_chat_template(messages, **kwargs)

    engine = Engine()
    engine.tokenizer = RecordingTokenizer()
    request = {"state": 'line one\n"line two"', "questions": {
        "q": {"type": "choice", "instructions": "Choose", "criteria": {"b": "Second", "a": "First"}},
    }}
    asyncio.run(evaluator(engine, request, settings(), "request"))

    assert engine.tokenizer.rendered == (
        "Decide using the state below. Return only the label of the best option.\n"
        'State:\n"line one\\n\\"line two\\""\nQuestion:\nChoose\nOptions:\nL0: Second\nL1: First'
    )


def test_noncausal_engine_requires_safe_prefill_configuration(evaluator):
    engine = Engine()
    engine.model_config.hf_text_config = SimpleNamespace(is_causal=False)
    engine.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        cache_config=SimpleNamespace(enable_prefix_caching=True),
    )
    request = {"state": "text", "questions": {"q": {"type": "noul", "instructions": ""}}}

    with pytest.raises(RuntimeError, match="prefix caching"):
        asyncio.run(evaluator(engine, request, settings(), "request"))
    assert engine.calls == []


def test_decision_prompt_leaves_room_for_the_scored_token(evaluator):
    engine = Engine()
    engine.model_config.max_model_len = 2
    request = {"state": "text", "questions": {"q": {"type": "noul", "instructions": ""}}}

    with pytest.raises(ValueError, match="context limit"):
        asyncio.run(evaluator(engine, request, settings(), "request"))
    assert engine.calls == []


def test_backend_cannot_mutate_the_prompt_used_to_verify_its_output(evaluator):
    class RewritingEngine(Engine):
        async def generate(self, prompt, params, request_id):
            prompt["prompt_token_ids"][0] = 99
            async for result in super().generate(prompt, params, request_id):
                yield result

    request = {"state": "text", "questions": {"q": {"type": "noul", "instructions": ""}}}
    with pytest.raises(RuntimeError, match="changed the scored prompt tokens"):
        asyncio.run(evaluator(RewritingEngine(), request, settings(), "request"))


def test_the_active_engine_request_is_closed_on_cancellation(evaluator):
    async def exercise():
        entered = asyncio.Event()
        closed = asyncio.Event()

        class BlockingEngine(Engine):
            async def generate(self, prompt, params, request_id):
                self.calls.append(request_id)
                try:
                    entered.set()
                    await asyncio.Future()
                    yield None
                finally:
                    closed.set()

        engine = BlockingEngine()
        request = {"state": "text", "questions": {"q": {"type": "noul", "instructions": ""}}}
        task = asyncio.create_task(evaluator(engine, request, settings(), "request"))
        await asyncio.wait_for(entered.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set()
        assert len(engine.calls) == 1

    asyncio.run(exercise())
