# SPDX-License-Identifier: Apache-2.0
"""A cancelled transport must stop a vLLM request even between outputs."""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from test_generation_backend_metadata import (
    TritonRequest, backend, backend_with_engine, completion, engine_output,
)


@pytest.fixture
def cancellation_case(backend, monkeypatch):
    model = backend_with_engine(backend)
    model._stream_progress = backend.model.StreamProgress(0)
    model._ongoing_request_count = 0
    model._request_token_metrics = None
    model.supported_tasks = {"generate"}
    model.enable_lora = False
    model.output_dtype = np.object_
    model._llm_engine.abort = AsyncMock()
    monkeypatch.setattr(backend.model, "_CANCELLATION_POLL_SECONDS", 0.005, raising=False)
    monkeypatch.setattr(backend.model, "RequestTokenAccumulator", lambda: SimpleNamespace(
        observe=lambda _output: None, prompt_tokens=0, generation_tokens=0,
    ))
    monkeypatch.setattr(backend.model.pb_utils.TritonError, "CANCELLED", 2, raising=False)
    final = backend.model.pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL
    responses = []
    state = SimpleNamespace(cancelled=False)
    sender = SimpleNamespace(
        send=lambda response, flags: responses.append((response, flags)),
        is_cancelled=lambda: state.cancelled,
    )

    async def enqueue(item):
        _, response, flags = item
        sender.send(response, flags)
        if flags == final:
            model._ongoing_request_count -= 1

    model._enqueue_response = enqueue
    return model, sender, state, responses, final


@pytest.mark.parametrize(("stream", "has_output"), [(True, False), (True, True), (False, False)])
def test_cancelled_backend_request_aborts_stalled_engine(cancellation_case, stream, has_output):
    model, sender, state, responses, final = cancellation_case
    request = TritonRequest(text_input=b"prompt", stream=stream, exclude_input_in_output=True)
    request.get_response_sender = lambda: sender

    async def run():
        waiting = asyncio.Event()
        resume = asyncio.Event()
        closed = asyncio.Event()

        async def generate(*args, **kwargs):
            try:
                if has_output:
                    yield engine_output(completion("A", [10]))
                waiting.set()
                await resume.wait()
                yield engine_output(completion("AB", [10, 11], finish_reason="stop"), finished=True)
            finally:
                closed.set()

        model._llm_engine.generate = generate
        task = asyncio.create_task(model._infer(request))
        try:
            await asyncio.wait_for(waiting.wait(), 1)
            state.cancelled = True
            await asyncio.wait_for(asyncio.shield(task), 0.3)
        finally:
            resume.set()
            await task
        assert closed.is_set()

    asyncio.run(run())
    model._llm_engine.abort.assert_awaited_once_with("metadata-request:engine-id")
    assert [flags for _, flags in responses] == ([0, final] if has_output else [final])
    assert responses[-1][0].error.message == "Request was cancelled"
    assert model._ongoing_request_count == 0


@pytest.mark.parametrize("task_name", ["generate", "token_embed"])
def test_cancelled_during_preparation_does_not_submit_to_engine(backend, cancellation_case, monkeypatch, task_name):
    model, sender, state, responses, final = cancellation_case
    if task_name == "generate":
        request = TritonRequest(text_input=b"prompt", stream=True)
    else:
        monkeypatch.setattr(backend.request, "PoolingParams", SimpleNamespace)
        model.supported_tasks = {"token_embed"}
        model.pooling_model_metadata = None
        request = TritonRequest(embedding_request=b'{"input":"prompt","pooling_task":"token_embed"}')
    request.get_response_sender = lambda: sender

    async def run():
        preparing = asyncio.Event()
        prepared = asyncio.Event()

        async def prepare(built):
            preparing.set()
            await prepared.wait()
            return SimpleNamespace(prompt=built.prompt, vision_usage=None)

        monkeypatch.setattr(backend.model, "make_prompt_preparer", lambda _engine: prepare)
        model._llm_engine.generate = AsyncMock()
        model._llm_engine.encode = AsyncMock()
        task = asyncio.create_task(model._infer(request))
        try:
            await asyncio.wait_for(preparing.wait(), 1)
            state.cancelled = True
            await asyncio.wait_for(asyncio.shield(task), 0.3)
        finally:
            prepared.set()
            await task

    asyncio.run(run())
    model._llm_engine.generate.assert_not_called()
    model._llm_engine.encode.assert_not_called()
    model._llm_engine.abort.assert_not_awaited()
    [(response, flags)] = responses
    assert flags == final and response.error.message == "Request was cancelled"
    assert model._ongoing_request_count == 0


def test_cancelled_media_decode_keeps_preprocessing_slot_until_worker_finishes(backend, cancellation_case, monkeypatch):
    model, sender, state, responses, final = cancellation_case
    request = TritonRequest(text_input=b"prompt", stream=True, image=b"fixture")
    request.get_response_sender = lambda: sender

    async def run():
        semaphore = asyncio.Semaphore(1)
        monkeypatch.setattr(backend.request, "_media_preprocess_semaphore", semaphore)
        loop = asyncio.get_running_loop()
        decoding, cancellation_seen = asyncio.Event(), asyncio.Event()
        finish_decoding = threading.Event()

        def decode(*_args, **_kwargs):
            loop.call_soon_threadsafe(decoding.set)
            assert finish_decoding.wait(2)
            return "prompt"

        def cancelled():
            if state.cancelled:
                loop.call_soon_threadsafe(cancellation_seen.set)
            return state.cancelled

        sender.is_cancelled = cancelled
        monkeypatch.setattr(backend.request, "build_multimodal_prompt", decode)
        model._llm_engine.generate = AsyncMock()
        task = asyncio.create_task(model._infer(request))
        try:
            await asyncio.wait_for(decoding.wait(), 1)
            state.cancelled = True
            await asyncio.wait_for(cancellation_seen.wait(), 0.3)
            await asyncio.sleep(0.03)
            assert semaphore.locked() and not task.done()
        finally:
            finish_decoding.set()
            await asyncio.wait_for(task, 1)
        assert not semaphore.locked()

    asyncio.run(run())
    model._llm_engine.generate.assert_not_called()
    model._llm_engine.abort.assert_not_awaited()
    assert [flags for _, flags in responses] == [final]


def test_cancelled_pooling_aborts_while_waiting_for_the_only_output(backend, cancellation_case, monkeypatch):
    model, sender, state, responses, final = cancellation_case
    monkeypatch.setattr(backend.request, "PoolingParams", SimpleNamespace)
    model.supported_tasks = {"token_embed"}
    model.pooling_model_metadata = None
    request = TritonRequest(embedding_request=b'{"input":"prompt","pooling_task":"token_embed"}')
    request.get_response_sender = lambda: sender

    async def run():
        waiting = asyncio.Event()
        resume = asyncio.Event()
        closed = asyncio.Event()

        async def encode(*args, **kwargs):
            try:
                waiting.set()
                await resume.wait()
                yield SimpleNamespace(finished=True)
            finally:
                closed.set()

        model._llm_engine.encode = encode
        task = asyncio.create_task(model._infer(request))
        try:
            await asyncio.wait_for(waiting.wait(), 1)
            state.cancelled = True
            await asyncio.wait_for(asyncio.shield(task), 0.3)
            assert closed.is_set()
        finally:
            resume.set()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    model._llm_engine.abort.assert_awaited_once_with("metadata-request:engine-id")
    [(response, flags)] = responses
    assert flags == final and response.error.message == "Request was cancelled"
    assert model._ongoing_request_count == 0


def test_final_output_disarms_the_cancellation_watch(cancellation_case):
    model, sender, state, responses, final = cancellation_case
    request = TritonRequest(text_input=b"prompt", stream=True)
    request.get_response_sender = lambda: sender

    async def generate(*args, **kwargs):
        yield engine_output(completion("A", [10], finish_reason="stop"), finished=True)
        state.cancelled = True
        await asyncio.sleep(0.03)

    model._llm_engine.generate = generate
    asyncio.run(model._infer(request))
    model._llm_engine.abort.assert_not_awaited()
    [(response, flags)] = responses
    assert flags == final and response.error is None
    assert model._ongoing_request_count == 0


def test_engine_timeout_still_follows_backend_error_path(cancellation_case):
    model, sender, _, responses, final = cancellation_case
    request = TritonRequest(text_input=b"prompt", stream=True)
    request.get_response_sender = lambda: sender

    async def generate(*args, **kwargs):
        yield engine_output(completion("A", [10]))
        raise TimeoutError("engine failed")

    model._llm_engine.generate = generate
    with pytest.raises(TimeoutError, match="engine failed"):
        asyncio.run(model._infer(request))
    model._llm_engine.abort.assert_not_awaited()
    assert [flags for _, flags in responses] == [0, final]
    assert responses[-1][0].error.message == "Error generating stream: engine failed"
    assert model._ongoing_request_count == 0


def test_slow_cancellation_check_never_blocks_the_loop_or_outlives_final(cancellation_case):
    model, sender, _, responses, final = cancellation_case
    request = TritonRequest(text_input=b"prompt", stream=True)
    request.get_response_sender = lambda: sender

    async def run():
        loop = asyncio.get_running_loop()
        checking = asyncio.Event()
        engine_waiting = threading.Event()
        finish = asyncio.Event()
        output_ready = asyncio.Event()
        release_check = threading.Event()
        check_completed = threading.Event()
        check_threads = []
        send = sender.send

        def check_cancelled():
            check_threads.append(threading.get_ident())
            if engine_waiting.is_set():
                loop.call_soon_threadsafe(checking.set)
                release_check.wait(0.5)
                check_completed.set()
            return False

        def send_response(response, flags):
            if flags == final:
                assert check_completed.is_set()
            send(response, flags)

        async def generate(*args, **kwargs):
            engine_waiting.set()
            await finish.wait()
            output_ready.set()
            yield engine_output(completion("A", [10], finish_reason="stop"), finished=True)

        sender.is_cancelled = check_cancelled
        sender.send = send_response
        model._llm_engine.generate = generate
        task = asyncio.create_task(model._infer(request))
        try:
            await asyncio.wait_for(checking.wait(), 1)
            assert threading.get_ident() not in check_threads
            finish.set()
            await asyncio.wait_for(output_ready.wait(), 1)
            assert not check_completed.is_set()
            assert not responses
        finally:
            finish.set()
            release_check.set()
            await asyncio.wait_for(task, 1)

    asyncio.run(run())
    assert [flags for _, flags in responses] == [final]
    assert model._ongoing_request_count == 0
