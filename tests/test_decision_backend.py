# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import sys
import threading
from threading import local as thread_local
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from test_generation_backend_metadata import TritonRequest, backend, backend_with_engine


SETTINGS = {
    "enabled": True,
    "adapter": "io_processor",
    "operations": ["choice", "ranking"],
    "modalities": ["text", "image"],
    "io_processor_plugin": "fixture_io_processor",
}
QUESTION = {"type": "choice", "instructions": "Choose a color", "criteria": {"r": "red", "b": "blue"}}
PAYLOAD = {"state": "fixture", "questions": {"color": QUESTION}, "images": ["iVBORw0KGgo="]}
RESPONSE = {
    "answers": {"color": {"choice": "r", "probabilities": {"r": 0.9, "b": 0.1}}},
    "margins": {"color": {"r": 1.2, "b": -0.8}},
    "usage": {"prompt_tokens": 3, "images": 1},
}


@pytest.fixture
def decision_setup(backend, monkeypatch):
    model = backend_with_engine(backend)
    model.supported_tasks = {"classify"}
    model.enable_lora = False
    model.output_dtype = np.object_
    model._ongoing_request_count = 0
    model._request_token_metrics = None
    model._stream_progress = backend.model.StreamProgress(0)
    model.decision_settings = SETTINGS
    model._decision_io_processor = None
    model._decision_inference_slots = asyncio.Semaphore(4)
    model._llm_engine.abort = AsyncMock()
    monkeypatch.setattr(backend.model, "RequestTokenAccumulator", lambda: SimpleNamespace(
        observe=lambda _output: None, prompt_tokens=0, generation_tokens=0,
    ))
    monkeypatch.setattr(backend.model.pb_utils.TritonError, "CANCELLED", 2, raising=False)
    monkeypatch.setattr(backend.model.pb_utils.TritonError, "INVALID_ARG", 3, raising=False)
    monkeypatch.setattr(backend.model, "_CANCELLATION_POLL_SECONDS", 0.005)
    exceptions = ModuleType("vllm.exceptions")
    exceptions.VLLMValidationError = type("VLLMValidationError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "vllm.exceptions", exceptions)
    return model


def triton_request(payload, **extra):
    extra.setdefault("text_input", b"")
    request = TritonRequest(decision_request=json.dumps(payload).encode(), **extra)
    responses, status = [], SimpleNamespace(cancelled=False)
    request.get_response_sender = lambda: SimpleNamespace(
        is_cancelled=lambda: status.cancelled,
        send=lambda response, flags: responses.append((response, flags)),
    )
    return request, responses, status


def test_io_decision_dispatch_preserves_native_outputs_and_threadlocal_media(decision_setup):
    model = decision_setup
    request, responses, _ = triton_request(PAYLOAD)
    scheduling_thread = threading.get_ident()
    plugin_state = thread_local()
    events = []

    def pre_process(prompt, request_id):
        assert threading.get_ident() != scheduling_thread
        assert prompt == PAYLOAD
        plugin_state.media = prompt["images"]
        events.append(("pre", request_id))
        return {"prompt_token_ids": [1, 2, 3]}

    def merge_pooling_params():
        return SimpleNamespace(task="classify", extra_kwargs={"images": plugin_state.media})

    async def encode(prompt, pooling_params, request_id):
        events.append(("engine", request_id))
        assert prompt == {"prompt_token_ids": [1, 2, 3]}
        assert pooling_params.task == "classify"
        assert pooling_params.extra_kwargs == {"images": PAYLOAD["images"]}
        yield SimpleNamespace(finished=True, outputs=[0.9], prompt_token_ids=[1, 2, 3])

    def post_process(outputs, request_id):
        events.append(("post", request_id))
        assert len(outputs) == 1 and outputs[0].outputs == [0.9]
        return RESPONSE

    model._decision_io_processor = SimpleNamespace(
        parse_data=lambda payload: payload, pre_process=pre_process,
        merge_pooling_params=merge_pooling_params, post_process=post_process,
    )
    model._llm_engine.encode = encode
    asyncio.run(model._infer(request))

    assert events == [(stage, "metadata-request:engine-id") for stage in ("pre", "engine", "post")]
    [(response, flags)] = responses
    assert flags == 1 and response.error is None
    assert json.loads(response.outputs["text_output"][0]) == RESPONSE
    assert model._ongoing_request_count == 0


@pytest.mark.parametrize("operation", ["score", "noul"])
def test_decision_rejects_operations_that_the_model_did_not_enable(decision_setup, operation):
    model = decision_setup
    request, responses, _ = triton_request({**PAYLOAD, "questions": {"test": {**QUESTION, "type": operation}}})
    model._llm_engine.encode = AsyncMock()
    asyncio.run(model._infer(request))

    [(response, flags)] = responses
    assert flags == 1 and response.error.code == 3
    assert "does not support" in response.error.message
    model._llm_engine.encode.assert_not_awaited()
    assert model._ongoing_request_count == 0


@pytest.mark.parametrize("extra", [{"embedding_request": b'{"input":"test"}'},
                                   {"text_input": b"do a generation"}, {"stream": True}])
def test_decision_rejects_combined_incompatible_inputs(decision_setup, extra):
    model = decision_setup
    request, responses, _ = triton_request(PAYLOAD, **extra)
    asyncio.run(model._infer(request))

    [(response, flags)] = responses
    assert flags == 1 and response.error.code == 3
    assert "cannot be combined" in response.error.message


def test_malformed_decision_output_cannot_be_returned_as_success(decision_setup):
    model = decision_setup
    request, responses, _ = triton_request(PAYLOAD)

    async def encode(*_args):
        yield SimpleNamespace(finished=True)

    model._llm_engine.encode = encode
    model._decision_io_processor = SimpleNamespace(
        parse_data=lambda payload: payload,
        pre_process=lambda **_options: {"prompt_token_ids": [1]},
        merge_pooling_params=lambda: SimpleNamespace(task="classify"),
        post_process=lambda _outputs, **_options: {"answers": {}},
    )
    with pytest.raises(RuntimeError, match="did not answer every question"):
        asyncio.run(model._infer(request))

    [(response, flags)] = responses
    assert flags == 1 and response.error is not None
    assert model._ongoing_request_count == 0


def test_decision_backend_requires_explicit_profile_and_processor(backend, tmp_path):
    config = tmp_path / "gateway.json"
    load = backend.model.load_decision_settings
    assert load(tmp_path) is None
    config.write_text('{"systemone":{"enabled":false}}', encoding="utf-8")
    assert load(tmp_path) is None
    config.write_text(json.dumps({"systemone": SETTINGS}), encoding="utf-8")
    assert load(tmp_path) == SETTINGS
    config.write_text(json.dumps({"systemone": {**SETTINGS, "io_processor_plugin": ""}}), encoding="utf-8")
    with pytest.raises(ValueError, match="io_processor_plugin"):
        load(tmp_path)


def test_token_logprobs_dispatch_uses_backend_evaluator(decision_setup, monkeypatch):
    model = decision_setup
    model.decision_settings = {
        "enabled": True, "adapter": "token_logprobs", "operations": ["choice"], "modalities": ["text"],
        "profile": "new256", "labels": ["A", "B"],
    }
    model.supported_tasks = {"generate"}
    payload = {"state": "fixture", "questions": {"color": QUESTION}}
    request, responses, _ = triton_request(payload)
    module = ModuleType("utils.token_decisions")
    module.evaluate_token_decision = AsyncMock(return_value=RESPONSE)
    monkeypatch.setitem(sys.modules, "utils.token_decisions", module)

    asyncio.run(model._infer(request))

    module.evaluate_token_decision.assert_awaited_once_with(
        model._llm_engine, payload, model.decision_settings, "metadata-request:engine-id",
    )
    [(response, flags)] = responses
    assert flags == 1 and response.error is None
    assert json.loads(response.outputs["text_output"][0]) == RESPONSE


def test_image_only_decision_accepts_whitespace_state(decision_setup):
    model = decision_setup
    model.decision_settings = {**SETTINGS, "modalities": ["image"]}
    request, responses, _ = triton_request({**PAYLOAD, "state": " \n "})

    async def encode(*_args):
        yield SimpleNamespace(finished=True)

    model._llm_engine.encode = encode
    model._decision_io_processor = SimpleNamespace(
        parse_data=lambda payload: payload,
        pre_process=lambda **_options: {"prompt_token_ids": [1]},
        merge_pooling_params=lambda: SimpleNamespace(task="classify"),
        post_process=lambda _outputs, **_options: RESPONSE,
    )
    asyncio.run(model._infer(request))

    [(response, flags)] = responses
    assert flags == 1 and response.error is None


@pytest.mark.parametrize("prompt_count", [1, 6])
def test_cancelled_io_decision_drains_active_encodes_without_dispatching_pending_rows(decision_setup, prompt_count):
    model = decision_setup
    request, responses, status = triton_request(PAYLOAD)

    async def run():
        waiting = asyncio.Event()
        active = min(prompt_count, 4)
        entered, stopped = [], []

        async def encode(*_args):
            entered.append(len(entered))
            try:
                if len(entered) == active:
                    waiting.set()
                await asyncio.Event().wait()
                yield
            finally:
                stopped.append(True)

        model._llm_engine.encode = encode
        model._decision_io_processor = SimpleNamespace(
            parse_data=lambda payload: payload,
            pre_process=lambda **_options: [{"prompt_token_ids": [i]} for i in range(prompt_count)],
            merge_pooling_params=lambda: SimpleNamespace(
                task="classify", clone=lambda: SimpleNamespace(task="classify"),
            ),
            post_process=lambda _outputs, **_options: pytest.fail("Cancelled output reached the plugin"),
        )
        request_task = asyncio.create_task(model._infer(request))
        try:
            await asyncio.wait_for(waiting.wait(), 1)
            status.cancelled = True
            await asyncio.wait_for(asyncio.shield(request_task), 0.3)
        finally:
            if not request_task.done():
                request_task.cancel()
            await asyncio.gather(request_task, return_exceptions=True)
        assert len(entered) == len(stopped) == active

    asyncio.run(run())
    [(response, flags)] = responses
    assert flags == 1 and response.error.code == 2
    assert model._ongoing_request_count == 0


def test_engine_bounds_plugin_fanout_across_requests_and_keeps_each_result_in_order(decision_setup):
    model = decision_setup
    model.decision_settings = {**SETTINGS, "max_concurrent_prompts": 2}
    model._decision_inference_slots = asyncio.Semaphore(2)
    payloads = [{**PAYLOAD, "state": f"request-{index}"} for index in range(2)]
    requests = [triton_request(payload) for payload in payloads]
    active = 0
    peak = 0

    def post_process(outputs, request_id):
        assert [output.outputs for output in outputs] == list(range(5))
        return RESPONSE

    async def encode(prompt, pooling_params, request_id):
        nonlocal active, peak
        index = prompt["prompt_token_ids"][0]
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.003 * (5 - index))
            yield SimpleNamespace(finished=True, outputs=index, prompt_token_ids=[index])
        finally:
            active -= 1

    model._llm_engine.encode = encode
    model._decision_io_processor = SimpleNamespace(
        parse_data=lambda payload: payload,
        pre_process=lambda **_options: [{"prompt_token_ids": [i]} for i in range(5)],
        merge_pooling_params=lambda: SimpleNamespace(
            task="classify", clone=lambda: SimpleNamespace(task="classify"),
        ),
        post_process=post_process,
    )

    async def run():
        await asyncio.gather(*(model._infer(request) for request, _, _ in requests))

    asyncio.run(run())
    assert peak == 2
    assert all(len(responses) == 1 and responses[0][0].error is None for _, responses, _ in requests)
