# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0
"""Exercise the production backend serializer and completion log on CPU.

Only unavailable Triton/vLLM boundaries and unrelated media/engine setup are
substituted. Serialization, request execution, config registration and logging
come from the complete production modules.
"""
import asyncio
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest


BACKEND = Path(__file__).resolve().parents[1] / "backends" / "vllm_multimodal"


class Tensor:
    def __init__(self, name, values):
        self.name = name
        self.values = values

    def as_numpy(self):
        return self.values


class InferenceResponse:
    def __init__(self, *, output_tensors=(), error=None):
        self.outputs = {tensor.name: tensor.as_numpy() for tensor in output_tensors}
        self.error = error


class TritonError:
    UNAVAILABLE = 1

    def __init__(self, message, code=None):
        self.message = message
        self.code = code


class TritonRequest:
    def __init__(self, **inputs):
        self.inputs = {name: Tensor(name, np.asarray([value])) for name, value in inputs.items()}

    def request_id(self):
        return "metadata-request"

    def parameters(self):
        return "{}"


class Logger:
    def __init__(self):
        self.events = []

    def log_info(self, message):
        self.events.append(json.loads(message))

    log_warn = log_info
    log_error = log_info


class SamplingParams:
    @classmethod
    def from_dict(cls, _parameters, _logger):
        return SimpleNamespace(lora_name=None)


def _module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setenv("LOG_FORMAT", "json")
    modules = {
        "utils": _module("utils", __path__=[str(BACKEND / "utils")]),
        "triton_python_backend_utils": _module(
            "triton_python_backend_utils", Tensor=Tensor, InferenceResponse=InferenceResponse,
            get_input_tensor_by_name=lambda request, name: request.inputs.get(name),
            TritonError=TritonError, TRITONSERVER_RESPONSE_COMPLETE_FINAL=1,
        ),
        "vllm.inputs": _module("vllm.inputs", TokensPrompt=object),
        "vllm.lora.request": _module("vllm.lora.request", LoRARequest=object),
        "vllm.outputs": _module("vllm.outputs", PoolingRequestOutput=object, RequestOutput=object),
        "vllm.pooling_params": _module("vllm.pooling_params", PoolingParams=object),
        "vllm.utils": _module("vllm.utils", random_uuid=lambda: "engine-id"),
        "vllm.engine.arg_utils": _module("vllm.engine.arg_utils", AsyncEngineArgs=object),
        "utils.vllm_backend_utils": _module(
            "utils.vllm_backend_utils", TritonSamplingParams=SamplingParams,
            build_async_engine_client_from_engine_args=object,
        ),
        "utils.media": _module(
            "utils.media", build_multimodal_prompt=lambda prompt, **kwargs: prompt,
            parse_media_parameters=lambda value: {},
        ),
        "utils.metrics": _module(
            "utils.metrics", RequestTokenAccumulator=object, RequestTokenMetrics=object,
            VllmStatLoggerFactory=object,
        ),
    }
    # Restore imports before callers await anything; module globals keep their
    # own boundary substitutes without altering the rest of the pytest suite.
    with ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules, modules))
        request_module = _load("utils.request", BACKEND / "utils" / "request.py")
        model_module = _load("metadata_test_model", BACKEND / "model.py")
        policy_module = _load("metadata_test_policy", BACKEND.parent / "vllm_deepseek" / "policy.py")
        vision_usage_module = sys.modules["utils.vision_usage"]
    return SimpleNamespace(request=request_module, model=model_module, policy=policy_module,
                           vision_usage=vision_usage_module)


def completion(text="", token_ids=(), *, index=0, finish_reason=None, stop_reason=None):
    return SimpleNamespace(
        index=index, text=text, token_ids=token_ids, finish_reason=finish_reason,
        stop_reason=stop_reason, cumulative_logprob=None, logprobs=None,
    )


def engine_output(*outputs, finished=False, prompt_ids=(1, 2)):
    return SimpleNamespace(
        request_id="engine-id", prompt="PRIVATE PROMPT", prompt_token_ids=prompt_ids,
        outputs=list(outputs), finished=finished,
    )


def generation_request(backend, *, metadata=True, legacy_tokens=True, logger=None, snapshots=()):
    async def generate(*args, **kwargs):
        for snapshot in snapshots:
            yield snapshot

    request = backend.request.GenerateRequest(
        TritonRequest(text_input=b"PRIVATE PROMPT", stream=True, exclude_input_in_output=True,
                      return_generation_metadata=metadata,
                      return_num_output_tokens=legacy_tokens),
        generate, np.object_, logger or Logger(), model_name="fixture-model",
    )
    request.additional_outputs = {
        "return_finish_reason": False, "return_cumulative_logprob": False,
        "return_logprobs": False, "return_num_input_tokens": False,
        "return_num_output_tokens": legacy_tokens, "return_generation_metadata": metadata,
    }
    return request


def metadata(response):
    tensor = response.outputs.get("generation_metadata")
    assert tensor is not None, "opted-in generation_metadata must reach the Triton response"
    assert tensor.shape == (1,)
    return json.loads(tensor[0])


@pytest.mark.parametrize("count", [0, 1])
def test_metadata_uses_the_engine_cache_count_including_zero(backend, count):
    request = generation_request(backend)
    snapshot = engine_output(completion("x", [10]))
    snapshot.num_cached_tokens = count
    assert metadata(request.create_response(snapshot, {}, False))["cached_tokens"] == count


def test_nonstreaming_terminal_response_retains_earlier_cache_facts(backend):
    first = engine_output(completion("x", [10]))
    first.num_cached_tokens = 1
    terminal = engine_output(completion("xy", [10, 11], finish_reason="stop"),
                             finished=True, prompt_ids=None)
    request = generation_request(backend, snapshots=[first, terminal])

    async def collect():
        return [snapshot async for snapshot in request.execute()]

    responses = asyncio.run(collect())
    facts = metadata(request.create_response(responses[-1], {}, False))
    assert facts["prompt_tokens"] == 2
    assert facts["cached_tokens"] == 1


def test_metadata_is_cumulative_while_legacy_counts_and_terminal_text_stay_delta(backend):
    request = generation_request(backend)
    snapshots = [
        engine_output(completion("A", [10])),
        engine_output(completion("ABC", [10, 11, 12])),
        engine_output(completion("ABC", [10, 11, 12], finish_reason="length"), finished=True),
    ]
    state = {}
    responses = [request.create_response(snapshot, state, False) for snapshot in snapshots]
    assert [response.outputs["text_output"].tolist() for response in responses] == [[b"A"], [b"BC"], [b""]]
    assert [response.outputs["num_output_tokens"].tolist() for response in responses] == [[1], [2], [0]]
    envelopes = [metadata(response) for response in responses]
    assert [item["outputs"][0]["completion_tokens"] for item in envelopes] == [1, 3, 3]
    assert envelopes[0] == {
        "version": 1, "finished": False, "prompt_tokens": 2,
        "outputs": [{"index": 0, "finish_reason": None, "stop_reason": None,
                     "completion_tokens": 1, "first_token_id": 10, "last_token_id": 10}],
    }
    assert envelopes[-1] == {
        "version": 1, "finished": True, "prompt_tokens": 2,
        "outputs": [{"index": 0, "finish_reason": "length", "stop_reason": None,
                     "completion_tokens": 3, "first_token_id": 10, "last_token_id": 12}],
    }


def test_metadata_preserves_eos_stop_string_empty_tokens_and_multiple_choices(backend):
    request = generation_request(backend)
    response = request.create_response(engine_output(
        completion("", [2], index=4, finish_reason="stop", stop_reason=2),
        completion("done", [31, 32], index=7, finish_reason="stop", stop_reason="PRIVATE STOP"),
        completion("", [], index=9, finish_reason="length"),
        finished=True, prompt_ids=None,
    ), {}, False)
    assert metadata(response) == {
        "version": 1, "finished": True, "prompt_tokens": None,
        "outputs": [
            {"index": 4, "finish_reason": "stop", "stop_reason": 2,
             "completion_tokens": 1, "first_token_id": 2, "last_token_id": 2},
            {"index": 7, "finish_reason": "stop", "stop_reason": "PRIVATE STOP",
             "completion_tokens": 2, "first_token_id": 31, "last_token_id": 32},
            {"index": 9, "finish_reason": "length", "stop_reason": None,
             "completion_tokens": 0, "first_token_id": None, "last_token_id": None},
        ],
    }


@pytest.mark.parametrize("include_flag", [False, True])
def test_legacy_requests_do_not_gain_metadata_output(backend, include_flag):
    request = generation_request(backend, metadata=False)
    if not include_flag:
        del request.additional_outputs["return_generation_metadata"]
    response = request.create_response(engine_output(completion("x", [3])), {}, False)
    assert set(response.outputs) == {"text_output", "num_output_tokens"}


def test_metadata_flag_is_read_from_triton_request(backend):
    request = generation_request(backend)
    assert request._get_input_tensors()[-1].get("return_generation_metadata") is True


@pytest.mark.parametrize("with_deepseek_policy", [False, True])
def test_metadata_registration_is_optional_and_idempotent_for_shared_backends(backend, with_deepseek_policy):
    class Config:
        def __init__(self):
            self.value = {"input": [], "output": []}

        def as_dict(self):
            return self.value

        def add_input(self, value):
            self.value["input"].append(value)

        def add_output(self, value):
            self.value["output"].append(value)

        def set_model_transaction_policy(self, value):
            pass

        def set_max_batch_size(self, value):
            pass

    backend_class = backend.model.TritonPythonModel
    if with_deepseek_policy:
        backend_class = type("DeepSeekBackend", (backend.policy.GenerationOnlyModel, backend_class), {})
    config = Config()
    backend_class.auto_complete_config(config)
    backend_class.auto_complete_config(config)
    assert [item for item in config.value["input"] if item["name"] == "return_generation_metadata"] == [
        {"name": "return_generation_metadata", "data_type": "TYPE_BOOL", "dims": [1], "optional": True}]
    assert [item for item in config.value["output"] if item["name"] == "generation_metadata"] == [
        {"name": "generation_metadata", "data_type": "TYPE_STRING", "dims": [1]}]


@pytest.mark.parametrize("prior_text, expected_level, empty", [("", "WARNING", True), ("PRIVATE ANSWER", "INFO", False)])
def test_completion_diagnostic_is_once_and_uses_whole_generation_without_text(backend, prior_text, expected_level, empty):
    logger = Logger()
    request = generation_request(backend, logger=logger, snapshots=[
        engine_output(completion(prior_text, [10])),
        engine_output(completion("", [10, 11], finish_reason="stop", stop_reason="PRIVATE STOP"), finished=True),
    ])

    async def collect():
        return [snapshot async for snapshot in request.execute()]

    asyncio.run(collect())
    completed = [event for event in logger.events if event["event"] == "generation.completed"]
    assert len(completed) == 1
    event = completed[0]
    assert event["level"] == expected_level
    assert event["model"] == "fixture-model" and event["request_id"] == "metadata-request"
    assert event["engine_request_id"] == "metadata-request:engine-id"
    assert event["prompt_tokens"] == 2
    assert event["outputs"] == [{
        "index": 0, "finish_reason": "stop", "completion_tokens": 2,
        "first_token_id": 10, "last_token_id": 11, "empty_text": empty,
        "stop_reason_type": "str", "stop_reason_length": 12,
    }]
    logged = json.dumps(logger.events)
    assert "PRIVATE PROMPT" not in logged and "PRIVATE ANSWER" not in logged and "PRIVATE STOP" not in logged


def test_eos_completion_diagnostic_keeps_numeric_stop_id(backend):
    logger = Logger()
    request = generation_request(backend, logger=logger, snapshots=[
        engine_output(completion("", [2], finish_reason="stop", stop_reason=2), finished=True),
    ])

    async def collect():
        return [snapshot async for snapshot in request.execute()]

    asyncio.run(collect())
    completed = [event for event in logger.events if event["event"] == "generation.completed"]
    assert len(completed) == 1
    assert completed[0]["level"] == "WARNING"
    assert completed[0]["outputs"][0]["stop_reason"] == 2


def test_native_preparer_input_identity_and_usage_are_used_by_generate(backend):
    PreparedEnginePrompt = backend.vision_usage.PreparedEnginePrompt
    request = generation_request(backend)
    engine_input = {'type': 'multimodal', 'prompt_token_ids': [1, 2, 3]}
    facts = {'status': 'available', 'source': 'engine', 'unit': 'embedding_positions',
             'by_source': {'image': 2}}
    calls = []
    async def prepare(built):
        calls.append(built)
        return PreparedEnginePrompt(engine_input, facts)
    async def generate(prompt, *args, **kwargs):
        assert prompt is engine_input
        yield engine_output(completion('answer', [1], finish_reason='stop'), finished=True)
    request.prompt_preparer = prepare
    request.executor_callback = generate
    async def collect():
        return [snapshot async for snapshot in request.execute()]
    snapshots = asyncio.run(collect())
    assert len(calls) == 1
    assert metadata(request.create_response(snapshots[0], {}, False))['vision_usage'] == facts


def test_native_preparation_failure_never_calls_generate(backend):
    request = generation_request(backend)
    async def prepare(built):
        raise RuntimeError('native processor failed')
    def generate(*args, **kwargs):
        pytest.fail('must not retry raw after native processor failure')
    request.prompt_preparer = prepare
    request.executor_callback = generate
    async def collect():
        return [snapshot async for snapshot in request.execute()]
    with pytest.raises(RuntimeError, match='native processor failed'):
        asyncio.run(collect())


def backend_with_engine(backend, *, errored=False, health_check=False):
    model = backend.model.TritonPythonModel()
    model.args = {"model_name": "fixture-model"}
    model.model_config = {"name": "fixture-model"}
    model.logger = Logger()
    model._enable_health_check = health_check
    model._engine_health_lock = threading.Lock()
    model._reload_on_engine_failure = False
    model._engine_reload_requested = False
    model._is_healthy = True
    model._llm_engine = SimpleNamespace(errored=errored)
    model._llm_engine_shutdown_event = threading.Event()
    model._event_thread = threading.current_thread()
    model._event_loop = SimpleNamespace(is_running=lambda: True, is_closed=lambda: False)
    return model


def test_model_readiness_tracks_local_engine_lifecycle(backend):
    assert backend.model.TritonPythonModel().is_ready() is False
    model = backend_with_engine(backend)
    assert model.is_ready() is True
    model._llm_engine.errored = True
    assert model.is_ready() is False
    model = backend_with_engine(backend)
    model._llm_engine_shutdown_event.set()
    assert model.is_ready() is False


@pytest.mark.parametrize("health_check", [False, True])
def test_execute_rejects_a_dead_engine_and_respects_legacy_unload(backend, monkeypatch, health_check):
    model = backend_with_engine(backend, errored=True, health_check=health_check)
    unloaded = []
    monkeypatch.setattr(backend.model.pb_utils, "unload_model", unloaded.append, raising=False)

    def unexpected_request(_request):
        pytest.fail("a dead engine must be rejected before request dispatch")

    monkeypatch.setattr(model, "_verify_loras", unexpected_request)
    for _ in range(2):
        sent = []

        def send(response, flags):
            sent.append((response, flags))

        request = TritonRequest()
        request.get_response_sender = lambda: SimpleNamespace(send=send)
        assert model.execute([request]) is None
        (response, flags), = sent
        assert response.error.code == TritonError.UNAVAILABLE
        assert flags == backend.model.pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL
    assert unloaded == (["fixture-model"] if health_check else [])


def test_opted_in_model_recovers_only_after_confirmed_engine_failure(backend, monkeypatch):
    model = backend_with_engine(backend, health_check=True)
    model.args["model_version"] = "2"
    model._reload_on_engine_failure = True
    scheduled = []
    monkeypatch.setattr(
        backend.model, "schedule_reload", lambda name, **kwargs: scheduled.append((name, kwargs)) or True,
    )
    monkeypatch.setattr(backend.model, "_ENGINE_FAILURE_POLL_SECONDS", 0.001)
    monkeypatch.setattr(
        backend.model.pb_utils, "unload_model", lambda _: pytest.fail("legacy unload races recovery"),
        raising=False,
    )

    # An optional health check can fail before vLLM confirms engine death.
    model._mark_engine_unhealthy()
    assert not model.is_ready()
    assert scheduled == []

    async def observe_failure_without_an_inference_request():
        asyncio.get_running_loop().call_soon(setattr, model._llm_engine, "errored", True)
        await asyncio.wait_for(model._observe_engine_failure(), timeout=1)

    asyncio.run(observe_failure_without_an_inference_request())
    model._mark_engine_unhealthy()
    assert scheduled == [("fixture-model", {"model_version": "2"})]


def test_engine_failure_observer_stops_on_model_shutdown(backend, monkeypatch):
    model = backend_with_engine(backend, errored=True)
    model._reload_on_engine_failure = True
    model._llm_engine_shutdown_event.set()
    monkeypatch.setattr(
        backend.model, "schedule_reload", lambda *_args, **_kwargs: pytest.fail("model is shutting down"),
    )
    asyncio.run(model._observe_engine_failure())


@pytest.mark.parametrize("loop_closed", [False, True])
def test_model_starts_recovery_poll_only_with_active_engine_loop(backend, monkeypatch, tmp_path, loop_closed):
    model = backend.model.TritonPythonModel()
    steps = []
    diagnostics = SimpleNamespace(
        start_session=lambda name: steps.append(("begin", name)),
        mark_session_ready=lambda: steps.append(("ready", model.is_ready())),
    )
    monkeypatch.setitem(sys.modules, "vllm_engine_diagnostics", diagnostics)
    monkeypatch.setattr(backend.model, "reload_enabled", lambda name: name == "fixture-model")
    monkeypatch.setattr(backend.model.pb_utils, "Logger", Logger(), raising=False)
    monkeypatch.setattr(
        backend.model.pb_utils, "get_output_config_by_name",
        lambda *_args: {"data_type": "TYPE_STRING"}, raising=False,
    )
    monkeypatch.setattr(backend.model.pb_utils, "triton_string_to_numpy", lambda _: np.object_, raising=False)
    monkeypatch.setattr(backend.model.pb_utils, "get_model_dir", lambda: str(tmp_path), raising=False)
    monkeypatch.setattr(model, "_init_engine_args", lambda: setattr(
        model, "_aync_engine_args", SimpleNamespace(disable_log_stats=True),
    ))
    monkeypatch.setattr(model, "_setup_metrics", lambda: None)
    monkeypatch.setattr(model, "_response_loop", lambda: None)

    async def init():
        loop = asyncio.get_running_loop()
        if loop_closed:
            loop = asyncio.new_event_loop()
            loop.close()

        def start_engine():
            steps.append(("engine",))
            model._llm_engine = SimpleNamespace(errored=False)
            model._llm_engine_shutdown_event = asyncio.Event()
            model._event_loop = loop
            model.supported_tasks = ("generate",)

        started = asyncio.Event()

        async def observe():
            steps.append(("observe", model.is_ready()))
            started.set()

        monkeypatch.setattr(model, "_init_engine", start_engine)
        monkeypatch.setattr(model, "_observe_engine_failure", observe)
        model.initialize({"model_config": '{"name": "fixture-model", "parameters": {}}'})
        if not loop_closed:
            await asyncio.wait_for(started.wait(), timeout=1)
        model._response_thread.join(timeout=1)

    asyncio.run(init())
    assert steps[:2] == [("begin", "fixture-model"), ("engine",)]
    if loop_closed:
        assert len(steps) == 2
        assert not model.is_ready()
        assert any(event["event"] == "backend.engine_observer_unavailable" for event in model.logger.events)
    else:
        assert steps[2:] == [("ready", True), ("observe", True)]


def test_stream_progress_excludes_idle_time_between_waits():
    from backends.vllm_multimodal.utils.engine_health import StreamProgress

    progress = StreamProgress(60)
    assert progress.check_stall(100) is None
    progress.started_waiting(100)
    assert progress.waiting == 1
    assert progress.check_stall(159) is None
    progress.ended_waiting()
    assert progress.waiting == 0
    assert progress.check_stall(200) is None
    progress.started_waiting(200)
    assert progress.check_stall(259) is None
    assert progress.check_stall(260) == 60


def test_stream_progress_warns_once_until_output_resumes():
    from backends.vllm_multimodal.utils.engine_health import StreamProgress

    progress = StreamProgress(60)
    progress.observed_output(10)
    progress.started_waiting(10)
    progress.started_waiting(20)
    assert progress.waiting == 2
    assert progress.check_stall(69) is None
    assert progress.check_stall(70) == 60
    progress.ended_waiting()
    assert progress.waiting == 1
    assert progress.check_stall(75) is None
    progress.observed_output(80)
    assert progress.check_stall(139) is None
    assert progress.check_stall(140) == 60
    progress.ended_waiting()
    assert progress.check_stall(500) is None
    progress.started_waiting(600)
    assert progress.check_stall(600) is None


def test_stream_progress_threshold_zero_disables_warnings():
    from backends.vllm_multimodal.utils.engine_health import StreamProgress

    progress = StreamProgress(0)
    progress.observed_output(0)
    progress.started_waiting(0)
    assert progress.check_stall(1000) is None


@pytest.mark.parametrize("cancelled", [False, True])
def test_infer_warns_only_while_waiting_for_another_engine_output(backend, monkeypatch, cancelled):
    model = backend_with_engine(backend)
    model._stream_progress = backend.model.StreamProgress(60)
    model._stream_stall_timer = None
    model._ongoing_request_count = 0
    model._request_token_metrics = None
    model.supported_tasks = {"generate"}
    model.enable_lora = False
    model.output_dtype = np.object_
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(backend.model, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(backend.model, "RequestTokenAccumulator", lambda: SimpleNamespace(
        observe=lambda _output: None, prompt_tokens=0, generation_tokens=0,
    ))
    response_flags = []
    captures = []
    monkeypatch.setitem(
        sys.modules, "vllm_engine_diagnostics",
        SimpleNamespace(capture_stream_stall=lambda: captures.append(clock.now)),
    )

    def stall_events():
        return [event for event in model.logger.events if event["event"] == "backend.stream_stalled"]

    def check_stall():
        if model._stream_stall_timer is not None:
            model._stream_stall_timer.cancel()
        model._check_stream_stall()

    async def enqueue_response(item):
        response_flags.append(item[-1])
        clock.now += 120
        assert model._stream_progress.waiting == 0
        check_stall()

    async def generate(*args, **kwargs):
        clock.now = 120
        assert model._stream_progress.waiting == 0
        assert model._stream_stall_timer is None
        check_stall()
        assert not stall_events()
        yield engine_output(completion("A", [10]))

        assert response_flags == [0]
        assert model._stream_progress.waiting == 1
        assert model._stream_stall_timer is not None
        assert not stall_events()
        clock.now += 60
        check_stall()
        check_stall()
        (event,) = stall_events()
        assert event["level"] == "WARNING"
        assert event["model"] == "fixture-model"
        assert event["waiting_streams"] == 1
        assert event["seconds_without_output"] == 60
        assert model.is_ready() is True
        assert captures == [clock.now]
        if cancelled:
            raise asyncio.CancelledError
        yield engine_output(completion("AB", [10, 11], finish_reason="stop"), finished=True)

    model._llm_engine.generate = generate
    monkeypatch.setattr(model, "_enqueue_response", enqueue_response)
    request = TritonRequest(text_input=b"PRIVATE PROMPT", stream=True, exclude_input_in_output=True)
    direct_responses = []
    request.get_response_sender = lambda: SimpleNamespace(
        send=lambda response, flags: direct_responses.append((response, flags)),
    )

    async def run_inference():
        if cancelled:
            with pytest.raises(asyncio.CancelledError):
                await model._infer(request)
        else:
            await model._infer(request)
        assert model._stream_progress.waiting == 0
        check_stall()
        assert model._stream_stall_timer is None

    asyncio.run(run_inference())
    final = backend.model.pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL
    assert response_flags == ([0] if cancelled else [0, final])
    assert not direct_responses
    assert len(stall_events()) == 1
