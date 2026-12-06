# SPDX-License-Identifier: Apache-2.0
"""Keep pooling prompts on the same native-rendering boundary as generation."""
import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from test_generation_backend_metadata import (  # reuse Triton-only import boundaries
    BACKEND, Logger, TritonRequest, _load, _module, backend, completion, engine_output, generation_request,
)


@pytest.fixture
def pooling_backend(backend, monkeypatch):
    monkeypatch.setattr(backend.request, "TokensPrompt", lambda **kwargs: kwargs)
    monkeypatch.setattr(backend.request, "PoolingParams", SimpleNamespace)
    monkeypatch.setattr(backend.request, "LoRARequest", lambda name, ident, path: SimpleNamespace(
        lora_name=name, lora_int_id=ident, lora_path=path,
    ))
    return backend


def pooling_request(backend, value, encode, *, output_types=None):
    payload = {"input": value, "lora_name": "adapter", "pooling_params": {}}
    if output_types is not None:
        payload["output_types"] = output_types
    return backend.request.EmbedRequest(
        TritonRequest(embedding_request=json.dumps(payload).encode()),
        encode, np.object_, Logger(),
        lora_repository={"adapter": "/models/adapter"}, supported_loras=["adapter"],
    )


async def collect(request):
    return [response async for response in request.execute()]


@pytest.mark.parametrize("value", ["hello world", [10, 20]])
@pytest.mark.parametrize("output_types,task", [
    (None, "embed"), (["sparse"], "token_classify"),
    (["dense", "sparse"], "embed&token_classify"),
])
def test_pooling_prepares_once_before_encode_and_keeps_task_and_lora(
    pooling_backend, value, output_types, task,
):
    backend = pooling_backend
    prepared = {"type": "token", "prompt_token_ids": [10, 20]}
    calls = []

    async def prepare(built):
        calls.append(built)
        expected = value if isinstance(value, str) else {"prompt_token_ids": value}
        assert built.prompt == expected
        assert built.origins == {}
        return SimpleNamespace(prompt=prepared, vision_usage=None)

    async def encode(prompt, params, _request_id, *, lora_request):
        assert prompt is prepared
        assert params.task == task
        assert params.use_activation is True
        assert (lora_request.lora_name, lora_request.lora_int_id, lora_request.lora_path) == (
            "1", 1, "/models/adapter",
        )
        yield "encoded"

    request = pooling_request(backend, value, encode, output_types=output_types)
    # Assignment also catches a callback silently ignored by execution.
    request.prompt_preparer = prepare
    assert asyncio.run(collect(request)) == ["encoded"]
    assert len(calls) == 1


@pytest.mark.parametrize("value", ["hello world", [10, 20]])
def test_legacy_pooling_without_preparer_keeps_original_input(pooling_backend, value):
    async def encode(prompt, _params, _request_id, **_kwargs):
        expected = value if isinstance(value, str) else {"prompt_token_ids": value}
        assert prompt == expected
        yield "encoded"

    request = pooling_request(pooling_backend, value, encode)
    assert asyncio.run(collect(request)) == ["encoded"]


def test_pooling_renderer_failure_never_retries_raw_input(pooling_backend):
    async def prepare(_built):
        raise ValueError("native render failed")

    async def encode(*_args, **_kwargs):
        pytest.fail("encode must not receive raw input after renderer failure")
        yield

    request = pooling_request(pooling_backend, "hello", encode)
    request.prompt_preparer = prepare
    with pytest.raises(ValueError, match="native render failed"):
        asyncio.run(collect(request))


def test_plain_text_generation_uses_preparer_once_without_visual_usage(backend):
    request = generation_request(backend)
    prepared = {"type": "token", "prompt_token_ids": [10]}
    calls = []

    async def prepare(built):
        assert isinstance(built.prompt, str)
        assert built.origins == {}
        calls.append(built)
        return SimpleNamespace(prompt=prepared, vision_usage=None)

    async def generate(prompt, *_args, **_kwargs):
        assert prompt is prepared
        yield engine_output(completion("answer", [20], finish_reason="stop"), finished=True)

    request.prompt_preparer = prepare
    request.executor_callback = generate
    assert len(asyncio.run(collect(request))) == 1
    assert len(calls) == 1
    assert request.vision_usage is None


def test_model_pooling_dispatch_supplies_native_preparer(pooling_backend, monkeypatch):
    backend = pooling_backend
    prepared = {"type": "token", "prompt_token_ids": [10, 20]}
    calls = []

    class Values:
        def detach(self): return self
        def float(self): return self
        def cpu(self): return self
        def reshape(self, _shape): return self
        def tolist(self): return [0.25, 0.75]

    class Accumulator:
        prompt_tokens = generation_tokens = 0

        def observe(self, output):
            self.prompt_tokens = len(output.prompt_token_ids)

    async def prepare(built):
        calls.append(built)
        return SimpleNamespace(prompt=prepared, vision_usage=None)

    async def encode(prompt, _params, request_id, **_kwargs):
        assert prompt is prepared
        yield SimpleNamespace(request_id=request_id, prompt_token_ids=[10, 20],
                              outputs=SimpleNamespace(data=Values()), finished=True)

    model = backend.model.TritonPythonModel.__new__(backend.model.TritonPythonModel)
    model.args = {"model_name": "pooling-fixture"}
    model.logger = Logger()
    model.output_dtype = np.object_
    model._ongoing_request_count = 0
    model._request_token_metrics = None
    model._llm_engine = SimpleNamespace(encode=encode)
    model.supported_tasks = ["embed"]
    model.pooling_model_metadata = backend.request.PoolingModelMetadata()
    model.enable_lora = False
    responses = []
    sender = SimpleNamespace(is_cancelled=lambda: False,
                             send=lambda response, **kwargs: responses.append(response))
    request = TritonRequest(embedding_request=json.dumps({"input": "hello"}).encode())
    request.get_response_sender = lambda: sender
    monkeypatch.setattr(backend.model, "RequestTokenAccumulator", Accumulator)
    monkeypatch.setattr(backend.model, "make_prompt_preparer", lambda engine: prepare)
    monkeypatch.setattr(backend.model.pb_utils, "TRITONSERVER_RESPONSE_COMPLETE_FINAL", 1,
                        raising=False)
    asyncio.run(model._infer(request))
    assert len(calls) == len(responses) == 1
    assert json.loads(responses[0].outputs["text_output"][0]) == [0.25, 0.75]
    assert model._ongoing_request_count == 0


@pytest.mark.parametrize("modality", ["image", "video"])
def test_pooling_prepares_media_before_native_engine_encode(pooling_backend, monkeypatch, modality):
    backend = pooling_backend
    payload = b"synthetic encoded media"
    decoded = object()
    with patch.dict(sys.modules, {
        "utils": _module("utils", __path__=[str(BACKEND / "utils")]),
        "utils.vision_usage": backend.vision_usage,
    }):
        media_module = _load("utils.media", BACKEND / "utils" / "media.py")
    monkeypatch.setattr(backend.request, "build_multimodal_prompt", media_module.build_multimodal_prompt)
    monkeypatch.setattr(backend.request, "parse_media_parameters", media_module.parse_media_parameters)

    def decode(values, parameters):
        assert values == [payload]
        assert parameters == {"limits_marker": 1}
        return [decoded]

    monkeypatch.setattr(media_module, f"decode_{modality}_values", decode)
    prepared = {"type": "multimodal", "prompt_token_ids": [10, 11]}
    seen = []

    async def prepare(built):
        assert built.prompt == {
            "prompt": "checkpoint-rendered placeholder prompt",
            "multi_modal_data": {modality: [decoded]},
        }
        assert built.origins == {modality: (modality,)}
        seen.append(built)
        return SimpleNamespace(prompt=prepared, vision_usage=None)

    async def encode(prompt, params, _request_id, **_kwargs):
        assert prompt is prepared
        assert params.task == "embed"
        yield "encoded"

    request = pooling_request(backend, "checkpoint-rendered placeholder prompt", encode)
    media_values = TritonRequest(**{
        modality: payload,
        "media_parameters": b'{"limits_marker":1}',
    }).inputs
    request.triton_request.inputs.update(media_values)
    request.prompt_preparer = prepare
    assert asyncio.run(collect(request)) == ["encoded"]
    assert len(seen) == 1


@pytest.mark.parametrize("tensor_output", [False, True])
def test_token_pooling_keeps_matrix_rank_and_native_engine_task(pooling_backend, tensor_output):
    backend = pooling_backend
    matrix = np.asarray([[0.25, 0.75], [0.5, 0.5]], dtype=float)
    captured = []

    class TensorValue:
        ndim = matrix.ndim
        def numel(self): return matrix.size
        def detach(self): return self
        def float(self): return self
        def cpu(self): return self
        def numpy(self): return matrix.astype(np.float32)
        def reshape(self, shape): return matrix.reshape(shape)
        def tolist(self): return matrix.tolist()

    async def encode(_prompt, params, _request_id, **_kwargs):
        captured.append(params.task)
        yield SimpleNamespace(outputs=SimpleNamespace(data=TensorValue()), prompt_token_ids=[10, 11])

    request = pooling_request(backend, "query", encode)
    payload = {"input": "query", "pooling_params": {}, "pooling_task": "token_embed",
               "pooling_tensor_output": tensor_output}
    request.triton_request.inputs.update(
        TritonRequest(embedding_request=json.dumps(payload).encode()).inputs
    )
    outputs = asyncio.run(collect(request))
    response = request.create_response(outputs[0])
    assert captured == ["token_embed"]
    if tensor_output:
        assert "text_output" not in response.outputs
        assert response.outputs["pooling_multivector"].dtype == np.float32
        np.testing.assert_array_equal(response.outputs["pooling_multivector"], matrix)
    else:
        assert json.loads(response.outputs["text_output"][0]) == matrix.tolist()


def test_frida_joint_uses_official_param_and_unpack_boundaries(pooling_backend, monkeypatch, tmp_path):
    backend = pooling_backend
    adapter_globals = backend.request.prepare_frida_pooling.__globals__
    calls = []

    class TensorValue:
        def __init__(self, values):
            self.values = np.asarray(values)
            self.ndim = self.values.ndim

        def numel(self): return self.values.size
        def detach(self): return self
        def float(self): return self
        def cpu(self): return self
        def tolist(self): return self.values.tolist()

    packed = TensorValue([9, 8, 7, 6])
    contract = object()

    def load(config):
        calls.append("load")
        assert config is engine_config
        return SimpleNamespace(contract=contract)

    def joint_params(params):
        calls.append("params")
        assert params.task == "token_embed"
        params.extra_kwargs = {"joint_embeddings": True}
        params.skip_reading_prefix_cache = True
        return params

    def unpack(data, config):
        calls.append("unpack")
        assert data is packed and config is contract
        return {"dense": TensorValue([0.25]), "multivector": TensorValue([[0.5, 0.75]])}

    async def encode(_prompt, params, _request_id, **_kwargs):
        calls.append("encode")
        assert params.task == "token_embed"
        assert params.extra_kwargs == {"joint_embeddings": True}
        assert params.skip_reading_prefix_cache is True
        yield SimpleNamespace(outputs=SimpleNamespace(data=packed), prompt_token_ids=[10, 11])

    monkeypatch.setitem(adapter_globals, "_frida_runtime", lambda: (unpack, load, joint_params))
    engine_config = SimpleNamespace(
        model_config=SimpleNamespace(architecture="Qwen35JointEmbedding", model=str(tmp_path)),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )
    payload = {
        "input": "query", "pooling_params": {}, "pooling_task": "plugin", "pooling_adapter": "frida",
    }
    request = pooling_request(backend, "query", encode)
    request.engine_config = engine_config
    request.triton_request.inputs.update(TritonRequest(embedding_request=json.dumps(payload).encode()).inputs)
    outputs = asyncio.run(collect(request))
    response = request.create_response(outputs[0])
    assert json.loads(response.outputs["text_output"][0]) == {
        "dense": [0.25], "multivector": [[0.5, 0.75]],
    }
    assert calls == ["load", "params", "encode", "unpack"]


def test_frida_rejects_the_incompatible_vllm_pin_before_reading_checkpoint(pooling_backend, monkeypatch):
    from types import ModuleType
    function = pooling_backend.request.prepare_frida_pooling.__globals__["_frida_runtime"]
    modules = {
        "inference_plugins.heads": {"unpack_tensors": object()},
        "inference_plugins_vllm.checkpoint": {"load_checkpoint": object()},
        "inference_plugins_vllm.offline": {"joint_pooling_params": object()},
        "vllm.model_executor.layers.pooler.tokwise.heads": {"TokenEmbeddingPoolerHead": object},
    }
    for name, fields in modules.items():
        module = ModuleType(name)
        module.__dict__.update(fields)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(function.__wrapped__.__globals__, "version",
                        lambda name: "0.32.0+cu129" if name == "vllm" else "0.1.0")
    with pytest.raises(RuntimeError, match="batched token embedding heads"):
        function()
