# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from tritonclient.utils import deserialize_bytes_tensor

from gateway import app as gateway_app
from gateway import pooling, triton_client
from gateway.triton_client import _build_grpc_embedding_inputs


def test_new_pooling_uses_separate_wire_contract():
    wire = _build_grpc_embedding_inputs("prepared", None, pooling_task="token_embed")
    assert json.loads(deserialize_bytes_tensor(wire[0]._raw_content)[0]) == {
        "input": "prepared", "pooling_params": {}, "pooling_task": "token_embed",
    }


def test_pooling_route_rejects_both_input_and_messages():
    response = TestClient(gateway_app.app).post("/v1/pooling", json={
        "model": "fixture",
        "task": "token_embed",
        "input": "query",
        "messages": [{"role": "user", "content": "query"}],
    })
    assert response.status_code == 400, response.text
    assert "input or messages" in response.json()["error"]["message"]


@pytest.fixture
def pooling_model(tmp_path, monkeypatch):
    profile = {
        "tasks": ["embed", "token_embed", "plugin"],
        "default_task": "token_embed", "adapter": "frida",
        "modalities": ["text", "image", "video"],
        "max_output_values": 16, "max_batch_size": 2,
    }
    (tmp_path / "gateway.json").write_text(json.dumps({"pooling": profile}), encoding="utf-8")
    monkeypatch.setattr(pooling.registry, "resolve", lambda _model: tmp_path)
    monkeypatch.setattr(pooling.registry, "get_backend", lambda _model: "vllm_multimodal")
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = "checkpoint prompt"
    monkeypatch.setattr(pooling.registry, "get_tokenizer_async", AsyncMock(return_value=(tokenizer, None)))
    monkeypatch.setattr(triton_client, "_generation_capabilities",
                        AsyncMock(return_value=({"embedding_request"}, {"text_output"})))
    return tmp_path, profile, tokenizer


@pytest.mark.parametrize("task,backend_value,expected_item", [
    ("embed", [0.1, 0.2], {"data": [0.1, 0.2]}),
    ("token_embed", [[0.1, 0.2], [0.3, 0.4]], {"data": [[0.1, 0.2], [0.3, 0.4]]}),
    ("plugin", {"dense": [0.1], "multivector": [[0.2, 0.3]]},
     {"dense": [0.1], "multivector": [[0.2, 0.3]]}),
])
def test_pooling_returns_native_head_per_input(pooling_model, monkeypatch, task, backend_value, expected_item):
    grpc_calls = []

    async def backend(_operation, _model, inputs, _outputs):
        grpc_calls.append(json.loads(deserialize_bytes_tensor(inputs[0]._raw_content)[0]))
        outputs = {"text_output": [json.dumps(backend_value).encode()], "num_input_tokens": [4]}
        yield SimpleNamespace(as_numpy=lambda key: np.asarray(outputs[key]))

    monkeypatch.setattr(triton_client, "_stream_grpc_results", backend)
    payload = {"model": "pooling-fixture", "task": task, "input": ["raw query", "raw passage"]}
    response = TestClient(gateway_app.app).post("/v1/pooling", json=payload)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["object"] == "list"
    assert data["data"] == [{"object": "pooling", "index": index, **expected_item} for index in range(2)]
    assert data["usage"] == {"prompt_tokens": 8, "total_tokens": 8}
    assert [item["input"] for item in grpc_calls] == ["raw query", "raw passage"]
    assert {item["pooling_task"] for item in grpc_calls} == {task}
    assert {item["pooling_adapter"] for item in grpc_calls} == {"frida"}
    assert {item["pooling_max_values"] for item in grpc_calls} == {16}


def test_pooling_reports_metadata_outage_without_sending_inference(pooling_model, monkeypatch):
    monkeypatch.setattr(triton_client, "_generation_capabilities", AsyncMock(return_value=(set(), set())))
    backend = Mock(side_effect=AssertionError("Input schema is unknown"))
    monkeypatch.setattr(triton_client, "_stream_grpc_results", backend)
    response = TestClient(gateway_app.app).post("/v1/pooling", json={
        "model": "pooling-fixture", "task": "token_embed", "input": "query",
    })
    assert response.status_code == 502, response.text
    backend.assert_not_called()


@pytest.mark.parametrize(("task", "tensors", "expected"), [
    ("embed", {"pooling_embedding": [0.5, 1]}, {"data": [0.5, 1]}),
    ("token_embed", {"pooling_multivector": [[0.25, 0.75]]}, {"data": [[0.25, 0.75]]}),
    ("plugin", {"pooling_embedding": [0.5], "pooling_multivector": [[0.75]]},
     {"dense": [0.5], "multivector": [[0.75]]}),
])
def test_pooling_uses_fp32_outputs_when_advertised(pooling_model, monkeypatch, task, tensors, expected):
    monkeypatch.setattr(triton_client, "_generation_capabilities", AsyncMock(return_value=(
        {"embedding_request"}, {"text_output", "pooling_embedding", "pooling_multivector"},
    )))

    async def backend(_operation, _model, inputs, outputs):
        payload = json.loads(deserialize_bytes_tensor(inputs[0]._raw_content)[0])
        assert payload["pooling_tensor_output"] is True
        assert {item.name() for item in outputs} == set(tensors) | {"num_input_tokens"}
        values = {name: np.asarray(tensor, dtype=np.float32) for name, tensor in tensors.items()}
        values["num_input_tokens"] = np.asarray([5], dtype=np.uint32)
        yield SimpleNamespace(as_numpy=values.get)
        yield SimpleNamespace(as_numpy={}.get)

    monkeypatch.setattr(triton_client, "_stream_grpc_results", backend)
    response = TestClient(gateway_app.app).post("/v1/pooling", json={
        "model": "pooling-fixture", "task": task, "input": "query",
    })
    assert response.status_code == 200, response.text
    assert response.json()["data"] == [{"object": "pooling", "index": 0, **expected}]
    assert response.json()["usage"]["prompt_tokens"] == 5


@pytest.mark.parametrize(("value", "status"), [
    (np.asarray([0.5, 0.5], dtype=np.float32), 502),
    (np.asarray([[float("inf")]], dtype=np.float32), 502),
    (np.ones((2, 2), dtype=np.float32), 413),
    (np.ones((1, 1), dtype=np.float32), 413),
])
def test_pooling_validates_tensor_shapes_and_total_after_final_marker(pooling_model, monkeypatch, value, status):
    path, profile, _ = pooling_model
    profile["max_output_values"] = 1
    (path / "gateway.json").write_text(json.dumps({"pooling": profile}), encoding="utf-8")
    monkeypatch.setattr(triton_client, "_generation_capabilities", AsyncMock(return_value=(
        {"embedding_request"}, {"pooling_multivector"},
    )))

    async def backend(*args):
        values = {"pooling_multivector": value, "num_input_tokens": np.asarray([1], dtype=np.uint32)}
        yield SimpleNamespace(as_numpy=values.get)
        yield SimpleNamespace(as_numpy={}.get)

    monkeypatch.setattr(triton_client, "_stream_grpc_results", backend)
    response = TestClient(gateway_app.app).post("/v1/pooling", json={
        "model": "pooling-fixture", "task": "token_embed", "input": ["query", "passage"],
    })
    assert response.status_code == status, response.text


@pytest.mark.parametrize("case", ["batch_size", "total_values", "disabled_task", "missing_profile"])
def test_pooling_gate_blocks_unconfigured_or_oversized_work(pooling_model, monkeypatch, case):
    path, profile, _ = pooling_model
    payload = {"model": "pooling-fixture", "input": ["one", "two"], "task": "token_embed"}
    expected = 400
    if case == "missing_profile":
        (path / "gateway.json").unlink()
    elif case == "disabled_task":
        (path / "gateway.json").write_text(json.dumps({"pooling": {"tasks": ["embed"]}}), encoding="utf-8")
    elif case == "batch_size":
        payload["input"].append("three")
    else:
        expected = 413
        profile["max_output_values"] = 3
        (path / "gateway.json").write_text(json.dumps({"pooling": profile}), encoding="utf-8")
    backend = AsyncMock(return_value=([[0.1, 0.2]], 1, 2))
    monkeypatch.setattr(pooling, "call_triton_pooling", backend)
    response = TestClient(gateway_app.app).post("/v1/pooling", json=payload)
    assert response.status_code == expected, response.text
    if case != "total_values":
        backend.assert_not_awaited()


@pytest.mark.parametrize("task,value", [
    ("embed", [[1.0, 2.0]]),
    ("token_embed", [1.0, 2.0]),
    ("token_embed", [[1.0, 2.0], [1.0]]),
    ("token_embed", [[1.0, float("inf")]]),
    ("plugin", {"dense": [1.0], "multivector": [1.0]}),
])
def test_pooling_rejects_wrong_rank_non_finite_or_ragged_vectors(task, value):
    with pytest.raises(HTTPException) as error:
        triton_client.pooling_output_size(value, task)
    assert error.value.status_code == 502


@pytest.mark.parametrize("model", ["/tmp/model", "../model", "owner/../model"])
def test_pooling_rejects_path_lookup_before_registry(monkeypatch, model):
    resolve = Mock(side_effect=AssertionError("must not resolve an invalid model ID"))
    monkeypatch.setattr(pooling.registry, "resolve", resolve)
    response = TestClient(gateway_app.app).post("/v1/pooling", json={
        "model": model, "input": "query", "task": "token_embed",
    })
    assert response.status_code == 400, response.text
    resolve.assert_not_called()


def test_pooling_messages_keep_checkpoint_prompt_and_media(pooling_model, monkeypatch):
    from gateway import embeddings
    _path, _profile, tokenizer = pooling_model
    materialize = AsyncMock(side_effect=lambda _path, media: media)
    monkeypatch.setattr(embeddings, "materialize_native_remote_media", materialize)
    monkeypatch.setattr(triton_client, "_generation_capabilities", AsyncMock(return_value=(
        {"embedding_request", "media_parameters", "image"}, {"text_output"},
    )))
    model_call = AsyncMock(return_value=([[0.25, 0.75]], 12, 2))
    monkeypatch.setattr(pooling, "call_triton_pooling", model_call)
    response = TestClient(gateway_app.app).post("/v1/pooling", json={
        "model": "owner/model",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/page.png"}},
        ]}],
    })
    assert response.status_code == 200, response.text
    assert response.json()["data"][0]["data"] == [[0.25, 0.75]]
    assert model_call.await_args.args == ("owner/model", "checkpoint prompt", "token_embed")
    assert model_call.await_args.kwargs["media"].order == ["image"]
    tokenizer.encode.assert_not_called()


def test_pooling_disconnect_cancels_backend_and_releases_lease(pooling_model, monkeypatch):
    import asyncio

    async def exercise():
        entered = asyncio.Event()
        stopped = asyncio.Event()
        lease = SimpleNamespace(wait_seconds=0, release=AsyncMock())
        monkeypatch.setattr(pooling.admission, "acquire", AsyncMock(return_value=lease))

        async def infer(*_args, **_kwargs):
            entered.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        async def receive():
            await entered.wait()
            return {"type": "http.disconnect"}

        monkeypatch.setattr(pooling, "call_triton_pooling", infer)
        payload = pooling.PoolingRequest(model="fixture", input="query")
        with pytest.raises(HTTPException) as error:
            await asyncio.wait_for(pooling.create_pooling(payload, SimpleNamespace(receive=receive)), timeout=2)
        assert error.value.status_code == 499
        assert stopped.is_set()
        lease.release.assert_awaited_once()

    asyncio.run(exercise())


@pytest.mark.parametrize("advertised", [False, True])
def test_pooling_sends_empty_text_only_when_advertised(pooling_model, monkeypatch, advertised):
    names = {"embedding_request", "text_input"} if advertised else {"embedding_request"}
    capabilities = AsyncMock(return_value=(names, {"text_output"}))
    monkeypatch.setattr(triton_client, "_generation_capabilities", capabilities)
    wire = {}

    async def backend(_operation, _model, inputs, _outputs):
        wire.update({item.name(): item for item in inputs})
        outputs = {"text_output": [b"[[0.5]]"], "num_input_tokens": [1]}
        yield SimpleNamespace(as_numpy=lambda key: np.asarray(outputs[key]))

    monkeypatch.setattr(triton_client, "_stream_grpc_results", backend)
    response = TestClient(gateway_app.app).post("/v1/pooling", json={
        "model": "pooling-fixture", "task": "token_embed", "input": [11],
    })
    assert response.status_code == 200, response.text
    assert ("text_input" in wire) is advertised
    if advertised:
        assert deserialize_bytes_tensor(wire["text_input"]._raw_content).tolist() == [b""]
    capabilities.assert_awaited_once_with("pooling-fixture")
