# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from gateway import app as api
from gateway.embeddings import build_embedding_inputs
from gateway.generation_types import GenerationResult
from gateway.prompt import build_sampling_parameters
from gateway.schemas import ChatCompletionRequest, EmbeddingsRequest
from gateway.vllm_media import _summary_sampling, load_vllm_media_settings


CHAT = {"model": "fixture", "messages": [{"role": "user", "content": "Hello"}]}


def test_chat_client_metadata_and_null_stream_remain_accepted(monkeypatch):
    generate = AsyncMock(return_value=GenerationResult(
        id="chatcmpl-fixture", model="fixture", created=0,
        message={"role": "assistant", "content": "OK"},
        finish_reason="stop", usage={},
    ))
    monkeypatch.setattr(api, "generate", generate)
    response = TestClient(api.app).post("/v1/chat/completions", json={
        **CHAT, "stream": None, "metadata": {"trace": "fixture"},
        "user": "fixture-user", "safety_identifier": "fixture-safety",
        "prompt_cache_key": "fixture-cache", "n": 1, "logprobs": False, "store": False,
    })
    assert response.status_code == 200, response.text
    request = generate.await_args.args[0]
    assert request.stream is False
    assert request.metadata == {"trace": "fixture"}
    for name in ("metadata", "user", "safety_identifier", "prompt_cache_key"):
        assert name not in build_sampling_parameters(request)


@pytest.mark.parametrize("controls", [
    {"n": 2}, {"logprobs": True}, {"store": True},
    {"modalities": ["text", "audio"]}, {"prompt_cache_retention": "24h"},
])
def test_chat_unsupported_controls_fail_before_generation(monkeypatch, controls):
    generate = AsyncMock()
    monkeypatch.setattr(api, "generate", generate)
    response = TestClient(api.app).post("/v1/chat/completions", json={**CHAT, **controls})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == next(iter(controls))
    generate.assert_not_called()


def test_chat_sampling_keeps_every_caller_stop_and_frequency_penalty():
    stops = ["end-step", "end-answer", "end-mark"]
    request = ChatCompletionRequest(**CHAT, stop=stops, frequency_penalty=0.5)
    sampling = build_sampling_parameters(request)
    assert sampling["stop"] == stops
    assert sampling["frequency_penalty"] == 0.5


@pytest.mark.parametrize("route, body, field", [
    ("/v1/chat/completions", '{"model":"fixture","messages":[],"temperature":1e999}', "temperature"),
    ("/v1/embeddings", '{"model":"fixture","input":[1e999]}', "input"),
])
def test_request_validation_does_not_echo_nonfinite_numbers(route, body, field):
    response = TestClient(api.app, raise_server_exceptions=False).post(
        route, content=body, headers={"content-type": "application/json"},
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"].split(".")[0] == field
    assert error.keys() == {"message", "type", "param", "code"}


def test_responses_nonfinite_validation_keeps_bad_request_envelope():
    response = TestClient(api.app, raise_server_exceptions=False).post(
        "/v1/responses", content='{"model":"fixture","input":"hello","temperature":1e999}',
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize("bad_input", ["", ["ok", ""], [True], [[1], []], [-1]])
def test_invalid_embedding_input_is_rejected_before_backend(bad_input):
    with pytest.raises(ValueError, match="input"):
        EmbeddingsRequest(model="fixture", input=bad_input)


def test_embedding_token_ids_are_preserved():
    request = EmbeddingsRequest(model="fixture", input=[[1, 2], [3]], dimensions=2)
    assert build_embedding_inputs(request) == [[1, 2], [3]]


def test_intermediate_media_summary_does_not_inherit_final_answer_constraints(tmp_path):
    final = {
        "max_tokens": 128, "temperature": 0.5, "stop": ["answer-end"],
        "structured_outputs": '{"json_object":true}', "thinking_token_budget": 16,
    }
    result = _summary_sampling(final, load_vllm_media_settings(tmp_path))
    assert result == {"max_tokens": 128, "temperature": 0.3}
    assert {"stop", "structured_outputs", "thinking_token_budget"} <= final.keys()
