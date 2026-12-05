# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from tritonclient.utils import deserialize_bytes_tensor

from gateway import systemone
from gateway.app import app


@pytest.fixture
def decision_model(tmp_path, monkeypatch):
    profile = {
        "enabled": True,
        "adapter": "io_processor",
        "operations": ["choice", "noul", "score", "ranking"],
        "modalities": ["text"],
    }
    config = tmp_path / "gateway.json"

    def configure(**updates):
        config.write_text(json.dumps({"systemone": profile | updates}), encoding="utf-8")

    configure()
    monkeypatch.setattr(systemone.registry, "resolve", lambda _model: tmp_path)
    capabilities = AsyncMock(return_value=({"decision_request", "text_input"}, True))
    monkeypatch.setattr(systemone.triton_client, "_generation_capabilities", capabilities)
    sent = []
    outcome = {"answers": {"route": {"choice": "support", "probabilities": {"support": 0.8, "billing": 0.2}}}}

    async def infer(operation, model, inputs, outputs):
        sent.append((operation, model, inputs, outputs))
        wire_result = outcome.get("raw")
        if wire_result is None:
            wire_result = json.dumps(outcome).encode()
        yield SimpleNamespace(as_numpy=lambda _name: np.asarray([wire_result], dtype=object))

    monkeypatch.setattr(systemone.triton_client, "_stream_grpc_results", infer)
    return configure, capabilities, sent, outcome


def decision_payload():
    return {
        "model": "decision-fixture",
        "state": "Не удаётся войти",
        "questions": {"route": {
            "type": "choice",
            "instructions": "Choose a team",
            "criteria": {"support": "Cannot sign in", "billing": "Payments"},
        }},
    }


def test_systemone_route_validates_supported_question_shapes():
    response = TestClient(app).post("/v1/systemone", json={
        "model": "decision-fixture",
        "state": "Example",
        "questions": {"route": {"type": "unsupported", "instructions": "Choose"}},
    })

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_systemone_preserves_question_ids_and_backend_probabilities(decision_model):
    _configure, capabilities, calls, outcome = decision_model
    payload = decision_payload()

    with TestClient(app) as client:
        response = client.post("/v1/systemone", json=payload)

    assert response.status_code == 200, response.text
    assert response.json() == {**outcome, "model": payload["model"]}
    capabilities.assert_awaited_once_with(payload["model"])
    [(operation, model, inputs, outputs)] = calls
    assert (operation, model) == ("systemone", payload["model"])
    wire, placeholder = inputs
    assert (wire.name(), wire.shape(), wire.datatype()) == ("decision_request", [1], "BYTES")
    assert json.loads(deserialize_bytes_tensor(wire._get_content())[0]) == {
        "state": payload["state"], "questions": payload["questions"], "images": [],
    }
    assert placeholder.name() == "text_input"
    assert deserialize_bytes_tensor(placeholder._get_content()).tolist() == [b""]
    assert [entry.name() for entry in outputs] == ["text_output"]


@pytest.mark.parametrize(("profile", "change", "expected", "parameter"), [
    ({"enabled": False}, {}, 400, "model"),
    ({"operations": ["noul"]}, {}, 400, "questions"),
    ({"max_options_per_question": 2}, {"extra_option": True}, 400, "questions"),
    ({}, {"images": ["aW1n"]}, 400, "images"),
    ({"modalities": ["text", "image"]}, {"images": ["https://example.com/picture.png"]}, 400, "images"),
    ({"modalities": ["text", "image"], "max_image_bytes": 2}, {"images": ["aW1n"]}, 413, "images"),
    ({}, {"state": ""}, 400, "state"),
])
def test_systemone_rejects_unsupported_requests_before_triton(decision_model, profile, change, expected, parameter):
    configure, capabilities, calls, _ = decision_model
    configure(**profile)
    payload = decision_payload()
    if change.get("extra_option"):
        payload["questions"]["route"]["criteria"]["other"] = "Other"
    else:
        payload.update(change)

    response = TestClient(app).post("/v1/systemone", json=payload)

    assert response.status_code == expected, response.text
    assert response.json()["error"]["param"] == parameter
    capabilities.assert_not_awaited()
    assert not calls


@pytest.mark.parametrize("invalid", [
    b'{"answers":{"unknown":{"choice":"billing"}}}',
    b'{"answers":{"route":{"choice":"unlisted"}}}',
    b'{"answers":{"route":{"choice":"billing","probabilities":{"billing":1e999}}}}',
    b'{"answers":{"route":{"choice":"billing","probabilities":{"billing":NaN}}}}',
])
def test_systemone_reports_invalid_backend_data_as_server_error(decision_model, invalid):
    _, _, _, outcome = decision_model
    outcome["raw"] = invalid

    response = TestClient(app).post("/v1/systemone", json=decision_payload())

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "server_error"


def test_systemone_does_not_call_a_backend_without_the_decision_tensor(decision_model):
    _, capabilities, calls, _ = decision_model
    capabilities.return_value = ({"text_input"}, False)

    response = TestClient(app).post("/v1/systemone", json=decision_payload())

    assert response.status_code == 502
    assert calls == []


def test_systemone_preserves_named_and_numbered_ranking_and_ordinals(decision_model):
    _, _, _, response_body = decision_model
    response_body["answers"] = {
        "ranking": {"ranking": ["1", "0"], "scores": {"0": -3.5, "1": 2.6}},
        "named": {"ranking": ["a"], "scores": {"a": -2.4}},
        "score": {"score": 1.9},
        "affirmative": {"noul": 0.75},
    }
    payload = {
        "model": "decision-fixture",
        "state": "Shared document",
        "questions": {
            "ranking": {"type": "ranking", "instructions": "Rank", "criteria": ["first", "second"]},
            "named": {"type": "ranking", "instructions": "Rank", "criteria": {"a": "first"}},
            "score": {"type": "score", "instructions": "Score", "criteria": ["low", "medium", "high"]},
            "affirmative": {"type": "noul", "instructions": "Agree", "criteria": {"true": "yes", "false": "no"}},
        },
    }

    response = TestClient(app).post("/v1/systemone", json=payload)

    assert response.status_code == 200, response.text
    assert response.json()["answers"] == response_body["answers"]
