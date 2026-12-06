# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import HTTPException

from gateway.app import app


EXPECTED_OPERATIONS = {
    "/health": {"get"},
    "/ready": {"get"},
    "/metrics": {"get"},
    "/v1/models": {"get"},
    "/v1/models/{model_id}": {"get"},
    "/v1/embeddings": {"post"},
    "/v1/hybrid_embeddings": {"post"},
    "/v1/pooling": {"post"},
    "/v1/systemone": {"post"},
    "/rerank": {"post"},
    "/v1/rerank": {"post"},
    "/v2/rerank": {"post"},
    "/v1/chat/completions": {"post"},
    "/v1/audio/transcriptions": {"post"},
    "/v1/responses": {"post"},
    "/responses": {"post"},
}


class AppContractTests(unittest.IsolatedAsyncioTestCase):
    def test_openapi_contract_and_metadata(self):
        schema = app.openapi()

        self.assertEqual(schema["info"]["title"], "Triton OpenAI Gateway")
        self.assertEqual(schema["info"]["license"]["name"], "Apache-2.0")
        self.assertEqual(set(schema["paths"]), set(EXPECTED_OPERATIONS))
        for path, methods in EXPECTED_OPERATIONS.items():
            self.assertEqual(set(schema["paths"][path]), methods)

    async def test_health_metrics_and_validation_contract(self):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://gateway.test",
        ) as client:
            health = await client.get("/health")
            metrics = await client.get("/metrics")
            invalid_chat = await client.post("/v1/chat/completions", json={})

        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok"})
        self.assertEqual(metrics.status_code, 200)
        self.assertIn(
            "triton_gateway_http_requests_total",
            metrics.text,
        )
        self.assertEqual(invalid_chat.status_code, 400)
        self.assertEqual(invalid_chat.json()["error"]["type"], "invalid_request_error")
        self.assertEqual(invalid_chat.json()["error"]["param"], "model")

    async def test_retrieve_uses_the_same_catalog_as_list(self):
        with (
            patch("gateway.app.list_ready_triton_models", AsyncMock(return_value=["fixture"])),
            patch("gateway.app.load_audio_transcription_models", return_value={"test/whisper": object()}),
        ):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://gateway.test") as client:
                listing = (await client.get("/v1/models")).json()["data"]
                for listed in listing:
                    retrieved = await client.get(f"/v1/models/{listed['id']}")
                    self.assertEqual(retrieved.status_code, 200)
                    self.assertEqual(retrieved.json(), listed)
                missing = await client.get("/v1/models/missing")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json(), {"error": {
            "message": "Model 'missing' not found", "type": "invalid_request_error",
            "param": "model", "code": "model_not_found",
        }})

    async def test_unknown_inference_model_does_not_send_repository_paths(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gateway.test") as client:
            missing = await client.post("/v1/embeddings", json={"model": "missing-fixture", "input": "Hi"})
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json(), {"error": {
            "message": "Model 'missing-fixture' not found", "type": "invalid_request_error",
            "param": "model", "code": "model_not_found",
        }})

    async def test_unknown_model_on_non_openai_routes_keeps_detail_envelope(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gateway.test") as client:
            requests = {
                "/rerank": {"query": "Hi", "documents": ["Hi"]},
                "/v1/hybrid_embeddings": {"input": "Hi"},
            }
            for path, payload in requests.items():
                with self.subTest(path=path):
                    missing = await client.post(path, json={"model": "missing-fixture", **payload})
                    self.assertEqual(missing.status_code, 404)
                    self.assertEqual(missing.json(), {"detail": "Model 'missing-fixture' not found"})

    async def test_openai_backend_diagnostic_remains_in_logs(self):
        with (
            patch("gateway.app.generate", AsyncMock(side_effect=HTTPException(502, "internal fixture diagnostic"))),
            self.assertLogs("triton-chat-gateway", "ERROR") as logs,
        ):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://gateway.test") as client:
                result = await client.post("/v1/chat/completions", json={
                    "model": "fixture", "messages": [{"role": "user", "content": "Hi"}],
                })
        self.assertEqual(result.status_code, 502)
        self.assertEqual(result.json(), {"error": {
            "message": "Inference request failed.", "type": "server_error",
            "param": None, "code": "server_error",
        }})
        self.assertTrue(any(getattr(record, "detail", "") == "internal fixture diagnostic"
                            for record in logs.records))

    async def test_unexpected_openai_error_is_json_and_keeps_its_request_id(self):
        with patch("gateway.app.generate", AsyncMock(side_effect=RuntimeError("internal fixture error"))):
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
                result = await client.post("/v1/chat/completions", json={
                    "model": "fixture", "messages": [{"role": "user", "content": "Hi"}],
                }, headers={"X-Request-ID": "fixture-request"})
        self.assertEqual(result.status_code, 500)
        self.assertEqual(result.headers["X-Request-ID"], "fixture-request")
        self.assertEqual(result.json()["error"]["code"], "server_error")
        self.assertNotIn("internal fixture error", result.text)

    async def test_openai_body_limit_uses_the_same_error_envelope(self):
        with patch("gateway.observability.MAX_REQUEST_BODY_BYTES", 1):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://gateway.test") as client:
                result = await client.post("/v1/chat/completions", json={})
        self.assertEqual(result.status_code, 413)
        self.assertEqual(result.json()["error"]["type"], "invalid_request_error")
