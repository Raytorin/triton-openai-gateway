# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import httpx

from gateway import triton_client
from gateway.app import app
from gateway.openai_errors import ModelNotFound


class ReadinessTests(unittest.IsolatedAsyncioTestCase):
    async def probe(self, handle_triton_request, required_models, *paths, missing_aliases=(), separate_client=False):
        def resolve(model):
            if model in missing_aliases:
                raise ModelNotFound(model)
            return Path(model)

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handle_triton_request)) as triton,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                              base_url="http://gateway.test") as gateway,
        ):
            with (
                patch.dict(os.environ),
                patch("gateway.app.registry.resolve", side_effect=resolve),
                patch("gateway.triton_client.get_health_http_client", return_value=triton, create=True),
                patch("gateway.triton_client.get_http_client", return_value=triton,
                      side_effect=AssertionError("health used inference pool") if separate_client else None),
            ):
                if required_models is None:
                    os.environ.pop("GATEWAY_REQUIRED_MODELS", None)
                else:
                    os.environ["GATEWAY_REQUIRED_MODELS"] = required_models
                return [await gateway.get(path) for path in paths]

    async def test_empty_model_list_retains_server_readiness(self):
        requests = []

        def triton(request):
            requests.append(request.url.path)
            return httpx.Response(200)

        for value in (None, "[]"):
            with self.subTest(value=value):
                requests.clear()
                ready, = await self.probe(triton, value, "/ready")
                self.assertEqual(ready.status_code, 200)
                self.assertEqual(requests, ["/v2/health/ready"])

    async def test_required_model_failure_only_changes_readiness(self):
        requests = []

        def triton(request):
            requests.append(request.url.path)
            status = 404 if request.url.path == "/v2/models/required-b/ready" else 200
            return httpx.Response(status)

        health, ready = await self.probe(triton, '["required-a", "required-b"]', "/health", "/ready")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(ready.status_code, 503)
        self.assertCountEqual(requests, ["/v2/health/ready", "/v2/models/required-a/ready",
                                        "/v2/models/required-b/ready"])

    async def test_all_required_models_are_checked_concurrently(self):
        requests = []
        all_started = asyncio.Event()

        async def triton(request):
            requests.append(request.url.raw_path)
            if len(requests) == 3:
                all_started.set()
            await asyncio.wait_for(all_started.wait(), timeout=0.5)
            return httpx.Response(200)

        ready, = await self.probe(triton, '["required-a", "namespace/model", "required-a"]', "/ready")
        self.assertEqual(ready.status_code, 200)
        self.assertCountEqual(requests, [b"/v2/health/ready", b"/v2/models/required-a/ready",
                                        b"/v2/models/namespace%2Fmodel/ready"])

    async def test_ready_requires_local_registry_alias_even_when_triton_is_ready(self):
        def triton(_request):
            return httpx.Response(200)

        health, ready = await self.probe(
            triton, '["required-a"]', "/health", "/ready", missing_aliases={"required-a"},
        )
        self.assertEqual(health.status_code, 200)
        self.assertEqual(ready.status_code, 503)

    async def test_live_and_ready_use_health_pool_without_using_inference_pool(self):
        requests = []

        def triton(request):
            requests.append(request.url.path)
            return httpx.Response(503 if request.url.path.endswith("/live") else 200)

        health, live, ready = await self.probe(triton, None, "/health", "/live", "/ready", separate_client=True)
        self.assertEqual(health.status_code, 200)
        self.assertEqual(live.status_code, 503)
        self.assertEqual(ready.status_code, 200)
        self.assertEqual(requests, ["/v2/health/live", "/v2/health/ready"])

    async def test_health_client_is_independent_and_closed_with_inference_client(self):
        inference = triton_client.get_http_client()
        health = triton_client.get_health_http_client()
        try:
            self.assertIsNot(health, inference)
            self.assertIs(triton_client.get_health_http_client(), health)
        finally:
            await triton_client.close_http_client()
        self.assertTrue(health.is_closed)
        self.assertTrue(inference.is_closed)

    async def test_required_probe_deadline_cancels_stalled_model_check(self):
        cancelled = asyncio.Event()

        async def triton(request):
            if request.url.path == "/v2/health/ready":
                return httpx.Response(200)
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        with patch("gateway.app._READINESS_TIMEOUT_SECONDS", 0.05, create=True):
            ready, = await asyncio.wait_for(self.probe(triton, '["stalled-model"]', "/ready"), timeout=1)
        self.assertEqual(ready.status_code, 503)
        self.assertTrue(cancelled.is_set())

    async def test_invalid_required_models_cannot_report_readiness(self):
        def triton(_request):
            self.fail("Invalid configuration reached Triton")

        for value in ('[""]', '{"model": "fixture"}', "invalid-json"):
            with self.subTest(value=value):
                health, ready = await self.probe(triton, value, "/health", "/ready")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(ready.status_code, 503)
