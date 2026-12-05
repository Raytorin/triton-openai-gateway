import asyncio
import json
from contextlib import aclosing
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import HTTPException

from gateway import triton_client
from gateway.admission import AdmissionController, EngineWork
from gateway.engine_work import stream_with_engine_work
from gateway.multimodal import MediaPayload, MediaPayloads


class HeldStream:
    def __init__(self):
        self.cancelled = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        assert not self.cancelled
        return "result", None

    def cancel(self):
        self.cancelled = True


class TritonGrpc:
    def __init__(self):
        self.streams = []

    def stream_infer(self, requests, **kwargs):
        stream = HeldStream()
        self.streams.append(stream)
        return stream


@pytest.fixture(autouse=True)
def isolated_engine_admission(monkeypatch):
    monkeypatch.setattr(triton_client, "_engine_admission", AdmissionController())


def http_response(request):
    if request.method == "GET":
        return httpx.Response(200, json={"inputs": [], "outputs": []})
    return httpx.Response(200, json={"text_output": "ok"})


def test_engine_limit_is_shared_across_http_and_grpc_and_released_on_close(tmp_path, monkeypatch):
    async def exercise():
        grpc = TritonGrpc()
        async with httpx.AsyncClient(transport=httpx.MockTransport(http_response)) as http:
            with (
                patch.object(triton_client, "get_grpc_client", new=AsyncMock(return_value=grpc)),
                patch.object(triton_client, "get_http_client", return_value=http),
            ):
                async with aclosing(triton_client._stream_grpc_results("pooling", "shared", [], [])) as stream:
                    assert await anext(stream) == "result"
                    assert await triton_client.call_triton("another", "prompt", {}) == "ok"
                    with pytest.raises(HTTPException) as refused:
                        await triton_client.call_triton("shared", "prompt", {})
                    assert refused.value.status_code == 429
                    assert refused.value.headers["Retry-After"] == "1"
                assert grpc.streams[0].cancelled
                assert await triton_client.call_triton("shared", "prompt", {}) == "ok"

    models = tmp_path / "models"
    shared = models / "shared"
    shared.mkdir(parents=True)
    (shared / "gateway.json").write_text(
        json.dumps({"admission": {"engine": {"max_inflight": 1, "max_queue": 0}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr("gateway.admission.MODELS_ACTIVE_DIR", models)
    asyncio.run(exercise())


def test_engine_limit_covers_each_batch_item(monkeypatch):
    async def exercise():
        grpc = TritonGrpc()
        with patch.object(triton_client, "get_grpc_client", new=AsyncMock(return_value=grpc)):
            async with aclosing(triton_client._stream_grpc_results("embeddings", "embed-model", [], [])) as first:
                assert await anext(first) == "result"
                second = triton_client._stream_grpc_results("embeddings", "embed-model", [], [])
                async with aclosing(second):
                    with pytest.raises(HTTPException) as refused:
                        await anext(second)
                assert refused.value.status_code == 429
                assert len(grpc.streams) == 1

    monkeypatch.setenv("GATEWAY_ENGINE_MAX_INFLIGHT_REQUESTS", "1")
    monkeypatch.setenv("GATEWAY_ENGINE_MAX_QUEUE_SIZE", "0")
    asyncio.run(exercise())


def test_engine_queue_times_out_and_returns_capacity_after_cancellation(monkeypatch):
    async def exercise():
        model = "queued-model"
        grpc = TritonGrpc()
        with patch.object(triton_client, "get_grpc_client", new=AsyncMock(return_value=grpc)):
            async with aclosing(triton_client._stream_grpc_results("generate", model, [], [])) as first:
                assert await anext(first) == "result"
                async with aclosing(triton_client._stream_grpc_results("pooling", model, [], [])) as timed:
                    with pytest.raises(HTTPException) as timeout:
                        await anext(timed)
                assert timeout.value.status_code == 429
                assert "queue_timeout" in timeout.value.detail

                waiting = asyncio.Event()

                async def wait_for_slot():
                    async with aclosing(triton_client._stream_grpc_results("pooling", model, [], [])) as stream:
                        waiting.set()
                        return await anext(stream)

                waiter = asyncio.create_task(wait_for_slot())
                await waiting.wait()
                async with aclosing(triton_client._stream_grpc_results("embeddings", model, [], [])) as other:
                    with pytest.raises(HTTPException) as full:
                        await anext(other)
                assert "queue_full" in full.value.detail
                waiter.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiter

                waiting.clear()
                next_waiter = asyncio.create_task(wait_for_slot())
                await waiting.wait()
            assert await asyncio.wait_for(next_waiter, 1) == "result"
            assert len(grpc.streams) == 2

    monkeypatch.setenv("GATEWAY_ENGINE_MAX_INFLIGHT_REQUESTS", "1")
    monkeypatch.setenv("GATEWAY_ENGINE_MAX_QUEUE_SIZE", "1")
    monkeypatch.setenv("GATEWAY_ENGINE_QUEUE_TIMEOUT_SECONDS", "0.05")
    asyncio.run(exercise())


def test_streamed_rpc_uses_prepared_work_from_the_consuming_task(monkeypatch):
    async def exercise():
        async def source():
            async with aclosing(triton_client.weighted_grpc_results(
                "generate-stream", "weighted", [], [], work=EngineWork(tokens=2),
            )) as upstream:
                async for item in upstream:
                    yield item

        grpc = TritonGrpc()
        getter = AsyncMock(return_value=grpc)
        with patch.object(triton_client, "get_grpc_client", new=getter):
            async with aclosing(stream_with_engine_work(source(), "weighted", EngineWork(tokens=7))) as stream:
                with pytest.raises(HTTPException) as refused:
                    await asyncio.create_task(anext(stream))
                assert refused.value.status_code == 413
            getter.assert_not_awaited()

    monkeypatch.setenv("GATEWAY_ENGINE_MAX_INFLIGHT_TOKENS", "6")
    asyncio.run(exercise())


def test_embedding_media_budget_prevents_upstream_inference(monkeypatch):
    async def exercise():
        media = MediaPayloads([MediaPayload("YWJjZA==")], [], [], [], ["image"])
        getter = AsyncMock()
        prepare = AsyncMock()
        with (
            patch.object(triton_client, "get_grpc_client", new=getter),
            patch.object(triton_client, "_prepare_grpc_embedding", new=prepare),
        ):
            with pytest.raises(HTTPException) as refused:
                await triton_client.call_triton_embeddings("media-fixture", "query", None, media=media)
        assert refused.value.status_code == 413
        getter.assert_not_awaited()
        prepare.assert_not_awaited()

    monkeypatch.setenv("GATEWAY_ENGINE_MAX_INFLIGHT_MEDIA_BYTES", "7")
    asyncio.run(exercise())
