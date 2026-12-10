# SPDX-License-Identifier: Apache-2.0
import asyncio
from contextlib import aclosing
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import HTTPException

from gateway import triton_client as tc
from test_generation_metadata_transport import Client, Result, chat_request, envelope, run_async
from test_reasoning import FakeTokenizer


class TimedGrpcClient(Client):
    def __init__(self, packets):
        super().__init__([])
        self.packets = iter(packets)
        self.cancelled = False

    def stream_infer(self, request_iterator, **kwargs):
        self.stream_timeout = kwargs["stream_timeout"]
        return self

    def __aiter__(self):
        return self

    async def __anext__(self):
        packet = next(self.packets, None)
        if packet is None:
            raise StopAsyncIteration
        delay, result = packet
        await asyncio.sleep(delay)
        return result, None

    def cancel(self):
        self.cancelled = True


def generation_timeouts(monkeypatch, *, first=0.18, idle=0.08, total=0.8):
    monkeypatch.setattr(tc, "GENERATION_FIRST_TOKEN_TIMEOUT_SECONDS", first, raising=False)
    monkeypatch.setattr(tc, "GENERATION_IDLE_TIMEOUT_SECONDS", idle, raising=False)
    monkeypatch.setattr(tc, "REQUEST_TIMEOUT_SECONDS", total)


def metadata(count, finished=False):
    return Result(metadata=envelope(count, "stop" if finished else None, finished))


async def grpc_results(client):
    with patch.object(tc, "get_grpc_client", AsyncMock(return_value=client)):
        return [delta async for delta in tc.stream_triton_text_deltas("model", "input", {})]


@run_async
async def test_prefill_and_textless_token_progress_use_separate_limits(monkeypatch):
    generation_timeouts(monkeypatch)
    client = TimedGrpcClient([(0.11, metadata(1)),
                             *[(0.03, metadata(count)) for count in range(2, 6)],
                             (0, metadata(5, finished=True))])
    assert len(await grpc_results(client)) == 6
    assert not client.cancelled
    assert client.stream_timeout > 0
    # The remaining budget subtracts two monotonic timestamps.
    assert client.stream_timeout <= 0.8 + 1e-9


@run_async
async def test_metadata_supported_only_on_final_packet_still_counts_text_progress(monkeypatch):
    generation_timeouts(monkeypatch, first=0.09, idle=0.09)
    client = TimedGrpcClient([*[(0.04, Result(b"a")) for _ in range(3)],
                             (0, metadata(3, finished=True))])
    assert await grpc_results(client) == ["a", "a", "a", ""]
    assert not client.cancelled


@run_async
@pytest.mark.parametrize(("packets", "reason", "limits"), [
    ([(0.02, metadata(0))] * 12, "first_token_timeout", {}),
    ([(0, metadata(1)), *([(0.02, metadata(1))] * 7)], "generation_idle_timeout", {}),
    ([(0.02, metadata(count)) for count in range(1, 12)], "request_timeout", {"total": 0.11}),
])
async def test_grpc_timeout_cancels_and_logs_why(monkeypatch, caplog, packets, reason, limits):
    generation_timeouts(monkeypatch, **limits)
    client = TimedGrpcClient(packets)
    with pytest.raises(HTTPException) as raised:
        await asyncio.wait_for(grpc_results(client), timeout=1)
    assert raised.value.status_code == 504
    assert raised.value.reason == reason
    assert client.cancelled
    assert any(getattr(record, "event", None) == "triton.generation.timeout"
               and record.reason == reason for record in caplog.records)


@run_async
async def test_multimodal_chat_stream_has_a_first_token_deadline(monkeypatch):
    generation_timeouts(monkeypatch, first=0.04)
    client = TimedGrpcClient([(0.20, metadata(1))])
    with patch.object(tc, "get_grpc_client", AsyncMock(return_value=client)):
        async with aclosing(tc.stream_triton_multimodal_to_openai(
            chat_request(), FakeTokenizer(), "input", {"max_tokens": 5}, []
        )) as stream:
            assert "assistant" in await anext(stream)
            with pytest.raises(HTTPException) as raised:
                await anext(stream)
    assert raised.value.reason == "first_token_timeout"
    assert client.cancelled


@run_async
async def test_slow_grpc_consumer_can_resume_without_an_idle_timeout(monkeypatch):
    generation_timeouts(monkeypatch, idle=0.04, total=0.50)
    client = TimedGrpcClient([(0, Result(b"a", envelope(1, None, False))),
                             (0, Result(b"b", envelope(2)))])
    with patch.object(tc, "get_grpc_client", AsyncMock(return_value=client)):
        async with aclosing(tc.stream_triton_text_deltas("model", "input", {})) as stream:
            assert await anext(stream) == "a"
            await asyncio.sleep(0.08)
            assert [delta async for delta in stream] == ["b"]
    assert not client.cancelled


class Heartbeats(httpx.AsyncByteStream):
    def __init__(self, *, close_error=False):
        self.close_error = close_error
        self.closed = False


    async def __aiter__(self):
        while True:
            await asyncio.sleep(0.01)
            yield b": heartbeat\n\n"

    async def aclose(self):
        self.closed = True
        if self.close_error:
            raise httpx.CloseError("upstream connection already reset")


class FirstDeltaAndHeartbeats(Heartbeats):
    async def __aiter__(self):
        yield b'data: {"text_output":"first"}\n\n'
        async for heartbeat in super().__aiter__():
            yield heartbeat


@run_async
@pytest.mark.parametrize("close_error", [False, True])
async def test_http_heartbeats_do_not_reset_first_token_and_close_stream(monkeypatch, close_error):
    generation_timeouts(monkeypatch, first=0.06)
    heartbeats = Heartbeats(close_error=close_error)
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, stream=heartbeats)
    )) as client:
        with (
            patch.object(tc, "get_http_client", return_value=client),
            patch.object(tc, "_supports_generation_metadata", AsyncMock(return_value=False)),
            pytest.raises(HTTPException) as raised,
        ):
            async with aclosing(tc.stream_triton_http_text_deltas("model", "input", {})) as stream:
                await asyncio.wait_for(anext(stream), timeout=0.5)
    assert raised.value.reason == "first_token_timeout"
    assert heartbeats.closed


@run_async
@pytest.mark.parametrize("close_error", [False, True])
async def test_http_total_closes_upstream_during_downstream_backpressure(monkeypatch, caplog, close_error):
    generation_timeouts(monkeypatch, total=0.06)
    monkeypatch.setenv("GATEWAY_ENGINE_MAX_INFLIGHT_REQUESTS", "1")
    monkeypatch.setenv("GATEWAY_ENGINE_MAX_QUEUE_SIZE", "0")
    wire = FirstDeltaAndHeartbeats(close_error=close_error)

    def handler(request):
        if request.url.path.endswith("/generate"):
            return httpx.Response(200, json={"text_output": "next"})
        return httpx.Response(200, stream=wire)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with (
            patch.object(tc, "get_http_client", return_value=client),
            patch.object(tc, "_supports_generation_metadata", AsyncMock(return_value=False)),
        ):
            async with aclosing(tc.stream_triton_http_text_deltas("model", "input", {})) as stream:
                assert await anext(stream) == "first"
                await asyncio.sleep(0.10)
                assert wire.closed
                assert await tc.call_triton("model", "input", {}) == "next"
                assert any(getattr(record, "reason", None) == "request_timeout" for record in caplog.records)
                with pytest.raises(HTTPException) as raised:
                    await anext(stream)
    assert raised.value.reason == "request_timeout"


@run_async
async def test_grpc_total_returns_engine_slot_while_consumer_is_paused(monkeypatch):
    generation_timeouts(monkeypatch, total=0.06)
    monkeypatch.setenv("GATEWAY_ENGINE_MAX_INFLIGHT_REQUESTS", "1")
    monkeypatch.setenv("GATEWAY_ENGINE_MAX_QUEUE_SIZE", "0")
    client = TimedGrpcClient([(0, Result(b"first"))])
    with patch.object(tc, "get_grpc_client", AsyncMock(return_value=client)):
        async with aclosing(tc.stream_triton_text_deltas("model", "input", {})) as stream:
            assert await anext(stream) == "first"
            await asyncio.sleep(0.10)
            async with tc.triton_engine_call("pooling", "model", "grpc"):
                assert client.cancelled
            with pytest.raises(HTTPException) as raised:
                await anext(stream)
    assert raised.value.reason == "request_timeout"


@run_async
async def test_http_completion_only_uses_absolute_limit(monkeypatch):
    # If a first-token deadline were armed, it would expire immediately.
    generation_timeouts(monkeypatch, first=0, total=5)

    async def handler(request):
        if request.url.path.endswith("/stalled/generate"):
            await asyncio.Event().wait()
        return httpx.Response(200, json={"text_output": "hello"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with (
            patch.object(tc, "get_http_client", return_value=client),
            patch.object(tc, "_supports_generation_metadata", AsyncMock(return_value=False)),
        ):
            assert await tc.call_triton("model", "input", {}) == "hello"
            monkeypatch.setattr(tc, "REQUEST_TIMEOUT_SECONDS", 0.10)
            with pytest.raises(HTTPException) as raised:
                await asyncio.wait_for(tc.call_triton("stalled", "input", {}), timeout=2)
    assert raised.value.status_code == 504
    assert raised.value.reason == "request_timeout"
