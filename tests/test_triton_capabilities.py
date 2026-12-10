# SPDX-License-Identifier: Apache-2.0

import asyncio
from unittest.mock import AsyncMock

from gateway import triton_client


def test_cold_metadata_lookup_is_shared_and_survives_a_cancelled_waiter(monkeypatch):
    async def exercise():
        started = asyncio.Event()
        deliver = asyncio.Event()
        clients = 0

        async def metadata(*_args, **_kwargs):
            nonlocal clients
            clients += 1
            started.set()
            await deliver.wait()
            return {"inputs": [{"name": "image"}], "outputs": [{"name": "text_output"}]}

        client = AsyncMock()
        client.get_model_metadata.side_effect = metadata
        monkeypatch.setattr(triton_client, "get_grpc_client", AsyncMock(return_value=client))
        first = asyncio.create_task(triton_client._generation_capabilities("concurrent-capabilities"))
        await started.wait()
        followers = [
            asyncio.create_task(triton_client._generation_capabilities("concurrent-capabilities"))
            for _ in range(7)
        ]
        await asyncio.sleep(0)
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        deliver.set()
        expected = (frozenset({"image"}), frozenset({"text_output"}))
        assert await asyncio.gather(*followers) == [expected] * 7
        assert await triton_client._generation_capabilities("concurrent-capabilities") == expected
        assert clients == 1

    asyncio.run(exercise())


def test_transient_metadata_failure_expires_before_successful_cache(monkeypatch):
    async def exercise():
        client = AsyncMock()
        client.get_model_metadata.side_effect = [
            RuntimeError("temporarily unavailable"),
            {"inputs": [{"name": "image"}], "outputs": []},
        ]
        monkeypatch.setattr(triton_client, "get_grpc_client", AsyncMock(return_value=client))
        monkeypatch.setattr(triton_client, "_GENERATION_METADATA_FAILURE_TTL", 0, raising=False)
        assert await triton_client._generation_capabilities("recovering-capabilities") == (frozenset(), frozenset())
        for _ in range(2):
            assert await triton_client._generation_capabilities("recovering-capabilities") == (
                frozenset({"image"}), frozenset(),
            )
        assert client.get_model_metadata.await_count == 2

    asyncio.run(exercise())
