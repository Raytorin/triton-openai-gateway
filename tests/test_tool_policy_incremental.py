# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

import asyncio

from fastapi import HTTPException
import pytest

from gateway.generation_types import GenerationEvent


TOOLS = [{"type": "function", "function": {"name": "weather"}},
         {"type": "function", "function": {"name": "calendar"}}]


def event(delta, finish=None):
    return GenerationEvent("chat-run", 0, "test", delta, finish_reason=finish)


def call(name, *, index=0, arguments="{"):
    return {"tool_calls": [{"index": index, "type": "function", "id": f"call_{index}",
                            "function": {"name": name, "arguments": arguments}}]}


def test_tool_validation_passes_deltas_before_backend_completion():
    from gateway.tool_contract import validate_tool_events, validate_tool_request
    async def probe():
        release = asyncio.Event()

        async def source():
            yield event(call("weather"))
            await release.wait()
            yield event({"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]})
            yield event({}, "tool_calls")

        stream = validate_tool_events(source(), validate_tool_request(TOOLS, "required"))
        try:
            first = await asyncio.wait_for(anext(stream), 1)
            assert first.delta == call("weather")
            release.set()
            remaining = [item async for item in stream]
            assert remaining[0].delta["tool_calls"][0]["function"]["arguments"] == "}"
            assert remaining[-1].finish_reason == "tool_calls"
        finally:
            await stream.aclose()
    asyncio.run(probe())


@pytest.mark.parametrize("invalid", [call("undeclared"), call("calendar", index=1)])
def test_tool_validation_rejects_invalid_identity_before_sending(invalid):
    from gateway.tool_contract import validate_tool_events, validate_tool_request
    async def probe():
        async def source():
            yield event(call("weather"))
            yield event(invalid)
            yield event({}, "tool_calls")

        stream = validate_tool_events(source(), validate_tool_request(TOOLS, "auto", False))
        assert (await anext(stream)).delta == call("weather")
        with pytest.raises(HTTPException) as error:
            await anext(stream)
        assert error.value.status_code == 502
        assert "undeclared" not in error.value.detail
    asyncio.run(probe())


@pytest.mark.parametrize("finish", ["tool_calls", "length"])
def test_tool_validation_checks_completed_arguments_but_preserves_length(finish):
    from gateway.tool_contract import validate_tool_events, validate_tool_request
    async def probe():
        async def source():
            yield event(call("weather"))
            yield event({}, finish)

        stream = validate_tool_events(source(), validate_tool_request(TOOLS, "required"))
        assert (await anext(stream)).delta == call("weather")
        if finish == "length":
            assert (await anext(stream)).finish_reason == "length"
        else:
            with pytest.raises(HTTPException) as error:
                await anext(stream)
            assert error.value.status_code == 502
        await stream.aclose()
    asyncio.run(probe())


def test_tool_validation_does_not_succeed_after_a_late_backend_error():
    from gateway.tool_contract import validate_tool_events, validate_tool_request
    async def probe():
        async def source():
            yield event(call("weather", arguments="{}"))
            yield event({}, "tool_calls")
            raise RuntimeError("backend-only details")

        stream = validate_tool_events(source(), validate_tool_request(TOOLS, "required"))
        assert (await anext(stream)).delta == call("weather", arguments="{}")
        with pytest.raises(RuntimeError, match="backend-only"):
            await anext(stream)
        await stream.aclose()
    asyncio.run(probe())
