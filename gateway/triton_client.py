# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, aclosing, asynccontextmanager, nullcontext
from typing import Any
from urllib.parse import quote

import anyio
import httpx
import numpy as np
import tritonclient.grpc as grpcclient
import tritonclient.grpc.aio as grpc_aio
from grpc import StatusCode
from tritonclient.utils import InferenceServerException
from fastapi import HTTPException
from .context_errors import backend_context_length_error
from grpc.aio import AioRpcError

from .admission import AdmissionController, EngineWork
from .caller_stop import CallerStopFilter, resolve_caller_stop_finish, truncate_at_caller_stop
from .cpu_work import checkpoint, run_cpu
from .engine_work import effective_engine_work, estimate_engine_work, estimate_input_tokens, stream_with_engine_work
from .exact_template import contains_decimal, exact_json_dumps
from .generation_metadata import (
    GenerationMetadata, GenerationMetadataState, GenerationOutput, metadata_of,
    resolve_finish_reason, log_completion, GenerationMetadataError,
)
from .generation_timeouts import GenerationDeadlines
from .debug import log_chat_response_debug
from .multimodal import MediaPayload, MediaPayloads, encode_media_payload
from .metrics import (
    TRITON_STREAM_CANCELLED,
    TRITON_STREAMS_ACTIVE,
    triton_call,
)
from .observability import get_request_id, get_traceparent, log_event
from .output_contract import StreamFraming, StreamOutputDecoder, strip_declared_prompt_echo
from .generation_telemetry import (
    mark_first_generation_output, begin_visual_call, observe_visual_metadata,
    finish_visual_call,
)
from .prompt import build_usage, completion_reached_token_limit
from .reasoning import (
    DISABLED_REASONING_SETTINGS,
    ReasoningResult,
    ReasoningSettings,
    observe_reasoning_result,
    reasoning_message_fields,
    split_reasoning_output,
)
from .sanitizer import (
    THINK_CLOSE_TAGS, THINK_OPEN_TAGS, StreamingSanitizer, trim_completion_at_marker,
)
from .schemas import ChatCompletionRequest
from .structured_output import validate_structured_output
from .settings import (
    GENERATION_FIRST_TOKEN_TIMEOUT_SECONDS,
    GENERATION_IDLE_TIMEOUT_SECONDS,
    REQUEST_TIMEOUT_SECONDS,
    STREAM_HOLDBACK_CHARS,
    TRITON_BASE_URL,
    TRITON_GRPC_URL,
)
from .tool_parsers import extract_tool_calls


_http_client: httpx.AsyncClient | None = None
_health_http_client: httpx.AsyncClient | None = None
_grpc_client: grpc_aio.InferenceServerClient | None = None
_engine_admission = AdmissionController()
_grpc_client_lock = asyncio.Lock()
logger = logging.getLogger("triton-chat-gateway")
REASONING_STREAM_HOLDBACK_CHARS = 12


class _GenerationCallMetadata(GenerationMetadataState):
    """Observe one actual call before text processing, including empty packets."""
    def __init__(self, visual=False):
        super().__init__()
        self.visual = visual
        self.call_id = None
        self.closed = False

    def __enter__(self):
        if self.visual and self.call_id is None:
            self.call_id = begin_visual_call()
        return self

    def update_json(self, payload):
        super().update_json(payload)
        if self.call_id is None and self.metadata.vision_usage is not None:
            self.call_id = begin_visual_call()
        observe_visual_metadata(self.call_id, self.metadata)
        if self.metadata.finished:
            self.close("success" if self.metadata.finish_reason in {"stop", "length"} else "error")

    def close(self, status="success"):
        if not self.closed or status in {"error", "cancelled"}:
            finish_visual_call(self.call_id, status)
            self.closed = True

    def __exit__(self, kind, error, traceback):
        terminal_close = (isinstance(error, GeneratorExit) and self.metadata is not None
                          and self.metadata.finished and self.metadata.finish_reason in {"stop", "length"})
        status = ("success" if terminal_close
                  else "cancelled" if isinstance(error, (asyncio.CancelledError, GeneratorExit))
                  else "error" if error is not None else "success")
        self.close(status)


@asynccontextmanager
async def _generation_results(state, source):
    with state:
        async with aclosing(source) as results:
            yield results


def _has_visual_input(images=(), media=None):
    return bool(images or media and (media.images or media.videos or media.pdfs))


# Client identity plus bounded lifetime avoids stale capabilities after model reload.
_generation_metadata_capabilities = {}
_generation_metadata_inflight = {}
_GENERATION_METADATA_TTL = 30.0
_GENERATION_METADATA_FAILURE_TTL = 1.0
_GENERATION_METADATA_TIMEOUT = 2.0
_NO_CAPABILITIES = (frozenset(), frozenset())


async def _generation_capabilities(model_name: str, transport: str = "grpc"):
    client = await get_grpc_client() if transport == "grpc" else get_http_client()
    key = (transport, id(client), model_name)
    cached = _generation_metadata_capabilities.get(key)
    if cached and cached[0] is client and time.monotonic() < cached[1]:
        return cached[2]

    pending_key = (asyncio.get_running_loop(), *key)
    lookup = _generation_metadata_inflight.get(pending_key)
    if lookup is None:
        async def refresh():
            try:
                capabilities, ttl = await _fetch_generation_capabilities(client, model_name, transport)
                _generation_metadata_capabilities.pop(key, None)
                if len(_generation_metadata_capabilities) >= 256:
                    oldest = next(iter(_generation_metadata_capabilities))
                    _generation_metadata_capabilities.pop(oldest)
                _generation_metadata_capabilities[key] = (client, time.monotonic() + ttl, capabilities)
                return capabilities
            finally:
                _generation_metadata_inflight.pop(pending_key, None)

        lookup = asyncio.create_task(refresh())
        if not lookup.done():
            _generation_metadata_inflight[pending_key] = lookup
    # A disconnected caller should not interrupt discovery for its peers.
    return await asyncio.shield(lookup)


async def _fetch_generation_capabilities(client, model_name: str, transport: str):
    try:
        async with asyncio.timeout(_GENERATION_METADATA_TIMEOUT):
            if transport == "grpc":
                data = await client.get_model_metadata(
                    model_name, as_json=True, client_timeout=_GENERATION_METADATA_TIMEOUT,
                )
            else:
                response = await client.get(
                    f"{TRITON_BASE_URL}/v2/models/{quote(model_name, safe='')}",
                    timeout=_GENERATION_METADATA_TIMEOUT, headers=_request_headers(),
                )
                response.raise_for_status()
                data = response.json()
        if isinstance(data, dict):
            inputs = frozenset(item["name"] for item in data.get("inputs", [])
                               if isinstance(item, dict) and isinstance(item.get("name"), str))
            outputs = frozenset(item["name"] for item in data.get("outputs", [])
                                if isinstance(item, dict) and isinstance(item.get("name"), str))
            return (inputs, outputs), _GENERATION_METADATA_TTL
    except Exception:
        # Optional capability discovery must not retry or execute generation.
        pass
    return _NO_CAPABILITIES, _GENERATION_METADATA_FAILURE_TTL


async def _supports_generation_metadata(model_name: str, transport: str = "grpc") -> bool:
    inputs, outputs = await _generation_capabilities(model_name, transport)
    return "return_generation_metadata" in inputs and "generation_metadata" in outputs


async def _supports_media_parameters(model_name: str) -> bool:
    inputs, _ = await _generation_capabilities(model_name)
    return "media_parameters" in inputs


async def validate_embedding_media_inputs(model_name: str, media: MediaPayloads) -> frozenset[str]:
    names, _ = await _generation_capabilities(model_name)
    if not names:
        raise HTTPException(502, "Cannot verify the embedding backend inputs")
    required = {"embedding_request"}
    if media.has_any:
        required.update({"media_parameters", *media.order})
    if missing := required - names:
        raise HTTPException(400, "Embedding backend does not expose inputs: " + ", ".join(sorted(missing)))
    return names


async def _generation_outputs(model_name, inputs):
    supported = await _supports_generation_metadata(model_name)
    outputs = [grpcclient.InferRequestedOutput("text_output")]
    if supported:
        flag = grpcclient.InferInput("return_generation_metadata", [1], "BOOL")
        flag.set_data_from_numpy(np.asarray([True], dtype=np.bool_))
        inputs.append(flag)
        outputs.append(grpcclient.InferRequestedOutput("generation_metadata"))
    return outputs, supported


def _read_grpc_generation_metadata(item, state, expected):
    if not expected:
        return
    payload = item.as_numpy("generation_metadata")
    if payload is not None:
        values = _decode_numpy_strings(payload)
        if len(values) != 1:
            raise GenerationMetadataError("Invalid generation metadata tensor from Triton")
        state.update_json(values[0])
        return state.metadata


def _read_http_generation_metadata(payload, state):
    if not isinstance(payload, dict):
        raise GenerationMetadataError("Invalid generation response from Triton")
    value = payload.get("generation_metadata")
    if value is None:
        outputs = payload.get("outputs", [])
        if not isinstance(outputs, list) or any(not isinstance(output, dict) for output in outputs):
            raise GenerationMetadataError("Invalid generation output tensors from Triton")
        for output in outputs:
            if output.get("name") == "generation_metadata":
                value = output.get("data")
                break
    if value is None:
        return
    if isinstance(value, list):
        if len(value) != 1:
            raise GenerationMetadataError("Invalid generation metadata tensor from Triton")
        value = value[0]
    state.update_json(value)
    return state.metadata


def _http_generation_payload(response):
    try:
        return response.json()
    except ValueError as error:
        raise GenerationMetadataError("Invalid generation JSON from Triton") from error


def _check_generation_metadata(state, expected, *, stopped_locally=False):
    if expected and state.metadata is None and not stopped_locally:
        raise GenerationMetadataError("Triton omitted advertised generation metadata")
    resolve_finish_reason(state.metadata, stopped_locally=stopped_locally)


def _check_generation_delta(previous_metadata, has_text):
    if has_text and previous_metadata is not None and previous_metadata.finished:
        raise GenerationMetadataError("Triton continued text after terminal metadata")


def _generation_deadlines(operation, model, transport, *, progress=False):
    return GenerationDeadlines(
        operation, model, transport, total=REQUEST_TIMEOUT_SECONDS,
        first=GENERATION_FIRST_TOKEN_TIMEOUT_SECONDS if progress else None,
        idle=GENERATION_IDLE_TIMEOUT_SECONDS if progress else None,
    )




def _process_completed_generation(
    request: ChatCompletionRequest,
    tokenizer,
    prompt: str,
    generated_text: str,
    reasoning_settings: ReasoningSettings | None,
    *,
    has_tools: bool = False,
    includes_prompt: bool = False,
) -> tuple[str, ReasoningResult, dict[str, Any], bool]:
    settings = reasoning_settings or DISABLED_REASONING_SETTINGS
    metadata = metadata_of(generated_text)
    if includes_prompt:
        generated_text = strip_declared_prompt_echo(generated_text, prompt)
    raw_generated_text = GenerationOutput(generated_text, metadata)
    log_completion(request.model, raw_generated_text, metadata_of(raw_generated_text))
    structured = _structured_output_requested(request)
    if has_tools and not structured:
        reasoning_result = split_tool_reasoning(raw_generated_text, settings, final=True)
    else:
        reasoning_result = _split_visible_output(raw_generated_text, settings, structured=structured)
    content, caller_stopped = truncate_at_caller_stop(reasoning_result.content, request.stop)
    if not structured and not has_tools:
        content, _ = trim_completion_at_marker(content)
    usage = build_usage(
        tokenizer,
        prompt,
        raw_generated_text,
        reasoning_text=reasoning_result.reasoning,
    )
    reasoning_tokens, content_tokens = observe_reasoning_result(
        request.model,
        tokenizer,
        settings,
        reasoning_result,
    )
    log_event(
        logger,
        "chat.reasoning_processed",
        "Reasoning policy applied to chat response",
        model=request.model,
        reasoning_mode=settings.mode,
        reasoning_parser=settings.parser,
        reasoning_detected=reasoning_result.detected,
        reasoning_incomplete=reasoning_result.incomplete,
        reasoning_tokens=reasoning_tokens,
        content_tokens=content_tokens,
    )
    return GenerationOutput(content, metadata_of(generated_text)), reasoning_result, usage, caller_stopped


def _structured_output_requested(request: ChatCompletionRequest) -> bool:
    return request.response_format is not None and request.response_format.type in {"json_object", "json_schema"}


def _split_visible_output(text, settings, *, structured):
    return ReasoningResult("", text, False) if structured else split_reasoning_output(text, settings)


_THINK_TAGS = (*THINK_OPEN_TAGS, *THINK_CLOSE_TAGS)
_TOOL_START_MARKERS = ("<tool_call>", "<function=")
_REASONING_MARKERS = (*_THINK_TAGS, *_TOOL_START_MARKERS)
_REASONING_MARKER_PATTERN = re.compile("|".join(map(re.escape, _REASONING_MARKERS)))
_REASONING_MARKER_OVERLAP = max(map(len, _REASONING_MARKERS)) - 1


def _without_partial_think_tag(content: str) -> str:
    start = content.rfind("<", max(0, len(content) - _REASONING_MARKER_OVERLAP))
    if start >= 0:
        tail = content[start:]
        if any(len(tail) < len(tag) and tag.startswith(tail) for tag in _THINK_TAGS):
            return content[:start]
    return content


class _StreamingReasoning:
    """Maintain a marker cursor for plain or settled output snapshots.

    The existing splitters handle transitions and ambiguous protocols. Once a
    closed reasoning block has an unchanged visible tail, ordinary appended
    text cannot change the parsed prefix unless it adds a protocol marker.
    """

    def __init__(self, settings: ReasoningSettings, *, structured: bool, tools: bool = False):
        self.settings = settings
        self.structured = structured
        self.tools = tools
        self._reset()

    def _reset(self):
        self.previous = ""
        self.first_nonspace = ""
        self.last_marker = ""
        self.last_marker_end = 0
        self.saw_tool = False
        self.settled = None

    def parse(self, text: str, *, final: bool = False) -> ReasoningResult:
        if self.structured or self.settings.parser == "none":
            return ReasoningResult("", text, False)
        if final:
            return self._split(text, final=True)
        if not text.startswith(self.previous):
            self._reset()

        old_length = len(self.previous)
        self.previous = text
        delta = text[old_length:]
        if self.tools and not self.first_nonspace:
            self.first_nonspace = delta.lstrip()[:1]
            self.saw_tool = self.first_nonspace in ("{", "[")
        start = max(0, old_length - _REASONING_MARKER_OVERLAP)
        for marker in _REASONING_MARKER_PATTERN.finditer(text, start):
            if marker.end() > old_length:
                self.last_marker, self.last_marker_end = marker.group(), marker.end()
                self.saw_tool = self.saw_tool or self.last_marker in _TOOL_START_MARKERS
                self.settled = None

        if self.settled is not None:
            prior = self.settled
            self.settled = ReasoningResult(prior.reasoning, prior.content + delta, prior.detected)
            return self.settled
        if not self.last_marker and not self.saw_tool:
            if self.settings.enable_thinking:
                detected = bool(text) or self.tools and self.settings.prefills_thinking
                return ReasoningResult(text.strip(), "", detected, incomplete=True)
            return ReasoningResult("", _without_partial_think_tag(text) if self.tools else text, False)

        result = self._split(text)
        if not self.saw_tool and self.last_marker in THINK_CLOSE_TAGS and not result.incomplete:
            # A full unchanged, nonblank tail beyond the last closing marker
            # also rules out new tags formed across a removed tag boundary.
            tail_start = len(text) - _REASONING_MARKER_OVERLAP
            if tail_start >= self.last_marker_end:
                tail = text[tail_start:]
                if tail.strip() and result.content.endswith(tail):
                    self.settled = result
        return result

    def _split(self, text, *, final=False):
        if self.tools:
            return split_tool_reasoning(text, self.settings, final=final)
        return split_reasoning_output(text, self.settings)


def _visible_stream_snapshot(text, stops, sanitizer, *, final=False):
    text, caller_stopped = stops.apply(text, final=final)
    if sanitizer is None:
        return text, caller_stopped, caller_stopped
    if final or caller_stopped:
        text, protocol_stopped = trim_completion_at_marker(text)
    else:
        text, protocol_stopped = sanitizer.sanitize(text)
        if not protocol_stopped:
            text = text[:-STREAM_HOLDBACK_CHARS]
    return text, protocol_stopped or caller_stopped, caller_stopped


def _reasoning_delta(
    reasoning_result: ReasoningResult,
    settings: ReasoningSettings,
    emitted_reasoning: str,
    *,
    final: bool,
) -> tuple[str, str]:
    if not settings.expose_reasoning:
        return "", emitted_reasoning
    safe_reasoning = reasoning_result.reasoning
    if (
        not final
        and reasoning_result.incomplete
        and len(safe_reasoning) > REASONING_STREAM_HOLDBACK_CHARS
    ):
        safe_reasoning = safe_reasoning[:-REASONING_STREAM_HOLDBACK_CHARS]
    elif not final and reasoning_result.incomplete:
        safe_reasoning = ""

    if safe_reasoning.startswith(emitted_reasoning):
        delta = safe_reasoning[len(emitted_reasoning) :]
    else:
        # Cumulative output should be monotonic. Suppress a non-monotonic
        # parser transition rather than duplicating reasoning in the client.
        delta = ""
    return delta, safe_reasoning if delta else emitted_reasoning


def get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(REQUEST_TIMEOUT_SECONDS),
        )
    return _http_client


def get_health_http_client() -> httpx.AsyncClient:
    global _health_http_client
    if _health_http_client is None or _health_http_client.is_closed:
        _health_http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(2.0),
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
        )
    return _health_http_client


async def close_http_client() -> None:
    _generation_metadata_capabilities.clear()
    global _http_client, _health_http_client
    clients = (_http_client, _health_http_client)
    _http_client = _health_http_client = None
    await asyncio.gather(*(client.aclose() for client in clients if client is not None and not client.is_closed))


async def get_grpc_client() -> grpc_aio.InferenceServerClient:
    global _grpc_client
    if _grpc_client is not None:
        return _grpc_client
    async with _grpc_client_lock:
        if _grpc_client is None:
            _grpc_client = grpc_aio.InferenceServerClient(url=TRITON_GRPC_URL)
        return _grpc_client


async def close_grpc_client() -> None:
    _generation_metadata_capabilities.clear()
    global _grpc_client
    async with _grpc_client_lock:
        client = _grpc_client
        _grpc_client = None
    if client is not None:
        await client.close()


async def is_triton_live() -> bool:
    return await _check_triton_health("/v2/health/live")


async def is_triton_ready() -> bool:
    return await _check_triton_health("/v2/health/ready")


async def is_triton_model_ready(model_name: str) -> bool:
    return await _check_triton_health(f"/v2/models/{quote(model_name, safe='')}/ready")


async def _check_triton_health(path: str) -> bool:
    try:
        response = await get_health_http_client().get(
            f"{TRITON_BASE_URL}{path}",
            headers=_request_headers(),
        )
    except httpx.HTTPError:
        return False
    return response.status_code == 200


@asynccontextmanager
async def triton_engine_call(
    operation: str, model_name: str, transport: str, deadlines: GenerationDeadlines | None = None,
    *, work: EngineWork = EngineWork(),
):
    """Bound actual inference calls across routes and transports."""
    queued_at = deadlines.loop.time() if deadlines is not None else 0.0
    lease = await _engine_admission.acquire_engine(model_name, work=effective_engine_work(model_name, work))
    try:
        if deadlines is not None:
            deadlines.exclude_admission_wait(deadlines.loop.time() - queued_at)
        with triton_call(operation, model_name, transport):
            yield lease
    finally:
        with anyio.CancelScope(shield=True):
            await lease.release()


async def list_ready_triton_models() -> list[str] | None:
    try:
        response = await get_http_client().post(
            f"{TRITON_BASE_URL}/v2/repository/index",
            json={"ready": True},
            timeout=2.0,
            headers=_request_headers(),
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        return None
    if not isinstance(payload, list):
        return None
    return sorted(
        {
            str(item["name"])
            for item in payload
            if isinstance(item, dict)
            and item.get("name")
            and str(item.get("state", "READY")).upper() == "READY"
        }
    )


def _is_context_length_error(text: str) -> bool:
    lowered = text.lower()
    return all(marker.lower() in lowered for marker in ("longer than", "maximum model length"))


def _triton_grpc_error(operation: str, exc: Exception) -> HTTPException:
    detail = str(exc)
    if context_error := backend_context_length_error(detail):
        return context_error
    lowered = detail.lower()
    limit_markers = (
        "maximum model length",
        "exceeds the configured maximum",
        "configured maximum",
        "media item is",
        "media items; maximum",
        "source pixels; maximum",
        "video frames; maximum",
        "pdf has",
    )
    invalid_media_markers = (
        "not valid base64",
        "contains no decodable",
        "contains no pages",
        "no supported image placeholder",
        "remote urls must be materialized",
    )
    task_mismatch_markers = (
        "does not support 'generate' request",
        "does not support 'embed' request",
    )
    lora_unrecognized_markers = (
        "is not supported, we currently support",
        "lora feature is not enabled",
    )
    if any(marker in lowered for marker in limit_markers):
        status_code = 413
    elif any(
        marker in lowered
        for marker in (*invalid_media_markers, *task_mismatch_markers, *lora_unrecognized_markers)
    ):
        status_code = 400
    else:
        status_code = 502
    if _is_invalid_argument(exc):
        return HTTPException(413 if status_code == 413 else 400,
                             detail="The inference backend rejected the request")
    return HTTPException(
        status_code=status_code,
        detail=f"Triton {operation} failed: {detail}",
    )


def _is_invalid_argument(exc: Exception) -> bool:
    if isinstance(exc, AioRpcError):
        return exc.code() == StatusCode.INVALID_ARGUMENT
    return isinstance(exc, InferenceServerException) and exc.status() in {
        "StatusCode.INVALID_ARGUMENT", "INVALID_ARGUMENT", "INVALID_ARG",
    }


def extract_text_output(response_json: dict[str, Any]) -> str:
    text_output = response_json.get("text_output")
    if text_output is not None:
        return str(text_output)

    for output in response_json.get("outputs", []):
        if output.get("name") != "text_output":
            continue
        data = output.get("data") or []
        if not data:
            return ""
        value = data[0]
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return str(value)

    raise HTTPException(status_code=500, detail="Triton response does not contain text_output")


def extract_uint_output(response_json: dict[str, Any], name: str) -> int:
    for output in response_json.get("outputs", []):
        if output.get("name") != name:
            continue
        data = output.get("data") or []
        if not data:
            return 0
        return int(data[0])
    return 0


async def _stream_grpc_results(
    operation: str,
    model_name: str,
    inputs: list[grpcclient.InferInput] | Callable[[], Awaitable[list[grpcclient.InferInput]]],
    outputs: list[grpcclient.InferRequestedOutput],
    *,
    streaming: bool = False,
    deadlines: GenerationDeadlines | None = None,
) -> AsyncIterator[grpcclient.InferResult]:
    async with triton_engine_call(operation, model_name, "grpc", deadlines) as lease:
        if callable(inputs):
            inputs = await (deadlines.wait(inputs) if deadlines else inputs())
        client = await (deadlines.wait(get_grpc_client) if deadlines else get_grpc_client())
        request_id = _new_triton_request_id(operation)

        async def request_iterator():
            yield {
                "model_name": model_name,
                "inputs": inputs,
                "outputs": outputs,
                "request_id": request_id,
            }

        response_iterator = client.stream_infer(
            request_iterator(),
            stream_timeout=(max(0, deadlines.total_at - deadlines.loop.time())
                            if deadlines else REQUEST_TIMEOUT_SECONDS),
            headers=_request_headers(grpc=True),
        )
        cancelled = False

        def cancel_transport():
            nonlocal cancelled
            if not cancelled:
                cancelled = True
                response_iterator.cancel()
                if streaming:
                    TRITON_STREAM_CANCELLED.labels(model_name).inc()

        def close_at_deadline():
            deadlines.expire_total()
            if not deadlines.waiting:
                # The caller can remain paused after its upstream RPC expires.
                cancel_transport()
                deadlines.loop.create_task(lease.release())

        timer = deadlines.loop.call_at(deadlines.total_at, close_at_deadline) if deadlines else None
        completed = False
        if streaming:
            TRITON_STREAMS_ACTIVE.labels(model_name).inc()
        try:
            responses = aiter(response_iterator)
            while True:
                try:
                    result, error = await (deadlines.wait(anext, responses)
                                           if deadlines else anext(responses))
                except StopAsyncIteration:
                    break
                except AioRpcError as exc:
                    if deadlines and exc.code() == StatusCode.DEADLINE_EXCEEDED:
                        deadlines.fail("request_timeout")
                    raise
                if error is not None:
                    raise error
                if result is not None:
                    with deadlines.delivering() if deadlines else nullcontext():
                        yield result
            completed = True
        finally:
            if timer is not None:
                timer.cancel()
            if not completed:
                cancel_transport()
            if streaming:
                TRITON_STREAMS_ACTIVE.labels(model_name).dec()


def weighted_grpc_results(operation, model_name, inputs, outputs, *, work: EngineWork, **options):
    return stream_with_engine_work(
        _stream_grpc_results(operation, model_name, inputs, outputs, **options),
        model_name, effective_engine_work(model_name, work),
    )


def _estimated_generation_work(prompt, sampling_parameters, images=(), media=None):
    limit = sampling_parameters.get("max_tokens", 0)
    return estimate_engine_work(
        prompt, output_tokens=limit if type(limit) is int and limit > 0 else 0, images=images, media=media,
    )


def _new_triton_request_id(operation: str) -> str:
    parent_id = get_request_id() or uuid.uuid4().hex
    return f"{parent_id}:{operation}:{uuid.uuid4().hex[:8]}"


def _request_headers(*, grpc: bool = False) -> dict[str, str]:
    request_id = get_request_id()
    headers = {"triton_grpc_error": "true"} if grpc else {}
    if request_id:
        headers.update(
            {
                "x-request-id": request_id,
                "triton-request-id": request_id,
            }
        )
    traceparent = get_traceparent()
    if traceparent:
        headers["traceparent"] = traceparent
    return headers


def _with_request_id(payload: dict[str, Any]) -> dict[str, Any]:
    request_id = get_request_id()
    return {"id": request_id, **payload} if request_id else payload


def _decode_numpy_first(value: np.ndarray | None) -> Any:
    if value is None:
        return None

    flattened = value.reshape(-1)
    if flattened.size == 0:
        return None

    item = flattened[0]
    if isinstance(item, bytes):
        return item.decode("utf-8")
    if isinstance(item, np.bytes_):
        return item.tobytes().decode("utf-8")
    if hasattr(item, "item"):
        return item.item()
    return item


def _decode_numpy_strings(value: np.ndarray | None) -> list[str]:
    if value is None:
        return []

    decoded: list[str] = []
    for item in value.reshape(-1):
        if isinstance(item, bytes):
            decoded.append(item.decode("utf-8"))
        elif isinstance(item, np.bytes_):
            decoded.append(item.tobytes().decode("utf-8"))
        elif item is not None:
            decoded.append(str(item.item() if hasattr(item, "item") else item))
    return decoded


def _is_triton_final_response(result: grpcclient.InferResult) -> bool:
    get_response = getattr(result, "get_response", None)
    if get_response is None:
        return False

    try:
        response = get_response(as_json=True)
    except TypeError:
        try:
            response = get_response()
        except Exception:
            return False
    except Exception:
        return False

    parameters = {}
    if isinstance(response, dict):
        parameters = response.get("parameters") or {}
    else:
        parameters = getattr(response, "parameters", {}) or {}

    final_parameter = parameters.get("triton_final_response")
    if isinstance(final_parameter, dict):
        return bool(
            final_parameter.get("bool_param")
            or final_parameter.get("boolParam")
            or final_parameter.get("bool_value")
        )
    if hasattr(final_parameter, "bool_param"):
        return bool(final_parameter.bool_param)
    if isinstance(final_parameter, bool):
        return final_parameter
    return False


def _build_grpc_embedding_inputs(
    model_input: str | list[int],
    dimensions: int | None,
    *,
    output_types: list[str] | None = None,
    sparse_top_k: int | None = None,
    lora_name: str | None = None,
    media: MediaPayloads | None = None,
    pooling_task: str | None = None,
    pooling_adapter: str = "native",
    pooling_max_values: int | None = None,
    pooling_tensor_output: bool = False,
) -> list[grpcclient.InferInput]:
    embedding_request: dict[str, Any] = {"input": model_input, "pooling_params": {}}
    if pooling_task is not None:
        embedding_request["pooling_task"] = pooling_task
    if pooling_adapter != "native":
        embedding_request["pooling_adapter"] = pooling_adapter
    if pooling_max_values is not None:
        embedding_request["pooling_max_values"] = pooling_max_values
    if pooling_tensor_output:
        embedding_request["pooling_tensor_output"] = True
    if dimensions is not None:
        embedding_request["pooling_params"]["dimensions"] = [dimensions]
    if output_types is not None:
        embedding_request["output_types"] = output_types
        embedding_request["sparse_format"] = "indices_values"
    if sparse_top_k is not None:
        embedding_request["sparse_top_k"] = sparse_top_k
    if lora_name is not None:
        embedding_request["lora_name"] = lora_name

    embedding_request_json = json.dumps(embedding_request, ensure_ascii=False)

    embedding_input = grpcclient.InferInput("embedding_request", [1], "BYTES")
    embedding_input.set_data_from_numpy(
        np.asarray([embedding_request_json.encode("utf-8")], dtype=np.object_)
    )

    return_input_tokens = grpcclient.InferInput("return_num_input_tokens", [1], "BOOL")
    return_input_tokens.set_data_from_numpy(np.asarray([True], dtype=np.bool_))

    return_output_tokens = grpcclient.InferInput("return_num_output_tokens", [1], "BOOL")
    return_output_tokens.set_data_from_numpy(np.asarray([True], dtype=np.bool_))

    inputs = [embedding_input, return_input_tokens, return_output_tokens]
    if media is not None and media.has_any:
        _append_media_inputs(inputs, media)
    return inputs


def _build_grpc_generate_inputs(
    prompt: str,
    sampling_parameters: dict[str, Any],
    images: list[str],
    stream: bool,
    media: MediaPayloads | None = None,
) -> list[grpcclient.InferInput]:
    inputs = _build_grpc_text_generation_base_inputs(prompt, sampling_parameters, stream)
    if media is None:
        encoded_images = []
        for image in images:
            checkpoint()
            encoded_images.append(image.encode("utf-8"))
        _append_bytes_input(inputs, "image", encoded_images)
        return inputs

    _append_media_inputs(inputs, media)
    return inputs


async def _prepare_grpc_generation(prompt, sampling_parameters, images, *, stream, media):
    options = {"media": media} if media is not None else {}
    if images or (media is not None and media.has_any) or len(prompt) > 4096:
        return await run_cpu(_build_grpc_generate_inputs, prompt, sampling_parameters, images, stream=stream, **options)
    return _build_grpc_generate_inputs(prompt, sampling_parameters, images, stream=stream, **options)


async def _prepare_grpc_embedding(model_input, dimensions, *, media=None, **options):
    if (media is not None and media.has_any) or len(model_input) > 4096:
        return await run_cpu(_build_grpc_embedding_inputs, model_input, dimensions, media=media, **options)
    return _build_grpc_embedding_inputs(model_input, dimensions, media=media, **options)


def _append_media_inputs(inputs: list[grpcclient.InferInput], media: MediaPayloads) -> None:
    _append_media_input(inputs, "image", media.images)
    _append_media_input(inputs, "video", media.videos)
    _append_media_input(inputs, "audio", media.audios)
    _append_media_input(inputs, "pdf", media.pdfs)

    media_parameters = grpcclient.InferInput("media_parameters", [1], "BYTES")
    parameters = {**media.parameters, "media_order": media.order,
                  "image_origins": [payload.source_kind or "image" for payload in media.images]}
    media_parameters.set_data_from_numpy(
        np.asarray(
            [json.dumps(parameters).encode("utf-8")],
            dtype=np.object_,
        )
    )
    inputs.append(media_parameters)


def _append_media_input(
    inputs: list[grpcclient.InferInput],
    name: str,
    payloads: list[MediaPayload],
) -> None:
    encoded = []
    for payload in payloads:
        checkpoint()
        encoded.append(encode_media_payload(payload))
    _append_bytes_input(inputs, name, encoded)


def _append_bytes_input(
    inputs: list[grpcclient.InferInput],
    name: str,
    values: list[bytes],
) -> None:
    if not values:
        return
    tensor = grpcclient.InferInput(name, [len(values)], "BYTES")
    tensor.set_data_from_numpy(np.asarray(values, dtype=np.object_))
    inputs.append(tensor)


def _build_grpc_text_generation_base_inputs(
    prompt: str,
    sampling_parameters: dict[str, Any],
    stream: bool,
) -> list[grpcclient.InferInput]:
    text_input = grpcclient.InferInput("text_input", [1], "BYTES")
    text_input.set_data_from_numpy(np.asarray([prompt.encode("utf-8")], dtype=np.object_))

    stream_input = grpcclient.InferInput("stream", [1], "BOOL")
    stream_input.set_data_from_numpy(np.asarray([stream], dtype=np.bool_))

    sampling_input = grpcclient.InferInput("sampling_parameters", [1], "BYTES")
    sampling_input.set_data_from_numpy(
        np.asarray(
            [json.dumps(sampling_parameters, ensure_ascii=False).encode("utf-8")],
            dtype=np.object_,
        )
    )

    exclude_input = grpcclient.InferInput("exclude_input_in_output", [1], "BOOL")
    exclude_input.set_data_from_numpy(np.asarray([True], dtype=np.bool_))

    return [text_input, stream_input, sampling_input, exclude_input]


async def call_triton_embeddings(
    model_name: str,
    model_input: str | list[int],
    dimensions: int | None,
    lora_name: str | None = None,
    *,
    media: MediaPayloads | None = None,
) -> tuple[list[float], int]:
    inputs: list[grpcclient.InferInput] | Callable[[], Awaitable[list[grpcclient.InferInput]]]
    if media is None:
        inputs = await _prepare_grpc_embedding(model_input, dimensions, lora_name=lora_name)
    else:
        # Validate the schema and pack the media only after workload admission.
        async def prepare_inputs():
            names = await validate_embedding_media_inputs(model_name, media)
            tensors = await _prepare_grpc_embedding(model_input, dimensions, lora_name=lora_name, media=media)
            if "text_input" in names:
                _append_bytes_input(tensors, "text_input", [b""])
            return tensors

        inputs = prepare_inputs
    outputs = [
        grpcclient.InferRequestedOutput("text_output"),
        grpcclient.InferRequestedOutput("num_input_tokens"),
        grpcclient.InferRequestedOutput("num_output_tokens"),
    ]
    try:
        embedding: list[float] | None = None
        prompt_tokens = 0
        async with aclosing(
            weighted_grpc_results(
                "embeddings", model_name, inputs, outputs, work=estimate_engine_work(model_input, media=media),
            )
        ) as results:
            async for item in results:
                embedding_json = _decode_numpy_first(item.as_numpy("text_output"))
                if embedding_json is None:
                    continue
                parsed = json.loads(str(embedding_json))
                if not isinstance(parsed, list):
                    raise HTTPException(
                        status_code=502,
                        detail=(
                            "Unexpected embeddings payload type from Triton: "
                            f"{type(parsed).__name__}"
                        ),
                    )
                embedding = [float(value) for value in parsed]
                prompt_tokens_value = _decode_numpy_first(
                    item.as_numpy("num_input_tokens")
                )
                prompt_tokens = int(prompt_tokens_value or 0)
        if embedding is None:
            raise HTTPException(
                status_code=502,
                detail="Triton embeddings response does not contain text_output",
            )
        return embedding, prompt_tokens
    except HTTPException:
        raise
    except (InferenceServerException, AioRpcError) as exc:
        raise _triton_grpc_error("embeddings gRPC infer", exc) from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Invalid embeddings payload from Triton: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Triton embeddings gRPC request failed: {exc}",
        ) from exc


def _pooling_vector(values: Any) -> bool:
    return isinstance(values, list) and bool(values) and all(
        type(value) in (int, float) and math.isfinite(value) for value in values
    )


def _pooling_matrix(values: Any) -> bool:
    if not isinstance(values, list) or not values or not _pooling_vector(values[0]):
        return False
    width = len(values[0])
    return all(_pooling_vector(row) and len(row) == width for row in values[1:])


def pooling_output_size(output, task: str) -> int:
    if task == "embed" and _pooling_vector(output):
        return len(output)
    if task == "token_embed" and _pooling_matrix(output):
        return len(output) * len(output[0])
    if task == "plugin" and isinstance(output, dict) and output.keys() == {"dense", "multivector"}:
        return pooling_output_size(output["dense"], "embed") + pooling_output_size(output["multivector"], "token_embed")
    raise HTTPException(502, "Triton returned an invalid pooling output shape or value")


_POOLING_OUTPUTS_BY_TASK = {
    "embed": {"dense": ("pooling_embedding", 1)},
    "token_embed": {"multivector": ("pooling_multivector", 2)},
    "plugin": {"dense": ("pooling_embedding", 1), "multivector": ("pooling_multivector", 2)},
}


def _read_pooling_tensors(item, task, outputs, max_values):
    heads = {head: item.as_numpy(name) for head, (name, _) in outputs.items()}
    if all(value is None for value in heads.values()):
        return None, 0
    if any(
        not isinstance(value, np.ndarray) or value.dtype != np.float32
        or value.ndim != outputs[head][1] or not value.size
        for head, value in heads.items()
    ):
        raise HTTPException(502, "Triton returned an invalid pooling output shape or value")
    size = sum(value.size for value in heads.values())
    if size > max_values:
        raise HTTPException(413, "Pooling output exceeds the configured value limit")
    if not all(np.isfinite(value).all() for value in heads.values()):
        raise HTTPException(502, "Triton returned an invalid pooling output shape or value")
    return (heads if task == "plugin" else next(iter(heads.values()))), size


async def call_triton_pooling(
    model_name: str,
    model_input: str | list[int],
    task: str,
    *,
    adapter: str,
    max_values: int,
    media: MediaPayloads | None = None,
) -> tuple[Any, int, int]:
    names, available_outputs = await _generation_capabilities(model_name)
    if "embedding_request" not in names:
        raise HTTPException(502, "Cannot verify the Triton pooling input schema")
    typed_outputs = _POOLING_OUTPUTS_BY_TASK[task]
    tensor_names = [name for name, _ in typed_outputs.values()]
    use_tensors = all(name in available_outputs for name in tensor_names)
    inputs = await _prepare_grpc_embedding(
        model_input, None, media=media, pooling_task=task,
        pooling_adapter=adapter, pooling_max_values=max_values,
        pooling_tensor_output=use_tensors,
    )
    # The bundled backend can declare text_input as required even for pooling.
    # The actual prompt is carried by embedding_request.
    if "text_input" in names and all(tensor.name() != "text_input" for tensor in inputs):
        _append_bytes_input(inputs, "text_input", [b""])
    output_names = tensor_names if use_tensors else ["text_output"]
    outputs = [grpcclient.InferRequestedOutput(name) for name in (*output_names, "num_input_tokens")]
    try:
        payload = None
        tokens = 0
        size = 0
        async with aclosing(weighted_grpc_results(
            "pooling", model_name, inputs, outputs, work=estimate_engine_work(model_input, media=media),
        )) as results:
            async for item in results:
                if use_tensors:
                    value, value_size = await run_cpu(_read_pooling_tensors, item, task, typed_outputs, max_values)
                else:
                    text_output = _decode_numpy_first(item.as_numpy("text_output"))
                    if text_output is None:
                        continue
                    value = await run_cpu(json.loads, str(text_output))
                    value_size = await run_cpu(pooling_output_size, value, task)
                    if value_size > max_values:
                        raise HTTPException(413, "Pooling output exceeds the configured value limit")
                if value is None:
                    continue
                if payload is not None:
                    raise HTTPException(502, "Triton produced multiple outputs for one pooling item")
                payload = value
                size = value_size
                tokens = int(_decode_numpy_first(item.as_numpy("num_input_tokens")) or 0)
        if payload is None:
            raise HTTPException(502, "Triton returned no pooling output")
        return payload, tokens, size
    except (InferenceServerException, AioRpcError) as exc:
        raise _triton_grpc_error("pooling gRPC infer", exc) from exc
    except (ValueError, OverflowError) as exc:
        raise HTTPException(502, "Triton returned invalid pooling output") from exc


async def call_triton_hybrid_embeddings(
    model_name: str,
    model_input: str | list[int],
    dimensions: int | None,
    output_types: list[str],
    sparse_top_k: int | None,
) -> tuple[dict[str, Any], int]:
    inputs = await _prepare_grpc_embedding(
        model_input,
        dimensions,
        output_types=output_types,
        sparse_top_k=sparse_top_k,
    )
    outputs = [
        grpcclient.InferRequestedOutput("text_output"),
        grpcclient.InferRequestedOutput("num_input_tokens"),
        grpcclient.InferRequestedOutput("num_output_tokens"),
    ]
    try:
        result: dict[str, Any] | None = None
        prompt_tokens = 0
        async with aclosing(
            weighted_grpc_results(
                "hybrid_embeddings", model_name, inputs, outputs, work=estimate_engine_work(model_input),
            )
        ) as results:
            async for item in results:
                embedding_json = _decode_numpy_first(item.as_numpy("text_output"))
                if embedding_json is None:
                    continue
                parsed = json.loads(str(embedding_json))
                result = _validate_hybrid_embedding_payload(parsed, output_types)
                prompt_tokens_value = _decode_numpy_first(
                    item.as_numpy("num_input_tokens")
                )
                prompt_tokens = int(prompt_tokens_value or 0)
        if result is None:
            raise HTTPException(
                status_code=502,
                detail="Triton hybrid embeddings response does not contain text_output",
            )
        return result, prompt_tokens
    except HTTPException:
        raise
    except InferenceServerException as exc:
        raise _triton_grpc_error("hybrid embeddings gRPC infer", exc) from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Invalid hybrid embeddings payload from Triton: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Triton hybrid embeddings gRPC request failed: {exc}",
        ) from exc


def _validate_hybrid_embedding_payload(
    payload: Any,
    output_types: list[str],
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=502,
            detail=(
                "Unexpected hybrid embeddings payload type from Triton: "
                f"{type(payload).__name__}"
            ),
        )

    result: dict[str, Any] = {}
    if "dense" in output_types:
        dense = payload.get("dense")
        if not isinstance(dense, list):
            raise HTTPException(
                status_code=502,
                detail="Hybrid embeddings response is missing dense output",
            )
        try:
            normalized_dense = [float(value) for value in dense]
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail="Hybrid embeddings dense output contains non-numeric values",
            ) from exc
        if not all(math.isfinite(value) for value in normalized_dense):
            raise HTTPException(
                status_code=502,
                detail="Hybrid embeddings dense output contains non-finite values",
            )
        result["dense"] = normalized_dense

    if "sparse" in output_types:
        sparse = payload.get("sparse")
        if not isinstance(sparse, dict):
            raise HTTPException(
                status_code=502,
                detail="Hybrid embeddings response is missing sparse output",
            )
        indices = sparse.get("indices")
        values = sparse.get("values")
        if not isinstance(indices, list) or not isinstance(values, list):
            raise HTTPException(
                status_code=502,
                detail="Sparse embedding must contain indices and values arrays",
            )
        if len(indices) != len(values):
            raise HTTPException(
                status_code=502,
                detail="Sparse embedding indices and values lengths differ",
            )
        if not all(
            isinstance(index, int) and not isinstance(index, bool)
            for index in indices
        ):
            raise HTTPException(
                status_code=502,
                detail="Sparse embedding indices must be integers",
            )
        try:
            normalized_indices = list(indices)
            normalized_values = [float(value) for value in values]
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail="Sparse embedding contains invalid index or weight values",
            ) from exc
        if any(index < 0 for index in normalized_indices):
            raise HTTPException(
                status_code=502,
                detail="Sparse embedding indices must be non-negative",
            )
        if len(set(normalized_indices)) != len(normalized_indices):
            raise HTTPException(
                status_code=502,
                detail="Sparse embedding indices must be unique",
            )
        if not all(math.isfinite(value) for value in normalized_values):
            raise HTTPException(
                status_code=502,
                detail="Sparse embedding weights must be finite",
            )
        if any(value < 0 for value in normalized_values):
            raise HTTPException(
                status_code=502,
                detail="Sparse embedding weights must be non-negative",
            )
        result["sparse"] = {
            "indices": normalized_indices,
            "values": normalized_values,
        }

    return result


async def stream_triton_text_deltas(
    model_name, prompt, sampling_parameters, *, media=None, images=None, stream_framing: StreamFraming = "delta",
    includes_prompt: bool = False,
):
    """Consume Triton wire deltas after GenerateRequest.create_response slicing.

    The engine's cumulative RequestOutput.text is a different boundary. Input
    echo is already disabled by _build_grpc_generate_inputs, so each tensor is
    forwarded exactly once, including identical or shared-prefix deltas.
    """
    inputs = await _prepare_grpc_generation(prompt, sampling_parameters, images or [], stream=True, media=media)
    outputs, metadata_expected = await _generation_outputs(model_name, inputs)
    metadata_state = _GenerationCallMetadata(visual=_has_visual_input(images, media))
    deadlines = _generation_deadlines("generate-stream", model_name, "grpc", progress=True)
    decoder = StreamOutputDecoder(stream_framing, echo_prompt=prompt if includes_prompt else "")
    try:
        async with _generation_results(metadata_state, weighted_grpc_results(
            "generate-stream", model_name, inputs, outputs, streaming=True, deadlines=deadlines,
            work=_estimated_generation_work(prompt, sampling_parameters, images or (), media),
        )) as results:
            async for item in results:
                packet = "".join(_decode_numpy_strings(item.as_numpy("text_output")))
                delta = decoder.feed(packet)
                _check_generation_delta(metadata_state.metadata, bool(delta))
                packet_metadata = _read_grpc_generation_metadata(item, metadata_state, metadata_expected)
                deadlines.observe(bool(delta), packet_metadata)
                if delta or metadata_expected:
                    metadata = metadata_state.metadata or (GenerationMetadata() if metadata_expected else None)
                    yield GenerationOutput(delta, metadata)
        decoder.finish()
        _check_generation_metadata(metadata_state, metadata_expected)
    except HTTPException:
        raise
    except (InferenceServerException, AioRpcError) as exc:
        raise _triton_grpc_error("DeepSeek generation gRPC infer", exc) from exc
    except Exception as exc:
        raise HTTPException(502, f"DeepSeek generation gRPC request failed: {exc}") from exc


def _http_generation_parameters(sampling_parameters):
    stops = sampling_parameters.get("stop")
    if not isinstance(stops, list):
        return sampling_parameters
    # Triton HTTP Generate accepts scalar parameters only. Sending only one
    # of several stops could cut off an earlier overlapping alternative, so
    # apply the complete list in the gateway instead.
    parameters = dict(sampling_parameters)
    if len(stops) == 1:
        parameters["stop"] = stops[0]
    else:
        parameters.pop("stop")
    return parameters


async def _close_http_generation_response(response):
    try:
        await response.aclose()
    except httpx.TransportError as exc:
        # Keep the generation error when a broken connection fails to close.
        log_event(logger, "triton.generation.connection_close_failed",
                  "Unable to close the upstream generation connection",
                  level=logging.WARNING, error_type=type(exc).__name__)


@asynccontextmanager
async def _timed_http_generation_stream(url, payload, deadlines):
    client = get_http_client()
    async with (
        triton_engine_call(
            deadlines.operation, deadlines.model, "http", deadlines,
            work=_estimated_generation_work(payload["text_input"], payload["parameters"]),
        ) as lease,
        AsyncExitStack() as stack,
    ):
        close_task = None

        async def close_transport(response):
            try:
                await _close_http_generation_response(response)
            finally:
                await lease.release()

        def close_once(response):
            nonlocal close_task
            if close_task is None:
                close_task = asyncio.create_task(close_transport(response))
            return close_task

        async def drain_close(response):
            task = close_once(response)
            interrupted = False
            with anyio.CancelScope(shield=True):
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        interrupted = True
                task.result()
            if interrupted:
                raise asyncio.CancelledError()

        async def open_stream():
            response = await stack.enter_async_context(
                client.stream("POST", url, json=payload, headers=_request_headers()),
            )
            stack.push_async_callback(drain_close, response)
            return response

        response = await deadlines.wait(open_stream)
        # A paused downstream reader must not keep the upstream connection
        # open beyond the absolute limit.
        def close_at_deadline():
            deadlines.expire_total()
            close_once(response)

        timer = deadlines.loop.call_at(deadlines.total_at, close_at_deadline)
        try:
            async with aclosing(_timed_http_generation_events(response, deadlines)) as events:
                yield response, events
        finally:
            timer.cancel()


async def _timed_http_generation_events(response, deadlines):
    async with aclosing(iter_sse_json_events(response)) as events:
        while True:
            try:
                event = await deadlines.wait(anext, events)
            except StopAsyncIteration:
                return
            with deadlines.delivering():
                yield event


async def stream_triton_http_text_deltas(
    model_name, prompt, sampling_parameters, *, stream_framing: StreamFraming = "delta",
    includes_prompt: bool = False,
):
    """Forward HTTP wire deltas and retain terminal engine metadata.

    GenerateRequest.create_response slices cumulative engine output before the
    transport boundary. Equal or shared-prefix packets are still new text.
    """
    url = f"{TRITON_BASE_URL}/v2/models/{quote(model_name, safe='')}/generate_stream"
    payload = {"text_input": prompt, "parameters": {**_http_generation_parameters(sampling_parameters), "stream": True}}
    metadata_expected = await _supports_generation_metadata(model_name, "http")
    if metadata_expected:
        payload["return_generation_metadata"] = True
    state = _GenerationCallMetadata()
    deadlines = _generation_deadlines("generate-stream", model_name, "http", progress=True)
    decoder = StreamOutputDecoder(stream_framing, echo_prompt=prompt if includes_prompt else "")
    with state:
        async with _timed_http_generation_stream(url, payload, deadlines) as (response, events):
            if response.status_code != 200:
                error_text = (await deadlines.wait(response.aread)).decode("utf-8", errors="replace")
                if context_error := backend_context_length_error(error_text):
                    raise context_error
                raise HTTPException(502, "Triton generation stream failed")
            async for event in events:
                if not isinstance(event, dict):
                    raise GenerationMetadataError("Invalid generation stream event from Triton")
                if "error" in event:
                    if context_error := backend_context_length_error(str(event["error"])):
                        raise context_error
                    raise HTTPException(502, "Triton generation stream failed")
                delta = decoder.feed(extract_text_output(event))
                _check_generation_delta(state.metadata, bool(delta))
                packet_metadata = _read_http_generation_metadata(event, state) if metadata_expected else None
                deadlines.observe(bool(delta), packet_metadata)
                metadata = state.metadata or (GenerationMetadata() if metadata_expected else None)
                if delta or metadata_expected:
                    yield GenerationOutput(delta, metadata)
        decoder.finish()
        _check_generation_metadata(state, metadata_expected)


async def call_triton_multimodal(
    model_name: str,
    prompt: str,
    sampling_parameters: dict[str, Any],
    images: list[str],
    media: MediaPayloads | None = None,
) -> str:
    inputs = await _prepare_grpc_generation(
        prompt,
        sampling_parameters,
        images,
        stream=False,
        media=media,
    )
    outputs, metadata_expected = await _generation_outputs(model_name, inputs)
    metadata_state = _GenerationCallMetadata(visual=_has_visual_input(images, media))
    deadlines = _generation_deadlines("generate", model_name, "grpc")
    last_text = ""

    try:
        async with _generation_results(metadata_state, weighted_grpc_results(
            "generate",
            model_name,
            inputs,
            outputs,
            deadlines=deadlines,
            work=_estimated_generation_work(prompt, sampling_parameters, images, media),
        )) as results:
            async for item in results:
                _read_grpc_generation_metadata(item, metadata_state, metadata_expected)
                text_chunks = _decode_numpy_strings(item.as_numpy("text_output"))
                if text_chunks:
                    last_text = "".join(text_chunks)
        _check_generation_metadata(metadata_state, metadata_expected)
        return GenerationOutput(last_text, metadata_state.metadata)
    except HTTPException:
        raise
    except (InferenceServerException, AioRpcError) as exc:
        raise _triton_grpc_error("generation gRPC infer", exc) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Triton multimodal gRPC request failed: {exc}",
        ) from exc


async def call_triton_native_multimodal(
    model_name: str,
    prompt: str,
    sampling_parameters: dict[str, Any],
    media: MediaPayloads,
) -> str:
    return await call_triton_multimodal(
        model_name,
        prompt,
        sampling_parameters,
        [],
        media,
    )


async def stream_triton_multimodal_to_openai(
    request: ChatCompletionRequest,
    tokenizer,
    prompt: str,
    sampling_parameters: dict[str, Any],
    images: list[str],
    media: MediaPayloads | None = None,
    reasoning_settings: ReasoningSettings | None = None,
    *,
    stream_framing: StreamFraming = "delta",
    includes_prompt: bool = False,
) -> AsyncIterator[str]:
    response_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    structured = _structured_output_requested(request)
    sanitizer = None if structured else StreamingSanitizer(protocol_only=True)
    stops = await run_cpu(CallerStopFilter, request.stop) if request.stop else CallerStopFilter(None)
    emitted_text = ""
    emitted_reasoning = ""
    raw_generated_text = ""
    role_sent = False
    stop_requested = False
    caller_stopped = False
    inputs = await _prepare_grpc_generation(
        prompt,
        sampling_parameters,
        images,
        stream=True,
        media=media,
    )
    outputs, metadata_expected = await _generation_outputs(request.model, inputs)
    metadata_state = _GenerationCallMetadata(visual=_has_visual_input(images, media))
    settings = reasoning_settings or DISABLED_REASONING_SETTINGS
    reasoning_stream = _StreamingReasoning(settings, structured=structured)
    decoder = StreamOutputDecoder(stream_framing, echo_prompt=prompt if includes_prompt else "")

    yield sse_event(
        build_openai_chunk(
            response_id,
            created,
            request.model,
            {"role": "assistant"},
        )
    )
    role_sent = True

    deadlines = _generation_deadlines("generate-stream", request.model, "grpc", progress=True)
    try:
        async with _generation_results(metadata_state,
            weighted_grpc_results(
                "generate-stream",
                request.model,
                inputs,
                outputs,
                streaming=True,
                deadlines=deadlines,
                work=_estimated_generation_work(prompt, sampling_parameters, images, media),
            )
        ) as results:
            async for item in results:
                text_chunks = [decoder.feed(chunk) for chunk in _decode_numpy_strings(item.as_numpy("text_output"))]
                has_text = any(text_chunks)
                _check_generation_delta(metadata_state.metadata, has_text)
                packet_metadata = _read_grpc_generation_metadata(item, metadata_state, metadata_expected)
                deadlines.observe(has_text, packet_metadata)
                if caller_stopped:
                    continue
                for text_chunk in text_chunks:
                    raw_generated_text += text_chunk

                    reasoning_result = reasoning_stream.parse(raw_generated_text)
                    safe_text, should_stop, caller_stopped = _visible_stream_snapshot(reasoning_result.content, stops, sanitizer)

                    if safe_text.startswith(emitted_text):
                        delta_text = safe_text[len(emitted_text) :]
                    else:
                        delta_text = safe_text

                    reasoning_delta, emitted_reasoning = _reasoning_delta(
                        reasoning_result,
                        settings,
                        emitted_reasoning,
                        final=False,
                    )

                    if not role_sent:
                        yield sse_event(
                            build_openai_chunk(
                                response_id,
                                created,
                                request.model,
                                {"role": "assistant"},
                            )
                        )
                        role_sent = True

                    if reasoning_delta:
                        yield sse_event(
                            build_openai_chunk(
                                response_id,
                                created,
                                request.model,
                                {settings.response_field: reasoning_delta},
                            )
                        )

                    if delta_text:
                        yield sse_event(
                            build_openai_chunk(
                                response_id,
                                created,
                                request.model,
                                {"content": delta_text},
                            )
                        )
                        emitted_text = safe_text

                    if should_stop:
                        stop_requested = True
                        break
                if stop_requested and not (caller_stopped and metadata_state.metadata and metadata_state.metadata.finished):
                    break
    except HTTPException:
        raise
    except (InferenceServerException, AioRpcError) as exc:
        raise _triton_grpc_error("generation gRPC stream", exc) from exc
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Triton multimodal gRPC stream failed: {exc}",
        ) from exc

    decoder.finish()
    _check_generation_metadata(metadata_state, metadata_expected, stopped_locally=stop_requested)
    raw_generated_text = GenerationOutput(raw_generated_text, metadata_state.metadata)
    log_completion(request.model, raw_generated_text, metadata_state.metadata)
    reasoning_result = reasoning_stream.parse(raw_generated_text, final=True)
    final_text, _, caller_stopped = _visible_stream_snapshot(reasoning_result.content, stops, sanitizer, final=True)
    reasoning_delta, emitted_reasoning = _reasoning_delta(
        reasoning_result,
        settings,
        emitted_reasoning,
        final=True,
    )
    if reasoning_delta:
        yield sse_event(
            build_openai_chunk(
                response_id,
                created,
                request.model,
                {settings.response_field: reasoning_delta},
            )
        )
    if final_text.startswith(emitted_text):
        delta_text = final_text[len(emitted_text) :]
    else:
        delta_text = ""

    if delta_text:
        yield sse_event(
            build_openai_chunk(
                response_id,
                created,
                request.model,
                {"content": delta_text},
            )
        )
        emitted_text = final_text

    usage = await run_cpu(build_usage,
        tokenizer,
        prompt,
        raw_generated_text,
        reasoning_text=reasoning_result.reasoning,
    )
    reasoning_tokens, content_tokens = await run_cpu(observe_reasoning_result,
        request.model,
        tokenizer,
        settings,
        reasoning_result,
    )
    log_event(
        logger,
        "chat.reasoning_processed",
        "Reasoning policy applied to chat response",
        model=request.model,
        reasoning_mode=settings.mode,
        reasoning_parser=settings.parser,
        reasoning_detected=reasoning_result.detected,
        reasoning_incomplete=reasoning_result.incomplete,
        reasoning_tokens=reasoning_tokens,
        content_tokens=content_tokens,
    )
    finish_reason = resolve_caller_stop_finish(
        metadata_state.metadata,
        token_limit_reached=completion_reached_token_limit(usage, sampling_parameters),
        stopped_locally=stop_requested,
        caller_stopped=caller_stopped,
    )
    await validate_structured_output(
        request, final_text, finish_reason, metadata=metadata_state.metadata, caller_stopped=caller_stopped,
    )
    yield sse_event(
        build_openai_chunk(
            response_id,
            created,
            request.model,
            {},
            finish_reason=finish_reason,
            usage=usage,
        )
    )
    yield "data: [DONE]\n\n"


async def stream_triton_native_multimodal_to_openai(
    request: ChatCompletionRequest,
    tokenizer,
    prompt: str,
    sampling_parameters: dict[str, Any],
    media: MediaPayloads,
    reasoning_settings: ReasoningSettings | None = None,
    *,
    stream_framing: StreamFraming = "delta",
    includes_prompt: bool = False,
) -> AsyncIterator[str]:
    async with aclosing(stream_triton_multimodal_to_openai(
        request,
        tokenizer,
        prompt,
        sampling_parameters,
        [],
        media,
        reasoning_settings,
        stream_framing=stream_framing,
        **({"includes_prompt": True} if includes_prompt else {}),
    )) as events:
        async for event in events:
            yield event


async def call_triton_rerank(
    model_name: str,
    query: str,
    documents: list[str],
    max_length: int | None,
    batch_size: int | None,
    normalize: bool,
) -> list[float]:
    infer_url = f"{TRITON_BASE_URL}/v2/models/{quote(model_name, safe='')}/infer"
    rerank_request: dict[str, Any] = {
        "query": query,
        "documents": documents,
        "normalize": normalize,
    }
    if max_length is not None:
        rerank_request["max_length"] = max_length
    if batch_size is not None:
        rerank_request["batch_size"] = batch_size

    payload = _with_request_id({
        "inputs": [
            {
                "name": "rerank_request",
                "shape": [1],
                "datatype": "BYTES",
                "data": [json.dumps(rerank_request, ensure_ascii=False)],
            }
        ],
        "outputs": [
            {"name": "text_output"},
        ],
    })

    work = EngineWork(estimate_input_tokens(query) * len(documents) + sum(map(estimate_input_tokens, documents)))
    async with triton_engine_call("rerank", model_name, "http", work=work):
        response = await get_http_client().post(
            infer_url,
            json=payload,
            headers=_request_headers(),
        )
        if response.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=(
                    "Triton rerank infer failed with status "
                    f"{response.status_code}: {response.text}"
                ),
            )

    scores_json = extract_text_output(response.json())
    try:
        scores = json.loads(scores_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Invalid rerank payload from Triton: {scores_json}",
        ) from exc

    if not isinstance(scores, list):
        raise HTTPException(
            status_code=502,
            detail=f"Unexpected rerank payload type from Triton: {type(scores).__name__}",
        )

    return [float(score) for score in scores]


def build_openai_chunk(
    response_id: str,
    created: int,
    model_name: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    if any(
        value not in (None, "", [], {})
        for key, value in delta.items()
        if key != "role"
    ):
        mark_first_generation_output()
    payload: dict[str, Any] = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def sse_event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _sse_wire_lines(response: httpx.Response) -> AsyncIterator[bytes]:
    pending = bytearray()
    previous_cr = False
    async for chunk in response.aiter_bytes():
        if not chunk:
            continue
        if previous_cr:
            chunk = chunk.removeprefix(b"\n")
        previous_cr = chunk.endswith(b"\r")
        # bytes.splitlines recognizes CR/LF only. Text splitlines would also
        # treat characters such as U+2028 inside a JSON string as delimiters.
        for segment in chunk.splitlines(keepends=True):
            if segment.endswith((b"\r", b"\n")):
                pending.extend(segment.rstrip(b"\r\n"))
                yield bytes(pending)
                pending.clear()
            else:
                pending.extend(segment)
    if pending:
        yield bytes(pending)


async def iter_sse_json_events(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    data_lines: list[bytes] = []
    first_line = True

    def decode():
        try:
            return json.loads(b"\n".join(data_lines).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(502, "Invalid SSE payload from Triton") from exc

    async for line in _sse_wire_lines(response):
        if first_line:
            line = line.removeprefix(b"\xef\xbb\xbf")
            first_line = False
        if line.startswith(b"data:"):
            data_lines.append(line[5:].removeprefix(b" "))
        elif not line and data_lines:
            if data_lines == [b"[DONE]"]:
                return
            yield decode()
            data_lines.clear()

    if data_lines and data_lines != [b"[DONE]"]:
        yield decode()


async def stream_triton_to_openai(
    request: ChatCompletionRequest,
    tokenizer,
    prompt: str,
    sampling_parameters: dict[str, Any],
    reasoning_settings: ReasoningSettings | None = None,
    *,
    stream_framing: StreamFraming = "delta",
    includes_prompt: bool = False,
) -> AsyncIterator[str]:
    response_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    structured = _structured_output_requested(request)
    sanitizer = None if structured else StreamingSanitizer(protocol_only=True)
    stops = await run_cpu(CallerStopFilter, request.stop) if request.stop else CallerStopFilter(None)
    emitted_text = ""
    emitted_reasoning = ""
    raw_generated_text = ""
    stop_requested = False
    caller_stopped = False
    generate_stream_url = f"{TRITON_BASE_URL}/v2/models/{quote(request.model, safe='')}/generate_stream"
    payload = {
        "text_input": prompt,
        "parameters": {
            **_http_generation_parameters(sampling_parameters),
            "stream": True,
        },
    }
    settings = reasoning_settings or DISABLED_REASONING_SETTINGS
    reasoning_stream = _StreamingReasoning(settings, structured=structured)

    metadata_expected = await _supports_generation_metadata(request.model, "http")
    # Preserve the original HTTP wire convention for undeclared backends.
    wire_framing = "delta" if stream_framing == "legacy" and metadata_expected else stream_framing
    decoder = StreamOutputDecoder(wire_framing, echo_prompt=prompt if includes_prompt else "")
    metadata_state = _GenerationCallMetadata()
    if metadata_expected:
        payload["return_generation_metadata"] = True

    yield sse_event(
        build_openai_chunk(response_id, created, request.model, {"role": "assistant"})
    )
    deadlines = _generation_deadlines("generate-stream", request.model, "http", progress=True)
    with metadata_state:
        async with _timed_http_generation_stream(generate_stream_url, payload, deadlines) as (response, events):
            if response.status_code != 200:
                error_text = await deadlines.wait(response.aread)
                if context_error := backend_context_length_error(error_text.decode("utf-8", errors="replace")):
                    raise context_error
                raise HTTPException(
                    status_code=502,
                    detail=(
                        "Triton generate_stream failed with status "
                        f"{response.status_code}: {error_text.decode('utf-8', errors='replace')}"
                    ),
                )

            async for event in events:
                if not isinstance(event, dict):
                    raise GenerationMetadataError("Invalid generation stream event from Triton")
                if "error" in event:
                    if context_error := backend_context_length_error(str(event["error"])):
                        raise context_error
                    raise HTTPException(
                        status_code=502,
                        detail=f"Triton generate_stream returned error: {event['error']}",
                    )

                event_text = decoder.feed(extract_text_output(event))
                has_text = bool(event_text)
                _check_generation_delta(metadata_state.metadata, has_text)
                packet_metadata = _read_http_generation_metadata(event, metadata_state) if metadata_expected else None
                deadlines.observe(has_text, packet_metadata)
                if caller_stopped:
                    continue
                raw_generated_text += event_text

                reasoning_result = reasoning_stream.parse(raw_generated_text)
                safe_text, should_stop, caller_stopped = _visible_stream_snapshot(reasoning_result.content, stops, sanitizer)

                if safe_text.startswith(emitted_text):
                    delta_text = safe_text[len(emitted_text) :]
                else:
                    delta_text = safe_text

                reasoning_delta, emitted_reasoning = _reasoning_delta(
                    reasoning_result,
                    settings,
                    emitted_reasoning,
                    final=False,
                )

                if reasoning_delta:
                    yield sse_event(
                        build_openai_chunk(
                            response_id,
                            created,
                            request.model,
                            {settings.response_field: reasoning_delta},
                        )
                    )

                if delta_text:
                    yield sse_event(
                        build_openai_chunk(
                            response_id,
                            created,
                            request.model,
                            {"content": delta_text},
                        )
                    )
                    emitted_text = safe_text

                if should_stop:
                    stop_requested = True
                    # Only cancel work still in flight. A final packet must
                    # be followed by a clean transport close.
                    if not (caller_stopped and metadata_state.metadata and metadata_state.metadata.finished):
                        break

    decoder.finish()
    _check_generation_metadata(metadata_state, metadata_expected, stopped_locally=stop_requested)
    raw_generated_text = GenerationOutput(raw_generated_text, metadata_state.metadata)
    log_completion(request.model, raw_generated_text, metadata_state.metadata)
    reasoning_result = reasoning_stream.parse(raw_generated_text, final=True)
    final_text, _, caller_stopped = _visible_stream_snapshot(reasoning_result.content, stops, sanitizer, final=True)
    reasoning_delta, emitted_reasoning = _reasoning_delta(
        reasoning_result,
        settings,
        emitted_reasoning,
        final=True,
    )
    if reasoning_delta:
        yield sse_event(
            build_openai_chunk(
                response_id,
                created,
                request.model,
                {settings.response_field: reasoning_delta},
            )
        )
    if final_text.startswith(emitted_text):
        delta_text = final_text[len(emitted_text) :]
    else:
        delta_text = ""

    if delta_text:
        yield sse_event(
            build_openai_chunk(
                response_id,
                created,
                request.model,
                {"content": delta_text},
            )
        )
        emitted_text = final_text

    usage = await run_cpu(build_usage,
        tokenizer,
        prompt,
        raw_generated_text,
        reasoning_text=reasoning_result.reasoning,
    )
    reasoning_tokens, content_tokens = await run_cpu(observe_reasoning_result,
        request.model,
        tokenizer,
        settings,
        reasoning_result,
    )
    log_event(
        logger,
        "chat.reasoning_processed",
        "Reasoning policy applied to chat response",
        model=request.model,
        reasoning_mode=settings.mode,
        reasoning_parser=settings.parser,
        reasoning_detected=reasoning_result.detected,
        reasoning_incomplete=reasoning_result.incomplete,
        reasoning_tokens=reasoning_tokens,
        content_tokens=content_tokens,
    )
    finish_reason = resolve_caller_stop_finish(
        metadata_state.metadata,
        token_limit_reached=completion_reached_token_limit(usage, sampling_parameters),
        stopped_locally=stop_requested,
        caller_stopped=caller_stopped,
    )
    await validate_structured_output(
        request, final_text, finish_reason, metadata=metadata_state.metadata, caller_stopped=caller_stopped,
    )
    yield sse_event(
        build_openai_chunk(
            response_id,
            created,
            request.model,
            {},
            finish_reason=finish_reason,
            usage=usage,
        )
    )
    yield "data: [DONE]\n\n"


async def call_triton(model_name: str, prompt: str, sampling_parameters: dict[str, Any]) -> str:
    generate_url = f"{TRITON_BASE_URL}/v2/models/{quote(model_name, safe='')}/generate"
    payload = {
        "text_input": prompt,
        "parameters": {
            **_http_generation_parameters(sampling_parameters),
            "stream": False,
        },
    }

    metadata_expected = await _supports_generation_metadata(model_name, "http")
    metadata_state = _GenerationCallMetadata()
    if metadata_expected:
        payload["return_generation_metadata"] = True

    deadlines = _generation_deadlines("generate", model_name, "http")
    with metadata_state:
        async with triton_engine_call(
            "generate", model_name, "http", deadlines, work=_estimated_generation_work(prompt, sampling_parameters),
        ):
            response = await deadlines.wait(
                get_http_client().post,
                generate_url,
                json=payload,
                headers=_request_headers(),
            )
            if response.status_code != 200:
                if context_error := backend_context_length_error(response.text):
                    raise context_error
                raise HTTPException(
                    status_code=502,
                    detail=(
                        f"Triton infer failed with status {response.status_code}: "
                        f"{response.text}"
                    ),
                )

            data = _http_generation_payload(response)
            if metadata_expected:
                _read_http_generation_metadata(data, metadata_state)
            _check_generation_metadata(metadata_state, metadata_expected)
    return GenerationOutput(extract_text_output(data), metadata_state.metadata)


async def call_triton_python_chat(
    model_name: str,
    prompt: str,
    conversation: list[dict[str, Any]],
    sampling_parameters: dict[str, Any],
) -> str:
    infer_url = f"{TRITON_BASE_URL}/v2/models/{quote(model_name, safe='')}/infer"
    chat_request = {
        "prompt": prompt,
        "messages": conversation,
        "sampling_parameters": sampling_parameters,
    }
    try:
        serialized_request = json.dumps(chat_request, ensure_ascii=False)
    except TypeError:
        if not contains_decimal(chat_request):
            raise
        serialized_request = await run_cpu(exact_json_dumps, chat_request)
    payload = _with_request_id({
        "inputs": [
            {
                "name": "chat_request",
                "shape": [1],
                "datatype": "BYTES",
                "data": [serialized_request],
            }
        ],
        "outputs": [
            {"name": "text_output"},
        ],
    })

    metadata_expected = await _supports_generation_metadata(model_name, "http")
    metadata_state = _GenerationCallMetadata()
    if metadata_expected:
        payload["inputs"].append({"name": "return_generation_metadata", "shape": [1], "datatype": "BOOL", "data": [True]})
        payload["outputs"].append({"name": "generation_metadata"})

    deadlines = _generation_deadlines("python-chat", model_name, "http")
    with metadata_state:
        async with triton_engine_call(
            "python-chat", model_name, "http", deadlines, work=_estimated_generation_work(prompt, sampling_parameters),
        ):
            response = await deadlines.wait(
                get_http_client().post,
                infer_url,
                json=payload,
                headers=_request_headers(),
            )
            if response.status_code != 200:
                detail = (
                    "Triton python chat infer failed with status "
                    f"{response.status_code}: {response.text}"
                )
                if context_error := backend_context_length_error(detail):
                    raise context_error
                raise HTTPException(
                    status_code=413 if _is_context_length_error(detail) else 502,
                    detail=detail,
                )

            data = _http_generation_payload(response)
            if metadata_expected:
                _read_http_generation_metadata(data, metadata_state)
            _check_generation_metadata(metadata_state, metadata_expected)
    return GenerationOutput(extract_text_output(data), metadata_state.metadata)


async def stream_python_chat_to_openai(
    request: ChatCompletionRequest,
    tokenizer,
    prompt: str,
    conversation: list[dict[str, Any]],
    sampling_parameters: dict[str, Any],
    tools: list[dict[str, Any]] | None = None,
    tool_parser: str | None = None,
    reasoning_settings: ReasoningSettings | None = None,
    *,
    includes_prompt: bool = False,
) -> AsyncIterator[str]:
    response_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    generated_text = await call_triton_python_chat(
        request.model, prompt, conversation, sampling_parameters,
    )

    generated_text, reasoning_result, usage, caller_stopped = await run_cpu(_process_completed_generation,
        request,
        tokenizer,
        prompt,
        generated_text,
        reasoning_settings,
        has_tools=bool(tools),
        includes_prompt=includes_prompt,
    )
    tool_calls, remaining_text = (
        await run_cpu(extract_tool_calls, generated_text, tools, tool_parser, sanitize_prose=True)
        if tools and not _structured_output_requested(request)
        else ([], generated_text)
    )

    yield sse_event(
        build_openai_chunk(
            response_id,
            created,
            request.model,
            {"role": "assistant"},
        )
    )

    engine_metadata = metadata_of(generated_text)
    finish_reason = resolve_caller_stop_finish(
        engine_metadata,
        token_limit_reached=completion_reached_token_limit(usage, sampling_parameters),
        tool_calls=bool(tool_calls),
        caller_stopped=caller_stopped,
    )
    await validate_structured_output(
        request, remaining_text, finish_reason, metadata=engine_metadata, caller_stopped=caller_stopped,
    )
    settings = reasoning_settings or DISABLED_REASONING_SETTINGS
    if settings.expose_reasoning and reasoning_result.reasoning:
        yield sse_event(
            build_openai_chunk(
                response_id,
                created,
                request.model,
                reasoning_message_fields(reasoning_result, settings),
            )
        )
    # Match JSON output order so Responses output can be replayed verbatim
    # before the client appends function_call_output items.
    if remaining_text:
        yield sse_event(
            build_openai_chunk(
                response_id,
                created,
                request.model,
                {"content": remaining_text},
            )
        )
    if tool_calls:
        if finish_reason != "length":
            finish_reason = "tool_calls"
        for index, tool_call in enumerate(tool_calls):
            yield sse_event(
                build_openai_chunk(
                    response_id,
                    created,
                    request.model,
                    {
                        "tool_calls": [
                            {
                                "index": index,
                                **tool_call,
                            }
                        ]
                    },
                )
            )

    log_chat_response_debug(
        request,
        generated_text,
        remaining_text,
        tool_calls,
        finish_reason,
    )

    yield sse_event(
        build_openai_chunk(
            response_id,
            created,
            request.model,
            {},
            finish_reason=finish_reason,
            usage=usage,
        )
    )
    yield "data: [DONE]\n\n"


def split_tool_reasoning(
    text: str, settings: ReasoningSettings, *, final: bool = False,
) -> ReasoningResult:
    if settings.parser == "none":
        return ReasoningResult("", text, False)

    tool_starts = [index for marker in _TOOL_START_MARKERS
                   if (index := text.find(marker)) >= 0]
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        tool_starts.append(len(text) - len(stripped))
    tool_start = min(tool_starts, default=len(text))
    openings = [(index, tag) for tag in THINK_OPEN_TAGS
                if 0 <= (index := text.find(tag)) < tool_start]
    opening, tag = min(openings, default=(-1, ""))
    active = opening >= 0 or (settings.enable_thinking and settings.prefills_thinking)
    reasoning_start = opening + len(tag) if opening >= 0 else 0
    closings = [(index, tag) for tag in THINK_CLOSE_TAGS
                if (index := text.find(tag, reasoning_start)) >= 0]
    closing, closing_tag = min(closings, default=(-1, ""))
    if active:
        # A tool or JSON example inside an explicitly opened/prefilled reasoning
        # section stays there until the actual closing boundary arrives.
        if closing < 0:
            prefix = text[:opening] if opening >= 0 else ""
            return ReasoningResult(text[reasoning_start:].strip(), prefix, True, incomplete=True)
        end = closing + len(closing_tag)
        prefix = split_reasoning_output(text[:end], settings)
        return ReasoningResult(prefix.reasoning, prefix.content + text[end:].lstrip(), True)
    if 0 <= closing < tool_start:
        end = closing + len(closing_tag)
        prefix = split_reasoning_output(text[:end], settings)
        return ReasoningResult(prefix.reasoning, prefix.content + text[end:].lstrip(), prefix.detected)
    if tool_starts:
        # Tool strings can contain literal reasoning/role tags. Protect the
        # payload while retaining the existing implicit reasoning-to-tool path.
        prefix = split_reasoning_output(text[:tool_start] + "<tool_call>", settings)
        return ReasoningResult(prefix.reasoning,
            prefix.content.removesuffix("<tool_call>") + text[tool_start:], prefix.detected)

    result = split_reasoning_output(text, settings)
    if final:
        return result
    return ReasoningResult(result.reasoning, _without_partial_think_tag(result.content),
                           result.detected, result.incomplete)


async def _stream_tool_aware_output(
    request, tokenizer, prompt, sampling_parameters, tools, tool_parser,
    reasoning_settings, source,
):
    from .tool_stream import StreamingToolParser

    response_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    settings = reasoning_settings or DISABLED_REASONING_SETTINGS
    structured = _structured_output_requested(request)
    reasoning_stream = _StreamingReasoning(settings, structured=structured, tools=True)
    parser = None if structured else StreamingToolParser(tools, tool_parser)
    stops = await run_cpu(CallerStopFilter, request.stop) if request.stop else CallerStopFilter(None)
    sanitizer = StreamingSanitizer(protocol_only=True)
    raw_text = ""
    parsed_text = ""
    visible_text = ""
    emitted_text = ""
    emitted_reasoning = ""
    engine_metadata = None
    stop_requested = False
    caller_stopped = False
    emitted_tools = False
    flushed_length = -1

    def content_deltas(deltas, *, final=False):
        nonlocal visible_text, emitted_text, stop_requested, emitted_tools, flushed_length
        for delta in [*deltas, *([{}] if final else [])]:
            if "content" in delta:
                visible_text += delta["content"]
            # Flush preceding prose before announcing the first function call.
            # Sanitization applies to prose only, never JSON or XML arguments.
            flush = final or "tool_calls" in delta
            if not flush or flushed_length != len(visible_text):
                if structured:
                    current, stopped = visible_text, False
                else:
                    current, stopped = (trim_completion_at_marker(visible_text) if flush
                                        else sanitizer.sanitize(visible_text))
                if flush:
                    flushed_length = len(visible_text)
                stop_requested = stop_requested or stopped
                if not structured and not flush and not stopped:
                    current = current[:-STREAM_HOLDBACK_CHARS] if len(current) > STREAM_HOLDBACK_CHARS else ""
                if not current.startswith(emitted_text):
                    raise GenerationMetadataError("Tool stream revised previously emitted text")
                if text := current[len(emitted_text):]:
                    emitted_text = current
                    yield {"content": text}
            if "tool_calls" in delta and not stop_requested:
                emitted_tools = True
                yield delta

    def frame(delta, **kwargs):
        return sse_event(build_openai_chunk(response_id, created, request.model, delta, **kwargs))

    yield frame({"role": "assistant"})
    async with aclosing(source) as upstream:
        async for output in upstream:
            engine_metadata = metadata_of(output) or engine_metadata
            if caller_stopped:
                if output:
                    raise GenerationMetadataError("Triton continued text after terminal metadata")
                continue
            raw_text += output
            result = reasoning_stream.parse(raw_text)
            reasoning_delta, emitted_reasoning = _reasoning_delta(
                result, settings, emitted_reasoning, final=False,
            )
            if reasoning_delta:
                yield frame({settings.response_field: reasoning_delta})
            if not result.content.startswith(parsed_text):
                raise GenerationMetadataError("Tool stream revised previously parsed content")
            text = result.content[len(parsed_text):]
            parsed_text = result.content
            text, caller_stopped = stops.feed(text)
            try:
                deltas = parser.feed(text) if parser is not None else [{"content": text}]
            except ValueError as error:
                raise HTTPException(502, "Invalid streamed tool output") from error
            for delta in content_deltas(deltas):
                yield frame(delta)
            if (stop_requested or caller_stopped) and not (
                caller_stopped and engine_metadata and engine_metadata.finished
            ):
                break

    generated_text = GenerationOutput(raw_text, engine_metadata)
    log_completion(request.model, generated_text, engine_metadata)
    result = reasoning_stream.parse(raw_text, final=True)
    reasoning_delta, emitted_reasoning = _reasoning_delta(
        result, settings, emitted_reasoning, final=True,
    )
    if reasoning_delta:
        yield frame({settings.response_field: reasoning_delta})
    text, caller_stopped = stops.feed(result.content[len(parsed_text):], final=True)
    usage = await run_cpu(build_usage, tokenizer, prompt, generated_text, reasoning_text=result.reasoning)
    finish_reason = resolve_caller_stop_finish(
        engine_metadata,
        token_limit_reached=completion_reached_token_limit(usage, sampling_parameters),
        stopped_locally=stop_requested,
        caller_stopped=caller_stopped,
    )
    if caller_stopped and parser is not None and parser.has_incomplete_call:
        finish_reason = "length"
    try:
        if stop_requested:
            deltas = []
        elif parser is not None:
            deltas = parser.feed(text, final=True, allow_incomplete=finish_reason == "length")
        else:
            deltas = [{"content": text}]
    except ValueError as error:
        raise HTTPException(502, "Invalid streamed tool output") from error
    for delta in content_deltas(deltas, final=True):
        yield frame(delta)
    if emitted_tools and finish_reason != "length":
        finish_reason = "tool_calls"
    reasoning_tokens, content_tokens = await run_cpu(
        observe_reasoning_result, request.model, tokenizer, settings, result,
    )
    log_event(logger, "chat.reasoning_processed", "Reasoning policy applied to chat response",
        model=request.model, reasoning_mode=settings.mode, reasoning_parser=settings.parser,
        reasoning_detected=result.detected, reasoning_incomplete=result.incomplete,
        reasoning_tokens=reasoning_tokens, content_tokens=content_tokens)
    await validate_structured_output(
        request, visible_text, finish_reason, metadata=engine_metadata, caller_stopped=caller_stopped,
    )
    log_chat_response_debug(request, raw_text, visible_text, parser.calls if parser is not None else [], finish_reason)
    yield frame({}, finish_reason=finish_reason, usage=usage)
    yield "data: [DONE]\n\n"


async def stream_tool_aware_response(
    request: ChatCompletionRequest,
    tokenizer,
    prompt: str,
    sampling_parameters: dict[str, Any],
    tools: list[dict[str, Any]],
    tool_parser: str | None = None,
    reasoning_settings: ReasoningSettings | None = None,
    *,
    stream_framing: StreamFraming = "delta",
    includes_prompt: bool = False,
) -> AsyncIterator[str]:
    source = stream_triton_http_text_deltas(
        request.model, prompt, sampling_parameters, stream_framing=stream_framing,
        **({"includes_prompt": True} if includes_prompt else {}),
    )
    async with aclosing(_stream_tool_aware_output(
        request, tokenizer, prompt, sampling_parameters, tools, tool_parser,
        reasoning_settings, source,
    )) as events:
        async for event in events:
            yield event


async def stream_tool_aware_multimodal_response(
    request: ChatCompletionRequest,
    tokenizer,
    prompt: str,
    sampling_parameters: dict[str, Any],
    images: list[str],
    tools: list[dict[str, Any]],
    tool_parser: str | None = None,
    media: MediaPayloads | None = None,
    reasoning_settings: ReasoningSettings | None = None,
    *,
    stream_framing: StreamFraming = "delta",
    includes_prompt: bool = False,
) -> AsyncIterator[str]:
    source = stream_triton_text_deltas(
        request.model, prompt, sampling_parameters, media=media, images=images, stream_framing=stream_framing,
        **({"includes_prompt": True} if includes_prompt else {}),
    )
    async with aclosing(_stream_tool_aware_output(
        request, tokenizer, prompt, sampling_parameters, tools, tool_parser,
        reasoning_settings, source,
    )) as events:
        async for event in events:
            yield event


async def stream_tool_aware_native_multimodal_response(
    request: ChatCompletionRequest,
    tokenizer,
    prompt: str,
    sampling_parameters: dict[str, Any],
    media: MediaPayloads,
    tools: list[dict[str, Any]],
    tool_parser: str | None = None,
    reasoning_settings: ReasoningSettings | None = None,
    *,
    stream_framing: StreamFraming = "delta",
    includes_prompt: bool = False,
) -> AsyncIterator[str]:
    async with aclosing(stream_tool_aware_multimodal_response(
        request,
        tokenizer,
        prompt,
        sampling_parameters,
        [],
        tools,
        tool_parser,
        media,
        reasoning_settings,
        stream_framing=stream_framing,
        **({"includes_prompt": True} if includes_prompt else {}),
    )) as events:
        async for event in events:
            yield event
