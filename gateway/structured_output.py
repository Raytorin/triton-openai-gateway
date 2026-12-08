# SPDX-License-Identifier: Apache-2.0

"""Validate completed JSON documents before reporting generation success."""

import json

from .cpu_work import run_cpu
from .generation_metadata import GenerationMetadata
from .openai_errors import OpenAIHTTPError
from .schemas import ChatCompletionRequest


def _reject_constant(_value: str):
    raise ValueError("Non-finite JSON number")


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("Duplicate JSON object key")
        result[name] = value
    return result


def _validate_document(text: str, require_object: bool) -> None:
    try:
        # Keep number lexemes exact. JSON Schema constraints are applied by
        # the engine, while the Gateway checks syntax and object mode.
        value = json.loads(text, parse_int=str, parse_float=str, parse_constant=_reject_constant,
                           object_pairs_hook=_unique_object)
    except (ValueError, RecursionError) as exc:
        raise OpenAIHTTPError(502, "The model returned invalid structured JSON.",
                              kind="server_error", code="invalid_structured_output") from exc
    if require_object and not isinstance(value, dict):
        raise OpenAIHTTPError(502, "The model returned JSON that was not an object.",
                              kind="server_error", code="invalid_structured_output")


async def validate_structured_output(
    request: ChatCompletionRequest,
    text: str,
    finish_reason: str,
    *,
    metadata: GenerationMetadata | None,
    caller_stopped: bool,
) -> None:
    format_ = request.response_format
    if format_ is None or format_.type == "text" or finish_reason == "length" or caller_stopped:
        return

    stops = (request.stop,) if isinstance(request.stop, str) else request.stop
    if finish_reason == "stop" and stops:
        # Legacy adapters cannot distinguish an engine-applied caller stop
        # from EOS. Preserve their possibly truncated output when stops exist.
        if metadata is None or (metadata.finished and metadata.finish_reason == "stop"
                                and isinstance(metadata.stop_reason, str) and metadata.stop_reason in stops):
            return

    await run_cpu(_validate_document, text, format_.type == "json_object")
