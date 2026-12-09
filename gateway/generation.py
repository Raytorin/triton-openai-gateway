# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import asyncio
from contextlib import contextmanager
import logging
import time
import uuid
from typing import Any

from fastapi import HTTPException

from .generation_metadata import GenerationOutput, metadata_of, log_completion
from .caller_stop import resolve_caller_stop_finish, truncate_at_caller_stop
from .cpu_work import run_cpu
from .context_errors import ContextLengthExceeded
from .admission import AdmissionController, EngineWork
from .engine_work import encoded_media_bytes, engine_work_scope, stream_with_engine_work
from .context_compression import (
    ContextCompressionSettings,
    ContextPreparation,
    SummaryGeneration,
    build_summary_conversation,
    load_context_compression_settings,
    prepare_conversation_context,
)
from .debug import (
    log_chat_prompt_debug,
    log_chat_request_debug,
    log_chat_response_debug,
)
from .generation_telemetry import (
    configure_generation_telemetry, get_generation_telemetry, reserve_visual_context,
)
from .metrics import CONTEXT_COMPRESSION_DURATION, CONTEXT_COMPRESSION_MESSAGES, CONTEXT_COMPRESSION_REQUESTS, CONTEXT_SUMMARY_CACHE, CONTEXT_SUMMARY_CALLS, CONTEXT_SUMMARY_TOKENS, MEDIA_PROCESSING
from .multimodal import (
    classify_media,
    extract_media_payloads,
    media_payload_scope,
    focus_current_media_context,
    isolate_latest_media_turn,
    reclassify_media_content,
    scope_media_history,
    strip_gateway_metadata,
)
from .observability import log_event, set_request_model
from .openai_contract import normalize_system_messages
from .prompt import (
    RequestTokenizer,
    render_chat_prompt,
    render_and_count_prompt,
    add_system_instruction,
    build_conversation,
    build_sampling_parameters,
    build_usage,
    completion_reached_token_limit,
    fit_conversation_to_context,
    oldest_removable_turn,
    has_tool_history,
    has_tool_result,
    prompt_token_count,
    selected_tools,
    tool_choice_instruction,
)
from .registry import ModelRegistry
from .reasoning import (
    ReasoningResult,
    load_reasoning_settings,
    check_thinking_output_room,
    minimum_thinking_output_tokens,
    observe_reasoning_result,
    reasoning_message_fields,
    split_reasoning_output,
)
from .responses_media import validate_vision
from .output_contract import strip_declared_prompt_echo
from .sanitizer import sanitize_generated_text, strip_prompt_echo, trim_completion_at_marker
from .schemas import ChatCompletionRequest
from .settings import LOG_PROMPT_PREVIEW, logger
from .structured_output import validate_structured_output
from .tool_contract import validate_tool_events, validate_tool_output, validate_tool_request
from .tool_parsers import extract_tool_calls
from .triton_client import call_triton, call_triton_multimodal, call_triton_native_multimodal, call_triton_python_chat, stream_python_chat_to_openai, stream_tool_aware_multimodal_response, stream_tool_aware_native_multimodal_response, stream_tool_aware_response, stream_triton_multimodal_to_openai, stream_triton_native_multimodal_to_openai, stream_triton_to_openai
from .triton_client import split_tool_reasoning
from .video_context import VideoContextPlan, apply_video_context_plans, video_context_plans
from .vllm_media import (
    PdfEmbeddingContext,
    VllmMediaProcessingError,
    load_vllm_media_settings,
    materialize_native_remote_media,
    prepare_vllm_media_conversation,
    requires_gateway_media_preprocessing,
    transcribe_chat_audio,
)


from .token_budget import load_generation_limits, requested_output_limit, choose_budget, TokenBudget
from .generation_types import GenerationResult, GenerationStream, generation_stream

registry = ModelRegistry()
admission = AdmissionController()


@contextmanager
def _observe_media_processing(model: str, kind: str):
    started_at = time.monotonic()
    try:
        yield
    except VllmMediaProcessingError as exc:
        MEDIA_PROCESSING.labels(model, kind, "error").observe(time.monotonic() - started_at)
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    else:
        MEDIA_PROCESSING.labels(model, kind, "success").observe(time.monotonic() - started_at)


async def generate(request: ChatCompletionRequest, *, context_mode: str | None = None) -> GenerationResult | GenerationStream:
    """Execute one generation with a single admission lease for either API."""
    with media_payload_scope():
        return await _generate_admitted(request, context_mode=context_mode)


async def _generate_admitted(request: ChatCompletionRequest, *, context_mode: str | None):
    set_request_model(request.model)
    tool_controls = (request.tools, request.tool_choice, request.parallel_tool_calls)
    tool_policy = (
        await run_cpu(validate_tool_request, *tool_controls) if request.tools
        else validate_tool_request(*tool_controls)
    )
    if tool_policy.require_call and request.response_format is not None and request.response_format.type != "text":
        raise HTTPException(400, "Required function calls cannot be combined with structured output")
    model_path = registry.resolve(request.model)
    registry.validate_route(request.model, "chat", model_path)
    conversation = build_conversation(request.messages)
    if any(isinstance(message.get("content"), list) for message in conversation):
        conversation, input_media = await run_cpu(classify_media, conversation)
    else:
        conversation, input_media = classify_media(conversation)
    route = "media" if input_media.has_any else "chat"
    registry.validate_route(request.model, route, model_path)
    if registry.get_backend(request.model) == "vllm_deepseek":
        from .deepseek import validate_request
        from .deepseek_vision import load_vision_policy, validate_media
        validate_request(request)
        # Opt-in and modality admission apply to the input as supplied. The
        # per-prompt image count applies only after history/context selection.
        vision_policy = load_vision_policy(model_path)
        validate_media(vision_policy, input_media, check_image_limit=False)
        # Context fitting cannot discard the active user/tool turn. Reject an
        # inevitable overflow before any auxiliary summary inference is spent.
        active_conversation, _ = scope_media_history(conversation, keep_active_tool_media=True)
        validate_media(vision_policy, extract_media_payloads(active_conversation))
    lease = await admission.acquire(route, request.model, model_path)
    try:
        configure_generation_telemetry(
            route=route, model=request.model,
            backend=registry.get_backend(request.model) or "unknown",
        )
        if telemetry := get_generation_telemetry():
            telemetry.admitted(lease.wait_seconds)
        result = await _generate(request, context_mode=context_mode)
        if isinstance(result, GenerationStream):
            result.events = validate_tool_events(result.events, tool_policy)
            result.lease = lease
            return result
        completion = GenerationResult.from_chat(result)
        calls = completion.message.get("tool_calls") or []
        if calls and tool_policy.strict_schemas:
            await run_cpu(validate_tool_output, calls, tool_policy, finish_reason=completion.finish_reason)
        else:
            validate_tool_output(calls, tool_policy, finish_reason=completion.finish_reason)
    except BaseException as exc:
        if telemetry := get_generation_telemetry():
            telemetry.fail(exc)
        await lease.release()
        raise
    await lease.release()
    return completion


def _estimate_media_context_tokens(media, media_settings,
                                   video_plans: dict[str, VideoContextPlan] | None = None) -> int:
    image_tokens = len(media.images) * max(
        (int(media_settings.image_max_pixels) + 783) // 784,
        1,
    )
    default_video_tokens = int(media_settings.video_max_frames) * max(
        (int(media_settings.video_max_pixels) + 783) // 784,
        1,
    )
    video_tokens = 0
    for video in media.videos:
        plan = video_plans.get(video.data) if video_plans else None
        video_tokens += (plan.reserved_tokens if plan and plan.reserved_tokens is not None
                         else default_video_tokens)
    audio_tokens = len(media.audios) * 512
    return image_tokens + video_tokens + audio_tokens


def _additional_media_tokens(tokenizer, conversation, tools, settings, thinking, prompt_tokens=None,
                             prompt=None, *, video_plans=None):
    """Reserve only media tokens not already represented in the rendered prompt.

    Image/video/audio expansion is a conservative estimate, not backend usage.
    """
    media = extract_media_payloads(conversation)
    vision_policy = getattr(tokenizer, '_deepseek_vision_policy', None)
    if vision_policy is not None:
        from .deepseek_vision import additional_image_tokens
        if prompt is None:
            prompt = render_chat_prompt(tokenizer, conversation, tools, enable_thinking=thinking)
        return additional_image_tokens(vision_policy, tokenizer, prompt, media)
    estimate = _estimate_media_context_tokens(media, settings, video_plans)
    if not estimate:
        return 0
    text_only = []
    for message in conversation:
        message = dict(message)
        if isinstance(message.get("content"), list):
            message["content"] = [part for part in message["content"]
                                  if isinstance(part, dict) and part.get("type") == "text"]
        text_only.append(message)
    if prompt_tokens is None:
        _, prompt_tokens = render_and_count_prompt(tokenizer, conversation, tools, enable_thinking=thinking)
    text = render_chat_prompt(tokenizer, text_only, tools, enable_thinking=thinking)
    embedded = max(0, prompt_tokens - prompt_token_count(tokenizer, text))
    return max(0, estimate - embedded)


def _measure_prompt(tokenizer, conversation, tools, media_settings, thinking, *, video_plans=None):
    prompt, tokens = render_and_count_prompt(tokenizer, conversation, tools, enable_thinking=thinking)
    media_tokens = _additional_media_tokens(tokenizer, conversation, tools, media_settings,
                                            thinking, tokens, prompt, video_plans=video_plans)
    return prompt, tokens, media_tokens


def _prepare_responses_context(tokenizer, conversation, tools, window, reserve,
                               settings, media_settings, thinking, initial=None, *,
                               minimum_output_tokens: int | None = None, video_plans=None):
    """Drop complete oldest turns, remeasuring the media reserve each time."""
    fitted = list(conversation)
    shorter = None
    dropped = 0
    while True:
        if initial is not None:
            prompt, tokens, media_tokens = initial
            initial = None
        else:
            prompt, tokens, media_tokens = _measure_prompt(tokenizer, fitted, tools, media_settings, thinking,
                                                          video_plans=video_plans)
        available = window - tokens - media_tokens - settings.safety_margin_tokens
        if (available >= reserve or (minimum_output_tokens is not None
                and available >= minimum_output_tokens and shorter is None)):
            candidate = ContextPreparation(fitted, prompt, tokens, settings.mode,
                                          "truncate" if dropped else "none", dropped_messages=dropped)
            if available >= reserve:
                return candidate
            shorter = candidate
        removable = oldest_removable_turn(fitted) if settings.mode == "truncate" else []
        if not removable:
            if shorter is not None:
                return shorter
            raise ContextLengthExceeded(window, tokens,
                minimum_output_tokens if minimum_output_tokens is not None else reserve,
                reserved_media_tokens=media_tokens, safety_margin_tokens=settings.safety_margin_tokens)
        fitted = [message for i, message in enumerate(fitted) if i not in removable]
        dropped += len(removable)


async def _generate_context_summary(
    request_model: str,
    settings: ContextCompressionSettings,
    previous_summary: str | None,
    source_text: str,
) -> SummaryGeneration:
    summary_model = settings.summary_model or request_model
    log_event(
        logger,
        "chat.context_compacting",
        "Compacting historical conversation",
        model=request_model,
        summary_model=summary_model,
        has_previous_summary=bool(previous_summary),
        source_chars=len(source_text),
    )
    summary_model_path = registry.resolve(summary_model)
    registry.validate_route(summary_model, "chat", summary_model_path)
    summary_tokenizer, summary_model_path = await registry.get_tokenizer_async(
        summary_model
    )
    backend = registry.get_backend(summary_model)
    summary_reasoning = await run_cpu(load_reasoning_settings,
        summary_model_path, tokenizer=summary_tokenizer, backend=backend, force_disable=True)
    summary_tokenizer = RequestTokenizer(summary_tokenizer, summary_reasoning.template_kwargs,
        strict=summary_reasoning.requires_template_kwargs,
        chat_template=summary_reasoning.resolved_chat_template)
    summary_conversation = build_summary_conversation(
        previous_summary,
        source_text,
    )
    summary_model_settings = load_vllm_media_settings(summary_model_path)
    (
        summary_conversation,
        summary_prompt,
        summary_prompt_tokens,
        _,
    ) = await run_cpu(fit_conversation_to_context,
        summary_tokenizer,
        summary_conversation,
        tools=None,
        max_model_len=summary_model_settings.max_model_len,
        max_completion_tokens=settings.summary_max_tokens,
        safety_margin_tokens=settings.safety_margin_tokens,
    )
    sampling_parameters = {
        "max_tokens": settings.summary_max_tokens,
        "temperature": settings.summary_temperature,
    }
    try:
        if backend == "vllm_deepseek":
            from .deepseek import generate as generate_deepseek
            summary_result = await generate_deepseek(
                ChatCompletionRequest(model=summary_model, messages=[]),
                summary_tokenizer, summary_prompt, sampling_parameters,
                summary_reasoning, None, headers={}, extensions={})
            generated_text = summary_result["choices"][0]["message"]["content"]
        elif backend == "python":
            generated_text = await call_triton_python_chat(
                summary_model,
                summary_prompt,
                summary_conversation,
                sampling_parameters,
            )
        elif backend in {"vllm", "vllm_multimodal"}:
            generated_text = await call_triton_multimodal(
                summary_model,
                summary_prompt,
                sampling_parameters,
                images=[],
            )
        else:
            generated_text = await call_triton(
                summary_model,
                summary_prompt,
                sampling_parameters,
            )
    except asyncio.CancelledError:
        CONTEXT_SUMMARY_CALLS.labels(
            request_model,
            summary_model,
            "cancelled",
        ).inc()
        raise
    except Exception:
        CONTEXT_SUMMARY_CALLS.labels(
            request_model,
            summary_model,
            "error",
        ).inc()
        raise

    generated_text = strip_prompt_echo(summary_prompt, generated_text)
    generated_text, _ = await run_cpu(sanitize_generated_text, generated_text)
    if not generated_text.strip():
        CONTEXT_SUMMARY_CALLS.labels(
            request_model,
            summary_model,
            "error",
        ).inc()
        raise HTTPException(
            status_code=502,
            detail="Context summarization model returned an empty response",
        )
    output_tokens = await run_cpu(prompt_token_count, summary_tokenizer, generated_text)
    CONTEXT_SUMMARY_CALLS.labels(
        request_model,
        summary_model,
        "success",
    ).inc()
    CONTEXT_SUMMARY_TOKENS.labels(
        request_model,
        summary_model,
        "input",
    ).inc(summary_prompt_tokens)
    CONTEXT_SUMMARY_TOKENS.labels(
        request_model,
        summary_model,
        "output",
    ).inc(output_tokens)
    return SummaryGeneration(
        text=generated_text,
        input_tokens=summary_prompt_tokens,
        output_tokens=output_tokens,
    )


def _chat_stream_headers(
    reasoning_settings: Any,
    context_preparation: ContextPreparation,
    budget: TokenBudget,
) -> dict[str, str]:
    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
        **reasoning_settings.response_headers(),
        **context_preparation.response_headers(),
        **budget.headers(),
    }


async def _generate(request: ChatCompletionRequest, *, context_mode: str | None = None):
    backend = registry.get_backend(request.model)
    is_vllm_backend = backend in {"vllm", "vllm_multimodal", "vllm_deepseek"}
    if request.thinking_token_budget is not None and not is_vllm_backend:
        raise HTTPException(400, "thinking_token_budget requires a supported vLLM backend")
    tokenizer, model_path = await registry.get_tokenizer_async(request.model)
    shared_tokenizer = tokenizer
    tools = selected_tools(request.tools, request.tool_choice)
    tool_parser = registry.get_tool_parser(request.model) if tools else None
    structured_response = (
        request.response_format is not None
        and request.response_format.type in {"json_object", "json_schema"}
    )
    controls = request.chat_template_kwargs
    reasoning_settings = await run_cpu(load_reasoning_settings,
        model_path,
        include_reasoning=request.include_reasoning,
        force_disable=structured_response,
        tokenizer=tokenizer,
        backend=backend,
        enable_thinking=controls.enable_thinking if controls is not None else None,
        preserve_thinking=controls.preserve_thinking if controls is not None else None,
        reasoning_effort=request.reasoning_effort,
        thinking_token_budget=request.thinking_token_budget,
        tools=tools,
        has_tool_history=has_tool_history(request.messages),
    )
    tokenizer = RequestTokenizer(tokenizer, reasoning_settings.template_kwargs,
        strict=reasoning_settings.requires_template_kwargs,
        chat_template=reasoning_settings.resolved_chat_template, tools=tools)
    if backend == 'vllm_deepseek':
        from .deepseek_vision import (
            CanonicalVisionTokenizer, canonicalize_conversation,
            load_vision_policy, validate_media,
        )
        tokenizer._deepseek_vision_policy = load_vision_policy(model_path)
        tokenizer = CanonicalVisionTokenizer(tokenizer)
    conversation = build_conversation(request.messages, preserve_reasoning=(
        reasoning_settings.qwen_profile or reasoning_settings.deepseek_profile))
    if reasoning_settings.deepseek_profile:
        conversation = [{**message, "role": "system" if message["role"] == "developer" else message["role"]}
                        for message in conversation]
        system_message_count = moved_system_messages = 0
    else:
        conversation, system_message_count, moved_system_messages = normalize_system_messages(conversation)
    if system_message_count > 1 or moved_system_messages:
        log_event(
            logger,
            "chat.system_messages_normalized",
            "System messages merged into one leading instruction",
            model=request.model,
            system_message_count=system_message_count,
            moved_system_message_count=moved_system_messages,
        )
    log_chat_request_debug(request, conversation, tools, tool_parser)
    media_settings = load_vllm_media_settings(model_path)
    context_settings = load_context_compression_settings(model_path)
    limits = load_generation_limits(model_path, thinking=reasoning_settings.enable_thinking)
    requested = requested_output_limit(request)
    if requested is not None and requested > limits.cap:
        raise HTTPException(400, f"Requested output limit {requested} exceeds maximum {limits.cap}")
    sampling_parameters = build_sampling_parameters(
        request, output_token_limit=requested if requested is not None else limits.default,
    )
    if context_mode is not None:
        context_settings = replace(context_settings, mode=context_mode)
    if structured_response and reasoning_settings.configured_mode != "disabled":
        log_event(
            logger,
            "chat.reasoning_disabled_for_structured_output",
            "Thinking disabled so structured output applies to visible content",
            model=request.model,
            configured_reasoning_mode=reasoning_settings.configured_mode,
            response_format=request.response_format.type,
        )
    conversation, removed_historical_media = (
        (conversation, 0) if context_mode is not None else
        scope_media_history(conversation, media_settings.media_history_mode,
                            keep_active_tool_media=backend == 'vllm_deepseek')
    )
    if removed_historical_media:
        log_event(
            logger,
            "media.history_scoped",
            "Historical media removed from active request",
            model=request.model,
            mode=media_settings.media_history_mode,
            removed_media_count=removed_historical_media,
        )
    conversation = reclassify_media_content(conversation)
    request_media = extract_media_payloads(conversation)
    if context_mode is not None and (request_media.audios or request_media.videos or request_media.pdfs):
        raise HTTPException(400, "Responses supports text and images only; use Chat for audio, video and PDF")
    if context_mode is not None and request_media.images and backend != 'vllm_deepseek':
        from .responses_media import prepare_images
        validate_vision(model_path, registry.resolve_tokenizer_path(model_path))
        conversation = await prepare_images(conversation, media_settings)
        request_media = extract_media_payloads(conversation)
    if context_mode is None and request_media.has_any and media_settings.reset_history_on_new_media:
        conversation, removed_history_messages = isolate_latest_media_turn(conversation)
        if removed_history_messages:
            request_media = extract_media_payloads(conversation)
            log_event(
                logger,
                "media.history_reset",
                "Conversation history removed for new media request",
                model=request.model,
                removed_message_count=removed_history_messages,
            )
    elif context_mode is None and request_media.has_any and media_settings.focus_current_media:
        history_token_budget = (
            None
            if context_settings.mode == "summarize"
            else media_settings.media_history_max_tokens
        )
        conversation, kept_history_messages, dropped_history_messages = (
            await run_cpu(focus_current_media_context,
                conversation,
                tokenizer,
                request_media,
                history_token_budget,
            )
        )
        if dropped_history_messages:
            request_media = extract_media_payloads(conversation)
        log_event(
            logger,
            "media.context_focused",
            "Conversation focused on current media",
            model=request.model,
            history_token_budget=history_token_budget,
            kept_history_messages=kept_history_messages,
            dropped_history_messages=dropped_history_messages,
        )
    conversation = strip_gateway_metadata(conversation)

    can_use_triton_asr = backend in {"vllm", "vllm_multimodal"}
    video_message = None
    if can_use_triton_asr and media_settings.video_audio_transcription and request_media.videos:
        latest_user = next((message for message in reversed(conversation) if message.get("role") == "user"), None)
        if latest_user is not None and extract_media_payloads([latest_user]).videos:
            video_message = latest_user
    use_triton_asr = can_use_triton_asr and (
        bool(request_media.audios and media_settings.audio_asr_profile) or video_message is not None
    )
    media_for_preprocessing = (
        replace(request_media, audios=[], order=[kind for kind in request_media.order if kind != "audio"])
        if use_triton_asr else request_media
    )
    prepare_media = requires_gateway_media_preprocessing(backend, media_for_preprocessing, media_settings)
    check_vision_policy = context_mode is None or backend == "vllm_deepseek"
    if check_vision_policy and request_media.images:
        # Check the current turn before rendering and any images about to be
        # summarized. Older photos may still be discarded by context fitting.
        active_conversation, _ = scope_media_history(conversation, keep_active_tool_media=True)
        if prepare_media or extract_media_payloads(active_conversation).images:
            validate_vision(model_path)
            check_vision_policy = False

    visual_instructions = conversation if video_message is not None else None
    if use_triton_asr:
        with _observe_media_processing(request.model, "audio"):
            conversation = await transcribe_chat_audio(
                conversation, model_path, request_media, media_settings, video_message=video_message,
            )
        if video_message is not None:
            media_for_preprocessing = await run_cpu(extract_media_payloads, conversation)

    if prepare_media:
        media_kind = "pdf" if request_media.pdfs else (
            "video" if request_media.videos else "audio"
        )
        with _observe_media_processing(request.model, media_kind):
            pdf_embedding = None
            if media_settings.pdf_embedding_model and request_media.pdfs:
                embedding_backend = registry.get_backend(
                    media_settings.pdf_embedding_model
                )
                embedding_tokenizer = None
                if embedding_backend in {"vllm", "vllm_multimodal"}:
                    embedding_tokenizer, _ = await registry.get_tokenizer_async(
                        media_settings.pdf_embedding_model
                    )
                pdf_embedding = PdfEmbeddingContext(
                    model_name=media_settings.pdf_embedding_model,
                    tokenizer=embedding_tokenizer,
                    dimensions=media_settings.pdf_embedding_dimensions,
                )
            # Preprocessing may generate summaries of media. Those auxiliary
            # calls must not inherit the main request's thinking overrides.
            media_reasoning = await run_cpu(load_reasoning_settings,
                model_path, tokenizer=shared_tokenizer, backend=backend, force_disable=True)
            media_tokenizer = RequestTokenizer(shared_tokenizer, media_reasoning.template_kwargs,
                strict=media_reasoning.requires_template_kwargs,
                chat_template=media_reasoning.resolved_chat_template)
            conversation = await prepare_vllm_media_conversation(
                request.model,
                model_path,
                media_tokenizer,
                conversation,
                media_for_preprocessing,
                sampling_parameters,
                settings=media_settings,
                pdf_embedding=pdf_embedding,
                instruction_conversation=visual_instructions,
            )

    conversation = add_system_instruction(
        conversation,
        tool_choice_instruction(
            request.tool_choice,
            has_tool_result=has_tool_result(conversation),
        )
        if tools and not reasoning_settings.deepseek_profile
        else None,
    )
    media = extract_media_payloads(conversation)
    video_plans = None
    if backend == "vllm_multimodal" and media.videos:
        active_turn, _ = isolate_latest_media_turn(conversation)
        active_remote_urls = {video.data for video in extract_media_payloads(active_turn).videos
                              if video.data.startswith(("http://", "https://"))}
        video_plans = await run_cpu(video_context_plans, model_path, media.videos, active_remote_urls, media_settings)
    initial_prompt, initial_tokens, reserved_media_tokens = await run_cpu(
        _measure_prompt, tokenizer, conversation, tools, media_settings,
        reasoning_settings.enable_thinking, video_plans=video_plans,
    )
    # Reserve the normal output budget before applying configured compression.
    # Disabled compression and Responses retain their automatic input-preserving
    # policy. If the default cannot fit even an empty context, keep the bounded
    # automatic reserve while still honoring the configured compression trigger.
    usable_context = limits.context_window - reserved_media_tokens - context_settings.safety_margin_tokens
    available = usable_context - initial_tokens
    desired_default = min(limits.default, limits.cap)
    reserve = requested if requested is not None else max(1, min(desired_default, available))
    minimum_output = 1
    if request.thinking_token_budget is not None:
        minimum_output = await run_cpu(minimum_thinking_output_tokens,
            model_path, tokenizer, request.thinking_token_budget,
            prefilled_thinking=reasoning_settings.prefills_thinking)
    automatic_compression = (requested is None and context_mode is None
                             and context_settings.mode != "disabled")
    refit_media_reserve = (context_settings.mode == "truncate"
                           and (bool(video_plans) or (backend == "vllm_deepseek" and bool(request_media.images))))
    # A dropped visual attachment can free context for the full output reserve.
    if automatic_compression and (desired_default < usable_context or refit_media_reserve):
        reserve = desired_default
    # When the default itself cannot fit, still let compression make room for
    # the caller's reasoning budget and final answer.
    fallback_output = minimum_output if automatic_compression and minimum_output <= desired_default else None
    if fallback_output is not None:
        reserve = max(reserve, fallback_output)
    if context_mode is not None:
        reserve = requested if requested is not None else 1
        # Automatic Responses truncation keeps history until the request needs room to answer.
        if context_mode == "truncate" and requested is None and minimum_output <= desired_default:
            reserve = minimum_output
    context_started_at = time.monotonic()
    try:
        if context_mode is not None or refit_media_reserve:
            context_preparation = await run_cpu(_prepare_responses_context,
                tokenizer, conversation, tools, limits.context_window,
                reserve,
                context_settings, media_settings,
                reasoning_settings.enable_thinking,
                initial=(initial_prompt, initial_tokens, reserved_media_tokens),
                minimum_output_tokens=fallback_output,
                video_plans=video_plans)
        else:
            context_preparation = await prepare_conversation_context(
                model_name=request.model,
                tokenizer=tokenizer,
                conversation=conversation,
                tools=tools,
                max_model_len=limits.context_window,
                max_completion_tokens=reserve,
                reserved_media_tokens=reserved_media_tokens,
                settings=context_settings,
                summary_generator=lambda previous, source: _generate_context_summary(
                    request.model,
                    context_settings,
                    previous,
                    source,
                ),
                enable_thinking=reasoning_settings.enable_thinking,
                initial_prompt=(initial_prompt, initial_tokens),
                minimum_output_tokens=fallback_output,
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        context_duration = time.monotonic() - context_started_at
        CONTEXT_COMPRESSION_REQUESTS.labels(
            request.model,
            context_settings.mode,
            "error",
        ).inc()
        CONTEXT_COMPRESSION_DURATION.labels(
            request.model,
            context_settings.mode,
            "error",
        ).observe(context_duration)
        log_event(
            logger,
            "chat.context_compression_failed",
            "Unable to fit conversation into model context",
            level=logging.WARNING
            if isinstance(exc, HTTPException) and exc.status_code < 500
            else logging.ERROR,
            model=request.model,
            compression_mode=context_settings.mode,
            error_type=type(exc).__name__,
            duration_ms=round(context_duration * 1000, 3),
        )
        raise

    conversation = context_preparation.conversation
    if backend == 'vllm_deepseek':
        # Selection used original user turns. Match only the retained pixels
        # to the exact canonical candidate rendered by the tokenizer adapter.
        conversation = canonicalize_conversation(conversation)
    prompt = context_preparation.prompt
    prompt_tokens = context_preparation.prompt_tokens
    media = extract_media_payloads(conversation)
    if backend == 'vllm_deepseek':
        validate_media(tokenizer._deepseek_vision_policy, media)
    if check_vision_policy and media.images:
        validate_vision(model_path)
    try:
        if video_plans:
            media = apply_video_context_plans(media, video_plans)
        if backend in {"vllm_multimodal", "vllm_deepseek"} and media.has_any:
            media = await materialize_native_remote_media(model_path, media)
    except VllmMediaProcessingError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    if backend == "vllm_multimodal" and media.has_any:
        media = replace(
            media,
            parameters={
                "image_max_pixels": media_settings.image_max_pixels,
                "video_fps": media_settings.video_fps,
                "video_max_frames": media_settings.video_max_frames,
                "video_max_pixels": media_settings.video_max_pixels,
                "pdf_dpi": media_settings.pdf_dpi,
                "pdf_max_pixels": media_settings.pdf_max_pixels,
            },
        )
    images = [payload.data for payload in media.images]
    reserved_media_tokens = await run_cpu(_additional_media_tokens,
        tokenizer, conversation, tools, media_settings, reasoning_settings.enable_thinking, prompt_tokens,
        video_plans=video_plans)
    budget = choose_budget(limits, requested, prompt_tokens=prompt_tokens,
                           media_tokens=reserved_media_tokens,
                           safety_margin=context_settings.safety_margin_tokens)
    if (media.images or media.videos or media.pdfs) and not media.audios:
        # This is a context upper bound, including delimiters, not engine usage.
        # Mixed audio/vision reservation cannot be split reliably here.
        reserve_visual_context(reserved_media_tokens)
    if request.thinking_token_budget is not None:
        check_thinking_output_room(minimum_output, budget.effective)
    sampling_parameters = build_sampling_parameters(request, output_token_limit=budget.effective)
    log_event(logger, "generation.token_budget", "Output token budget selected",
              model=request.model, **budget.__dict__, usage_source="estimated")
    CONTEXT_COMPRESSION_REQUESTS.labels(
        request.model,
        context_preparation.mode,
        context_preparation.action,
    ).inc()
    CONTEXT_COMPRESSION_DURATION.labels(
        request.model,
        context_preparation.mode,
        context_preparation.action,
    ).observe(context_preparation.duration_seconds)
    affected_messages = (
        context_preparation.summarized_messages
        or context_preparation.dropped_messages
    )
    if affected_messages:
        CONTEXT_COMPRESSION_MESSAGES.labels(
            request.model,
            context_preparation.action,
        ).observe(affected_messages)
    if context_preparation.action == "summarize":
        CONTEXT_SUMMARY_CACHE.labels(
            request.model,
            "hit" if context_preparation.summary_cache_hit else "miss",
        ).inc()
        log_event(
            logger,
            "chat.context_summarized",
            "Historical conversation summarized to fit model context",
            model=request.model,
            compression_mode=context_preparation.mode,
            summary_model=context_preparation.summary_model,
            summarized_message_count=context_preparation.summarized_messages,
            summary_calls=context_preparation.summary_calls,
            summary_cache_hit=context_preparation.summary_cache_hit,
            summary_input_tokens=context_preparation.summary_input_tokens,
            summary_output_tokens=context_preparation.summary_output_tokens,
            evidence_message_count=context_preparation.evidence_messages,
            prompt_tokens=prompt_tokens,
            max_model_len=media_settings.max_model_len,
            reserved_media_tokens=reserved_media_tokens,
            duration_ms=round(
                context_preparation.duration_seconds * 1000,
                3,
            ),
        )
    elif context_preparation.dropped_messages:
        log_event(
            logger,
            "chat.context_trimmed",
            "Oldest conversation turns removed to fit model context",
            level=logging.WARNING
            if context_preparation.action == "truncate_fallback"
            else logging.INFO,
            model=request.model,
            compression_mode=context_preparation.mode,
            compression_action=context_preparation.action,
            dropped_message_count=context_preparation.dropped_messages,
            fallback_reason=context_preparation.fallback_reason or None,
            prompt_tokens=prompt_tokens,
            max_model_len=media_settings.max_model_len,
            reserved_media_tokens=reserved_media_tokens,
        )
    elif context_preparation.action == "none_fallback":
        log_event(
            logger,
            "chat.context_compaction_skipped",
            "Proactive context compaction failed; original prompt still fits",
            level=logging.WARNING,
            model=request.model,
            compression_mode=context_preparation.mode,
            fallback_reason=context_preparation.fallback_reason or None,
            prompt_tokens=prompt_tokens,
            max_model_len=media_settings.max_model_len,
            reserved_media_tokens=reserved_media_tokens,
        )

    log_event(
        logger,
        "chat.routed",
        "Routing chat request",
        model=request.model,
        backend=backend or "unknown",
        transport="grpc" if is_vllm_backend else "http",
        stream=bool(request.stream),
        tool_count=len(tools or []),
        image_count=len(request_media.images),
        video_count=len(request_media.videos),
        audio_count=len(request_media.audios),
        pdf_count=len(request_media.pdfs),
        media_formats=[
            payload.format
            for payloads in (
                request_media.images,
                request_media.videos,
                request_media.audios,
                request_media.pdfs,
            )
            for payload in payloads
        ],
        media_mime_types=[
            payload.mime_type
            for payloads in (
                request_media.images,
                request_media.videos,
                request_media.audios,
                request_media.pdfs,
            )
            for payload in payloads
        ],
        prompt_chars=len(prompt),
        prompt_tokens=prompt_tokens,
        reserved_media_tokens=reserved_media_tokens,
        context_compression_mode=context_preparation.mode,
        context_compression_action=context_preparation.action,
        reasoning_mode=reasoning_settings.mode,
        reasoning_parser=reasoning_settings.parser,
        reasoning_supported=reasoning_settings.supported,
    )
    if LOG_PROMPT_PREVIEW:
        logger.debug(
            "Rendered prompt preview: %r",
            prompt[:500],
            extra={"event": "chat.prompt_preview"},
        )
    log_chat_prompt_debug(
        request,
        prompt,
        prompt_tokens=prompt_tokens,
        reserved_media_tokens=reserved_media_tokens,
    )

    if request.stream and backend in {"vllm_deepseek", "python"} and limits.stream_framing == "cumulative":
        raise HTTPException(500, "Cumulative stream framing is unavailable for this generation backend")

    work = EngineWork(prompt_tokens + reserved_media_tokens + budget.effective, encoded_media_bytes(media))
    echo_options = {"includes_prompt": True} if limits.includes_prompt else {}

    def weighted_stream(source, **options):
        return generation_stream(stream_with_engine_work(source, request.model, work), **options)

    if backend == "vllm_deepseek":
        from .deepseek import generate as generate_deepseek
        with engine_work_scope(request.model, work):
            result = await generate_deepseek(request, tokenizer, prompt, sampling_parameters,
                reasoning_settings, tools,
                media=media if media.has_any else None,
                **echo_options,
                headers=_chat_stream_headers(reasoning_settings, context_preparation, budget),
                extensions={"reasoning_status": reasoning_settings.response_status(),
                            "context_status": context_preparation.response_status()})
        if isinstance(result, GenerationStream):
            result.events = stream_with_engine_work(result.events, request.model, work)
        return result

    if request.stream:
        if backend == "python":
            return weighted_stream(
                stream_python_chat_to_openai(
                    request,
                    tokenizer,
                    prompt,
                    conversation,
                    sampling_parameters,
                    tools,
                    tool_parser,
                    reasoning_settings,
                    **echo_options,
                ),
                media_type="text/event-stream",
                headers=_chat_stream_headers(
                    reasoning_settings,
                    context_preparation,
                    budget,
                ),
            )

        stream_framing = limits.stream_framing or ("delta" if is_vllm_backend or tools else "legacy")
        if backend == "vllm_multimodal" and media.has_any:
            if tools:
                return weighted_stream(
                    stream_tool_aware_native_multimodal_response(
                        request,
                        tokenizer,
                        prompt,
                        sampling_parameters,
                        media,
                        tools,
                        tool_parser,
                        reasoning_settings,
                        stream_framing=stream_framing, **echo_options,
                    ),
                    media_type="text/event-stream",
                    headers=_chat_stream_headers(
                        reasoning_settings,
                        context_preparation,
                        budget,
                    ),
                )

            return weighted_stream(
                stream_triton_native_multimodal_to_openai(
                    request,
                    tokenizer,
                    prompt,
                    sampling_parameters,
                    media,
                    reasoning_settings,
                    stream_framing=stream_framing, **echo_options,
                ),
                media_type="text/event-stream",
                headers=_chat_stream_headers(
                    reasoning_settings,
                    context_preparation,
                    budget,
                ),
            )

        if tools and is_vllm_backend:
            return weighted_stream(
                stream_tool_aware_multimodal_response(
                    request,
                    tokenizer,
                    prompt,
                    sampling_parameters,
                    images,
                    tools,
                    tool_parser,
                    reasoning_settings=reasoning_settings,
                    stream_framing=stream_framing, **echo_options,
                ),
                media_type="text/event-stream",
                headers=_chat_stream_headers(
                    reasoning_settings,
                    context_preparation,
                    budget,
                ),
            )

        if tools:
            return weighted_stream(
                stream_tool_aware_response(
                    request,
                    tokenizer,
                    prompt,
                    sampling_parameters,
                    tools,
                    tool_parser,
                    reasoning_settings,
                    stream_framing=stream_framing, **echo_options,
                ),
                media_type="text/event-stream",
                headers=_chat_stream_headers(
                    reasoning_settings,
                    context_preparation,
                    budget,
                ),
            )

        if is_vllm_backend:
            return weighted_stream(
                stream_triton_multimodal_to_openai(
                    request,
                    tokenizer,
                    prompt,
                    sampling_parameters,
                    images,
                    reasoning_settings=reasoning_settings,
                    stream_framing=stream_framing, **echo_options,
                ),
                media_type="text/event-stream",
                headers=_chat_stream_headers(
                    reasoning_settings,
                    context_preparation,
                    budget,
                ),
            )

        return weighted_stream(
            stream_triton_to_openai(
                request,
                tokenizer,
                prompt,
                sampling_parameters,
                reasoning_settings,
                stream_framing=stream_framing, **echo_options,
            ),
            media_type="text/event-stream",
            headers=_chat_stream_headers(
                reasoning_settings,
                context_preparation,
                budget,
            ),
        )

    with engine_work_scope(request.model, work):
        if backend == "python":
            generated_text = await call_triton_python_chat(
                request.model,
                prompt,
                conversation,
                sampling_parameters,
            )
        elif backend == "vllm_multimodal" and media.has_any:
            generated_text = await call_triton_native_multimodal(
                request.model,
                prompt,
                sampling_parameters,
                media,
            )
        elif is_vllm_backend or images:
            generated_text = await call_triton_multimodal(
                request.model,
                prompt,
                sampling_parameters,
                images,
            )
        else:
            generated_text = await call_triton(request.model, prompt, sampling_parameters)
    engine_metadata = metadata_of(generated_text)
    if limits.includes_prompt:
        generated_text = strip_declared_prompt_echo(generated_text, prompt)
    raw_generated_text = GenerationOutput(generated_text, engine_metadata)
    log_completion(request.model, raw_generated_text, engine_metadata)
    if structured_response:
        reasoning_result = ReasoningResult("", raw_generated_text, False)
    elif tools:
        reasoning_result = await run_cpu(split_tool_reasoning, raw_generated_text, reasoning_settings, final=True)
    else:
        reasoning_result = await run_cpu(split_reasoning_output, raw_generated_text, reasoning_settings)
    generated_text, caller_stopped = await run_cpu(truncate_at_caller_stop, reasoning_result.content, request.stop)
    if not structured_response and not tools:
        generated_text, _ = await run_cpu(trim_completion_at_marker, generated_text)
    tool_calls, remaining_text = (
        await run_cpu(extract_tool_calls, generated_text, tools, tool_parser, sanitize_prose=True)
        if tools and not structured_response
        else ([], generated_text)
    )
    usage = await run_cpu(build_usage,
        tokenizer,
        prompt,
        raw_generated_text,
        reasoning_text=reasoning_result.reasoning,
    )
    reasoning_tokens, content_tokens = await run_cpu(observe_reasoning_result,
        request.model,
        tokenizer,
        reasoning_settings,
        reasoning_result,
    )
    finish_reason = resolve_caller_stop_finish(
        engine_metadata,
        token_limit_reached=completion_reached_token_limit(usage, sampling_parameters),
        tool_calls=bool(tool_calls),
        caller_stopped=caller_stopped,
    )
    await validate_structured_output(
        request, remaining_text, finish_reason, metadata=engine_metadata, caller_stopped=caller_stopped,
    )
    log_chat_response_debug(
        request,
        generated_text,
        remaining_text,
        tool_calls,
        finish_reason,
    )
    log_event(
        logger,
        "chat.reasoning_processed",
        "Reasoning policy applied to chat response",
        model=request.model,
        reasoning_mode=reasoning_settings.mode,
        reasoning_parser=reasoning_settings.parser,
        reasoning_detected=reasoning_result.detected,
        reasoning_incomplete=reasoning_result.incomplete,
        reasoning_tokens=reasoning_tokens,
        content_tokens=content_tokens,
    )

    message: dict[str, Any] = {
        "role": "assistant",
        "content": remaining_text if remaining_text else "",
        **reasoning_message_fields(reasoning_result, reasoning_settings),
    }
    if tool_calls:
        message["tool_calls"] = tool_calls

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
        "reasoning_status": reasoning_settings.response_status(),
        "context_status": context_preparation.response_status(),
        "_generation_headers": budget.headers(),
    }
