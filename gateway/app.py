# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
from collections.abc import Awaitable
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
import asyncio
import json
import logging
import os
from typing import Any

from fastapi import FastAPI, HTTPException, Response, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette._utils import get_route_path
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __author__, __repository__, __version__
from .admission import AdmissionLease
from .audio_models import load_audio_transcription_models
from .context_errors import ContextLengthExceeded
from .cpu_work import run_cpu
from .embeddings import (
    build_embedding_inputs,
    render_embedding_response,
    run_embedding_batch,
    load_hybrid_embedding_settings,
    prepare_message_embedding,
    reject_hybrid_options_on_dense_endpoint,
    tokenize_embedding_inputs,
    validate_hybrid_embedding_request,
)
from .generation_telemetry import (
    configure_generation_telemetry,
    get_generation_telemetry,
    observe_generation_usage,
)
from .generation_timeouts import GenerationTimeout
from .metrics import EMBEDDING_BATCH_SIZE, RERANK_STRATEGY_SELECTIONS, metrics_response
from .multimodal import extract_media_payloads, reclassify_media_content
from .observability import RequestContextMiddleware, log_event, set_request_model
from .prompt import build_conversation
from .rerank import (
    build_rerank_documents,
    build_rerank_response,
    iter_rerank_batches,
    plan_rerank_execution,
)
from .rerank_strategies import resolve_rerank_strategy
from .schemas import (
    ChatCompletionRequest,
    EmbeddingRequestBody,
    EmbeddingsRequest,
    HybridEmbeddingsRequest,
    MessageEmbeddingsRequest,
    RerankRequest,
)
from .openai_contract import validate_chat_parameters
from .openai_errors import ModelNotFound, OpenAIHTTPError, inference_error, is_openai_route, openai_error
from .settings import EMBEDDING_MAX_CONCURRENCY, TOKENIZER_PRELOAD, logger
from .triton_client import (
    call_triton_embeddings,
    call_triton_hybrid_embeddings,
    call_triton_rerank,
    close_grpc_client,
    close_http_client,
    is_triton_live,
    is_triton_model_ready,
    is_triton_ready,
    list_ready_triton_models,
)
from .tracing import shutdown_tracing


from .generation import registry, admission, generate
from .generation_types import (
    GenerationStream, chat_events, ManagedStreamingResponse, stream_error_payload, until_disconnected,
)

_READINESS_TIMEOUT_SECONDS = 2.5
_READINESS_FILESYSTEM = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gateway-readiness")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_audio_transcription_models()
    preload_task = None
    if TOKENIZER_PRELOAD:
        preload_task = asyncio.create_task(registry.preload_tokenizers())
    try:
        yield
    finally:
        if preload_task is not None:
            if not preload_task.done():
                preload_task.cancel()
            try:
                await preload_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("Tokenizer preload task failed during shutdown")
        await close_grpc_client()
        await close_http_client()
        shutdown_tracing()


app = FastAPI(
    title="Triton OpenAI Gateway",
    description="OpenAI-compatible API and multimodal orchestration for NVIDIA Triton.",
    version=__version__,
    contact={"name": __author__, "url": __repository__},
    license_info={
        "name": "Apache-2.0",
        "url": f"{__repository__}/blob/main/LICENSE",
    },
    lifespan=lifespan,
)
app.add_middleware(RequestContextMiddleware)

from .audio_transcriptions import AudioTranscriptionError, router as audio_transcriptions_router
from .pooling import router as pooling_router
from .responses import router as responses_router
from .systemone import router as systemone_router
app.include_router(audio_transcriptions_router)
app.include_router(pooling_router)
app.include_router(responses_router)
app.include_router(systemone_router)


@app.exception_handler(StarletteHTTPException)
async def log_http_exception(request: Request, exc: StarletteHTTPException):
    log_event(
        logger,
        "http.request.rejected" if exc.status_code < 500 else "http.request.error",
        "HTTP request rejected" if exc.status_code < 500 else "HTTP request failed",
        level=logging.WARNING if exc.status_code < 500 else logging.ERROR,
        status_code=exc.status_code,
        detail=str(exc.detail),
    )
    if isinstance(exc, (ContextLengthExceeded, AudioTranscriptionError, GenerationTimeout)):
        content = {"error": exc.error}
    elif is_openai_route(get_route_path(request.scope)):
        if isinstance(exc, OpenAIHTTPError):
            error = exc.error
        elif exc.status_code >= 500:
            error = inference_error()
        elif exc.status_code == 429:
            error = openai_error(str(exc.detail), kind="rate_limit_error", code="rate_limit_exceeded")
        else:
            error = openai_error(str(exc.detail))
        content = {"error": error}
    else:
        content = {"detail": exc.detail}
    return JSONResponse(status_code=exc.status_code, content=content, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def log_request_validation_exception(request: Request, exc: RequestValidationError):
    diagnostics = [
        {
            "type": error.get("type"),
            "loc": list(error.get("loc") or []),
            "msg": error.get("msg"),
        }
        for error in exc.errors()
    ]
    compatible = is_openai_route(get_route_path(request.scope))
    status_code = 400 if compatible else 422
    log_event(
        logger,
        "http.request.validation_failed",
        "HTTP request validation failed",
        level=logging.WARNING,
        status_code=status_code,
        validation_errors=diagnostics,
    )
    if not compatible:
        return JSONResponse(status_code=status_code, content={"detail": diagnostics})

    first_location = diagnostics[0]["loc"] if diagnostics else []
    field = first_location[1] if len(first_location) > 1 else None
    # A JSON parse offset is not an API parameter name.
    param = field if isinstance(field, str) else None
    message = diagnostics[0]["msg"].removeprefix("Value error, ") if diagnostics else "Invalid request"
    return JSONResponse(status_code=status_code, content={"error": openai_error(message, param=param)})


async def _release_stream(
    source: AsyncIterator[Any],
    lease: AdmissionLease,
) -> AsyncIterator[Any]:
    try:
        async for item in source:
            yield item
    finally:
        await lease.release()


def admitted(route: str):
    def decorator(endpoint):
        async def execute(request):
            set_request_model(request.model)
            model_path = registry.resolve(request.model)
            registry.validate_route(request.model, route, model_path)
            resolved_route = route
            if route == "chat":
                conversation = reclassify_media_content(
                    build_conversation(request.messages)
                )
                if extract_media_payloads(conversation).has_any:
                    resolved_route = "media"

            lease = await admission.acquire(
                resolved_route,
                request.model,
                model_path,
            )
            try:
                configure_generation_telemetry(
                    route=resolved_route,
                    model=request.model,
                    backend=registry.get_backend(request.model) or "unknown",
                )
                if telemetry := get_generation_telemetry():
                    telemetry.admitted(lease.wait_seconds)
                response = await endpoint(request)
            except BaseException as exc:
                if telemetry := get_generation_telemetry():
                    telemetry.fail(exc)
                await lease.release()
                raise

            if isinstance(response, StreamingResponse):
                response.body_iterator = _release_stream(
                    response.body_iterator,
                    lease,
                )
                return response

            await lease.release()
            return response

        @wraps(endpoint)
        async def wrapped(request, http_request=None):
            return await until_disconnected(execute(request), http_request)

        return wrapped

    return decorator


async def _guard_openai_stream(source: AsyncIterator[str]) -> AsyncIterator[str]:
    try:
        async for event in source:
            yield event
    except Exception as exc:
        if telemetry := get_generation_telemetry():
            telemetry.fail(exc)
        log_event(
            logger,
            "stream.failed",
            "Streaming inference failed",
            level=logging.ERROR,
            status_code=exc.status_code if isinstance(exc, HTTPException) else 500,
            error_type=type(exc).__name__,
        )
        payload = {"error": stream_error_payload(exc)}
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"


@app.get("/health")
async def healthcheck():
    return {"status": "ok"}


@app.get("/live", include_in_schema=False)
async def livenesscheck():
    if not await is_triton_live():
        raise HTTPException(503, detail="Triton is not live")
    return {"status": "ok"}


def _required_models_resolvable(models: tuple[str, ...]) -> bool:
    try:
        for model in models:
            registry.resolve(model)
    except (HTTPException, OSError, RuntimeError):
        return False
    return True


@app.get("/ready")
async def readinesscheck():
    try:
        models = json.loads(os.environ.get("GATEWAY_REQUIRED_MODELS", "[]"))
    except json.JSONDecodeError as exc:
        raise HTTPException(503, detail="Invalid GATEWAY_REQUIRED_MODELS configuration") from exc
    if not isinstance(models, list) or any(
        not isinstance(model, str) or not model or model.strip() != model
        or model.startswith("/") or ".." in model.split("/") or "\x00" in model
        for model in models
    ):
        raise HTTPException(503, detail="Invalid GATEWAY_REQUIRED_MODELS configuration")

    try:
        async with asyncio.timeout(_READINESS_TIMEOUT_SECONDS):
            required_models = tuple(dict.fromkeys(models))
            checks: list[Awaitable[bool]] = [
                is_triton_ready(), *(is_triton_model_ready(model) for model in required_models),
            ]
            if required_models:
                checks.append(asyncio.get_running_loop().run_in_executor(
                    _READINESS_FILESYSTEM, _required_models_resolvable, required_models,
                ))
            server_ready, *model_readiness = await asyncio.gather(*checks)
    except TimeoutError as exc:
        raise HTTPException(503, detail="Triton readiness check timed out") from exc
    if not server_ready:
        raise HTTPException(status_code=503, detail="Triton is not ready")
    if not all(model_readiness):
        raise HTTPException(status_code=503, detail="A required model is not ready through the Gateway")
    return {"status": "ok"}


@app.get("/metrics")
async def prometheus_metrics():
    return metrics_response()


async def _catalog_model_ids() -> list[str]:
    ready_models = await list_ready_triton_models()
    model_names = ready_models if ready_models is not None else registry.list_models()
    if audio_models := load_audio_transcription_models():
        model_names = list(dict.fromkeys([*model_names, *audio_models]))
    return model_names


def _model_object(model_id: str) -> dict:
    return {"id": model_id, "object": "model", "created": 0, "owned_by": "triton-openai-gateway"}


@app.get("/v1/models")
async def list_models():
    return {"object": "list", "data": [_model_object(model) for model in await _catalog_model_ids()]}


@app.get("/v1/models/{model_id:path}")
async def retrieve_model(model_id: str):
    if model_id not in await _catalog_model_ids():
        raise ModelNotFound(model_id)
    return _model_object(model_id)


@app.post("/v1/embeddings")
@admitted("embeddings")
async def create_embeddings(request: EmbeddingRequestBody, http_request: Request = None):
    if isinstance(request, EmbeddingsRequest):
        reject_hybrid_options_on_dense_endpoint(request)
    backend = registry.get_backend(request.model)
    if request.lora_name is not None and backend != "vllm_multimodal":
        raise HTTPException(
            status_code=400,
            detail="Embedding LoRA requires the bundled vllm_multimodal backend. "
            "Set backend: \"vllm_multimodal\" in config.pbtxt and configure "
            "enable_lora and multi_lora.json for this model.",
        )
    media = None
    if isinstance(request, MessageEmbeddingsRequest):
        if backend != "vllm_multimodal":
            raise HTTPException(400, "Embedding messages require the bundled vllm_multimodal backend")
        prompt, media = await prepare_message_embedding(
            request, registry.resolve(request.model), registry.get_tokenizer_async,
        )
        model_inputs = [prompt]
    else:
        model_inputs = build_embedding_inputs(request)
        try:
            max_batch_size = int(os.environ.get("GATEWAY_EMBEDDING_MAX_BATCH_SIZE", "256"))
            if max_batch_size < 1:
                raise ValueError
        except ValueError as exc:
            raise HTTPException(500, "Invalid GATEWAY_EMBEDDING_MAX_BATCH_SIZE") from exc
        if len(model_inputs) > max_batch_size:
            raise OpenAIHTTPError(
                400, f"Embedding batch exceeds {max_batch_size} inputs.", param="input",
            )
        if backend in {"vllm", "vllm_multimodal"}:
            tokenizer, _ = await registry.get_tokenizer_async(request.model)
            model_inputs = await run_cpu(tokenize_embedding_inputs, tokenizer, model_inputs)
    encoding_format = request.encoding_format or "float"

    if backend in {"vllm", "vllm_multimodal"}:
        log_event(
            logger,
            "embeddings.routed",
            "Routing embeddings request to vLLM",
            model=request.model,
            backend=backend,
            transport="grpc",
        )
    else:
        log_event(
            logger,
            "embeddings.routed",
            "Routing embeddings request",
            model=request.model,
            backend=backend or "unknown",
            transport="grpc",
        )

    EMBEDDING_BATCH_SIZE.labels(request.model).observe(len(model_inputs))
    async def embed(model_input):
        return await call_triton_embeddings(
            request.model, model_input, request.dimensions, lora_name=request.lora_name,
            **({"media": media} if media is not None else {}),
        )

    results = await run_embedding_batch(model_inputs, embed, EMBEDDING_MAX_CONCURRENCY)
    total_prompt_tokens = sum(item[2] for item in results)
    usage = {
        "prompt_tokens": total_prompt_tokens,
        "total_tokens": total_prompt_tokens,
    }
    observe_generation_usage(usage)
    return await run_cpu(
        render_embedding_response, request.model, results, encoding_format, usage,
    )


@app.post("/v1/embeddings/hybrid", include_in_schema=False)
@app.post("/v1/hybrid_embeddings")
@admitted("embeddings")
async def create_hybrid_embeddings(request: HybridEmbeddingsRequest, http_request: Request = None):
    backend = registry.get_backend(request.model)
    model_path = registry.resolve(request.model)
    settings = load_hybrid_embedding_settings(model_path)
    model_inputs = build_embedding_inputs(request)
    sparse_top_k = validate_hybrid_embedding_request(
        request,
        settings,
        len(model_inputs),
    )

    if backend == "vllm":
        raise HTTPException(
            status_code=400,
            detail=(
                "/v1/hybrid_embeddings is not supported by the stock Triton vLLM "
                "backend; use the bundled vllm_multimodal backend or the BGE-M3 "
                "Python backend"
            ),
        )

    output_types = list(request.output_types)
    encoding_format = request.encoding_format or "float"
    log_event(
        logger,
        "hybrid_embeddings.routed",
        "Routing hybrid embeddings request",
        model=request.model,
        backend=backend or "unknown",
        transport="grpc",
        output_types=output_types,
        sparse_top_k=sparse_top_k,
        input_count=len(model_inputs),
    )
    EMBEDDING_BATCH_SIZE.labels(request.model).observe(len(model_inputs))
    async def embed(model_input):
        return await call_triton_hybrid_embeddings(
            request.model, model_input, request.dimensions, output_types, sparse_top_k,
        )

    results = await run_embedding_batch(model_inputs, embed, EMBEDDING_MAX_CONCURRENCY)
    total_prompt_tokens = sum(item[2] for item in results)
    usage = {
        "prompt_tokens": total_prompt_tokens,
        "total_tokens": total_prompt_tokens,
    }
    observe_generation_usage(usage)
    return await run_cpu(
        render_embedding_response, request.model, results, encoding_format, usage, output_types,
    )


@app.post("/rerank")
@app.post("/v1/rerank")
@app.post("/v2/rerank")
@admitted("rerank")
async def rerank(request: RerankRequest):
    documents = build_rerank_documents(request)
    model_path = registry.resolve(request.model)
    execution = plan_rerank_execution(request, documents, model_path)
    strategy = resolve_rerank_strategy(request, model_path)
    RERANK_STRATEGY_SELECTIONS.labels(
        request.model,
        strategy.name,
        strategy.method,
        strategy.source,
    ).inc()
    log_event(
        logger,
        "rerank.routed",
        "Routing rerank request",
        model=request.model,
        backend=registry.get_backend(request.model) or "unknown",
        transport="http",
        strategy=strategy.name,
        strategy_method=strategy.method,
        strategy_source=strategy.source,
        strategy_version=strategy.version,
        candidate_count=len(documents),
        batch_size=execution.batch_size,
        batch_count=execution.batch_count,
        max_length=execution.max_length,
    )

    scores: list[float] = []
    for document_batch in iter_rerank_batches(documents, execution):
        scores.extend(
            await call_triton_rerank(
                request.model,
                request.query,
                document_batch,
                execution.max_length,
                min(execution.batch_size, len(document_batch)),
                bool(request.normalize),
            )
        )
    return build_rerank_response(
        request,
        documents,
        scores,
        strategy,
        execution,
    )


@app.post("/v1/chat/completions")
async def create_chat_completion(request: ChatCompletionRequest, response: Response = None, http_request: Request = None):
    validate_chat_parameters(request)
    set_request_model(request.model)
    result = await until_disconnected(generate(request), http_request)
    if isinstance(result, GenerationStream):
        include_usage = request.stream_options.include_usage if request.stream_options else None
        return ManagedStreamingResponse(
            _guard_openai_stream(chat_events(result, include_usage=include_usage)),
            media_type="text/event-stream", headers=result.headers,
            close=result.aclose,
        )
    if response is not None:
        response.headers.update(result.headers)
    return result.to_chat()
