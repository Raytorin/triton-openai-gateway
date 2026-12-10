# SPDX-License-Identifier: Apache-2.0

"""Bounded dense and late-interaction pooling through the native Triton backend."""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import time
from typing import Literal
from uuid import uuid4

import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from .cpu_work import checkpoint, run_cpu
from .embeddings import (
    MultimodalEmbeddingSettings, build_embedding_inputs, prepare_message_embedding, run_embedding_batch,
)
from .generation import admission, registry
from .generation_types import until_disconnected
from .generation_telemetry import configure_generation_telemetry, get_generation_telemetry, observe_generation_usage
from .metrics import EMBEDDING_BATCH_SIZE
from .observability import set_request_model
from .schemas import EmbeddingMessage, EmbeddingsRequest, MessageEmbeddingsRequest, TokenId
from .settings import EMBEDDING_MAX_CONCURRENCY
from .triton_client import call_triton_pooling


router = APIRouter()
PoolingTask = Literal["embed", "token_embed", "plugin"]


class PoolingRequest(BaseModel):
    model: str = Field(min_length=1)
    task: PoolingTask | None = None
    input: str | list[str] | list[TokenId] | list[list[TokenId]] | None = None
    messages: list[EmbeddingMessage] | None = Field(default=None, min_length=1, max_length=2)
    encoding_format: Literal["float"] = "float"

    model_config = {"extra": "forbid"}

    @field_validator("model")
    @classmethod
    def validate_model_id(cls, model: str) -> str:
        if model.startswith("/") or ".." in model.split("/") or "\x00" in model:
            raise ValueError("model must be a registered model ID")
        return model

    @model_validator(mode="after")
    def validate_input_shape(self):
        if (self.input is None) == (self.messages is None):
            raise ValueError("Specify either input or messages for pooling")
        if self.model_fields_set.issuperset({"input", "messages"}):
            raise ValueError("Specify either input or messages for pooling")
        if self.input is not None:
            EmbeddingsRequest.validate_input(self.input)
        else:
            MessageEmbeddingsRequest.validate_message_roles(self.messages)
        return self


class PoolingProfile(BaseModel):
    tasks: set[PoolingTask] = Field(min_length=1)
    modalities: set[Literal["text", "image", "video"]] = Field(
        default_factory=lambda: {"text"}, min_length=1,
    )
    default_task: PoolingTask | None = None
    adapter: Literal["native", "frida"] = "native"
    default_instruction: str = ""
    add_generation_prompt: bool = Field(default=True, strict=True)
    max_batch_size: int = Field(default=16, ge=1, le=64, strict=True)
    max_output_values: int = Field(default=4_000_000, ge=1, le=4_000_000, strict=True)

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def validate_task_settings(self):
        if self.default_task is not None and self.default_task not in self.tasks:
            raise ValueError("default_task must appear in tasks")
        if "plugin" in self.tasks and self.adapter != "frida":
            raise ValueError("plugin output requires the FRIDA adapter")
        return self


def _load_pooling_profile(model_path: Path) -> PoolingProfile:
    try:
        config = json.loads((model_path / "gateway.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        config = {}
    except (OSError, ValueError) as exc:
        raise HTTPException(500, "Unable to read pooling model configuration") from exc
    if not isinstance(config, dict):
        raise HTTPException(500, "gateway.json must be an object")
    if "pooling" not in config:
        raise HTTPException(400, "This model is not configured for /v1/pooling")
    try:
        return PoolingProfile.model_validate(config["pooling"])
    except ValidationError as exc:
        raise HTTPException(500, "Invalid pooling model configuration") from exc


_POOLING_JSON_BLOCK_VALUES = 4096


def _pooling_json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _write_pooling_blocks(body: BytesIO, values, block_length: int) -> None:
    body.write(b"[")
    for start in range(0, len(values), block_length):
        checkpoint()
        if start:
            body.write(b",")
        chunk = values[start : start + block_length]
        if isinstance(chunk, np.ndarray):
            chunk = chunk.tolist()
        body.write(_pooling_json(chunk)[1:-1])
    body.write(b"]")


def _write_pooling_array(body: BytesIO, values) -> None:
    if isinstance(values, np.ndarray):
        width = values.shape[1] if values.ndim == 2 else 1
    else:
        width = len(values[0]) if values and isinstance(values[0], list) else 1

    if width <= _POOLING_JSON_BLOCK_VALUES:
        _write_pooling_blocks(body, values, _POOLING_JSON_BLOCK_VALUES // max(1, width))
        return

    # A wide matrix row can itself exceed the allowed encoding block.
    body.write(b"[")
    for index, row in enumerate(values):
        if index:
            body.write(b",")
        _write_pooling_blocks(body, row, _POOLING_JSON_BLOCK_VALUES)
    body.write(b"]")


def _render_pooling_response(model, task, results, usage) -> Response:
    metadata = {
        "id": "pool-" + uuid4().hex, "object": "list", "created": int(time.time()),
        "model": model, "usage": usage,
    }
    body = BytesIO()
    body.write(_pooling_json(metadata)[:-1])
    body.write(b',"data":[')
    for index, output, _ in results:
        checkpoint()
        if index:
            body.write(b",")
        body.write(_pooling_json({"object": "pooling", "index": index})[:-1])
        fields = output if task == "plugin" else {"data": output}
        for name, values in fields.items():
            body.write(b"," + _pooling_json(name) + b":")
            _write_pooling_array(body, values)
        body.write(b"}")
    body.write(b"]}")
    return Response(body.getvalue(), media_type="application/json")


@router.post("/v1/pooling")
async def create_pooling(request: PoolingRequest, http_request: Request):
    set_request_model(request.model)
    return await until_disconnected(_execute_pooling(request), http_request)


async def _execute_pooling(request: PoolingRequest):
    model_path = registry.resolve(request.model)
    backend = registry.get_backend(request.model)
    if backend != "vllm_multimodal":
        raise HTTPException(400, "Pooling requires the bundled vllm_multimodal backend")
    registry.validate_route(request.model, "embeddings", model_path)

    profile = _load_pooling_profile(model_path)
    task = request.task or profile.default_task
    if task is None and len(profile.tasks) == 1:
        task = next(iter(profile.tasks))
    if task is None:
        raise HTTPException(400, "Select a pooling task for this model")
    if task not in profile.tasks:
        raise HTTPException(400, f"This model is not configured for pooling task {task}")

    lease = await admission.acquire("embeddings", request.model, model_path)
    try:
        configure_generation_telemetry(route="embeddings", model=request.model, backend=backend)
        if telemetry := get_generation_telemetry():
            telemetry.admitted(lease.wait_seconds)
        media = None
        if request.messages is not None:
            message_request = MessageEmbeddingsRequest(model=request.model, messages=request.messages)
            media_settings = MultimodalEmbeddingSettings(
                frozenset(profile.modalities), profile.default_instruction, profile.add_generation_prompt,
            )
            prompt, media = await prepare_message_embedding(
                message_request, model_path, registry.get_tokenizer_async, settings=media_settings,
            )
            model_inputs = [prompt]
        else:
            if "text" not in profile.modalities:
                raise HTTPException(400, "This pooling model does not allow text input")
            model_inputs = build_embedding_inputs(EmbeddingsRequest(model=request.model, input=request.input))
        if len(model_inputs) > profile.max_batch_size:
            raise HTTPException(400, f"Pooling batch exceeds {profile.max_batch_size} inputs")

        EMBEDDING_BATCH_SIZE.labels(request.model).observe(len(model_inputs))
        total_values = 0

        async def infer(model_input):
            nonlocal total_values
            result, tokens, size = await call_triton_pooling(
                request.model, model_input, task,
                adapter=profile.adapter, media=media, max_values=profile.max_output_values,
            )
            total_values += size
            if total_values > profile.max_output_values:
                raise HTTPException(413, "Pooling batch output exceeds the configured value limit")
            return result, tokens

        results = await run_embedding_batch(model_inputs, infer, EMBEDDING_MAX_CONCURRENCY)
        tokens = sum(item[2] for item in results)
        usage = {"prompt_tokens": tokens, "total_tokens": tokens}
        observe_generation_usage(usage)
        return await run_cpu(_render_pooling_response, request.model, task, results, usage)
    finally:
        await lease.release()
