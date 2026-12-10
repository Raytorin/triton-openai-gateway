# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

import array
import base64
from dataclasses import dataclass, replace
from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Response

from .batch import run_bounded_batch
from .cpu_work import checkpoint, run_cpu
from .media_preprocessing import (
    VllmMediaProcessingError,
    _positive_int,
    _read_json,
    load_vllm_media_settings,
)
from .metrics import SPARSE_EMBEDDING_SIZE
from .multimodal import (
    MediaPayloads,
    classify_media,
    normalize_message_content,
)
from .prompt import render_chat_prompt
from .schemas import EmbeddingsRequest, HybridEmbeddingsRequest, MessageEmbeddingsRequest
from .triton_client import validate_embedding_media_inputs
from .vllm_media import materialize_native_remote_media


@dataclass(frozen=True)
class HybridEmbeddingSettings:
    enabled: bool = False
    output_types: frozenset[str] = frozenset()
    max_batch_size: int = 32
    default_sparse_top_k: int | None = None
    max_sparse_top_k: int = 8192


_EMBEDDING_MODALITIES = frozenset({"text", "image", "video"})
_EMBEDDING_CONTENT_PARTS = frozenset({"text", "image", "image_url", "video", "video_url"})


@dataclass(frozen=True)
class MultimodalEmbeddingSettings:
    modalities: frozenset[str]
    default_instruction: str = ""
    add_generation_prompt: bool = True


def load_multimodal_embedding_settings(model_path: Path) -> MultimodalEmbeddingSettings:
    config_path = model_path / "gateway.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return MultimodalEmbeddingSettings(frozenset())
    except (OSError, ValueError) as exc:
        raise HTTPException(500, "Unable to read embedding model configuration") from exc

    if not isinstance(config, dict) or not isinstance(config.get("embeddings", {}), dict):
        raise HTTPException(500, "gateway.json embeddings must be an object")
    settings = config.get("embeddings", {}).get("multimodal", {})
    if not isinstance(settings, dict) or type(settings.get("enabled", False)) is not bool:
        raise HTTPException(500, "embeddings.multimodal must be an object with a boolean enabled flag")
    if not settings.get("enabled"):
        return MultimodalEmbeddingSettings(frozenset())

    modalities = settings.get("modalities")
    if (
        not isinstance(modalities, list)
        or not modalities
        or any(not isinstance(kind, str) or kind not in _EMBEDDING_MODALITIES for kind in modalities)
    ):
        raise HTTPException(500, "embeddings.multimodal.modalities must list text, image or video")
    instruction = settings.get("default_instruction", "")
    add_generation_prompt = settings.get("add_generation_prompt", True)
    if not isinstance(instruction, str) or type(add_generation_prompt) is not bool:
        raise HTTPException(
            500, "embeddings.multimodal requires a string instruction and boolean add_generation_prompt",
        )
    return MultimodalEmbeddingSettings(frozenset(modalities), instruction, add_generation_prompt)


def _embedding_message_content(
    content: str | list[dict[str, Any]], *, instruction: bool = False,
) -> str | list[dict[str, Any]]:
    if isinstance(content, list):
        allowed = {"text"} if instruction else _EMBEDDING_CONTENT_PARTS
        for part in content:
            kind = part.get("type")
            if not isinstance(kind, str) or kind not in allowed:
                raise HTTPException(400, "Unsupported embedding message content part")
            if set(part) - {"type", kind}:
                raise HTTPException(400, "Unexpected fields on embedding message content part")
            if kind == "text" and not isinstance(part.get("text"), str):
                raise HTTPException(400, "Embedding message text must be a string")
    return normalize_message_content(content)


def _validate_media_counts(model_path: Path, media: MediaPayloads, image_default: int) -> None:
    max_items = _positive_int(os.environ.get("VLLM_MULTIMODAL_MAX_MEDIA_ITEMS"), 64)
    if len(media.order) > max_items:
        raise HTTPException(413, f"Embedding request allows up to {max_items} media items")
    limits = _read_json(model_path / "model.json").get("limit_mm_per_prompt")
    limits = limits if isinstance(limits, dict) else {}
    for kind, count, default in (
        ("image", len(media.images), image_default), ("video", len(media.videos), max_items),
    ):
        limit = limits.get(kind)
        if isinstance(limit, dict):
            limit = limit.get("count")
        limit = limit if type(limit) is int and limit >= 0 else default
        if count > limit:
            raise HTTPException(400, f"Embedding request allows up to {limit} {kind} items")


async def prepare_message_embedding(
    request: MessageEmbeddingsRequest,
    model_path: Path,
    get_tokenizer,
    *,
    settings: MultimodalEmbeddingSettings | None = None,
) -> tuple[str, MediaPayloads]:
    settings = settings if settings is not None else load_multimodal_embedding_settings(model_path)
    if not settings.modalities:
        raise HTTPException(400, "This model is not configured for embedding messages")
    content = _embedding_message_content(request.messages[-1].content)
    instruction = (
        _embedding_message_content(request.messages[0].content, instruction=True)
        if len(request.messages) == 2 else settings.default_instruction
    )
    conversation = []
    if instruction:
        conversation.append({"role": "system", "content": instruction})
    conversation.append({"role": "user", "content": content})
    conversation, media = await run_cpu(classify_media, conversation)
    has_text = bool(content.strip()) if isinstance(content, str) else any(
        part["type"] == "text" and part["text"].strip() for part in content
    )
    modalities = set(media.order)
    if has_text:
        modalities.add("text")
    if not modalities:
        raise HTTPException(400, "Embedding message content must not be empty")
    if unsupported := modalities - settings.modalities:
        raise HTTPException(400, "Unsupported embedding modalities: " + ", ".join(sorted(unsupported)))

    tokenizer, _ = await get_tokenizer(request.model)
    prompt = await run_cpu(
        render_chat_prompt, tokenizer, conversation, add_generation_prompt=settings.add_generation_prompt,
    )
    if not media.has_any:
        return prompt, media

    media_settings = load_vllm_media_settings(model_path)
    _validate_media_counts(model_path, media, media_settings.image_limit)
    await validate_embedding_media_inputs(request.model, media)
    try:
        media = await materialize_native_remote_media(model_path, media)
    except VllmMediaProcessingError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
    return prompt, replace(media, parameters={
        "image_max_pixels": media_settings.image_max_pixels,
        "video_fps": media_settings.video_fps,
        "video_max_frames": media_settings.video_max_frames,
        "video_max_pixels": media_settings.video_max_pixels,
    })


_HYBRID_REQUEST_FIELDS = frozenset(
    {
        "output_type",
        "output_types",
        "return_sparse",
        "sparse_format",
        "sparse_top_k",
    }
)


def reject_hybrid_options_on_dense_endpoint(request: EmbeddingsRequest) -> None:
    extras = request.model_extra or {}
    hybrid_fields = set(extras) & _HYBRID_REQUEST_FIELDS
    nested_extra_body = extras.get("extra_body")
    if "messages" in extras or (isinstance(nested_extra_body, dict) and "messages" in nested_extra_body):
        raise HTTPException(400, "Specify either input or messages for embeddings")
    if isinstance(nested_extra_body, dict):
        hybrid_fields.update(set(nested_extra_body) & _HYBRID_REQUEST_FIELDS)
    if not hybrid_fields:
        return

    raise HTTPException(
        status_code=400,
        detail=(
            "Sparse embedding options are not supported on /v1/embeddings: "
            + ", ".join(sorted(hybrid_fields))
            + ". Use /v1/hybrid_embeddings through the configured LiteLLM "
            "pass-through route."
        ),
    )


def load_hybrid_embedding_settings(model_path: Path) -> HybridEmbeddingSettings:
    config_path = model_path / "gateway.json"
    modified_ns = config_path.stat().st_mtime_ns if config_path.is_file() else 0
    return _read_hybrid_embedding_settings(str(config_path), modified_ns)


@lru_cache(maxsize=256)
def _read_hybrid_embedding_settings(
    config_path: str,
    modified_ns: int,
) -> HybridEmbeddingSettings:
    del modified_ns
    path = Path(config_path)
    if not path.is_file():
        return HybridEmbeddingSettings()

    try:
        root = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to read hybrid embeddings configuration: {exc}",
        ) from exc

    embeddings = root.get("embeddings") or {}
    if not isinstance(embeddings, dict):
        raise HTTPException(
            status_code=500,
            detail="gateway.json embeddings must be an object",
        )
    hybrid = embeddings.get("hybrid") or {}
    if not isinstance(hybrid, dict):
        raise HTTPException(
            status_code=500,
            detail="gateway.json embeddings.hybrid must be an object",
        )
    if not hybrid:
        return HybridEmbeddingSettings()

    enabled = _config_bool(hybrid, "enabled", False)
    raw_output_types = hybrid.get("output_types", ["dense", "sparse"])
    if not isinstance(raw_output_types, list) or not raw_output_types:
        raise HTTPException(
            status_code=500,
            detail="embeddings.hybrid.output_types must be a non-empty array",
        )
    output_types = frozenset(str(item).strip().lower() for item in raw_output_types)
    unknown = output_types - {"dense", "sparse"}
    if unknown:
        raise HTTPException(
            status_code=500,
            detail=(
                "embeddings.hybrid.output_types contains unsupported values: "
                + ", ".join(sorted(unknown))
            ),
        )

    max_batch_size = _config_positive_int(hybrid, "max_batch_size", 32)
    max_sparse_top_k = _config_positive_int(hybrid, "max_sparse_top_k", 8192)
    default_sparse_top_k = _config_optional_positive_int(
        hybrid,
        "default_sparse_top_k",
    )
    if (
        default_sparse_top_k is not None
        and default_sparse_top_k > max_sparse_top_k
    ):
        raise HTTPException(
            status_code=500,
            detail=(
                "embeddings.hybrid.default_sparse_top_k must not exceed "
                "max_sparse_top_k"
            ),
        )

    return HybridEmbeddingSettings(
        enabled=enabled,
        output_types=output_types,
        max_batch_size=max_batch_size,
        default_sparse_top_k=default_sparse_top_k,
        max_sparse_top_k=max_sparse_top_k,
    )


def validate_hybrid_embedding_request(
    request: HybridEmbeddingsRequest,
    settings: HybridEmbeddingSettings,
    input_count: int,
) -> int | None:
    if not settings.enabled:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{request.model}' is not configured for "
                "/v1/hybrid_embeddings"
            ),
        )

    requested = set(request.output_types)
    unsupported = requested - settings.output_types
    if unsupported:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{request.model}' does not support hybrid embedding output: "
                + ", ".join(sorted(unsupported))
            ),
        )
    if input_count > settings.max_batch_size:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Hybrid embedding batch size {input_count} exceeds configured limit "
                f"{settings.max_batch_size}"
            ),
        )
    if request.dimensions is not None and "dense" not in requested:
        raise HTTPException(
            status_code=400,
            detail="dimensions requires dense output",
        )
    if request.encoding_format not in {None, "float", "base64"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported encoding_format: {request.encoding_format}",
        )
    if request.sparse_top_k is not None and "sparse" not in requested:
        raise HTTPException(
            status_code=400,
            detail="sparse_top_k requires sparse output",
        )

    sparse_top_k = request.sparse_top_k
    if sparse_top_k is None and "sparse" in requested:
        sparse_top_k = settings.default_sparse_top_k
    if sparse_top_k is not None and sparse_top_k > settings.max_sparse_top_k:
        raise HTTPException(
            status_code=400,
            detail=(
                f"sparse_top_k={sparse_top_k} exceeds configured limit "
                f"{settings.max_sparse_top_k}"
            ),
        )
    return sparse_top_k


def _config_bool(config: dict[str, Any], key: str, default: bool) -> bool:
    value = config.get(key, default)
    if not isinstance(value, bool):
        raise HTTPException(
            status_code=500,
            detail=f"embeddings.hybrid.{key} must be a boolean",
        )
    return value


def _config_positive_int(config: dict[str, Any], key: str, default: int) -> int:
    value = _config_optional_positive_int(config, key)
    return default if value is None else value


def _config_optional_positive_int(
    config: dict[str, Any],
    key: str,
) -> int | None:
    value = config.get(key)
    if value is None:
        return None
    if isinstance(value, bool):
        value = None
    try:
        parsed = int(value) if value is not None else 0
    except (TypeError, ValueError):
        parsed = 0
    if parsed <= 0:
        raise HTTPException(
            status_code=500,
            detail=f"embeddings.hybrid.{key} must be a positive integer",
        )
    return parsed


def build_embedding_inputs(request: EmbeddingsRequest) -> list[str | list[int]]:
    model_input = request.input

    if isinstance(model_input, str):
        return [model_input]

    if isinstance(model_input, list):
        if not model_input:
            raise HTTPException(status_code=400, detail="Embedding input must not be empty")

        if isinstance(model_input[0], str):
            return [str(item) for item in model_input]

        if isinstance(model_input[0], int):
            return [model_input]

        if isinstance(model_input[0], list):
            return model_input

    raise HTTPException(status_code=400, detail="Unsupported embeddings input format")


def tokenize_embedding_inputs(tokenizer, model_inputs: list[str | list[int]]) -> list[list[int]]:
    tokenized_inputs: list[list[int]] = []

    for model_input in model_inputs:
        checkpoint()
        if isinstance(model_input, list):
            tokenized_inputs.append(model_input)
            continue

        token_ids = tokenizer.encode(
            model_input,
            add_special_tokens=True,
        )
        tokenized_inputs.append([int(token_id) for token_id in token_ids])

    return tokenized_inputs


def encode_embedding(embedding: list[float], encoding_format: str) -> list[float] | str:
    if encoding_format == "float":
        return embedding
    if encoding_format == "base64":
        return base64.b64encode(array.array("f", embedding).tobytes()).decode("utf-8")

    raise HTTPException(status_code=400, detail=f"Unsupported encoding_format: {encoding_format}")


async def run_embedding_batch(model_inputs, infer, concurrency: int):
    results = await run_bounded_batch(model_inputs, infer, concurrency)
    return [(index, value, tokens) for index, (value, tokens) in enumerate(results)]


def render_embedding_response(model, results, encoding_format, usage, output_types=None) -> Response:
    """Encode one vector at a time in a CPU worker, avoiding FastAPI's full walk.

    A single json.dumps of a large batch holds the GIL for the entire C encoder
    call, even in a thread. Per-item encoding lets other threads run between
    vectors and provides cooperative cancellation points.
    """
    metadata = {
        "object": "list" if output_types is None else "hybrid_embedding.list",
        "model": model,
        "usage": usage,
    }
    if output_types is not None:
        metadata["output_types"] = output_types

    def encode(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")

    parts = [encode(metadata)[:-1], b',"data":[']
    for index, result, _ in results:
        checkpoint()
        item = {"object": "embedding" if output_types is None else "hybrid_embedding", "index": index}
        if output_types is None:
            item["embedding"] = encode_embedding(result, encoding_format)
        else:
            if "dense" in result:
                item["embedding"] = encode_embedding(result["dense"], encoding_format)
            if "sparse" in result:
                item["sparse_embedding"] = result["sparse"]
                SPARSE_EMBEDDING_SIZE.labels(model).observe(len(result["sparse"]["indices"]))
        if index:
            parts.append(b",")
        parts.append(encode(item))
    parts.append(b"]}")
    return Response(b"".join(parts), media_type="application/json")
