# SPDX-License-Identifier: Apache-2.0

"""Structured decisions served by explicitly configured Triton models."""

import base64
from contextlib import aclosing
import json
from math import isfinite
from pathlib import Path
import re
from typing import Annotated, Literal

import numpy as np
from fastapi import APIRouter, Request
from grpc.aio import AioRpcError
from pydantic import BaseModel, ConfigDict, Field, StrictStr, StringConstraints, field_validator
from tritonclient.grpc import InferInput, InferRequestedOutput
from tritonclient.utils import InferenceServerException

from . import triton_client
from .admission import EngineWork
from .cpu_work import run_cpu
from .engine_work import engine_work_scope, estimate_input_tokens
from .generation import admission, registry
from .generation_telemetry import configure_generation_telemetry, get_generation_telemetry
from .generation_types import until_disconnected
from .observability import set_request_model
from .openai_errors import OpenAIHTTPError


router = APIRouter()
NonEmptyText = Annotated[StrictStr, StringConstraints(min_length=1)]
DecisionOperation = Literal["choice", "score", "noul", "ranking"]
_IMAGE_DATA_URL = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,")


class DecisionOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["choice"]
    instructions: NonEmptyText
    criteria: dict[NonEmptyText, NonEmptyText] = Field(min_length=2)


class DecisionRanking(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["ranking"]
    instructions: NonEmptyText
    criteria: dict[NonEmptyText, NonEmptyText] | list[NonEmptyText] = Field(min_length=1)


class DecisionScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["score"]
    instructions: NonEmptyText
    criteria: list[NonEmptyText] = Field(min_length=2)


class DecisionYesNo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["noul"]
    instructions: NonEmptyText
    criteria: dict[Literal["true", "false"], NonEmptyText] | None = None


DecisionQuestion = Annotated[
    DecisionOptions | DecisionRanking | DecisionScore | DecisionYesNo, Field(discriminator="type")
]


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: NonEmptyText
    state: StrictStr
    questions: dict[NonEmptyText, DecisionQuestion] = Field(min_length=1)
    images: list[NonEmptyText] = Field(default_factory=list)

    @field_validator("model")
    @classmethod
    def validate_model_id(cls, value: str) -> str:
        path = Path(value)
        if not value.strip() or path.is_absolute() or ".." in path.parts:
            raise ValueError("Provide a valid decision model ID")
        return value


class DecisionProfile(BaseModel):
    # Adapter options are consumed in the trusted model's backend process.
    model_config = ConfigDict(extra="allow", strict=True)

    enabled: Literal[True]
    adapter: NonEmptyText
    operations: list[DecisionOperation] = Field(min_length=1)
    modalities: list[Literal["text", "image"]] = Field(min_length=1)
    max_questions: int = Field(default=32, ge=1)
    max_options_per_question: int = Field(default=256, ge=2)
    max_images: int = Field(default=1, ge=1)
    max_image_bytes: int = Field(default=8 * 1024 * 1024, ge=1)


def load_decision_profile(model_path: Path) -> DecisionProfile:
    try:
        config = json.loads((model_path / "gateway.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        config = {}
    except (OSError, ValueError) as exc:
        raise OpenAIHTTPError(500, "Invalid decision model configuration.", kind="server_error") from exc
    try:
        settings = config.get("systemone", {})
        if not isinstance(settings, dict):
            raise ValueError("systemone must be an object")
        if settings and type(settings.get("enabled", False)) is not bool:
            raise ValueError("systemone.enabled must be a boolean")
        if settings and settings.get("enabled"):
            return DecisionProfile.model_validate(settings)
    except (AttributeError, ValueError) as exc:
        raise OpenAIHTTPError(500, "Invalid decision model configuration.", kind="server_error") from exc
    raise OpenAIHTTPError(400, "This model is not configured for structured decisions.", param="model")


def _validate_capabilities(payload: DecisionRequest, profile: DecisionProfile) -> None:
    if not payload.state.strip() and not payload.images:
        raise OpenAIHTTPError(400, "Provide text in state or at least one image.", param="state")
    if payload.state.strip() and "text" not in profile.modalities:
        raise OpenAIHTTPError(400, "This decision model does not support text state.", param="state")
    if payload.images and "image" not in profile.modalities:
        raise OpenAIHTTPError(400, "This decision model does not support images.", param="images")
    if len(payload.images) > profile.max_images:
        raise OpenAIHTTPError(400, f"At most {profile.max_images} images are allowed.", param="images")
    if len(payload.questions) > profile.max_questions:
        raise OpenAIHTTPError(400, f"At most {profile.max_questions} questions are allowed.", param="questions")
    for question in payload.questions.values():
        if question.type not in profile.operations:
            raise OpenAIHTTPError(400, f"This model does not support '{question.type}' questions.", param="questions")
        if question.criteria is not None and len(question.criteria) > profile.max_options_per_question:
            raise OpenAIHTTPError(
                400, f"At most {profile.max_options_per_question} options per question are allowed.", param="questions",
            )


def _prepare_input(payload: DecisionRequest, profile: DecisionProfile) -> InferInput:
    remaining_bytes = profile.max_image_bytes
    for image in payload.images:
        data_url = _IMAGE_DATA_URL.match(image)
        encoded = image[data_url.end():] if data_url else image
        if len(encoded) > 4 * ((remaining_bytes + 2) // 3):
            raise OpenAIHTTPError(413, "Decision images exceed the configured byte limit.", param="images")
        try:
            size = len(base64.b64decode(encoded, validate=True))
        except ValueError as exc:
            raise OpenAIHTTPError(400, "Images must be inline base64 or image data URLs.", param="images") from exc
        if not size:
            raise OpenAIHTTPError(400, "Images must not be empty.", param="images")
        remaining_bytes -= size
        if remaining_bytes < 0:
            raise OpenAIHTTPError(413, "Decision images exceed the configured byte limit.", param="images")
    request = payload.model_dump(exclude={"model"}, exclude_none=True)
    encoded = json.dumps(request, ensure_ascii=False).encode("utf-8")
    wire = InferInput("decision_request", [1], "BYTES")
    wire.set_data_from_numpy(np.asarray([encoded], dtype=object))
    return wire


def _finite_number(value: str) -> float:
    result = float(value)
    if not isfinite(result):
        raise ValueError("Non-finite decision result")
    return result


def _is_number(value: object) -> bool:
    return type(value) in {int, float}


def _validate_result(response: bytes, questions: dict[str, DecisionQuestion]) -> dict:
    payload = json.loads(response, parse_float=_finite_number, parse_constant=_finite_number)
    answers = payload.get("answers") if isinstance(payload, dict) else None
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise ValueError("Decision backend did not return the requested question IDs")
    for key, question in questions.items():
        answer = answers[key]
        if not isinstance(answer, dict):
            raise ValueError("Decision backend returned an invalid answer")
        outcome = answer.get(question.type)
        match question.type:
            case "choice":
                valid = isinstance(outcome, str) and outcome in question.criteria
            case "ranking":
                criteria = question.criteria
                ids = set(criteria) if isinstance(criteria, dict) else {str(i) for i in range(len(criteria))}
                valid = (isinstance(outcome, list) and len(outcome) == len(ids)
                         and all(isinstance(item, str) for item in outcome) and set(outcome) == ids)
            case "score":
                valid = _is_number(outcome) and 0 <= outcome <= len(question.criteria) - 1 + 1e-9
            case "noul":
                valid = _is_number(outcome) and 0 <= outcome <= 1
        if not valid:
            raise ValueError("Decision backend returned an invalid outcome")
    return payload


async def call_triton_decision(model: str, wire: InferInput, questions: dict[str, DecisionQuestion]) -> dict:
    names, _ = await triton_client._generation_capabilities(model)
    if "decision_request" not in names:
        raise OpenAIHTTPError(502, "Triton decision input is unavailable for the selected model.", kind="server_error")
    response = None
    try:
        inputs = [wire]
        if "text_input" in names:
            triton_client._append_bytes_input(inputs, "text_input", [b""])
        outputs = [InferRequestedOutput("text_output")]
        async with aclosing(triton_client._stream_grpc_results("systemone", model, inputs, outputs)) as results:
            async for result in results:
                values = result.as_numpy("text_output")
                if values is None:
                    continue
                if response is not None or values.shape != (1,) or not isinstance(values[0], bytes):
                    raise ValueError("Unexpected decision response tensor")
                response = values[0]
        if response is None:
            raise ValueError("Missing decision response")
        return await run_cpu(_validate_result, response, questions)
    except (AioRpcError, InferenceServerException) as exc:
        raise triton_client._triton_grpc_error("Decision inference", exc) from exc
    except ValueError as exc:
        raise OpenAIHTTPError(502, "Triton returned an invalid decision response.", kind="server_error") from exc


@router.post("/v1/systemone")
async def create_decision(payload: DecisionRequest, request: Request):
    set_request_model(payload.model)
    model_path = registry.resolve(payload.model)
    profile = load_decision_profile(model_path)
    _validate_capabilities(payload, profile)
    configure_generation_telemetry(route="systemone", model=payload.model, backend=profile.adapter, transport="grpc")

    async def decide():
        lease = await admission.acquire("systemone", payload.model, model_path)
        try:
            if telemetry := get_generation_telemetry():
                telemetry.admitted(lease.wait_seconds)
            wire = await run_cpu(_prepare_input, payload, profile)
            tokens = estimate_input_tokens(payload.state) * len(payload.questions)
            for question in payload.questions.values():
                tokens += estimate_input_tokens(question.instructions)
                criteria = question.criteria
                if isinstance(criteria, dict):
                    tokens += sum(map(estimate_input_tokens, criteria.values()))
                elif criteria is not None:
                    tokens += sum(map(estimate_input_tokens, criteria))
            work = EngineWork(tokens, sum(map(len, payload.images)))
            with engine_work_scope(payload.model, work):
                return await call_triton_decision(payload.model, wire, payload.questions)
        finally:
            await lease.release()

    result = await until_disconnected(decide(), request)
    return {**result, "model": payload.model}
