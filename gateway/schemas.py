# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field, StrictBool, StrictStr, ValidationInfo, field_validator, model_validator


class ChatMessage(BaseModel):
    role: str
    # OpenAI permits assistant tool-call messages without a content field.
    content: Any | None = None
    refusal: StrictStr | None = None
    phase: Literal["commentary", "final_answer"] | None = None

    model_config = {"extra": "allow"}

    @field_validator("phase")
    @classmethod
    def validate_phase(cls, value, info: ValidationInfo):
        if value is not None and info.data.get("role") != "assistant":
            raise ValueError("Only assistant messages support phase")
        return value


class JsonSchemaResponseFormat(BaseModel):
    name: str
    description: str | None = None
    json_schema: dict[str, Any] = Field(alias="schema")
    strict: bool | None = None

    model_config = {"extra": "forbid", "populate_by_name": True}


class ResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"] = "text"
    json_schema: JsonSchemaResponseFormat | None = None

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def validate_json_schema(self):
        if self.type == "json_schema" and self.json_schema is None:
            raise ValueError(
                "response_format.json_schema is required when type is json_schema"
            )
        return self


class ChatTemplateKwargs(BaseModel):
    enable_thinking: StrictBool | None = None
    preserve_thinking: StrictBool | None = None

    model_config = {"extra": "forbid"}

    @field_validator("enable_thinking", "preserve_thinking", mode="before")
    @classmethod
    def require_boolean(cls, value):
        if type(value) is not bool:
            raise ValueError("Thinking controls must be booleans")
        return value


class ChatStreamOptions(BaseModel):
    include_usage: StrictBool | None = None
    include_obfuscation: StrictBool | None = None

    model_config = {"extra": "forbid"}


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    parallel_tool_calls: StrictBool | None = None
    temperature: float | None = Field(default=0.2, ge=0, le=2, allow_inf_nan=False)
    max_tokens: int | None = Field(default=None, gt=0, strict=True)
    max_completion_tokens: int | None = Field(default=None, gt=0, strict=True)
    top_p: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    top_k: int | None = Field(default=None, ge=-1, strict=True)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    stop: str | list[str] | None = None
    repetition_penalty: float | None = None
    seed: int | None = Field(
        default=None,
        ge=-(2**63),
        le=2**63 - 1,
    )
    response_format: ResponseFormat | None = None
    stream: StrictBool = False
    stream_options: ChatStreamOptions | None = None
    debug: bool = False
    include_reasoning: bool | None = None
    chat_template_kwargs: ChatTemplateKwargs | None = None
    reasoning_effort: StrictStr | None = None
    thinking_token_budget: int | None = Field(default=None, ge=0, strict=True)
    lora_name: str | None = None
    # Client metadata has no sampling semantics.
    metadata: dict[str, str] | None = None
    user: str | None = None
    safety_identifier: str | None = None
    prompt_cache_key: str | None = None
    n: int | None = Field(default=None, ge=1, strict=True)
    logprobs: StrictBool | None = None
    top_logprobs: int | None = Field(default=None, ge=0, le=20, strict=True)
    logit_bias: dict[str, int] | None = None
    functions: list[dict[str, Any]] | None = None
    function_call: Any | None = None
    modalities: list[Literal["text", "audio"]] | None = None
    audio: dict[str, Any] | None = None
    moderation: dict[str, Any] | None = None
    prediction: dict[str, Any] | None = None
    prompt_cache_options: dict[str, Any] | None = None
    prompt_cache_retention: str | None = None
    service_tier: str | None = None
    store: StrictBool | None = None
    verbosity: str | None = None
    web_search_options: dict[str, Any] | None = None

    model_config = {"extra": "forbid"}

    @field_validator("stream", mode="before")
    @classmethod
    def normalize_nullable_stream(cls, value):
        return False if value is None else value

    @field_validator("top_k")
    @classmethod
    def validate_top_k(cls, value):
        if value == 0:
            raise ValueError("top_k must be -1 or a positive integer")
        return value

    @field_validator("stop")
    @classmethod
    def validate_stop(cls, value):
        if value is None or value == []:
            return None
        stops = [value] if isinstance(value, str) else value
        if len(stops) > 4 or any(not item for item in stops):
            raise ValueError("stop accepts up to four nonempty strings")
        return value


TokenId = Annotated[int, Field(strict=True, ge=0)]


class EmbeddingRequestOptions(BaseModel):
    model: str
    dimensions: int | None = Field(default=None, gt=0, strict=True)
    encoding_format: Literal["float", "base64"] | None = "float"
    user: str | None = None
    lora_name: str | None = None


class EmbeddingsRequest(EmbeddingRequestOptions):
    input: str | list[str] | list[TokenId] | list[list[TokenId]]

    model_config = {"extra": "allow"}

    @field_validator("input")
    @classmethod
    def validate_input(cls, value):
        if not value or (isinstance(value, list) and any(
            isinstance(item, (str, list)) and not item for item in value
        )):
            raise ValueError("Embedding input must contain nonempty text or token sequences")
        return value


class EmbeddingMessage(BaseModel):
    role: Literal["system", "user"]
    content: str | list[dict[str, Any]]

    model_config = {"extra": "forbid"}


class MessageEmbeddingsRequest(EmbeddingRequestOptions):
    messages: list[EmbeddingMessage] = Field(min_length=1, max_length=2)

    model_config = {"extra": "forbid"}

    @field_validator("messages")
    @classmethod
    def validate_message_roles(cls, value):
        if [message.role for message in value] not in (["user"], ["system", "user"]):
            raise ValueError("messages must contain one user turn and may start with one system instruction")
        return value


def _select_embedding_request(payload: Any) -> EmbeddingsRequest | MessageEmbeddingsRequest:
    # Validate the selected shape directly so error locations are API fields.
    if isinstance(payload, dict) and "messages" in payload:
        return MessageEmbeddingsRequest.model_validate(payload)
    return EmbeddingsRequest.model_validate(payload)


EmbeddingRequestBody = Annotated[
    EmbeddingsRequest | MessageEmbeddingsRequest, BeforeValidator(_select_embedding_request)
]


class HybridEmbeddingsRequest(EmbeddingsRequest):
    output_types: list[Literal["dense", "sparse"]] = Field(
        default_factory=lambda: ["dense", "sparse"]
    )
    sparse_format: Literal["indices_values"] = "indices_values"
    sparse_top_k: int | None = Field(default=None, ge=1)

    model_config = {"extra": "forbid"}

    @model_validator(mode="before")
    @classmethod
    def normalize_output_type_aliases(cls, value):
        if not isinstance(value, dict):
            return value

        payload = dict(value)
        output_types = payload.get("output_types")
        output_type = payload.pop("output_type", None)
        return_sparse = payload.pop("return_sparse", None)

        if output_types is not None and (
            output_type is not None or return_sparse is not None
        ):
            raise ValueError(
                "Use output_types or the compatibility aliases, not both"
            )

        if output_types is None and output_type is not None:
            normalized = str(output_type).strip().lower()
            aliases = {
                "dense": ["dense"],
                "sparse": ["sparse"],
                "hybrid": ["dense", "sparse"],
            }
            if normalized not in aliases:
                raise ValueError("output_type must be dense, sparse, or hybrid")
            payload["output_types"] = aliases[normalized]
        elif output_types is None and return_sparse is not None:
            if not isinstance(return_sparse, bool):
                raise ValueError("return_sparse must be a boolean")
            payload["output_types"] = (
                ["dense", "sparse"] if return_sparse else ["dense"]
            )

        return payload

    @model_validator(mode="after")
    def validate_output_types(self):
        if not self.output_types:
            raise ValueError("output_types must not be empty")
        self.output_types = list(dict.fromkeys(self.output_types))
        return self


class RerankSelectionRequest(BaseModel):
    strategy: str
    parameters: dict[str, Any] = Field(default_factory=dict)

    model_config = {"extra": "forbid"}


class RerankRequest(BaseModel):
    model: str
    query: str
    documents: list[Any]
    top_n: int | None = None
    return_documents: bool | None = False
    max_length: int | None = None
    batch_size: int | None = None
    normalize: bool | None = True
    selection: RerankSelectionRequest | str | None = None
    custom_top: RerankSelectionRequest | str | None = None

    model_config = {"extra": "allow"}
