# SPDX-License-Identifier: Apache-2.0

"""Public error envelopes shared by the OpenAI-compatible HTTP routes."""

from fastapi import HTTPException


_OPENAI_PATHS = frozenset({
    "/v1/chat/completions", "/v1/embeddings", "/v1/models",
    "/v1/responses", "/responses", "/v1/audio/transcriptions",
    "/v1/pooling", "/v1/systemone",
})


def is_openai_route(path: str) -> bool:
    return path in _OPENAI_PATHS or path.startswith("/v1/models/")


def openai_error(message: str, *, kind: str = "invalid_request_error",
                 param: str | None = None, code: str | None = None) -> dict:
    return {"message": message, "type": kind, "param": param, "code": code}


def inference_error() -> dict:
    return openai_error("Inference request failed.", kind="server_error", code="server_error")


class OpenAIHTTPError(HTTPException):
    """A deliberately public diagnostic for both HTTP and SSE."""

    def __init__(self, status_code: int, message: str, *, kind: str = "invalid_request_error",
                 param: str | None = None, code: str | None = None):
        super().__init__(status_code, message)
        self.error = openai_error(message, kind=kind, param=param, code=code)


class ModelNotFound(OpenAIHTTPError):
    def __init__(self, model: str):
        super().__init__(404, f"Model '{model}' not found", param="model", code="model_not_found")
