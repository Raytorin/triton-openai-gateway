# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

"""Structured decision requests run by a configured native vLLM adapter."""

import asyncio
import json
from collections.abc import Sequence
from contextlib import aclosing
from pathlib import Path

import numpy as np
import triton_python_backend_utils as pb_utils

from .request import RequestBase, _drain_backend_tasks, run_media_preprocessing
from .vision_usage import BuiltMediaPrompt


DECISION_INPUT = "decision_request"
DEFAULT_IO_PROCESSOR_CONCURRENCY = 4
_OPERATIONS = {"choice", "score", "noul", "ranking"}
_MODALITIES = {"text", "image"}


class DecisionInputError(ValueError):
    """A decision request that the configured backend cannot accept."""


def load_decision_settings(model_dir: str | Path) -> dict | None:
    path = Path(model_dir) / "gateway.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(config, dict):
        raise ValueError("gateway.json must contain a JSON object")
    settings = config.get("systemone")
    if settings is None:
        return None
    if not isinstance(settings, dict) or not isinstance(settings.get("enabled", False), bool):
        raise ValueError("gateway.json systemone must be an object with a boolean enabled field")
    if not settings.get("enabled"):
        return None
    for key, allowed in (("operations", _OPERATIONS), ("modalities", _MODALITIES)):
        values = settings.get(key)
        if not isinstance(values, list) or not values or any(
            not isinstance(value, str) or value not in allowed for value in values
        ):
            raise ValueError(f"gateway.json systemone.{key} contains unsupported values")
    adapter = settings.get("adapter")
    if adapter == "io_processor":
        plugin = settings.get("io_processor_plugin")
        if not isinstance(plugin, str) or not plugin.strip():
            raise ValueError("gateway.json systemone.io_processor_plugin is required for the IOProcessor adapter")
        concurrency = settings.get("max_concurrent_prompts", DEFAULT_IO_PROCESSOR_CONCURRENCY)
        if type(concurrency) is not int or not 1 <= concurrency <= 32:
            raise ValueError("gateway.json systemone.max_concurrent_prompts must be an integer from 1 to 32")
    elif adapter == "token_logprobs":
        if set(settings["modalities"]) != {"text"} or "ranking" in settings["operations"]:
            raise ValueError("The token-logprobs adapter supports text choice, score and noul")
    else:
        raise ValueError("gateway.json systemone.adapter must be io_processor or token_logprobs")
    return settings


def load_io_processor(engine, name: str):
    from vllm.plugins.io_processors import get_io_processor

    config = getattr(engine, "vllm_config", None)
    renderer = getattr(engine, "renderer", None)
    if config is None or renderer is None:
        raise RuntimeError("The vLLM engine does not expose the IOProcessor configuration and renderer")
    processor = get_io_processor(config, renderer, plugin_from_init=name)
    if processor is None:
        raise RuntimeError("The configured vLLM IOProcessor is unavailable")
    return processor


def _read_request(raw: bytes | str, settings: dict) -> dict:
    try:
        request = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise DecisionInputError("decision_request must contain a UTF-8 JSON object") from exc
    if not isinstance(request, dict) or set(request) - {"state", "questions", "images"}:
        raise DecisionInputError("decision_request must contain only state, questions and optional images")
    state, questions = request.get("state"), request.get("questions")
    if not isinstance(state, str) or not isinstance(questions, dict) or not questions:
        raise DecisionInputError("decision_request requires text state and a non-empty questions object")
    images = request.get("images", [])
    if not isinstance(images, list) or any(not isinstance(image, str) or not image for image in images):
        raise DecisionInputError("Decision images must be a list of non-empty base64 strings")
    if images and "image" not in settings["modalities"]:
        raise DecisionInputError("This decision model does not support images")
    if not state.strip() and not images:
        raise DecisionInputError("Provide text state or images for the decision")
    if state.strip() and "text" not in settings["modalities"]:
        raise DecisionInputError("This decision model does not support text state")
    for question in questions.values():
        if not isinstance(question, dict) or question.get("type") not in settings["operations"]:
            raise DecisionInputError("This decision model does not support the requested operation")
    return request


def _prepare_io_processor(processor, request: dict, request_id: str, supported_tasks):
    from vllm.exceptions import VLLMValidationError

    try:
        data = processor.parse_data(request)
        raw_prompts = processor.pre_process(prompt=data, request_id=request_id)
        # Some official plugins hand off media using thread-local state.
        params = processor.merge_pooling_params()
    except (ValueError, VLLMValidationError) as exc:
        raise DecisionInputError(str(exc)) from exc
    if params.task is None:
        params.task = "plugin"
    if params.task not in supported_tasks:
        raise RuntimeError(f"The configured IOProcessor requires unsupported native pooling task {params.task}")
    if isinstance(raw_prompts, Sequence) and not isinstance(raw_prompts, (str, bytes)):
        prompts = list(raw_prompts)
    else:
        prompts = [raw_prompts]
    if not prompts or not all(isinstance(prompt, (str, dict)) for prompt in prompts):
        raise RuntimeError("The configured IOProcessor did not prepare valid native prompts")
    return prompts, params


async def evaluate_io_processor(
    engine, processor, request, request_id, supported_tasks, inference_slots, concurrency, prompt_preparer=None,
):
    prompts, params = await run_media_preprocessing(
        _prepare_io_processor, processor, request, request_id, supported_tasks,
    )

    async def encode(prompt, pooling_params, engine_request_id):
        final = None
        async with inference_slots:
            if prompt_preparer is not None:
                prepared = await prompt_preparer(BuiltMediaPrompt(prompt, {}))
                prompt = prepared.prompt
            async with aclosing(engine.encode(prompt, pooling_params, engine_request_id)) as results:
                async for result in results:
                    final = result
        if final is None or not final.finished:
            raise RuntimeError("vLLM did not return a final pooling result for the decision")
        return final

    if len(prompts) == 1:
        outputs = [await encode(prompts[0], params, request_id)]
    else:
        outputs = [None] * len(prompts)
        pending = iter(enumerate(prompts))

        async def worker():
            for index, prompt in pending:
                outputs[index] = await encode(prompt, params.clone(), f"{request_id}:{index}")

        tasks = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(prompts)))]
        batch = asyncio.gather(*tasks)
        try:
            await asyncio.shield(batch)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            try:
                await _drain_backend_tasks(*tasks)
            finally:
                if batch.done() and not batch.cancelled():
                    batch.exception()
    return await run_media_preprocessing(lambda: processor.post_process(outputs, request_id=request_id))


class DecisionRequest(RequestBase):
    def __init__(self, request, engine, settings, processor, supported_tasks, output_dtype, logger, *,
                 inference_slots, prompt_preparer=None):
        super().__init__(request, None, output_dtype, logger)
        self.engine = engine
        self.settings = settings
        self.processor = processor
        self.supported_tasks = supported_tasks
        self.inference_slots = inference_slots
        self.prompt_preparer = prompt_preparer

    def _get_input_tensors(self):
        tensor = pb_utils.get_input_tensor_by_name(self.triton_request, DECISION_INPUT)
        payload = tensor.as_numpy()
        if payload.shape != (1,):
            raise DecisionInputError("decision_request must contain exactly one JSON object")
        return _read_request(payload[0], self.settings)

    async def execute(self):
        payload = self._get_input_tensors()
        if self.settings["adapter"] == "io_processor":
            decision = await evaluate_io_processor(
                self.engine, self.processor, payload, self.id, self.supported_tasks, self.inference_slots,
                self.settings.get("max_concurrent_prompts", DEFAULT_IO_PROCESSOR_CONCURRENCY),
                self.prompt_preparer,
            )
        else:
            from .token_decisions import evaluate_token_decision

            try:
                decision = await evaluate_token_decision(self.engine, payload, self.settings, self.id)
            except ValueError as exc:
                raise DecisionInputError(str(exc)) from exc
        answers = decision.get("answers") if isinstance(decision, dict) else None
        if not isinstance(answers, dict) or set(answers) != set(payload["questions"]):
            raise RuntimeError("The decision adapter did not answer every question")
        yield decision

    def create_response(self, request_output):
        serialized = json.dumps(request_output, ensure_ascii=False, allow_nan=False)
        tensor = pb_utils.Tensor("text_output", np.asarray([serialized], dtype=self.output_dtype))
        return pb_utils.InferenceResponse(output_tensors=[tensor])
