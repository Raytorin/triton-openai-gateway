# Copyright 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Modifications Copyright 2026 Raytorin and Triton OpenAI Gateway contributors.

import asyncio
import gc
import json
import os
import queue
import sys
import threading
import time
import traceback
from collections import Counter
from contextlib import aclosing, asynccontextmanager
from typing import Dict, List

import numpy as np
import triton_python_backend_utils as pb_utils
from vllm.engine.arg_utils import AsyncEngineArgs

from utils.decision_request import (
    DECISION_INPUT,
    DEFAULT_IO_PROCESSOR_CONCURRENCY,
    DecisionInputError,
    DecisionRequest,
    load_decision_settings,
    load_io_processor,
)
from utils.device_config import local_parallel_world_size
from utils.engine_health import StreamProgress
from utils.hybrid_embeddings import load_pooling_model_metadata
from utils.metrics import (
    RequestTokenAccumulator,
    RequestTokenMetrics,
    VllmStatLoggerFactory,
)
from utils.model_recovery import reload_enabled, schedule_reload
from utils.observability import get_triton_request_id, log_event
from utils.pooling_output import POOLING_TENSOR_OUTPUTS, native_pooling_task
from utils.request import EmbedRequest, GenerateRequest
from utils.vision_usage import make_prompt_preparer
from utils.vllm_backend_utils import build_async_engine_client_from_engine_args

_VLLM_ENGINE_ARGS_FILENAME = "model.json"
_MULTI_LORA_ARGS_FILENAME = "multi_lora.json"
_CANCELLATION_POLL_SECONDS = 0.25
_ENGINE_FAILURE_POLL_SECONDS = 1


class _ClientRequestCancelled(Exception):
    pass


class _GenerationCancellation:
    """Watch Triton cancellation independently of vLLM output cadence."""

    def __init__(self, response_sender):
        self._is_cancelled = getattr(response_sender, "is_cancelled", None)
        self.submitted = False
        self._loop = asyncio.get_running_loop()
        self._scope = asyncio.timeout(None)
        self._stopped = asyncio.Event()
        self._inflight_check = None
        self._poller = None

    async def _check_cancelled(self):
        if self._is_cancelled is None:
            return False
        if self._inflight_check is None:
            # Triton waits for a synchronous IPC reply. Use the loop's bounded
            # worker pool, sharing any active check with the submit boundary.
            self._inflight_check = self._loop.run_in_executor(None, self._is_cancelled)
        check = self._inflight_check
        try:
            return await asyncio.shield(check)
        finally:
            if self._inflight_check is check and check.done():
                self._inflight_check = None

    async def start(self):
        if await self._check_cancelled():
            raise _ClientRequestCancelled
        if self._is_cancelled is not None:
            self._poller = asyncio.create_task(self._poll())

    async def before_submit(self):
        # A short preparation can finish between polls. Check once more before
        # the engine sees the request and only then allow a later abort.
        if await self._check_cancelled():
            raise _ClientRequestCancelled
        self.submitted = True

    async def stop(self):
        self._stopped.set()
        if not self._scope.expired():
            self._scope.reschedule(None)
        # A terminal response frees Triton's response factory. Wait for any
        # running check to release its reference before sending that response.
        if self._poller is not None:
            await asyncio.shield(self._poller)
            self._poller = None
        if self._inflight_check is not None:
            await asyncio.shield(self._inflight_check)
            self._inflight_check = None

    async def _poll(self):
        while not self._stopped.is_set():
            try:
                async with asyncio.timeout(_CANCELLATION_POLL_SECONDS):
                    await self._stopped.wait()
                return
            except TimeoutError:
                pass
            if self._stopped.is_set():
                return
            if await self._check_cancelled():
                if not self._stopped.is_set():
                    self._scope.reschedule(self._loop.time())
                return

    @asynccontextmanager
    async def watch(self, source):
        try:
            async with self._scope, aclosing(source):
                try:
                    await self.start()
                    yield source
                finally:
                    await self.stop()
        except TimeoutError as exc:
            if not self._scope.expired():
                raise
            raise _ClientRequestCancelled from exc


class TritonPythonModel:
    @classmethod
    def auto_complete_config(cls, auto_complete_model_config):
        # Add inputs/outputs to the model config.
        cls._auto_complete_inputs_and_outputs(auto_complete_model_config)

        # We need to use decoupled transaction policy for saturating
        # vLLM engine for max throughtput.
        # TODO [DLIS:5233]: Allow asynchronous execution to lift this
        # restriction for cases there is exactly a single response to
        # a single request.
        auto_complete_model_config.set_model_transaction_policy(dict(decoupled=True))

        # Disabling batching in Triton, let vLLM handle the batching on its own.
        auto_complete_model_config.set_max_batch_size(0)

        return auto_complete_model_config

    @staticmethod
    def _auto_complete_inputs_and_outputs(auto_complete_model_config):
        # Inputs expected by the backend.
        inputs = [
            # TODO: Support array input
            {"name": "text_input", "data_type": "TYPE_STRING", "dims": [1]},
            {
                "name": "image",
                "data_type": "TYPE_STRING",
                "dims": [-1],  # can be multiple images as separate elements
                "optional": True,
            },
            {
                "name": "video",
                "data_type": "TYPE_STRING",
                "dims": [-1],
                "optional": True,
            },
            {
                "name": "audio",
                "data_type": "TYPE_STRING",
                "dims": [-1],
                "optional": True,
            },
            {
                "name": "pdf",
                "data_type": "TYPE_STRING",
                "dims": [-1],
                "optional": True,
            },
            {
                "name": "media_parameters",
                "data_type": "TYPE_STRING",
                "dims": [1],
                "optional": True,
            },
            {
                "name": "stream",
                "data_type": "TYPE_BOOL",
                "dims": [1],
                "optional": True,
            },
            {
                "name": "sampling_parameters",
                "data_type": "TYPE_STRING",
                "dims": [1],
                "optional": True,
            },
            {
                "name": "exclude_input_in_output",
                "data_type": "TYPE_BOOL",
                "dims": [1],
                "optional": True,
            },
            {
                "name": "return_finish_reason",
                "data_type": "TYPE_BOOL",
                "dims": [1],
                "optional": True,
            },
            {
                "name": "return_generation_metadata",
                "data_type": "TYPE_BOOL",
                "dims": [1],
                "optional": True,
            },
            {
                "name": "return_cumulative_logprob",
                "data_type": "TYPE_BOOL",
                "dims": [1],
                "optional": True,
            },
            {
                "name": "return_logprobs",
                "data_type": "TYPE_BOOL",
                "dims": [1],
                "optional": True,
            },
            {
                "name": "return_num_input_tokens",
                "data_type": "TYPE_BOOL",
                "dims": [1],
                "optional": True,
            },
            {
                "name": "return_num_output_tokens",
                "data_type": "TYPE_BOOL",
                "dims": [1],
                "optional": True,
            },
            # Tentative input reserved for embedding requests in OpenAI-compatible frontend. Subject to change in the future.
            # WARN: Triton client should never set this input. It is reserved for embedding requests in OpenAI-compatible frontend.
            {
                "name": "embedding_request",
                "data_type": "TYPE_STRING",
                "dims": [1],
                "optional": True,
            },
            {
                "name": DECISION_INPUT,
                "data_type": "TYPE_STRING",
                "dims": [1],
                "optional": True,
            },
        ]
        # Outputs expected by the backend.
        outputs = [
            {"name": "text_output", "data_type": "TYPE_STRING", "dims": [-1]},
            {"name": "finish_reason", "data_type": "TYPE_STRING", "dims": [-1]},
            {"name": "generation_metadata", "data_type": "TYPE_STRING", "dims": [1]},
            {"name": "cumulative_logprob", "data_type": "TYPE_FP32", "dims": [-1]},
            {"name": "logprobs", "data_type": "TYPE_STRING", "dims": [-1]},
            {"name": "num_input_tokens", "data_type": "TYPE_UINT32", "dims": [1]},
            {"name": "num_output_tokens", "data_type": "TYPE_UINT32", "dims": [-1]},
            {"name": POOLING_TENSOR_OUTPUTS["dense"], "data_type": "TYPE_FP32", "dims": [-1]},
            {"name": POOLING_TENSOR_OUTPUTS["multivector"], "data_type": "TYPE_FP32", "dims": [-1, -1]},
        ]

        # Collect input and output names from the provided model config.
        config = auto_complete_model_config.as_dict()
        input_names = []
        output_names = []
        for input in config["input"]:
            input_names.append(input["name"])
        for output in config["output"]:
            output_names.append(output["name"])

        # Add missing inputs and outputs to the model config.
        for input in inputs:
            if input["name"] not in input_names:
                auto_complete_model_config.add_input(input)
        for output in outputs:
            if output["name"] not in output_names:
                auto_complete_model_config.add_output(output)

    def initialize(self, args):
        self.args = args
        self.logger = pb_utils.Logger
        self.model_config = json.loads(args["model_config"])
        output_config = pb_utils.get_output_config_by_name(
            self.model_config, "text_output"
        )
        self.output_dtype = pb_utils.triton_string_to_numpy(output_config["data_type"])
        log_event(
            self.logger,
            "backend.initializing",
            model=args.get("model_name"),
            model_version=args.get("model_version"),
            instance_kind=args.get("model_instance_kind"),
            instance_device=args.get("model_instance_device_id"),
        )

        # Setup vLLM engine health check
        self._enable_health_check = self._get_bool_config_param(
            "ENABLE_VLLM_HEALTH_CHECK"
        )
        self._is_healthy = False
        self._engine_health_lock = threading.Lock()
        model_name = self.model_config["name"]
        self._reload_on_engine_failure = reload_enabled(model_name)
        self._engine_reload_requested = False
        parameter = "VLLM_STREAM_STALL_WARNING_SECONDS"
        try:
            warning_seconds = int(self._get_string_config_param(parameter) or "60")
            if warning_seconds < 0:
                raise ValueError
        except ValueError:
            raise ValueError(f"{parameter} must be a nonnegative integer") from None
        self._stream_progress = StreamProgress(warning_seconds)
        self._stream_stall_timer = None

        # Initialize engine arguments
        # TODO: Move this into _init_engine(), after moving check metrics enabled.
        self._init_engine_args()
        self._init_decision_profile()

        # Check if metrics are enabled. The ZMQ process cannot be used when metrics are
        # enabled.
        # TODO: Move the check into _setup_metrics().
        metrics_param = self._get_string_config_param("REPORT_CUSTOM_METRICS")
        metrics_requested = (
            metrics_param.lower() == "true"
            if metrics_param
            else os.environ.get(
                "VLLM_MULTIMODAL_REPORT_CUSTOM_METRICS",
                "true",
            ).lower() in {"1", "true", "yes"}
        )
        self._enable_metrics = (
            metrics_requested and not self._aync_engine_args.disable_log_stats
        )

        # Setup vLLM metrics
        self._setup_metrics()

        # The Unified launcher loads this module before backend imports.
        diagnostics = sys.modules.get("vllm_engine_diagnostics")
        if diagnostics is not None:
            diagnostics.start_session(model_name)
        elif os.environ.get("TRITON_VLLM_STACK_DIR"):
            log_event(self.logger, "backend.stack_diagnostics_unavailable", level="warning",
                      model=model_name)

        self._init_engine()

        # Starting the response thread. It allows vLLM to keep making progress while
        # response sender(s) are sending responses to server frontend.
        response_queue_size = max(
            int(os.environ.get("VLLM_MULTIMODAL_RESPONSE_QUEUE_SIZE", "256")),
            1,
        )
        self._response_queue = queue.Queue(maxsize=response_queue_size)
        self._response_thread = threading.Thread(target=self._response_loop)
        self._response_thread.start()
        self._is_healthy = True
        if self._reload_on_engine_failure:
            try:
                self._event_loop.call_soon_threadsafe(
                    lambda: asyncio.create_task(self._observe_engine_failure())
                )
            except RuntimeError:
                self._is_healthy = False
                log_event(self.logger, "backend.engine_observer_unavailable", level="error",
                          model=model_name)
                return
        if diagnostics is not None:
            diagnostics.mark_session_ready()
        log_event(
            self.logger,
            "backend.ready",
            model=args.get("model_name"),
            supported_tasks=sorted(str(task) for task in self.supported_tasks),
        )

    def _load_engine_config(self, engine_args_filepath):
        with open(engine_args_filepath) as file:
            return json.load(file)

    def _init_decision_profile(self):
        self.decision_settings = load_decision_settings(pb_utils.get_model_dir())
        self._decision_io_processor = None
        self._decision_inference_slots = None
        if (
            self.decision_settings
            and self.decision_settings["adapter"] == "io_processor"
            and self.vllm_engine_config.get("io_processor_plugin") != self.decision_settings["io_processor_plugin"]
        ):
            raise ValueError("model.json and gateway.json must select the same decision IOProcessor plugin")

    def _init_engine_args(self):
        # Currently, Triton needs to use decoupled policy for asynchronously
        # forwarding requests to vLLM engine, so assert it.
        self.using_decoupled = pb_utils.using_decoupled_model_transaction_policy(
            self.model_config
        )
        assert (
            self.using_decoupled
        ), "vLLM Triton backend must be configured to use decoupled model transaction policy"

        engine_args_filepath = os.path.join(
            pb_utils.get_model_dir(), _VLLM_ENGINE_ARGS_FILENAME
        )
        assert os.path.isfile(
            engine_args_filepath
        ), f"'{_VLLM_ENGINE_ARGS_FILENAME}' containing vllm engine args must be provided in '{pb_utils.get_model_dir()}'"
        self.vllm_engine_config = self._load_engine_config(engine_args_filepath)
        self.pooling_model_metadata = load_pooling_model_metadata(
            self.vllm_engine_config,
            model_dir=pb_utils.get_model_dir(),
        )

        # Validate device and multi-processing settings are currently set based on model/configs.
        self._validate_device_config()

        # Check for LoRA config and set it up if enabled
        self._setup_lora()

        # Create an AsyncEngineArgs from the config from JSON
        self._aync_engine_args = AsyncEngineArgs(**self.vllm_engine_config)

    def _init_engine(self):
        # Run the engine in a separate thread running the AsyncIO event loop.
        self._llm_engine = None
        self._llm_engine_start_cv = threading.Condition()
        self._llm_engine_shutdown_event = asyncio.Event()
        self._event_thread = threading.Thread(
            target=asyncio.run, args=(self._run_llm_engine(),)
        )
        self._event_thread.start()
        with self._llm_engine_start_cv:
            while self._llm_engine is None:
                self._llm_engine_start_cv.wait()

        # The 'threading.Thread()' will not raise the exception here should the engine
        # failed to start, so the exception is passed back via the engine variable.
        if isinstance(self._llm_engine, Exception):
            e = self._llm_engine
            log_event(
                self.logger,
                "backend.start_failed",
                level="error",
                model=self.args.get("model_name", ""),
                error_type=type(e).__name__,
                error=str(e),
            )
            if self._event_thread is not None:
                self._event_thread.join()
                self._event_thread = None
            raise e

    async def _run_llm_engine(self):
        # Counter to keep track of ongoing request counts.
        self._ongoing_request_count = 0

        try:
            # Start the vLLM engine. The engine lives for the scope of this with
            # statement.
            # TODO: Metrics should work with ZMQ enabled.
            async with build_async_engine_client_from_engine_args(
                engine_args=self._aync_engine_args,
                logger=self.logger,
                disable_frontend_multiprocessing=self._enable_metrics,
                stat_loggers=self._vllm_metrics,
            ) as engine:
                # Capture the engine event loop and make it visible to other threads.
                self._event_loop = asyncio.get_running_loop()
                self.supported_tasks = await engine.get_supported_tasks()
                if self.decision_settings:
                    if self.decision_settings["adapter"] == "io_processor":
                        from vllm.tasks import POOLING_TASKS

                        if not set(self.supported_tasks).intersection(POOLING_TASKS):
                            raise RuntimeError("The configured decision IOProcessor requires a vLLM pooling model")
                        self._decision_io_processor = await asyncio.to_thread(
                            load_io_processor, engine, self.decision_settings["io_processor_plugin"],
                        )
                        self._decision_inference_slots = asyncio.Semaphore(
                            self.decision_settings.get("max_concurrent_prompts", DEFAULT_IO_PROCESSOR_CONCURRENCY),
                        )
                    elif "generate" not in self.supported_tasks:
                        raise RuntimeError("The token-logprobs decision adapter requires a vLLM generation model")

                # Signal the engine is started and make it visible to other threads.
                with self._llm_engine_start_cv:
                    self._llm_engine = engine
                    self._llm_engine_start_cv.notify_all()

                # Wait for the engine shutdown signal.
                await self._llm_engine_shutdown_event.wait()

                # Wait for the ongoing requests to complete.
                while self._ongoing_request_count > 0:
                    log_event(
                        self.logger,
                        "backend.shutdown_waiting",
                        model=self.args.get("model_name", ""),
                        ongoing_requests=self._ongoing_request_count,
                    )
                    await asyncio.sleep(1)

                # Cancel all tasks in the event loop.
                for task in asyncio.all_tasks(loop=self._event_loop):
                    if task is not asyncio.current_task():
                        task.cancel()
        except Exception as e:
            # Signal and pass the exception back via the engine variable if the engine
            # failed to start. If the engine has started, re-raise the exception.
            with self._llm_engine_start_cv:
                if self._llm_engine is None:
                    self._llm_engine = e
                    self._llm_engine_start_cv.notify_all()
                    return
            raise e
        finally:
            self._is_healthy = False

        self._llm_engine = None
        log_event(
            self.logger,
            "backend.shutdown_completed",
            model=self.args.get("model_name", ""),
        )

    def _validate_device_config(self):
        triton_kind = self.args["model_instance_kind"]
        triton_device_id = int(self.args["model_instance_device_id"])
        triton_instance = f"{self.args['model_name']}_{triton_device_id}"

        tp_size, pp_size, local_dp_size, world_size = local_parallel_world_size(
            self.vllm_engine_config
        )

        if triton_kind == "GPU":
            # Triton's current definition of KIND_GPU makes assumptions that
            # models only use a single GPU. For multi-GPU models, the recommendation
            # is to specify KIND_MODEL to acknowledge that the model will take control
            # of the devices made available to it.
            if world_size > 1:
                raise ValueError(
                    "KIND_GPU is currently for single-GPU models, please specify KIND_MODEL "
                    "in the model's config.pbtxt for multi-GPU models"
                )

            # If KIND_GPU is specified, specify the device ID assigned by Triton to ensure that
            # multiple model instances do not oversubscribe the same default device.
            if triton_device_id >= 0:
                log_event(
                    self.logger,
                    "backend.device_pinned",
                    model=self.args.get("model_name", ""),
                    instance=triton_instance,
                    instance_kind="GPU",
                    cuda_visible_devices=str(triton_device_id),
                )
                # vLLM doesn't currently (v0.20.1) expose device selection in the APIs
                os.environ["CUDA_VISIBLE_DEVICES"] = str(triton_device_id)

        elif triton_kind == "MODEL":
            # KIND_MODEL defers device placement to the backend/engine.
            # If the user provides a GPU_DEVICE_IDS parameter, pin this
            # instance to those specific GPUs via CUDA_VISIBLE_DEVICES.
            gpu_device_ids = self._get_string_config_param("GPU_DEVICE_IDS")
            if gpu_device_ids:
                try:
                    gpu_ids = [int(x.strip()) for x in gpu_device_ids.split(",")]
                except ValueError:
                    raise ValueError(
                        f"Invalid value for GPU_DEVICE_IDS: '{gpu_device_ids}'. "
                        f"Expected a comma-separated list of integer GPU IDs (e.g., '0,1,2')."
                    )

                negative_ids = [gpu_id for gpu_id in gpu_ids if gpu_id < 0]
                if negative_ids:
                    raise ValueError(
                        f"GPU_DEVICE_IDS contains invalid GPU ID(s): {negative_ids}. "
                        f"GPU IDs must be non-negative integers."
                    )

                duplicates = [
                    gpu_id for gpu_id, count in Counter(gpu_ids).items() if count > 1
                ]
                if duplicates:
                    raise ValueError(f"Duplicate GPU_DEVICE_IDS: {sorted(duplicates)}")

                if world_size > 1 and len(gpu_ids) != world_size:
                    raise ValueError(
                        f"The number of GPU IDs specified in GPU_DEVICE_IDS "
                        f"parameter must match the total parallelism world size "
                        f"(tensor_parallel_size({tp_size}) * pipeline_parallel_size({pp_size}) "
                        f"* local_data_parallel_size({local_dp_size}) = {world_size})."
                    )

                cuda_visible = ",".join(str(gpu_id) for gpu_id in gpu_ids)
                log_event(
                    self.logger,
                    "backend.device_pinned",
                    model=self.args.get("model_name", ""),
                    instance=triton_instance,
                    instance_kind="MODEL",
                    cuda_visible_devices=cuda_visible,
                )
                os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible

    def _setup_lora(self):
        self.enable_lora = False

        # Check if `enable_lora` field is in the `model.json`,
        # and if it is, read its contents, which can be string or bool.
        if (
            "enable_lora" in self.vllm_engine_config.keys()
            and str(self.vllm_engine_config["enable_lora"]).lower() == "true"
        ):
            # create Triton LoRA weights repository
            multi_lora_args_filepath = os.path.join(
                pb_utils.get_model_dir(), _MULTI_LORA_ARGS_FILENAME
            )
            try:
                with open(multi_lora_args_filepath) as lora_file:
                    lora_repository: Dict[str, str] = json.load(lora_file)
                self.lora_repository = lora_repository
                self.supported_loras: List[str] = list(self.lora_repository.keys())
                self.enable_lora = True
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"Triton backend cannot find {multi_lora_args_filepath}."
                )

    def _setup_metrics(self):
        self._vllm_metrics = []
        self._request_token_metrics = None
        # TODO: Do not read metrics directly from the vLLM engine, read from prometheus
        #       client to allow the use of ZMQ process when metrics are enabled. See
        #       https://github.com/vllm-project/vllm/blob/v0.6.3.post1/vllm/entrypoints/openai/api_server.py#L222-L245
        if self._enable_metrics:
            try:
                labels = {
                    "model": self.args["model_name"],
                    "version": self.args["model_version"],
                }
                # Add vLLM custom metrics
                factory = VllmStatLoggerFactory(labels, self.logger)
                self._vllm_metrics.append(factory)
                # vLLM's internal IterationStats API changes between releases.
                # Keep request-level counters as a stable fallback for dashboards.
                self._request_token_metrics = RequestTokenMetrics(labels)
            except pb_utils.TritonModelException as e:
                if "metrics not supported" in str(e):
                    # Metrics are disabled at the server
                    log_event(
                        self.logger,
                        "backend.metrics_unavailable",
                        level="warning",
                        model=self.args.get("model_name", ""),
                    )
                else:
                    raise e

    def _get_bool_config_param(self, param_name: str) -> bool:
        return (param_name in self.model_config["parameters"]) and (
            self.model_config["parameters"][param_name]["string_value"].lower()
            == "true"
        )

    def _get_string_config_param(self, param_name: str) -> str:
        params = self.model_config.get("parameters", {})
        if param_name in params:
            return params[param_name].get("string_value", "")
        return ""

    def _response_loop(self):
        while True:
            item = self._response_queue.get()
            # To signal shutdown a None item will be added to the queue.
            if item is None:
                break
            response_sender, response, response_flag = item
            try:
                response_sender.send(response, response_flag)
            except Exception as e:
                log_event(
                    self.logger,
                    "request.response_send_failed",
                    level="error",
                    model=self.args.get("model_name", ""),
                    error_type=type(e).__name__,
                    error=str(e),
                    traceback=traceback.format_exc(),
                )
            finally:
                if response_flag == pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL:
                    self._ongoing_request_count -= 1

    async def _enqueue_response(self, item):
        while True:
            try:
                self._response_queue.put_nowait(item)
                return
            except queue.Full:
                # Backpressure response production instead of allowing an
                # unbounded Python queue to consume host memory.
                await asyncio.sleep(0.001)

    def respond_error(self, request, error_message, triton_error):
        output_tensor = pb_utils.Tensor(
            "text_output",
            np.asarray([error_message], dtype=self.output_dtype),
        )
        response = pb_utils.InferenceResponse(
            output_tensors=[output_tensor], error=triton_error
        )
        response_sender = request.get_response_sender()
        response_sender.send(
            response, flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL
        )

    def _validate_request_task_name(self, request):
        embedding_request = pb_utils.get_input_tensor_by_name(
            request, "embedding_request"
        )
        decision = pb_utils.get_input_tensor_by_name(request, DECISION_INPUT)
        if decision is not None:
            text_input = pb_utils.get_input_tensor_by_name(request, "text_input")
            stream = pb_utils.get_input_tensor_by_name(request, "stream")
            nonempty_text = text_input is not None and text_input.as_numpy().tolist() not in ([b""], [""])
            streaming = stream is not None and stream.as_numpy().tolist() != [False]
            extra_tensors = any(
                pb_utils.get_input_tensor_by_name(request, name) is not None
                for name in ("sampling_parameters", "image", "video", "audio", "pdf", "media_parameters")
            )
            if embedding_request is not None or extra_tensors or nonempty_text or streaming:
                raise DecisionInputError("decision_request cannot be combined with embedding, generation or media tensors")
            if not getattr(self, "decision_settings", None):
                raise DecisionInputError("This model does not support decisions")
            return "decision"
        if embedding_request is None:
            request_task_name = "generate"
        else:
            request_task_name = native_pooling_task(json.loads(embedding_request.as_numpy()[0]))

        if request_task_name not in self.supported_tasks:
            raise ValueError(
                f"Model {self.args['model_name']} does not support '{request_task_name}' request"
            )

        return request_task_name

    def is_ready(self):
        """Answer Triton with local lifecycle state and vLLM's cached failure flag."""
        engine = getattr(self, "_llm_engine", None)
        return (
            getattr(self, "_is_healthy", False)
            and engine is not None
            and not self._llm_engine_shutdown_event.is_set()
            and not getattr(engine, "errored", False)
        )

    def execute(self, requests):
        if not self.is_ready():
            engine = getattr(self, "_llm_engine", None)
            if getattr(engine, "errored", False):
                self._mark_engine_unhealthy()
            self._respond_unavailable(requests)
            return None
        if self._enable_health_check and not self._check_health(requests):
            return None
        for request in requests:
            request = self._verify_loras(request)
            if request is not None:
                assert (
                    self._llm_engine_shutdown_event.is_set() is False
                ), "Cannot create tasks after shutdown has been requested"
                coro = self._infer(request)
                asyncio.run_coroutine_threadsafe(coro, self._event_loop)
        return None

    async def _abort_request(self, request):
        details = dict(
            level="warning",
            model=self.args.get("model_name", ""),
            request_id=request.request_id,
            engine_request_id=request.id,
        )
        log_event(self.logger, "request.cancelling", **details)
        await self._llm_engine.abort(request.id)
        log_event(self.logger, "request.cancelled", **details)

    async def _infer(self, request):
        started_at = time.monotonic()
        first_output_at = None
        request_status = "success"
        request_task_name = "unknown"
        request_id = get_triton_request_id(request)
        engine_request_id = ""
        stream = False
        waiting_for_output = False
        response_sender = request.get_response_sender()
        self._ongoing_request_count += 1
        decrement_ongoing_request_count = True
        token_accumulator = RequestTokenAccumulator()
        cancellation = _GenerationCancellation(response_sender)

        try:
            request_task_name = self._validate_request_task_name(request)
            if request_task_name == "generate":
                if self.enable_lora:
                    request = GenerateRequest(
                        request,
                        self._llm_engine.generate,
                        self.output_dtype,
                        self.logger,
                        self.lora_repository,
                        self.supported_loras,
                        model_name=self.args.get("model_name", ""),
                        prompt_preparer=make_prompt_preparer(self._llm_engine),
                        before_submit=cancellation.before_submit,
                    )
                else:
                    request = GenerateRequest(
                        request,
                        self._llm_engine.generate,
                        self.output_dtype,
                        self.logger,
                        model_name=self.args.get("model_name", ""),
                        prompt_preparer=make_prompt_preparer(self._llm_engine),
                        before_submit=cancellation.before_submit,
                    )
            elif request_task_name in {"embed", "token_embed"}:
                request = EmbedRequest(
                    request,
                    self._llm_engine.encode,
                    self.output_dtype,
                    self.logger,
                    model_name=self.args.get("model_name", ""),
                    pooling_model_metadata=self.pooling_model_metadata,
                    lora_repository=getattr(self, "lora_repository", None),
                    supported_loras=getattr(self, "supported_loras", None),
                    prompt_preparer=make_prompt_preparer(self._llm_engine),
                    engine_config=getattr(self._llm_engine, "vllm_config", None),
                    before_submit=cancellation.before_submit,
                )
            elif request_task_name == "decision":
                request = DecisionRequest(
                    request, self._llm_engine, self.decision_settings, self._decision_io_processor,
                    self.supported_tasks, self.output_dtype, self.logger,
                    inference_slots=self._decision_inference_slots,
                    prompt_preparer=make_prompt_preparer(self._llm_engine),
                )
            else:
                raise ValueError(
                    f"VLLM backend does not support '{request_task_name}' request"
                )

            request_id = request.request_id
            engine_request_id = request.id
            warn_on_stream_stall = (
                request_task_name == "generate"
                and self._stream_progress.warning_seconds > 0
            )

            request_output_state = {}
            async with cancellation.watch(request.execute()) as response_iterator:
                async for request_output in response_iterator:
                    stream = bool(request.stream)
                    watch_progress = stream and warn_on_stream_stall
                    if waiting_for_output:
                        self._stream_progress.ended_waiting()
                        waiting_for_output = False
                    if watch_progress:
                        self._stream_progress.observed_output(time.monotonic())
                    if first_output_at is None:
                        first_output_at = time.monotonic()
                    token_accumulator.observe(request_output)
                    if request_task_name != "decision" and getattr(request_output, "finished", False):
                        await cancellation.stop()

                    if stream:
                        response = request.create_response(
                            request_output,
                            request_output_state,
                            prepend_input=False,
                        )
                        flags = 0
                        if request_output.finished:
                            flags = pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL
                        await self._enqueue_response((response_sender, response, flags))
                        if flags:
                            decrement_ongoing_request_count = False
                        if watch_progress and not request_output.finished:
                            self._stream_progress.started_waiting(time.monotonic())
                            waiting_for_output = True
                            self._schedule_stream_stall_check()

            # Send the last response which contains all the outputs if not streaming.
            if not request.stream:
                if request_task_name == "generate":
                    response = request.create_response(
                        request_output=request_output,
                        request_output_state={},
                        prepend_input=request.prepend_input,
                    )
                else:
                    response = request.create_response(
                        request_output=request_output,
                    )
                response_sender.send(
                    response, flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL
                )

        except DecisionInputError as exc:
            request_status = "error"
            message = str(exc)
            triton_request = getattr(request, "triton_request", request)
            self.respond_error(triton_request, message, pb_utils.TritonError(message, pb_utils.TritonError.INVALID_ARG))

        except _ClientRequestCancelled:
            request_status = "cancelled"
            stream = bool(request.stream)
            try:
                # Decision adapters drain or cancel their own native engine rows.
                if cancellation.submitted:
                    await self._abort_request(request)
            finally:
                response = pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(
                        message="Request was cancelled",
                        code=pb_utils.TritonError.CANCELLED,
                    )
                )
                flags = pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL
                if stream:
                    await self._enqueue_response((response_sender, response, flags))
                    decrement_ongoing_request_count = False
                else:
                    response_sender.send(response, flags=flags)

        except Exception as e:
            request_status = "error"
            log_event(
                self.logger,
                "request.failed",
                level="error",
                model=self.args.get("model_name", ""),
                request_id=request_id,
                error_type=type(e).__name__,
                error=str(e),
                traceback=traceback.format_exc(),
            )
            error = pb_utils.TritonError(f"Error generating stream: {e}")
            text_output_tensor = pb_utils.Tensor(
                "text_output", np.asarray(["N/A"], dtype=self.output_dtype)
            )
            response = pb_utils.InferenceResponse(
                output_tensors=[text_output_tensor], error=error
            )
            response_sender.send(
                response, flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL
            )
            raise e

        finally:
            if waiting_for_output:
                self._stream_progress.ended_waiting()
            if self._request_token_metrics is not None:
                self._request_token_metrics.increment(
                    token_accumulator.prompt_tokens,
                    token_accumulator.generation_tokens,
                )
            finished_at = time.monotonic()
            log_event(
                self.logger,
                "request.telemetry_completed",
                level=(
                    "error"
                    if request_status == "error"
                    else "warning" if request_status == "cancelled" else "info"
                ),
                model=self.args.get("model_name", ""),
                request_id=request_id,
                engine_request_id=engine_request_id,
                task=request_task_name,
                stream=stream,
                status=request_status,
                duration_ms=round((finished_at - started_at) * 1000, 3),
                first_output_ms=(
                    round((first_output_at - started_at) * 1000, 3)
                    if first_output_at is not None
                    else None
                ),
                prompt_tokens=token_accumulator.prompt_tokens,
                generation_tokens=token_accumulator.generation_tokens,
            )
            if decrement_ongoing_request_count:
                self._ongoing_request_count -= 1

    def _verify_loras(self, request):
        # We will check if the requested lora exists here, if not we will send a
        # response with `LoRA not found` information. In this way we may avoid
        # further processing.
        if pb_utils.get_input_tensor_by_name(request, DECISION_INPUT) is not None:
            return request
        verified_request = None
        lora_error = None
        lora_name = None
        embedding_input_tensor = pb_utils.get_input_tensor_by_name(
            request, "embedding_request"
        )
        parameters_input_tensor = pb_utils.get_input_tensor_by_name(
            request, "sampling_parameters"
        )
        if embedding_input_tensor is not None:
            parameters = embedding_input_tensor.as_numpy()[0].decode("utf-8")
        elif parameters_input_tensor is not None:
            parameters = parameters_input_tensor.as_numpy()[0].decode("utf-8")
        else:
            parameters = request.parameters()

        lora_name = json.loads(parameters).pop("lora_name", None)
        if lora_name is not None:
            if not self.enable_lora:
                lora_error = pb_utils.TritonError("LoRA feature is not enabled.")
                log_event(
                    self.logger,
                    "lora.rejected",
                    level="warning",
                    model=self.args.get("model_name", ""),
                    lora_name=lora_name,
                    reason="disabled",
                )
            elif lora_name not in self.supported_loras:
                lora_error = pb_utils.TritonError(
                    f"LoRA {lora_name} is not supported, we currently support {self.supported_loras}"
                )
                log_event(
                    self.logger,
                    "lora.rejected",
                    level="warning",
                    model=self.args.get("model_name", ""),
                    lora_name=lora_name,
                    reason="not_supported",
                )

        if lora_error is not None:
            self.respond_error(request, lora_error.message, lora_error)
        else:
            verified_request = request
        return verified_request

    def _schedule_stream_stall_check(self):
        if self._stream_stall_timer is None:
            delay = min(5, self._stream_progress.warning_seconds)
            self._stream_stall_timer = asyncio.get_running_loop().call_later(
                delay, self._check_stream_stall
            )

    def _check_stream_stall(self):
        self._stream_stall_timer = None
        progress = self._stream_progress
        if not self.is_ready() or not progress.waiting:
            return
        elapsed = progress.check_stall(time.monotonic())
        if elapsed is not None:
            log_event(
                self.logger,
                "backend.stream_stalled",
                level="warning",
                model=self.model_config["name"],
                waiting_streams=progress.waiting,
                seconds_without_output=round(elapsed, 3),
                warning_seconds=progress.warning_seconds,
            )
            diagnostics = sys.modules.get("vllm_engine_diagnostics")
            if diagnostics is not None:
                diagnostics.capture_stream_stall()
        self._schedule_stream_stall_check()

    async def _observe_engine_failure(self):
        # Gateway deadlines can clear all requests before vLLM reports engine death.
        while self._reload_on_engine_failure and not self._llm_engine_shutdown_event.is_set():
            if getattr(self._llm_engine, "errored", False):
                self._mark_engine_unhealthy()
                return
            await asyncio.sleep(_ENGINE_FAILURE_POLL_SECONDS)

    def _mark_engine_unhealthy(self):
        with self._engine_health_lock:
            if self._llm_engine_shutdown_event.is_set():
                return
            was_healthy = self._is_healthy
            self._is_healthy = False
            auto_reload = self._reload_on_engine_failure
            should_reload = (
                auto_reload
                and not self._engine_reload_requested
                and getattr(self._llm_engine, "errored", False)
            )
            if should_reload:
                self._engine_reload_requested = True
        model_name = self.model_config["name"]
        if was_healthy:
            log_event(self.logger, "backend.engine_unavailable", level="error", model=model_name)
        if should_reload:
            if not schedule_reload(model_name, model_version=self.args.get("model_version")):
                log_event(self.logger, "backend.model_reload_not_scheduled", level="error",
                          model=model_name)
        elif was_healthy and self._enable_health_check and not auto_reload:
            try:
                pb_utils.unload_model(model_name)  # non-blocking
            except Exception as error:
                log_event(
                    self.logger,
                    "backend.unload_failed",
                    level="error",
                    model=self.model_config["name"],
                    error_type=type(error).__name__,
                )

    @staticmethod
    def _respond_unavailable(requests):
        for request in requests:
            request.get_response_sender().send(
                pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(
                        message="Model is unavailable due to unhealthy vLLM engine",
                        code=pb_utils.TritonError.UNAVAILABLE,
                    )
                ),
                flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL,
            )

    def _check_health(self, requests):
        coro = self._llm_engine.check_health()
        future = asyncio.run_coroutine_threadsafe(coro, self._event_loop)
        try:
            future.result()
        except Exception as e:
            log_event(
                self.logger,
                "backend.health_failed",
                level="error",
                model=self.args.get("model_name", ""),
                error_type=type(e).__name__,
                error=str(e),
                traceback=traceback.format_exc(),
            )
            self._mark_engine_unhealthy()
        if not self._is_healthy:
            self._respond_unavailable(requests)
        return self._is_healthy

    def finalize(self):
        self._reload_on_engine_failure = False
        self._is_healthy = False
        log_event(
            self.logger,
            "backend.finalizing",
            model=self.args.get("model_name"),
            ongoing_requests=self._ongoing_request_count,
        )
        self._event_loop.call_soon_threadsafe(self._llm_engine_shutdown_event.set)

        # Shutdown the event thread.
        if self._event_thread is not None:
            self._event_thread.join()
            self._event_thread = None

        # Shutdown the response thread.
        self._response_queue.put(None)
        if self._response_thread is not None:
            self._response_thread.join()
            self._response_thread = None

        # Shutdown the metrics thread.
        for stat_logger_factory in self._vllm_metrics:
            stat_logger_factory.finalize()

        # When using parallel tensors, the stub process may not shutdown due to
        # unreleased references, so manually run the garbage collector once.
        log_event(
            self.logger,
            "backend.gc_started",
            model=self.args.get("model_name", ""),
        )
        gc.collect()
        log_event(
            self.logger,
            "backend.gc_completed",
            model=self.args.get("model_name", ""),
        )
