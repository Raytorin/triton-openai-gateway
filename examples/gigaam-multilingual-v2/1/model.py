# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

"""Serve both GigaAM RNNT heads through the Triton PCM-to-text contract."""

import functools
import json
from pathlib import Path
import sys

import numpy as np
import triton_python_backend_utils as pb_utils


CUDA_EP = "CUDAExecutionProvider"
CPU_EP = "CPUExecutionProvider"
CPU_THREADS = 2
OUTCOMES = ("success", "invalid_argument", "error")


def create_cuda_session(ort, graph_path: Path, device_id: int):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    provider_options = {
        "device_id": str(device_id),
        "cudnn_conv_algo_search": "HEURISTIC",
        "use_tf32": "0",
    }
    session = ort.InferenceSession(
        str(graph_path), sess_options=options,
        providers=[(CUDA_EP, provider_options)], enable_fallback=False,
    )
    session.disable_fallback()
    if CUDA_EP not in session.get_providers():
        raise RuntimeError(f"{graph_path.name}: CUDAExecutionProvider failed to initialize")
    actual_device = session.get_provider_options()[CUDA_EP].get("device_id")
    if actual_device != str(device_id):
        raise RuntimeError(f"{graph_path.name}: expected CUDA device {device_id}, got {actual_device}")
    return session


def cuda_assignment_counts(sessions):
    counts = {}
    for name in ("encoder", "advance"):
        assignments = sessions[name].get_provider_graph_assignment_info()
        counts[name] = sum(len(group.get_nodes()) for group in assignments if group.ep_name == CUDA_EP)
    if not counts["encoder"]:
        raise RuntimeError("GigaAM encoder has no graph nodes assigned to CUDAExecutionProvider")
    return counts


class TritonPythonModel:
    def __init__(self):
        self._outcome_family = None
        self._outcome_metrics = {}

    def initialize(self, args):
        instance_kind = args["model_instance_kind"]
        if instance_kind not in {"CPU", "GPU"}:
            raise RuntimeError("GigaAM requires a KIND_CPU or KIND_GPU model instance")
        base_dir = Path(__file__).resolve().parent
        runtime_dir = base_dir / "runtime"
        sys.path.insert(0, str(runtime_dir))

        import torch
        import onnxruntime as ort
        from hydra.utils import instantiate
        from gigaam.onnx_utils import infer_onnx, load_onnx

        if not Path(ort.__file__).resolve().is_relative_to(runtime_dir):
            raise RuntimeError("The model-local ONNX Runtime package is required")

        config = json.loads(args["model_config"])["parameters"]
        graph_version = config["model_version"]["string_value"]
        max_seconds = int(config["max_duration_seconds"]["string_value"])
        if instance_kind == "CPU":
            if CPU_EP not in ort.get_available_providers():
                raise RuntimeError("The model-local ONNX Runtime lacks CPUExecutionProvider")
            torch.set_num_threads(CPU_THREADS)
            self.sessions, self.config = load_onnx(
                base_dir / "graphs", graph_version, provider=CPU_EP, num_threads=CPU_THREADS,
            )
            for graph in ("encoder", "advance"):
                if self.sessions[graph].get_providers() != [CPU_EP]:
                    raise RuntimeError(f"GigaAM {graph} did not select CPUExecutionProvider")
            device = "cpu"
            placement = f"{CPU_EP} with {CPU_THREADS} threads"
        else:
            device_id = int(args["model_instance_device_id"])
            if not torch.cuda.is_available() or not 0 <= device_id < torch.cuda.device_count():
                raise RuntimeError(f"CUDA device {device_id} assigned by Triton is unavailable")
            if CUDA_EP not in ort.get_available_providers():
                raise RuntimeError("The model-local ONNX Runtime lacks CUDAExecutionProvider")
            self.sessions, self.config = load_onnx(
                base_dir / "graphs", graph_version,
                session_factory=functools.partial(create_cuda_session, ort, device_id=device_id),
            )
            device = f"cuda:{device_id}"
            cuda_nodes = cuda_assignment_counts(self.sessions)
            placement = f"{CUDA_EP} CUDA device {device_id}, assigned graph nodes: {cuda_nodes}"
        self.preprocessor = instantiate(self.config.preprocessor).to(device).eval()
        self.infer_onnx = torch.inference_mode()(infer_onnx)
        self.min_samples = int(self.config.preprocessor.n_fft)
        self.max_samples = max_seconds * int(self.config.preprocessor.sample_rate)
        self.default_language = self.config.onnx_default_language
        self.languages = set(self.config.language_conditioning.languages) | {"auto"}
        self._initialize_outcome_metrics(args)
        pb_utils.Logger.log_info(f"GigaAM {placement}")

    def _initialize_outcome_metrics(self, args):
        labels = {
            "model": args["model_name"],
            "version": args["model_version"],
            "instance": args["model_instance_name"],
        }
        try:
            self._outcome_family = pb_utils.MetricFamily(
                name="triton_asr_requests_total",
                description="Transcription requests by outcome returned by the model.",
                kind=pb_utils.MetricFamily.COUNTER,
            )
            for outcome in OUTCOMES:
                self._outcome_metrics[outcome] = self._outcome_family.Metric(
                    labels={**labels, "outcome": outcome},
                )
        except Exception as error:
            self.finalize()
            pb_utils.Logger.log_warn(f"ASR request metrics are unavailable: {error}")

    def _record_outcome(self, outcome):
        counter = self._outcome_metrics.get(outcome)
        if counter is not None:
            try:
                counter.increment(1)
            except Exception as error:
                self._outcome_metrics.clear()
                pb_utils.Logger.log_warn(f"ASR request metrics stopped reporting: {error}")

    def finalize(self):
        self._outcome_metrics.clear()
        self._outcome_family = None

    def _read_request(self, request):
        audio_tensor = pb_utils.get_input_tensor_by_name(request, "audio_batch")
        lengths_tensor = pb_utils.get_input_tensor_by_name(request, "audio_lengths")
        if audio_tensor is None or lengths_tensor is None:
            raise ValueError("audio_batch and audio_lengths are required")
        audio, lengths = audio_tensor.as_numpy(), lengths_tensor.as_numpy()
        if audio.ndim != 1 or audio.dtype != np.float32 or lengths.shape != (1,):
            raise ValueError("Expected mono FP32 PCM and one sample count")
        if lengths.dtype != np.int64 or lengths[0] != audio.size:
            raise ValueError("audio_lengths must equal the number of PCM samples")
        if not self.min_samples <= audio.size <= self.max_samples:
            raise ValueError(f"Audio length must be between {self.min_samples} and {self.max_samples} samples")
        if not np.isfinite(audio).all():
            raise ValueError("PCM samples must be finite")

        language = self.default_language
        language_tensor = pb_utils.get_input_tensor_by_name(request, "LANGUAGE")
        if language_tensor is not None:
            tags = language_tensor.as_numpy()
            if tags.shape != (1,) or not isinstance(tags[0], bytes):
                raise ValueError("LANGUAGE must be a single UTF-8 string")
            language = tags[0].decode("utf-8")
            if language not in self.languages:
                raise ValueError("Unsupported LANGUAGE code")
        return audio, language

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                audio, language = self._read_request(request)
            except ValueError as error:
                response = pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(str(error), pb_utils.TritonError.INVALID_ARG),
                )
                outcome = "invalid_argument"
            else:
                try:
                    response = self._transcribe(audio, language)
                except Exception as error:
                    response = pb_utils.InferenceResponse(
                        error=pb_utils.TritonError(f"GigaAM inference failed: {error}"),
                    )
                    outcome = "error"
                else:
                    outcome = "success"
            self._record_outcome(outcome)
            responses.append(response)
        return responses

    def _transcribe(self, audio, language):
        result = self.infer_onnx(
            [audio], self.config, self.sessions, preprocessor=self.preprocessor,
            batch_size=1, progress=False, language=language,
        )
        return pb_utils.InferenceResponse(output_tensors=[
            pb_utils.Tensor(name, np.array([result[head][0].encode("utf-8")], dtype=object))
            for name, head in (("texts", "e2e"), ("raw_texts", "raw"))
        ])
