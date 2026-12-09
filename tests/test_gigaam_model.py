# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/gigaam-multilingual-v2"


class Tensor:
    def __init__(self, name, value):
        self.name = name
        self.value = value

    def as_numpy(self):
        return self.value


class TritonError:
    INVALID_ARG = "INVALID_ARGUMENT"

    def __init__(self, message, code="INTERNAL"):
        self.message = message
        self.code = code


class MetricFamily:
    COUNTER = "COUNTER"

    def __init__(self, *, name, description, kind):
        self.name = name
        self.counters = {}

    def Metric(self, *, labels):
        counter = Counter()
        self.counters[tuple(sorted(labels.items()))] = counter
        return counter


class Counter:
    value = 0

    def increment(self, value):
        self.value += value


@pytest.fixture
def backend(monkeypatch):
    warnings = []
    utils = SimpleNamespace(
        get_input_tensor_by_name=lambda request, name: request.get(name),
        Tensor=Tensor,
        TritonError=TritonError,
        InferenceResponse=lambda *, output_tensors=None, error=None: SimpleNamespace(
            output_tensors=output_tensors, error=error,
        ),
        MetricFamily=MetricFamily,
        Logger=SimpleNamespace(log_info=lambda _message: None, log_warn=warnings.append),
    )
    monkeypatch.setitem(sys.modules, "triton_python_backend_utils", utils)
    spec = spec_from_file_location("gigaam_example", EXAMPLE / "1/model.py")
    model_code = module_from_spec(spec)
    spec.loader.exec_module(model_code)
    return model_code, warnings


def request(audio, declared_length=None, language=None):
    inputs = {
        "audio_batch": Tensor("audio_batch", audio),
        "audio_lengths": Tensor("audio_lengths", np.array([
            len(audio) if declared_length is None else declared_length,
        ], dtype=np.int64)),
    }
    if language is not None:
        inputs["LANGUAGE"] = Tensor("LANGUAGE", np.array([language], dtype=object))
    return inputs


def test_responses_and_outcomes_are_counted_once_in_a_mixed_batch(backend):
    module, _ = backend
    model = module.TritonPythonModel()

    def infer(waves, *_args, language, **_kwargs):
        if waves[0][0] == 1:
            raise RuntimeError("encoder execution failed")
        return {"e2e": [f"Тест {language}."], "raw": [f"тест {language}"]}

    prepare_model(model, infer)
    model._initialize_outcome_metrics({
        "model_name": "speech-alias",
        "model_version": "7",
        "model_instance_name": "speech-instance",
    })
    audio = np.zeros(400_000, dtype=np.float32)
    failed = np.ones(640, dtype=np.float32)
    nan_input = np.full(640, np.nan, dtype=np.float32)
    replies = model.execute([
        request(audio),
        request(nan_input),
        request(audio, declared_length=len(audio) - 1),
        request(audio, language=b"unknown"),
        request(np.zeros(400_001, dtype=np.float32)),
        request(failed),
        request(audio, language=b"ru"),
    ])
    assert [reply.error.code if reply.error else None for reply in replies] == [
        None, "INVALID_ARGUMENT", "INVALID_ARGUMENT", "INVALID_ARGUMENT", "INVALID_ARGUMENT", "INTERNAL", None,
    ]
    assert [tensor.value[0].decode() for tensor in replies[0].output_tensors] == ["Тест auto.", "тест auto"]
    assert [tensor.value[0].decode() for tensor in replies[-1].output_tensors] == ["Тест ru.", "тест ru"]
    assert model._outcome_family.name == "triton_asr_requests_total"
    counters = model._outcome_family.counters
    assert {
        (dict(labels)["model"], dict(labels)["version"], dict(labels)["instance"], dict(labels)["outcome"]):
            counter.value
        for labels, counter in counters.items()
    } == {
        ("speech-alias", "7", "speech-instance", "success"): 2,
        ("speech-alias", "7", "speech-instance", "invalid_argument"): 4,
        ("speech-alias", "7", "speech-instance", "error"): 1,
    }
    model.finalize()
    assert not model._outcome_metrics and model._outcome_family is None


def test_metrics_unavailable_does_not_prevent_transcription(backend, monkeypatch):
    module, warnings = backend
    model = module.TritonPythonModel()
    prepare_model(model, lambda *_args, **_kwargs: {"e2e": ["Silence."], "raw": ["silence"]})

    def unavailable(**_kwargs):
        raise RuntimeError("Metrics are disabled")

    monkeypatch.setattr(module.pb_utils, "MetricFamily", unavailable)
    model._initialize_outcome_metrics({
        "model_name": "speech",
        "model_version": "1",
        "model_instance_name": "speech-instance",
    })
    reply, = model.execute([request(np.zeros(640, dtype=np.float32))])
    assert reply.error is None and reply.output_tensors[0].value[0] == b"Silence."
    assert len(warnings) == 1
    model.finalize()


def prepare_model(model, infer):
    model.min_samples = 320
    model.max_samples = 400_000
    model.default_language = "auto"
    model.languages = {"auto", "ru", "en"}
    model.preprocessor = object()
    model.config = object()
    model.sessions = object()
    model.infer_onnx = infer


def test_cuda_session_rejects_a_cpu_only_session(backend):
    module, _ = backend
    options = SimpleNamespace(add_session_config_entry=lambda _name, _value: None)
    session = SimpleNamespace(
        disable_fallback=lambda: None,
        get_providers=lambda: ["CPUExecutionProvider"],
    )
    ort = SimpleNamespace(SessionOptions=lambda: options, InferenceSession=lambda *_args, **_kwargs: session)
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider failed"):
        module.create_cuda_session(ort, Path("encoder.onnx"), 0)


def test_model_requires_cuda_graph_assignment_in_the_encoder(backend):
    module, _ = backend
    cpu = SimpleNamespace(ep_name="CPUExecutionProvider", get_nodes=lambda: ["shape"])
    cpu_session = SimpleNamespace(get_provider_graph_assignment_info=lambda: [cpu])
    with pytest.raises(RuntimeError, match="encoder has no graph nodes"):
        module.cuda_assignment_counts({"encoder": cpu_session, "advance": cpu_session})


def test_cpu_instance_initializes_both_graphs_without_cuda(backend, monkeypatch):
    module, _ = backend
    model = module.TritonPythonModel()
    threads = []
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        set_num_threads=threads.append, inference_mode=lambda: (lambda fn: fn),
    ))
    runtime = EXAMPLE / "1/runtime"
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        __file__=str(runtime / "onnxruntime/__init__.py"),
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    ))
    devices = []
    preprocessor = SimpleNamespace(to=lambda device: devices.append(device) or preprocessor, eval=lambda: preprocessor)
    monkeypatch.setitem(sys.modules, "hydra.utils", SimpleNamespace(instantiate=lambda _cfg: preprocessor))
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

    def load(graph_dir, version, *, provider, num_threads):
        assert graph_dir == EXAMPLE / "1/graphs"
        assert version == "test_version"
        assert provider == "CPUExecutionProvider"
        assert num_threads == 2
        return {"encoder": session, "advance": session}, SimpleNamespace(
            preprocessor=SimpleNamespace(n_fft=320, sample_rate=16_000),
            onnx_default_language="auto", language_conditioning=SimpleNamespace(languages=["ru"]),
        )

    monkeypatch.setitem(sys.modules, "gigaam.onnx_utils", SimpleNamespace(
        load_onnx=load, infer_onnx=lambda *_args, **_kwargs: {"e2e": ["Test."], "raw": ["test"]},
    ))
    model.initialize({
        "model_instance_kind": "CPU", "model_instance_device_id": "0",
        "model_name": "speech", "model_version": "1", "model_instance_name": "speech-cpu",
        "model_config": json.dumps({"parameters": {
            "model_version": {"string_value": "test_version"},
            "max_duration_seconds": {"string_value": "25"},
        }}),
    })

    assert threads == [2]
    assert devices == ["cpu"]
    (response,) = model.execute([request(np.zeros(640, dtype=np.float32))])
    assert [tensor.value[0] for tensor in response.output_tensors] == [b"Test.", b"test"]


def test_example_profile_and_triton_config_agree_on_the_audio_contract():
    from google.protobuf import text_format
    from tritonclient.grpc.model_config_pb2 import ModelConfig, ModelInstanceGroup

    from gateway.audio_models import _parse_audio_models

    profile_text = (EXAMPLE / "gateway-audio-models.json").read_text()
    profile = _parse_audio_models(profile_text)["gigaam-multilingual-v2"]
    config = text_format.Parse((EXAMPLE / "config.pbtxt").read_text(), ModelConfig())
    assert profile.backend == "triton_asr"
    assert profile.model == config.name
    assert profile.max_duration_seconds == int(config.parameters["max_duration_seconds"].string_value)
    assert config.max_batch_size == 0
    assert config.instance_group[0].kind == ModelInstanceGroup.KIND_GPU
    assert {item.name: tuple(item.dims) for item in config.input} == {
        "audio_batch": (-1,), "audio_lengths": (1,), "LANGUAGE": (1,),
    }
    assert {item.name: tuple(item.dims) for item in config.output} == {"texts": (1,), "raw_texts": (1,)}
