# SPDX-License-Identifier: BSD-3-Clause

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from packaging.version import Version


_POOLING_TASKS = frozenset({"embed", "token_embed", "plugin"})
POOLING_TENSOR_OUTPUTS = {"dense": "pooling_embedding", "multivector": "pooling_multivector"}


def requested_pooling_task(payload: dict) -> str | None:
    if "pooling_task" not in payload:
        return None
    task = payload["pooling_task"]
    if not isinstance(task, str) or task not in _POOLING_TASKS:
        raise ValueError("Unsupported pooling task")
    if "output_types" in payload or payload.get("pooling_params"):
        raise ValueError("Pooling requests do not accept hybrid options or custom dimensions")
    return task


def native_pooling_task(payload: dict) -> str:
    task = requested_pooling_task(payload)
    return "token_embed" if task == "plugin" else task or "embed"


@lru_cache(maxsize=1)
def _frida_runtime():
    try:
        if Version(version("vllm")) < Version("0.32.0"):
            raise RuntimeError("FRIDA pooling requires vLLM 0.32 or newer")
        for distribution in ("joint-inference-core", "joint-inference-vllm"):
            if Version(version(distribution)) != Version("0.1.0"):
                raise RuntimeError("FRIDA pooling requires the qualified FRIDA 0.1.0 packages")

        from inference_plugins.heads import unpack_tensors
        from inference_plugins_vllm.checkpoint import load_checkpoint
        from inference_plugins_vllm.offline import joint_pooling_params
        from vllm.model_executor.layers.pooler.tokwise.heads import TokenEmbeddingPoolerHead
    except (ImportError, PackageNotFoundError) as exc:
        raise RuntimeError("FRIDA pooling requires the compatible optional FRIDA runtime") from exc
    if not callable(getattr(TokenEmbeddingPoolerHead, "forward_batched", None)):
        raise RuntimeError("FRIDA pooling requires vLLM with batched token embedding heads")
    return unpack_tensors, load_checkpoint, joint_pooling_params


def prepare_frida_pooling(engine_config, task: str, params):
    unpack_tensors, load_checkpoint, joint_pooling_params = _frida_runtime()
    model = getattr(engine_config, "model_config", None)
    if getattr(model, "architecture", None) != "Qwen35JointEmbedding":
        raise RuntimeError("FRIDA pooling requires the registered joint embedding architecture")
    if engine_config.cache_config.enable_prefix_caching:
        raise RuntimeError("FRIDA pooling requires prefix caching to be disabled")
    checkpoint = Path(model.model)
    if not checkpoint.is_absolute() or not checkpoint.is_dir():
        raise RuntimeError("FRIDA pooling requires a complete local checkpoint")
    if task != "plugin":
        return params, None
    contract = load_checkpoint(engine_config).contract
    return joint_pooling_params(params), lambda data: unpack_tensors(data, contract)


def ranked_pooling_heads(data, task: str, max_values: int, unpack=None):
    if data.numel() > max_values:
        raise ValueError("Pooling output exceeds the configured maximum value count")
    if task == "plugin":
        heads = unpack(data)
        if heads["dense"].ndim != 1 or heads["multivector"].ndim != 2:
            raise ValueError("Invalid FRIDA pooling head shape")
        heads = {name: heads[name] for name in POOLING_TENSOR_OUTPUTS}
        if sum(head.numel() for head in heads.values()) > max_values:
            raise ValueError("Pooling output exceeds the configured maximum value count")
        return heads
    expected_rank = 2 if task == "token_embed" else 1
    if data.ndim != expected_rank:
        raise ValueError(f"Pooling output does not match rank {expected_rank} for {task}")
    return {"multivector" if task == "token_embed" else "dense": data}
