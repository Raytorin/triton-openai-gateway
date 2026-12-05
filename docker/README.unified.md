# Runtime tracks and the Unified vLLM 0.34 image

[Home](../README.md) / Runtime tracks

**Language:** English | [Русский](README.unified.ru.md)

The release images are Classic and Unified. Use Unified for DeepSeek.
The additive DeepSeek recipe remains available for rollback to a separate
DeepSeek environment.

| Recipe | Runtime and role |
| --- | --- |
| `Dockerfile.triton-gateway` | Digest-pinned NVIDIA Triton `26.10-vllm-python-py3` with NVIDIA vLLM `0.31`, the default official track |
| `Dockerfile.triton-gateway-deepseek` | Official track with an additional locked vLLM `0.32` / CUDA `12.9` environment for `vllm_deepseek` |
| `Dockerfile.triton-gateway-unified` | Ubuntu 24.04 with the native Triton `26.10` / server `2.74.0` core and a shared CPython `3.12.15`, vLLM `0.34.0` and PyTorch `2.14.0+cu130` environment |

Unified assembles the native Triton components from the digest-pinned NVIDIA
image. Its native core loads the release-matched CUDA 13.4 libraries. The Python
environment uses published engine wheels and a CUDA 13.0.3 compiler and toolkit
assembled from hash-pinned NVIDIA redistributables. See the
[additive DeepSeek guide](README.deepseek.md) for the separate image.

## Build locally

Run the Unified build from the repository root. It targets `linux/amd64`,
downloads the pinned runtime inputs and accepts model weights at deployment.

```sh
docker build --platform linux/amd64 --progress=plain \
  -f Dockerfile.triton-gateway-unified \
  -t triton-openai-gateway:unified-vllm034-local .
```

The engine, toolkit and artifact provenance are recorded under
`docker/runtime-locks/vllm034-cu130.*`. The gateway overlay uses
`docker/runtime-locks/unified-vllm034.*`. It includes Triton Client `2.75.0`,
with Protobuf `6.33.6` and ml-dtypes `0.5.4` pinned across the runtime.

Record the checkout revision and input image digests with the build result.
The final environment manifest is
`/opt/runtime-manifests/unified-vllm034.json` in the image.

## Runtime selection and compatibility

The gateway, watcher, and the `python`, `vllm`, `vllm_multimodal` and
`vllm_deepseek` backends share `/opt/envs/vllm034-cu130`. Their launchers
select the Python interpreter, CUDA compiler, native libraries and caches
before starting the release-matched native Python stub or engine worker.

The backend names and model repository format stay the same. Review an explicit
`EXECUTION_ENV_PATH` in a model config when switching images. In Unified, omit
it to use the shared environment or point it to `/opt/envs/vllm034-cu130`. Models
that select `vllm_deepseek` keep checkpoint admission and generation, with
checkpoint-native image support configured per model. Validate engine arguments
and model behavior against vLLM 0.34 before deployment.

NVIDIA's optional manual Python frontends are available through the official
track. The stock and custom backends in the unified image accept
`thinking_token_budget` for models that have the required reasoning
configuration. See [gateway configuration](../docs/configuration.md) and the
[Triton 26.10 compatibility matrix](../docs/migration-26.10.md).

This image requires separate inference qualification on the target GPUs.
The build checks dependencies and CPU imports. The image checks below exercise
the spawned worker and native stub. The target-GPU checks cover model behavior
and runtime compatibility.

Local ASR keeps NVIDIA's `/opt/ffmpeg-safe` build and its codec/licensing
restrictions. The common overlay also includes SoundFile and SoxR for native
audio input and resampling. Writable JIT caches must allow loading compiled
objects; a `noexec` cache mount can prevent runtime compilation.

## Validate and choose an image

Run the no-weight CPU checks against the actual image from the repository root:

```sh
docker run --rm --network none --runtime runc --user 1000:1000 \
  --read-only --tmpfs /tmp:rw,nosuid,nodev,exec,mode=1777,size=2g \
  --shm-size=512m -e NVIDIA_VISIBLE_DEVICES=void \
  -e TRITON_RUNTIME_CACHE_ARCH=cpu \
  -v "$PWD/tests:/opt/tritonserver/tests:ro" \
  --entrypoint /opt/envs/vllm034-cu130/bin/python3.12 \
  triton-openai-gateway:unified-vllm034-local -I \
  /opt/tritonserver/unified/launch.py --exec /bin/bash -ec \
  'python3 /opt/tritonserver/tests/runtime_unified_smoke.py &&
   python3 /opt/tritonserver/tests/runtime_vllm_smoke.py &&
   python3 /opt/tritonserver/tests/runtime_stock_vllm_smoke.py &&
   python3 /opt/tritonserver/tests/runtime_audio_smoke.py &&
   python3 /opt/tritonserver/tests/runtime_media_smoke.py'
```

The native CPU smoke loads its two probe models sequentially by default. Each
probe starts a fresh Python child and allows 60 seconds to receive the runtime
report. Use `runtime_unified_smoke.py --model-load-thread-count=2` to exercise
parallel startup. The smoke option applies only to the Triton process started
by the test. To set the load thread count in a Helm deployment, pass
`--model-load-thread-count=<count>` through `triton.extraArgs`.

Before using a unified candidate, verify its manifests and full dependency
closure, then run CPU import/spawn checks, gateway/client/media regressions, and
the real native Triton stub checks. Qualification on the target GPU must also
cover the following:

- Existing text, vision, audio/video/PDF, pooling, and rerank models used by the
  deployment, including streaming, cancellation, load/unload, and failure cleanup.
- EngineCore and tensor-parallel workers, CUDA/NCCL libraries, FlashInfer kernels,
  model-specific kernels, and the actual JIT compiler/toolkit combination.
- Thinking budgets with the deployed settings for speculative decoding and
  long prompts. vLLM 0.34 uses Model Runner V2, changes KV cache allocation and
  raises the default KV block size to 64. Review the profile's explicit memory
  and batching settings against the [vLLM 0.34 release notes](https://github.com/vllm-project/vllm/releases/tag/v0.34.0).
- DeepSeek checkpoint admission and startup when that backend is used.
- Driver compatibility with both the retained native Triton core and the newer
  Python engine, plus writable runtime cache paths outside immutable artifacts.

Record input image identities, verifier results, model/hardware coverage, and
same-method image/filesystem size measurements with the candidate. Keep runtime
environments read-only; do not install packages at startup or mount over
`/opt/envs/vllm034-cu130`, `/opt/cuda/13.0`, or immutable artifact directories.

Use the qualified image tag or digest in the existing Docker or Helm deployment
configuration. The [quick start](../README.md#quick-start) and
[Helm guide](../helm/triton-gateway/README.md) describe the deployment parameters.
To roll back, select the previously qualified official image tag or digest and
its matching model configuration. Keep that artifact until the new candidate
has passed the required model checks.

For example, after stopping the candidate, run the qualified official image
with the same environment file and model repository as the previous deployment
(replace the repository placeholders):

```sh
docker run --rm --gpus all --shm-size=8g \
  --env-file .env \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 -p 8080:8080 \
  triton-openai-gateway:official-local \
  tritonserver --model-repository=s3://S3_ENDPOINT/BUCKET/PREFIX \
  --model-control-mode=explicit --strict-readiness=false
```

Models configured with `backend: "vllm_deepseek"` require the previously qualified
additive legacy image built with `Dockerfile.triton-gateway-deepseek`. Replace
`triton-openai-gateway:official-local` in the example with that image's tag or
digest. The plain official image does not include `vllm_deepseek`; select a Helm
revision using the additive image for these models as well.

For Helm, roll back to the recorded qualified release revision and verify the
selected models again:

```sh
helm history triton-openai-gateway --namespace inference
helm rollback triton-openai-gateway QUALIFIED_REVISION --namespace inference
```

## Maintain the official track and review promotion

Dependabot retains recurring Docker updates for the repository root, targeting
`dev`. Review official NVIDIA image updates regularly while the unified track is
available. For each update, inspect the candidate image's actual package matrix,
update the official digest and coherent dependency pins, and run the official
runtime verifier plus gateway/client/media, backend, and target-GPU checks.
Do not upgrade vLLM, Torch, Transformers, or other native runtime components
individually inside the official image to imitate the unified environment.

Before consolidating the tracks, compare the official image with the Unified
runtime matrix, Python and backend ABI, gateway dependencies, manual frontends
and model features. Repeat CPU, native and GPU qualification before switching
the default or retiring an image.
Updating pins, merging an update, and publishing an image are separate reviewed
actions; neither track publishes or replaces the other automatically.
