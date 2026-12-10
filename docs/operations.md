# Operations

[Home](../README.md) / Operations

**Language:** English | [Русский](operations.ru.md)

This guide covers runtime checks and failure modes for the combined Triton and
OpenAI gateway image.

## Ports And Health

| Port | Service | Recommended exposure |
| --- | --- | --- |
| `8000` | Raw Triton HTTP and repository API | Internal operators only |
| `8001` | Raw Triton gRPC | Gateway and trusted clients only |
| `8002` | Triton, model, and optional GPU metrics | Monitoring network only |
| `8080` | OpenAI-compatible API and gateway metrics | Authenticated proxy |

Gateway probes:

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/ready
```

`/health` checks the FastAPI process. `/live` checks the Gateway and Triton's
server liveness. `/ready` requires local Triton to be ready and each model
listed in `GATEWAY_REQUIRED_MODELS` to be ready in Triton and available in the
Gateway's local registry. With an empty list it checks Triton alone. Configure
required models with `readinessProbe.requiredModels` in Helm and load them at
startup or through a management path available before the pod is ready.

Successful GET/HEAD probes to `/health`, `/live`, and `/ready` produce completion logs
only at DEBUG. At the default INFO level, periodic probes are quiet; errors and
redirects keep their normal log levels, and HTTP metrics remain enabled.

## Gateway Status And Restart

Run these commands inside the gateway container, as the same OS user that runs
the supervisor:

```bash
triton-gateway status
triton-gateway restart
triton-gateway restart --timeout 120
```

`status` reports the supervisor, gateway PID and generation, gateway `/health`,
and Triton live/ready checks. Exit code `0` means the supervisor and gateway
process are valid and `/health` succeeds; Triton readiness is reported separately.
Missing or stale supervisor state, an unsafe runtime directory, or an unhealthy
gateway returns a nonzero code. `/health` does not verify inference or individual models.

`restart` asks the existing supervisor to replace only Uvicorn and waits for the
new process to pass `/health`. Triton and loaded models stay running. Active HTTP
and SSE requests are interrupted. Concurrent requests share an in-progress
restart. The default wait is 90 seconds; a timeout returns a nonzero code and
does not cancel a restart already submitted to the supervisor.

The supervisor and CLI share a private runtime directory. Helm uses the
pod-local `/var/run/triton-gateway/control`. The default outside Helm is
`/tmp/triton-gateway-<uid>`. It must belong to that user with mode
`0700`. If `GATEWAY_RUN_DIR` is customized, use the same value for both. The
command is installed when the image is rebuilt; existing images do not gain it
automatically. See [watchdog settings](configuration.md#gateway-watchdog).

## Model Lifecycle

List repository state:

```bash
curl -sS http://127.0.0.1:8000/v2/repository/index
```

Load and unload explicitly:

```bash
curl -fsS -X POST \
  http://127.0.0.1:8000/v2/repository/models/MODEL_NAME/load

curl -fsS -X POST \
  http://127.0.0.1:8000/v2/repository/models/MODEL_NAME/unload
```

During S3 load, the watcher logs the temporary `model.json` update and active
symlink. Unlinked/replaced copies are retired and collected after 300 seconds of
unchanged files by default, provided no process or active link still uses them.
Older unpublished duplicates of the same model/version are collected too.
Malformed configs are retained and an identical parse failure is logged only
once until the config changes. See [cleanup settings](configuration.md#model-repository-layout)
and the watcher environment variables in the configuration reference.

## Metrics

Visual input accounting is separate from main token totals and estimated
context reservation. See [visual usage](visual-usage.md) for API fields,
Prometheus counters, preprocessing scope and unavailable/partial states.

### Gateway

`http://HOST:8080/metrics` exposes Prometheus series for:

- HTTP requests and latency;
- admission in-flight, queued, rejected, and wait time;
- Triton calls, duration, and active streams;
- tokenizer loading and cache behavior;
- media preprocessing and PDF embedding cache activity;
- context compression, internal summary calls, rerank strategy selection, and
  reasoning token counts;
- generation lifecycle stages (`queue`, `preprocessing`, `triton`,
  `postprocessing`, and `total`), TTFT, token counts, and output throughput.

Successful inference responses also include a `Server-Timing` header. When a
sampled trace exists, the gateway returns `X-Trace-ID` for log-to-trace
correlation.

### Triton And vLLM

`http://HOST:8002/metrics` exposes Triton model metrics. The included
`vllm_multimodal` backend reports custom vLLM metrics by default; set
`REPORT_CUSTOM_METRICS=true` in `config.pbtxt` to make the intent explicit.
These series expose scheduler state, running and waiting requests, KV-cache
occupancy, prefix-cache behavior, prefill/decode token counts, TTFT, and
end-to-end latency. They complement gateway timings rather than replace them.

### GPU And MIG

Triton's embedded DCGM requires privileges that may conflict with a non-root pod.
Choose one mode:

- `triton.gpuMetrics.mode=builtin`: Triton runs as root with dropped Linux
  capabilities and publishes `nv_gpu_*` on port `8002`.
- `triton.gpuMetrics.mode=external`: Triton stays non-root and GPU/MIG data comes
  from NVIDIA DCGM Exporter on port `9400`.

Do not deploy a second exporter if NVIDIA GPU Operator already provides one.
The standalone chart in [`helm/dcgm-exporter`](../helm/dcgm-exporter) is for
clusters without an existing exporter or for a node-pinned test endpoint.

DCGM metrics describe a GPU or MIG device, not a model. They represent one model
only when that device is dedicated to the model for the measurement interval.

## Logging

JSON is the default:

```text
LOG_FORMAT=json
LOG_LEVEL=INFO
```

CEF and human-readable text are also available. Logs include a request ID,
model, route, transport, status, duration, and media counts where applicable.
The gateway returns the same ID in `X-Request-ID`; clients may supply their own
valid ID in the request header.

For one chat request:

```json
{
  "model": "MODEL_NAME",
  "messages": [{"role": "user", "content": "Diagnose this request"}],
  "debug": true
}
```

Safe debug mode logs roles, tool-call IDs, parser selection, token counts, and
finish reason. It does not log prompts or tool results. Enable
`DEBUG_LOG_PAYLOADS=true` only for controlled diagnostics because payload
previews may contain sensitive user data.

The backend emits `generation.completed` once per engine completion, with
cumulative counts and finish diagnostics. Empty decoded output raises its level
to WARNING. The gateway also emits `generation.empty_output` with metadata
availability, engine reason, counts and first/last token IDs. Neither event logs
prompt/output text or raw string stop reasons; string reasons are represented
by type and length. An empty final wire delta after earlier text is not an empty
completion.

A streaming HTTP 200 is committed before generation finishes. A later upstream
failure is an SSE error; this metadata change does not defer response headers
or automatically classify empty EOS as overload.

### Context Compaction Validation

Use the focused evaluator after changing a summarization model or compaction
policy. It forces compaction and checks whether exact identifiers, paths,
corrected values, and tool results survive:

```bash
python scripts/evaluate-context-memory.py \
  --model MODEL_NAME \
  --strict
```

This is a functional retention check, not a quality benchmark. Run it against
the same model and `gateway.json` that will be deployed.

## Tracing

The Helm chart can export a sampled gateway span and the matching Triton trace
to the same OpenTelemetry collector:

```yaml
gateway:
  observability:
    generationTelemetry: true
    otel:
      enabled: true
      endpoint: http://collector.example.com:4318/v1/traces
      sampleRatio: "0.05"
      serviceName: triton-openai-gateway

triton:
  tracing:
    enabled: true
    endpoint: http://collector.example.com:4318/v1/traces
    level: TIMESTAMPS
    rate: 0
    count: -1
```

Use your collector's endpoint in both settings.

The gateway propagates W3C `traceparent` to Triton. With `rate: 0`, Triton only
traces requests selected by the gateway sampler, which keeps both spans in one
trace and prevents independent double sampling. Telemetry records timings,
counts, model/backend names, and exception types; it does not export prompts,
media, generated text, tool results, or reasoning content.

Metrics remain the primary source for capacity and saturation analysis.
OpenTelemetry explains the path and latency of individual sampled requests.
Neither mechanism exposes hidden activations or a semantic view of model
"thoughts". For GPU kernel and collective analysis, use bounded Nsight Systems
or Nsight Compute sessions in a test environment instead of continuous
production profiling.

## Common Failures

| Symptom | Likely cause | Action |
| --- | --- | --- |
| Model exists in Triton but gateway says not found | Active symlink was not created | Check watcher logs, numeric version layout, and write access to the selected watcher root |
| `AsyncEngineArgs` rejects a key | `model.json` contains an argument unsupported by pinned vLLM | Remove or rename the key; keep gateway settings in `gateway.json` |
| `KIND_GPU is currently for single-GPU models` | A tensor-parallel engine uses Triton `KIND_GPU` | Use one `KIND_MODEL` instance and assign the required devices |
| Shared memory pool cannot grow | Container `/dev/shm` is too small | Increase Docker `--shm-size` or pod `/dev/shm` memory volume |
| Prompt exceeds context | Text plus media tokens plus output reservation exceed `max_model_len` | Reduce media resolution/chunk size, history, or requested output; increase context only if memory permits |
| Audio is rejected by a VL model | The architecture has no audio modality and no ASR is configured | Configure a local ASR model or use an audio-capable model |
| GPU series are absent on `:8002` | Embedded DCGM could not initialize | Use root built-in mode or an external DCGM Exporter |
| `pip` reports NumPy or CUTLASS dependency conflicts during the image build | The pinned NVIDIA `26.10` image retains librosa/OpenCV NumPy and vLLM/CUTLASS metadata mismatches; runtime version verification does not imply a clean `pip check` | See [Migration](migration-26.10.md); retain the coherent vendor runtime rather than changing its core packages independently |
| Gateway returns `429` | In-flight and queue capacity are full | Retry with backoff or tune tested admission limits |
| Gateway returns `413` | Request body, media item, pages, pixels, frames, or audio duration exceeds a hard limit | Reduce the input or raise a specific limit after capacity testing |

## Capacity And Resource Guidance

- Size `/dev/shm` for concurrent Triton IPC payloads, especially large media.
- Treat `max_num_seqs` as a vLLM concurrency ceiling, not a guaranteed user
  count and not a GPU thread-block multiple.
- Keep media preprocessing concurrency lower than chat concurrency; video and
  PDF decoding consume CPU and host memory before GPU inference.
- Tune context length and KV cache together. A configured maximum context does
  not mean every concurrent request can occupy that full length.
- Use representative input/output lengths and media sizes for load tests.
- Dedicate GPU/MIG devices when model-level GPU attribution is required.
- Keep enough termination grace time for stream cancellation and engine cleanup.

## Production Checklist

- Put authentication, authorization, TLS, and tenant quotas in front of port
  `8080`.
- Keep raw Triton and metrics ports off public networks.
- Pin the built image by digest in deployment manifests.
- Store S3 credentials in Kubernetes Secrets or an external secret manager.
- Set request-body, remote-download, media, queue, and timeout limits.
- Keep private remote URL access disabled unless the trust boundary requires it.
- Use NetworkPolicy for Triton, metrics, object storage, and OTLP endpoints.
- Scrape gateway, Triton, vLLM, and DCGM metrics with alerts for errors, queue
  growth, latency, memory pressure, and model availability.
- Test load, unload, pod restart, client cancellation, and long media requests.
- Review `trust_remote_code=true` for every model; model repository contents are
  executable code when this option is enabled.

## vLLM model readiness and stalls

For a model served by `vllm_multimodal` or `vllm_deepseek`, check runtime
readiness on the Triton HTTP port.

```bash
curl -fsS http://127.0.0.1:8000/v2/models/MODEL_NAME/ready
```

Once the backend detects engine death, the model reports unready and the
backend rejects new requests with Triton `UNAVAILABLE`. Models outside the
optional recovery policy retain the existing unload on a failed request-time
health check if `ENABLE_VLLM_HEALTH_CHECK=true`.

The backend logs `backend.stream_stalled` once per pause when streams have
already received engine output, at least one is awaiting more, and no stream
receives further engine output within the configured interval. The warning
leaves requests running. For a stall before the first output, use the native
vLLM engine warnings. Set the
`VLLM_STREAM_STALL_WARNING_SECONDS` string parameter in the model's
`config.pbtxt` to tune the interval. It defaults to `"60"`. Set it to `"0"`
to disable the warning.

For a Kubernetes Deployment dedicated to one model, set the existing Helm
readiness values to the model endpoint. Substitute the actual model name.

```yaml
readinessProbe:
  path: /v2/models/MODEL_NAME/ready
  port: http
```

Keep startup and liveness pointed at the server process. A failed readiness
probe removes the pod from normal Service routing, including its management
routes if they use the same Service. Use direct pod access for operator
requests while the pod is unready.

### vLLM stack capture and model recovery

In Unified, set `TRITON_VLLM_STACK_DIR` to an existing absolute directory owned
by the container UID with mode `0700`. After model startup, the vLLM
shared-memory queue message or `backend.stream_stalled` triggers a snapshot.
The queue message is logged at INFO and can trigger before the first token.
The snapshot contains Python stacks from EngineCore and its registered workers.
Linux and the container security profile must allow pidfd operations. Each
session keeps rolling files for its processes. Retain completed session
directories according to your operating policy.

For automatic recovery, point `TRITON_VLLM_RECOVERY_CONFIG` at an
operator-managed JSON file. Use Triton explicit model control and enable
recovery only for models with one loaded version. Each entry carries the
parameters from the last successful load, including any `config` and
`file:...` overrides. An empty map uses the files in the model repository.

```json
{"MODEL_NAME": {"parameters": {}}}
```

After vLLM confirms engine failure, a separate local process checks the
affected model and makes one bounded unload and load attempt. It waits for
model readiness. The helper uses the Triton HTTP API on loopback
(`TRITON_HTTP_PORT`, default `8000`). A stalled-stream warning alone only
triggers diagnostics. Watch `backend.model_recovery_failed` for failures.
Remove the entry before planned manual model control and serialize that
operation with the same lock. The lock is under
`/tmp/triton-vllm-recovery-<uid>/` and is named by the hex SHA-256 of
`<port>/<model name>`. The Triton Model Control API has no conditional unload.

## Gateway generation timeouts

When a generation limit expires, the gateway cancels the gRPC call or closes
the HTTP connection to Triton and logs
`triton.generation.timeout` with the model, operation, transport, elapsed time in
`elapsed_seconds`, and the timeout reason in `reason`.

| Reason | Meaning |
| --- | --- |
| `first_token_timeout` | Generation did not produce a token within the first-token limit |
| `generation_idle_timeout` | Generation stopped producing new tokens after making progress |
| `request_timeout` | The generation call reached its total duration limit |

Triton forwards gRPC cancellation to compatible backends. Closing an HTTP
connection bounds the gateway's wait. Engine cancellation over this transport
depends on the upstream implementation.

Allow headroom for gateway queueing and preprocessing when setting total
timeouts in clients and proxies. For SSE, also allow enough time for the first
event and pauses between events. The gateway may buffer early tokens before
sending them to clients. See [Gateway and transport settings](configuration.md#gateway-and-transport).
