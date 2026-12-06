# Triton Gateway Request Examples

**Language:** English | [Русский](REQUEST_EXAMPLES.md)

These examples provide quick gateway checks. Replace model names, paths, hosts,
and tokens for your environment.

```bash
export GATEWAY_URL="http://127.0.0.1:8080"
export MODEL="Qwen3-32B-FP8"
```

## Text Chat

```bash
curl -s "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$MODEL"'",
    "messages": [
      {"role": "user", "content": "Who are you?"}
    ],
    "max_tokens": 256,
    "temperature": 0.2
  }' | jq
```

## Structured JSON Output

`json_schema` is forwarded as constrained decoding, not only as a prompt
instruction. The response content is still a JSON string and can be decoded
with `jq -r ... | fromjson`:

```bash
curl -s "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$MODEL"'",
    "messages": [
      {"role": "user", "content": "Return the city and temperature: Moscow, 18 C."}
    ],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "weather",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "city": {"type": "string"},
            "temperature_c": {"type": "number"}
          },
          "required": ["city", "temperature_c"],
          "additionalProperties": false
        }
      }
    },
    "max_tokens": 128
  }' | jq -r '.choices[0].message.content | fromjson'
```

## Reasoning Models

The server-side policy is configured in the model's `gateway.json`. With
`reasoning.mode=separate`, reasoning is returned in
`message.reasoning_content` and the final answer remains in
`message.content`:

```bash
curl -sS "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$MODEL"'",
    "messages": [
      {"role": "user", "content": "Calculate 37 * 48 and give a short answer."}
    ],
    "max_tokens": 1024
  }' | jq '{
    reasoning: .choices[0].message.reasoning_content,
    answer: .choices[0].message.content,
    status: .reasoning_status
  }'
```

Set `"include_reasoning": false` to hide reasoning for one request without
changing the server policy.

### Qwen3.6-27B-FP8: thinking on and off

Load `Qwen3.6-27B-FP8` once with its supported switchable chat template and
place the policy from [`gateway.reasoning.json`](gateway.reasoning.json) in the
model's `gateway.json`. Its `separate` mode permits either generation choice.
Check that `GATEWAY_REASONING_MODE` does not override it with `disabled`.
The two complete request files address the same loaded model:

```bash
# Run from the repository root.
curl -sS "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data-binary @examples/qwen3.6-27b-thinking/request-thinking.json | jq

curl -sS "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data-binary @examples/qwen3.6-27b-thinking/request-no-thinking.json | jq
```

[Thinking on](qwen3.6-27b-thinking/request-thinking.json) sets
`chat_template_kwargs.enable_thinking: true` and `include_reasoning: false`:
the model still thinks, but the response hides its reasoning.
[Thinking off](qwen3.6-27b-thinking/request-no-thinking.json) sets
`enable_thinking: false` and `include_reasoning: true`: requesting visibility
does not create reasoning. To inspect generated reasoning in the first
request under `separate`, change `include_reasoning` to `true`.
No model reload or shared configuration change occurs between requests.
Effort is omitted because it must be supported by the actual template;
`high` and `xhigh` are not interchangeable. These are request examples,
not GPU benchmark results.

### OpenAI SDK and LiteLLM

With the standard OpenAI SDK, `extra_body` is a client argument merged into
the HTTP body's top level. The gateway expects top-level
`chat_template_kwargs`, not a literal nested `extra_body` JSON object:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="dummy")
response = client.chat.completions.create(
    model="Qwen3.6-27B-FP8",
    messages=[{"role": "user", "content": "Calculate 37 * 48."}],
    max_tokens=1024,
    extra_body={
        "chat_template_kwargs": {"enable_thinking": True},
        "include_reasoning": False,
        "top_k": 20,
    },
    presence_penalty=0.0,
)
```

For LiteLLM use the `openai/` route in
[`litellm.config.yaml`](litellm.config.yaml) with `drop_params: false`.
Depending on LiteLLM's model parameter detection, passing top-level
`reasoning_effort` may also require route-level
`allowed_openai_params: [reasoning_effort]`. This only enables forwarding;
the gateway still validates effort against the actual model/template.
Use `reasoning_effort` only with a supporting template, and keep
`chat_template_kwargs` in `extra_body` when calling through the SDK.
HTTP body forwarding was checked locally with LiteLLM `1.103.0` and OpenAI
SDK `2.54.0`; it does not establish GPU inference behavior.
For detailed validation and policy constraints, see
[configuration](../docs/configuration.md#per-request-qwen-thinking).

## Lora adapter

```bash
curl -s "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$MODEL"'",
    "messages": [
      {"role": "user", "content": "Who are you?"}
    ],
    "max_tokens": 256,
    "temperature": 0.2,
    "lora_name": "finetuned-lora-name"
  }' | jq
```

`"lora_name"` parameter is passsed to Triton that can handle it. For instance, VLLM backend finds and loads specific LoRA adapter by using `multi_lora.json` file inside the model directory.  

## Embeddings with a LoRA adapter

Use the bundled `vllm_multimodal` backend for embedding LoRA. The stock Triton
`vllm` backend does not forward an embedding adapter to the engine; the gateway
returns HTTP 400 for `lora_name` on that backend instead of returning base-model
vectors silently. Requests without `lora_name` keep using the base model.

For a pooling model that supports LoRA in vLLM, set
`backend: "vllm_multimodal"` in `config.pbtxt`. Add `"enable_lora": true` and
`"runner": "pooling"` to its `model.json`, retaining the model path and other
engine settings. In the pinned vLLM 0.29 runtime, `runner` is a supported engine
option; do not add the legacy `task` option. If the engine detects the task
automatically and no task is specified, the gateway leaves task validation to
the backend. An explicit generation-only configuration still rejects embeddings.

Place `multi_lora.json` in the Triton model directory (alongside `config.pbtxt`)
with adapter names mapped to local paths visible inside the container:

```json
{"embedding-adapter": "/models/adapters/embedding-adapter"}
```

```bash
curl -sS "$GATEWAY_URL/v1/embeddings" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "embedding-model",
    "input": ["search query", "document text"],
    "lora_name": "embedding-adapter"
  }' | jq
```

Unknown adapters or disabled LoRA return HTTP 400. The model architecture and
adapter must support pooling LoRA; a generation adapter alone does not turn a
generation-only model into an embedding model.

## Image: Base64 Data URL

```bash
base64 -w0 /path/to/image.jpg > /tmp/image.b64

python3 - <<'PY'
import json
from pathlib import Path

image_b64 = Path("/tmp/image.b64").read_text().strip()
payload = {
    "model": "Qwen3-VL-32B-Instruct-FP8",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image."},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64," + image_b64
                    },
                },
            ],
        }
    ],
    "max_tokens": 256,
    "temperature": 0.2,
}

Path("/tmp/vl-image-request.json").write_text(
    json.dumps(payload, ensure_ascii=False),
    encoding="utf-8",
)
PY

curl -s "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data-binary @/tmp/vl-image-request.json | jq
```

## Video: Base64 Data URL

Do not pass a large base64 value through `jq --arg`; the shell may return
`Argument list too long`. Write base64 to a file and build JSON in Python.

```bash
base64 -w0 /path/to/video.mp4 > /tmp/video.b64

python3 - <<'PY'
import json
from pathlib import Path

video_b64 = Path("/tmp/video.b64").read_text().strip()
payload = {
    "model": "Qwen3-VL-32B-Instruct-FP8",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What happens in this video?"},
                {
                    "type": "video_url",
                    "video_url": {
                        "url": "data:video/mp4;base64," + video_b64
                    },
                },
            ],
        }
    ],
    "max_tokens": 256,
    "temperature": 0.2,
}

Path("/tmp/vl-video-request.json").write_text(
    json.dumps(payload, ensure_ascii=False),
    encoding="utf-8",
)
PY

curl -s "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data-binary @/tmp/vl-video-request.json | jq
```

With `backend: "vllm_multimodal"`, the backend decodes the original video and
passes native video frames plus metadata to vLLM. With the stock
`backend: "vllm"`, the gateway samples frames, analyzes bounded chunks, and
reduces intermediate results. Relevant settings include
`VLLM_MEDIA_VIDEO_FPS`, `VLLM_MEDIA_VIDEO_MAX_FRAMES`,
`VLLM_MEDIA_VIDEO_CHUNK_FRAMES`, and `VLLM_MEDIA_VIDEO_MAX_PIXELS`.

## PDF: Base64 Data URL

PDF uses the `data:application/pdf;base64,...` MIME prefix. The gateway processes
the document in bounded chunks and builds one final answer for both vLLM
backends. Configure it with `VLLM_MEDIA_PDF_*` or model-local `gateway.json`.

```bash
base64 -w0 /path/to/document.pdf > /tmp/document.b64

python3 - <<'PY'
import json
from pathlib import Path

pdf_b64 = Path("/tmp/document.b64").read_text().strip()
payload = {
    "model": "Qwen3-VL-32B-Instruct-FP8",
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Summarize the document and list its main points.",
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:application/pdf;base64," + pdf_b64
                    },
                },
            ],
        }
    ],
    "max_tokens": 512,
    "temperature": 0.2,
}

Path("/tmp/vl-pdf-request.json").write_text(
    json.dumps(payload, ensure_ascii=False),
    encoding="utf-8",
)
PY

curl -s "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data-binary @/tmp/vl-pdf-request.json | jq
```

Pages do not have to fit into `max_model_len` simultaneously. One processing
chunk and the reduced intermediate results must fit. For very large document
collections, use a persistent RAG index instead.

`pdf_chunk_pages` should not exceed `limit_mm_per_prompt.image`, because every
rendered PDF page is an image:

```json
{
  "pdf_chunk_pages": 2,
  "pdf_max_pixels": 262144,
  "pdf_chunk_max_tokens": 256,
  "limit_mm_per_prompt": {
    "image": 2,
    "video": 1
  }
}
```

If one chunk does not fit, set `pdf_chunk_pages` to `1` or reduce
`pdf_max_pixels`. If final reduction does not fit, lower
`pdf_chunk_max_tokens` or increase `max_model_len` when GPU memory permits.

## PDF: OpenAI-Style `file`

Use this form for clients that send PDF as a `file` content part. An explicit
`application/pdf` MIME is preferred. The gateway also validates the `%PDF-`
signature when a client sends an incorrect MIME.

```bash
base64 -w0 /path/to/document.pdf > /tmp/document.b64

python3 - <<'PY'
import json
from pathlib import Path

pdf_b64 = Path("/tmp/document.b64").read_text().strip()
payload = {
    "model": "Qwen3-VL-32B-Instruct-FP8",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize this PDF and list risks."},
                {
                    "type": "file",
                    "file": {
                        "filename": "document.pdf",
                        "file_data": "data:application/pdf;base64," + pdf_b64,
                    },
                },
            ],
        }
    ],
    "max_tokens": 512,
    "temperature": 0.2,
}

Path("/tmp/vl-pdf-file-request.json").write_text(
    json.dumps(payload, ensure_ascii=False),
    encoding="utf-8",
)
PY

curl -s "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data-binary @/tmp/vl-pdf-file-request.json | jq
```

## PDF: Remote URL

The gateway can download a PDF for a stock `vllm` model:

```bash
curl -s "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-VL-32B-Instruct-FP8",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "Find the amount, deadlines, and obligations."
          },
          {
            "type": "pdf_url",
            "pdf_url": {
              "url": "https://example.local/docs/contract.pdf"
            }
          }
        ]
      }
    ],
    "max_tokens": 512,
    "temperature": 0.2
  }' | jq
```

The equivalent file form is
`{"type": "file", "file": {"url": "https://example.local/docs/contract.pdf"}}`.
`vllm_multimodal` accepts only embedded bytes/base64, so the gateway or client
must materialize the URL before the backend call.

## Multiple PDF Documents

Add multiple PDF parts to one `content` array. Processing passes remain bounded
by `pdf_chunk_pages` and `limit_mm_per_prompt.image`.

```json
[
  {
    "type": "text",
    "text": "Compare these contracts by amount, term, and penalties."
  },
  {
    "type": "file",
    "file": {
      "file_data": "data:application/pdf;base64,<FIRST_PDF_BASE64>"
    }
  },
  {
    "type": "file",
    "file": {
      "file_data": "data:application/pdf;base64,<SECOND_PDF_BASE64>"
    }
  }
]
```

Common failures:

- `Invalid base64 image payload`: verify unwrapped base64 and the
  `data:application/pdf;base64,` prefix.
- HTTP `413` for one page: lower `VLLM_MEDIA_PDF_MAX_PIXELS` or increase the
  model context when memory permits.
- `max_model_len` error: start a new conversation without old history, lower
  `pdf_chunk_pages` or `pdf_max_pixels`, or increase context.
- Prefer an explicit PDF data URL when a remote URL has no `.pdf` suffix.

## Audio

Qwen3-VL does not support audio regardless of backend. Use an ASR model to
produce text before chat. Native `audio` input is intended for architectures
that actually support audio in vLLM.

```bash
base64 -w0 /path/to/audio.wav > /tmp/audio.b64

python3 - <<'PY'
import json
from pathlib import Path

audio_b64 = Path("/tmp/audio.b64").read_text().strip()
payload = {
    "model": "Qwen3-VL-32B-Instruct-FP8",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Transcribe and summarize the audio."},
                {
                    "type": "audio_url",
                    "audio_url": {
                        "url": "data:audio/wav;base64," + audio_b64
                    },
                },
            ],
        }
    ],
    "max_tokens": 256,
    "temperature": 0.2,
}

Path("/tmp/vl-audio-request.json").write_text(
    json.dumps(payload, ensure_ascii=False),
    encoding="utf-8",
)
PY

curl -s "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data-binary @/tmp/vl-audio-request.json | jq
```

For MP3, use `data:audio/mpeg;base64,`.

## Embeddings

```bash
export EMBEDDING_MODEL="Qwen3-Embedding-4B"

curl -s "$GATEWAY_URL/v1/embeddings" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$EMBEDDING_MODEL"'",
    "input": "Text to embed"
  }' | jq
```

Batch request:

```bash
curl -s "$GATEWAY_URL/v1/embeddings" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$EMBEDDING_MODEL"'",
    "input": [
      "First text",
      "Second text"
    ]
  }' | jq
```

### Dense embeddings with images or video

Use a verified model such as Qwen3-VL-Embedding with the bundled
`vllm_multimodal` backend. Configure `runner: "pooling"` and `convert: "embed"`
in its `model.json`, and allow each input modality in `limit_mm_per_prompt`.
For Qwen3-VL-Embedding, add this to the model's `gateway.json`:

```json
{
  "embeddings": {
    "multimodal": {
      "enabled": true,
      "modalities": ["text", "image", "video"],
      "default_instruction": "Represent the user's input.",
      "add_generation_prompt": true
    }
  }
}
```

Send `messages` instead of `input`. Each request encodes one user message,
with an optional preceding system instruction. The checkpoint's chat template
formats the input:

```json
{
  "model": "Qwen3-VL-Embedding-2B",
  "messages": [{
    "role": "user",
    "content": [{
      "type": "image_url",
      "image_url": {"url": "https://example.com/page.png"}
    }]
  }]
}
```

For video, use the `video_url` content type and field. You can add a `text`
part to combine a caption with the media. The response has the same dense
embedding format as text requests. Send this extension using an HTTP POST
to `/v1/embeddings`.

## Hybrid and sparse embeddings

`BAAI/bge-m3` can return a dense vector, lexical sparse weights, or both from
the dedicated endpoint. Use the native
[`vllm_multimodal` profile](bge-m3-vllm-multimodal/README.md) or the
[`Python fallback`](bge-m3-hybrid/README.md).

```bash
export EMBEDDING_MODEL="bge-m3"

curl -s "$GATEWAY_URL/v1/hybrid_embeddings" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$EMBEDDING_MODEL"'",
    "input": [
      "First text",
      "Second text"
    ],
    "output_types": ["dense", "sparse"]
  }' | jq
```

Through LiteLLM, configure the exact pass-through route from
[`litellm.config.yaml`](litellm.config.yaml), then use the same request body:

```bash
curl -s "$LITELLM_URL/v1/hybrid_embeddings" \
  -H "Authorization: Bearer $LITELLM_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bge-m3",
    "input": "Text for lexical retrieval",
    "output_types": ["sparse"],
    "sparse_top_k": 256
  }' | jq
```

`return_sparse: true` is accepted as a compatibility alias for
`output_types: ["dense", "sparse"]`. `output_type` accepts `dense`, `sparse`,
or `hybrid`. Send these extensions to the hybrid endpoint, not to the standard
`/v1/embeddings` route; the latter deliberately remains dense-only.

The OpenAI Python package does not contact OpenAI when `base_url` points to the
local LiteLLM proxy. Its regular method remains suitable for dense output. Use
the low-level client method for the custom hybrid response:

```python
import os
from typing import Any

from openai import OpenAI

client = OpenAI(
    base_url=os.environ["LITELLM_URL"].rstrip("/") + "/v1",
    api_key=os.environ["LITELLM_TOKEN"],
)

dense = client.embeddings.create(model="bge-m3", input="Dense text")
hybrid = client.post(
    "/hybrid_embeddings",
    cast_to=dict[str, Any],
    body={
        "model": "bge-m3",
        "input": "Text for hybrid retrieval",
        "output_types": ["dense", "sparse"],
        "sparse_top_k": 256,
    },
)
```

## Rerank

```bash
export RERANK_MODEL="bge-reranker-v2-m3-python"

curl -s "$GATEWAY_URL/v1/rerank" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$RERANK_MODEL"'",
    "query": "What is Docker?",
    "documents": [
      "Docker is an application containerization platform.",
      "Kubernetes orchestrates containers in a cluster.",
      "PostgreSQL is a relational database."
    ],
    "top_n": 2
  }' | jq
```

Through an authenticated LiteLLM proxy:

```bash
export LITELLM_URL="https://litellm.example.com"
export LITELLM_TOKEN="sk-..."

curl -s "$LITELLM_URL/v1/rerank" \
  -H "Authorization: Bearer $LITELLM_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bge-reranker-v2-m3-python",
    "query": "What is Docker?",
    "documents": [
      "Docker is an application containerization platform.",
      "Kubernetes orchestrates containers in a cluster.",
      "PostgreSQL is a relational database."
    ],
    "top_n": 2
  }' | jq
```

## Tool Calling

```bash
curl -s "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$MODEL"'",
    "messages": [
      {
        "role": "user",
        "content": "What is the current weather in London in celsius?"
      }
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_current_weather",
          "description": "Get the current weather in a given location",
          "parameters": {
            "type": "object",
            "properties": {
              "location": {
                "type": "string",
                "description": "The city and country, for example London, UK"
              },
              "unit": {
                "type": "string",
                "enum": ["celsius", "fahrenheit"]
              }
            },
            "required": ["location"]
          }
        }
      }
    ],
    "tool_choice": "auto",
    "temperature": 0.1
  }' | jq
```

A successful response contains `choices[0].message.tool_calls` with the function
name and JSON arguments. The gateway formats the call but does not execute the
function. Your orchestration layer must run it and send a `role: "tool"` result
back to the model.
