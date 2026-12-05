# Responses API

**Language:** English | [Русский](responses.ru.md)

`POST /v1/responses` and `POST /responses` provide stateless generation with
JSON or Responses SSE. This is a supported subset, not full OpenAI parity.
Chat, Responses, LoRA selection and admission use one generation service.

## Supported contract

| Parameter / feature | Behavior |
| --- | --- |
| `model`, string `input` | Required; uses the configured model chat template |
| Message list `input`, `instructions` | Roles: user, assistant, system, developer; developer becomes system |
| `input_text`, `output_text` | Text parts, including replay of returned assistant messages |
| `refusal`, `phase` | Assistant history can contain a refusal part and an optional `commentary` or `final_answer` phase. The model template can use the phase |
| `input_image.image_url` | HTTP(S) or image data URL; user messages only |
| `tools` | Client-executed functions. Supported `strict: true` schemas are checked before a call is returned |
| `tool_choice` | auto, none, required, or `{type: function, name: ...}` |
| `function_call`, `function_call_output` | Replay calls with matching `call_id`. Outputs can be strings or lists of `input_text` parts |
| `include` | Omitted, null, or an empty list. A nonempty list returns HTTP 400 |
| `text.format` | text, json_object, or json_schema with name/schema/strict; requires backend support for constrained output |
| `temperature`, `top_p` | Passed to the existing sampling layer |
| `max_output_tokens` | Positive integer or null; shared budget with Chat |
| `thinking_token_budget` | Optional numeric reasoning budget for models with native support |
| `lora_name` | Gateway extension; same routing as Chat |
| `metadata` | Echoed, never persisted |
| `truncation` | disabled (default) or auto; no hidden summarization |
| `stream` | `true` selects Responses SSE. Omitted, `null` or `false` selects JSON |
| `store`, `background` | Omitted/null/false only; no persistence or background execution |
| `reasoning.effort` | Uses the model's allowed values and aliases, as in Chat. Omitted/null keeps the model default |
| `parallel_tool_calls` | `false` permits at most one call per response. Omitted, `null` or `true` permits multiple |

Unsupported fields return 400 before inference: built-in tools, file_id,
input audio/video/PDF, text verbosity, nonempty
reasoning settings other than effort, previous_response_id, conversation, store=true, background=true.
Use Chat for audio/video/PDF. Retrieval/deletion/cancellation by response ID,
Conversations, compact, generated audio/images and legacy `/v1/completions`
are not supported. Functions execute in the client, never in the gateway.

The gateway checks function names, the requested tool choice and the call count
before reporting successful completion. The returned definition reports
`strict: false` when strict is omitted or null. With `strict: true` the model
generates candidate arguments normally and the gateway validates the whole
object against the schema before delivering the call. Objects must require
every declared property and set `additionalProperties: false`. The supported
subset includes nested objects and arrays, nullable types, `anyOf`, enums,
basic size and numeric bounds, and local `$ref` references. Decimal literals in
HTTP request schemas use double precision during JSON parsing. Unsupported schemas
return HTTP 400. Invalid generated calls return HTTP 502 or `response.failed`
after SSE starts. When a strict function is available, tool-call deltas are
buffered for validation while text can still stream.

**Deliberate default difference:** omitted `store` means **false**. Every turn
must contain its own history; IDs do not identify retrievable server objects.
Include the returned output items and matching function results in the next
input. Assistant text from the same response can follow its call in this
history. Include all function results before the next user or system message.
Keep the original `arguments` string
when replaying a call to retain numeric precision. Instructions are supplied by
the caller.

## Token and context policy

Chat uses `max_completion_tokens` or its legacy alias `max_tokens`; Responses
uses `max_output_tokens`. Equal Chat aliases are allowed; different values return
400. Booleans, strings, fractional/zero/negative limits are rejected. Missing/null
selects an automatic budget: min(profile default, server/model cap, free context).
Defaults are 4096 normally and 8192 with thinking; the configurable global cap
starts at 32768. This cap is an operational policy, not a model specification.

Free context uses the configured runtime window minus the rendered instructions,
tools, history, additional image reserve and safety margin (64 by default).
Media reserve subtracts placeholders already counted in the prompt. Image reserve
is a conservative estimate from the configured pixel bound, not exact processor
usage. Remaining media is recalculated after truncation. Images use the existing
bounded downloader and decoder, are resized within `image_max_pixels`, and
normalized to JPEG. `detail` is accepted; the pixel bound governs preprocessing.
Vision is detected from local `config.json` vision settings; for other runtimes
with vision support set `generation.supports_vision=true` in `gateway.json`.
`supports_vision=false` rejects images before inference.

Fitting history is preserved, even when less than the default output budget
remains. Explicit limits are never silently changed. With `truncation=auto`, only
oldest complete turns are removed; instructions, latest user turn and associated
function calls/results remain. With disabled truncation, overflow is an error.
Thinking, text and function arguments consume the same budget. A length finish
produces `status=incomplete` and `incomplete_details.reason=max_output_tokens`,
even if thinking exhausted the budget before any visible text. No automatic retry.

Gateway context rejections and recognized vLLM token-limit errors use HTTP 400
for both Chat and Responses: `error.type=invalid_request_error` and
`error.code=context_length_exceeded`. The message includes the context limit and
known token counts; LiteLLM recognizes it as `ContextWindowExceededError`.
`error.details` separates input tokens, the output budget, estimated media reserve
and the safety margin. Their `budget_tokens` sum is a context reservation, not
actual token usage. Unknown backend counts are omitted. Once SSE has started,
Chat emits an error frame; Responses emits `error` and `response.failed` with the
context code in the standalone `error` event. The terminal response uses
`invalid_prompt` and preserves the message. Internal backend diagnostics stay
in the logs.

The gateway uses token counts and finish metadata when the backend advertises
them. Otherwise it estimates usage and limit detection by retokenizing the
text. `X-Token-Usage-Source: backend-preferred` identifies this policy.
In Responses, `usage.input_tokens_details.cached_tokens_source` indicates
whether the backend reported a prefix-cache hit count. With `unavailable`,
the zero is a placeholder for the SDK. The cache-write counter also uses a
zero with `cache_write_tokens_source: unavailable`.
`X-Output-Token-Limit` and `X-Output-Token-Limit-Source` report the selected budget. Raw thinking is never
presented as an OpenAI reasoning summary. See [configuration](configuration.md)
for defaults, caps and mandatory runtime context configuration. A complete
[model configuration example](../examples/responses/gateway.json) is provided;
adjust its context window to the real runtime.

## Python example

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key=os.environ["OPENAI_API_KEY"])
response = client.responses.create(
    model="your-model", input="Say hello", store=False, max_output_tokens=128,
)
print(response.output_text)

final = None
with client.responses.create(
    model="your-model", input="Say hello", store=False, stream=True,
) as stream:
    for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="")
        elif event.type in {"response.completed", "response.incomplete", "response.failed"}:
            final = event.response
if final is None:
    raise RuntimeError("Stream ended without a terminal response")
if final.status != "completed":
    print(final.status, final.incomplete_details or final.error)
```

For tools, use flat Responses definitions (`{"type":"function","name":"..."}`),
not the nested Chat shape. For multiple turns append `response.output` as dicts
and the matching `function_call_output` items to your original input history.

## Conversation without storage

Responses requires no database or persistence volume. The client application
keeps history and resends it on each request. Send `instructions` on every turn
as well. For example:

```python
history = [{"role": "user", "content": "Name the capital of France"}]
first = client.responses.create(
    model="your-model", input=history, instructions="Answer briefly",
    store=False, max_output_tokens=128,
)
if first.status != "completed":
    raise RuntimeError(f"Response did not complete: {first.status}")
history.extend(item.model_dump(exclude_none=True) for item in first.output)
history.append({"role": "user", "content": "Which river runs through it?"})
second = client.responses.create(
    model="your-model", input=history, instructions="Answer briefly",
    store=False, max_output_tokens=128,
)
print(second.output_text)
```

When using tools, append results for every call, with matching `call_id` values,
before the next message. Do not execute an unfinished call from a response with
`status=incomplete`: its arguments may be truncated. `output_text` contains only
text; retain the full `output` to preserve function calls.

`store=false` means no persisted Responses object. It is not a logging setting:
gateway debug/prompt logging and LiteLLM logs are configured separately. Response
IDs correlate events within the current response; they cannot retrieve results
later or continue with `previous_response_id`. A repeated POST starts a new
generation; request deduplication is not provided. Applications that retry requests
must separately control repeated execution of client-side functions.

## Streaming and errors

With tools declared, streaming generation backends continue to emit
`response.output_text.delta` when the model answers in text. Function calls emit
`response.output_item.added` with the call ID and full name, followed by
`response.function_call_arguments.delta`. Accumulate argument fragments for each
item and wait for a successful terminal response before executing the functions.
An incomplete response can contain partial arguments. See the
[streaming transport and parser limits](configuration.md#chat-streaming-usage-and-errors).

Events include response.created/in_progress; output_item.added/done;
content_part.added/done; output_text.delta/done; function_call_arguments.delta/done;
and exactly one terminal response.completed/incomplete/failed. All carry increasing
`sequence_number`; item IDs, call IDs and output indices stay consistent.
The stream ends after the terminal event, without Chat's `[DONE]` sentinel.
Explicitly framed tool calls can stream argument fragments. A bare JSON document
is classified as a call or plain content at completion. The legacy Python
`chat_request` path can also buffer generation. Responses exposes reasoning
token counts when available. The stream carries text and function-call events.

Errors before headers use an HTTP error envelope. Errors after headers emit
`error`, then `response.failed`. The first event carries the gateway error code.
The terminal response uses an OpenAI `ResponseError` code, for example
`server_error` for a generation timeout or `invalid_prompt` for context overflow.
Partial output is marked incomplete, and a
failed stream has no final usage. Public errors omit backend diagnostics.
Disconnect closes the backend iterator and
releases admission, including during request preparation. gRPC cancellation is
propagated; actual generation cancellation depends on the backend and transport.
HTTP transport closure cannot guarantee immediate GPU abort.

Request IDs use existing middleware. Prometheus labels include the two fixed
routes, never individual response or item IDs.

## LiteLLM and OpenAI SDK behavior

Client versions and routing affect forwarded parameters and events:

| Path | Behavior |
| --- | --- |
| Direct gateway | Preserves explicit positive limits; rejects zero, booleans and negative values |
| LiteLLM 1.112.0, `litellm.responses` | Raises `max_output_tokens` from 1–15 to 16. It also converts `true` to 16. The gateway rejects 0, negative integers and `false` |
| LiteLLM 1.112.0, incomplete stream | Preserves the `response.incomplete` event and reason `max_output_tokens` in the tested SDK route |
| OpenAI SDK 3.62.2, `get_final_response()` | Requires `response.completed`. Consume terminal events directly to handle `response.incomplete` |

To preserve gateway parameters, use a separate
[LiteLLM passthrough route](../examples/litellm.responses-passthrough.yaml).
Use OpenAI SDK or a plain HTTP client with
`base_url=http://litellm:4000/gateway/v1`. Using `litellm.responses` as the client
can still transform parameters before sending them, even with a passthrough URL.

Passthrough forwards the gateway model name directly and skips the provider
adapter. It does not guarantee the same model aliases, cost accounting or
virtual-key restrictions as a normal provider route; verify these properties
in the deployed proxy configuration. Keep route authentication enabled. The normal
LiteLLM route does not preserve the exact small-limit contract.
