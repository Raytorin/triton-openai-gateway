# Dense and late-interaction pooling

`POST /v1/pooling` accepts one `messages` conversation or `input` containing
text or token IDs. A batch of strings or token sequences is processed in input
order. The `messages` form accepts one user turn and an optional system
instruction. It uses the checkpoint's chat template and the modalities enabled
for the model. The response includes prompt token usage and one indexed item
per input.

| Task | Output per item |
| --- | --- |
| `embed` | `data` contains one dense vector. |
| `token_embed` | `data` contains a matrix of token vectors. |
| `plugin` | `dense` contains one vector and `multivector` contains the matrix produced by the FRIDA joint head. |

Results use JSON numeric arrays. The service rejects unsupported tasks,
modalities and encodings. It also rejects a result that exceeds the configured
size limit. Plan vector storage and MaxSim scoring separately from this API.

The Gateway reads FP32 output tensors when the Triton model advertises
`pooling_embedding` for dense vectors or `pooling_multivector` for token
vectors. The joint task requires both. The bundled backend declares them in
auto-completion. If auto-completion is disabled, declare the outputs with
`TYPE_FP32` and dimensions `[-1]` and `[-1, -1]` respectively, or keep the
existing JSON transport through `text_output`. Both paths return the same
HTTP response format.

## Native token embeddings

Use the bundled Triton `vllm_multimodal` backend and an upstream-compatible
checkpoint such as Tomoro ColQwen3. Set the vLLM runner to `pooling` in
`model.json`, allow the model's supported media in `limit_mm_per_prompt`, and
add a profile to `gateway.json`:

```json
{
  "pooling": {
    "tasks": ["token_embed"],
    "modalities": ["text", "image"],
    "default_task": "token_embed",
    "max_batch_size": 4,
    "max_output_values": 4000000
  }
}
```

The upstream Tomoro 4B and 8B checkpoints declare `ColQwen3`. OpenSearch
Ops-Colqwen3-4B declares `OpsColQwen3Model`. Unified registers both names
directly, so those checkpoints use their original architecture metadata.

`max_batch_size` defaults to 16 and supports 1–64 inputs. `max_output_values`
defaults to 4,000,000 scalars across the response. Set a smaller bound for the
model when appropriate. A single configured task is the default unless
`default_task` selects another supported task. Text `input` is passed as provided.
For `messages`, `default_instruction` can supply a system instruction and
`add_generation_prompt` controls the final checkpoint-template suffix.
Only enable video for a checkpoint and runtime that support native video pooling.

```json
{
  "model": "colqwen3",
  "task": "token_embed",
  "input": ["Find the total in this invoice", "Find the delivery date"]
}
```

For an image, send `"messages": [{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/invoice.png"}}]}]` in place of `input`.

## FRIDA joint embeddings

A separate, qualified vLLM build is required to run the upstream FRIDA adapter.
The stock vLLM 0.31 and the gateway's locked vLLM 0.32 build are outside this
runtime requirement. The latter lacks the batched token embedding head called
by upstream FRIDA. Use the two FRIDA 0.1.0 packages from commit
[`eaceecb3c1ce679889a87e42dcbc277e3cd4f850`](https://github.com/ai-forever/FRIDA/tree/eaceecb3c1ce679889a87e42dcbc277e3cd4f850/embeddings/v2/inference)
as a qualification reference. The authors validated against vLLM commit
[`b7186d137addf271d4dd24c8d73c9985437baddc`](https://github.com/vllm-project/vllm/commit/b7186d137addf271d4dd24c8d73c9985437baddc).
Pin and verify wheel hashes in the target runtime lock when introducing the
optional packages. The existing image builds do not include these packages.

Enable the `frida_embeddings_v2` vLLM general plugin via `VLLM_PLUGINS`.
Use a complete local SentenceTransformers checkpoint and set
`hf_overrides.architectures` to `["Qwen35JointEmbedding"]`,
`runner` to `"pooling"` and `enable_prefix_caching` to `false` in `model.json`.
Gate the HTTP tasks with the following `gateway.json` profile:

```json
{
  "pooling": {
    "tasks": ["embed", "token_embed", "plugin"],
    "default_task": "plugin",
    "adapter": "frida",
    "modalities": ["text", "image"],
    "add_generation_prompt": true
  }
}
```

When serving FRIDA, use the checkpoint template for queries and documents.
Alternatively, send preformatted input that preserves the complete template
suffix. Use an image-only user message for image-only indexing. The author
reference exposes 2,048 dense dimensions and 128 dimensions per token.
The combined result uses one native forward pass and the upstream pack/unpack
format. Validate the runtime against a real checkpoint before deploying it.

[FRIDA checkpoint reference](https://huggingface.co/ai-forever/FRIDA-Embeddings-V2-2B)
