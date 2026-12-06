# Structured decisions

`POST /v1/systemone` accepts shared `state` and named `questions`. The model scores the supplied options and returns an answer keyed by each question ID. Use the model's public name in `model`.

```json
{
  "model": "decision-model",
  "state": "The customer was charged twice.",
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Which team should handle this?",
      "criteria": {
        "billing": "Payments and refunds",
        "technical": "Connection and sign-in problems"
      }
    },
    "duplicate": {
      "type": "noul",
      "instructions": "Is this a duplicate charge?"
    }
  }
}
```

The available question types depend on the model profile.

| Type | Criteria | Outcome |
| --- | --- | --- |
| `choice` | Two or more option IDs and descriptions | The selected option ID |
| `noul` | Optional descriptions under `true` and `false` | The probability of an affirmative answer |
| `score` | An ordered list of at least two level descriptions | The expected level on a scale that starts at zero |
| `ranking` | Candidate IDs and descriptions or an ordered list of descriptions | Candidate IDs ranked by score |

Probabilities are conditional on the supplied options. When the backend returns raw scores, they retain the model's units. FRIDA's margins and the raw token probability mass from a token-scoring model have different interpretations.

## Model profile

Set `systemone` in the model's `gateway.json` beside `model.json`. Choose the adapter, enabled operations, and input modalities explicitly. Set `max_questions`, `max_options_per_question`, `max_images`, and `max_image_bytes` to match the verified model limits. The last field caps the total decoded size of the images in a request. For image-enabled profiles, pass inline base64 attachments in `images`.

The underlying Triton model exposes `decision_request` as a single BYTES value containing the JSON request and returns one JSON object in `text_output`. The bundled `vllm_multimodal` backend declares the optional input when Triton auto-completion is enabled. With manual configuration, add `decision_request` as an optional `TYPE_STRING` input with `dims: [1]`.

### FRIDA Decisions

Use the checkpoint's official vLLM IO processor in a compatible model runtime. The adapter retains the plugin's answers, calibration, margins, and usage.

When the plugin expands a decision into multiple prompts, `systemone.max_concurrent_prompts` caps simultaneous prompt preparation and inference for the loaded model across requests. The default is 4 and the supported range is 1–32. The adapter returns results to the plugin in the order it supplied the prompts.

```json
{
  "systemone": {
    "enabled": true,
    "adapter": "io_processor",
    "io_processor_plugin": "frida_decisions_v2",
    "operations": ["choice", "noul", "score", "ranking"],
    "modalities": ["text", "image"],
    "max_images": 16
  }
}
```

Use the model's local `vllm_config.json` and `base` tokenizer directory. Set `runner` to `pooling` and `io_processor_plugin` to the registered plugin name in `model.json`. Enable the plugin's architecture registration with `VLLM_PLUGINS=frida_decisions_v2` in the dedicated runtime. Apply the author's runtime constraints, including disabled prefix caching and chunked prefill. FRIDA Decisions requires an optional environment with the official plugin and its FLA and Accelerate dependencies. Verify the dependency set and GPU runtime together before registering the model. [Upstream model configuration](https://huggingface.co/ai-forever/FRIDA-Decisions-V2-1.8B) · [Plugin release](https://github.com/ai-forever/FRIDA/releases/tag/decisions-v0.5.0)

### T-Decision

For the direct token-logprobs adapter set `adapter` to `token_logprobs`, `profile` to `new256`, `operations` to `["choice", "noul", "score"]`, and `modalities` to `["text"]`. Set `labels` to the ordered single-token label strings from the checkpoint's `new256-profile.json`. The backend resolves each label with the actual checkpoint tokenizer after the answer prefix. An optional parallel `label_token_ids` list verifies the expected IDs. Set `prompt_template` to override the format for a model with a different prompt contract. It takes `{state}`, `{instructions}`, and `{options}`.

For the published T-Decision checkpoints, copy `labels` from that file and use `token_ids` as `label_token_ids`. Keep the two arrays in the original order.

For workloads that repeat identical prompts, set `systemone.label_token_cache_bytes` to give each loaded model instance an in-memory cache for verified label IDs. The default is `0` (off), and the maximum is 16 MiB per instance. The cache keys contain the rendered request text and the ordered labels. Enable it only where keeping recent prompts in memory is acceptable and the checkpoint tokenizer stays fixed while the model is loaded. Each request still checks the configured IDs, encodes the base prompt and runs inference.

Set `runner` to `generate` and `logprobs_mode` to `raw_logprobs` in the model's engine configuration. For bidirectional prefill, disable prefix caching and chunked prefill. This adapter supports text inputs and scores every candidate at the first output token. [Upstream checkpoint and adapter](https://huggingface.co/t-tech/T-Decision-1-4B)
