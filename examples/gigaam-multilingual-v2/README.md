# GigaAM-Multilingual-v2 on Triton

**Language:** English | [Русский](README.ru.md)

This full-context RNNT profile runs inside Triton through the Python backend.
The model package targets Linux x86-64 and CPython 3.12. The supplied
configuration runs on the GPU selected by Triton and uses CUDA 13 and cuDNN 9.
To serve on CPU, set `instance_group [{ kind: KIND_CPU count: 1 }]` in
`config.pbtxt`. The adapter uses the same FP32 graphs with
`CPUExecutionProvider`, two intra-op threads, and CPU audio preprocessing.

## Prepare the model package

Use a full-context FP32 export of [the pinned RNNT checkpoint](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/tree/c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8).
For an existing export, keep the graph filenames, all external data files and
both tokenizers together. The config expects the graph stem
`multilingual_v2_rnnt` and the profile uses the export's `auto` language default.

To export from the checkpoint, download the pinned snapshot and verify that
`model.safetensors` has SHA-256
`1ea6b24faa308791b02e6916450a63b2a2ff401a7d890e08deaf34fc2acfe869`.
Use a separate CPU export environment with PyTorch 2.14.0, Transformers 4.57.6
and ONNX 1.19.1. Review the snapshot's model code before enabling it for export.

```bash
python - "$snapshot" "$graphs_dir" <<'PY'
import sys

import torch
from transformers import AutoModel

checkpoint = AutoModel.from_pretrained(sys.argv[1], local_files_only=True, trust_remote_code=True, device="cpu")
checkpoint.eval()
checkpoint.set_language("auto")
checkpoint.model.cfg.model_name = "multilingual_v2_rnnt"
checkpoint.to_onnx(sys.argv[2], dtype=torch.float32, streaming=False)
PY
```

Create a new `gigaam-multilingual-v2` directory in the target model repository.
Copy [config.pbtxt](config.pbtxt) and [1/model.py](1/model.py), then stage the
export under `1/graphs` and the model-local dependencies under `1/runtime`.

```text
gigaam-multilingual-v2/
├── config.pbtxt
└── 1/
    ├── model.py
    ├── graphs/
    │   ├── multilingual_v2_rnnt.yaml
    │   ├── multilingual_v2_rnnt_encoder.onnx
    │   ├── multilingual_v2_rnnt_advance.onnx
    │   ├── multilingual_v2_rnnt_e2e_tokenizer.model
    │   ├── multilingual_v2_rnnt_raw_tokenizer.model
    │   └── ... (all external tensor data referenced by the ONNX graphs)
    └── runtime/
        ├── gigaam/
        ├── onnxruntime/
        └── ... (model-local Python dependencies and licenses)
```

Install the model-local dependencies from a prepared wheelhouse during
packaging. Point `model_dir` to the new model directory and `gigaam_source` to
the source checkout. The remaining dependencies come from Unified.
[Pinned GigaAM source](https://github.com/salute-developers/GigaAM/tree/e9bbf2e773eedd217c6f0d3b89b9728c41332b7d)

```bash
(
set -eu
ort_wheel="$wheelhouse/onnxruntime_gpu-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl"
printf '%s  %s\n' 09637f3e38a1addc308dec5ef825a36eeb786e9615f45ec76aa29909df5cdd36 \
  "$ort_wheel" | sha256sum --check
python3.12 -m pip install --no-index --find-links "$wheelhouse" \
  --no-deps --target "$model_dir/1/runtime" "$ort_wheel" \
  hydra-core==1.3.2 omegaconf==2.3.0 antlr4-python3-runtime==4.9.3
cp -a "$gigaam_source/gigaam" "$model_dir/1/runtime/"
cp "$gigaam_source/LICENSE" "$model_dir/1/runtime/LICENSE-gigaam"
cp "$snapshot/LICENSE" "$model_dir/LICENSE-model"
)
```

## Serve and check

Load the model in Triton. To expose `/v1/audio/transcriptions`, merge the
[example profile](gateway-audio-models.json) into `GATEWAY_AUDIO_TRANSCRIPTION_MODELS`.
Keep the decoded-audio limit aligned with `config.pbtxt` when changing the
25-second value.

```bash
curl http://localhost:8080/v1/audio/transcriptions \
  -F 'model=gigaam-multilingual-v2' \
  -F 'file=@sample.wav'
```

Direct Triton requests take 16 kHz mono `audio_batch` (FP32), the exact sample
count in `audio_lengths` (INT64), and an optional `LANGUAGE` (BYTES). They return
`texts` and `raw_texts`. The gateway returns formatted `texts` in `json` or
`text` and uses the model's default language. The direct `LANGUAGE` input can
select a language for an individual Triton request.

Check `READY` and the provider in the startup log. For GPU, also check
positive CUDA node assignments and parity with a CPU reference. Verify both
output heads, empty text on silence, and `INVALID_ARGUMENT` for a mismatched
length or a clip beyond the profile limit.

For the outcome of requests handled by this model, use
`triton_asr_requests_total{model,version,instance,outcome}` with `success`,
`invalid_argument` or `error`. Sum across `instance` when reporting per model
version. The model counter records the response outcome when the adapter
handles a request.

### Chat Completions

To use the same ASR profile for audio attached to
`POST /v1/chat/completions`, merge this setting into the `gateway.json` of the
chat model served by `vllm_multimodal`.

```json
{
  "vllm_multimodal": {
    "audio_asr_profile": "gigaam-multilingual-v2"
  }
}
```

Send the chat model's name in the request's `model` field and attach the
recording as an `input_audio` content part. GigaAM transcribes each attachment
through Triton. The chat model receives the transcript in the corresponding
content position and starts its response after transcription. The example
profile limits each attachment to 25 seconds. The chat model's aggregate audio
limit also applies. [Audio settings](../../docs/configuration.md#gatewayjson)

For the audio track of a `video_url` attachment, also set
`vllm_multimodal.video_audio_transcription` to `true`.
