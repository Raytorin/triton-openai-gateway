# Примеры запросов к Triton Gateway

**Язык:** [English](REQUEST_EXAMPLES.en.md) | Русский

Ниже примеры для быстрого тестирования gateway. Заменяй `MODEL`, `HOST`, пути к файлам и токены под свое окружение.

Базовые переменные:

```bash
export GATEWAY_URL="http://127.0.0.1:8080"
export MODEL="Qwen3-32B-FP8"
```

## Chat: обычный текст

```bash
curl -s "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$MODEL"'",
    "messages": [
      {"role": "user", "content": "Кто ты?"}
    ],
    "max_tokens": 256,
    "temperature": 0.2
  }' | jq
```

## Structured JSON Output

`json_schema` передаётся в constrained decoding, а не только добавляется в
prompt как инструкция. Поле `message.content` остаётся JSON-строкой, которую
можно разобрать через `jq`:

```bash
curl -s "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$MODEL"'",
    "messages": [
      {"role": "user", "content": "Верни город и температуру: Москва, 18 C."}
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

## Reasoning-модели

Серверная policy задаётся в `gateway.json` модели. При
`reasoning.mode=separate` рассуждение возвращается в
`message.reasoning_content`, а итоговый ответ остаётся в
`message.content`:

```bash
curl -sS "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$MODEL"'",
    "messages": [
      {"role": "user", "content": "Вычисли 37 * 48 и дай краткий ответ."}
    ],
    "max_tokens": 1024
  }' | jq '{
    reasoning: .choices[0].message.reasoning_content,
    answer: .choices[0].message.content,
    status: .reasoning_status
  }'
```

Передайте `"include_reasoning": false`, чтобы скрыть reasoning в одном
запросе, не меняя серверную policy.

### Qwen3.6-27B-FP8: thinking включён и выключен

Один раз загрузите `Qwen3.6-27B-FP8` с поддерживаемым переключаемым chat template
и поместите policy из [`gateway.reasoning.json`](gateway.reasoning.json) в
`gateway.json` модели. Режим `separate` разрешает оба варианта генерации.
Проверьте, что `GATEWAY_REASONING_MODE` не заменяет его на `disabled`.
Два полных файла запроса обращаются к одной загруженной модели:

```bash
# Выполняйте из корня репозитория.
curl -sS "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data-binary @examples/qwen3.6-27b-thinking/request-thinking.json | jq

curl -sS "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data-binary @examples/qwen3.6-27b-thinking/request-no-thinking.json | jq
```

[Thinking включён](qwen3.6-27b-thinking/request-thinking.json):
`chat_template_kwargs.enable_thinking: true` и `include_reasoning: false`.
Модель продолжает рассуждать, но ответ скрывает reasoning.
[Thinking выключен](qwen3.6-27b-thinking/request-no-thinking.json):
`enable_thinking: false` и `include_reasoning: true`. Запрос видимости не
создаёт reasoning. Чтобы увидеть рассуждения первого запроса при `separate`,
замените `include_reasoning` на `true`.
Между запросами нет перезагрузки модели или изменения общей конфигурации.
Effort не задан, поскольку требуется его поддержка фактическим шаблоном;
`high` и `xhigh` не взаимозаменяемы. Это примеры запросов, а не результаты
GPU-бенчмарка.

### OpenAI SDK и LiteLLM

В стандартном OpenAI SDK `extra_body` — аргумент клиента, который объединяется
с верхним уровнем HTTP body. Gateway ожидает `chat_template_kwargs` на верхнем
уровне, а не буквальный вложенный JSON-объект `extra_body`:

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

Для LiteLLM используйте маршрут `openai/` из
[`litellm.config.yaml`](litellm.config.yaml) с `drop_params: false`.
В зависимости от определения параметров модели в LiteLLM для передачи поля
верхнего уровня `reasoning_effort` может потребоваться настройка маршрута
`allowed_openai_params: [reasoning_effort]`. Она разрешает только передачу;
gateway по-прежнему проверяет effort по фактической модели и шаблону.
Задавайте `reasoning_effort` только с поддерживающим его шаблоном, а
`chat_template_kwargs` передавайте в `extra_body` при вызове через SDK.
Передача HTTP body проверена локально с LiteLLM `1.103.0` и OpenAI SDK
`2.54.0`; это не проверка поведения GPU inference.
Подробности проверки и ограничений policy — в
[конфигурации](../docs/configuration.ru.md#thinking-qwen-на-уровне-запроса).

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

`"lora_name"` параметр передается напрямую в Triton. Например, VLLM-бэкенд определяет путь конкретного LoRA-адаптера и загружает его, ориентируясь на файл `multi_lora.json` в директории с файлами модели.  

## Embeddings с LoRA-адаптером

Для embeddings с LoRA используйте поставляемый backend `vllm_multimodal`.
Штатный backend Triton `vllm` не передаёт адаптер embeddings в engine; gateway
возвращает HTTP 400 при передаче `lora_name` этому backend, чтобы не выдавать
векторы базовой модели молча. Без `lora_name` используется базовая модель.

Для pooling-модели, поддерживающей LoRA в vLLM, укажите
`backend: "vllm_multimodal"` в `config.pbtxt`. Добавьте `"enable_lora": true` и
`"runner": "pooling"` в её `model.json`, сохранив путь к модели и остальные
настройки engine. В закреплённой версии vLLM 0.29 параметр `runner` поддерживается;
устаревший параметр `task` добавлять не нужно. Если engine определяет задачу
автоматически и она не указана явно, gateway оставляет проверку backend.
Явная конфигурация только для генерации по-прежнему запрещает embeddings.

Поместите `multi_lora.json` в каталог модели Triton (рядом с `config.pbtxt`),
сопоставив имена адаптеров с локальными путями внутри контейнера:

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

Неизвестный адаптер или отключённая LoRA возвращают HTTP 400. Архитектура модели
и адаптер должны поддерживать pooling с LoRA: адаптер для генерации сам по себе
не превращает генеративную модель в embedding-модель.

## Image: base64/data URL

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
                {"type": "text", "text": "Опиши изображение."},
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

## Video: base64/data URL

Для больших видео не передавай base64 через `jq --arg`: можно получить `Argument list too long`. Сначала сохрани base64 в файл, затем собери JSON через Python.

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
                {"type": "text", "text": "Что происходит на видео?"},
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

Для `backend: "vllm_multimodal"` исходное video декодируется новым backend и
передается в нативную video-модальность vLLM вместе с metadata. Для штатного
`backend: "vllm"` gateway выбирает кадры, анализирует их чанками и объединяет
промежуточные результаты. Настройки обоих режимов:
`VLLM_MEDIA_VIDEO_FPS`, `VLLM_MEDIA_VIDEO_MAX_FRAMES`,
`VLLM_MEDIA_VIDEO_CHUNK_FRAMES` и `VLLM_MEDIA_VIDEO_MAX_PIXELS`.

## PDF: base64/data URL

PDF передается как `data:application/pdf;base64,...`. Для штатного `vllm` и
`vllm_multimodal` gateway рендерит страницы, анализирует их ограниченными чанками
и собирает итоговый ответ. Параметры задаются через `VLLM_MEDIA_PDF_*` или
`gateway.json` рядом с моделью.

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
                {"type": "text", "text": "Кратко перескажи документ и выдели основные пункты."},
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

Все страницы обрабатываются последовательно и не должны одновременно помещаться
в `max_model_len`. В контекст должен помещаться один чанк и итоговые сокращенные
результаты; для очень больших документов предпочтительна RAG-индексация.

Размер одного чанка регулируется параметром `pdf_chunk_pages`. Он должен соответствовать `limit_mm_per_prompt.image`, потому что каждая PDF-страница становится отдельным изображением:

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

Если один чанк не помещается в контекст, снизь `pdf_chunk_pages` до `1` или уменьши `pdf_max_pixels`. Если итоговая сборка по большому документу не помещается, снизь `pdf_chunk_max_tokens` или увеличь `max_model_len`.

## PDF: OpenAI-style `file`

Удобно для клиентов, которые отправляют PDF как content-part `file`. Предпочтителен
явный MIME `application/pdf`; при неверном MIME gateway дополнительно проверяет
сигнатуру `%PDF-` в содержимом файла.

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
                {"type": "text", "text": "Сделай краткую выжимку PDF и перечисли риски."},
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

## PDF: URL документа

В режиме штатного `vllm` gateway может скачать URL на `.pdf`:

```bash
curl -s "$GATEWAY_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-VL-32B-Instruct-FP8",
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "text", "text": "Найди в документе сумму, сроки и обязательства сторон."},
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

Та же ссылка принимается в форме `{"type": "file", "file": {"url": "https://example.local/docs/contract.pdf"}}`.
`vllm_multimodal` намеренно принимает только встроенные bytes/base64; URL для
него необходимо заранее материализовать в gateway или клиенте.

## PDF: несколько документов

Добавь несколько PDF parts в один `content`. Для обоих vLLM backend размер
каждого прохода ограничивается `pdf_chunk_pages` и
`limit_mm_per_prompt.image`.

```json
[
  {"type": "text", "text": "Сравни два договора и найди отличия по суммам, срокам и штрафам."},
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

Типовые проблемы:

- `Invalid base64 image payload`: проверь, что base64 без переносов или собран через Python, и есть префикс `data:application/pdf;base64,`.
- HTTP 413 для одной страницы: уменьши `VLLM_MEDIA_PDF_MAX_PIXELS` или увеличь `max_model_len`.
- Ошибка про `max_model_len`: начни новый диалог без старой истории, снизь `pdf_chunk_pages`, снизь `pdf_max_pixels` или увеличь `max_model_len`.
- URL без суффикса `.pdf` лучше заменить на data URL с явным MIME `application/pdf`.

## Audio: примечание

Qwen3-VL не поддерживает audio независимо от выбранного backend. Для него
рабочий сценарий: ASR-модель переводит аудио в текст, затем текст отправляется в
chat-модель. Нативный `audio` input нового backend предназначен для архитектур,
которые действительно поддерживают audio в vLLM.

Если gateway настроен на обработку `audio_url`, тестовый запрос может выглядеть так:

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
                {"type": "text", "text": "Расшифруй аудио и кратко опиши смысл."},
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

Для `mp3` поменяй MIME на `data:audio/mpeg;base64,`.

## Embeddings

```bash
export EMBEDDING_MODEL="Qwen3-Embedding-4B"

curl -s "$GATEWAY_URL/v1/embeddings" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$EMBEDDING_MODEL"'",
    "input": "Тестовый текст для embedding"
  }' | jq
```

Пакетный запрос:

```bash
curl -s "$GATEWAY_URL/v1/embeddings" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$EMBEDDING_MODEL"'",
    "input": [
      "Первый текст",
      "Второй текст"
    ]
  }' | jq
```

### Dense-эмбеддинги изображений и видео

Используйте проверенную модель с бэкендом `vllm_multimodal`, например
Qwen3-VL-Embedding. Задайте `runner: "pooling"` и `convert: "embed"` в
`model.json` и разрешите нужные модальности через `limit_mm_per_prompt`.
Для Qwen3-VL-Embedding добавьте в `gateway.json`:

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

Передайте `messages` вместо `input`. Запрос кодирует одно сообщение
пользователя. Перед ним можно указать системную инструкцию. Gateway формирует
вход по шаблону модели.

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

Для видео используйте тип и поле `video_url`. Если вместе с вложением нужен
текст, добавьте часть `text`. Ответ возвращает dense-эмбеддинг в том же формате,
что и текстовый запрос. Отправляйте запрос через HTTP POST на `/v1/embeddings`.

## Гибридные и sparse embeddings

`BAAI/bge-m3` может вернуть dense-вектор, лексические sparse-веса либо оба
представления через отдельный endpoint. Используйте нативный
[профиль `vllm_multimodal`](bge-m3-vllm-multimodal/README.ru.md) либо
[Python fallback](bge-m3-hybrid/README.ru.md).

```bash
export EMBEDDING_MODEL="bge-m3"

curl -s "$GATEWAY_URL/v1/hybrid_embeddings" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$EMBEDDING_MODEL"'",
    "input": [
      "Первый текст",
      "Второй текст"
    ],
    "output_types": ["dense", "sparse"]
  }' | jq
```

Для вызова через LiteLLM настройте точный pass-through route из
[`litellm.config.yaml`](litellm.config.yaml), затем отправьте тот же JSON:

```bash
curl -s "$LITELLM_URL/v1/hybrid_embeddings" \
  -H "Authorization: Bearer $LITELLM_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bge-m3",
    "input": "Текст для лексического поиска",
    "output_types": ["sparse"],
    "sparse_top_k": 256
  }' | jq
```

`return_sparse: true` поддерживается как совместимый alias для
`output_types: ["dense", "sparse"]`. Поле `output_type` принимает `dense`,
`sparse` или `hybrid`. Эти расширения передаются в hybrid endpoint, а не в
стандартный `/v1/embeddings`, который намеренно остаётся dense-only.

Пакет OpenAI Python не обращается к OpenAI, когда `base_url` указывает на
локальный LiteLLM. Обычный метод подходит для dense-ответа, а custom hybrid
response вызывается низкоуровневым методом клиента:

```python
import os
from typing import Any

from openai import OpenAI

client = OpenAI(
    base_url=os.environ["LITELLM_URL"].rstrip("/") + "/v1",
    api_key=os.environ["LITELLM_TOKEN"],
)

dense = client.embeddings.create(model="bge-m3", input="Текст для dense")
hybrid = client.post(
    "/hybrid_embeddings",
    cast_to=dict[str, Any],
    body={
        "model": "bge-m3",
        "input": "Текст для гибридного поиска",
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
    "query": "Что такое Docker?",
    "documents": [
      "Docker - это платформа контейнеризации приложений.",
      "Kubernetes управляет контейнерами в кластере.",
      "PostgreSQL - это реляционная база данных."
    ],
    "top_n": 2
  }' | jq
```

Если используется LiteLLM с авторизацией:

```bash
export LITELLM_URL="https://litellm.example.com"
export LITELLM_TOKEN="sk-..."

curl -s "$LITELLM_URL/v1/rerank" \
  -H "Authorization: Bearer $LITELLM_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bge-reranker-v2-m3-python",
    "query": "Что такое Docker?",
    "documents": [
      "Docker - это платформа контейнеризации приложений.",
      "Kubernetes управляет контейнерами в кластере.",
      "PostgreSQL - это реляционная база данных."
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
                "description": "The city and state, e.g. San Francisco, CA"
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

Ожидаемый успешный результат: `choices[0].message.tool_calls` с именем функции и JSON-аргументами. Gateway только формирует tool call. Саму функцию, например получение погоды, должен выполнить внешний orchestration слой.
