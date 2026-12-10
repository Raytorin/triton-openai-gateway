# Конфигурация

[Главная](../README.ru.md) / Конфигурация

**Язык:** [English](configuration.md) | Русский

Настройки разделены по владельцам. Triton читает `config.pbtxt`, vLLM читает
`model.json`, а gateway читает опциональный `gateway.json`. Такое разделение не
позволяет передать gateway-only ключи в аргументы engine vLLM.

## Совместимость runtime

Dockerfile закрепляет базовый образ NVIDIA Triton
`26.10-vllm-python-py3` по digest. При сборке проверяются Triton client `2.74.0`,
vLLM `0.31.0`, Transformers `5.17.0`, Torch, FlashInfer и все добавленные
зависимости для media и runtime. Замена базового образа является отдельной миграцией
совместимости, а не обычным обновлением пакета.

Сборка с закреплённым образом:

```bash
docker build -f Dockerfile.triton-gateway -t triton-openai-gateway:26.10 .
```

Меняйте базовый образ только после проверки полной матрицы runtime:

```bash
docker build \
  --build-arg BASE_IMAGE=nvcr.io/nvidia/tritonserver:TAG \
  -f Dockerfile.triton-gateway \
  -t triton-openai-gateway:custom .
```

`docker/verify-runtime.py` намеренно завершает сборку с ошибкой, если версия
пакета не совпадает с проверенной.

## Структура model repository

```text
MODEL_NAME/
├── config.pbtxt
└── 1/
    ├── model.json
    ├── gateway.json              # опционально
    ├── config.json
    ├── tokenizer_config.json
    ├── tokenizer.json
    └── веса модели...
```

Gateway читает tokenizer и metadata модели из активной числовой версии. В S3
сценарии watcher создаёт стабильную ссылку
`<watcher-root>/models-active/MODEL_NAME` после того, как Triton
материализовал версию. Корень выбирается по приоритету `WATCHER_MODEL_DIR`,
`TMP_ROOT`, `TMPDIR` Triton, затем `/tmp`.

Если в `--model-repository` указан локальный путь, watcher создаёт такую же
ссылку по списку готовых версий Triton. Из нескольких готовых версий выбирается
наибольшая. При выгрузке watcher удаляет ссылку, а файлы остаются в репозитории.
Локальный репозиторий можно монтировать только для чтения. Это работает со
штатным entrypoint образа в Docker и Kubernetes. При одновременном использовании
S3 и локальных репозиториев держите временные копии отдельно от локальных
репозиториев, чтобы watcher мог безопасно обслуживать копии S3.

Для копий S3 watcher помечает заменённые/выгруженные версии и старые
неопубликованные копии той же модели, backend и числовой версии как неактивные. Копия выбирается до
исправления пути; исходный `mtime` файла `model.json` сохраняется при записи,
поэтому исправленная копия не выглядит новее даже после перезапуска watcher.
Пометка `.watcher-retired.json` переживает перезапуск watcher и запрещает повторную
публикацию. По умолчанию удаление требует 300 секунд неизменных файлов; повторные
попытки выполняются не чаще раза в 30 секунд. Продолжение загрузки сбрасывает
этот период. Активные ссылки, открытые файлы, mmap и рабочие директории процессов
блокируют удаление; недоступные сведения о процессах также откладывают очистку.
Оставшаяся metadata пустого checkout удаляется после такого же ожидания без
рекурсивного удаления вновь появившихся версий.
Перед удалением пустого checkout общая metadata временно переносится с записью
журнала на диск. Если появляется загрузка или очистка прерывается, watcher
восстанавливает metadata перед обнаружением моделей, сохраняя более новые
файлы загрузчика. Если восстановление отложено, очистка приостанавливается,
а копии без конфига не публикуются; остальные модели с корректными конфигами
остаются доступны.

Другие числовые версии, внешние checkpoint и цели symlink сохраняются.
Для DeepSeek сохранена прежняя осторожная политика: общие checkpoint требуют
подтверждённого оператором unload. Конфиги, backend которых невозможно определить,
сохраняются; одна ошибка конфига логируется один раз до изменения файла.
Исходный S3-репозиторий не изменяется. Пометки retirement принадлежат локальным
checkout `folder*`; их нельзя копировать в исходный model repository.

## `config.pbtxt`

Используйте Triton `KIND_MODEL`, если один vLLM engine занимает несколько GPU.
Минимальный пример custom multimodal-конфигурации находится в
[`examples/vllm-multimodal-config.pbtxt`](../examples/vllm-multimodal-config.pbtxt):

```protobuf
name: "Qwen3-VL-Example"
backend: "vllm_multimodal"
max_batch_size: 0

model_transaction_policy { decoupled: true }

instance_group [{ kind: KIND_MODEL count: 1 }]

parameters [
  { key: "GPU_DEVICE_IDS" value: { string_value: "0,1" } },
  { key: "REPORT_CUSTOM_METRICS" value: { string_value: "true" } }
]
```

Для штатного backend используйте `backend: "vllm"`. `GPU_DEVICE_IDS` выбирает
устройства, видимые внутри контейнера. Значение `tensor_parallel_size` в
`model.json` должно соответствовать числу GPU, выделенных одному engine. Не
создавайте отдельный Triton instance на каждый GPU одного tensor-parallel engine.

Python-модели embeddings и rerank определяют собственные input/output tensors и
не используют приведённый vLLM-конфиг.

## `model.json`

Содержимое `model.json` передаётся в `AsyncEngineArgs` vLLM. Используйте только
аргументы, поддерживаемые закреплённой версией vLLM:

```json
{
  "gpu_memory_utilization": 0.8,
  "max_model_len": 16384,
  "tensor_parallel_size": 2,
  "dtype": "auto",
  "trust_remote_code": true,
  "max_num_seqs": 16,
  "limit_mm_per_prompt": {
    "image": 8,
    "video": 1,
    "audio": 1
  }
}
```

Watcher записывает временный локальный путь `model` во время загрузки. Для GGUF
укажите `load_format: "gguf"` и положите `.gguf` файл в директорию версии;
watcher запишет путь до конкретного файла.

Параметры ёмкости зависят от модели и оборудования. Проверяйте
`gpu_memory_utilization`, context length, parallelism, KV cache dtype,
`max_num_seqs` и мультимодальные лимиты под реалистичной нагрузкой, а не
копируйте пример без изменений.

### Structured Output

Клиент запрашивает ограниченный JSON через OpenAI-поле `response_format`.
Gateway переводит `json_object` и `json_schema` в сериализованный параметр
Triton 26.10/vLLM `structured_outputs` для backend `vllm` и
`vllm_multimodal`.

Для запроса со structured output gateway отключает thinking только на время
этого запроса, чтобы схема ограничивала видимое поле `message.content`, а не
внутренний reasoning block. Настроенная policy модели продолжает действовать
для обычных chat-запросов. Явное `chat_template_kwargs.enable_thinking: true`
вместе с `json_object` или `json_schema` отклоняется с HTTP 400; без этого
параметра или при `false` сохраняется путь structured output без thinking.

Для штатного образа дополнительная настройка engine не нужна. В vLLM `0.31.0`
по умолчанию используется backend `auto`, а в закреплённом образе Triton уже
есть `xgrammar`. При необходимости выбор можно явно указать в `model.json`:

```json
{
  "structured_outputs_config": {
    "backend": "auto"
  }
}
```

Чтобы зафиксировать встроенную реализацию, используйте
`"backend": "xgrammar"`. Не добавляйте удалённый request-параметр
`guided_decoding_backend` и не выбирайте `guidance`, если собственный образ с
этой зависимостью не был отдельно собран и проверен.

## `gateway.json`

Опциональный `gateway.json` находится рядом с `model.json`. Полный пример:
[`examples/gateway.vllm-multimodal.json`](../examples/gateway.vllm-multimodal.json).

```json
{
  "admission": {
    "chat": {
      "max_inflight": 64,
      "max_queue": 256,
      "queue_timeout_seconds": 30
    },
    "media": {
      "max_inflight": 4,
      "max_queue": 16,
      "queue_timeout_seconds": 30
    },
    "engine": {
      "max_inflight": 64,
      "max_queue": 256,
      "queue_timeout_seconds": 30
    }
  },
  "vllm_multimodal": {
    "media_history_mode": "latest",
    "focus_current_media": true,
    "media_history_max_tokens": 512,
    "pdf_chunk_pages": 2,
    "video_fps": 1.0,
    "video_max_frames": 32,
    "video_audio_transcription": false,
    "audio_asr_profile": "",
    "audio_asr_model": "",
    "audio_max_seconds": 600
  }
}
```

Основные группы:

| Группа | Назначение |
| --- | --- |
| `admission` | Параллелизм, размер очереди и таймаут маршрута и общих вызовов модели в Triton |
| `media_history_*` | Правила сохранения прошлых media и текстовой истории |
| `pdf_*` | Режим извлечения, rendering, chunking и reduce limits PDF |
| `pdf_rag` | Опциональная embedding-модель и параметры retrieval |
| `video_*` | FPS, число кадров, pixel budget и размер чанка |
| `audio_*` | Профиль Triton ASR, параметры локального ASR и лимиты длительности аудио |
| `max_remote_media_bytes` | Лимит скачивания remote content |
| `context_compression` | Политика переполнения контекста, rolling summary и fallback |
| `rerank` | Лимиты выполнения, стратегии после scoring и опциональный SQLite source |
| `reasoning` | Режим thinking, parser ответа и OpenAI-совместимое поле |
| `embeddings.hybrid` | Типы dense/sparse результата, batch limit и лимиты sparse-вектора |

`pdf_rag.embedding_model` должен содержать имя embedding-модели, уже загруженной
в том же Triton. Retrieval используется только для PDF, из которых удалось
извлечь достаточный объём текста.

Значение `generation.supports_vision: false` запрещает передавать изображения
в Chat Completions и Responses. Gateway возвращает HTTP 400.

Для MP4, который Chat передаёт напрямую модели, Gateway рассчитывает резерв
контекста по выбранным кадрам, если может проверить параметры видеопроцессора.
В остальных случаях резерв определяется лимитами кадров и пикселей.

В Chat Completions параметр `vllm_multimodal.audio_asr_profile` выбирает
псевдоним профиля с `backend: triton_asr` из
`GATEWAY_AUDIO_TRANSCRIPTION_MODELS`. Для этой чат-модели профиль имеет
приоритет над `audio_asr_model` и параметрами локального ASR. Gateway
декодирует каждое аудиовложение в PCM, передаёт его в Triton по gRPC и
подставляет транскрипцию на место аудио в том же сообщении. Остальные части
сообщения сохраняют свои позиции. Пустая транскрипция помечается как запись
без распознанной речи. Chat формирует ответ и начинает SSE после распознавания.
При неизвестном псевдониме или другом backend запрос с аудио получает HTTP 503.
[Подключение GigaAM](../examples/gigaam-multilingual-v2/README.ru.md#chat-completions)

Чтобы анализировать видеоряд и речь из одного файла в Chat Completions,
включите `vllm_multimodal.video_audio_transcription` и задайте
`audio_asr_profile`. Передайте одно вложение `video_url` в MP4, MOV, WebM
или MKV в последнем сообщении пользователя. Gateway распознает первую звуковую
дорожку и добавит текст рядом с видео. Видео без звуковой дорожки обрабатывается
как обычно. По умолчанию настройка выключена.

Когда Chat распознаёт аудиовложения перед генерацией,
`vllm_multimodal.audio_max_seconds`
ограничивает суммарную длительность звуковых дорожек и отдельных аудиовложений.
По умолчанию действует лимит 600 секунд. Переменная
`VLLM_MEDIA_AUDIO_MAX_SECONDS` имеет приоритет над настройкой модели.
Верхнюю границу задаёт `VLLM_MULTIMODAL_MAX_AUDIO_SECONDS`. Параметр
`max_duration_seconds` профиля Triton дополнительно ограничивает каждое
отдельное аудиовложение. Звуковая дорожка видео делится на фрагменты в пределах
этого лимита. При превышении лимита для запроса Gateway возвращает HTTP 413 до
инференса. Все вызовы ASR для видео укладываются в общий
`REQUEST_TIMEOUT_SECONDS` до начала генерации.

### Гибридные и sparse embeddings

Стандартный контракт `POST /v1/embeddings` не меняется и возвращает dense-вектор.
Лексический sparse либо комбинированный результат модель включает явно в своём
`gateway.json`:

```json
{
  "embeddings": {
    "hybrid": {
      "enabled": true,
      "output_types": ["dense", "sparse"],
      "max_batch_size": 32,
      "default_sparse_top_k": null,
      "max_sparse_top_k": 8192
    }
  }
}
```

В `POST /v1/hybrid_embeddings` передаётся
`output_types: ["dense", "sparse"]`. Dense-вектор находится в `embedding`, а
компактный sparse-вектор возвращается параллельными массивами
`sparse_embedding.indices` и `sparse_embedding.values`. Параметр
`sparse_top_k` ограничивает число ненулевых элементов. Для штатного Triton
backend `vllm` gateway отклоняет этот маршрут, поскольку его request adapter
возвращает только dense-вектор. Встроенный `vllm_multimodal` поддерживает
BGE-M3 нативно и выбирает pooling-задачу vLLM `embed`, `token_classify` или
`embed&token_classify` для каждого запроса.

Старый alias `/v1/embeddings/hybrid` остаётся доступен для прямых клиентов
gateway. Не используйте его как target pass-through в LiteLLM: LiteLLM 1.97
считает URL с подстрокой `/v1/embed` маршрутом Cohere при фоновом логировании.

Рекомендуемый
[профиль `vllm_multimodal`](../examples/bge-m3-vllm-multimodal/README.ru.md)
использует scheduling vLLM и загружает `sparse_linear.pt` и
`colbert_linear.pt` через нативный `BgeM3EmbeddingModel`. В `model.json` нужно
указать `runner: "pooling"` и переопределить исходное имя архитектуры. Не
фиксируйте один `pooler_config.task`: backend выбирает задачу для каждого
запроса.

Отдельный [Python fallback](../examples/bge-m3-hybrid/README.ru.md) загружает
локальный encoder и sparse-head через Transformers. Оба профиля полностью
офлайн и не обращаются к Hugging Face во время запуска.

В закрытом контуре LiteLLM публикует этот маршрут через точную настройку
`pass_through_endpoints` из
[`examples/litellm.config.yaml`](../examples/litellm.config.yaml). LiteLLM
проверяет авторизацию и без преобразования перенаправляет JSON и ответ;
доступ в интернет для этого не нужен. `OpenAI` Python client с `base_url`
LiteLLM продолжает работать для dense-вызовов `embeddings.create()`. Его
типизированный embeddings-метод всегда обращается к стандартному endpoint,
поэтому hybrid route вызывается обычным HTTP POST.

### Сжатие контекста

Обработка истории настраивается для каждой chat-модели. Режим `truncate` по
умолчанию сохраняет прежнее поведение; `disabled` возвращает HTTP `400` при
переполнении; `summarize` заменяет старейшие полные turn-ы rolling summary,
сохраняя system messages, недавнюю историю и текущий запрос пользователя.

```json
{
  "context_compression": {
    "mode": "summarize",
    "fallback_mode": "truncate",
    "summary_model": "",
    "summary_max_tokens": 256,
    "summary_input_max_tokens": 4096,
    "preserve_recent_messages": 4,
    "max_summary_calls": 4,
    "summary_timeout_seconds": 120,
    "summary_temperature": 0.0,
    "cache_size": 256,
    "version": "structured-memory-v2",
    "safety_margin_tokens": 64,
    "trigger_ratio": 0.8,
    "target_ratio": 0.6,
    "evidence_max_tokens": 384
  }
}
```

В режиме `summarize` сжатие начинается, когда сформированный prompt достигает
`trigger_ratio` доступного бюджета, и стремится уменьшить его до
`target_ratio`. Такой запас не позволяет каждому следующему сообщению сразу
запускать новое summary. `evidence_max_tokens` резервирует дословные, очищенные
от секретов доказательства для важных путей, идентификаторов, чисел, результатов
tools и исправленных значений, которые может потерять абстрактивное summary.

Пустой `summary_model` использует запрошенную chat-модель; иначе нужно указать
другую загруженную chat-модель. Внутренние summary-вызовы учитываются отдельными
Prometheus-метриками и не добавляются в `usage` ответа клиенту. Обычный ответ
содержит `context_status`, а streaming-ответ передаёт эквивалентные заголовки
`X-Context-*`.

Распространённые параметры приведены в
[`examples/gateway.context-compression.json`](../examples/gateway.context-compression.json).

### Отбор результатов rerank

Rerank-модель сначала оценивает каждый переданный документ. Затем gateway
сортирует score и применяет выбранную стратегию постобработки. Запросы без
`selection` сохраняют прежнее поведение `top_n`.

```json
{
  "rerank": {
    "default_strategy": "top_n",
    "execution": {
      "max_documents_per_request": 256,
      "default_batch_size": 4,
      "max_batch_size": 8,
      "max_batch_tokens": 8192,
      "default_max_length": 512,
      "max_length": 8192
    },
    "strategies": {
      "strict": {
        "method": "top_n_and_threshold",
        "parameters": {
          "score_threshold": 0.5,
          "top_n": 5
        },
        "allow_request_parameters": ["top_n"],
        "version": "1"
      }
    }
  }
}
```

Блок `execution` ограничивает пиковую память reranker. Gateway разбивает один
запрос на последовательные micro-batch, сохраняет индексы документов и
объединяет все score перед сортировкой. Фактический batch дополнительно
ограничивается значением `max_batch_tokens / max_length`, поэтому длинные пары
автоматически уменьшают одновременную нагрузку на GPU.

Значения клиента выше `max_batch_size` или `max_length` возвращают HTTP `400`,
а превышение `max_documents_per_request` возвращает HTTP `413`. По умолчанию
admission допускает один активный rerank-запрос и очередь из 64 запросов на
модель. Увеличивайте `admission.rerank.max_inflight` только после нагрузочной
проверки конкретного reranker, GPU и числа model instance Triton.

Клиент выбирает именованную политику через
`"selection": {"strategy": "strict", "parameters": {"top_n": 2}}`.
Встроены методы `top_n`, `score_threshold`,
`top_n_and_threshold`, `metadata_filter` и `diversity`. Стратегии также
можно обновлять из read-only SQLite, настроенной в `rerank.database`; клиент
не может передать исполняемый код или SQL.

Полный статический и SQLite-пример:
[`examples/gateway.rerank.json`](../examples/gateway.rerank.json).

### Вывод reasoning

По умолчанию reasoning выключен и настраивается для каждой модели:

```json
{
  "reasoning": {
    "mode": "separate",
    "parser": "auto",
    "response_field": "reasoning_content"
  }
}
```

`disabled` запрашивает chat template без thinking и удаляет случайно
возвращённые reasoning blocks. `hidden` разрешает модели рассуждать, но не
возвращает текст клиенту. `separate` отделяет reasoning от итогового
`content` в JSON и SSE. Клиент может понизить `separate` до `hidden` для
одного запроса через `"include_reasoning": false`, но не может ослабить более
строгую серверную политику.

Скрытие reasoning не останавливает его генерацию моделью. Рассуждение и итоговый
ответ используют общий `max_tokens`; если модель исчерпала бюджет до
формирования ответа, gateway возвращает пустой `content` и
`finish_reason: "length"`. Сам по себе незакрытый блок reasoning или пустой текст
не доказывает исчерпания лимита. Если backend передал причину остановки движка,
она имеет приоритет над эвристикой по тексту.

`parser: "auto"` определяет поддерживаемые Qwen chat templates. Также
доступны явные parser-ы `qwen3` и `think_tags`. Для LiteLLM и
OpenAI-совместимых клиентов используйте
`response_field: "reasoning_content"`, а для схемы vLLM — `"reasoning"`.

Пример: [`examples/gateway.reasoning.json`](../examples/gateway.reasoning.json).

#### Thinking Qwen на уровне запроса

Только `/v1/chat/completions` принимает следующие параметры генерации:

```json
{
  "chat_template_kwargs": {
    "enable_thinking": true,
    "preserve_thinking": false
  }
}
```

`enable_thinking` выбирает, будет ли шаблон генерировать thinking-ход.
`preserve_thinking` управляет сохранением предыдущих рассуждений только в
шаблонах с такой поддержкой; этот параметр не включает thinking. Оба поля
требуют JSON boolean (`true`/`false`), а не строки или числа. `include_reasoning`
управляет только видимостью ответа: скрытие reasoning не выключает генерацию.

Серверная policy выбирается сначала из переменных окружения, затем из
`gateway.json` модели; если настройки отсутствуют, действует `disabled`.
Без параметров запроса сохраняются эта policy и значения по умолчанию шаблона.
`disabled` — жёсткий запрет: явное `enable_thinking: true` получает HTTP 400.
`include_reasoning: true` не раскрывает reasoning при `hidden`. В режиме
`separate` поддерживаемый переключаемый шаблон Qwen принимает запросы с thinking
и без него для одной загруженной модели. Параметры запроса не меняют общее
состояние модели или tokenizer.

Возможности проверяются пробным рендерингом выбранного chat template.
Шаблон с фиксированным отсутствием
thinking принимает `false` и отклоняет `true`; шаблон с фиксированным thinking
принимает `true`, если серверная policy разрешает, и отклоняет `false`.
Неизвестные ключи или неверные типы вложенных полей `chat_template_kwargs`
дают HTTP 422; неподдерживаемый параметр или значение — HTTP 400 до inference.

Поле верхнего уровня `reasoning_effort` принимается только тогда, когда шаблон
его использует, и только со значениями, разрешёнными этим шаблоном. `high` и
`xhigh` различаются и не заменяются друг другом глобально. Например,
поддерживаемый шаблон Qwen3.8 принимает `low`, `medium`, `xhigh` со значением
по умолчанию `xhigh`; более ранние шаблоны Qwen могут вообще не использовать
effort. Поэтому примеры Qwen3.6 не задают effort. Для `preserve_thinking`
также необходима поддержка шаблона.

Если клиентское имя отличается от значения native-шаблона, задайте карту
только для нужной модели в её `gateway.json`:

```json
{"reasoning":{"effort_map":{"xhigh":"high"}}}
```

Карта принимает только строки и выполняет одну подстановку. Для DeepSeek V4.1
этот пример передаёт в prompt backend значение `high` (75); `max` остаётся 100.
Qwen без такой карты получает собственный `xhigh`. Глобальной подстановки и
изменения общего tokenizer нет. Целевое значение проверяется по фактически
выбранному default/tool template. Неверная конфигурация или неподдерживаемая
настроенная цель дают 500; неподдерживаемое значение клиента без карты — 400.
Если effort не передан, действует default шаблона. Подстановка не отменяет
требование включённого thinking и ограничение structured JSON output.

Gateway определяет профиль DeepSeek V4.1 по backend или метаданным модели.
Он проверяет префикс reasoning, а проверку DSML выполняет при наличии выбранных
инструментов или истории вызовов. Совместимые ревизии шаблона подхватываются
вместе с токенизатором модели. Офлайн-валидатор по-прежнему сверяет хеши
файлов с выбранным эталоном.

В официальном шаблоне DeepSeek-V4.1-Flash-1017 (ревизия `08c8657`) значения
`minimal` и `low` дают уровень 50, `medium`, `high` и `xhigh` дают 75,
а `max` даёт 100. Значение `none` отключает thinking, если он явно не
включён через `chat_template_kwargs.enable_thinking` с учётом политики
сервера. В прежнем шаблоне DeepSeek-V4.1-Flash значение `medium` даёт 62.

Responses принимает `reasoning.effort`. Для него действуют те же настройки
модели, что и для `reasoning_effort` в Chat.
Chat принимает `top_k` (`-1` или положительное целое число),
`presence_penalty` и `frequency_penalty` (оба от `-2` до `2`),
а также до четырёх непустых строк в `stop`. Пустой список оставляет
настройки остановки по умолчанию. Поля `user`, `metadata`, `safety_identifier`
и `prompt_cache_key` принимаются для совместимости с SDK и не влияют на
генерацию. Запросы на несколько вариантов ответа, logprobs или серверное
хранение отклоняются до запуска модели.

[Парные запросы Qwen3.6](../examples/REQUEST_EXAMPLES.md#qwen36-27b-fp8-thinking-включён-и-выключен)
показывают включение и выключение генерации и управление видимостью.
Локальная проверка шаблонов и запросов не подтверждает производительность GPU
или качество модели.

#### Числовой бюджет рассуждений

Chat и Responses принимают поле верхнего уровня `thinking_token_budget`:
неотрицательное целое число, передаваемое в native sampling vLLM. Пример Chat:

```json
{
  "model": "your-thinking-model",
  "messages": [{"role": "user", "content": "Составь резюме документа."}],
  "max_completion_tokens": 4096,
  "thinking_token_budget": 128,
  "chat_template_kwargs": {"enable_thinking": true}
}
```

Для Responses передавайте тот же `thinking_token_budget` рядом с
`max_output_tokens`: thinking определяется policy модели, текст рассуждений
остаётся скрытым. `reasoning_effort` по-прежнему выбирает уровень рассуждений
в шаблоне и не является числовым лимитом токенов.

Thinking должен быть разрешён в `gateway.json` (`hidden` или `separate`), а
`model.json` движка vLLM должен содержать фактические границы рассуждения:

```json
{
  "reasoning_config": {
    "reasoning_start_str": "<think>",
    "reasoning_end_str": "</think>"
  }
}
```

Используйте точные парные теги действующего шаблона: пробелы вокруг тегов и
дополнительные переходные фразы отклоняются. Эти границы подходят
поддерживаемым шаблонам Qwen и DeepSeek с think-тегами.
Изменение конфигурации движка требует перезагрузки модели. Образ содержит
совместимый hook для штатного backend `vllm` и фабрики движков
`vllm_multimodal`/`vllm_deepseek`; неподдерживаемая настройка отклоняется явно,
вместо молчаливого игнорирования бюджета.

При достижении бюджета vLLM принудительно генерирует закрывающую
последовательность и продолжает ответ в пределах **того же общего лимита
выхода**. Ноль сразу закрывает рассуждение; отсутствие/null оставляет native
генерацию без изменений. После подгонки контекста gateway проверяет, что
помещаются бюджет, токены открытия, если их не добавляет сам шаблон, токены
закрытия и хотя бы один токен ответа. Выключенный/неподдерживаемый thinking, отсутствие границ или недостаточный
итоговый бюджет дают HTTP 400 до inference; неверный тип или отрицательное число
дают 422. Резерв не гарантирует полный ответ: слишком маленький общий лимит всё
ещё может завершиться `finish_reason: "length"`. Внутренние media summary
используют собственные лимиты и не наследуют thinking budget основного запроса.

## Переменные окружения

В Kubernetes предпочтительно использовать Helm values. При прямом запуске
контейнера доступны соответствующие environment variables.

### Gateway и transport

| Переменная | По умолчанию | Назначение |
| --- | --- | --- |
| `TRITON_BASE_URL` | `http://127.0.0.1:8000` | Triton HTTP endpoint |
| `TRITON_GRPC_URL` | `127.0.0.1:8001` | Triton gRPC endpoint |
| `GATEWAY_REQUIRED_MODELS` | `[]` | JSON-массив имён моделей Triton, обязательных для `/ready`. В Helm задаётся через `readinessProbe.requiredModels` |
| `WATCHER_MODEL_DIR` | не задано | Явная локальная директория временных checkout `folder*` Triton |
| `TMP_ROOT` | не задано | Обратно совместимый alias корня watcher |
| `TMPDIR` | системное значение | Временная директория Triton и автоматический fallback watcher |
| `MODELS_ACTIVE_DIR` | `<watcher-root>/models-active` | Стабильные ссылки активных моделей |
| `WATCHER_RESTART_DELAY_SECONDS` | `2` | Задержка перед перезапуском watcher после сбоя, от 1 до 60 секунд |
| `WATCHER_CLEANUP_GRACE_SECONDS` | `300` | Период неизменности файлов перед удалением неактивной локальной копии |
| `WATCHER_CLEANUP_INTERVAL_SECONDS` | `30` | Минимальный интервал между попытками очистки одной копии |
| `WATCHER_PROC_ROOT` | `/proc` | Точка монтирования полных сведений о процессах контейнера для защиты используемых копий |
| `GATEWAY_PORT` | `8080` | Порт FastAPI |
| `REQUEST_TIMEOUT_SECONDS` | `600` | Максимальная длительность вызова генерации в Triton. Для остальных вызовов сохраняется таймаут обращения к Triton. В Helm `gateway.requestTimeoutSeconds` |
| `GATEWAY_GENERATION_FIRST_TOKEN_TIMEOUT_SECONDS` | `120` | Время ожидания первого токена с учётом очереди в Triton и обработки входа моделью. В Helm `gateway.generationFirstTokenTimeoutSeconds` |
| `GATEWAY_GENERATION_IDLE_TIMEOUT_SECONDS` | `60` | Максимальная пауза после первого токена. Каждый новый токен запускает отсчёт заново. В Helm `gateway.generationIdleTimeoutSeconds` |
| `GATEWAY_STREAM_SEND_TIMEOUT_SECONDS` | `60` | Максимальное время отправки одного SSE-сообщения. Gateway закрывает зависший поток и освобождает ресурсы. В Helm `gateway.streamSendTimeoutSeconds` |
| `GATEWAY_MAX_REQUEST_BODY_BYTES` | `268435456` | Максимальный размер HTTP request body |
| `VLLM_MULTIMODAL_MAX_REQUEST_BYTES` | `805306368` | Общий размер закодированных вложений для Triton. Gateway проверяет лимит при подготовке нативных медиа |
| `TOKENIZER_PRELOAD` | `true` | Предзагрузка tokenizer активных моделей |
| `TOKENIZER_TRUST_REMOTE_CODE` | `true` | Разрешение remote code токенайзера |

Лимиты задаются в секундах конечными положительными числами. Общий лимит
отсчитывается с момента вызова Triton и действует до конца генерации. Лимит
первого токена подбирайте с учётом самых длинных входов и очереди в Triton.
Лимиты первого токена и паузы действуют, когда backend сообщает о ходе генерации.
Лимит паузы учитывает ожидание новых токенов от Triton. Время передачи
уже полученных данных клиенту в него не входит.
Если backend отдаёт только готовый результат, действует общий лимит.

Параметр `generation.stream_framing` в `gateway.json` задаёт формат потока
бэкенда. `delta` передаёт новые фрагменты, `cumulative` передаёт накопленный
текст. Для встроенного и штатного vLLM по умолчанию используется `delta`,
в том числе при недоступных метаданных. DeepSeek использует свой потоковый
протокол, Python chat отдаёт буферизованный результат.

Для Chat Completions и Responses задайте `generation.includes_prompt: true`,
если бэкенд добавляет полный входной промпт перед сгенерированным текстом.
По умолчанию используется `false`, поэтому начало ответа сохраняется, даже если
совпадает с промптом. Настройка эха действует независимо от формата потока.
Для собственного потокового бэкенда явно задайте также формат потока.

### Watchdog Gateway

Фоновый supervisor проверяет локальный `/health`, который отвечает без обращения
к Triton. После трёх последовательных сбоев он завершает Uvicorn через SIGTERM,
ждёт до 10 секунд, при необходимости отправляет SIGKILL и запускает новый процесс.
При падении процесса перезапуск выполняется без ожидания трёх проверок. На запуск
до первого успешного ответа отводится 60 секунд; единичный сбой не вызывает рестарт.
Во время сбоев HTTP-проверок Triton Gateway продолжает работу. Readiness отражает
доступность Triton, а supervisor следит за самим процессом Triton. Когда процесс
завершается, supervisor останавливает Gateway и выходит. Перезапуск Gateway
прерывает его текущие запросы.

| Переменная | По умолчанию | Назначение |
| --- | --- | --- |
| `GATEWAY_HEALTH_INTERVAL_SECONDS` | `1` | Интервал проверок |
| `GATEWAY_HEALTH_TIMEOUT_SECONDS` | `1` | Таймаут одного HTTP-запроса |
| `GATEWAY_HEALTH_FAILURE_THRESHOLD` | `3` | Число последовательных сбоев |
| `GATEWAY_STARTUP_GRACE_SECONDS` | `60` | Ожидание первого успешного ответа |
| `GATEWAY_STOP_GRACE_SECONDS` | `10` | Ожидание завершения после SIGTERM |
| `GATEWAY_RESTART_DELAY_SECONDS` | `2` | Пауза перед повторным запуском |
| `GATEWAY_RUN_DIR` | `/tmp/triton-gateway-<uid>` | Закрытый каталог состояния supervisor и CLI; тот же пользователь ОС, права `0700` |

Команды `triton-gateway status` и `triton-gateway restart` внутри контейнера
показывают состояние и перезапускают только gateway. Таймауты и коды возврата
описаны в [разделе эксплуатации](operations.ru.md#состояние-и-перезапуск-gateway).

### Общий лимит вызовов Triton

Каждый процесс Gateway ограничивает параллельные вызовы одной модели Triton
для всех маршрутов и транспортов. В лимит входят отдельные элементы батчей
embeddings и pooling, вспомогательные вызовы и алиасы одной модели Triton.
Один вызов занимает один слот до закрытия транспорта. У очереди свой таймаут,
после неё начинают действовать таймауты генерации. При перегрузке Gateway
возвращает ошибку лимита. Если Chat уже отправил заголовки потока, ошибка
передаётся через SSE.

| Переменная | Значение по умолчанию | Ключ Helm в `gateway.admission` |
| --- | ---: | --- |
| `GATEWAY_ENGINE_MAX_INFLIGHT_REQUESTS` | `64` | `engineMaxInflight` |
| `GATEWAY_ENGINE_MAX_QUEUE_SIZE` | `256` | `engineMaxQueue` |
| `GATEWAY_ENGINE_QUEUE_TIMEOUT_SECONDS` | `30` | `engineQueueTimeoutSeconds` |
| `GATEWAY_ENGINE_MAX_INFLIGHT_TOKENS` | не задан | `engineMaxInflightTokens` |
| `GATEWAY_ENGINE_MAX_QUEUE_TOKENS` | не задан | `engineMaxQueueTokens` |
| `GATEWAY_ENGINE_MAX_INFLIGHT_MEDIA_BYTES` | не задан | `engineMaxInflightMediaBytes` |
| `GATEWAY_ENGINE_MAX_QUEUE_MEDIA_BYTES` | не задан | `engineMaxQueueMediaBytes` |

Значения для модели можно задать в `admission.engine` в её `gateway.json`.
`max_queue: 0` отклоняет новые вызовы сразу, если все слоты заняты. В метриках
общий лимит отмечается меткой `scope="engine"`.

Бюджеты нагрузки можно настроить на модель в `admission.engine` через
`max_inflight_tokens`, `max_queue_tokens`, `max_inflight_media_bytes` и
`max_queue_media_bytes`. Для Chat учитываются токены готового промпта,
резерв медиа и лимит ответа. Для эмбеддингов учитываются ID токенов, когда
они доступны. Для сырого текста используется размер UTF-8 как оценка.
Медиа учитываются по размеру закодированных вложений, нативная транскрипция
учитывается по размеру PCM. Если один вызов превышает активный бюджет,
Gateway возвращает HTTP 413. При переполнении очереди возвращает HTTP 429.
Метрика `triton_gateway_engine_admission_work` показывает занятый бюджет.

### CPU-подготовка

Chat и Responses выполняют шаблоны, токенизацию, укладывание контекста и подсчёт
выходных токенов в ограниченном пуле потоков. Через него проходят и CPU-этапы
подготовки summary; инференс остаётся асинхронным. Dense embeddings токенизируют
вход в этом пуле. Ответы dense и hybrid embeddings кодируются в нём по одному
вектору, без повторного обхода структуры средствами FastAPI на event loop.
`GATEWAY_EMBEDDING_MAX_CONCURRENCY` (по умолчанию `8`) ограничивает число вызовов
инференса и рабочих задач внутри одного embedding-запроса. При ошибке или отмене
batch незавершённые backend-вызовы останавливаются до освобождения admission.
`GATEWAY_EMBEDDING_MAX_BATCH_SIZE` (по умолчанию `256`, в Helm
`gateway.embeddingMaxBatchSize`) ограничивает число входов в обычном
embeddings до токенизации. Hybrid embeddings и Pooling используют свои лимиты.

Одновременные запросы к одному токенизатору разделяют его загрузку. Загрузка другой
модели не удерживает общую блокировку кэша реестра. Холодная загрузка всё ещё может
конкурировать за Python GIL; `TOKENIZER_PRELOAD=true` запускает её при старте.

| Переменная окружения | По умолчанию | Назначение |
| --- | ---: | --- |
| `GATEWAY_CPU_WORKERS` | `4` | Максимум одновременных CPU-задач на процесс gateway |
| `GATEWAY_CPU_MAX_QUEUE` | `64` | Максимум ожидающих CPU-задач; `0` запрещает ожидание |
| `GATEWAY_CPU_QUEUE_TIMEOUT_SECONDS` | `30` | Максимальное ожидание CPU-слота |

Переполнение очереди или таймаут до начала streaming возвращают HTTP `429` с
`Retry-After: 1`. Ошибка после начала streaming передаётся по контракту потоковых
ошибок соответствующего API. При отмене ожидающая задача удаляется; активная
подготовка останавливается между вызовами токенизатора. CPU-слот и admission
удерживаются до завершения текущего нативного вызова. Увеличение числа Uvicorn
workers умножает эти лимиты на процесс, как и лимиты admission.

Метрики: `triton_gateway_cpu_active`, `triton_gateway_cpu_queued`,
`triton_gateway_cpu_rejected_total`, `triton_gateway_cpu_wait_seconds` и
`triton_gateway_cpu_duration_seconds`. В CPU-метриках нет ID запросов или моделей.

### Admission control

Запрос получает глобальный и модельный/маршрутный inflight-слоты одновременно.
Ожидание занятой модели не расходует глобальные inflight-слоты, необходимые другим
моделям. Каждый ожидающий запрос учитывается в обоих лимитах очереди; используется
меньший из двух таймаутов. Переполнение очереди или таймаут возвращают HTTP `429`.


Глобальные лимиты задаются через `GATEWAY_MAX_INFLIGHT_REQUESTS`,
`GATEWAY_MAX_QUEUE_SIZE` и `GATEWAY_QUEUE_TIMEOUT_SECONDS`. Каждое поле лимита
маршрута Gateway сначала читает из `gateway.json` модели. Если поле отсутствует
или значение некорректно, Gateway берёт соответствующую переменную
`GATEWAY_CHAT_*`, `GATEWAY_MEDIA_*`, `GATEWAY_EMBEDDINGS_*` или
`GATEWAY_RERANK_*`, в том числе из Helm. Если переменная не задана,
используется встроенное значение.

### Логи и debug

| Переменная | По умолчанию | Назначение |
| --- | --- | --- |
| `LOG_FORMAT` | `json` | `json`, `cef` или `text` |
| `LOG_LEVEL` | `INFO` | Уровень Python logs |
| `GATEWAY_DEBUG` | `false` | Безопасные debug metadata для всех chat-запросов |
| `DEBUG_LOG_PAYLOADS` | `false` | Ограниченный preview payload; может раскрыть данные пользователя |
| `DEBUG_PREVIEW_CHARS` | `2000` | Максимальный размер debug preview |
| `UVICORN_ACCESS_LOG` | `false` | Access log Uvicorn |

Для одного chat-запроса клиент может передать `"debug": true`, не включая
глобальный debug mode.

### Media

Preprocessing штатного backend использует переменные `VLLM_MEDIA_*`. Жёсткие
лимиты native backend задаются через `VLLM_MULTIMODAL_*`. Полный список и
значения по умолчанию находятся в `gateway.vllmMultimodal` и
`gateway.nativeBackend` файла
[`helm/triton-gateway/values.yaml`](../helm/triton-gateway/values.yaml).

Для временных media на отдельном volume задайте `TRITON_MEDIA_DIR` и
`TRITON_MULTIMODAL_TMPDIR`. Временные файлы удаляются после обработки; этот
volume не является архивом.

## Helm

Chart поддерживает:

- S3 model repository и Secret с credentials;
- физические GPU и MIG resources;
- PVC для моделей и временных media;
- встроенные или внешние DCGM metrics;
- OTLP tracing Triton;
- probes, security context, scheduling и topology;
- ограничение concurrency gateway и backend.

Возьмите за основу
[`helm/triton-gateway/values.yaml`](../helm/triton-gateway/values.yaml), а
environment-specific значения храните отдельно:

```bash
helm upgrade --install triton-openai-gateway ./helm/triton-gateway \
  --namespace inference --create-namespace \
  --values values.production.yaml
```

Примеры установки находятся в [README Helm chart](../helm/triton-gateway/README.ru.md).

### Статистика и ошибки в стриме Chat

При `stream=true` наличие `tools` сохраняет потоковую выдачу через gRPC и HTTP
generation. Текст приходит в `delta.content`, в том числе при `tool_choice="auto"`,
когда функция не вызывается. Вызовы передаются в `delta.tool_calls`: первый чанк
содержит `index`, `id`, `type` и полное имя функции. Последующие фрагменты
`function.arguments` нужно объединять по `index`. JSON-аргументы передаются по мере
генерации, XML-параметры преобразуются по схеме функции после завершения каждого
параметра. Выполняйте функции после успешного завершения потока. При исчерпании
лимита аргументы могут остаться неполными, а `finish_reason` будет равен `length`.

Дополнительный параметр запроса или настройка по имени модели не нужны. Парсер
поддерживает существующие форматы JSON внутри `<tool_call>` и XML с function/parameter.
Неоднозначный JSON без маркеров инструмента разбирается после завершения ответа.
Стандартный адаптер Python chat использует unary `/infer` и выдаёт SSE после инференса.

При `stream=true` параметр `stream_options.include_usage=true` добавляет отдельный
чанк со статистикой и `choices: []` перед `[DONE]`. В остальных чанках `usage: null`.
При `false` статистика не передаётся. Без явного значения она остаётся в чанке
завершения для совместимости с существующими клиентами.

Если генерация прерывается с ошибкой после начала стрима, Chat передаёт кадр
ошибки и `[DONE]` без успешного завершения или итоговой статистики. При переполнении
контекста сохраняются отдельный код и сведения о количестве токенов.

### Лимит выходных токенов

Chat принимает `max_completion_tokens` и legacy-алиас `max_tokens`. Равные
значения допустимы, конфликтующие дают 400. Лимиты — только целые числа > 0.
Без параметра/null выбирается 4096 токенов, при thinking — 8192. Для Chat
с включённым `summarize`/`truncate` gateway сначала резервирует default,
ограниченный потолком модели, и применяет настроенное сжатие с учётом trigger.
При отключённом сжатии и в автоматическом режиме Responses сохраняется
помещающаяся история и уменьшается выходной бюджет. Если сам default превышает
всё доступное окно, применяется совместимый уменьшенный резерв, но настроенное
сжатие Chat не отключается. Явный лимит молча не уменьшается. Если после
попытки сжатия полный автоматический резерв не помещается, Chat использует
свободное окно для более короткого ответа. Chat отклоняет запрос, если в
доступном бюджете не помещаются заданный бюджет рассуждений и хотя бы один
токен ответа. Токены рассуждений и аргументов функций входят в общий бюджет.
Prompt/completion totals берутся из накопительных счётчиков движка, если backend
поддерживает generation metadata; иначе оцениваются повторной токенизацией.
Выделение reasoning-токенов из текста по-прежнему является оценкой.

Глобальные defaults: `GATEWAY_DEFAULT_OUTPUT_TOKENS=4096`,
`GATEWAY_REASONING_DEFAULT_OUTPUT_TOKENS=8192`, `GATEWAY_MAX_OUTPUT_TOKENS=32768`.
Настройки модели находятся в `gateway.json`, не в аргументах движка vLLM:

```json
{"generation":{"default_output_tokens":4096,"reasoning_default_output_tokens":8192,"max_output_tokens":32768}}
```

Потолок модели не превышает глобальный. Автоматические defaults ограничиваются потолком.
Для прежнего поведения задайте оба default равными 256. Нужен положительный
`model.json.max_model_len`; если он не задан/автоматический, явно укажите
консервативный `generation.context_window`. Он не расширяет известный runtime
context. Служебное огромное значение tokenizer не считается runtime context.
Применяется существующий safety margin. Внутренние summary-вызовы сохраняют
свои бюджеты. Заголовки `X-Output-Token-Limit`, `X-Output-Token-Limit-Source`,
`X-Token-Usage-Source` и структурированные логи показывают принятое решение.
`X-Token-Usage-Source: backend-preferred` обозначает политику предпочтения данных
backend с fallback на оценку, а не гарантию наличия каждого счётчика. Лог выбора
бюджета до inference по-прежнему содержит оценку размера входа.

Общий vLLM backend объявляет optional tensors `return_generation_metadata` (BOOL)
и `generation_metadata` (BYTES). JSON envelope версии 1 передаёт `finished`,
`prompt_tokens` и для каждого choice — истинные finish/stop reasons, накопительное
число completion tokens и ID первого/последнего токена. Прежний
`num_output_tokens` остаётся счётчиком дельт. Возможность определяется до inference
и кешируется не дольше 30 секунд; повторная генерация для согласования протокола
не выполняется. Старые backend получают прежнюю форму запроса. Abort/error,
некорректная metadata или отсутствие объявленного финального результата дают
ошибку upstream вместо успешного `length`.
