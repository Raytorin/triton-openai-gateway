# Эксплуатация

[Главная](../README.ru.md) / Эксплуатация

**Язык:** [English](operations.md) | Русский

Раздел описывает runtime-проверки и типовые ошибки общего образа Triton и
OpenAI gateway.

## Порты и health checks

| Порт | Сервис | Рекомендуемый доступ |
| --- | --- | --- |
| `8000` | Raw Triton HTTP и repository API | Только внутренние операторы |
| `8001` | Raw Triton gRPC | Gateway и доверенные клиенты |
| `8002` | Метрики Triton, моделей и опционально GPU | Только сеть мониторинга |
| `8080` | OpenAI-совместимый API и метрики gateway | Через аутентифицированный proxy |

Проверки gateway:

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/ready
```

`/health` проверяет процесс FastAPI. `/live` проверяет Gateway и доступность
Triton. Для успешного ответа `/ready` должны быть готовы Triton и все модели из
`GATEWAY_REQUIRED_MODELS`. Модели также должны быть доступны в локальном реестре
Gateway. При пустом списке проверяется только Triton. В Helm список задаётся
через `readinessProbe.requiredModels`. Загрузите модели при старте или через
путь управления, доступный до готовности pod.

Успешные GET/HEAD проверки `/health`, `/live` и `/ready` логируются только на DEBUG.
При стандартном INFO регулярные проверки не засоряют журнал. Ошибки и редиректы
сохраняют прежние уровни логирования; HTTP-метрики продолжают учитываться.

## Состояние и перезапуск gateway

Выполняйте команды внутри контейнера gateway от того же пользователя ОС,
который запускает supervisor:

```bash
triton-gateway status
triton-gateway restart
triton-gateway restart --timeout 120
```

`status` показывает состояние supervisor, PID и поколение процесса gateway,
ответ `/health`, а также проверки Triton live/ready. Код `0` означает, что
supervisor и процесс gateway действуют, а `/health` отвечает успешно. Готовность
Triton выводится отдельно. Отсутствие или устаревание состояния supervisor,
небезопасный служебный каталог или недоступность gateway дают ненулевой код.
Проверка `/health` не проверяет инференс и отдельные модели.

`restart` просит существующий supervisor заменить только Uvicorn и ждёт успешного
`/health` нового процесса. Triton и загруженные модели продолжают работать.
Текущие HTTP- и SSE-запросы обрываются. Одновременные команды ждут один уже
начавшийся перезапуск. По умолчанию ожидание длится до 90 секунд. Истечение
таймаута возвращает ненулевой код и не отменяет уже переданный запрос на перезапуск.

Supervisor и CLI используют закрытый служебный каталог. Helm задаёт
`/var/run/triton-gateway/control` на отдельном томе pod. Путь по умолчанию вне
Helm — `/tmp/triton-gateway-<uid>`. Каталог должен принадлежать этому пользователю и иметь
права `0700`. При изменении `GATEWAY_RUN_DIR` задайте одинаковое значение для обоих.
Команда появляется после пересборки образа; в существующие образы она
автоматически не добавляется. См. [параметры watchdog](configuration.ru.md#watchdog-gateway).

## Жизненный цикл модели

Получение состояния repository:

```bash
curl -sS http://127.0.0.1:8000/v2/repository/index
```

Явная загрузка и выгрузка:

```bash
curl -fsS -X POST \
  http://127.0.0.1:8000/v2/repository/models/MODEL_NAME/load

curl -fsS -X POST \
  http://127.0.0.1:8000/v2/repository/models/MODEL_NAME/unload
```

Во время S3 load watcher логирует изменение временного `model.json` и создание
активной ссылки. После удаления или замены ссылки копия помечается для очистки;
по умолчанию нужны 300 секунд неизменности файлов и отсутствие ссылок активных
моделей и процессов. Старые неопубликованные дубликаты той же модели/версии
также очищаются. Конфиги с ошибками сохраняются, одинаковая ошибка парсинга
пишется один раз до изменения конфига. Параметры описаны в
[справочнике конфигурации](configuration.ru.md).

## Метрики

Учёт визуальных токенов отделён от обычных totals и оценки резерва контекста.
Поля API, Prometheus-метрики, preprocessing и статусы unavailable/partial описаны
в [документации visual usage](visual-usage.ru.md).

### Gateway

`http://HOST:8080/metrics` публикует Prometheus series для:

- HTTP requests и latency;
- admission inflight, queue, rejected и wait time;
- Triton calls, duration и активных streams;
- загрузки tokenizer и поведения cache;
- media preprocessing и PDF embedding cache;
- context compression, внутренних summary-вызовов, выбора rerank-стратегий и
  числа reasoning tokens;
- стадий generation lifecycle (`queue`, `preprocessing`, `triton`,
  `postprocessing`, `total`), TTFT, числа токенов и output throughput.

Успешные inference-ответы также содержат header `Server-Timing`. Для
сэмплированной трассы gateway возвращает `X-Trace-ID`, связывающий логи и trace.

### Triton и vLLM

`http://HOST:8002/metrics` публикует model metrics Triton. Встроенный backend
`vllm_multimodal` по умолчанию отправляет custom vLLM metrics. Добавьте
`REPORT_CUSTOM_METRICS=true` в `config.pbtxt`, чтобы явно закрепить это поведение.
Series показывают состояние scheduler, running/waiting requests, заполнение
KV-cache, prefix cache, число prefill/decode tokens, TTFT и end-to-end latency.
Они дополняют timings gateway, а не заменяют их.

### GPU и MIG

Встроенный DCGM Triton требует прав, которые могут конфликтовать с non-root pod.
Выберите один режим:

- `triton.gpuMetrics.mode=builtin`: Triton запускается от root со сброшенными
  Linux capabilities и публикует `nv_gpu_*` на порту `8002`.
- `triton.gpuMetrics.mode=external`: Triton остаётся non-root, а GPU/MIG metrics
  поступают от NVIDIA DCGM Exporter на порту `9400`.

Не устанавливайте второй exporter, если NVIDIA GPU Operator уже развернул его.
Отдельный chart [`helm/dcgm-exporter`](../helm/dcgm-exporter) предназначен для
кластеров без exporter или для привязанного к узлу тестового endpoint.

DCGM измеряет GPU или MIG device, а не конкретную модель. Его показатели можно
считать метриками модели, только если устройство выделено этой модели на весь
интервал измерения.

## Логирование

Формат по умолчанию: JSON.

```text
LOG_FORMAT=json
LOG_LEVEL=INFO
```

Также доступны CEF и человекочитаемый text. Логи содержат request ID, модель,
route, transport, status, duration и количество media, когда это применимо.
Gateway возвращает тот же ID в `X-Request-ID`; клиент может передать собственный
валидный ID в header запроса.

Debug одного chat-запроса:

```json
{
  "model": "MODEL_NAME",
  "messages": [{"role": "user", "content": "Проверь этот запрос"}],
  "debug": true
}
```

Безопасный debug mode логирует роли, tool-call IDs, выбранный parser, token
counts и finish reason. Prompt и tool results не логируются. Включайте
`DEBUG_LOG_PAYLOADS=true` только для контролируемой диагностики: preview может
содержать чувствительные данные пользователя.

Backend пишет `generation.completed` один раз на завершение движка: счётчики
накопительные, причина остановки берётся из engine output. Для пустого
декодированного результата используется WARNING. Gateway также пишет
`generation.empty_output` с наличием metadata, причиной, счётчиками и ID
первого/последнего токена. Тексты prompt/output и строковый stop reason в этих
событиях отсутствуют; для строковой причины записываются только тип и длина.
Пустая последняя wire-дельта после ранее выданного текста не считается пустым
завершением.

При streaming HTTP 200 отправляется до завершения генерации. Поздняя ошибка
upstream передаётся как SSE error. Эта правка metadata не откладывает отправку
заголовков и не классифицирует пустой EOS автоматически как перегрузку.

### Проверка сжатия контекста

После изменения summary-модели или политики сжатия запустите целевой evaluator.
Он принудительно вызывает compaction и проверяет сохранность точных
идентификаторов, путей, исправленных значений и результатов tools:

```bash
python scripts/evaluate-context-memory.py \
  --model MODEL_NAME \
  --strict
```

Это функциональная проверка сохранения фактов, а не benchmark качества. Её
нужно выполнять с той же моделью и `gateway.json`, которые пойдут в deployment.

## Tracing


Helm chart может отправлять сэмплированный span gateway и соответствующую trace
Triton в один OpenTelemetry collector:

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

Укажите адрес своего OpenTelemetry Collector в обеих настройках.

Gateway передаёт W3C `traceparent` в Triton. При `rate: 0` Triton трассирует
только запросы, выбранные sampler gateway: оба span остаются в одной trace, без
независимого двойного sampling. Телеметрия содержит timings, counters, имена
модели/backend и типы исключений, но не отправляет prompts, media, ответы,
результаты tools или reasoning content.

Для анализа ёмкости и насыщения основным источником остаются метрики.
OpenTelemetry показывает маршрут и задержки отдельных сэмплированных запросов.
Ни метрики, ни traces не показывают скрытые активации или семантический ход
«мыслей» модели. Для анализа GPU kernels и collectives используйте ограниченные
по времени сессии Nsight Systems или Nsight Compute в тестовой среде, а не
постоянный profiling в production.

## Типовые ошибки

| Симптом | Возможная причина | Действие |
| --- | --- | --- |
| Модель есть в Triton, но gateway сообщает `not found` | Не создана активная symlink | Проверьте watcher logs, числовую версию и права записи в выбранный корень watcher |
| `AsyncEngineArgs` отклоняет ключ | `model.json` содержит аргумент, которого нет в закреплённом vLLM | Удалите или переименуйте ключ; настройки gateway храните в `gateway.json` |
| `KIND_GPU is currently for single-GPU models` | Tensor-parallel engine использует Triton `KIND_GPU` | Используйте один `KIND_MODEL` и назначьте ему нужные devices |
| Shared memory pool не увеличивается | Контейнеру не хватает `/dev/shm` | Увеличьте Docker `--shm-size` или memory volume `/dev/shm` в pod |
| Prompt превышает context | Text, media tokens и output reserve больше `max_model_len` | Уменьшите resolution, chunk, history или output; увеличивайте context только при наличии памяти |
| VL-модель отклоняет аудио | Архитектура не поддерживает аудио и ASR не настроен | Настройте локальную ASR-модель или используйте audio-capable модель |
| На `:8002` нет GPU series | Не инициализировался встроенный DCGM | Используйте root builtin mode или внешний DCGM Exporter |
| `pip` сообщает о конфликтах NumPy или CUTLASS при сборке образа | В закреплённом образе NVIDIA `26.10` сохраняются расхождения metadata для NumPy в librosa/OpenCV и CUTLASS в vLLM; проверка версий runtime не означает чистый `pip check` | См. [миграцию](migration-26.10.ru.md); сохраняйте согласованный vendor runtime вместо независимой замены его ключевых пакетов |
| Gateway возвращает `429` | Заполнены inflight и queue | Повторите с backoff или настройте проверенные admission limits |
| Gateway возвращает `413` | Превышен лимит body, media, страниц, pixels, кадров или длительности | Уменьшите input либо поднимите конкретный лимит после нагрузочного теста |

## Ёмкость и ресурсы

- Выделяйте `/dev/shm` с учётом параллельных Triton IPC payload, особенно для
  больших media.
- Рассматривайте `max_num_seqs` как предел concurrency vLLM, а не гарантированное
  число пользователей и не кратность GPU thread blocks.
- Делайте media preprocessing concurrency ниже chat concurrency: декодирование
  PDF и видео расходует CPU и host memory до GPU inference.
- Настраивайте context length вместе с KV cache. Максимальный context одной
  последовательности не означает, что все параллельные запросы смогут занять его.
- Используйте реалистичные длины input/output и размеры media в load tests.
- Выделяйте отдельные GPU/MIG, если нужна корректная атрибуция GPU к модели.
- Оставляйте достаточно termination grace time для отмены stream и очистки engine.

## Production checklist

- Разместите authentication, authorization, TLS и tenant quotas перед портом
  `8080`.
- Не публикуйте raw Triton и metrics ports во внешнюю сеть.
- Закрепляйте собранный image по digest в deployment manifests.
- Храните S3 credentials в Kubernetes Secrets или внешнем secret manager.
- Настройте лимиты request body, remote download, media, queue и timeout.
- Не разрешайте private remote URL без необходимости в trust boundary.
- Используйте NetworkPolicy для Triton, metrics, object storage и OTLP.
- Собирайте gateway, Triton, vLLM и DCGM metrics и настройте alerts на errors,
  рост queue, latency, memory pressure и доступность модели.
- Проверьте load, unload, restart pod, client cancellation и большие media.
- Проверяйте `trust_remote_code=true` для каждой модели: содержимое model
  repository может исполнять Python-код внутри контейнера.

## Готовность модели и задержки vLLM

Для модели на `vllm_multimodal` или `vllm_deepseek` проверяйте готовность
на HTTP-порту Triton.

```bash
curl -fsS http://127.0.0.1:8000/v2/models/MODEL_NAME/ready
```

После обнаружения отказа движка модель становится неготовой, а backend
отклоняет новые запросы с кодом Triton `UNAVAILABLE`. Для моделей без
автовосстановления сохраняется выгрузка при ошибке проверки движка, если
включён `ENABLE_VLLM_HEALTH_CHECK=true`.

Backend пишет `backend.stream_stalled` один раз за паузу. Потоки уже получили
данные от движка, хотя бы один ждёт продолжения, и ни один не получил новых
данных за заданный интервал. Запросы продолжают выполняться. Для зависаний
до первого результата используйте предупреждения самого vLLM. Интервал задаётся строковым параметром
`VLLM_STREAM_STALL_WARNING_SECONDS` в `config.pbtxt`. Значение по умолчанию
составляет `"60"` секунд. Значение `"0"` отключает предупреждение.

Для Deployment с одной моделью можно направить Helm readiness на её endpoint.
Подставьте фактическое имя модели.

```yaml
readinessProbe:
  path: /v2/models/MODEL_NAME/ready
  port: http
```

Оставьте startup и liveness на проверке процесса сервера. При сбое readiness
pod исключается из обычной маршрутизации через Service, включая служебные
маршруты на том же Service. Для управления неготовым экземпляром обращайтесь
к pod напрямую.

### Сбор стеков vLLM и восстановление модели

В Unified задайте `TRITON_VLLM_STACK_DIR` как абсолютный путь к существующему
каталогу с правами `0700`, принадлежащему UID контейнера. После загрузки модели
сбор стеков запускается по сообщению vLLM об ожидании очереди общей памяти или
по `backend.stream_stalled`. Сообщение vLLM пишется на уровне INFO и может
прийти до первого токена. Снимок содержит стеки Python движка EngineCore и его
зарегистрированных воркеров. Нужна поддержка pidfd в Linux и профиле безопасности
контейнера. Файлы процессов обновляются в каталоге сессии. Срок хранения
завершённых сессий задаётся средствами эксплуатации.

Для автовосстановления укажите в `TRITON_VLLM_RECOVERY_CONFIG` путь к JSON-файлу,
которым управляет оператор. Используйте режим Triton explicit model control
и включайте восстановление только для моделей с одной загруженной версией.
Укажите параметры последней успешной загрузки модели, включая переопределения
`config` и `file:...`, если они были. Пустой объект параметров использует
файлы из репозитория моделей.

```json
{"MODEL_NAME": {"parameters": {}}}
```

После подтверждённого отказа движка отдельный локальный процесс проверяет
состояние отказавшей модели и делает одну попытку выгрузки и загрузки с
ограничением по времени. Успех определяется по readiness модели. Процесс
обращается к HTTP API Triton по loopback (`TRITON_HTTP_PORT`, по умолчанию
`8000`). При паузе в выдаче токенов собирается диагностика. Для оповещения о
сбое восстановления используйте `backend.model_recovery_failed`.
Перед ручным управлением моделью уберите её запись из файла и выполните
операцию под той же блокировкой. Файл блокировки находится в
`/tmp/triton-vllm-recovery-<uid>/`. Его имя — SHA-256 строки
`<порт>/<имя модели>` в шестнадцатеричном виде. У Triton Model Control API
нет условной выгрузки.

## Таймауты генерации в Gateway

Когда истекает один из лимитов генерации, Gateway отменяет вызов gRPC или
закрывает HTTP-соединение с Triton и пишет
событие `triton.generation.timeout`. В журнал попадают модель, операция, транспорт,
длительность в поле `elapsed_seconds` и причина в поле `reason`.

| Причина | Что произошло |
| --- | --- |
| `first_token_timeout` | Первый токен не поступил за отведённое время |
| `generation_idle_timeout` | После начала генерации новые токены перестали поступать |
| `request_timeout` | Истекло общее время вызова генерации |

Triton передаёт сигнал отмены по gRPC в совместимые backend. Закрытие
HTTP-соединения ограничивает ожидание в Gateway. Прерывание генерации по этому
транспорту зависит от реализации на стороне Triton.

При настройке общих таймаутов клиента и прокси учитывайте время в очереди Gateway
и подготовку запроса. Для SSE отведите время на ожидание первого события и паузы
между событиями. Gateway может буферизовать первые токены перед отправкой клиенту.
См. [настройки Gateway и транспорта](configuration.ru.md#gateway-и-transport).
