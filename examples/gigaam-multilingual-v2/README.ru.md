# GigaAM-Multilingual-v2 в Triton

**Язык:** [English](README.md) | Русский

Этот профиль RNNT обрабатывает запись целиком внутри Triton через Python
backend. Пакет рассчитан на Linux x86-64 и CPython 3.12. Готовая конфигурация
использует GPU, выделенный Triton, с CUDA 13 и cuDNN 9.
Для запуска на CPU задайте `instance_group [{ kind: KIND_CPU count: 1 }]` в
`config.pbtxt`. Адаптер использует те же FP32-графы с
`CPUExecutionProvider` и двумя вычислительными потоками. Предобработка аудио
также выполняется на CPU.

## Подготовка пакета модели

Используйте FP32-экспорт для обработки записи целиком из
[закреплённого чекпойнта RNNT](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/tree/c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8).
В готовом экспорте сохраните имена графов, все внешние файлы тензоров и оба
токенизатора. Конфиг ожидает префикс файлов `multilingual_v2_rnnt` и использует
заданный при экспорте язык `auto`.

Для самостоятельного экспорта скачайте закреплённый снимок и проверьте SHA-256
файла `model.safetensors`
`1ea6b24faa308791b02e6916450a63b2a2ff401a7d890e08deaf34fc2acfe869`.
Запустите ту же команду экспорта из [английской инструкции](README.md#prepare-the-model-package)
в отдельном окружении с PyTorch 2.14.0, Transformers 4.57.6 и ONNX 1.19.1.
Перед экспортом проверьте код модели в снимке.

Создайте новый каталог `gigaam-multilingual-v2` в репозитории моделей Triton.
Скопируйте [config.pbtxt](config.pbtxt) и [1/model.py](1/model.py), положите
результат экспорта в `1/graphs`, а зависимости модели в `1/runtime`.

На этапе подготовки установите в `1/runtime` из подготовленного wheelhouse
`onnxruntime-gpu==1.32.0`, `hydra-core==1.3.2`, `omegaconf==2.3.0` и
`antlr4-python3-runtime==4.9.3`. Для wheel `onnxruntime-gpu` под CPython 3.12
Linux x86-64 проверьте SHA-256
`09637f3e38a1addc308dec5ef825a36eeb786e9615f45ec76aa29909df5cdd36`.
Скопируйте туда же модуль `gigaam/` из закреплённой ревизии. Сохраните в пакете
лицензии исходного кода, чекпойнта и wheel. Остальные зависимости предоставляет
Unified. Команды упаковки приведены в [английской инструкции](README.md#prepare-the-model-package).
[Закреплённая ревизия GigaAM](https://github.com/salute-developers/GigaAM/tree/e9bbf2e773eedd217c6f0d3b89b9728c41332b7d)

## Запуск и проверка

Загрузите модель в Triton. Для вызова через `/v1/audio/transcriptions` добавьте
[пример профиля](gateway-audio-models.json) в `GATEWAY_AUDIO_TRANSCRIPTION_MODELS`.
При изменении 25-секундного лимита задайте одинаковое значение в профиле и в
`config.pbtxt`.

```bash
curl http://localhost:8080/v1/audio/transcriptions \
  -F 'model=gigaam-multilingual-v2' \
  -F 'file=@sample.wav'
```

Прямой запрос к Triton принимает моно PCM 16 кГц в `audio_batch` (FP32), точное
число отсчётов в `audio_lengths` (INT64) и необязательный `LANGUAGE` (BYTES).
Ответ содержит `texts` и `raw_texts`. Gateway возвращает форматированный
`texts` в `json` или `text` и использует язык модели по умолчанию. В прямом
запросе к Triton язык можно указать через `LANGUAGE`.

Проверьте `READY` и выбранный провайдер в стартовом логе. Для GPU также
проверьте назначение узлов на CUDA и совпадение с CPU на контрольных записях.
Проверьте оба поля ответа, пустой текст на тишине и `INVALID_ARGUMENT` при
неверной длине или превышении лимита.

Для запросов, дошедших до адаптера, используйте
`triton_asr_requests_total{model,version,instance,outcome}` со значениями
`success`, `invalid_argument` и `error`. Для отчёта по версии модели суммируйте
значения по `instance`. Счётчик модели фиксирует итог ответа при обработке
запроса адаптером.

### Chat Completions

Чтобы использовать тот же ASR-профиль для аудиовложений в
`POST /v1/chat/completions`, добавьте эту настройку в `gateway.json` чат-модели
с backend `vllm_multimodal`.

```json
{
  "vllm_multimodal": {
    "audio_asr_profile": "gigaam-multilingual-v2"
  }
}
```

В поле `model` запроса укажите имя чат-модели и приложите запись как часть
`input_audio`. GigaAM распознаёт каждое вложение через Triton. Чат-модель
получает транскрипцию на месте вложения и формирует ответ после распознавания.
Пример профиля ограничивает каждое вложение 25 секундами. Действует также
общий лимит аудио чат-модели. [Параметры аудио](../../docs/configuration.ru.md#gatewayjson)

Чтобы распознавать звуковую дорожку вложения `video_url`, дополнительно
задайте `vllm_multimodal.video_audio_transcription: true`.
