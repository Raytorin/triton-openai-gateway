# Варианты runtime и образ Unified с vLLM 0.34

[Главная](../README.ru.md) / Варианты runtime

**Язык:** [English](README.unified.md) | Русский

В релиз входят образы Classic и Unified. Для DeepSeek используйте Unified.
Отдельная сборка DeepSeek доступна для отката на изолированное окружение.

| Рецепт | Runtime и назначение |
| --- | --- |
| `Dockerfile.triton-gateway` | NVIDIA Triton `26.10-vllm-python-py3` с закреплённым digest и NVIDIA vLLM `0.31`, официальный вариант по умолчанию |
| `Dockerfile.triton-gateway-deepseek` | Официальный образ с дополнительным закреплённым окружением vLLM `0.32` / CUDA `12.9` для `vllm_deepseek` |
| `Dockerfile.triton-gateway-unified` | Ubuntu 24.04 с нативным ядром Triton `26.10` / server `2.74.0` и общим окружением CPython `3.12.15`, vLLM `0.34.0` и PyTorch `2.14.0+cu130` |

Unified берёт нативные компоненты Triton из образа NVIDIA с закреплённым
digest. Ядро Triton загружает библиотеки CUDA 13.4 своего релиза. Для Python
используются опубликованные wheels и toolkit CUDA 13.0.3, собранный из
архивов NVIDIA с проверкой SHA-256. Отдельная сборка описана в
[руководстве DeepSeek](README.deepseek.md).

## Локальная сборка

Запустите сборку Unified из корня репозитория. Образ рассчитан на
`linux/amd64`. Сборка скачивает закреплённые зависимости. Веса моделей
подключаются при развёртывании.

```sh
docker build --platform linux/amd64 --progress=plain \
  -f Dockerfile.triton-gateway-unified \
  -t triton-openai-gateway:unified-vllm034-local .
```

Версии и происхождение артефактов vLLM и CUDA записаны в
`docker/runtime-locks/vllm034-cu130.*`. Дополнительные зависимости gateway
закреплены в `docker/runtime-locks/unified-vllm034.*`. Среди них Triton Client
`2.75.0`. Для всего окружения закреплены Protobuf `6.33.6` и ml-dtypes `0.5.4`.

Запишите ревизию исходников и digest базовых образов вместе с результатом
сборки. Итоговый манифест окружения находится в образе по пути
`/opt/runtime-manifests/unified-vllm034.json`.

## Выбор окружения и совместимость

Gateway, watcher и бэкенды `python`, `vllm`, `vllm_multimodal` и
`vllm_deepseek` используют окружение `/opt/envs/vllm034-cu130`. При запуске
нативного Python stub или дочернего процесса выбираются интерпретатор,
компилятор CUDA, библиотеки и каталоги кешей.

Имена бэкендов и формат репозитория моделей сохраняются. При переходе между
образами проверьте явный `EXECUTION_ENV_PATH` в конфигурациях моделей. Для
Unified удалите этот параметр, чтобы использовать общее окружение, или укажите
`/opt/envs/vllm034-cu130`. Для моделей с `vllm_deepseek` сохраняются проверки
checkpoint и режим генерации с возможностью включать изображения для
поддерживаемых checkpoint. Перед развёртыванием проверьте аргументы движка и
поведение моделей с vLLM 0.34.

Дополнительные Python frontend NVIDIA доступны в официальном варианте. В
unified-образе штатный и собственные бэкенды принимают `thinking_token_budget`
для моделей с подходящими настройками рассуждений. Подробнее в документах
по [конфигурации gateway](../docs/configuration.ru.md) и
[совместимости Triton 26.10](../docs/migration-26.10.ru.md).

Инференс в этом образе нужно отдельно проверить на целевых GPU. При сборке
проверяются зависимости и импорты на CPU. Дочерний процесс и запуск нативного
stub проверяются в готовом образе по инструкции ниже.

Для локального ASR сохраняется NVIDIA `/opt/ffmpeg-safe` с прежними ограничениями
кодеков и лицензирования. Общий overlay также содержит SoundFile и SoxR для
native audio и смены частоты дискретизации. Кеши JIT должны позволять загрузку
скомпилированных объектов: монтирование кеша с `noexec` может блокировать
runtime-компиляцию.

## Проверка и выбор образа

Проверки CPU без весов запускаются на фактическом образе из корня репозитория:

```sh
docker run --rm --network none --runtime runc --user 1000:1000 \
  --read-only --tmpfs /tmp:rw,nosuid,nodev,exec,mode=1777,size=2g \
  --shm-size=512m -e NVIDIA_VISIBLE_DEVICES=void \
  -e TRITON_RUNTIME_CACHE_ARCH=cpu \
  -v "$PWD/tests:/opt/tritonserver/tests:ro" \
  --entrypoint /opt/envs/vllm034-cu130/bin/python3.12 \
  triton-openai-gateway:unified-vllm034-local -I \
  /opt/tritonserver/unified/launch.py --exec /bin/bash -ec \
  'python3 /opt/tritonserver/tests/runtime_unified_smoke.py &&
   python3 /opt/tritonserver/tests/runtime_vllm_smoke.py &&
   python3 /opt/tritonserver/tests/runtime_stock_vllm_smoke.py &&
   python3 /opt/tritonserver/tests/runtime_audio_smoke.py &&
   python3 /opt/tritonserver/tests/runtime_media_smoke.py'
```

CPU smoke-тест по умолчанию загружает две тестовые модели последовательно.
Каждая модель запускает дочерний процесс Python и ждёт отчёт о runtime до 60
секунд. Для проверки параллельного старта запустите
`runtime_unified_smoke.py --model-load-thread-count=2`. Параметр действует
на процесс Triton, который запускает тест. В Helm число потоков загрузки можно
задать отдельно через `triton.extraArgs`, передав
`--model-load-thread-count=<число>`.

Перед использованием unified-кандидата проверьте manifests и полное замыкание
зависимостей, затем CPU import/spawn, регрессии gateway/client/media и реальный
нативный stub Triton. Квалификация на целевой GPU также должна включать:

- Используемые text, vision, audio/video/PDF, pooling и rerank модели, включая
  streaming, отмену, load/unload и очистку после неудачного запуска.
- EngineCore и tensor-parallel workers, CUDA/NCCL, FlashInfer, ядра конкретной
  модели и фактически выбранную комбинацию JIT-компилятора и toolkit.
- Бюджеты рассуждений на длинных промптах с настройками speculative decoding,
  которые используются при развёртывании. vLLM 0.34 использует Model Runner V2,
  меняет выделение KV-кеша и увеличивает размер блока по умолчанию до 64.
  Сверьте заданные параметры памяти и батчинга с
  [релизом vLLM 0.34](https://github.com/vllm-project/vllm/releases/tag/v0.34.0).
- Проверки checkpoint и запуск DeepSeek, если этот backend используется.
- Совместимость драйвера с нативным ядром Triton и новым Python engine, а также
  доступные для записи кеши вне неизменяемых runtime-артефактов.

Сохраняйте с кандидатом идентификаторы входных образов, результаты verifier,
перечень проверенных моделей/оборудования и измерения размера образов и файловых
систем одним методом. Runtime-окружения должны оставаться неизменяемыми:
не устанавливайте пакеты при старте и не монтируйте поверх
`/opt/envs/vllm034-cu130`, `/opt/cuda/13.0` или каталогов immutable-артефактов.

Укажите проверенный тег или digest в существующей Docker/Helm конфигурации.
Параметры развёртывания описаны в [быстром старте](../README.ru.md#быстрый-старт)
и [руководстве Helm](../helm/triton-gateway/README.ru.md). Для отката выберите
ранее проверенный официальный образ и согласованную с ним конфигурацию моделей.
Сохраняйте этот артефакт, пока новый кандидат не пройдёт необходимые проверки
моделей.

Например, после остановки кандидата запустите проверенный официальный образ с
тем же файлом окружения и репозиторием моделей, что использовались прежде
(замените параметры репозитория):

```sh
docker run --rm --gpus all --shm-size=8g \
  --env-file .env \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 -p 8080:8080 \
  triton-openai-gateway:official-local \
  tritonserver --model-repository=s3://S3_ENDPOINT/BUCKET/PREFIX \
  --model-control-mode=explicit --strict-readiness=false
```

Для моделей с `backend: "vllm_deepseek"` нужен ранее квалифицированный аддитивный
legacy-образ из `Dockerfile.triton-gateway-deepseek`. Замените
`triton-openai-gateway:official-local` в примере тегом или digest этого образа.
Обычный официальный образ не содержит `vllm_deepseek`; для этих моделей также
выбирайте Helm revision с аддитивным образом.

Для Helm вернитесь к записанной проверенной revision и снова проверьте выбранные
модели:

```sh
helm history triton-openai-gateway --namespace inference
helm rollback triton-openai-gateway QUALIFIED_REVISION --namespace inference
```

## Поддержка официального варианта и сближение runtime

В Dependabot сохраняются регулярные Docker-обновления корня репозитория с
целевой веткой `dev`. Продолжайте проверять официальные обновления NVIDIA,
пока доступен unified-вариант. Для каждого обновления изучайте фактическую
матрицу пакетов кандидата, обновляйте официальный digest и согласованные pins,
запускайте официальный verifier, тесты gateway/client/media, backend и проверки
на целевой GPU. Не обновляйте vLLM, Torch, Transformers и другие нативные
компоненты по одному внутри официального образа ради повторения unified-стека.

Перед объединением вариантов сравните матрицу окружений, ABI Python и
бэкендов, зависимости gateway, ручные frontend и возможности моделей.
Повторите проверки CPU, нативных компонентов и GPU до смены варианта по
умолчанию или вывода образа из эксплуатации.
Обновление pins, merge и публикация образа — отдельные проверяемые действия;
ни один вариант не публикует и не заменяет другой автоматически.
