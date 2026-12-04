# Responses API

**Язык:** [English](responses.md) | Русский

`POST /v1/responses` и `POST /responses` выполняют генерацию без хранения,
с JSON или Responses SSE. Поддерживается описанное подмножество OpenAI API.
Chat, Responses, выбор LoRA и admission используют общий сервис генерации.

## Поддерживаемый контракт

| Параметр / возможность | Поведение |
| --- | --- |
| `model`, строковый `input` | Обязательные; применяется chat template модели |
| Список сообщений `input`, `instructions` | Роли user, assistant, system, developer; developer преобразуется в system |
| `input_text`, `output_text` | Текстовые части, включая историю ответов assistant |
| `refusal`, `phase` | В истории assistant можно передать отказ и указать фазу `commentary` или `final_answer`. Фаза доступна шаблону модели |
| `input_image.image_url` | HTTP(S) или image data URL; только сообщения user |
| `tools` | Клиентские функции. С поддерживаемой схемой `strict: true` аргументы проверяются до выдачи вызова |
| `tool_choice` | auto, none, required или `{type: function, name: ...}` |
| `function_call`, `function_call_output` | История вызовов с совпадающим `call_id`. Результат передаётся строкой или списком частей `input_text` |
| `include` | Поле можно опустить, передать null или пустой список. Непустой список возвращает HTTP 400 |
| `text.format` | text, json_object или json_schema с name/schema/strict; необходима поддержка constrained output в backend |
| `temperature`, `top_p` | Передаются существующему слою sampling |
| `max_output_tokens` | Положительное целое или null; общая политика с Chat |
| `thinking_token_budget` | Необязательный числовой бюджет для моделей с нативной поддержкой |
| `lora_name` | Расширение gateway; маршрутизация как в Chat |
| `metadata` | Возвращается в ответе, не сохраняется |
| `truncation` | disabled по умолчанию или auto; скрытого суммаризирования нет |
| `stream` | При `true` возвращаются события Responses SSE. При `false`, `null` или пропуске поля возвращается JSON |
| `store`, `background` | Только отсутствие/null/false; хранения и фонового выполнения нет |
| `reasoning.effort` | Уровни и алиасы из настроек модели, как в Chat. При пропуске/null действует значение по умолчанию |
| `parallel_tool_calls` | При `false` допускается до одного вызова за ответ. При `true`, `null` или пропуске поля вызовов может быть несколько |

HTTP 400 до инференса возвращают встроенные инструменты,
file_id, входные audio/video/PDF, text verbosity,
поля reasoning кроме effort, previous_response_id, conversation, store=true,
background=true. Audio/video/PDF доступны через Chat. Получение/удаление/отмена
по ID, Conversations, compact, генерация audio/images и legacy `/v1/completions`
не поддерживаются. Функции выполняет клиент.

Перед завершением шлюз проверяет имена функций, условие `tool_choice` и число
вызовов. При пропуске `strict` или значении `null` в ответе указано
`strict: false`. При `strict: true` модель генерирует аргументы обычным
способом, затем шлюз проверяет весь объект по схеме перед выдачей вызова.
Для объектов укажите все свойства в `required` и задайте
`additionalProperties: false`. Поддерживаются вложенные объекты и массивы,
nullable-типы, `anyOf`, перечисления, базовые ограничения длины и числового
диапазона, а также локальные ссылки `$ref`. При разборе HTTP-запроса дробные
числа в схеме имеют точность чисел двойной точности. Неподдерживаемая схема
возвращает HTTP 400. Если модель сгенерировала неверный вызов, шлюз возвращает HTTP 502
или `response.failed` в уже начатом SSE. При наличии строгой функции данные
вызовов буферизуются для проверки, при этом текст может идти потоком.

**Отличие default от OpenAI:** опущенный `store` означает **false**. Каждый ход
передаёт собственную историю; ID не обозначают доступные для получения объекты.
В следующий input добавляются элементы ответа и результаты с тем же `call_id`.
Текст ассистента из того же ответа может идти после вызова. Перед следующим
сообщением пользователя или системы передайте результаты всех вызовов. При повторной
передаче вызова используйте исходную строку `arguments`, чтобы сохранить
точность чисел. Instructions передаёт клиент.

## Политика токенов и контекста

Chat принимает `max_completion_tokens` или legacy-алиас `max_tokens`, Responses —
`max_output_tokens`. Равные Chat-алиасы допустимы, разные возвращают 400.
Boolean, строки, дробные, нулевые и отрицательные лимиты отклоняются.
Отсутствие/null выбирает минимум из default профиля, потолка сервера/модели и
свободного контекста. Defaults: 4096 обычно и 8192 с thinking; начальный глобальный
потолок — 32768. Это эксплуатационная настройка, а не характеристика модели.

Из настроенного runtime context вычитаются инструкции, tools, история,
дополнительный резерв изображений и safety margin (по умолчанию 64).
Из media-резерва вычитаются уже учтённые в prompt placeholders. Резерв изображений —
консервативная оценка по лимиту пикселей, а не точный подсчёт processor.
После сокращения истории оставшиеся media пересчитываются. Изображения проходят
существующий загрузчик с ограничениями и декодер, уменьшаются до image_max_pixels
и преобразуются в JPEG. Поле detail принимается, обработкой управляет лимит пикселей.
Vision определяется по локальному config.json; для других runtime с поддержкой
vision задайте generation.supports_vision=true в gateway.json.
Значение false отклоняет изображения до инференса.

Помещающаяся история сохраняется, даже если на вывод остаётся меньше default.
Явный лимит не меняется молча. `truncation=auto` удаляет только старейшие завершённые
ходы, сохраняя инструкции, последний запрос user и связанные вызовы/результаты
функций. При disabled переполнение возвращает ошибку. Thinking, текст и аргументы
функций расходуют общий бюджет. Исчерпание даёт status=incomplete и
incomplete_details.reason=max_output_tokens, в том числе до первого видимого
текста. Автоматического повтора генерации нет.

Отказы gateway по контексту и распознанные ошибки лимита токенов vLLM возвращают
HTTP 400 в Chat и Responses: `error.type=invalid_request_error`,
`error.code=context_length_exceeded`. Сообщение содержит лимит контекста и
известное количество токенов; LiteLLM распознаёт `ContextWindowExceededError`.
В `error.details` отдельно указаны входные токены, бюджет ответа, оценочный
резерв медиа и служебный запас. Их сумма `budget_tokens` — резерв контекста,
а не фактический расход токенов. Неизвестные backend-счётчики не подставляются.
После начала SSE Chat передаёт кадр ошибки, а Responses — события `error` и
`response.failed`. Код `context_length_exceeded` приходит в первом событии.
В финальном событии используется `invalid_prompt` с тем же сообщением.
Внутренняя диагностика backend остаётся в журнале.

Gateway использует счётчики токенов и причину завершения, если бэкенд сообщает
о поддержке этих данных. В остальных случаях расход токенов и исчерпание лимита
оцениваются повторной токенизацией. Эту политику обозначает
`X-Token-Usage-Source: backend-preferred`. Заголовки X-Output-Token-Limit
и X-Output-Token-Limit-Source показывают выбранный бюджет. Сырой thinking не
выдаётся за OpenAI reasoning summary. Defaults, caps и обязательная настройка
runtime context описаны в [конфигурации](configuration.ru.md). Есть
[пример gateway.json](../examples/responses/gateway.json); окно контекста
в нём необходимо привести к реальной настройке runtime.

В `usage.input_tokens_details` поле `cached_tokens_source` показывает,
получен ли счётчик попаданий в кэш от бэкенда. При `unavailable` ноль
нужен для формата SDK. Для `cache_write_tokens` также возвращается ноль
с признаком `cache_write_tokens_source: unavailable`.

## Пример Python

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key=os.environ["OPENAI_API_KEY"])
response = client.responses.create(
    model="your-model", input="Привет", store=False, max_output_tokens=128,
)
print(response.output_text)

final = None
with client.responses.create(
    model="your-model", input="Привет", store=False, stream=True,
) as stream:
    for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="")
        elif event.type in {"response.completed", "response.incomplete", "response.failed"}:
            final = event.response
if final is None:
    raise RuntimeError("Поток завершился без терминального ответа")
if final.status != "completed":
    print(final.status, final.incomplete_details or final.error)
```

Функции описываются плоским форматом Responses (`{"type":"function","name":"..."}`),
а не вложенной формой Chat. В многоходовом диалоге добавляйте response.output
в виде dict и соответствующие function_call_output к исходной истории input.

## Диалог без хранения

База данных и volume для Responses не нужны. Приложение клиента хранит историю
и повторно передаёт её в каждом запросе. `instructions` также передаются каждый
раз. Например, после ответа на первый вопрос:

```python
history = [{"role": "user", "content": "Назови столицу Франции"}]
first = client.responses.create(
    model="your-model", input=history, instructions="Отвечай кратко",
    store=False, max_output_tokens=128,
)
if first.status != "completed":
    raise RuntimeError(f"Ответ не завершён: {first.status}")
history.extend(item.model_dump(exclude_none=True) for item in first.output)
history.append({"role": "user", "content": "А какая река через неё протекает?"})
second = client.responses.create(
    model="your-model", input=history, instructions="Отвечай кратко",
    store=False, max_output_tokens=128,
)
print(second.output_text)
```

При использовании tools до следующего сообщения добавьте результаты всех вызовов
с соответствующими `call_id`. Не выполняйте незавершённый вызов из ответа
`status=incomplete`: аргументы могут быть обрезаны. `output_text` содержит только
текст; полный `output` нужен для сохранения вызовов функций.

`store=false` означает отсутствие сохраняемого объекта Responses. Это не настройка
логирования: gateway debug/prompt logging и журналы LiteLLM настраиваются отдельно.
ID ответа служит для согласования событий текущего ответа; получить результат
позже по ID или продолжить через `previous_response_id` нельзя. Повторный POST
создаёт новую генерацию, дедупликация запросов не предоставляется. Если приложение
автоматически повторяет запросы, оно должно отдельно контролировать повторное
выполнение клиентских функций.

## Streaming и ошибки

При наличии tools потоковые backend продолжают передавать текст через
`response.output_text.delta`. Вызов функции начинается с `response.output_item.added`,
содержащего ID вызова и полное имя, затем приходят
`response.function_call_arguments.delta`. Объединяйте фрагменты аргументов для каждого
элемента и выполняйте функции после успешного завершения ответа. Незавершённый ответ
может содержать неполные аргументы. См. [ограничения транспорта и парсера](configuration.ru.md#статистика-и-ошибки-в-стриме-chat).

События: response.created/in_progress; output_item.added/done;
content_part.added/done; output_text.delta/done; function_call_arguments.delta/done;
и ровно одно терминальное response.completed/incomplete/failed. sequence_number
возрастает; item ID, call ID и output_index согласованы на протяжении потока.
После терминального события поток заканчивается без Chat-маркера `[DONE]`.
Аргументы вызовов с явными границами могут приходить по частям. Для JSON
без таких границ шлюз определяет, вызов это или обычный ответ, после завершения.
Прежний Python-бэкенд с `chat_request` также может буферизовать ответ.
Responses возвращает число токенов рассуждений, если оно доступно. По SSE
передаются события текста и вызовов функций.

Ошибки до заголовков возвращаются HTTP-ответом. После заголовков выдаются
`error` и `response.failed`. Первое событие содержит точный код шлюза.
В финальном событии используется код из контракта OpenAI `ResponseError`,
например `server_error` при таймауте или `invalid_prompt` при переполнении
контекста. Частичный вывод помечается как незавершённый.
Итоговая статистика и внутренние детали бэкенда в ошибку не попадают. Disconnect закрывает backend iterator и освобождает admission,
включая этап подготовки. Отмена передаётся в gRPC; фактическая остановка
генерации зависит от backend и транспорта. Закрытие HTTP-транспорта
не гарантирует немедленную остановку GPU.

Request ID добавляет существующий middleware. Метрики содержат два фиксированных
маршрута; отдельные response/item ID в Prometheus labels не попадают.

## Особенности LiteLLM и OpenAI SDK

Версия и способ подключения клиента влияют на передаваемые параметры и события:

| Путь | Поведение |
| --- | --- |
| Gateway напрямую | Явный положительный лимит сохраняется; 0, boolean и отрицательные значения отклоняются |
| LiteLLM 1.112.0, `litellm.responses` | Увеличивает `max_output_tokens` от 1 до 15 до 16. Значение `true` тоже преобразуется в 16. Gateway отклоняет 0, отрицательные целые и `false` |
| LiteLLM 1.112.0, незавершённый поток | В проверенном режиме SDK сохраняет событие `response.incomplete` и причину `max_output_tokens` |
| OpenAI SDK 3.62.2, `get_final_response()` | Ожидает `response.completed`. Для обработки `response.incomplete` читайте терминальное событие напрямую |

Для сохранения параметров gateway используйте отдельный
[passthrough-маршрут LiteLLM](../examples/litellm.responses-passthrough.yaml).
Обращайтесь к нему через OpenAI SDK или обычный HTTP-клиент с
`base_url=http://litellm:4000/gateway/v1`. `litellm.responses` как клиент может
преобразовать параметры до отправки даже на passthrough URL.

Passthrough передаёт имя модели gateway напрямую и пропускает provider adapter.
Он не гарантирует те же model aliases, учёт стоимости и ограничения virtual keys,
что обычный provider route: проверьте эти свойства в своей конфигурации прокси.
Аутентификацию маршрута оставляйте включённой. Обычный LiteLLM-маршрут
не обеспечивает точный контракт малых лимитов.
