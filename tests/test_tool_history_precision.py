# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0
"""Exact JSON tool arguments survive output -> history -> pinned Jinja replay."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json

from fastapi import HTTPException
import httpx
from jinja2.sandbox import ImmutableSandboxedEnvironment
import pytest

from gateway.exact_template import exact_json_dumps
from gateway.prompt import RequestTokenizer, build_conversation, render_chat_prompt
from gateway.schemas import ChatMessage
from gateway.tool_parsers import extract_tool_calls, normalize_tool_calls_for_template
from test_deepseek_protocol import Tokenizer as DeepSeekTokenizer

from test_qwen_templates import QwenTemplateTokenizer
from test_thinking_budget_http import ANSWER, anyio_backend, app_module, endpoint, sse


FRACTION = "0.123456789012345678901234567890123456789"
ARGUMENTS = ('{"fraction":' + FRACTION + ',"huge":1e999,"tiny":1e-999,'
             '"nested":{"number":-0.00000000000000000000000001},'
             '"integer":9007199254740993,"text":"NULL <think> Привет"}')


def history(arguments=ARGUMENTS):
    return build_conversation([ChatMessage.model_validate(message) for message in [
        {"role": "user", "content": "Call echo"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_exact", "type": "function", "function": {
                "name": "echo", "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": "call_exact", "content": "Done"},
    ]])


def tokenizer_for(name):
    return DeepSeekTokenizer() if name == "deepseek" else QwenTemplateTokenizer(name)


def _call(call_id, city):
    return {"id": call_id, "type": "function", "function": {
        "name": "weather", "arguments": json.dumps({"city": city})}}


def _tool_result(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


@pytest.mark.anyio
@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/responses"])
@pytest.mark.parametrize("stream", [False, True])
async def test_qwen_history_pairs_parallel_results_by_call_id(endpoint, route, stream):
    calls = [_call("call_paris", "Paris"), _call("call_london", "London")]
    results = [_tool_result("call_paris", "amber observation"), _tool_result("call_london", "blue observation")]
    user = {"role": "user", "content": "Look up both observations."}
    function = {"name": "weather", "parameters": {"type": "object",
                "properties": {"city": {"type": "string"}}}}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_module.app), base_url="http://test") as client:
        for ordered_results in (results, list(reversed(results))):
            body = {"model": "budget-http", "stream": stream}
            if route == "/v1/responses":
                body["input"] = [user,
                    *({"type": "function_call", "call_id": call["id"], **call["function"]} for call in calls),
                    *({"type": "function_call_output", "call_id": result["tool_call_id"], "output": result["content"]}
                      for result in ordered_results)]
                body["tools"] = [{"type": "function", **function}]
            else:
                body["messages"] = [user, {"role": "assistant", "tool_calls": calls}, *ordered_results]
                body["tools"] = [{"type": "function", "function": function}]
            response = await client.post(route, json=body)
            assert response.status_code == 200, response.text
            if route == "/v1/responses":
                final = sse(response)[-1]["response"] if stream else response.json()
                assert final["output"][0]["content"][0]["text"] == ANSWER
            elif stream:
                assert "".join(choice["delta"].get("content", "") for packet in sse(response)
                               for choice in packet["choices"]) == ANSWER
            else:
                assert response.json()["choices"][0]["message"]["content"] == ANSWER

    ordered, reversed_results = [request["prompt"] for request in endpoint.client.records]
    assert ordered.index("\nParis\n</parameter>") < ordered.index("\nLondon\n</parameter>")
    assert ordered.index("<tool_response>\namber observation") < ordered.index("<tool_response>\nblue observation")
    assert reversed_results == ordered


def test_tool_history_orders_each_complete_round_without_mutating_input():
    def round_messages(first, second):
        return [{"role": "user", "content": first},
                {"role": "assistant", "tool_calls": [_call("call_first", first), _call("call_second", second)]},
                _tool_result("call_second", second), _tool_result("call_first", first)]

    requests = [ChatMessage.model_validate(item) for item in
                [*round_messages("Paris", "London"), *round_messages("Rome", "Berlin")]]
    conversation = build_conversation(requests)
    assert [(message["tool_call_id"], message["content"]) for message in conversation if message["role"] == "tool"] == [
        ("call_first", "Paris"), ("call_second", "London"), ("call_first", "Rome"), ("call_second", "Berlin")]
    assert [request.tool_call_id for request in requests if request.role == "tool"] == ["call_second", "call_first"] * 2


@pytest.mark.parametrize(("call_ids", "result_ids"), [
    (["a", "b", "c"], ["c", "a"]),  # missing result
    (["a", "b"], ["b", "other"]),  # unrelated ID
    (["a", "b"], ["b", "b"]),  # duplicate result
    (["a", "a"], ["a", "a"]),  # duplicate call
    (["a", "b"], ["b", None]),  # historical result with no ID
    (["a", "b"], ["b", {"role": "user", "content": "New turn"}, "a"]),
    (["a", "b"], ["b", "a", "other"]),  # extra result in the same run
])
def test_tool_history_retains_incomplete_or_ambiguous_result_order(call_ids, result_ids):
    results = [result if isinstance(result, dict) else _tool_result(result, f"result {index}")
               for index, result in enumerate(result_ids)]
    messages = [{"role": "assistant", "tool_calls": [_call(call_id, "Paris") for call_id in call_ids]}, *results]
    assert build_conversation([ChatMessage.model_validate(item) for item in messages])[1:] == results


def test_tool_history_json_numbers_do_not_pass_through_binary_float():
    conversation = history()
    arguments = conversation[1]["tool_calls"][0]["function"]["arguments"]
    assert arguments["fraction"] == Decimal(FRACTION)
    assert isinstance(arguments["fraction"], Decimal)
    assert arguments["huge"] == Decimal("1e999")
    assert arguments["tiny"] == Decimal("1e-999")
    assert arguments["integer"] == 9007199254740993


@pytest.mark.parametrize("name", ["qwen38", "qwen3-hybrid", "deepseek"])
def test_exact_numeric_history_renders_with_pinned_template(name):
    tokenizer = tokenizer_for(name)
    wrapped = RequestTokenizer(tokenizer, {"enable_thinking": False}, strict=True)
    rendered = render_chat_prompt(wrapped, history())
    assert FRACTION in rendered
    assert "1E+999" in rendered or "1e999" in rendered
    assert "1E-999" in rendered or "1e-999" in rendered
    assert "9007199254740993" in rendered
    assert "NULL <think> Привет" in rendered
    assert "Infinity" not in rendered
    assert "Decimal(" not in rendered


@pytest.mark.parametrize("name", ["qwen38", "qwen3-hybrid"])
def test_generated_exact_tool_arguments_can_be_replayed(name):
    generated = '<tool_call>{"name":"echo","arguments":' + ARGUMENTS + '}</tool_call>'
    calls, remaining = extract_tool_calls(generated)
    assert remaining == ""
    assert len(calls) == 1
    wrapped = RequestTokenizer(tokenizer_for(name), {})
    rendered = render_chat_prompt(wrapped, history(calls[0]["function"]["arguments"]))
    assert FRACTION in rendered
    assert "1E+999" in rendered or "1e999" in rendered


def test_exact_history_does_not_mutate_shared_template_filters_between_requests():
    tokenizer = QwenTemplateTokenizer("qwen3-hybrid")
    shared_filter = tokenizer.template.environment.filters["tojson"]
    normal = history('{"number":4,"text":"ordinary"}')
    expected = tokenizer.apply_chat_template(normal, enable_thinking=False)

    def render(index):
        wrapped = RequestTokenizer(tokenizer, {"enable_thinking": False}, strict=True)
        return render_chat_prompt(wrapped, history() if index % 2 else normal)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(render, range(12)))
    assert all(FRACTION in item for item in results[1::2])
    assert all(item == expected for item in results[::2])
    assert tokenizer.template.environment.filters["tojson"] is shared_filter
    with pytest.raises(TypeError):
        shared_filter(Decimal(FRACTION))


def test_custom_renderer_keeps_lossless_json_floats_in_tool_history():
    class CustomTokenizer:
        def apply_chat_template(self, messages, *, tokenize=False, **kwargs):
            assert tokenize is False
            assert kwargs["add_generation_prompt"] is True
            return json.dumps(messages, ensure_ascii=False, allow_nan=False)

    conversation = history('{"values":[1.25,{"fraction":0.1,"negative_zero":-0.0}],"text":"1.25"}')
    wrapped = RequestTokenizer(CustomTokenizer(), {})
    rendered = render_chat_prompt(wrapped, conversation)
    arguments = json.loads(rendered, parse_float=Decimal)[1]["tool_calls"][0]["function"]["arguments"]
    original = conversation[1]["tool_calls"][0]["function"]["arguments"]
    assert arguments == original
    assert arguments["values"][1]["negative_zero"].is_signed()
    assert isinstance(original["values"][0], Decimal)


@pytest.mark.parametrize("arguments", [ARGUMENTS, '{"value":1e-999}', '{"value":1e999}'])
def test_unsupported_non_jinja_renderer_rejects_exact_numeric_history(arguments):
    class CustomTokenizer:
        def apply_chat_template(self, conversation, **kwargs):
            return str(conversation)

    wrapped = RequestTokenizer(CustomTokenizer(), {})
    with pytest.raises(HTTPException) as error:
        render_chat_prompt(wrapped, history(arguments))
    assert error.value.status_code == 400
    assert "exact" in str(error.value.detail).lower()


@pytest.mark.parametrize("invalid", ['{"n":NaN}', '{"n":Infinity}', '{"n":1,"n":2}'])
def test_non_json_tool_arguments_are_not_silently_rewritten(invalid):
    calls = [{"function": {"name": "echo", "arguments": invalid}}]
    assert normalize_tool_calls_for_template(calls)[0]["function"]["arguments"] == invalid


@pytest.mark.parametrize("indent", [None, 0, 2, "\t"])
@pytest.mark.parametrize("separators", [None, (",", ":"), (", ", ": ")])
@pytest.mark.parametrize("ensure_ascii", [False, True])
def test_exact_serializer_retains_stdlib_json_formatting_options(indent, separators, ensure_ascii):
    # The exactly representable half lets the ordinary encoder be an independent
    # formatting oracle, including indentation of nested lists/objects.
    kwargs = dict(indent=indent, separators=separators, ensure_ascii=ensure_ascii, sort_keys=True)
    ordinary = {"z": [0.5, {"escape": "<>&'\" Привет\n"}], "a": []}
    exact = {"z": [Decimal("0.5"), {"escape": "<>&'\" Привет\n"}], "a": []}
    assert exact_json_dumps(exact, **kwargs) == json.dumps(ordinary, **kwargs)


class GenericJinjaTokenizer:
    supports_exact_jinja_rendering = True

    def __init__(self, source, *, native_filter=False):
        self.chat_template = source
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        if not native_filter:
            environment.filters["tojson"] = lambda value, **kwargs: json.dumps(value, ensure_ascii=False, **kwargs)
        self.template = environment.from_string(source)
        self.special_tokens_map = {"bos_token": "START"}

    def apply_chat_template(self, conversation, *, tokenize=False, **kwargs):
        assert tokenize is False
        return self.template.render(**self.special_tokens_map, messages=conversation, **kwargs)


def test_builtin_jinja_json_filter_preserves_escaping_and_policies_for_exact_numbers():
    tokenizer = GenericJinjaTokenizer('{{ messages[1].tool_calls[0].function.arguments | tojson }}', native_filter=True)
    ordinary = history('{"value":0.5,"text":"Привет <>&"}')
    # Build independent ordinary values without normalizing floats to Decimal.
    ordinary[1]["tool_calls"][0]["function"]["arguments"]["value"] = 0.5
    expected = tokenizer.apply_chat_template(ordinary, tokenize=False)
    wrapped = RequestTokenizer(tokenizer, {})
    rendered = render_chat_prompt(wrapped, history('{"value":0.5,"text":"Привет <>&"}'))
    assert rendered == expected
    assert tokenizer.template.environment.policies["json.dumps_function"] is None


def test_selected_named_template_and_special_tokens_are_preserved_with_exact_history():
    template = '{{ bos_token }}{% if tools %}TOOLS{% endif %}{{ messages[1].tool_calls[0].function.arguments | tojson }}'
    tokenizer = GenericJinjaTokenizer("WRONG")
    tokenizer.chat_template = {"default": "WRONG", "tool_use": template}
    wrapped = RequestTokenizer(tokenizer, {}, chat_template="tool_use", tools=[{"type": "function"}])
    rendered = render_chat_prompt(wrapped, history())
    assert rendered.startswith("STARTTOOLS")
    assert FRACTION in rendered
    assert "WRONG" not in rendered


def test_native_tokenization_mode_cannot_silently_become_render_only_for_exact_history():
    wrapped = RequestTokenizer(GenericJinjaTokenizer("{{ messages|tojson }}"), {})
    with pytest.raises(ValueError, match="tokenize=False"):
        wrapped.apply_chat_template(history())


@pytest.mark.anyio
@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/responses"])
@pytest.mark.parametrize("stream", [False, True])
async def test_tool_history_reaches_python_backend_as_exact_json_numbers(endpoint, monkeypatch, route, stream):
    from gateway import generation, triton_client

    arguments = '{"fraction":' + FRACTION + ',"large":1e999,"small":1e-999,"number_text":"1e999"}'
    function = {"name": "echo", "arguments": arguments}
    user = {"role": "user", "content": "Read the measurements."}
    if route == "/v1/responses":
        body = {"input": [user, {"type": "function_call", "call_id": "call_measured", **function},
                          {"type": "function_call_output", "call_id": "call_measured", "output": "Measured."}]}
    else:
        body = {"messages": [user, {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_measured", "type": "function", "function": function}
        ]}, {"role": "tool", "tool_call_id": "call_measured", "content": "Measured."}]}

    infer_requests = []

    def python_backend(request):
        if request.method == "GET":
            return httpx.Response(200, json={"inputs": [], "outputs": [{"name": "text_output"}]})
        assert request.method == "POST" and request.url.path.endswith("/infer")
        tensors = {tensor["name"]: tensor for tensor in json.loads(request.content)["inputs"]}
        infer_requests.append(json.loads(tensors["chat_request"]["data"][0], parse_float=Decimal))
        return httpx.Response(200, json={"outputs": [{"name": "text_output", "data": ["</think>Done."]}]})

    monkeypatch.setattr(generation.registry, "get_backend", lambda *_: "python")
    transport = httpx.MockTransport(python_backend)
    async with httpx.AsyncClient(transport=transport) as backend_client:
        monkeypatch.setattr(triton_client, "get_http_client", lambda: backend_client)
        app_transport = httpx.ASGITransport(app=app_module.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=app_transport, base_url="http://test") as client:
            response = await client.post(route, json={**body, "model": "python-history", "stream": stream})
    assert response.status_code == 200, response.text
    if stream:
        events = sse(response)
        if route == "/v1/responses":
            assert events[-1]["response"]["output"][0]["content"][0]["text"] == "Done."
        else:
            content = "".join(choice["delta"].get("content", "") for packet in events
                              for choice in packet.get("choices", []))
            assert content == "Done."
    elif route == "/v1/responses":
        assert response.json()["output"][0]["content"][0]["text"] == "Done."
    else:
        assert response.json()["choices"][0]["message"]["content"] == "Done."
    assert len(infer_requests) == 1
    history = infer_requests[0]["messages"]
    assert history[1]["tool_calls"][0]["function"]["arguments"] == {
        "fraction": Decimal(FRACTION), "large": Decimal("1e999"), "small": Decimal("1e-999"),
        "number_text": "1e999",
    }
