# SPDX-License-Identifier: Apache-2.0
"""Incremental tool parsing preserves ordinary text and stable OpenAI deltas."""
import json

import pytest

from gateway.tool_stream import StreamingToolParser


TOOLS = [{"type": "function", "function": {
    "name": "weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"},
        "enabled": {"type": "boolean"}, "options": {"type": "object"}}}}}]


def parser():
    return StreamingToolParser(TOOLS)


def reconstruct(events):
    content = ""
    calls = {}
    for delta in events:
        content += delta.get("content", "")
        for call in delta.get("tool_calls", []):
            index = call["index"]
            if index not in calls:
                assert call.get("id")
                assert call.get("type") == "function"
                assert call.get("function", {}).get("name")
                calls[index] = {"id": call["id"], "name": call["function"]["name"], "arguments": ""}
            else:
                assert "id" not in call
                assert "name" not in call.get("function", {})
            calls[index]["arguments"] += call.get("function", {}).get("arguments", "")
    return content, calls


def test_plain_text_with_unused_tools_streams_before_final():
    output = parser()
    assert output.feed("A plain ") == [{"content": "A plain "}]
    assert output.feed("answer.") == [{"content": "answer."}]
    assert output.feed("", final=True) == []
    assert not output.has_tool_calls


def test_partial_tool_marker_is_held_then_plain_text_released():
    output = parser()
    assert output.feed("Some <tool") == [{"content": "Some "}]
    assert output.feed("box> text") == [{"content": "<toolbox> text"}]
    assert output.feed("<tool", final=True) == [{"content": "<tool"}]


def test_json_arguments_stream_before_tool_block_closes():
    output = parser()
    first = output.feed('<tool_call>{"name":"weather","arguments":{"city":"Par')
    content, calls = reconstruct(first)
    assert content == ""
    assert calls[0]["name"] == "weather"
    assert calls[0]["arguments"] == '{"city":"Par'
    second = output.feed('is","days":2}}</tool_call>')
    content, calls = reconstruct(first + second + output.feed("", final=True))
    assert content == ""
    assert json.loads(calls[0]["arguments"]) == {"city": "Paris", "days": 2}
    assert output.has_tool_calls


@pytest.mark.parametrize("position", range(1, 123))
def test_every_json_tool_delimiter_split_preserves_arguments(position):
    raw = ('Prefix <tool_call>{"function":{"name":"weather",'
           '"arguments":{"city":"A \\\"quoted\\\" place","options":{"x":[1,true,null]}}}}</tool_call> suffix')
    position = min(position, len(raw) - 1)
    output = parser()
    events = output.feed(raw[:position]) + output.feed(raw[position:]) + output.feed("", final=True)
    content, calls = reconstruct(events)
    assert content == "Prefix  suffix"
    assert json.loads(calls[0]["arguments"]) == {"city": 'A "quoted" place', "options": {"x": [1, True, None]}}


def test_argument_before_name_is_retained_until_name_known():
    output = parser()
    first = output.feed('<tool_call>{"arguments":{"city":"Paris"},')
    assert first == []
    events = first + output.feed('"name":"weather"}</tool_call>') + output.feed("", final=True)
    assert json.loads(reconstruct(events)[1][0]["arguments"]) == {"city": "Paris"}


def test_string_arguments_decode_escapes_without_dropping_chunks():
    raw = '<tool_call>' + json.dumps({"name": "weather", "arguments": '{"city":"München 😀 \\ path"}'}, ensure_ascii=True) + '</tool_call>'
    output = parser()
    events = []
    for char in raw:
        events.extend(output.feed(char))
    events.extend(output.feed("", final=True))
    assert reconstruct(events)[1][0]["arguments"] == '{"city":"München 😀 \\ path"}'


def test_wrapped_json_array_has_stable_independent_call_indices():
    raw = '<tool_call>[{"name":"weather","arguments":{"city":"Paris"}},{"name":"weather","arguments":{"city":"London"}}]</tool_call>'
    output = parser()
    events = []
    for char in raw:
        events.extend(output.feed(char))
    events.extend(output.feed("", final=True))
    calls = reconstruct(events)[1]
    assert list(calls) == [0, 1]
    assert calls[0]["id"] != calls[1]["id"]
    assert [json.loads(item["arguments"])["city"] for item in calls.values()] == ["Paris", "London"]


def test_coder_parameters_stream_as_they_complete_with_types():
    output = parser()
    first = output.feed('<tool_call><function=weather><parameter=city>\nParis\n</parameter>')
    assert reconstruct(first)[1][0]["arguments"] == '{"city":"Paris"'
    second = output.feed('<parameter=days>2</parameter><parameter=enabled>true</parameter>')
    third = output.feed('<parameter=options>{"a":[1,2]}</parameter></function></tool_call>')
    calls = reconstruct(first + second + third + output.feed("", final=True))[1]
    assert json.loads(calls[0]["arguments"]) == {"city": "Paris", "days": 2, "enabled": True, "options": {"a": [1, 2]}}


@pytest.mark.parametrize("position", range(1, 90))
def test_every_coder_marker_split_is_preserved(position):
    raw = '<tool_call><function=weather><parameter=city>Paris</parameter></function></tool_call>'
    position = min(position, len(raw) - 1)
    output = parser()
    events = output.feed(raw[:position]) + output.feed(raw[position:]) + output.feed("", final=True)
    content, calls = reconstruct(events)
    assert content == ""
    assert json.loads(calls[0]["arguments"]) == {"city": "Paris"}


def test_raw_function_fallback_and_multiple_functions():
    output = parser()
    events = output.feed('<function=weather><parameter=city>Paris</parameter></function>')
    events += output.feed('<function=weather><parameter=city>London</parameter></function>', final=True)
    calls = reconstruct(events)[1]
    assert [json.loads(item["arguments"])["city"] for item in calls.values()] == ["Paris", "London"]


def test_unknown_complete_tool_block_is_literal_content():
    raw = '<tool_call><parameter=city>Paris</parameter></tool_call>'
    output = parser()
    events = output.feed(raw) + output.feed("", final=True)
    assert reconstruct(events) == (raw, {})


def test_malformed_json_before_commit_is_literal_content():
    raw = '<tool_call>{"broken":}</tool_call>'
    output = parser()
    assert reconstruct(output.feed(raw) + output.feed("", final=True)) == (raw, {})


def test_invalid_tool_after_name_emitted_raises():
    output = parser()
    assert output.feed('<tool_call>{"name":"weather",')
    with pytest.raises(ValueError):
        output.feed('"arguments":{"city":invalid}}</tool_call>')


def test_incomplete_committed_tool_fails_on_normal_finish():
    output = parser()
    output.feed('<tool_call>{"name":"weather","arguments":{"city":"Par')
    with pytest.raises(ValueError):
        output.feed("", final=True)


def test_length_limited_tool_keeps_partial_arguments_without_closures():
    output = parser()
    events = output.feed('<tool_call>{"name":"weather","arguments":{"city":"Par')
    events += output.feed("", final=True, allow_incomplete=True)
    assert reconstruct(events)[1][0]["arguments"] == '{"city":"Par'


def test_bare_json_fallback_is_parsed_at_final_without_synthetic_deltas():
    output = parser()
    assert output.feed('{"name":"weather","arguments":{"city":"Paris"}}') == []
    events = output.feed("", final=True)
    calls = reconstruct(events)[1]
    assert len([event for event in events if event.get("tool_calls")]) == 1
    assert json.loads(calls[0]["arguments"]) == {"city": "Paris"}


def test_ordinary_json_with_tools_is_preserved():
    raw = '{"summary":"a plain answer"}'
    output = parser()
    assert reconstruct(output.feed(raw) + output.feed("", final=True)) == (raw, {})


@pytest.mark.parametrize("payload", ["[]", '[{"name":"weather"},3]'])
def test_invalid_array_before_emission_preserves_the_whole_block(payload):
    raw = '<tool_call>' + payload + '</tool_call>'
    output = parser()
    assert reconstruct(output.feed(raw) + output.feed("", final=True)) == (raw, {})


def test_invalid_array_element_after_committed_call_raises():
    output = parser()
    assert output.feed('<tool_call>[{"name":"weather"},')
    with pytest.raises(ValueError):
        output.feed('3]</tool_call>')


def test_identical_text_fragments_are_not_deduplicated():
    output = parser()
    events = output.feed("same ") + output.feed("same ") + output.feed("", final=True)
    assert reconstruct(events) == ("same same ", {})


def test_missing_arguments_produce_the_existing_empty_object_default():
    output = parser()
    events = output.feed('<tool_call>{"name":"weather"}</tool_call>')
    events += output.feed("", final=True)
    assert reconstruct(events)[1][0]["arguments"] == "{}"


def test_nested_function_fields_keep_existing_arguments_precedence():
    output = parser()
    raw = '<tool_call>{"function":{"name":"weather"},"arguments":{"ignored":true}}</tool_call>'
    events = output.feed(raw) + output.feed("", final=True)
    assert reconstruct(events)[1][0]["arguments"] == "{}"


def test_argument_shape_cannot_change_after_committed_nested_function():
    output = parser()
    assert output.feed('<tool_call>{"function":{"name":"weather"},')
    with pytest.raises(ValueError):
        output.feed('"arguments":{"ignored":true}}</tool_call>')
