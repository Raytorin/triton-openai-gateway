# SPDX-License-Identifier: Apache-2.0
"""A schema-directed wire parser must not invent values or round arguments."""
from decimal import Decimal
from fastapi import HTTPException
import json

import pytest

from gateway.tool_parsers import extract_tool_calls
from gateway.tool_stream import StreamingToolParser


def definition(schema):
    return {"name": "save", "strict": False, "parameters": {
        "type": "object", "properties": {"value": schema}}}


def parsed_value(schema, text, newline="\n"):
    tools = [{"type": "function", "function": definition(schema)}]
    raw = (f"<tool_call><function=save><parameter=value>{newline}{text}{newline}"
           "</parameter></function></tool_call>")
    calls, remaining = extract_tool_calls(raw, tools)
    assert remaining == ""
    assert len(calls) == 1
    return json.loads(calls[0]["function"]["arguments"], parse_float=Decimal)["value"]


@pytest.mark.parametrize("schema,text,expected", [
    ({"type": "string"}, "null", "null"),
    ({"type": "string"}, "NULL", "NULL"),
    ({"type": "string"}, "  null  ", "  null  "),
    ({"type": "string"}, "\nline\n", "\nline\n"),
    ({"type": "number"}, "9007199254740993", 9007199254740993),
    ({"type": "number"}, "0.12345678901234567890123456789", Decimal("0.12345678901234567890123456789")),
    ({"type": "number"}, "1e999", Decimal("1e999")),
    ({"type": "integer"}, "9007199254740993", 9007199254740993),
    ({"type": "boolean"}, "true", True),
    ({"type": "boolean"}, "false", False),
    ({"type": "boolean"}, " true ", True),
    ({"type": "boolean"}, "yes", "yes"),
    ({"type": "null"}, "null", None),
    ({"type": ["number", "null"]}, "null", None),
    ({"type": ["string", "null"]}, "null", "null"),
    ({"type": ["number", "integer"]}, "9007199254740993", 9007199254740993),
    ({"anyOf": [{"type": "number"}, {"type": "null"}]}, "null", None),
    ({"oneOf": [{"type": "string"}, {"type": "null"}]}, "null", "null"),
    ({"type": "number"}, "NaN", "NaN"),
    ({"type": "number"}, "Infinity", "Infinity"),
    ({}, "null", "null"),
    ({"type": "object"}, '{"value":9007199254740993}', {"value": 9007199254740993}),
    ({"type": "array"}, '[0.12345678901234567890123456789]', [Decimal("0.12345678901234567890123456789")]),
])
def test_qwen_values_follow_declared_types_without_loss(schema, text, expected):
    value = parsed_value(schema, text)
    assert value == expected
    assert type(value) is type(expected)


@pytest.mark.parametrize("newline", ["", "\n", "\r\n"])
@pytest.mark.parametrize("value", ["", "\n", "\r\n", "last line\r", "last line\n", "last line\r\n", "\nline\r"])
def test_qwen_string_values_preserve_unframed_line_endings(newline, value):
    assert parsed_value({"type": "string"}, value, newline) == value


def test_json_tool_payload_keeps_integer_and_decimal_precision():
    raw = '<tool_call>{"name":"save","arguments":{"value":0.12345678901234567890123456789,"id":9007199254740993}}</tool_call>'
    calls, content = extract_tool_calls(raw)
    assert content == ""
    args = json.loads(calls[0]["function"]["arguments"], parse_float=Decimal)
    assert args == {"value": Decimal("0.12345678901234567890123456789"), "id": 9007199254740993}


@pytest.mark.parametrize("wrapped", [False, True])
def test_qwen_stream_preserves_exact_values_across_fragmented_markup(wrapped):
    number = "0.12345678901234567890123456789"
    tools = [{"type": "function", "function": {"name": "save", "parameters": {
        "type": "object", "properties": {"value": {"type": "number"}, "text": {"type": "string"}}
    }}}]
    raw = (f"<function=save><parameter=value>{number}</parameter>"
           "<parameter=text>\r\nlast line\r\n\r\n</parameter></function>")
    if wrapped:
        raw = "<tool_call>" + raw + "</tool_call>"
    parser = StreamingToolParser(tools)
    emitted = []
    for index in range(0, len(raw), 7):
        emitted.extend(parser.feed(raw[index:index + 7]))
    emitted.extend(parser.feed("", final=True))
    fragments = [call["function"].get("arguments", "") for event in emitted for call in event.get("tool_calls", [])]
    assert len(fragments) >= 2
    assert json.loads("".join(fragments), parse_float=Decimal) == {"value": Decimal(number), "text": "last line\r\n"}


def test_quoted_non_call_markup_stays_content_in_a_tool_aware_stream():
    raw = '"<function=save></function>"'
    parser = StreamingToolParser([])
    events = [event for part in raw for event in parser.feed(part)]
    events.extend(parser.feed("", final=True))
    assert not any("tool_calls" in event for event in events)
    assert "".join(event["content"] for event in events) == raw


@pytest.mark.parametrize("raw", [
    '<tool_call>{"name":"save","arguments":{"same":1,"same":2}}</tool_call>',
    '<function=save><parameter=same>1</parameter><parameter=same>2</parameter></function>',
    '<function=save>unexpected body</function>',
])
def test_recognized_malformed_calls_fail_even_in_one_transport_packet(raw):
    parser = StreamingToolParser([])
    with pytest.raises(HTTPException) as error:
        parser.feed(raw)
    assert error.value.status_code == 502
