# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0
"""Incremental adapters for the gateway's existing tagged tool formats."""
from __future__ import annotations

from dataclasses import dataclass
import json
import uuid

from fastapi import HTTPException

from .tool_parsers import (
    _convert_parameter_value,
    ANY_TOOL_OPEN_OR_JSON,
    JSON_BOUNDARY_DECODER,
    InvalidJsonToolCall,
    ToolMarkupScanner,
    UnsupportedJsonNumber,
    _tool_parameter_schemas,
    encode_exact_value,
    extract_tool_calls,
    load_exact_json,
    parse_wrapped_json_call,
    unwrap_qwen_parameter,
)


_OPEN = "<tool_call>"
_CLOSE = "</tool_call>"
_FUNCTION = "<function="
_PARAMETER = "<parameter="


@dataclass
class _Call:
    name: str = ""
    arguments: str = ""
    index: int | None = None
    identifier: str = ""
    emitted: int = 0


@dataclass
class _Frame:
    kind: str
    path: tuple
    start: int
    phase: str
    key: str = ""
    index: int = 0


@dataclass
class _Argument:
    start: int
    string: bool
    end: int | None = None
    decoded: int = 1


class _JsonTools:
    """Track JSON token boundaries without completing unfinished arguments."""
    def __init__(self):
        self.text = ""
        self.cursor = 0
        self.stack: list[_Frame] = []
        self.calls: dict[tuple, _Call] = {}
        self.starts: dict[tuple, int] = {}
        self.argument_ranges: dict[tuple, _Argument] = {}
        self.expected_arguments: dict[tuple, str] = {}
        self.string_start: int | None = None
        self.string_key = False
        self.string_path: tuple = ()
        self.escaped = False
        self.primitive_start: int | None = None
        self.primitive_path: tuple = ()
        self.root_array = False
        self.started = False
        self.end: int | None = None

    def _call_path(self, path):
        return path[:1] if self.root_array else ()

    def _field(self, path, field):
        base = self._call_path(path)
        return base if path[len(base):] in ((field,), ("function", field)) else None

    def _begin(self, path, start, char):
        if path == () and not self.started:
            self.root_array = char == "["
            self.started = True
        if self.root_array and len(path) == 1 and char != "{":
            raise ValueError("A tool call array must contain objects")
        if char == "{" and (path == () and not self.root_array
                             or self.root_array and len(path) == 1):
            self.calls[path] = _Call()
            self.starts[path] = start
        base = self._field(path, "arguments")
        if base is not None and base in self.calls:
            if base in self.argument_ranges:
                raise ValueError("Repeated tool arguments cannot be streamed")
            self.argument_ranges[base] = _Argument(start, string=char == '"')

    def _complete(self, path, start, end):
        base = self._field(path, "arguments")
        if base in self.argument_ranges:
            self.argument_ranges[base].end = end
        base = self._field(path, "name")
        if base is not None and base in self.calls:
            value = json.loads(self.text[start:end])
            if not isinstance(value, str) or not value:
                raise ValueError("Tool function name must be a nonempty string")
            call = self.calls[base]
            if call.name and call.name != value:
                raise ValueError("Tool function name changed after it was parsed")
            call.name = value
        if path in self.calls:
            parsed = parse_wrapped_json_call(self.text[self.starts[path]:end])
            if parsed is None:
                raise ValueError("JSON object is not a tool call")
            call = self.calls[path]
            if call.name and call.name != parsed["function"]["name"]:
                raise ValueError("Tool function name changed after it was parsed")
            call.name = parsed["function"]["name"]
            self.expected_arguments[path] = parsed["function"]["arguments"]
            if path not in self.argument_ranges:
                call.arguments = parsed["function"]["arguments"]
        if self.stack:
            parent = self.stack[-1]
            parent.phase = "comma"
        else:
            self.end = end

    def _path(self):
        if not self.stack:
            return ()
        parent = self.stack[-1]
        return parent.path + ((parent.key,) if parent.kind == "{" else (parent.index,))

    def _string(self):
        while self.cursor < len(self.text):
            char = self.text[self.cursor]
            self.cursor += 1
            if self.escaped:
                self.escaped = False
            elif char == "\\":
                self.escaped = True
            elif char == '"':
                value = json.loads(self.text[self.string_start:self.cursor])
                start = self.string_start
                self.string_start = None
                if self.string_key:
                    parent = self.stack[-1]
                    parent.key, parent.phase = value, "colon"
                else:
                    self._complete(self.string_path, start, self.cursor)
                return True
            elif ord(char) < 32:
                raise ValueError("Unescaped control character in tool JSON")
        return False

    def advance(self, text):
        self.text = text
        while self.cursor < len(text) and self.end is None:
            if self.string_start is not None:
                if not self._string():
                    break
                continue
            char = text[self.cursor]
            if self.primitive_start is not None:
                if char not in " \t\r\n,]}":
                    self.cursor += 1
                    continue
                JSON_BOUNDARY_DECODER.decode(text[self.primitive_start:self.cursor])
                start = self.primitive_start
                self.primitive_start = None
                self._complete(self.primitive_path, start, self.cursor)
                continue
            if char.isspace():
                self.cursor += 1
                continue
            parent = self.stack[-1] if self.stack else None
            if parent and char == ("}" if parent.kind == "{" else "]"):
                if parent.phase not in {"first", "comma"}:
                    raise ValueError("Incomplete tool JSON value")
                self.stack.pop()
                self.cursor += 1
                self._complete(parent.path, parent.start, self.cursor)
                continue
            if parent and parent.phase == "comma":
                if char != ",":
                    raise ValueError("Expected comma in tool JSON")
                parent.phase = "key" if parent.kind == "{" else "value"
                parent.index += 1
                self.cursor += 1
                continue
            if parent and parent.kind == "{" and parent.phase in {"first", "key"}:
                if char != '"':
                    raise ValueError("Expected key in tool JSON")
                self.string_start, self.string_key = self.cursor, True
                self.escaped = False
                self.cursor += 1
                continue
            if parent and parent.phase == "colon":
                if char != ":":
                    raise ValueError("Expected colon in tool JSON")
                parent.phase = "value"
                self.cursor += 1
                continue
            path = self._path()
            self._begin(path, self.cursor, char)
            if char in "{[":
                self.stack.append(_Frame(char, path, self.cursor, "first"))
                self.cursor += 1
            elif char == '"':
                self.string_start, self.string_key, self.string_path = self.cursor, False, path
                self.escaped = False
                self.cursor += 1
            elif char in "-0123456789tfn":
                self.primitive_start, self.primitive_path = self.cursor, path
                self.cursor += 1
            else:
                raise ValueError("Invalid tool JSON value")
        if self.end is not None:
            JSON_BOUNDARY_DECODER.decode(text[:self.end])
            if not self.calls:
                raise ValueError("Tool call array cannot be empty")
        for path, argument in self.argument_ranges.items():
            end = argument.end if argument.end is not None else self.cursor
            if argument.string:
                raw = text[argument.start:end]
                fragment, argument.decoded = _decoded_string_fragment(
                    raw, argument.decoded, complete=argument.end is not None,
                )
                self.calls[path].arguments += fragment
            else:
                self.calls[path].arguments = text[argument.start:end]
        for path, expected in self.expected_arguments.items():
            call = self.calls[path]
            if call.arguments == expected:
                continue
            try:
                same_value = load_exact_json(call.arguments) == load_exact_json(expected)
            except (ValueError, TypeError, UnsupportedJsonNumber):
                same_value = False
            if not same_value:
                if call.index is not None:
                    raise ValueError("Tool arguments changed after they were streamed")
                call.arguments = expected
                self.argument_ranges.pop(path, None)
        return self.end


def _decoded_string_fragment(raw, start, *, complete):
    # Only the new, complete escape sequences are decoded. In particular, a
    # surrogate pair may cross several transport fragments and remains held
    # until both code units are available.
    limit = len(raw) - 1 if complete else len(raw)
    cursor = start
    while cursor < limit:
        if raw[cursor] != "\\":
            cursor += 1
            continue
        if cursor + 1 >= limit:
            break
        if raw[cursor + 1] == "u":
            if cursor + 6 > limit:
                break
            code = int(raw[cursor + 2:cursor + 6], 16)
            if 0xD800 <= code <= 0xDBFF:
                if cursor + 12 > limit:
                    break
                second = raw[cursor + 6:cursor + 12]
                if not second.startswith("\\u") or not 0xDC00 <= int(second[2:], 16) <= 0xDFFF:
                    raise ValueError("Invalid Unicode surrogate in tool arguments")
                cursor += 12
            else:
                cursor += 6
        else:
            cursor += 2
    if complete and cursor != limit:
        raise ValueError("Incomplete escape in tool arguments")
    fragment = json.loads('"' + raw[start:cursor] + '"') if cursor > start else ""
    return fragment, cursor


class _XmlTools:
    def __init__(self, schemas, *, wrapped):
        self.schemas = schemas
        self.wrapped = wrapped
        self.cursor = 0
        self.calls: list[_Call] = []
        self.active: _Call | None = None
        self.parameters: set[str] = set()
        self.parameter: str | None = None
        self.value_start = 0
        self.end = None

    def advance(self, text):
        while self.cursor < len(text):
            if self.parameter is not None:
                end = text.find("</parameter>", self.cursor)
                if end < 0:
                    return None
                value = unwrap_qwen_parameter(text[self.value_start:end])
                if self.parameter in self.parameters:
                    raise HTTPException(502, "Model output contained duplicate Qwen function parameters")
                schema = self.schemas.get(self.active.name, {}).get(self.parameter)
                value = _convert_parameter_value(value, schema)
                separator = "," if self.parameters else ""
                name = json.dumps(self.parameter, ensure_ascii=False)
                encoded = encode_exact_value(value)
                self.active.arguments += separator + name + ":" + encoded
                self.parameters.add(self.parameter)
                self.parameter = None
                self.cursor = end + len("</parameter>")
                continue
            if text[self.cursor].isspace():
                self.cursor += 1
                continue
            tail = text[self.cursor:]
            if self.active is None:
                if self.wrapped and tail.startswith(_CLOSE):
                    self.end = self.cursor
                    return self.end
                if _CLOSE.startswith(tail) or _FUNCTION.startswith(tail):
                    return None
                if not tail.startswith(_FUNCTION):
                    raise ValueError("Expected tool function")
                end = text.find(">", self.cursor + len(_FUNCTION))
                if end < 0:
                    return None
                name = text[self.cursor + len(_FUNCTION):end].strip()
                if not name or "\n" in name or "\r" in name:
                    raise ValueError("Invalid tool function name")
                self.active = _Call(name=name, arguments="{")
                self.calls.append(self.active)
                self.parameters.clear()
                self.cursor = end + 1
                continue
            if tail.startswith("</function>"):
                self.active.arguments += "}"
                self.active = None
                self.cursor += len("</function>")
                if not self.wrapped:
                    self.end = self.cursor
                    return self.end
                continue
            if "</function>".startswith(tail) or _PARAMETER.startswith(tail):
                return None
            if not tail.startswith(_PARAMETER):
                raise HTTPException(502, "Model output contained invalid Qwen function parameter framing")
            end = text.find(">", self.cursor + len(_PARAMETER))
            if end < 0:
                return None
            self.parameter = text[self.cursor + len(_PARAMETER):end].strip()
            if not self.parameter:
                raise HTTPException(502, "Model output contained invalid Qwen function parameter framing")
            self.cursor = self.value_start = end + 1
        return None


class StreamingToolParser:
    """Forward text promptly and emit tagged tool arguments incrementally.

    Whole-response bare JSON is classified at completion, preserving its
    ambiguity with ordinary JSON content. Tagged formats have explicit grammar
    boundaries and can publish argument fragments before the call finishes.
    """
    def __init__(self, tools, parser_name=None):
        self.tools, self.parser_name = tools, parser_name
        self._schemas = _tool_parameter_schemas(tools)
        self._pending = ""
        self._block = None
        self._wrapped = True
        self._invalid = False
        self._bare = False
        self._started = False
        self._markup = ToolMarkupScanner()
        self._finished = False
        self._calls: list[_Call] = []

    @property
    def has_tool_calls(self):
        return bool(self._calls)

    @property
    def has_incomplete_call(self):
        return self._committed()

    @property
    def calls(self):
        return [
            {
                "id": call.identifier,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in self._calls
        ]

    def _flush(self, calls):
        events = []
        for call in calls:
            if not call.name:
                continue
            if call.index is None:
                call.index = len(self._calls)
                call.identifier = f"call_{uuid.uuid4().hex[:24]}"
                self._calls.append(call)
                delta = {
                    "index": call.index,
                    "id": call.identifier,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
            else:
                if len(call.arguments) == call.emitted:
                    continue
                delta = {
                    "index": call.index,
                    "function": {"arguments": call.arguments[call.emitted:]},
                }
            call.emitted = len(call.arguments)
            events.append({"tool_calls": [delta]})
        return events

    def _block_calls(self):
        if isinstance(self._block, _JsonTools):
            return list(self._block.calls.values())
        return self._block.calls if self._block else []

    def _committed(self):
        return any(call.index is not None for call in self._block_calls())

    def _fallback(self):
        calls, content = extract_tool_calls(self._pending, self.tools, self.parser_name)
        events = [{"content": content}] if content else []
        for call in calls:
            parsed = _Call(
                name=call["function"]["name"],
                arguments=call["function"]["arguments"],
            )
            events.extend(self._flush([parsed]))
        self._pending = ""
        return events

    def feed(self, text_delta, *, final=False, allow_incomplete=False):
        if self._finished:
            if text_delta:
                raise ValueError("Tool parser already finished")
            return []
        self._pending += text_delta
        events = []
        if not self._started and self._pending:
            stripped = self._pending.lstrip()
            if stripped:
                self._bare = stripped[0] in "{["
                self._started = True
        if self._bare:
            if final:
                events.extend(self._fallback())
                self._finished = True
            return events
        while self._pending:
            in_block = self._block is not None or self._pending.startswith(_OPEN)
            if in_block:
                opening = len(_OPEN) if self._wrapped else 0
                body = self._pending[opening:]
                stripped = body.lstrip()
                if self._block is None and not self._invalid:
                    if stripped.startswith(("{", "[")):
                        self._block = _JsonTools()
                    elif stripped.startswith(_FUNCTION):
                        self._block = _XmlTools(self._schemas, wrapped=self._wrapped)
                    elif stripped and not _FUNCTION.startswith(stripped):
                        self._invalid = True
                end = None
                try:
                    if self._block is not None and not self._invalid:
                        end = self._block.advance(body)
                except (InvalidJsonToolCall, UnsupportedJsonNumber) as exc:
                    raise HTTPException(502, "Model output contained invalid function-tool JSON") from exc
                except (ValueError, TypeError) as exc:
                    if self._committed():
                        raise ValueError("Malformed streamed tool call") from exc
                    self._invalid = True
                if not self._invalid:
                    events.extend(self._flush(self._block_calls()))
                if self._invalid:
                    ending = self._pending.find(_CLOSE)
                    if ending < 0:
                        if not final:
                            break
                        ending = len(self._pending)
                    else:
                        ending += len(_CLOSE)
                    events.append({"content": self._pending[:ending]})
                elif end is not None:
                    ending = opening + end
                    if self._wrapped:
                        tail = self._pending[ending:]
                        whitespace = len(tail) - len(tail.lstrip())
                        tail = tail[whitespace:]
                        if not tail.startswith(_CLOSE):
                            if not final and (not tail or _CLOSE.startswith(tail)):
                                break
                            if final and allow_incomplete and (not tail or _CLOSE.startswith(tail)):
                                ending = len(self._pending)
                            else:
                                raise ValueError("Missing streamed tool block ending")
                        else:
                            ending += whitespace + len(_CLOSE)
                else:
                    if not final:
                        break
                    if self._committed():
                        if not allow_incomplete:
                            raise ValueError("Incomplete streamed tool call")
                    else:
                        events.extend(self._fallback())
                    self._pending = ""
                    break
                self._pending = self._pending[ending:]
                self._block = None
                self._invalid = False
                self._wrapped = True
                continue
            holdback = 0
            if not final:
                for marker in (_OPEN, _FUNCTION):
                    for length in range(1, min(len(marker), len(self._pending) + 1)):
                        if self._pending.endswith(marker[:length]):
                            holdback = max(holdback, length)
            safe = len(self._pending) - holdback
            if match := self._markup.search(self._pending[:safe], ANY_TOOL_OPEN_OR_JSON):
                index = match.start()
                if index:
                    events.append({"content": self._pending[:index]})
                    self._pending = self._pending[index:]
                self._wrapped = self._pending.startswith(_OPEN)
                if not self._wrapped:
                    self._block = _XmlTools(self._schemas, wrapped=False)
                continue
            if safe:
                events.append({"content": self._pending[:safe]})
                self._pending = self._pending[safe:]
            break
        if final:
            self._finished = True
        return events
