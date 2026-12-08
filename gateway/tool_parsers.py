# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import re
import uuid
from pathlib import Path
from typing import Any

import rapidjson
from fastapi import HTTPException
from referencing import Registry
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

from .sanitizer import trim_completion_at_marker


QWEN3_CODER_PARSER = "qwen3_coder"
KNOWN_PARSER_FILES = {
    "qwen3coder_tool_parser.py": QWEN3_CODER_PARSER,
    "qwen3_coder_tool_parser.py": QWEN3_CODER_PARSER,
}

TOOL_BOUNDARY_RE = re.compile(r'</?tool_call>|<parameter=[^>\r\n]+>|[][{},:"]')
TOOL_CLOSE_RE = re.compile(r"\s*</tool_call>")
JSON_BOUNDARY_DECODER = json.JSONDecoder(parse_float=str, parse_int=str)
FUNCTION_OPEN_OR_JSON = re.compile(r'<function=([^>\r\n]+)>|<tool_call>|[][{},:"]')
ANY_TOOL_OPEN_OR_JSON = re.compile(r'<tool_call>|<function=|[][{},:"]')
STRING_BOUNDARY_RE = re.compile(r'["\\\x00-\x1f]')
NONSPACE_RE = re.compile(r"\S")
PARENT_TAG_RE = re.compile(r"<(/?)(function|tool_call)(?:=[^>\r\n]+)?>")
FUNCTION_BOUNDARY_RE = re.compile(r"</function>|<function=[^>\r\n]+>|<parameter=[^>\r\n]+>|<tool_call>")
PARAMETER_HEADER_RE = re.compile(r"<parameter=([^>\r\n]+)>")
PARAMETER_CONTROL_LINE_RE = re.compile(r"^<parameter=[^>\r\n]+>\r?$", re.MULTILINE)
FUNCTION_DEFINITION_FIELDS = frozenset({"description", "parameters", "strict"})


class ToolMarkupScanner:
    """Recognize protocol openers outside JSON strings in surrounding text.

    A quote in prose (such as an inch mark) has no framing role. A JSON string
    belongs to a leading quoted document or to an object/array value.
    """

    def __init__(self, *, document_start=True):
        self.depth = 0
        self.in_string = False
        self.string_expected = False
        self.document_start = document_start
        self.escaped = False

    def search(self, text: str, pattern: re.Pattern, cursor: int = 0):
        if self.document_start:
            first = NONSPACE_RE.search(text, cursor)
            if first is None:
                return None
            self.document_start = False
            self.in_string = first.group() == '"'
            cursor = first.end() if self.in_string else first.start()
        while cursor < len(text):
            if self.in_string:
                if self.escaped:
                    self.escaped = False
                    if ord(text[cursor]) < 32:
                        self.in_string = False
                    cursor += 1
                    continue
                match = STRING_BOUNDARY_RE.search(text, cursor)
                if match is None:
                    return None
                self.escaped = match.group() == "\\"
                self.in_string = self.escaped
            else:
                match = pattern.search(text, cursor)
                end = len(text) if match is None else match.start()
                if self.string_expected and NONSPACE_RE.search(text, cursor, end):
                    self.string_expected = False
                if match is None:
                    return None
                marker = match.group()
                if marker == '"':
                    self.in_string = self.string_expected
                    self.string_expected = False
                elif marker in ("[", "{"):
                    self.depth += 1
                    self.string_expected = True
                elif marker in ("]", "}"):
                    self.depth = max(0, self.depth - 1)
                    self.string_expected = False
                elif marker in (":", ","):
                    self.string_expected = self.depth > 0
                else:
                    self.string_expected = False
                    return match
            cursor = match.end()
        return None


class InvalidJsonToolCall(ValueError):
    """A recognized function call contains invalid JSON data."""


class UnsupportedJsonNumber(Exception):
    """A JSON numeric value cannot be represented by the exact decoder."""


class _JsonNumber:
    """Keep a numeric lexeme distinct from strings until call recognition."""

    def __init__(self, text: str):
        self.text = text


class _DuplicateJsonKeys(dict):
    """Retain a duplicate-key object until the surrounding call is recognized."""


def _defer_duplicate_keys(pairs):
    result = dict(pairs)
    return _DuplicateJsonKeys(result) if len(result) != len(pairs) else result


_JSON_CALL_DECODER = json.JSONDecoder(
    parse_float=_JsonNumber,
    parse_int=_JsonNumber,
    parse_constant=_JsonNumber,
    object_pairs_hook=_defer_duplicate_keys,
)


def detect_model_tool_parser(model_path: Path) -> str | None:
    """Select a trusted built-in parser using files shipped with the model."""
    search_roots = (
        model_path,
        model_path / "tokenizer",
        model_path.parent / "tokenizer",
    )
    for root in search_roots:
        for filename, parser_name in KNOWN_PARSER_FILES.items():
            if (root / filename).is_file():
                return parser_name
    return None


def normalize_tool_calls_for_template(value: Any) -> Any:
    """Convert OpenAI JSON argument strings to mappings used by chat templates."""
    if not isinstance(value, list):
        return value

    normalized_calls: list[Any] = []
    for tool_call in value:
        if not isinstance(tool_call, dict):
            normalized_calls.append(tool_call)
            continue

        normalized_call = dict(tool_call)
        function = normalized_call.get("function")
        if isinstance(function, dict):
            normalized_function = dict(function)
            arguments = normalized_function.get("arguments")
            if isinstance(arguments, str):
                try:
                    decoded_arguments = load_exact_json(arguments)
                except UnsupportedJsonNumber as exc:
                    raise HTTPException(400, "Tool call history contains a JSON number outside the supported range") from exc
                except (ValueError, TypeError):
                    decoded_arguments = None
                if isinstance(decoded_arguments, dict):
                    normalized_function["arguments"] = decoded_arguments
            normalized_call["function"] = normalized_function
        normalized_calls.append(normalized_call)
    return normalized_calls


def extract_tool_calls(
    generated_text: str,
    tools: list[dict[str, Any]] | None = None,
    parser_name: str | None = None,
    *,
    sanitize_prose: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    try:
        return _extract_tool_calls(generated_text, tools, parser_name, sanitize_prose)
    except UnsupportedJsonNumber as exc:
        raise HTTPException(502, "The model returned a tool argument JSON number outside the supported range") from exc
    except ValueError as exc:
        raise HTTPException(502, "Model output contained invalid function-tool JSON") from exc


def _extract_tool_calls(
    generated_text: str,
    tools: list[dict[str, Any]] | None = None,
    parser_name: str | None = None,
    sanitize_prose: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Convert supported model tool formats to OpenAI-compatible tool calls.

    The model-specific parser is tried first when detected. Both parsers are
    always retained as fallbacks so models without a bundled parser file still
    work when they emit one of the known formats.
    """
    parser_order = (
        (_parse_qwen3_coder_payload, _parse_json_payload)
        if parser_name == QWEN3_CODER_PARSER
        else (_parse_json_payload, _parse_qwen3_coder_payload)
    )

    # A complete leading JSON value owns its strings, even if followed by prose.
    # Only a standalone value can be interpreted as a bare JSON call.
    scan_start = 0
    start = len(generated_text) - len(generated_text.lstrip())
    if generated_text.startswith(("{", "[", '"'), start):
        try:
            value, scan_start = _JSON_CALL_DECODER.raw_decode(generated_text, start)
        except ValueError:
            pass
        else:
            if not generated_text[scan_start:].strip():
                calls = _tool_calls_from_json(value, wrapped=False)
                return calls, _remove_spans(generated_text, [(start, scan_start)]) if calls else generated_text

    tool_calls: list[dict[str, Any]] = []
    parsed_spans: list[tuple[int, int]] = []

    schemas = _tool_parameter_schemas(tools)
    for start, end, payload, function_name in _tool_blocks(generated_text, scan_start):
        if sanitize_prose:
            prefix = _remove_spans(generated_text[:start], parsed_spans)
            visible, stopped = trim_completion_at_marker(prefix)
            if stopped:
                return tool_calls, visible
        if function_name is not None:
            if call := _parse_qwen3_coder_function(function_name, payload, schemas):
                tool_calls.append(call)
                # Only a closing wrapper immediately after a complete call
                # belongs to the recovered frame. Keep all surrounding prose.
                closing = TOOL_CLOSE_RE.match(generated_text, end)
                parsed_spans.append((start, closing.end() if closing is not None else end))
        else:
            parsed, spans = _parse_with_fallbacks(payload, schemas, parser_order)
            if parsed:
                tool_calls.extend(parsed)
                if not _remove_spans(payload, spans).strip():
                    parsed_spans.append((start, end))
                    continue
                # The wrapper and parsed functions are protocol framing. Keep
                # text between them, including its original whitespace.
                payload_start = start + len("<tool_call>")
                parsed_spans.append((start, payload_start))
                parsed_spans.extend((payload_start + a, payload_start + b) for a, b in spans)
                parsed_spans.append((payload_start + len(payload), end))

    content = _remove_spans(generated_text, parsed_spans) if parsed_spans else generated_text
    if sanitize_prose:
        content, _ = trim_completion_at_marker(content)
    return tool_calls, content


def _tool_blocks(text: str, cursor: int, *, wrappers: bool = True):
    """Scan wrappers and bare functions in order, skipping framed argument data."""
    scanner = ToolMarkupScanner(document_start=cursor == 0)
    unclosed_wrapper = None
    while (opening := scanner.search(text, FUNCTION_OPEN_OR_JSON, cursor)) is not None:
        start, payload_start = opening.span()
        function_name = opening.group(1)
        if function_name is None:
            wrapper_end = _find_tool_wrapper_end(text, payload_start) if wrappers else None
            if wrapper_end is not None:
                payload_end, cursor = wrapper_end
                yield start, cursor, text[payload_start:payload_end], None
                unclosed_wrapper = None
            else:
                # A fully closed function can survive missing outer framing.
                # A wrapped JSON string still owns any literal tags it contains.
                unclosed_wrapper = (start, payload_start) if wrappers else None
                scanner = ToolMarkupScanner()
                cursor = payload_start
            continue

        payload_end, cursor = _find_qwen_function_end(text, payload_start)
        if payload_end is not None:
            if unclosed_wrapper is not None and not NONSPACE_RE.search(text, unclosed_wrapper[1], start):
                start = unclosed_wrapper[0]
            yield start, cursor, text[payload_start:payload_end], function_name
        unclosed_wrapper = None


def _find_tool_wrapper_end(text: str, payload_start: int) -> tuple[int, int] | None:
    cursor = payload_start
    first = NONSPACE_RE.search(text, payload_start)
    if first is not None and first.group() in '{["':
        try:
            _, payload_end = JSON_BOUNDARY_DECODER.raw_decode(text, first.start())
        except ValueError:
            pass
        else:
            closing = TOOL_CLOSE_RE.match(text, payload_end)
            if closing is not None:
                return payload_end, closing.end()
            cursor = payload_end

    scanner = ToolMarkupScanner(document_start=cursor == payload_start)
    while (boundary := scanner.search(text, TOOL_BOUNDARY_RE, cursor)) is not None:
        marker = boundary.group()
        if marker == "</tool_call>":
            return boundary.start(), boundary.end()
        if marker == "<tool_call>":
            break
        parameter_end = text.find("</parameter>", boundary.end())
        if parameter_end < 0:
            break
        cursor = parameter_end + len("</parameter>")
    return None


def _parse_with_fallbacks(
    payload: str,
    schemas: dict[str, dict[str, Any]],
    parsers,
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    if payload.lstrip().startswith(("{", "[", '"')):
        try:
            value = _JSON_CALL_DECODER.decode(payload)
        except ValueError:
            pass
        else:
            return _tool_calls_from_json(value, wrapped=True), [(0, len(payload))]
    for parser in parsers:
        parsed, spans = parser(payload, schemas)
        if parsed:
            return parsed, spans
    return [], []


def _parse_json_payload(
    payload: str,
    _schemas: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    try:
        value = _JSON_CALL_DECODER.decode(payload)
    except ValueError:
        return [], []

    return _tool_calls_from_json(value, wrapped=True), [(0, len(payload))]


def _tool_calls_from_json(value: Any, *, wrapped: bool) -> list[dict[str, Any]]:
    values = value if isinstance(value, list) else [value]
    fields = []
    for item in values:
        if not isinstance(item, dict):
            return []
        call_fields = _tool_call_fields_from_mapping(item, wrapped=wrapped)
        if call_fields is None:
            return []
        fields.append(call_fields)
    # Recognize the entire document before validating calls and arguments.
    # A mixed array is ordinary JSON even if an earlier element resembles a call.
    if any(isinstance(item, _DuplicateJsonKeys) or isinstance(item.get("function"), _DuplicateJsonKeys)
           for item in values):
        raise InvalidJsonToolCall("Duplicate JSON object key in function call")
    return [_build_openai_tool_call(name, arguments) for name, arguments in fields]


def _parse_qwen3_coder_payload(
    payload: str,
    schemas: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    calls: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    for start, end, body, name in _tool_blocks(payload, 0, wrappers=False):
        if call := _parse_qwen3_coder_function(name, body, schemas):
            calls.append(call)
            spans.append((start, end))
    return calls, spans


def _parse_qwen3_coder_function(name: str, payload: str, schemas: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    name = name.strip()
    if not name:
        return None
    parameters = {}
    schema = schemas.get(name, {})
    for parameter_name, value in _qwen_parameters(payload):
        if parameter_name in parameters:
            raise HTTPException(502, "Model output contained duplicate Qwen function parameters")
        parameters[parameter_name] = _convert_parameter_value(value, schema.get(parameter_name))
    return _build_openai_tool_call(name, parameters)


def _find_qwen_function_end(text: str, payload_start: int) -> tuple[int | None, int]:
    """Return an explicit function close and the next possible frame position."""
    cursor = payload_start
    while (boundary := FUNCTION_BOUNDARY_RE.search(text, cursor)) is not None:
        marker = boundary.group()
        if marker == "</function>":
            return boundary.start(), boundary.end()
        if not marker.startswith("<parameter="):
            return None, boundary.start()
        parameter_end = text.find("</parameter>", boundary.end())
        if parameter_end < 0:
            # EOF may be a caller stop inside argument data. Closing tags in
            # that unfinished value are not function framing.
            break
        cursor = parameter_end + len("</parameter>")
    return None, len(text)


def _crosses_call_boundary(value: str) -> bool:
    """A later opener after an unmatched parent close can belong to the next call."""
    if "</function>" not in value and "</tool_call>" not in value:
        return False
    depths = {"function": 0, "tool_call": 0}
    closed_parent = False
    for tag in PARENT_TAG_RE.finditer(value):
        closing, name = tag.groups()
        if closing:
            if depths[name] == 0:
                closed_parent = True
            else:
                depths[name] -= 1
        elif closed_parent:
            return True
        else:
            depths[name] += 1
    return False


def _qwen_parameters(text: str):
    cursor = 0
    # Between parameters, only framing whitespace is allowed. Searching for
    # the next opener would silently discard the unmatched part of the body.
    while (start := NONSPACE_RE.search(text, cursor)) is not None:
        header = PARAMETER_HEADER_RE.match(text, start.start())
        if header is None or not (name := header.group(1).strip()):
            raise HTTPException(502, "Model output contained invalid Qwen function parameter framing")
        closing = text.find("</parameter>", header.end())
        if closing < 0:
            raise HTTPException(502, "Model output contained invalid Qwen function parameter framing")
        value = text[header.end():closing]
        cursor = closing + len("</parameter>")
        yield name, unwrap_qwen_parameter(value)


def unwrap_qwen_parameter(value: str) -> str:
    """Validate an enclosed argument and remove only its matching framing pair."""
    if _crosses_call_boundary(value):
        raise HTTPException(502, "Model output contained ambiguous Qwen function parameter boundaries")
    if "\n" in value:
        # A standalone opener can be the start of a second parameter
        # whose predecessor omitted its close. With mixed framing even
        # an inline opener has no clear interpretation.
        newline = _parameter_frame_newline(value)
        ambiguous_header = PARAMETER_CONTROL_LINE_RE if newline else PARAMETER_HEADER_RE
        if ambiguous_header.search(value):
            raise HTTPException(502, "Model output contained ambiguous Qwen function parameter boundaries")
        if newline:
            value = value[len(newline):-len(newline)]
    return value


@dataclass(frozen=True)
class _StrictParameterSchema:
    schema: Any
    resolver: Any

    def can_accept_text(self, value: str) -> bool:
        """Retain literal Qwen text whenever the schema could accept it as a string."""
        checked: dict[int, bool] = {}

        def can_be_text(schema):
            if not isinstance(schema, dict):
                return True
            identity = id(schema)
            if identity in checked:
                return checked[identity]
            # Request validation rejects reference cycles without a nested
            # value. Treat any unresolved shapes here as possible strings.
            checked[identity] = True
            kind = schema.get("type")
            allowed = (
                (kind is None or kind == "string" or isinstance(kind, list) and "string" in kind)
                and ("const" not in schema or schema["const"] == value)
                and ("enum" not in schema or value in schema["enum"])
                and len(value) >= schema.get("minLength", 0)
                and ("maxLength" not in schema or len(value) <= schema["maxLength"])
            )
            if allowed and "anyOf" in schema:
                allowed = any(can_be_text(branch) for branch in schema["anyOf"])
            if allowed and (reference := schema.get("$ref")):
                if reference == "#" or isinstance(reference, str) and reference.startswith("#/"):
                    try:
                        target = self.resolver.lookup(reference).contents
                    except Unresolvable:
                        pass
                    else:
                        allowed = can_be_text(target)
            checked[identity] = allowed
            return allowed

        return can_be_text(self.schema)


def _tool_parameter_schemas(
    tools: list[dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    schemas: dict[str, dict[str, Any]] = {}
    for tool in tools or []:
        if tool.get("type") != "function":
            continue
        function = tool.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        parameters = function.get("parameters")
        if not isinstance(name, str) or not isinstance(parameters, dict):
            continue
        properties = parameters.get("properties", parameters)
        if isinstance(properties, dict):
            if function.get("strict") is True:
                resolver = Registry().resolver_with_root(DRAFT202012.create_resource(parameters))
                properties = {key: _StrictParameterSchema(schema, resolver) for key, schema in properties.items()}
            schemas[name] = properties
    return schemas


def _parameter_frame_newline(value: str) -> str:
    """Recognize paired parameter delimiters using the opening newline style.

    A CR before the final LF of an LF frame belongs to the argument. In an
    inline value, a newline without a matching delimiter is also data.
    """
    for newline in ("\r\n", "\n"):
        if value.startswith(newline):
            if len(value) >= 2 * len(newline) and value.endswith(newline):
                return newline
            break
    return ""


def load_exact_json(value: str) -> Any:
    """Decode JSON with exact numbers and reject duplicate keys and constants."""
    def exact_number(text):
        try:
            number = Decimal(text)
        except InvalidOperation as exc:
            raise UnsupportedJsonNumber("JSON number exceeds the supported numeric range") from exc
        if not number.is_finite():
            raise UnsupportedJsonNumber("JSON number exceeds the supported numeric range")
        return number

    def reject_constant(_value):
        raise ValueError("Non-finite JSON constant")

    def exact_integer(text):
        try:
            return int(text)
        except ValueError as exc:
            raise UnsupportedJsonNumber("JSON number exceeds the supported numeric range") from exc

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON object key")
            result[key] = value
        return result

    return json.loads(value, parse_float=exact_number, parse_int=exact_integer, parse_constant=reject_constant,
                      object_pairs_hook=unique)


def _materialize_json_numbers(value: Any) -> Any:
    """Apply exact decoding only after recognizing actual call arguments."""
    if isinstance(value, _JsonNumber):
        return load_exact_json(value.text)
    if isinstance(value, _DuplicateJsonKeys):
        raise InvalidJsonToolCall("Duplicate JSON object key in function arguments")
    if isinstance(value, dict):
        return {key: _materialize_json_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_materialize_json_numbers(item) for item in value]
    return value


def _parameter_types(schema: Any) -> frozenset[str]:
    """Resolve declared JSON Schema unions while retaining legacy type aliases."""
    if not isinstance(schema, dict):
        return frozenset({"string"})
    raw_types = schema.get("type")
    if isinstance(raw_types, str):
        raw_types = [raw_types]
    if isinstance(raw_types, list) and raw_types:
        types = set()
        for raw in raw_types:
            if not isinstance(raw, str):
                continue
            name = raw.strip().lower()
            if name in {"string", "str", "text", "varchar", "char", "enum"}:
                name = "string"
            elif name.startswith(("int", "uint", "long", "short", "unsigned")):
                name = "integer"
            elif name.startswith(("num", "float")):
                name = "number"
            elif name in {"boolean", "bool", "binary"}:
                name = "boolean"
            elif name == "arr" or name.startswith("list"):
                name = "array"
            elif name.startswith("dict"):
                name = "object"
            types.add(name)
        return frozenset(types)
    for keyword in ("anyOf", "oneOf"):
        branches = schema.get(keyword)
        if isinstance(branches, list) and branches:
            return frozenset().union(*(_parameter_types(branch) for branch in branches))
    return frozenset({"string"})


def _convert_parameter_value(value: str, schema: Any) -> Any:
    # Textual function syntax carries no type discriminator. If strings are
    # allowed, preserving their exact representation is the lossless choice.
    allowed = None
    if isinstance(schema, _StrictParameterSchema):
        can_accept_text = schema.can_accept_text(value)
    else:
        allowed = _parameter_types(schema)
        can_accept_text = "string" in allowed
    if can_accept_text:
        return value
    try:
        decoded = load_exact_json(value)
    except (ValueError, TypeError):
        return value
    if allowed is None:
        # The complete arguments are also checked against the strict schema.
        # Never strip JSON quotes from a generated literal string parameter.
        return value if isinstance(decoded, str) else decoded
    actual = ("null" if decoded is None else "boolean" if type(decoded) is bool else
              "integer" if type(decoded) is int else "number" if isinstance(decoded, Decimal) else
              "object" if isinstance(decoded, dict) else "array" if isinstance(decoded, list) else "string")
    if actual in allowed or actual == "integer" and "number" in allowed:
        return decoded
    # This is best-effort function generation, not strict schema enforcement.
    # Unconvertible values remain visible to the caller instead of being
    # silently changed to false/null or an unrelated Python literal.
    return value


def _tool_call_fields_from_mapping(value: dict[str, Any], *, wrapped: bool) -> tuple[str, Any] | None:
    if "type" in value and value["type"] not in ("function", "function_call"):
        return None
    function = value.get("function")
    fields = function if isinstance(function, dict) else value
    if "arguments" not in fields and not FUNCTION_DEFINITION_FIELDS.isdisjoint(fields):
        return None
    name = fields.get("name")
    # Both Chat and Responses declarations may have type "function" and a
    # name alone. A bare value needs arguments or an explicit call type.
    explicit = wrapped or "arguments" in fields or value.get("type") == "function_call"
    if not explicit or not isinstance(name, str) or not name:
        return None
    return name, fields.get("arguments", {})


def parse_wrapped_json_call(value: str) -> dict[str, Any] | None:
    """Parse one tagged call at the stream parser's completed object boundary."""
    calls = _tool_calls_from_json(_JSON_CALL_DECODER.decode(value), wrapped=True)
    return calls[0] if len(calls) == 1 else None


def encode_exact_value(value: Any) -> str:
    return rapidjson.dumps(value, ensure_ascii=False, number_mode=rapidjson.NM_DECIMAL, allow_nan=False)


def _build_openai_tool_call(name: str, arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, str):
        arguments_string = arguments
    else:
        arguments_string = encode_exact_value(_materialize_json_numbers(arguments))
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments_string,
        },
    }


def _remove_spans(text: str, spans: list[tuple[int, int]]) -> str:
    parts: list[str] = []
    cursor = 0
    for start, end in sorted(spans):
        parts.append(text[cursor:start])
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)
