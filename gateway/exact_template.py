# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0
"""Isolated Jinja rendering for exact JSON numbers in tool history.

Hugging Face's tojson filter uses stdlib json, which cannot encode Decimal.
Keep its normal path intact and replace only that filter in a local overlay;
never modify a tokenizer or the globally cached Hugging Face environment.
"""
from __future__ import annotations

from collections import OrderedDict
from decimal import Decimal
from functools import lru_cache, wraps
from inspect import unwrap
import json
from math import isfinite
import struct
from threading import RLock
from types import CodeType, FunctionType, MethodType
from typing import Any


_TEMPLATE_CACHE_SIZE = 128
_TEMPLATE_CACHE = OrderedDict()
_TEMPLATE_CACHE_LOCK = RLock()


class _Identity:
    """Keep native objects alive and compare their identity, never custom equality."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return id(self.value)

    def __eq__(self, other):
        return isinstance(other, _Identity) and self.value is other.value


class _UncacheableConfiguration(Exception):
    pass


@lru_cache(maxsize=1)
def _standard_callbacks():
    from jinja2 import Environment, Undefined, StrictUndefined, DebugUndefined, ChainableUndefined
    from jinja2.sandbox import SandboxedEnvironment, ImmutableSandboxedEnvironment

    callbacks = {json.dumps, Undefined, StrictUndefined, DebugUndefined, ChainableUndefined}
    for cls in (Environment, SandboxedEnvironment, ImmutableSandboxedEnvironment):
        environment = cls()
        for name in ("filters", "tests", "globals", "binop_table", "unop_table"):
            callbacks.update(getattr(environment, name, {}).values())
    return frozenset(_Identity(value) for value in callbacks)


def _configuration_key(value, trusted, seen=None):
    """Only known callbacks and ordered built-in values can enter the shared cache.

    Callback behavior may depend on module globals, class state, slots or native
    state. Guessing that state is immutable is unsafe; unknown adapters retain
    fresh overlay compilation instead.
    """
    if type(value) is float:
        return float, struct.pack(">d", value)
    if type(value) in (str, int, bool, bytes, type(None)):
        return type(value), value
    if seen is None:
        seen = set()
    identity = id(value)
    if identity in seen:
        raise _UncacheableConfiguration
    if type(value) in (dict, list, tuple):
        seen.add(identity)
        try:
            if type(value) is dict:
                members = tuple((_configuration_key(key, trusted, seen), _configuration_key(item, trusted, seen))
                                for key, item in value.items())
            else:
                members = tuple(_configuration_key(item, trusted, seen) for item in value)
            return type(value), members
        finally:
            seen.remove(identity)
    if _Identity(value) in trusted:
        return (_Identity(value), _Identity(getattr(value, "__code__", None)),
                _Identity(getattr(value, "jinja_pass_arg", None)),
                _configuration_key(getattr(value, "__defaults__", None), trusted),
                _configuration_key(getattr(value, "__kwdefaults__", None), trusted))
    # Sets are also unsafe keys: equality does not preserve iteration order.
    raise _UncacheableConfiguration


def _native_hf_codes(compiler):
    """Recognize only helpers defined by the genuine HF compiler implementation."""
    function = getattr(compiler, "__wrapped__", compiler)
    if (not isinstance(function, FunctionType)
            or function.__module__ != "transformers.utils.chat_template_utils"):
        return frozenset()
    codes = set()

    def collect(code):
        codes.add(_Identity(code))
        for value in code.co_consts:
            if isinstance(value, CodeType):
                collect(value)

    collect(function.__code__)
    cached = function.__globals__.get("_cached_compile_jinja_template")
    cached = getattr(cached, "__wrapped__", cached)
    if (isinstance(cached, FunctionType)
            and cached.__module__ == "transformers.utils.chat_template_utils"):
        collect(cached.__code__)
    return frozenset(codes)


def _hf_helper(value, codes, namespace):
    function = getattr(value, "__func__", value)
    try:
        function = unwrap(function)
    except ValueError:
        return False
    return (isinstance(function, FunctionType) and _Identity(function.__code__) in codes
            and function.__globals__ is namespace)


def _cache_key(native, source, compiler):
    from jinja2 import Environment
    from jinja2.ext import ExprStmtExtension, LoopControlExtension
    from jinja2.sandbox import SandboxedEnvironment, ImmutableSandboxedEnvironment

    if type(native) not in (Environment, SandboxedEnvironment, ImmutableSandboxedEnvironment):
        return None
    trusted = set(_standard_callbacks())
    hf_codes = _native_hf_codes(compiler)
    compiler_function = getattr(compiler, "__wrapped__", compiler)
    hf_globals = getattr(compiler_function, "__globals__", None)
    for mapping in (native.filters, native.tests, native.globals):
        for value in mapping.values():
            if (isinstance(value, FunctionType) and _Identity(value.__code__) in hf_codes
                    and value.__globals__ is hf_globals and not value.__closure__):
                trusted.add(_Identity(value))
    extensions = []
    for name, extension in native.extensions.items():
        cls = type(extension)
        if cls in (ExprStmtExtension, LoopControlExtension):
            if set(vars(extension)) != {"environment"}:
                return None
        else:
            # HF's assistant tracker is inert for tokenize=False and no mask.
            # A custom extension, or active tracking state, needs a fresh env.
            methods = ("__init__", "parse", "_generation_support", "is_active", "activate_tracker")
            if (not all(_hf_helper(getattr(cls, method, None), hf_codes, hf_globals) for method in methods)
                    or any(value is not None for key, value in vars(extension).items() if key != "environment")):
                return None
            tracker = getattr(native, "activate_tracker", None)
            if (not isinstance(tracker, MethodType) or tracker.__self__ is not extension
                    or not _hf_helper(tracker, hf_codes, hf_globals)):
                return None
            trusted.add(_Identity(tracker))
        extensions.append((name, _Identity(cls)))
    configuration = {name: value for name, value in vars(native).items() if name not in ("cache", "extensions")}
    try:
        return source, _Identity(native), tuple(extensions), _configuration_key(configuration, trusted)
    except _UncacheableConfiguration:
        return None


def _copy_configuration(value):
    """Detach built-in containers, retaining native callable and object identities."""
    from copy import deepcopy

    # deepcopy normally copies callable objects and custom environment values.
    # Those identities are part of the native behavior, so keep them in its memo.
    memo = {}

    def retain(item):
        if type(item) not in (dict, list, tuple):
            memo[id(item)] = item
        elif id(item) not in memo:
            memo[id(item)] = item
            for member in (item.items() if type(item) is dict else item):
                if type(item) is dict:
                    retain(member[0])
                    retain(member[1])
                else:
                    retain(member)
            del memo[id(item)]

    retain(value)
    return deepcopy(value, memo)


def contains_decimal(value: Any) -> bool:
    if isinstance(value, Decimal):
        return True
    if isinstance(value, dict):
        return any(contains_decimal(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(contains_decimal(item) for item in value)
    return False


def exact_json_dumps(value: Any, ensure_ascii=False, indent=None,
                     separators=None, sort_keys=False) -> str:
    """The HF tojson JSON-value contract, with finite Decimal as JSON numbers.

    Decoded tool arguments contain only JSON values. Encoding containers here
    avoids converting Decimal through either a binary float or a quoted string.
    Primitive escaping and ordinary float formatting remain stdlib behavior.
    """
    indentation = indent if isinstance(indent, str) else " " * indent if indent is not None else None
    item_separator, key_separator = separators or ((",", ": ") if indent is not None else (", ", ": "))

    def encode(item, level=0):
        if isinstance(item, Decimal):
            if not item.is_finite():
                raise ValueError("Non-finite exact JSON number in tool history")
            return str(item)
        if isinstance(item, (dict, list, tuple)):
            mapping = isinstance(item, dict)
            left, right = ("{", "}") if mapping else ("[", "]")
            if not item:
                return left + right
            if mapping:
                pairs = sorted(item.items()) if sort_keys else item.items()
                entries = []
                for key, member in pairs:
                    if not isinstance(key, str):
                        raise TypeError("Exact JSON object keys must be strings")
                    entries.append(json.dumps(key, ensure_ascii=ensure_ascii) + key_separator + encode(member, level + 1))
            else:
                entries = [encode(member, level + 1) for member in item]
            if indentation is None:
                return left + item_separator.join(entries) + right
            prefix = "\n" + indentation * (level + 1)
            return left + prefix + (item_separator + prefix).join(entries) + "\n" + indentation * level + right
        return json.dumps(item, ensure_ascii=ensure_ascii, allow_nan=False)

    return encode(value)


def _exact_filter(original):
    @wraps(original)
    def tojson(*args, **kwargs):
        # Preserve the ordinary filter, including any custom escaping, whenever
        # the value does not need Decimal support.
        implicit = int(getattr(original, "jinja_pass_arg", None) is not None)
        value = args[implicit]
        if not contains_decimal(value):
            return original(*args, **kwargs)
        if implicit:
            raise ValueError("This Jinja JSON filter does not support exact tool argument numbers")
        return exact_json_dumps(*args, **kwargs)
    return tojson


def _supports_exact_jinja(tokenizer) -> bool:
    """Require a native HF renderer or an explicit adapter equivalence promise.

    A chat_template or compiled environment alone says nothing about native
    message preprocessing. An inherited opt-in applies only while the declared
    apply_chat_template implementation remains unchanged.
    """
    method = tokenizer.apply_chat_template
    implementation = getattr(method, "__func__", method)
    if getattr(tokenizer, "__dict__", {}).get("supports_exact_jinja_rendering") is True:
        return True
    for owner in type(tokenizer).__mro__:
        if "supports_exact_jinja_rendering" in vars(owner):
            if (vars(owner)["supports_exact_jinja_rendering"] is True
                    and implementation is getattr(owner, "apply_chat_template", None)):
                return True
            break
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    except ImportError:
        return False
    return (getattr(method, "__self__", None) is tokenizer
            and implementation is PreTrainedTokenizerBase.apply_chat_template)


def _native_json_numbers(value: Any) -> Any:
    """Allow a custom renderer to keep its ordinary, lossless JSON inputs."""
    if isinstance(value, Decimal):
        if value.is_finite():
            native = float(value)
            if isfinite(native) and Decimal(json.dumps(native)) == value:
                return native
        raise ValueError("Native tokenizer rendering cannot preserve exact tool argument numbers")
    if isinstance(value, dict):
        return {key: _native_json_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_native_json_numbers(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_native_json_numbers(item) for item in value)
    return value


class ExactTemplateRenderer:
    """Render request contexts with bounded, shared, isolated compiled overlays."""

    def render(self, tokenizer, conversation, options) -> str:
        if options.get("tokenize", True) is not False:
            raise ValueError("Exact tool argument rendering requires tokenize=False")
        native_controls = ("continue_final_message", "return_assistant_tokens_mask")
        for option in native_controls:
            if options.get(option):
                raise ValueError(f"Exact tool argument rendering does not support {option}")
        if not _supports_exact_jinja(tokenizer):
            return tokenizer.apply_chat_template(
                _native_json_numbers(conversation), **_native_json_numbers(options),
            )
        options = {key: value for key, value in options.items()
                   if key not in ("tokenize", *native_controls)}
        source = self._source(tokenizer, options.pop("chat_template", None), options.get("tools"))
        template = self._template(tokenizer, source)
        context = {**getattr(tokenizer, "special_tokens_map", {}), **options}
        # Match the native HF unbatched, tokenize=False render context. These
        # names are explicit apply_chat_template arguments, not arbitrary kwargs.
        context.setdefault("tools", None)
        context.setdefault("documents", None)
        context.setdefault("add_generation_prompt", False)
        context["messages"] = conversation
        return template.render(**context)

    @staticmethod
    def _source(tokenizer, selected, tools):
        resolver = getattr(tokenizer, "get_chat_template", None)
        if callable(resolver):
            source = resolver(selected, tools)
        else:
            source = getattr(tokenizer, "chat_template", None)
            if isinstance(source, dict):
                if selected in source:
                    source = source[selected]
                elif selected is not None:
                    source = selected
                elif tools is not None and "tool_use" in source:
                    source = source["tool_use"]
                else:
                    source = source.get("default")
            elif selected is not None:
                source = selected
        if not isinstance(source, str) or not source:
            raise ValueError("Tokenizer does not expose a Jinja template for exact tool argument rendering")
        return source

    @staticmethod
    def _template(tokenizer, source):
        from jinja2 import Template
        # Some local adapters already expose their compiled Jinja environment.
        compiled = getattr(tokenizer, "template", None)
        compiler = None
        if not isinstance(compiled, Template):
            try:
                from transformers.utils.chat_template_utils import _compile_jinja_template
            except ImportError as exc:
                raise ValueError("Tokenizer runtime does not support exact Jinja tool argument rendering") from exc
            compiled = _compile_jinja_template(source)
            compiler = _compile_jinja_template
        native = compiled.environment
        key = _cache_key(native, source, compiler)
        if key is None:
            return ExactTemplateRenderer._overlay_template(native, source)
        with _TEMPLATE_CACHE_LOCK:
            template = _TEMPLATE_CACHE.get(key)
            if template is None:
                template = ExactTemplateRenderer._overlay_template(native, source, cacheable=True)
                _TEMPLATE_CACHE[key] = template
            _TEMPLATE_CACHE.move_to_end(key)
            while len(_TEMPLATE_CACHE) > _TEMPLATE_CACHE_SIZE:
                _TEMPLATE_CACHE.popitem(last=False)
            return template

    @staticmethod
    def _overlay_template(native, source, *, cacheable=False):
        from jinja2.filters import do_tojson

        environment = native.overlay()
        environment.filters = dict(native.filters)
        # Shared templates hold a private snapshot. Unproven custom callbacks
        # get fresh compilation with native object identities and aliasing.
        if cacheable:
            for name, value in vars(native).items():
                if name != "extensions" and type(value) in (dict, list, tuple):
                    setattr(environment, name, _copy_configuration(value))
        original = environment.filters.get("tojson")
        if original is do_tojson:
            # Jinja's built-in filter retains its HTML escaping and policies;
            # only its JSON serialization function is request-local.
            environment.policies = dict(environment.policies)
            original_dumps = environment.policies.get("json.dumps_function") or json.dumps

            def dumps(value, **kwargs):
                if contains_decimal(value) and original_dumps is json.dumps:
                    # Built-in Jinja delegates to json.dumps, whose ASCII
                    # default differs from the Hugging Face filter's default.
                    kwargs.setdefault("ensure_ascii", True)
                    return exact_json_dumps(value, **kwargs)
                return original_dumps(value, **kwargs)

            environment.policies["json.dumps_function"] = dumps
        elif callable(original):
            environment.filters["tojson"] = _exact_filter(original)
        else:
            raise ValueError("Jinja template has no JSON filter for exact tool argument rendering")
        return environment.from_string(source)
