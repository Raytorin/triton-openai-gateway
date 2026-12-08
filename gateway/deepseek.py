# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1's chat template compatibility and optional output-only parser.

The recipe is imported only when a DeepSeek response is generated. It never
owns tokenization, request conversion, sampling, transport, or usage.
"""
from __future__ import annotations

from collections.abc import Collection
from contextlib import aclosing
from functools import lru_cache
import json
from pathlib import Path
import re
import time
import uuid
import weakref

from anyio.lowlevel import checkpoint
from fastapi import HTTPException
import rapidjson

from .caller_stop import CallerStopFilter, resolve_caller_stop_finish
from .cpu_work import run_cpu
from .generation_types import GenerationEvent, GenerationStream
from .generation_metadata import (
    GenerationMetadataError, GenerationOutput, log_completion, metadata_of,
)
from .prompt import RequestTokenizer, build_usage, completion_reached_token_limit
from .qwen import (
    TemplateCapabilities, _generation_suffix, _metadata_locations,
    _read_json, _resolved_template, _template_environment, _thinking_prefix,
)
from .tool_parsers import UnsupportedJsonNumber, load_exact_json

EOS = '<｜end▁of▁sentence｜>'
_CALLS = re.compile(r'<｜DSML｜\s*(calls|tool_calls)>')
_END_CALLS = re.compile(r'</｜DSML｜\s*(calls|tool_calls)>')
_INVOKE = re.compile(r'<｜DSML｜\s*invoke name="([^"<>]+)">')
_END_INVOKE = re.compile(r'</｜DSML｜\s*invoke>')
_PARAMETER = re.compile(r'<｜DSML｜\s*parameter name="([^"<>]+)" string="(true|false)">')
_END_PARAMETER = re.compile(r'</｜DSML｜\s*parameter>')
_MARKERS = ('<｜DSML｜', '</｜DSML｜', EOS, '<think>', '</think>', '<｜', '</｜')
_JSON_STRING_SPECIAL = re.compile(r'["\\]')
_JSON_OUTSIDE_SPECIAL = re.compile(r'["<]')


def _is_deepseek_metadata(config: dict) -> bool:
    architectures = config.get('architectures')
    return (config.get('model_type') in ('deepseek_v41', 'deepseek_v41_text')
            or (isinstance(architectures, list) and 'DeepseekV41ForCausalLM' in architectures))


def is_deepseek_profile(model_path: Path, tokenizer=None, *, backend: str | None = None) -> bool:
    if backend == 'vllm_deepseek':
        return True
    for location in _metadata_locations(model_path, tokenizer):
        if _is_deepseek_metadata(_read_json(location / 'config.json')):
            return True
        model = _read_json(location / 'model.json').get('model')
        if isinstance(model, str) and model:
            checkpoint = Path(model)
            if checkpoint.is_dir() and _is_deepseek_metadata(_read_json(checkpoint / 'config.json')):
                return True
    return False


def template_capabilities(model_path, tokenizer, *, tools=None, has_tool_history=False,
                          effort_targets=()) -> TemplateCapabilities:
    source = _resolved_template(model_path, tokenizer, tools=tools)
    if not source:
        raise HTTPException(500, 'DeepSeek V4.1 chat template is missing')
    targets = tuple(sorted(set(effort_targets)))
    with_tools = bool(tools)
    check_dsml = with_tools or has_tool_history
    try:
        tokenizer_ref = weakref.ref(tokenizer)
        hash(tokenizer_ref)
    except TypeError:
        return _probe_deepseek_template(source, tokenizer, with_tools, check_dsml, targets)
    return _cached_template_probe(id(tokenizer), tokenizer_ref, source, with_tools, check_dsml, targets)


@lru_cache(maxsize=64)
def _cached_template_probe(_tokenizer_id, tokenizer_ref, source, with_tools, check_dsml, effort_targets):
    # Do not retain evicted model tokenizers or key by client tool definitions.
    return _probe_deepseek_template(source, tokenizer_ref(), with_tools, check_dsml, effort_targets)


def _probe_deepseek_template(source, tokenizer, with_tools, check_dsml, effort_targets) -> TemplateCapabilities:
    arguments = {'count': 7, 'label': 'tool probe'}
    tool = {'name': 'gateway_probe', 'description': 'Check tool history.',
            'parameters': {'type': 'object', 'properties': {
                'count': {'type': 'integer'}, 'label': {'type': 'string'}}}}
    tools = [{'type': 'function', 'function': tool}] if with_tools else None
    native_renderer = callable(getattr(tokenizer, 'apply_chat_template', None))
    if not native_renderer:
        template = _template_environment().from_string(source)

    def render(messages, *, add_generation_prompt=True, **controls):
        if native_renderer:
            wrapped = RequestTokenizer(tokenizer, controls, strict=True, chat_template=source, tools=tools)
            return wrapped.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=add_generation_prompt)
        return template.render(messages=messages, tools=tools,
                               add_generation_prompt=add_generation_prompt, **controls)

    def thinking_state(messages, rendered, **controls):
        try:
            base = render(messages, add_generation_prompt=False, **controls)
            suffix = _generation_suffix(rendered, base)
        except Exception:
            return None
        state = _thinking_prefix(suffix)
        if not suffix or (state and suffix.rfind('<think>') < suffix.rfind('<thinking>')):
            return None
        return state

    user = {'role': 'user', 'content': 'Check the compatibility probe.'}
    call = {'id': 'call_probe', 'type': 'function',
            'function': {'name': tool['name'], 'arguments': arguments}}
    result = 'gateway_probe_result'
    history = [
        user,
        {'role': 'assistant', 'content': '', 'tool_calls': [call]},
        {'role': 'tool', 'tool_call_id': call['id'], 'content': result},
    ] if check_dsml else None
    conversations = ([user], history) if history is not None else ([user],)
    for messages in conversations:
        try:
            enabled = render(messages, enable_thinking=True)
            disabled = render(messages, enable_thinking=False)
        except Exception:
            scenario = 'DSML tool history' if messages is history else 'a conversation'
            raise HTTPException(500, f'DeepSeek V4.1 chat template could not render {scenario}') from None
        if (thinking_state(messages, enabled, enable_thinking=True) is not True
                or thinking_state(messages, disabled, enable_thinking=False) is not False):
            raise HTTPException(500, 'DeepSeek V4.1 chat template must support switching prefilled <think> reasoning')
        if messages is history:
            if not all(_preserves_probe_call(prompt, result, tool['name'], arguments)
                       for prompt in (enabled, disabled)):
                raise HTTPException(500, 'DeepSeek V4.1 chat template does not preserve DSML tool calls and results')
        elif with_tools and tool['name'] not in enabled:
            raise HTTPException(500, 'DeepSeek V4.1 chat template does not render tool definitions')

    def probe_effort(messages, effort, **controls):
        try:
            options = {**controls, 'reasoning_effort': effort}
            prompt = render(messages, **options)
            return prompt, thinking_state(messages, prompt, **options)
        except Exception:
            return None, None

    invalid, _ = probe_effort([user], '__gateway_unsupported_effort__', enable_thinking=True)
    efforts = set()
    for effort in dict.fromkeys(('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', *effort_targets)):
        prompt, thinking = probe_effort([user], effort, enable_thinking=True)
        if (thinking is True and prompt != invalid
                and (history is None or probe_effort(history, effort, enable_thinking=True)[1] is True)):
            efforts.add(effort)
    none_disables = 'none' in efforts and all(
        probe_effort(messages, 'none')[1] is False
        and probe_effort(messages, 'none', enable_thinking=False)[1] is False
        for messages in conversations)
    return TemplateCapabilities(template=source, thinking='switch', reads_enable_thinking=True,
                                efforts=frozenset(efforts), has_think_tags=True, thinking_tag='<think>',
                                prefills_thinking=True, none_disables_thinking=none_disables)


def _preserves_probe_call(prompt: str, result: str, name: str, arguments: dict) -> bool:
    before_result, separator, _ = prompt.partition(result)
    if not separator:
        return False
    openings = list(_CALLS.finditer(before_result))
    if not openings:
        return False
    opening = openings[-1]
    closing = _END_CALLS.search(before_result, opening.end())
    if not closing:
        return False
    try:
        replay_calls = _parse_dsml_calls(before_result[opening.start():closing.end()], {name})
        return _json_arguments_key(replay_calls) == _json_arguments_key([(name, arguments)])
    except HTTPException:
        return False


def validate_request(request):
    """Reject unsupported tool policies before loading/tokenizing the request."""
    choice = request.tool_choice
    if isinstance(choice, dict):
        function = choice.get("function")
        if choice.get("type") != "function" or not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
            raise HTTPException(400, "tool_choice requires a named function")
    elif choice is not None and choice not in ("auto", "none", "required"):
        raise HTTPException(400, "Unsupported tool_choice")
    names = set()
    for tool in request.tools or []:
        function = tool.get("function")
        if tool.get("type") != "function" or not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
            raise HTTPException(400, "DeepSeek supports named function tools only")
        if function["name"] in names:
            raise HTTPException(400, "Function names must be unique")
        names.add(function["name"])
    if choice == "required" and not names:
        raise HTTPException(400, "tool_choice=required requires tools")
    if isinstance(choice, dict) and choice["function"]["name"] not in names:
        raise HTTPException(400, "tool_choice function must be present in tools")
    structured = request.response_format is not None and request.response_format.type in {"json_object", "json_schema"}
    if structured and (choice == "required" or isinstance(choice, dict)):
        raise HTTPException(400, "DeepSeek structured output cannot require a tool call")


def _invalid(message):
    raise HTTPException(502, f'Invalid DeepSeek output: {message}')


def _json(text):
    try:
        return load_exact_json(text)
    except (ValueError, TypeError, UnsupportedJsonNumber, RecursionError):
        _invalid('invalid JSON arguments')


def _json_arguments_key(value):
    # Python equality conflates JSON booleans and numbers. Compare the sorted
    # JSON values so types and decimal precision remain part of the contract.
    return rapidjson.dumps(value, sort_keys=True, number_mode=rapidjson.NM_DECIMAL, allow_nan=False)


def _parse_dsml_calls(block: str, tools: Collection[str]) -> list[tuple[str, dict]]:
    if not tools:
        _invalid('tool call is forbidden by tools/tool_choice')
    opening = _CALLS.match(block)
    closing = _END_CALLS.search(block)
    if not opening or not closing or opening.group(1) != closing.group(1):
        _invalid('malformed DSML calls block')
    cursor = opening.end()
    end = closing.start()
    calls = []
    while block[cursor:end].strip():
        cursor += len(block[cursor:end]) - len(block[cursor:end].lstrip())
        invoke = _INVOKE.match(block, cursor)
        if not invoke or invoke.group(1) not in tools:
            _invalid('unknown or undeclared tool')
        name = invoke.group(1)
        cursor = invoke.end()
        arguments = {}
        while True:
            cursor += len(block[cursor:end]) - len(block[cursor:end].lstrip())
            ending = _END_INVOKE.match(block, cursor)
            if ending:
                cursor = ending.end()
                break
            parameter = _PARAMETER.match(block, cursor)
            if not parameter:
                _invalid('malformed DSML parameter or invoke')
            ending = _END_PARAMETER.search(block, parameter.end(), end)
            if not ending:
                _invalid('unterminated DSML parameter')
            key, string = parameter.groups()
            value = block[parameter.end():ending.start()]
            if key in arguments or '｜DSML｜' in value:
                _invalid('duplicate or nested DSML parameter')
            arguments[key] = value if string == 'true' else _json(value)
            if string == 'false' and isinstance(arguments[key], str):
                _invalid('string parameters require string="true"')
            cursor = ending.end()
        calls.append((name, arguments))
    if not calls:
        _invalid('empty DSML calls block')
    return calls


class DeepSeekOutput:
    """One request's parser. Buffer DSML until structurally complete/validated.

    Text and reasoning stream immediately; tool fragments are released after a
    complete DSML block. Truncated tools never become successful partial calls.
    """
    def __init__(self, response_id, model, settings, tools, tool_choice=None):
        try:
            import deepseek_recipe as recipe
        except ImportError as exc:
            raise HTTPException(503, 'DeepSeek output parser is unavailable; use the DeepSeek gateway image') from exc
        self.recipe = recipe
        self.settings = settings
        self.tools = {tool['function']['name']: tool['function'] for tool in tools or []}
        self.required = tool_choice == 'required' or isinstance(tool_choice, dict)
        conversation = recipe.Conversation(thinking_mode=settings.enable_thinking,
            tools=[recipe.ToolDefinition(name, parameters=fn.get('parameters', {})) for name, fn in self.tools.items()],
            reasoning_effort=None)
        request = recipe.ConversationRequest(conversation, recipe.ModelVersion.DeepseekV41Flash)
        generator = recipe.ChatCompletionRequest.chunk_generator(request, response_id, model)
        self.processor = recipe.StreamProcessor(generator, recipe.ParsingOptions(
            parse_tool_calls=bool(self.tools), starts_in_tool_calls=False, parse_json_output=False,
            thinking_initial_stage=recipe.ThinkingInitialStage.ReasoningStart if settings.enable_thinking else None,
            stop_sequences=[EOS]))
        # The canonical prompt owns the only opening tag. Generated output
        # starts inside its prefilled reasoning stage when thinking is on.
        self.in_reasoning = settings.enable_thinking
        self.pending = ''; self.raw = ''; self.content = ''; self.reasoning = ''
        self.calls = {}; self.expected = []; self.after_tools = False; self.stopped = False

    @property
    def finished(self):
        return self.processor.finished

    def _chunks(self, chunks):
        events = []
        for chunk in chunks:
            payload = json.loads(chunk.to_json())
            for choice in payload['choices']:
                # Recipe usage/terminal events never bypass gateway validation.
                if choice.get('finish_reason'):
                    continue
                delta = choice['delta']
                self.content += delta.get('content') or ''
                self.reasoning += delta.get('reasoning_content') or ''
                for call in delta.get('tool_calls') or []:
                    dst = self.calls.setdefault(call['index'], {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                    dst['id'] += call.get('id') or ''
                    for key in ('name', 'arguments'):
                        dst['function'][key] += call.get('function', {}).get(key) or ''
                visible = {k: v for k, v in delta.items() if v is not None}
                reasoning = visible.pop('reasoning_content', None)
                if reasoning and self.settings.expose_reasoning:
                    visible[self.settings.response_field] = reasoning
                if visible:
                    events.append(visible)
        return events

    def start(self):
        return self._chunks(self.processor.push(self.recipe.InferenceChunk.ready()))

    def _push(self, text):
        return self._chunks(self.processor.push(self.recipe.InferenceChunk.text(text))) if text else []

    def _validate_block(self, block):
        self.expected.extend(_parse_dsml_calls(block, self.tools))

    def feed(self, text):
        if self.finished:
            return []
        self.raw += text
        self.pending += text
        events = []
        while self.pending and not self.finished:
            # Hold a possible split service token, including just '<'/'</'.
            index = next((i for i, char in enumerate(self.pending) if char == '<' and
                          any(self.pending[i:].startswith(m) or m.startswith(self.pending[i:]) for m in _MARKERS)), -1)
            if index < 0:
                if self.after_tools and self.pending.strip():
                    _invalid('text after tool calls')
                events.extend(self._push(self.pending)); self.pending = ''
                break
            if index:
                prefix = self.pending[:index]
                if self.after_tools and prefix.strip():
                    _invalid('text after tool calls')
                events.extend(self._push(prefix)); self.pending = self.pending[index:]
            if any(m.startswith(self.pending) and m != self.pending for m in _MARKERS):
                break
            if self.pending.startswith('<｜DSML｜'):
                ending = _END_CALLS.search(self.pending)
                if ending is None:
                    break
                block = self.pending[:ending.end()]
                self._validate_block(block)
                events.extend(self._push(block))
                self.pending = self.pending[ending.end():]; self.after_tools = True
            else:
                marker = next((m for m in _MARKERS if self.pending.startswith(m)), None)
                if marker == '<think>':
                    if not self.settings.enable_thinking:
                        _invalid('thinking emitted while disabled')
                    _invalid('nested reasoning opening' if self.in_reasoning else 'repeated reasoning opening')
                if marker == '</think>':
                    self.in_reasoning = False
                if marker in ('<｜', '</｜'):
                    _invalid('unexpected service token')
                if marker == '</｜DSML｜':
                    _invalid('unexpected DSML closing marker')
                if marker is None:
                    break
                events.extend(self._push(marker)); self.pending = self.pending[len(marker):]
                if marker == EOS:
                    self.stopped = True
        return events

    def finish(self, *, length=False, authoritative=False):
        length = length and (authoritative or not self.stopped)
        events = []
        if self.pending and not self.finished:
            if not length:
                _invalid('incomplete service marker or DSML block')
            # An unfinished EOS prefix in plain output is still generated text.
            if not self.after_tools and EOS.startswith(self.pending):
                events.extend(self._push(self.pending))
            self.pending = ''
        if not self.finished:
            reason = self.recipe.InferenceFinishReason.Length if length else self.recipe.InferenceFinishReason.Stop
            events.extend(self._chunks(self.processor.push(self.recipe.InferenceChunk.finish(reason))))
        events.extend(self._chunks(self.processor.finish()))
        calls = list(self.calls.values())
        if len(calls) != len(self.expected):
            _invalid('parser did not preserve complete tool calls')
        for call, (name, arguments) in zip(calls, self.expected):
            actual = _json(call['function']['arguments'])
            if call['function']['name'] != name or _json_arguments_key(actual) != _json_arguments_key(arguments):
                _invalid('parser changed tool name or typed arguments')
        if self.required and not calls and not length:
            _invalid('required tool call is missing')
        reason = 'length' if length else 'tool_calls' if calls else 'stop'
        return events, reason

    def close(self):
        self.processor.close()


class DeepSeekJsonOutput:
    """JSON content is data, including literal reasoning/tool markers in strings.

    Grammar enforcement belongs to the engine. This adapter preserves JSON wire
    deltas and validates a normally completed JSON document; an engine length
    completion may contain a truncated document. Only EOS outside strings is a
    service marker. In particular, no JSON text is sent through the DSML parser.
    """
    def __init__(self, *, require_object=False, stop=None):
        self.require_object = require_object
        self.raw = self.content = self.reasoning = self.pending = ""
        self.stopped = self.caller_stopped = self.finished = self.in_string = self.escaped = False
        self.caller_stop = CallerStopFilter(stop) if stop else None
        self.position = 0
        self.invalid_at = None

    def start(self):
        return [{"role": "assistant"}]

    def _scan_protocol(self, text):
        """Separate EOS from JSON data, retaining unfinished markers across frames."""
        data = self.pending + text
        self.pending = ""
        index = 0
        while index < len(data):
            if self.in_string and self.escaped:
                self.escaped = False
                index += 1
                continue
            pattern = _JSON_STRING_SPECIAL if self.in_string else _JSON_OUTSIDE_SPECIAL
            match = pattern.search(data, index)
            if match is None:
                index = len(data)
                break
            index = match.start()
            char = match.group()
            if char == '<':
                if data.startswith(EOS, index):
                    return data[:index], True
                if len(data) - index < len(EOS) and EOS.startswith(data[index:]):
                    self.pending = data[index:]
                    break
                if self.invalid_at is None:
                    # An explicit caller stop can consume these characters.
                    self.invalid_at = self.position + index
            if self.in_string:
                if char == "\\":
                    self.escaped = True
                elif char == '"':
                    self.in_string = False
            elif char == '"':
                self.in_string = True
            index += 1
        self.position += index
        return data[:index], False

    def _append(self, delta):
        if self.invalid_at is not None and len(self.content) + len(delta) > self.invalid_at:
            _invalid('unexpected service marker outside structured JSON')
        self.content += delta
        return [{"content": delta}] if delta else []

    def feed(self, text):
        if self.finished:
            return []
        self.raw += text
        delta, eos = self._scan_protocol(text)
        if self.caller_stop is not None:
            delta, self.caller_stopped = self.caller_stop.feed(delta, final=eos)
        self.stopped = eos and not self.caller_stopped
        self.finished = self.stopped or self.caller_stopped
        if self.finished:
            self.pending = ""
        return self._append(delta)

    def finish(self, *, length=False, authoritative=False, interrupted=False):
        length = length and (authoritative or not self.stopped)
        events = []
        if not self.finished:
            tail = self.pending
            if self.caller_stop is not None:
                tail, self.caller_stopped = self.caller_stop.feed(tail, final=True)
            if self.pending and not (length or interrupted or self.caller_stopped):
                _invalid("invalid or incomplete structured JSON")
            self.pending = ""
            events.extend(self._append(tail))
        if self.caller_stopped:
            return events, "stop"
        if not length and not interrupted:
            def reject_constant(_value):
                raise ValueError("non-finite JSON")
            def unique(pairs):
                result = {}
                for key, value in pairs:
                    if key in result:
                        raise ValueError("duplicate JSON key")
                    result[key] = value
                return result
            try:
                # Validate syntax and shape without converting numeric lexemes.
                value = json.loads(self.content, parse_float=str, parse_int=str, parse_constant=reject_constant,
                                   object_pairs_hook=unique)
            except (ValueError, TypeError, RecursionError):
                _invalid("invalid or incomplete structured JSON")
            if self.require_object and not isinstance(value, dict):
                _invalid("json_object output must be an object")
        return events, "length" if length else "stop"

    def close(self):
        pass


async def generate(request, tokenizer, prompt, sampling, settings, tools, *, headers, extensions,
                   media=None, includes_prompt: bool = False):
    from . import triton_client as tc
    response_id = f'chatcmpl-{uuid.uuid4().hex}'; created = int(time.time())

    async def events():
        structured = request.response_format is not None and request.response_format.type in {"json_object", "json_schema"}
        parser = (DeepSeekJsonOutput(require_object=request.response_format.type == "json_object", stop=request.stop)
                  if structured else DeepSeekOutput(response_id, request.model, settings, tools, request.tool_choice))
        def event(delta, **kwargs):
            return GenerationEvent(response_id, created, request.model, delta, **kwargs)

        tool_deltas = []

        def visible_events(deltas):
            for delta in deltas:
                if 'tool_calls' in delta:
                    # A final parser check or a later transport failure can
                    # invalidate the function while text is already visible.
                    tool_deltas.append({'tool_calls': delta['tool_calls']})
                    delta = {key: value for key, value in delta.items() if key != 'tool_calls'}
                if delta:
                    yield event(delta)

        try:
            for delta in parser.start():
                yield event(delta)
            metadata = None
            async with aclosing(tc.stream_triton_text_deltas(request.model, prompt, sampling,
                    **({'media': media} if media is not None else {}),
                    **({'includes_prompt': True} if includes_prompt else {}))) as source:
                async for text in source:
                    if metadata is not None and metadata.finished and text:
                        raise GenerationMetadataError('Triton continued text after terminal metadata')
                    metadata = metadata_of(text) or metadata
                    # EOS may finish the recipe before the engine sends its
                    # final token counts. Drain metadata without parsing tails.
                    if not parser.finished:
                        for visible in visible_events(parser.feed(text)):
                            yield visible
                    if parser.finished and metadata is None:
                        break
                    if parser.finished or metadata is not None and metadata.finished:
                        await checkpoint()
            raw = GenerationOutput(parser.raw, metadata)
            usage = await run_cpu(build_usage, tokenizer, prompt, raw, reasoning_text=parser.reasoning)
            log_completion(request.model, raw, metadata)
            finish_reason = resolve_caller_stop_finish(metadata,
                token_limit_reached=completion_reached_token_limit(usage, sampling) and not parser.stopped,
                caller_stopped=structured and parser.caller_stopped,
                stopped_locally=metadata is None and parser.stopped)
            counted_reasoning = parser.reasoning
            finish_options = {'length': finish_reason == 'length', 'authoritative': metadata is not None}
            if structured:
                stops = [request.stop] if isinstance(request.stop, str) else request.stop or []
                finish_options['interrupted'] = (not parser.stopped and finish_reason == 'stop'
                    and metadata is not None and isinstance(metadata.stop_reason, str)
                    and metadata.stop_reason in stops)
            deltas, reason = parser.finish(**finish_options)
            if parser.reasoning != counted_reasoning:
                usage = await run_cpu(build_usage, tokenizer, prompt, raw, reasoning_text=parser.reasoning)
            for visible in visible_events(deltas):
                yield visible
            for delta in tool_deltas:
                yield event(delta)
            yield event({}, finish_reason=reason, usage=usage)
        finally:
            # Cancellation/upstream failure closes without synthesizing success.
            parser.close()

    if request.stream:
        return GenerationStream(events(), headers)
    message = {'role': 'assistant', 'content': ''}; calls = {}; terminal = None
    async with aclosing(events()) as source:
        async for event in source:
            for key, value in event.delta.items():
                if key == 'tool_calls':
                    for call in value:
                        dst = calls.setdefault(call['index'], {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                        dst['id'] += call.get('id') or ''
                        for field in ('name', 'arguments'):
                            dst['function'][field] += call.get('function', {}).get(field) or ''
                elif key != 'role':
                    message[key] = message.get(key, '') + value
            if event.finish_reason:
                terminal = event
    if calls:
        message['tool_calls'] = list(calls.values())
    return {'id': response_id, 'object': 'chat.completion', 'created': created, 'model': request.model,
        'choices': [{'index': 0, 'message': message, 'finish_reason': terminal.finish_reason}],
        'usage': terminal.usage, '_generation_headers': headers, **extensions}
