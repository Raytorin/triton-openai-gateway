# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
import json
from typing import Any

from fastapi import HTTPException

from .cpu_work import checkpoint
from .context_errors import ContextLengthExceeded
from .exact_template import ExactTemplateRenderer, contains_decimal
from .multimodal import normalize_message_content
from .openai_contract import structured_outputs_parameter
from .qwen import chat_template_accepts_keyword
from .schemas import ChatCompletionRequest, ChatMessage
from .settings import TRITON_DEFAULT_STOP_SEQUENCE
from .tool_parsers import normalize_tool_calls_for_template


def build_conversation(
    messages: list[ChatMessage], *, preserve_reasoning: bool = False,
) -> list[dict[str, Any]]:
    conversation: list[dict[str, Any]] = []
    for message in messages:
        assistant = message.role == "assistant"
        raw_content = message.content
        if isinstance(raw_content, list):
            parts = []
            for part in raw_content:
                if isinstance(part, dict) and part.get("type") == "refusal":
                    if not assistant or not isinstance(part.get("refusal"), str):
                        raise HTTPException(400, "Only assistant messages support string refusal content")
                    part = {"type": "text", "text": part["refusal"]}
                parts.append(part)
            raw_content = parts
        content = normalize_message_content(raw_content)
        if message.refusal is not None:
            if not assistant:
                raise HTTPException(400, "Only assistant messages support refusal")
            # Replay the public refusal through the ordinary template content.
            if isinstance(content, list):
                content.append({"type": "text", "text": message.refusal})
            else:
                content = f"{content}\n{message.refusal}" if content else message.refusal
        message_dict: dict[str, Any] = {
            # OpenAI's developer instruction has the model-side system role.
            # Normalize once so template behavior does not depend on model names.
            "role": "system" if message.role == "developer" else message.role,
            "content": content,
        }
        if "phase" in message.model_fields_set:
            message_dict["phase"] = message.phase
        message_extra = getattr(message, "model_extra", None) or {}
        if preserve_reasoning and assistant:
            reasoning = message_extra.get("reasoning_content", message_extra.get("reasoning"))
            if isinstance(reasoning, str):
                message_dict["reasoning_content"] = reasoning
        for key in ("tool_calls", "tool_call_id", "name"):
            if key in message_extra:
                value = message_extra[key]
                message_dict[key] = (
                    normalize_tool_calls_for_template(value)
                    if key == "tool_calls"
                    else value
                )
        conversation.append(message_dict)
    _order_complete_tool_results(conversation)
    return conversation


def _order_complete_tool_results(conversation: list[dict[str, Any]]) -> None:
    """Keep tool results in call order for templates that omit call IDs.

    Only reorder an adjacent batch with a one-to-one ID match. Partial and
    older histories without enough information keep their original order.
    """
    for index, message in enumerate(conversation):
        calls = message.get("tool_calls")
        if message["role"] != "assistant" or not isinstance(calls, list) or len(calls) < 2:
            continue

        start = index + 1
        end = start + len(calls)
        if end > len(conversation) or (end < len(conversation) and conversation[end]["role"] == "tool"):
            continue
        results = conversation[start:end]
        if any(result["role"] != "tool" for result in results):
            continue

        call_ids = [call.get("id") for call in calls if isinstance(call, dict)]
        if any(not isinstance(call_id, str) or not call_id for call_id in call_ids):
            continue
        expected_ids = set(call_ids)
        if len(expected_ids) != len(calls):
            continue

        results_by_id = {result["tool_call_id"]: result for result in results
                         if isinstance(result.get("tool_call_id"), str)}
        if results_by_id.keys() == expected_ids:
            conversation[start:end] = [results_by_id[call_id] for call_id in call_ids]


def _is_tool_choice_none(tool_choice: Any) -> bool:
    return isinstance(tool_choice, str) and tool_choice == "none"


def selected_tools(
    tools: list[dict[str, Any]] | None,
    tool_choice: Any,
) -> list[dict[str, Any]] | None:
    if not tools or _is_tool_choice_none(tool_choice):
        return None

    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        function_name = (tool_choice.get("function") or {}).get("name")
        if not function_name:
            raise HTTPException(status_code=400, detail="tool_choice.function.name is required")

        selected = [
            tool
            for tool in tools
            if (tool.get("function") or {}).get("name") == function_name
        ]
        if not selected:
            raise HTTPException(
                status_code=400,
                detail=f"tool_choice function '{function_name}' is not present in tools",
            )
        return selected

    return tools


def tool_choice_instruction(
    tool_choice: Any,
    *,
    has_tool_result: bool = False,
) -> str | None:
    base_instruction = (
        "When tools are provided and a user request can be satisfied by one of them, "
        "call the relevant tool instead of answering directly. "
        "Do not explain your reasoning. Do not describe the tool. "
        "If no provided tool is appropriate, answer normally without a tool call. "
        "When calling a tool, return only the tool call in the required tool-call format."
    )

    if tool_choice is None or (isinstance(tool_choice, str) and tool_choice == "auto"):
        if has_tool_result:
            return (
                "Tool results are present in the conversation. Use those results to answer "
                "the user directly and do not return an empty response. Call another tool "
                "only when the provided results are insufficient."
            )
        return base_instruction

    if isinstance(tool_choice, str) and tool_choice == "required":
        return (
            "You must call one of the provided tools. Do not answer directly. "
            "Do not explain your reasoning. Return only the tool call in the "
            "required tool-call format."
        )

    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        function_name = (tool_choice.get("function") or {}).get("name")
        if function_name:
            return (
                f"You must call the function named `{function_name}`. "
                "Do not answer directly. Do not explain your reasoning. "
                "Return only the tool call in the required tool-call format."
            )

    return None


def has_tool_result(conversation: list[dict[str, Any]]) -> bool:
    return any(message.get("role") in {"tool", "function"} for message in conversation)


def has_tool_history(messages: list[ChatMessage]) -> bool:
    return any(message.role in {"tool", "function"}
               or (message.role == "assistant" and (message.model_extra or {}).get("tool_calls"))
               for message in messages)


def add_system_instruction(
    conversation: list[dict[str, Any]],
    instruction: str | None,
) -> list[dict[str, Any]]:
    if not instruction:
        return conversation

    updated = [dict(message) for message in conversation]
    if updated and updated[0].get("role") == "system":
        content = updated[0].get("content", "")
        if isinstance(content, list):
            updated[0]["content"] = [
                *content,
                {"type": "text", "text": f"\n\n{instruction}"},
            ]
        else:
            updated[0]["content"] = f"{content}\n\n{instruction}".strip()
        return updated

    return [{"role": "system", "content": instruction}, *updated]


def _tool_prompt_fallback_conversation(
    conversation: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    tools_json = "\n".join(json.dumps(tool, ensure_ascii=False) for tool in tools)
    instruction = (
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        f"<tools>\n{tools_json}\n</tools>\n\n"
        "For each function call, return a JSON object with function name and arguments "
        "within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        "</tool_call>"
    )
    return add_system_instruction(conversation, instruction)


class RequestTokenizer:
    """Carry validated template options without changing a cached tokenizer.

    Context fitting and media token counting already share this tokenizer
    interface. A request-local facade keeps every render on the same options.
    """

    def __init__(self, tokenizer, template_kwargs, *, strict: bool = False,
                 chat_template: str | None = None, tools=None):
        self._tokenizer = tokenizer
        self._template_kwargs = dict(template_kwargs)
        self._strict = strict
        method = tokenizer.apply_chat_template
        self._chat_template = chat_template if chat_template_accepts_keyword(method, "chat_template") else None
        self._tools = deepcopy(tools) if tools and chat_template_accepts_keyword(method, "tools") else None
        self._exact_renderer = None

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)

    def apply_chat_template(self, conversation, *, _native_tools: bool = True, **kwargs):
        options = dict(kwargs)
        options.update({key: value for key, value in self._template_kwargs.items()
                        if self._strict or key != "enable_thinking"})
        # Reinject controls and bind template selection on EVERY attempt. A
        # TypeError may concern only tools=; render_chat_prompt can translate
        # those tools to a system instruction while keeping all controls strict.
        if self._chat_template is not None:
            options["chat_template"] = self._chat_template
        if self._tools and _native_tools:
            options["tools"] = self._tools
        if contains_decimal(conversation) or contains_decimal(options):
            if self._exact_renderer is None:
                self._exact_renderer = ExactTemplateRenderer()
            return self._exact_renderer.render(self._tokenizer, conversation, options)
        return self._tokenizer.apply_chat_template(conversation, **options)


def render_chat_prompt(
    tokenizer,
    conversation: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    enable_thinking: bool = False,
    add_generation_prompt: bool = True,
) -> str:
    checkpoint()
    attempts: list[dict[str, Any]] = [
        {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
            "enable_thinking": enable_thinking,
            **({"tools": tools} if tools else {}),
        },
        {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
            **({"tools": tools} if tools else {}),
        },
    ]

    for kwargs in attempts:
        try:
            return tokenizer.apply_chat_template(conversation, **kwargs)
        except TypeError:
            continue
        except Exception as exc:
            raise _chat_template_error(exc) from exc

    try:
        if not tools:
            return tokenizer.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )

        # Some tokenizers do not expose a tools= argument even when the model can
        # follow the standard Qwen tool-call XML convention.
        return tokenizer.apply_chat_template(
            _tool_prompt_fallback_conversation(conversation, tools),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            # Tools are now in the system instruction. Keep the validated
            # template and controls without reinjecting the rejected keyword.
            **({"_native_tools": False} if isinstance(tokenizer, RequestTokenizer) else {}),
        )
    except Exception as exc:
        raise _chat_template_error(exc) from exc


def _chat_template_error(exc: Exception) -> HTTPException:
    detail = str(exc).strip() or type(exc).__name__
    return HTTPException(
        status_code=400,
        detail=f"Messages are incompatible with the model chat template: {detail}",
    )


def fit_conversation_to_context(
    tokenizer,
    conversation: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    max_model_len: int,
    max_completion_tokens: int,
    reserved_media_tokens: int = 0,
    safety_margin_tokens: int = 64,
    enable_thinking: bool = False,
    initial_prompt: tuple[str, int] | None = None,
    *,
    minimum_output_tokens: int | None = None,
) -> tuple[list[dict[str, Any]], str, int, int]:
    fitted = [dict(message) for message in conversation]
    if initial_prompt is None:
        initial_prompt = render_and_count_prompt(tokenizer, fitted, tools, enable_thinking=enable_thinking)
    prompt_limit = context_prompt_limit(
        max_model_len,
        max_completion_tokens,
        reserved_media_tokens,
        safety_margin_tokens,
        prompt_tokens=initial_prompt[1],
    )

    relaxed_limit = (prompt_limit + max(max_completion_tokens, 1) - minimum_output_tokens
                     if minimum_output_tokens is not None else prompt_limit)
    shorter = None
    dropped_messages = 0
    while True:
        checkpoint()
        if initial_prompt is not None:
            prompt, prompt_tokens = initial_prompt
            initial_prompt = None
        else:
            prompt, prompt_tokens = render_and_count_prompt(
                tokenizer, fitted, tools, enable_thinking=enable_thinking,
            )
        if prompt_tokens <= prompt_limit:
            return fitted, prompt, prompt_tokens, dropped_messages

        if shorter is None and prompt_tokens <= relaxed_limit:
            # Keep the most history possible if no candidate leaves the full reserve.
            shorter = (fitted, prompt, prompt_tokens, dropped_messages)

        removable = oldest_removable_turn(fitted)
        if not removable:
            if shorter is not None:
                return shorter
            raise ContextLengthExceeded(max_model_len, prompt_tokens,
                minimum_output_tokens if minimum_output_tokens is not None else max_completion_tokens,
                reserved_media_tokens=reserved_media_tokens, safety_margin_tokens=safety_margin_tokens)
        removable_set = set(removable)
        fitted = [
            message for index, message in enumerate(fitted) if index not in removable_set
        ]
        dropped_messages += len(removable)


def render_and_count_prompt(tokenizer, conversation, tools=None, *, enable_thinking=False):
    prompt = render_chat_prompt(tokenizer, conversation, tools, enable_thinking=enable_thinking)
    return prompt, prompt_token_count(tokenizer, prompt)


def context_prompt_limit(
    max_model_len: int,
    max_completion_tokens: int,
    reserved_media_tokens: int = 0,
    safety_margin_tokens: int = 64,
    *,
    prompt_tokens: int | None = None,
) -> int:
    prompt_limit = (
        int(max_model_len)
        - max(int(max_completion_tokens), 1)
        - max(int(reserved_media_tokens), 0)
        - max(int(safety_margin_tokens), 0)
    )
    if prompt_limit <= 0:
        raise ContextLengthExceeded(max_model_len, prompt_tokens, max(max_completion_tokens, 1),
            reserved_media_tokens=max(reserved_media_tokens, 0),
            safety_margin_tokens=max(safety_margin_tokens, 0))
    return prompt_limit


def prompt_token_count(tokenizer, prompt: str) -> int:
    checkpoint()
    try:
        return len(tokenizer.encode(prompt, add_special_tokens=False))
    except TypeError:
        return len(tokenizer.encode(prompt))


def oldest_removable_turn(conversation: list[dict[str, Any]]) -> list[int]:
    latest_user_index = next(
        (
            index
            for index in range(len(conversation) - 1, -1, -1)
            if conversation[index].get("role") == "user"
        ),
        None,
    )
    if latest_user_index is None:
        return []

    candidates = [
        index
        for index in range(latest_user_index)
        if conversation[index].get("role") != "system"
    ]
    if not candidates:
        return []

    start = candidates[0]
    end = latest_user_index
    for index in range(start + 1, latest_user_index):
        if conversation[index].get("role") == "user":
            end = index
            break
    return [
        index
        for index in range(start, end)
        if conversation[index].get("role") != "system"
    ]


def build_sampling_parameters(
    request: ChatCompletionRequest, *, output_token_limit: int | None = None,
) -> dict[str, Any]:
    from .token_budget import requested_output_limit
    requested = requested_output_limit(request)
    max_tokens = output_token_limit if output_token_limit is not None else (
        requested if requested is not None else 4096
    )
    sampling: dict[str, Any] = {
        "max_tokens": int(max_tokens),
        "temperature": float(request.temperature if request.temperature is not None else 0.2),
    }

    if request.thinking_token_budget is not None:
        if request.thinking_token_budget >= max_tokens:
            raise HTTPException(400, "thinking_token_budget must be less than the effective output token limit to leave room for the final answer")
        sampling["thinking_token_budget"] = request.thinking_token_budget
        # The gateway must see the forced closing marker to enter final content.
        sampling["skip_special_tokens"] = False

    if request.top_p is not None:
        sampling["top_p"] = float(request.top_p)

    if request.top_k is not None:
        sampling["top_k"] = request.top_k

    if request.presence_penalty is not None:
        sampling["presence_penalty"] = float(request.presence_penalty)

    if request.frequency_penalty is not None:
        sampling["frequency_penalty"] = float(request.frequency_penalty)

    stop = normalize_triton_stop_sequence(request.stop)
    if stop:
        sampling["stop"] = stop

    if request.repetition_penalty is not None:
        sampling["repetition_penalty"] = float(request.repetition_penalty)

    if request.seed is not None:
        sampling["seed"] = int(request.seed)

    structured_outputs = structured_outputs_parameter(request.response_format)
    if structured_outputs is not None:
        sampling["structured_outputs"] = structured_outputs

    if request.lora_name is not None:
        sampling["lora_name"] = request.lora_name

    return sampling


def normalize_triton_stop_sequence(stop: str | list[str] | None) -> str | list[str]:
    # Transports without native list support enforce caller stops locally.
    return stop or TRITON_DEFAULT_STOP_SEQUENCE


def build_usage(
    tokenizer,
    prompt: str,
    generated_text: str,
    *,
    reasoning_text: str = "",
) -> dict[str, Any]:
    checkpoint()
    prompt_tokens = len(tokenizer(prompt, add_special_tokens=False).input_ids)
    checkpoint()
    completion_tokens = len(tokenizer(generated_text, add_special_tokens=False).input_ids)
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if reasoning_text:
        checkpoint()
        usage["completion_tokens_details"] = {
            "reasoning_tokens": len(
                tokenizer(reasoning_text, add_special_tokens=False).input_ids
            ),
        }
    from .generation_metadata import apply_engine_usage, metadata_of
    from .generation_telemetry import observe_generation_usage, apply_visual_usage

    usage = apply_engine_usage(usage, metadata_of(generated_text))
    usage = apply_visual_usage(usage)
    observe_generation_usage(usage)
    return usage


def completion_reached_token_limit(
    usage: dict[str, Any],
    sampling_parameters: dict[str, Any],
) -> bool:
    """Best-effort length detection for Triton backends returning only text."""
    try:
        limit = int(sampling_parameters.get("max_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
    except (TypeError, ValueError):
        return False
    return limit > 0 and completion_tokens >= limit
