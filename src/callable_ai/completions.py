import json
from collections.abc import Mapping, Sequence
from typing import Any, List, Literal, Optional, Tuple, TypeVar, cast

from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessageParam,
    ParsedChatCompletion,
)
from openai.types.completion_usage import CompletionUsage
from openai.types.responses import (
    ParsedResponse,
    Response,
    ResponseFunctionToolCall,
    ResponseInputParam,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
    ResponseUsage,
)
from openai.types.responses.parsed_response import (
    ParsedResponseOutputMessage,
    ParsedResponseOutputText,
)
from openai.types.responses.response import IncompleteDetails
from pydantic import BaseModel

# Keeps the parsed response type tied to the Pydantic schema passed in.
PydanticModel = TypeVar("PydanticModel", bound=BaseModel)


def _get(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(key, default)
    return getattr(item, key, default)


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        parts = []
        for part in content:
            text = _get(part, "text")
            if isinstance(text, str):
                parts.append(text)
            else:
                refusal = _get(part, "refusal")
                if isinstance(refusal, str):
                    parts.append(refusal)
        return "".join(parts)
    return ""


def _translate_user_content(content: Any) -> Any:
    if isinstance(content, str) or not isinstance(content, Sequence):
        return content

    translated: List[dict[str, Any]] = []
    for part in content:
        part_type = _get(part, "type")
        if part_type in ("input_text", "output_text", "text"):
            translated.append({"type": "text", "text": _get(part, "text", "")})
        elif part_type == "input_image":
            image_url: dict[str, Any] = {"url": _get(part, "image_url", "")}
            detail = _get(part, "detail")
            if detail:
                image_url["detail"] = detail
            translated.append({"type": "image_url", "image_url": image_url})
        elif isinstance(part, Mapping):
            translated.append(dict(part))
    return translated


def response_input_to_chat_messages(
    input: ResponseInputParam,
    *,
    instructions: Optional[str] = None,
) -> List[ChatCompletionMessageParam]:
    """Translate Responses API ``input`` + ``instructions`` to Chat Completions ``messages``.

    Merges ``instructions`` and all ``system``/``developer`` items into a single
    leading ``system`` message because Gemini's OpenAI-compatible endpoint
    overwrites earlier system messages with the last one. Preserves provider
    ``extra_content`` (such as Gemini's ``thought_signature``) on tool calls.
    """
    system_parts: List[str] = []
    if instructions:
        system_parts.append(instructions)

    messages: List[dict[str, Any]] = []
    for item in input:
        item_type = _get(item, "type")
        role = _get(item, "role")

        if role in ("system", "developer"):
            text = _extract_text(_get(item, "content"))
            if text:
                system_parts.append(text)
        elif role == "user":
            messages.append(
                {
                    "role": "user",
                    "content": _translate_user_content(_get(item, "content")),
                }
            )
        elif role == "assistant":
            text = _extract_text(_get(item, "content"))
            if text:
                messages.append({"role": "assistant", "content": text})
        elif item_type == "function_call":
            tool_call: dict[str, Any] = {
                "id": _get(item, "call_id", ""),
                "type": "function",
                "function": {
                    "name": _get(item, "name", ""),
                    "arguments": _get(item, "arguments", ""),
                },
            }
            extra_content = _get(item, "extra_content")
            if extra_content is not None:
                tool_call["extra_content"] = extra_content

            # Group parallel tool calls (and any preceding assistant text) into one turn.
            if messages and messages[-1]["role"] == "assistant":
                messages[-1].setdefault("tool_calls", []).append(tool_call)
            else:
                messages.append({"role": "assistant", "tool_calls": [tool_call]})
        elif item_type == "function_call_output":
            output = _get(item, "output", "")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": _get(item, "call_id", ""),
                    "content": output
                    if isinstance(output, str)
                    else json.dumps(output),
                }
            )

    if system_parts:
        messages.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})

    return cast(List[ChatCompletionMessageParam], messages)


def _completion_usage_to_response_usage(
    usage: Optional[CompletionUsage],
) -> Optional[ResponseUsage]:
    if usage is None:
        return None

    prompt_details = usage.prompt_tokens_details
    cached_tokens = getattr(prompt_details, "cached_tokens", None) or 0
    cache_write_tokens = getattr(prompt_details, "cache_write_tokens", None) or 0

    completion_details = usage.completion_tokens_details
    reported_reasoning = getattr(completion_details, "reasoning_tokens", None)
    if reported_reasoning is not None:
        reasoning_tokens = reported_reasoning
        output_tokens = usage.completion_tokens
    else:
        # Gemini's OpenAI-compatible API excludes thinking tokens from completion_tokens
        # while still counting them in total_tokens.
        reasoning_tokens = max(
            0, usage.total_tokens - usage.prompt_tokens - usage.completion_tokens
        )
        output_tokens = usage.completion_tokens + reasoning_tokens

    data: dict[str, Any] = {
        "input_tokens": usage.prompt_tokens,
        "input_tokens_details": {
            "cached_tokens": cached_tokens,
            "cache_write_tokens": cache_write_tokens,
        },
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
        "total_tokens": usage.total_tokens,
    }
    server_tool_use = getattr(usage, "server_tool_use_details", None)
    if server_tool_use is not None:
        data["server_tool_use_details"] = server_tool_use
    return ResponseUsage.model_validate(data)


def _completion_status(
    completion: ChatCompletion,
) -> Tuple[Literal["completed", "incomplete"], Optional[IncompleteDetails]]:
    finish_reason = completion.choices[0].finish_reason if completion.choices else None
    if finish_reason == "length":
        return "incomplete", IncompleteDetails(reason="max_output_tokens")
    if finish_reason == "content_filter":
        return "incomplete", IncompleteDetails(reason="content_filter")
    return "completed", None


def _completion_tool_calls_to_response_items(
    tool_calls: Optional[Sequence[Any]],
) -> List[ResponseFunctionToolCall]:
    items: List[ResponseFunctionToolCall] = []
    for tool_call in tool_calls or []:
        function = _get(tool_call, "function")
        if function is None:
            continue
        data: dict[str, Any] = {
            "type": "function_call",
            "call_id": _get(tool_call, "id", ""),
            "name": _get(function, "name", ""),
            "arguments": _get(function, "arguments", ""),
            "status": "completed",
        }
        extra_content = _get(tool_call, "extra_content")
        if extra_content is not None:
            data["extra_content"] = extra_content
        items.append(ResponseFunctionToolCall.model_validate(data))
    return items


def chat_completion_to_response(completion: ChatCompletion) -> Response:
    """Translate a Chat Completions ``ChatCompletion`` into a Responses API ``Response``."""
    status, incomplete_details = _completion_status(completion)
    output: List[Any] = []
    if completion.choices:
        message = completion.choices[0].message
        content: List[Any] = []
        if message.content:
            content.append(
                ResponseOutputText(
                    annotations=[],
                    text=message.content,
                    type="output_text",
                )
            )
        if message.refusal:
            content.append(
                ResponseOutputRefusal(
                    refusal=message.refusal,
                    type="refusal",
                )
            )
        if content:
            output.append(
                ResponseOutputMessage(
                    id=completion.id,
                    content=content,
                    role="assistant",
                    status=status,
                    type="message",
                )
            )
        output.extend(_completion_tool_calls_to_response_items(message.tool_calls))

    return Response.model_construct(
        id=completion.id,
        created_at=float(completion.created),
        incomplete_details=incomplete_details,
        model=completion.model,
        object="response",
        output=output,
        parallel_tool_calls=True,
        status=status,
        tool_choice="auto",
        tools=[],
        usage=_completion_usage_to_response_usage(completion.usage),
    )


def chat_completion_to_parsed_response(
    completion: ParsedChatCompletion[PydanticModel],
    text_format: type[PydanticModel],
) -> ParsedResponse[PydanticModel]:
    """Translate a ``ParsedChatCompletion`` into a Responses API ``ParsedResponse``."""
    status, incomplete_details = _completion_status(completion)
    output: List[Any] = []
    if completion.choices:
        message = completion.choices[0].message
        content: List[Any] = []
        if message.content:
            content.append(
                ParsedResponseOutputText[PydanticModel](
                    annotations=[],
                    text=message.content,
                    type="output_text",
                    parsed=message.parsed,
                )
            )
        if message.refusal:
            content.append(
                ResponseOutputRefusal(
                    refusal=message.refusal,
                    type="refusal",
                )
            )
        if content:
            output.append(
                ParsedResponseOutputMessage[PydanticModel](
                    id=completion.id,
                    content=content,
                    role="assistant",
                    status=status,
                    type="message",
                )
            )
        output.extend(_completion_tool_calls_to_response_items(message.tool_calls))

    return ParsedResponse[PydanticModel].model_construct(
        id=completion.id,
        created_at=float(completion.created),
        incomplete_details=incomplete_details,
        model=completion.model,
        object="response",
        output=output,
        parallel_tool_calls=True,
        status=status,
        tool_choice="auto",
        tools=[],
        usage=_completion_usage_to_response_usage(completion.usage),
    )
