import base64
import json
import logging
import mimetypes
import uuid
from collections.abc import Mapping, Sequence
from contextlib import aclosing
from typing import Any, AsyncGenerator, List, Literal, Optional, Tuple, TypeVar, cast

from google import genai
from google.genai import types
from openai.types.responses import (
    ParsedResponse,
    Response,
    ResponseFunctionToolCall,
    ResponseFunctionWebSearch,
    ResponseInputParam,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseUsage,
)
from openai.types.responses.parsed_response import (
    ParsedResponseOutputMessage,
    ParsedResponseOutputText,
)
from openai.types.responses.response import IncompleteDetails
from openai.types.responses.response_function_web_search import ActionSearch
from openai.types.responses.response_output_text import AnnotationURLCitation
from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
)
from pydantic import BaseModel

from callable_ai.costing import get_abs_cost, parse_responses_usage
from callable_ai.models import AIModel
from callable_ai.responses import (
    AI_RESPONSE_TIMEOUT_SECONDS,
    EvalEvent,
    Tool,
    _execute_response_tool_calls,
    _get_tools_definition,
)

logger = logging.getLogger(__name__)

PydanticModel = TypeVar("PydanticModel", bound=BaseModel)

_WEB_SEARCH_TOOL_TYPES = {
    "web_search",
    "web_search_preview",
    "openrouter:web_search",
    "google_search",
}

_CONTENT_FILTER_FINISH_REASONS = {
    types.FinishReason.SAFETY,
    types.FinishReason.RECITATION,
    types.FinishReason.BLOCKLIST,
    types.FinishReason.PROHIBITED_CONTENT,
    types.FinishReason.SPII,
}


def get_client(model: AIModel) -> genai.Client:
    return genai.Client(
        api_key=model.api_key,
        http_options=types.HttpOptions(
            timeout=AI_RESPONSE_TIMEOUT_SECONDS * 1000,
            headers=model.extra_headers,
        ),
    )


def _get(item: Any, key: str, default: Any = None) -> Any:
    return (
        item.get(key, default)
        if isinstance(item, Mapping)
        else getattr(item, key, default)
    )


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, Sequence):
        return ""
    return "".join(
        text
        for part in content
        if isinstance((text := _get(part, "text") or _get(part, "refusal")), str)
    )


def _parse_data_uri(uri: str, *, default_mime: str) -> Optional[Tuple[bytes, str]]:
    if uri.startswith("data:") and ";base64," in uri:
        header, encoded = uri.split(";base64,", maxsplit=1)
        mime_type = header[5:].split(";", maxsplit=1)[0].strip() or default_mime
        return base64.b64decode(encoded), mime_type
    return None


def _guess_mime(uri: str, *, default_mime: str) -> str:
    return mimetypes.guess_type(uri.split("?", maxsplit=1)[0])[0] or default_mime


def _parse_media_item(
    item: Any,
) -> Optional[Tuple[Optional[bytes], Optional[str], str, Optional[str]]]:
    """Extract ``(bytes_data, uri, mime_type, display_name)`` from ``input_image``/``input_file``."""
    item_type = _get(item, "type")
    if (
        item_type == "input_image"
        and isinstance(url := _get(item, "image_url"), str)
        and url
    ):
        if parsed := _parse_data_uri(url, default_mime="image/jpeg"):
            return parsed[0], None, parsed[1], None
        return None, url, _guess_mime(url, default_mime="image/jpeg"), None

    if item_type == "input_file":
        filename = _get(item, "filename")
        display_name = filename if isinstance(filename, str) and filename else None
        if isinstance(file_data := _get(item, "file_data"), str) and file_data:
            default_mime = (
                mimetypes.guess_type(display_name)[0] if display_name else None
            ) or "application/octet-stream"
            if parsed := _parse_data_uri(file_data, default_mime=default_mime):
                return parsed[0], None, parsed[1], display_name
            return base64.b64decode(file_data), None, default_mime, display_name
        if isinstance(file_url := _get(item, "file_url"), str) and file_url:
            mime_type = _guess_mime(file_url, default_mime="application/octet-stream")
            return None, file_url, mime_type, display_name

    return None


def _function_output_to_part(
    *,
    id: Optional[str],
    name: str,
    output: Any,
) -> types.Part:
    """Convert a Responses API ``function_call_output`` into a Gemini function response.

    Extracts multimodal items (``input_image``, ``input_file``) into Gemini's
    ``FunctionResponsePart`` list so raw base64 payloads are never serialized as
    text inside ``response``.
    """
    if isinstance(output, str) or not isinstance(output, Sequence):
        return types.Part.from_function_response(
            id=id, name=name, response={"result": output}
        )

    text_parts: List[str] = []
    media_parts: List[types.FunctionResponsePart] = []
    other_items: List[Any] = []
    for entry in output:
        if media := _parse_media_item(entry):
            data, uri, mime_type, display_name = media
            if data is not None:
                media_parts.append(
                    types.FunctionResponsePart.from_bytes(
                        data=data, mime_type=mime_type, display_name=display_name
                    )
                )
            elif uri is not None:
                media_parts.append(
                    types.FunctionResponsePart.from_uri(
                        file_uri=uri, mime_type=mime_type, display_name=display_name
                    )
                )
        elif _get(entry, "type") in (
            "input_text",
            "output_text",
            "text",
        ) and isinstance(text := _get(entry, "text"), str):
            text_parts.append(text)
        else:
            other_items.append(entry)

    if not media_parts:
        result: Any = (
            "\n".join(text_parts) if text_parts and not other_items else output
        )
        return types.Part.from_function_response(
            id=id, name=name, response={"result": result}
        )

    response: dict[str, Any] = {}
    if text_parts:
        response["result"] = "\n".join(text_parts)
    if other_items:
        response["items"] = other_items
    if not response:
        response["status"] = "ok"
    return types.Part.from_function_response(
        id=id, name=name, response=response, parts=media_parts
    )


def _user_content_to_parts(content: Any) -> List[types.Part]:
    if isinstance(content, str):
        return [types.Part.from_text(text=content)] if content else []
    if not isinstance(content, Sequence):
        return []

    parts: List[types.Part] = []
    for item in content:
        if media := _parse_media_item(item):
            data, uri, mime_type, _display_name = media
            if data is not None:
                parts.append(types.Part.from_bytes(data=data, mime_type=mime_type))
            elif uri is not None:
                parts.append(types.Part.from_uri(file_uri=uri, mime_type=mime_type))
        elif _get(item, "type") in ("input_text", "output_text", "text") and (
            text := _get(item, "text")
        ):
            parts.append(types.Part.from_text(text=text))
    return parts


def _append_content(
    contents: List[types.Content],
    role: Literal["user", "model"],
    parts: List[types.Part],
) -> None:
    if not parts:
        return
    if contents and contents[-1].role == role and contents[-1].parts is not None:
        contents[-1].parts.extend(parts)
    else:
        contents.append(types.Content(role=role, parts=list(parts)))


def _response_input_to_google_contents(
    input: ResponseInputParam,
    *,
    instructions: Optional[str] = None,
) -> Tuple[Optional[str], List[types.Content]]:
    """Translate Responses API ``input`` + ``instructions`` into Gemini contents."""
    system_parts = [instructions] if instructions else []
    call_info: dict[str, Tuple[str, Optional[str]]] = {}
    for item in input:
        if _get(item, "type") == "function_call":
            call_id = _get(item, "call_id")
            name = _get(item, "name")
            if isinstance(call_id, str) and isinstance(name, str):
                # Synthetic fallback IDs (used when Gemini omits FunctionCall.id)
                # should not be echoed back as Google function_response IDs.
                google_id = (
                    None if _get(item, "synthetic_call_id") else (call_id or None)
                )
                call_info[call_id] = (name, google_id)

    contents: List[types.Content] = []
    for item in input:
        item_type, role = _get(item, "type"), _get(item, "role")

        if role in ("system", "developer"):
            if text := _extract_text(_get(item, "content")):
                system_parts.append(text)
        elif role == "user":
            _append_content(
                contents, "user", _user_content_to_parts(_get(item, "content"))
            )
        elif item_type == "function_call_output":
            call_id = _get(item, "call_id", "")
            name, google_id = call_info.get(call_id, ("", call_id or None))
            part = _function_output_to_part(
                id=google_id, name=name, output=_get(item, "output", "")
            )
            _append_content(contents, "user", [part])
        elif (saved_parts := _get(item, "google_parts")) is not None:
            # Replay exact Gemini parts in original order to preserve thought signatures.
            if saved_parts:
                _append_content(
                    contents,
                    "model",
                    [types.Part.model_validate(part) for part in saved_parts],
                )
        elif role == "assistant":
            if text := _extract_text(_get(item, "content")):
                _append_content(contents, "model", [types.Part.from_text(text=text)])
        elif item_type == "function_call":
            raw_args = _get(item, "arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = {}
            part = types.Part(
                function_call=types.FunctionCall(
                    id=_get(item, "call_id") or None,
                    name=_get(item, "name", ""),
                    args=args if isinstance(args, dict) else {},
                )
            )
            _append_content(contents, "model", [part])

    return ("\n\n".join(system_parts) or None), contents


def _build_google_config(
    *,
    tools: Sequence[Tool],
    reasoning_effort: Optional[str],
    text_format: Optional[type[BaseModel]] = None,
) -> Tuple[types.GenerateContentConfig, bool]:
    has_web_search = False
    declarations: List[types.FunctionDeclaration] = []

    for tool in tools:
        # Mappings represent provider-hosted cloud tools (e.g. OpenAI/OpenRouter web search).
        if isinstance(tool, Mapping):
            if tool.get("type") in _WEB_SEARCH_TOOL_TYPES or "google_search" in tool:
                has_web_search = True
            else:
                raise ValueError(f"Unsupported Google hosted tool: {tool!r}")
        else:
            tool_def = _get_tools_definition(tool)["function"]
            declarations.append(
                types.FunctionDeclaration(
                    name=tool_def["name"],
                    description=tool_def.get("description"),
                    parameters_json_schema=tool_def.get("parameters"),
                )
            )

    google_tools: List[types.Tool] = []
    if has_web_search:
        google_tools.append(types.Tool(google_search=types.GoogleSearch()))
    if declarations:
        google_tools.append(types.Tool(function_declarations=declarations))

    use_server_side_invocations = has_web_search and bool(declarations)
    config = types.GenerateContentConfig(
        tools=cast(Any, google_tools) or None,
        automatic_function_calling=(
            types.AutomaticFunctionCallingConfig(disable=True) if google_tools else None
        ),
        tool_config=(
            types.ToolConfig(include_server_side_tool_invocations=True)
            if use_server_side_invocations
            else None
        ),
        thinking_config=(
            types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(reasoning_effort.upper())
            )
            if reasoning_effort
            else None
        ),
        response_mime_type="application/json" if text_format is not None else None,
        response_json_schema=(
            text_format.model_json_schema() if text_format is not None else None
        ),
    )
    return config, use_server_side_invocations


def _google_usage_to_response_usage(
    usage: Optional[types.GenerateContentResponseUsageMetadata],
) -> Optional[ResponseUsage]:
    if usage is None:
        return None
    input_tokens = usage.prompt_token_count or 0
    reasoning_tokens = usage.thoughts_token_count or 0
    # costing.py subtracts reasoning_tokens from output_tokens to compute answer tokens.
    output_tokens = (usage.candidates_token_count or 0) + reasoning_tokens
    return ResponseUsage(
        input_tokens=input_tokens,
        input_tokens_details=InputTokensDetails(
            cached_tokens=usage.cached_content_token_count or 0,
            cache_write_tokens=0,
        ),
        output_tokens=output_tokens,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=reasoning_tokens),
        total_tokens=usage.total_token_count or (input_tokens + output_tokens),
    )


def _extract_grounding_annotations(
    candidate: Optional[types.Candidate],
) -> List[AnnotationURLCitation]:
    chunks = (
        candidate.grounding_metadata.grounding_chunks
        if candidate and candidate.grounding_metadata
        else None
    )
    seen: set[str] = set()
    annotations: List[AnnotationURLCitation] = []
    for chunk in chunks or []:
        if chunk.web and chunk.web.uri and chunk.web.uri not in seen:
            seen.add(chunk.web.uri)
            annotations.append(
                AnnotationURLCitation(
                    type="url_citation",
                    url=chunk.web.uri,
                    title=chunk.web.title or "",
                    start_index=0,
                    end_index=0,
                )
            )
    return annotations


def _make_web_search_item(
    item_id: str,
    queries: List[str],
    google_parts: List[dict[str, Any]],
) -> ResponseFunctionWebSearch:
    return ResponseFunctionWebSearch.model_validate(
        {
            "id": item_id,
            "type": "web_search_call",
            "status": "completed",
            "action": ActionSearch(
                type="search",
                queries=queries or None,
                query=queries[0] if queries else None,
            ).model_dump(),
            "google_parts": google_parts,
        }
    )


def _google_response_to_openai(
    google_response: types.GenerateContentResponse,
    *,
    model_name: str,
    use_server_side_invocations: bool,
    text_format: Optional[type[BaseModel]] = None,
) -> Tuple[Any, int]:
    """Convert a Gemini response to an OpenAI ``Response`` or ``ParsedResponse``."""
    response_id = google_response.response_id or "google-response"
    candidate = google_response.candidates[0] if google_response.candidates else None
    block_reason = (
        google_response.prompt_feedback.block_reason
        if google_response.prompt_feedback
        else None
    )
    finish_reason = candidate.finish_reason if candidate else None
    if finish_reason == types.FinishReason.MAX_TOKENS:
        status, incomplete_details = (
            "incomplete",
            IncompleteDetails(reason="max_output_tokens"),
        )
    elif (
        block_reason and block_reason != types.BlockedReason.BLOCKED_REASON_UNSPECIFIED
    ) or finish_reason in _CONTENT_FILTER_FINISH_REASONS:
        status, incomplete_details = (
            "incomplete",
            IncompleteDetails(reason="content_filter"),
        )
    else:
        status, incomplete_details = "completed", None

    parts = (
        list(candidate.content.parts or []) if candidate and candidate.content else []
    )
    raw_turn_parts = [part.model_dump(mode="json", exclude_none=True) for part in parts]
    attached_turn_parts = False

    def next_google_parts() -> List[dict[str, Any]]:
        nonlocal attached_turn_parts
        if raw_turn_parts and not attached_turn_parts:
            attached_turn_parts = True
            return raw_turn_parts
        return []

    output: List[Any] = []
    text_chunks: List[str] = []
    has_function_calls = False
    web_search_count = 0

    for index, part in enumerate(parts):
        if part.thought or part.tool_response is not None:
            continue
        if part.tool_call is not None:
            if part.tool_call.tool_type == types.ToolType.GOOGLE_SEARCH_WEB:
                raw_queries = (part.tool_call.args or {}).get("queries")
                queries = raw_queries if isinstance(raw_queries, list) else []
                web_search_count += max(1, len(queries))
                output.append(
                    _make_web_search_item(
                        part.tool_call.id or f"ws_{index}", queries, next_google_parts()
                    )
                )
        elif part.function_call is not None:
            has_function_calls = True
            fc = part.function_call
            item_data: dict[str, Any] = {
                "type": "function_call",
                "call_id": fc.id or f"call_{uuid.uuid4().hex}",
                "name": fc.name or "",
                "arguments": json.dumps(fc.args or {}),
                "status": "completed",
                "google_parts": next_google_parts(),
            }
            if not fc.id:
                item_data["synthetic_call_id"] = True
            output.append(ResponseFunctionToolCall.model_validate(item_data))
        elif part.text:
            text_chunks.append(part.text)

    # Without function declarations, Gemini reports search queries in grounding_metadata.
    grounding = candidate.grounding_metadata if candidate else None
    if (
        not use_server_side_invocations
        and web_search_count == 0
        and grounding
        and grounding.web_search_queries
    ):
        queries = list(grounding.web_search_queries)
        web_search_count = len(queries)
        output.append(_make_web_search_item(f"ws_{response_id}", queries, []))

    full_text = "".join(text_chunks)
    if full_text:
        annotations = _extract_grounding_annotations(candidate)
        if text_format is not None:
            parsed = (
                None
                if has_function_calls
                else text_format.model_validate_json(full_text)
            )
            text_item: Any = ParsedResponseOutputText(
                annotations=annotations,
                text=full_text,
                type="output_text",
                parsed=parsed,
            )
            msg_cls: Any = ParsedResponseOutputMessage
        else:
            text_item = ResponseOutputText(
                annotations=annotations, text=full_text, type="output_text"
            )
            msg_cls = ResponseOutputMessage
        output.append(
            msg_cls.model_validate(
                {
                    "id": response_id,
                    "type": "message",
                    "role": "assistant",
                    "status": status,
                    "content": [text_item],
                    "google_parts": next_google_parts(),
                }
            )
        )

    response_cls: Any = ParsedResponse if text_format is not None else Response
    response = response_cls.model_construct(
        id=response_id,
        created_at=0.0,
        incomplete_details=incomplete_details,
        model=google_response.model_version or model_name,
        object="response",
        output=output,
        parallel_tool_calls=True,
        status=status,
        tool_choice="auto",
        tools=[],
        usage=_google_usage_to_response_usage(google_response.usage_metadata),
    )
    return response, web_search_count


async def _run_google_response(
    *,
    ai_model: AIModel,
    input: ResponseInputParam,
    tools: Sequence[Tool],
    client: Optional[genai.Client],
    reasoning_effort: Optional[str],
    instructions: Optional[str],
    text_format: Optional[type[BaseModel]],
    spend: float,
    max_spend: float,
) -> AsyncGenerator[EvalEvent | Tuple[Any, float], None]:
    base_config, use_server_side_invocations = _build_google_config(
        tools=tools,
        reasoning_effort=reasoning_effort,
        text_format=text_format,
    )
    owns_client = client is None
    active_client = client or get_client(ai_model)
    try:
        while True:
            system_instruction, contents = _response_input_to_google_contents(
                input, instructions=instructions
            )
            config = base_config.model_copy(
                update={"system_instruction": system_instruction}
            )
            google_response = await active_client.aio.models.generate_content(
                model=ai_model.name,
                contents=cast(Any, contents),
                config=config,
            )
            response, web_search_count = _google_response_to_openai(
                google_response,
                model_name=ai_model.name,
                use_server_side_invocations=use_server_side_invocations,
                text_format=text_format,
            )

            # Extend the existing message history instead of replacing its list.
            input.extend(cast(ResponseInputParam, response.output))
            if response.usage:
                spend += get_abs_cost(
                    parse_responses_usage(response.usage),
                    ai_model=ai_model,
                    number_of_web_searches=web_search_count,
                )

            response_tool_calls = [
                item
                for item in response.output
                if isinstance(item, ResponseFunctionToolCall)
            ]
            if not response_tool_calls:
                logger.debug("total spent using %s = %s", ai_model.name, spend)
                yield response, spend
                return

            async with aclosing(
                _execute_response_tool_calls(
                    input=input,
                    tools=tools,
                    response_tool_calls=response_tool_calls,
                    spend=spend,
                    max_spend=max_spend,
                )
            ) as tool_events:
                async for event in tool_events:
                    if isinstance(event, (int, float)):
                        spend = float(event)
                    else:
                        yield event
    finally:
        if owns_client:
            await active_client.aio.aclose()


async def get_response(
    *,
    ai_model: AIModel,
    input: ResponseInputParam,
    tools: Sequence[Tool],
    client: Optional[genai.Client] = None,
    reasoning_effort: Optional[str] = None,
    prompt_cache_key: str = "",
    instructions: Optional[str] = None,
    spend: float = 0,
    max_spend: float = 100,
) -> AsyncGenerator[EvalEvent | Tuple[Response, float], None]:
    """Call Gemini via ``google-genai`` using Responses API input/output types."""
    del prompt_cache_key
    async with aclosing(
        _run_google_response(
            ai_model=ai_model,
            input=input,
            tools=tools,
            client=client,
            reasoning_effort=reasoning_effort,
            instructions=instructions,
            text_format=None,
            spend=spend,
            max_spend=max_spend,
        )
    ) as events:
        async for event in events:
            yield event


async def get_structured_response(
    *,
    ai_model: AIModel,
    input: ResponseInputParam,
    tools: Sequence[Tool],
    text_format: type[PydanticModel],
    client: Optional[genai.Client] = None,
    reasoning_effort: Optional[str] = None,
    prompt_cache_key: str = "",
    instructions: Optional[str] = None,
    spend: float = 0,
    max_spend: float = 100,
) -> AsyncGenerator[EvalEvent | Tuple[ParsedResponse[PydanticModel], float], None]:
    """Call Gemini via ``google-genai`` with structured output and Responses API types."""
    del prompt_cache_key
    async with aclosing(
        _run_google_response(
            ai_model=ai_model,
            input=input,
            tools=tools,
            client=client,
            reasoning_effort=reasoning_effort,
            instructions=instructions,
            text_format=text_format,
            spend=spend,
            max_spend=max_spend,
        )
    ) as events:
        async for event in events:
            yield event
