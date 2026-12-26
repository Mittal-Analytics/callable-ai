import asyncio
import json
from contextlib import aclosing
from typing import Any, AsyncIterator, cast

import httpx2
import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import (
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from openai.types.completion_usage import CompletionUsage
from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseInputParam,
)
from pydantic import BaseModel, ValidationError

from callable_ai import (
    AIModel,
    EvalEvent,
    Messages,
    ToolCallResult,
    get_response,
    get_streaming_response,
    get_structured_response,
)
from callable_ai.openrouter import OpenRouterReasoningDetail
from callable_ai.responses import (
    INTERRUPTED_TOOL_OUTPUT,
    _gather_reasoning_details_chunks,
    _process_tool_calls,
)

SESSION_ID = "session-1"


class StructuredAnswer(BaseModel):
    value: str


def _get_model(
    *,
    provider: str = "openai",
    name: str = "test-model",
    web_search_cost_usd: float | None = None,
    usd_to_inr_rate: float = 100,
    supports_responses_api: bool = True,
) -> AIModel:
    return AIModel(
        name=name,
        api_key="secret",
        input_tokens_cost_usd=0,
        input_tokens_cached_cost_usd=0,
        input_tokens_cache_write_cost_usd=0,
        output_tokens_cost_usd=0,
        output_tokens_reasoning_cost_usd=0,
        provider=provider,
        web_search_cost_usd=web_search_cost_usd,
        supports_responses_api=supports_responses_api,
        usd_to_inr_rate=usd_to_inr_rate,
    )


def _get_tool_call(
    name: str, arguments: str = "{}", *, index: int = 0
) -> ChoiceDeltaToolCall:
    return ChoiceDeltaToolCall(
        index=index,
        id=f"call-{index + 1}",
        type="function",
        function=ChoiceDeltaToolCallFunction(name=name, arguments=arguments),
    )


def _get_chat_chunk(
    *,
    content: str | None = None,
    tool_calls: list[ChoiceDeltaToolCall] | None = None,
) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="response-1",
        created=0,
        choices=[
            Choice(
                index=0,
                delta=ChoiceDelta(content=content, tool_calls=tool_calls),
            )
        ],
        model="test-model",
        object="chat.completion.chunk",
    )


def _set_reasoning_details(
    chunk: ChatCompletionChunk,
    reasoning_details: list[OpenRouterReasoningDetail],
) -> ChatCompletionChunk:
    # OpenAI's chunk type does not include OpenRouter reasoning details.
    chunk.choices[0].delta.__dict__["reasoning_details"] = reasoning_details
    return chunk


def answer(question: str) -> ToolCallResult:
    """Answer a question.

    Args:
        - question: Question to answer.
    """
    return {"content": question}


class MockStream:
    def __init__(self, chunks: list[ChatCompletionChunk] | None = None):
        self.closed = False
        self.chunks = (
            chunks if chunks is not None else [_get_chat_chunk(content="hello")]
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        self.closed = True

    def __aiter__(self):
        return self._chunks()

    async def _chunks(self):
        for chunk in self.chunks:
            yield chunk


class MockCompletions:
    def __init__(self, streams: list[MockStream]):
        self.streams = streams.copy()
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs) -> MockStream:
        self.calls.append(kwargs)
        return self.streams.pop(0)


class MockResponses:
    def __init__(self, responses: list[Response]):
        self.responses = responses.copy()
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs) -> Response:
        self.calls.append(kwargs)
        return self.responses.pop(0)


def _response_json(
    output: list[dict[str, Any]],
    *,
    response_id: str = "response-1",
    model: str = "test-model",
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "created_at": 0,
        "model": model,
        "status": "completed",
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }
    if usage is not None:
        body["usage"] = usage
    return body


def _zero_usage(**extra: Any) -> dict[str, Any]:
    return {
        "input_tokens": 0,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 0,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 0,
        **extra,
    }


class MockClient:
    def __init__(self, streams: list[MockStream]):
        self.chat = type("Chat", (), {"completions": MockCompletions(streams)})()
        self.closed = False

    async def close(self):
        self.closed = True


def test_gather_reasoning_details_combines_unsigned_text():
    chunks: list[OpenRouterReasoningDetail] = [
        {"type": "reasoning.text", "format": "unknown", "text": "think"},
        {"type": "reasoning.text", "format": "unknown", "text": "ing"},
    ]

    assert _gather_reasoning_details_chunks(chunks) == [
        {"type": "reasoning.text", "format": "unknown", "text": "thinking"}
    ]


def test_gather_reasoning_details_ignores_empty_text():
    chunks: list[OpenRouterReasoningDetail] = [
        {"type": "reasoning.text", "format": "unknown", "text": ""}
    ]

    assert _gather_reasoning_details_chunks(chunks) == []


async def test_stream_combines_openrouter_gemini_reasoning_details(monkeypatch):
    reasoning_text: OpenRouterReasoningDetail = {
        "type": "reasoning.text",
        "text": "thinking",
        "format": "google-gemini-v1",
        "index": 0,
    }
    signature: OpenRouterReasoningDetail = {
        "type": "reasoning.text",
        "signature": "signature",
        "format": "google-gemini-v1",
        "index": 0,
    }
    stream = MockStream(
        [
            _set_reasoning_details(_get_chat_chunk(), [reasoning_text]),
            _set_reasoning_details(_get_chat_chunk(content="hello"), [signature]),
        ]
    )
    client = MockClient([stream])
    monkeypatch.setattr("callable_ai.responses.get_client", lambda _model: client)
    messages: Messages = [{"role": "user", "content": "hello"}]

    chunks = [
        chunk
        async for chunk in get_streaming_response(
            ai_model=_get_model(provider="openrouter"),
            messages=messages,
            tools=[],
            reasoning_effort=None,
            prompt_cache_key=SESSION_ID,
        )
    ]

    assert chunks == [reasoning_text, "hello"]
    assert messages[-1] == {
        "role": "assistant",
        "content": "hello",
        "reasoning_details": [
            {
                "type": "reasoning.text",
                "format": "google-gemini-v1",
                "index": 0,
                "text": "thinking",
                "signature": "signature",
            }
        ],
    }


async def test_stream_emits_only_final_cumulative_usage(monkeypatch):
    first = _get_chat_chunk(content="hel")
    first.usage = CompletionUsage(
        completion_tokens=1, prompt_tokens=10, total_tokens=11
    )
    final = _get_chat_chunk(content="lo")
    final.usage = CompletionUsage(
        completion_tokens=2, prompt_tokens=10, total_tokens=12
    )
    client = MockClient([MockStream([first, final])])
    monkeypatch.setattr("callable_ai.responses.get_client", lambda _model: client)

    chunks = [
        chunk
        async for chunk in get_streaming_response(
            ai_model=_get_model(),
            messages=[{"role": "user", "content": "hello"}],
            tools=[],
            reasoning_effort=None,
            prompt_cache_key=SESSION_ID,
        )
    ]

    assert chunks == [
        "hel",
        "lo",
        {
            "id": "response-1",
            "model": "test-model",
            "usage": {
                "completion_tokens": 2,
                "prompt_tokens": 10,
                "total_tokens": 12,
            },
            "cost": 0,
        },
    ]


async def test_stream_forwards_cache_key_and_closes_resources(monkeypatch):
    stream = MockStream()
    client = MockClient([stream])
    monkeypatch.setattr("callable_ai.responses.get_client", lambda _model: client)

    async with aclosing(
        get_streaming_response(
            ai_model=_get_model(),
            messages=[{"role": "user", "content": "hello"}],
            tools=[],
            reasoning_effort=None,
            prompt_cache_key=SESSION_ID,
        )
    ) as response:
        assert await anext(response) == "hello"

    assert stream.closed
    assert client.closed
    request = client.chat.completions.calls[0]
    assert request["prompt_cache_key"] == SESSION_ID
    assert request["store"] is False


async def test_google_stream_omits_unsupported_openai_options(monkeypatch):
    client = MockClient([MockStream()])
    monkeypatch.setattr("callable_ai.responses.get_client", lambda _model: client)

    chunks = [
        chunk
        async for chunk in get_streaming_response(
            ai_model=_get_model(provider="google"),
            messages=[{"role": "user", "content": "hello"}],
            tools=[],
            reasoning_effort=None,
            prompt_cache_key=SESSION_ID,
        )
    ]

    assert chunks == ["hello"]
    request = client.chat.completions.calls[0]
    assert "prompt_cache_key" not in request
    assert "store" not in request


async def test_openrouter_chat_tool_calls_reuse_session_id(monkeypatch):
    client = MockClient(
        [
            MockStream(
                [
                    _get_chat_chunk(
                        tool_calls=[_get_tool_call("answer", '{"question":"hello"}')]
                    )
                ]
            ),
            MockStream(),
        ]
    )
    monkeypatch.setattr("callable_ai.responses.get_client", lambda _model: client)

    events = [
        event
        async for event in get_streaming_response(
            ai_model=_get_model(provider="openrouter"),
            messages=[{"role": "user", "content": "hello"}],
            tools=[answer],
            reasoning_effort=None,
            prompt_cache_key=SESSION_ID,
        )
    ]

    assert events[-1] == "hello"
    assert [call["prompt_cache_key"] for call in client.chat.completions.calls] == [
        SESSION_ID,
        SESSION_ID,
    ]
    assert [
        call["extra_body"]["session_id"] for call in client.chat.completions.calls
    ] == [SESSION_ID, SESSION_ID]


async def test_openrouter_response_tool_calls_reuse_session_id():
    first_response = Response.model_construct(
        output=[
            ResponseFunctionToolCall(
                arguments='{"question":"hello"}',
                call_id="call-1",
                name="answer",
                type="function_call",
            )
        ],
        usage=None,
    )
    second_response = Response.model_construct(output=[], usage=None)
    responses = MockResponses([first_response, second_response])
    client = type("Client", (), {"responses": responses})()

    events = [
        event
        async for event in get_response(
            ai_model=_get_model(provider="openrouter"),
            input=[],
            tools=[answer],
            client=cast(Any, client),
            reasoning_effort=None,
            prompt_cache_key=SESSION_ID,
        )
    ]

    assert events[-1] == (second_response, 0)
    assert [call["prompt_cache_key"] for call in responses.calls] == [
        SESSION_ID,
        SESSION_ID,
    ]
    assert [call["extra_body"]["session_id"] for call in responses.calls] == [
        SESSION_ID,
        SESSION_ID,
    ]


async def test_chat_completion_normalizes_tool_calls_and_forwards_progress():
    async def answer_question(
        question: str,
    ) -> AsyncIterator[EvalEvent | ToolCallResult]:
        yield {"type": "dj_evals.event", "message": "Searching"}
        yield {"content": question}

    messages = []
    events = [
        event
        async for event in _process_tool_calls(
            messages=messages,
            tools=[answer_question],
            pending_tool_calls=[
                _get_tool_call("answer_question", '{"question":"hello"}')
            ],
            spend=0,
            max_spend=100,
        )
    ]

    assert events == [
        ResponseFunctionToolCall(
            arguments='{"question":"hello"}',
            call_id="call-1",
            name="answer_question",
            type="function_call",
        ),
        {"type": "dj_evals.event", "message": "Searching"},
    ]
    assert messages == [
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": "hello",
            "annotations": [],
        }
    ]


async def test_closing_tool_call_event_repairs_every_pending_call():
    def answer():
        return {"content": "done"}

    messages = []
    tool_calls = [_get_tool_call("answer", index=index) for index in range(2)]

    async with aclosing(
        _process_tool_calls(
            messages=messages,
            tools=[answer],
            pending_tool_calls=tool_calls,
            spend=0,
            max_spend=100,
        )
    ) as events:
        await anext(events)

    assert messages == [
        {
            "role": "tool",
            "tool_call_id": f"call-{index + 1}",
            "content": INTERRUPTED_TOOL_OUTPUT,
        }
        for index in range(2)
    ]


async def test_chat_completion_tool_failures_are_shown_and_returned_to_model():
    def fail():
        raise ValueError("broken")

    messages = []
    events = [
        event
        async for event in _process_tool_calls(
            messages=messages,
            tools=[fail],
            pending_tool_calls=[_get_tool_call("fail")],
            spend=0,
            max_spend=100,
        )
    ]

    assert isinstance(events[0], ResponseFunctionToolCall)
    assert events[1] == ResponseFunctionToolCall(
        arguments='{"msg": "Unable to process this tool call."}',
        call_id="call-1",
        name="gen_error",
        type="function_call",
    )
    assert messages == [
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": "ValueError('broken')",
            "annotations": [],
        }
    ]


async def test_closing_response_cancels_tool_after_forwarded_event():
    cancelled = asyncio.Event()

    async def wait_forever(question: str):
        """Wait until cancelled.

        Args:
            - question: Question to answer.
        """
        try:
            yield {"type": "dj_evals.event", "message": question}
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    tool_call = ResponseFunctionToolCall(
        arguments='{"question":"hello"}',
        call_id="call-1",
        name="wait_forever",
        type="function_call",
    )
    response = Response.model_construct(output=[tool_call], usage=None)

    class MockResponses:
        async def create(self, **_kwargs):
            return response

    client = type("Client", (), {"responses": MockResponses()})()
    input = []

    async with aclosing(
        get_response(
            ai_model=_get_model(),
            input=input,
            tools=[wait_forever],
            client=cast(Any, client),
            reasoning_effort=None,
            prompt_cache_key=SESSION_ID,
        )
    ) as events:
        assert await anext(events) == {
            "type": "dj_evals.event",
            "message": 'Tool call: wait_forever\n\n```json\n{"question":"hello"}\n```',
        }
        await anext(events)  # Event forwarded by the running tool.

    assert cancelled.is_set()
    assert input[-1] == {
        "type": "function_call_output",
        "call_id": "call-1",
        "output": INTERRUPTED_TOOL_OUTPUT,
    }


@pytest.mark.parametrize("provider", ["meta", "openai", "openrouter"])
@pytest.mark.parametrize("final_phase", [None, "final_answer"])
async def test_structured_response_parses_answer_not_commentary(
    provider: str,
    final_phase: str | None,
):
    def read_report(document_id: int) -> ToolCallResult:
        """Read the annual report.

        Args:
            - document_id: Report to read.
        """
        return {"content": "Capacity doubled."}

    requests: list[dict[str, Any]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload["text"]["format"]["type"] == "json_schema"
        assert payload["text"]["format"]["strict"] is True
        assert payload["text"]["format"]["schema"] == {
            **StructuredAnswer.model_json_schema(),
            "additionalProperties": False,
        }
        commentary = {
            "type": "message",
            "id": "commentary",
            "role": "assistant",
            "status": "completed",
            "phase": "commentary",
            "content": [
                {
                    "type": "output_text",
                    "text": "Building your summary.",
                    "annotations": [],
                }
            ],
        }
        # The first turn includes commentary alongside a tool call.
        if len(requests) == 1:
            output = [
                commentary,
                {
                    "type": "function_call",
                    "id": "fc-1",
                    "call_id": "call-1",
                    "name": "read_report",
                    "arguments": '{"document_id":1}',
                    "status": "completed",
                },
            ]
        else:
            # SDK-parsed commentary is retained with no structured value.
            assert payload["input"][1] == {
                **commentary,
                "content": [{**commentary["content"][0], "parsed": None}],
            }
            assert payload["input"][-1] == {
                "type": "function_call_output",
                "call_id": "call-1",
                "output": "Capacity doubled.",
            }
            output = [
                commentary,
                {
                    "type": "message",
                    "id": "answer",
                    "role": "assistant",
                    "status": "completed",
                    "phase": final_phase,
                    "content": [
                        {
                            "type": "output_text",
                            "text": '{"value":"Capacity doubled."}',
                            "annotations": [],
                        }
                    ],
                },
            ]
        return httpx2.Response(
            200,
            json=_response_json(output, response_id=f"response-{len(requests)}"),
        )

    async with AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        events = [
            event
            async for event in get_structured_response(
                ai_model=_get_model(provider=provider),
                input=[{"role": "user", "content": "Summarize the report."}],
                tools=[read_report],
                text_format=StructuredAnswer,
                client=client,
                reasoning_effort="high",
                prompt_cache_key=SESSION_ID,
            )
        ]
    assert isinstance(events[-1], tuple)
    response, spend = events[-1]
    assert response.output_parsed == StructuredAnswer(value="Capacity doubled.")
    assert spend == 0
    assert len(requests) == 2


@pytest.mark.parametrize("text", ["Not JSON", '{"wrong_field":"value"}'])
@pytest.mark.parametrize("phase", [None, "final_answer"])
async def test_structured_response_raises_for_invalid_answer(
    text: str, phase: str | None
):
    response = _response_json(
        [
            {
                "type": "message",
                "id": "answer",
                "role": "assistant",
                "status": "completed",
                "phase": phase,
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ]
    )

    def respond(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=response)

    history: ResponseInputParam = [{"role": "user", "content": "Summarize."}]

    async with AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        with pytest.raises(ValidationError):
            async for _ in get_structured_response(
                ai_model=_get_model(),
                input=history,
                tools=[],
                text_format=StructuredAnswer,
                client=client,
                reasoning_effort=None,
                prompt_cache_key=SESSION_ID,
            ):
                pass

    assert history == [{"role": "user", "content": "Summarize."}]


async def test_response_forwards_instructions_across_tool_calls():
    first_response = Response.model_construct(
        output=[
            ResponseFunctionToolCall(
                arguments='{"question":"hello"}',
                call_id="call-1",
                name="answer",
                type="function_call",
            )
        ],
        usage=None,
    )
    second_response = Response.model_construct(output=[], usage=None)
    responses = MockResponses([first_response, second_response])
    client = type("Client", (), {"responses": responses})()

    events = [
        event
        async for event in get_response(
            ai_model=_get_model(),
            input=[{"role": "user", "content": "hello"}],
            tools=[answer],
            client=cast(Any, client),
            reasoning_effort=None,
            prompt_cache_key=SESSION_ID,
            instructions="Follow system instructions.",
        )
    ]

    assert events[-1] == (second_response, 0)
    assert [call["instructions"] for call in responses.calls] == [
        "Follow system instructions.",
        "Follow system instructions.",
    ]


async def test_structured_response_forwards_instructions_across_tool_calls():
    requests: list[dict[str, Any]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            output = [
                {
                    "type": "function_call",
                    "id": "fc-1",
                    "call_id": "call-1",
                    "name": "answer",
                    "arguments": '{"question":"hello"}',
                    "status": "completed",
                }
            ]
        else:
            output = [
                {
                    "type": "message",
                    "id": "answer",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": '{"value":"done"}',
                            "annotations": [],
                        }
                    ],
                }
            ]
        return httpx2.Response(
            200,
            json=_response_json(output, response_id=f"response-{len(requests)}"),
        )

    async with AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        events = [
            event
            async for event in get_structured_response(
                ai_model=_get_model(),
                input=[{"role": "user", "content": "hello"}],
                tools=[answer],
                text_format=StructuredAnswer,
                client=client,
                reasoning_effort=None,
                prompt_cache_key=SESSION_ID,
                instructions="Be concise.",
            )
        ]

    assert isinstance(events[-1], tuple)
    response, _spend = events[-1]
    assert response.output_parsed == StructuredAnswer(value="done")
    assert [payload["instructions"] for payload in requests] == [
        "Be concise.",
        "Be concise.",
    ]


async def test_structured_text_response_forwards_instructions_on_retry():
    requests: list[dict[str, Any]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        text = "Not JSON" if len(requests) == 1 else '{"value":"retried"}'
        output = [
            {
                "type": "message",
                "id": f"msg-{len(requests)}",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": text,
                        "annotations": [],
                    }
                ],
            }
        ]
        return httpx2.Response(
            200,
            json=_response_json(
                output,
                response_id=f"response-{len(requests)}",
                model="deepseek/deepseek-r1",
            ),
        )

    async with AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        events = [
            event
            async for event in get_structured_response(
                ai_model=_get_model(provider="openrouter", name="deepseek/deepseek-r1"),
                input=[{"role": "user", "content": "hello"}],
                tools=[],
                text_format=StructuredAnswer,
                client=client,
                reasoning_effort=None,
                prompt_cache_key=SESSION_ID,
                instructions="Use JSON.",
            )
        ]

    assert isinstance(events[-1], tuple)
    response, _spend = events[-1]
    assert response.output_parsed == StructuredAnswer(value="retried")
    assert [payload["instructions"] for payload in requests] == [
        "Use JSON.",
        "Use JSON.",
    ]


async def test_response_forwards_hosted_tool_dicts_and_bills_openai_web_searches():
    requests: list[dict[str, Any]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            output = [
                {
                    "id": "ws-1",
                    "type": "web_search_call",
                    "status": "completed",
                    "action": {"type": "search", "query": "python release"},
                },
                {
                    "type": "function_call",
                    "id": "fc-1",
                    "call_id": "call-1",
                    "name": "answer",
                    "arguments": '{"question":"hello"}',
                    "status": "completed",
                },
            ]
        else:
            output = [
                {
                    "type": "message",
                    "id": "msg-2",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": "done", "annotations": []}
                    ],
                }
            ]
        return httpx2.Response(
            200,
            json=_response_json(
                output, response_id=f"response-{len(requests)}", usage=_zero_usage()
            ),
        )

    hosted_search = {"type": "web_search", "search_context_size": "low"}
    model = _get_model(web_search_cost_usd=10, usd_to_inr_rate=100)

    async with AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        events = [
            event
            async for event in get_response(
                ai_model=model,
                input=[{"role": "user", "content": "search and answer"}],
                tools=[hosted_search, answer],
                client=client,
                reasoning_effort=None,
                prompt_cache_key=SESSION_ID,
            )
        ]

    assert isinstance(events[-1], tuple)
    response, spend = events[-1]
    assert response.output_text == "done"
    assert spend == 1.0
    assert requests[0]["tools"][0] == hosted_search
    assert requests[0]["tools"][1]["name"] == "answer"
    assert requests[1]["tools"][0] == hosted_search


async def test_response_bills_openrouter_server_tool_web_searches_once():
    requests: list[dict[str, Any]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            # OpenRouter can emit an unbilled search item on a client tool-call turn.
            output = [
                {
                    "id": "st-1",
                    "type": "openrouter:web_search",
                    "status": "completed",
                },
                {
                    "type": "function_call",
                    "id": "fc-1",
                    "call_id": "call-1",
                    "name": "answer",
                    "arguments": '{"question":"hello"}',
                    "status": "completed",
                },
            ]
            usage = _zero_usage()
        else:
            output = [
                {
                    "id": "st-2",
                    "type": "openrouter:web_search",
                    "status": "completed",
                },
                {
                    "type": "message",
                    "id": "msg-2",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": "done", "annotations": []}
                    ],
                },
            ]
            usage = _zero_usage(server_tool_use_details={"web_search_requests": 2})
        return httpx2.Response(
            200,
            json=_response_json(
                output, response_id=f"response-{len(requests)}", usage=usage
            ),
        )

    model = _get_model(
        provider="openrouter", web_search_cost_usd=10, usd_to_inr_rate=100
    )

    async with AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        events = [
            event
            async for event in get_response(
                ai_model=model,
                input=[{"role": "user", "content": "search and answer"}],
                tools=[{"type": "openrouter:web_search"}, answer],
                client=client,
                reasoning_effort=None,
                prompt_cache_key=SESSION_ID,
            )
        ]

    assert isinstance(events[-1], tuple)
    _response, spend = events[-1]
    assert spend == 2.0


async def test_structured_response_forwards_hosted_tools_and_bills_web_searches():
    requests: list[dict[str, Any]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx2.Response(
            200,
            json=_response_json(
                [
                    {
                        "id": "ws-1",
                        "type": "web_search_call",
                        "status": "completed",
                        "action": {"type": "search", "query": "python release"},
                    },
                    {
                        "type": "message",
                        "id": "answer",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": '{"value":"3.15"}',
                                "annotations": [],
                            }
                        ],
                    },
                ],
                usage=_zero_usage(),
            ),
        )

    hosted_search = {"type": "web_search"}
    model = _get_model(web_search_cost_usd=10, usd_to_inr_rate=100)

    async with AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        events = [
            event
            async for event in get_structured_response(
                ai_model=model,
                input=[{"role": "user", "content": "latest python?"}],
                tools=[hosted_search, answer],
                text_format=StructuredAnswer,
                client=client,
                reasoning_effort=None,
                prompt_cache_key=SESSION_ID,
            )
        ]

    assert isinstance(events[-1], tuple)
    response, spend = events[-1]
    assert response.output_parsed == StructuredAnswer(value="3.15")
    assert spend == 1.0
    assert requests[0]["tools"][0] == hosted_search
    assert requests[0]["tools"][1]["name"] == "answer"


async def test_stream_forwards_hosted_tool_dicts_and_bills_web_searches(monkeypatch):
    first = _get_chat_chunk(
        tool_calls=[_get_tool_call("answer", '{"question":"hello"}')]
    )
    final = _get_chat_chunk(content="done")
    final.usage = CompletionUsage.model_validate(
        {
            "completion_tokens": 0,
            "prompt_tokens": 0,
            "total_tokens": 0,
            "server_tool_use_details": {"web_search_requests": 2},
        }
    )
    client = MockClient([MockStream([first]), MockStream([final])])
    monkeypatch.setattr("callable_ai.responses.get_client", lambda _model: client)
    hosted_search = {"type": "openrouter:web_search"}

    chunks = [
        chunk
        async for chunk in get_streaming_response(
            ai_model=_get_model(
                provider="openrouter", web_search_cost_usd=10, usd_to_inr_rate=100
            ),
            messages=[{"role": "user", "content": "hello"}],
            tools=[hosted_search, answer],
            reasoning_effort=None,
            prompt_cache_key=SESSION_ID,
        )
    ]

    assert client.chat.completions.calls[0]["tools"][0] == hosted_search
    assert client.chat.completions.calls[0]["tools"][1]["function"]["name"] == "answer"
    assert chunks[-1] == {
        "id": "response-1",
        "model": "test-model",
        "usage": {
            "completion_tokens": 0,
            "prompt_tokens": 0,
            "total_tokens": 0,
            "server_tool_use_details": {"web_search_requests": 2},
        },
        "cost": 2.0,
        "number_of_web_searches": 2,
    }


async def test_response_translates_to_chat_completions_when_responses_api_unsupported():
    requests: list[tuple[str, dict[str, Any]]] = []
    thought_signature = {"google": {"thought_signature": "sig-1"}}

    def respond(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content)
        requests.append((request.url.path, payload))
        if len(requests) == 1:
            message: dict[str, Any] = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "answer",
                            "arguments": '{"question":"hello"}',
                        },
                        "extra_content": thought_signature,
                    }
                ],
            }
            # 300k hidden thinking tokens: total (1.5M) - prompt (1M) - completion (200k).
            usage = {
                "prompt_tokens": 1_000_000,
                "completion_tokens": 200_000,
                "total_tokens": 1_500_000,
            }
        else:
            message = {"role": "assistant", "content": "Done!"}
            usage = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
        return httpx2.Response(
            200,
            json={
                "id": f"chatcmpl-{len(requests)}",
                "object": "chat.completion",
                "created": 0,
                "model": "gemini-4-neon",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": usage,
            },
        )

    model = AIModel(
        name="gemini-4-neon",
        api_key="test",
        provider="google",
        supports_responses_api=False,
        input_tokens_cost_usd=1,
        input_tokens_cached_cost_usd=0.1,
        input_tokens_cache_write_cost_usd=1,
        output_tokens_cost_usd=2,
        output_tokens_reasoning_cost_usd=4,
        usd_to_inr_rate=100,
    )
    history: ResponseInputParam = [
        {"role": "system", "content": "System 1."},
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Look at this."},
                {
                    "type": "input_image",
                    "image_url": "https://example.com/a.png",
                    "detail": "auto",
                },
            ],
        },
        {"role": "system", "content": "System 2."},
    ]

    async with AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        events = [
            event
            async for event in get_response(
                ai_model=model,
                input=history,
                tools=[answer],
                client=client,
                reasoning_effort="low",
                prompt_cache_key=SESSION_ID,
                instructions="Top instruction.",
                max_spend=500,
            )
        ]

    assert isinstance(events[-1], tuple)
    response, spend = events[-1]
    assert response.output_text == "Done!"
    # 1M input ($1) + 200k answer ($0.40) + 300k hidden reasoning ($1.20) = $2.60 = ₹260.
    assert spend == 260.0

    assert [path for path, _ in requests] == [
        "/v1/chat/completions",
        "/v1/chat/completions",
    ]
    first_payload = requests[0][1]
    assert "store" not in first_payload
    assert "prompt_cache_key" not in first_payload
    assert first_payload["reasoning_effort"] == "low"
    assert first_payload["messages"] == [
        {"role": "system", "content": "Top instruction.\n\nSystem 1.\n\nSystem 2."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Look at this."},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "https://example.com/a.png",
                        "detail": "auto",
                    },
                },
            ],
        },
    ]

    # Turn 2 must preserve Gemini's thought_signature on the assistant tool call.
    second_messages = requests[1][1]["messages"]
    assert second_messages[2] == {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "answer", "arguments": '{"question":"hello"}'},
                "extra_content": thought_signature,
            }
        ],
    }
    assert second_messages[3] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": "hello",
    }


async def test_structured_response_translates_to_chat_completions_parse():
    requests: list[tuple[str, dict[str, Any]]] = []
    thought_signature = {"google": {"thought_signature": "sig-2"}}

    def respond(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content)
        requests.append((request.url.path, payload))
        assert payload["response_format"]["type"] == "json_schema"
        if len(requests) == 1:
            message: dict[str, Any] = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "answer",
                            "arguments": '{"question":"hello"}',
                        },
                        "extra_content": thought_signature,
                    }
                ],
            }
        else:
            message = {"role": "assistant", "content": '{"value":"parsed via chat"}'}
        return httpx2.Response(
            200,
            json={
                "id": f"chatcmpl-{len(requests)}",
                "object": "chat.completion",
                "created": 0,
                "model": "gemini-4-neon",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            },
        )

    model = _get_model(
        provider="google", name="gemini-4-neon", supports_responses_api=False
    )
    history: ResponseInputParam = [{"role": "user", "content": "Answer structurally."}]

    async with AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        events = [
            event
            async for event in get_structured_response(
                ai_model=model,
                input=history,
                tools=[answer],
                text_format=StructuredAnswer,
                client=client,
                reasoning_effort="low",
                prompt_cache_key=SESSION_ID,
                instructions="Return JSON.",
            )
        ]

    assert isinstance(events[-1], tuple)
    response, _spend = events[-1]
    assert response.output_parsed == StructuredAnswer(value="parsed via chat")
    assert [path for path, _ in requests] == [
        "/v1/chat/completions",
        "/v1/chat/completions",
    ]
    assert requests[1][1]["messages"][2]["tool_calls"][0]["extra_content"] == (
        thought_signature
    )


async def test_structured_response_chat_completions_raises_for_invalid_json():
    def respond(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "gemini-4-neon",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Not JSON"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    history: ResponseInputParam = [{"role": "user", "content": "Summarize."}]
    model = _get_model(
        provider="google", name="gemini-4-neon", supports_responses_api=False
    )

    async with AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        with pytest.raises(ValidationError):
            async for _ in get_structured_response(
                ai_model=model,
                input=history,
                tools=[],
                text_format=StructuredAnswer,
                client=client,
                reasoning_effort=None,
                prompt_cache_key=SESSION_ID,
            ):
                pass

    assert history == [{"role": "user", "content": "Summarize."}]


async def test_chat_fallback_preserves_openrouter_web_search_billing_and_incomplete_status():
    def respond(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Truncated..."},
                        "finish_reason": "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "server_tool_use_details": {"web_search_requests": 2},
                },
            },
        )

    model = _get_model(
        provider="openrouter",
        web_search_cost_usd=10,
        usd_to_inr_rate=100,
        supports_responses_api=False,
    )

    async with AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        events = [
            event
            async for event in get_response(
                ai_model=model,
                input=[{"role": "user", "content": "Search."}],
                tools=[{"type": "openrouter:web_search"}],
                client=client,
                reasoning_effort=None,
                prompt_cache_key=SESSION_ID,
            )
        ]

    assert isinstance(events[-1], tuple)
    response, spend = events[-1]
    assert spend == 2.0
    assert response.status == "incomplete"
    assert response.incomplete_details is not None
    assert response.incomplete_details.reason == "max_output_tokens"


async def test_chat_fallback_preserves_refusals_in_output_and_history():
    requests: list[dict[str, Any]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            message = {
                "role": "assistant",
                "content": None,
                "refusal": "Cannot help with that.",
            }
        else:
            message = {"role": "assistant", "content": '{"value":"ok"}'}
        return httpx2.Response(
            200,
            json={
                "id": f"chatcmpl-{len(requests)}",
                "object": "chat.completion",
                "created": 0,
                "model": "gemini-4-neon",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            },
        )

    model = _get_model(
        provider="google", name="gemini-4-neon", supports_responses_api=False
    )
    history: ResponseInputParam = [{"role": "user", "content": "Bad request."}]

    async with AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        events = [
            event
            async for event in get_structured_response(
                ai_model=model,
                input=history,
                tools=[],
                text_format=StructuredAnswer,
                client=client,
                reasoning_effort=None,
                prompt_cache_key=SESSION_ID,
            )
        ]
        assert isinstance(events[-1], tuple)
        first_response, _ = events[-1]
        assert first_response.output_parsed is None
        assert len(first_response.output) == 1
        assert first_response.output[0].type == "message"
        assert first_response.output[0].content[0].type == "refusal"
        assert first_response.output[0].content[0].refusal == "Cannot help with that."

        # Sending a follow-up turn preserves the refusal text in assistant history.
        history.append({"role": "user", "content": "Try a safe request instead."})
        follow_up = [
            event
            async for event in get_structured_response(
                ai_model=model,
                input=history,
                tools=[],
                text_format=StructuredAnswer,
                client=client,
                reasoning_effort=None,
                prompt_cache_key=SESSION_ID,
            )
        ]

    assert isinstance(follow_up[-1], tuple)
    second_response, _ = follow_up[-1]
    assert second_response.output_parsed == StructuredAnswer(value="ok")
    assert requests[1]["messages"][1] == {
        "role": "assistant",
        "content": "Cannot help with that.",
    }
