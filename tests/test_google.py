from typing import Any, cast

import pytest
from google.genai import types
from openai.types.responses import (
    ResponseFunctionWebSearch,
    ResponseInputParam,
    ResponseOutputMessage,
)
from pydantic import BaseModel, ValidationError

from callable_ai import AIModel, ToolCallResult, google


class StructuredAnswer(BaseModel):
    value: str


def _get_model(
    *,
    name: str = "gemini-4-neon",
    web_search_cost_usd: float | None = 10,
    usd_to_inr_rate: float = 100,
) -> AIModel:
    return AIModel(
        name=name,
        api_key="test-key",
        provider="google",
        input_tokens_cost_usd=1,
        input_tokens_cached_cost_usd=0.1,
        input_tokens_cache_write_cost_usd=1,
        output_tokens_cost_usd=2,
        output_tokens_reasoning_cost_usd=4,
        web_search_cost_usd=web_search_cost_usd,
        usd_to_inr_rate=usd_to_inr_rate,
    )


def answer(question: str) -> ToolCallResult:
    """Answer a question.

    Args:
        - question: Question to answer.
    """
    return {"content": question}


class MockGoogleModels:
    def __init__(self, responses: list[types.GenerateContentResponse]):
        self.responses = responses.copy()
        self.calls: list[dict[str, Any]] = []

    async def generate_content(self, **kwargs) -> types.GenerateContentResponse:
        self.calls.append(kwargs)
        return self.responses.pop(0)


class MockGoogleClient:
    def __init__(self, responses: list[types.GenerateContentResponse]):
        self.models = MockGoogleModels(responses)
        self.closed = False
        self.aio = type(
            "Aio",
            (),
            {
                "models": self.models,
                "aclose": self._aclose,
            },
        )()

    async def _aclose(self):
        self.closed = True


async def test_google_response_translates_web_search_tools_signatures_and_cost():
    sig_search = b"\x01\x02search"
    sig_resp = b"\x03\x04resp"
    first_google_response = types.GenerateContentResponse(
        response_id="resp-1",
        model_version="gemini-4-neon",
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            thought_signature=sig_search,
                            tool_call=types.ToolCall(
                                id="ws-call-1",
                                tool_type=types.ToolType.GOOGLE_SEARCH_WEB,
                                args={"queries": ["q1", "q2"]},
                            ),
                        ),
                        types.Part(
                            function_call=types.FunctionCall(
                                id="fc-1",
                                name="answer",
                                args={"question": "hello"},
                            )
                        ),
                        types.Part(
                            thought_signature=sig_resp,
                            tool_response=types.ToolResponse(
                                id="ws-call-1",
                                tool_type=types.ToolType.GOOGLE_SEARCH_WEB,
                                response={"results": ["ok"]},
                            ),
                        ),
                    ],
                ),
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=1_000_000,
            cached_content_token_count=500_000,
            candidates_token_count=200_000,
            thoughts_token_count=300_000,
            total_token_count=1_500_000,
        ),
    )
    second_google_response = types.GenerateContentResponse(
        response_id="resp-2",
        model_version="gemini-4-neon",
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(text="internal thought", thought=True),
                        types.Part(text="Final answer."),
                    ],
                ),
                grounding_metadata=types.GroundingMetadata(
                    grounding_chunks=[
                        types.GroundingChunk(
                            web=types.GroundingChunkWeb(
                                uri="https://example.com/doc",
                                title="Example Doc",
                            )
                        )
                    ]
                ),
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=0,
            candidates_token_count=0,
            thoughts_token_count=0,
            total_token_count=0,
        ),
    )

    client = MockGoogleClient([first_google_response, second_google_response])
    history: ResponseInputParam = [
        {"role": "system", "content": "System 1."},
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Search and answer."},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,aGVsbG8=",
                    "detail": "auto",
                },
            ],
        },
        {"role": "system", "content": "System 2."},
    ]

    events = [
        event
        async for event in google.get_response(
            ai_model=_get_model(),
            input=history,
            tools=[{"type": "openrouter:web_search"}, answer],
            client=cast(Any, client),
            reasoning_effort="low",
            instructions="Top instruction.",
            max_spend=500,
        )
    ]

    assert isinstance(events[-1], tuple)
    response, spend = events[-1]
    assert response.output_text == "Final answer."
    # 500k fresh ($0.50) + 500k cached ($0.05) + 200k answer ($0.40) + 300k thinking ($1.20)
    # = $2.15 = ₹215, plus 2 web search queries * ($10 * 100 / 1000) = ₹2 -> ₹217.
    assert spend == pytest.approx(217.0)

    msg = response.output[0]
    assert isinstance(msg, ResponseOutputMessage)
    assert msg.content[0].type == "output_text"
    annotation = msg.content[0].annotations[0]
    assert annotation.type == "url_citation"
    assert annotation.url == "https://example.com/doc"
    assert annotation.title == "Example Doc"

    # Verify Turn 1 config translated web search + callable tool + merged system prompt.
    first_call = client.models.calls[0]
    config = first_call["config"]
    assert config.system_instruction == "Top instruction.\n\nSystem 1.\n\nSystem 2."
    assert config.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert config.tool_config.include_server_side_tool_invocations is True
    assert config.automatic_function_calling.disable is True
    assert config.tools[0].google_search is not None
    assert config.tools[1].function_declarations[0].name == "answer"

    user_parts = first_call["contents"][0].parts
    assert user_parts[0].text == "Search and answer."
    assert user_parts[1].inline_data.mime_type == "image/png"
    assert user_parts[1].inline_data.data == b"hello"

    # Verify Turn 2 replayed thought signatures, server-side search parts, and tool output
    # in the exact original order returned by Gemini.
    second_contents = client.models.calls[1]["contents"]
    model_parts = second_contents[1].parts
    assert model_parts[0].thought_signature == sig_search
    assert model_parts[0].tool_call.id == "ws-call-1"
    assert model_parts[1].function_call.name == "answer"
    assert model_parts[2].thought_signature == sig_resp
    assert model_parts[2].tool_response.id == "ws-call-1"

    tool_response_part = second_contents[2].parts[0]
    assert tool_response_part.function_response.id == "fc-1"
    assert tool_response_part.function_response.name == "answer"
    assert tool_response_part.function_response.response == {"result": "hello"}


async def test_google_response_web_search_only_bills_grounding_queries():
    google_response = types.GenerateContentResponse(
        response_id="resp-1",
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.MAX_TOKENS,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="Partial result.")],
                ),
                grounding_metadata=types.GroundingMetadata(
                    web_search_queries=["latest python release"]
                ),
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=0,
            candidates_token_count=0,
            thoughts_token_count=0,
            total_token_count=0,
        ),
    )
    client = MockGoogleClient([google_response])

    events = [
        event
        async for event in google.get_response(
            ai_model=_get_model(),
            input=[{"role": "user", "content": "Latest python?"}],
            tools=[{"type": "web_search"}],
            client=cast(Any, client),
        )
    ]

    assert isinstance(events[-1], tuple)
    response, spend = events[-1]
    assert spend == 1.0
    assert response.status == "incomplete"
    assert response.incomplete_details is not None
    assert response.incomplete_details.reason == "max_output_tokens"
    assert isinstance(response.output[0], ResponseFunctionWebSearch)
    assert client.models.calls[0]["config"].tool_config is None


async def test_google_structured_response_parses_across_tool_calls():
    first = types.GenerateContentResponse(
        response_id="resp-1",
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id="fc-1",
                                name="answer",
                                args={"question": "hello"},
                            )
                        )
                    ],
                ),
            )
        ],
    )
    second = types.GenerateContentResponse(
        response_id="resp-2",
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text='{"value":"from-gemini"}')],
                ),
            )
        ],
    )
    client = MockGoogleClient([first, second])

    events = [
        event
        async for event in google.get_structured_response(
            ai_model=_get_model(),
            input=[{"role": "user", "content": "Return JSON."}],
            tools=[{"type": "web_search"}, answer],
            text_format=StructuredAnswer,
            client=cast(Any, client),
        )
    ]

    assert isinstance(events[-1], tuple)
    response, _spend = events[-1]
    assert response.output_parsed == StructuredAnswer(value="from-gemini")
    config = client.models.calls[0]["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == StructuredAnswer.model_json_schema()


async def test_google_structured_response_invalid_json_does_not_mutate_input():
    bad_response = types.GenerateContentResponse(
        response_id="resp-1",
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="Not JSON")],
                ),
            )
        ],
    )
    client = MockGoogleClient([bad_response])
    history: ResponseInputParam = [{"role": "user", "content": "Return JSON."}]

    with pytest.raises(ValidationError):
        async for _ in google.get_structured_response(
            ai_model=_get_model(),
            input=history,
            tools=[],
            text_format=StructuredAnswer,
            client=cast(Any, client),
        ):
            pass

    assert history == [{"role": "user", "content": "Return JSON."}]


async def test_google_rejects_unsupported_hosted_tool():
    client = MockGoogleClient([])
    with pytest.raises(ValueError, match="Unsupported Google hosted tool"):
        async for _ in google.get_response(
            ai_model=_get_model(),
            input=[{"role": "user", "content": "hi"}],
            tools=[{"type": "code_interpreter"}],
            client=cast(Any, client),
        ):
            pass


async def test_google_response_unique_fallback_ids_across_tool_turns():
    def tool_a(value: str) -> ToolCallResult:
        """Run tool A.

        Args:
            - value: Input value.
        """
        return {"content": f"a:{value}"}

    def tool_b(value: str) -> ToolCallResult:
        """Run tool B.

        Args:
            - value: Input value.
        """
        return {"content": f"b:{value}"}

    # Both turns omit FunctionCall.id (as Gemini 2.5 does).
    turn1 = types.GenerateContentResponse(
        response_id="resp-1",
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                name="tool_a", args={"value": "1"}
                            )
                        )
                    ],
                ),
            )
        ],
    )
    turn2 = types.GenerateContentResponse(
        response_id="resp-2",
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                name="tool_b", args={"value": "2"}
                            )
                        )
                    ],
                ),
            )
        ],
    )
    turn3 = types.GenerateContentResponse(
        response_id="resp-3",
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model", parts=[types.Part(text="All done.")]
                ),
            )
        ],
    )
    client = MockGoogleClient([turn1, turn2, turn3])

    events = [
        event
        async for event in google.get_response(
            ai_model=_get_model(),
            input=[{"role": "user", "content": "Run A then B."}],
            tools=[tool_a, tool_b],
            client=cast(Any, client),
        )
    ]

    assert isinstance(events[-1], tuple)
    assert events[-1][0].output_text == "All done."
    # Turn 3 must replay both historical tool responses with their original names and id=None.
    third_contents = client.models.calls[2]["contents"]
    first_tool_resp = third_contents[2].parts[0].function_response
    second_tool_resp = third_contents[4].parts[0].function_response
    assert first_tool_resp.name == "tool_a"
    assert first_tool_resp.id is None
    assert first_tool_resp.response == {"result": "a:1"}
    assert second_tool_resp.name == "tool_b"
    assert second_tool_resp.id is None
    assert second_tool_resp.response == {"result": "b:2"}


async def test_google_response_maps_prompt_block_reason_to_content_filter():
    blocked = types.GenerateContentResponse(
        response_id="resp-blocked",
        candidates=[],
        prompt_feedback=types.GenerateContentResponsePromptFeedback(
            block_reason=types.BlockedReason.SAFETY
        ),
    )
    client = MockGoogleClient([blocked])

    events = [
        event
        async for event in google.get_response(
            ai_model=_get_model(),
            input=[{"role": "user", "content": "Blocked prompt."}],
            tools=[],
            client=cast(Any, client),
        )
    ]

    assert isinstance(events[-1], tuple)
    response, _spend = events[-1]
    assert response.status == "incomplete"
    assert response.incomplete_details is not None
    assert response.incomplete_details.reason == "content_filter"


async def test_google_response_sends_tool_output_images_as_multimodal_parts():
    def load_image(path: str) -> ToolCallResult:
        """Load an image file.

        Args:
            - path: Path to the image file.
        """
        return {
            "content": [
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,aGVsbG8=",
                }
            ]
        }

    def load_bundle(name: str) -> ToolCallResult:
        """Load text, an image URL, and a PDF file.

        Args:
            - name: Bundle name.
        """
        return {
            "content": [
                {"type": "input_text", "text": f"Bundle: {name}"},
                {
                    "type": "input_image",
                    "image_url": "https://example.com/chart.webp",
                },
                {
                    "type": "input_file",
                    "file_data": "data:application/pdf;base64,cGRm",
                    "filename": "report.pdf",
                },
            ]
        }

    turn1 = types.GenerateContentResponse(
        response_id="resp-1",
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id="fc-img",
                                name="load_image",
                                args={"path": "blog/assets/pic.png"},
                            )
                        ),
                        types.Part(
                            function_call=types.FunctionCall(
                                id="fc-bundle",
                                name="load_bundle",
                                args={"name": "q4"},
                            )
                        ),
                    ],
                ),
            )
        ],
    )
    turn2 = types.GenerateContentResponse(
        response_id="resp-2",
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model", parts=[types.Part(text="Reviewed both.")]
                ),
            )
        ],
    )
    client = MockGoogleClient([turn1, turn2])

    events = [
        event
        async for event in google.get_response(
            ai_model=_get_model(),
            input=[{"role": "user", "content": "Inspect image and bundle."}],
            tools=[load_image, load_bundle],
            client=cast(Any, client),
        )
    ]

    assert isinstance(events[-1], tuple)
    assert events[-1][0].output_text == "Reviewed both."

    tool_parts = client.models.calls[1]["contents"][2].parts
    img_resp = tool_parts[0].function_response
    assert img_resp.id == "fc-img"
    assert img_resp.name == "load_image"
    assert img_resp.response == {"status": "ok"}
    assert len(img_resp.parts) == 1
    assert img_resp.parts[0].inline_data.mime_type == "image/png"
    assert img_resp.parts[0].inline_data.data == b"hello"

    bundle_resp = tool_parts[1].function_response
    assert bundle_resp.id == "fc-bundle"
    assert bundle_resp.name == "load_bundle"
    assert bundle_resp.response == {"result": "Bundle: q4"}
    assert len(bundle_resp.parts) == 2
    assert bundle_resp.parts[0].file_data.file_uri == "https://example.com/chart.webp"
    assert bundle_resp.parts[0].file_data.mime_type == "image/webp"
    assert bundle_resp.parts[1].inline_data.mime_type == "application/pdf"
    assert bundle_resp.parts[1].inline_data.data == b"pdf"
    assert bundle_resp.parts[1].inline_data.display_name == "report.pdf"


async def test_google_user_message_supports_input_file_and_data_uri_params():
    reply = types.GenerateContentResponse(
        response_id="resp-1",
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model", parts=[types.Part(text="Got both.")]
                ),
            )
        ],
    )
    client = MockGoogleClient([reply])

    events = [
        event
        async for event in google.get_response(
            ai_model=_get_model(),
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;charset=utf-8;base64,aGVsbG8=",
                            "detail": "auto",
                        },
                        {
                            "type": "input_file",
                            "file_data": "data:application/pdf;base64,cGRm",
                            "filename": "doc.pdf",
                        },
                    ],
                }
            ],
            tools=[],
            client=cast(Any, client),
        )
    ]

    assert isinstance(events[-1], tuple)
    assert events[-1][0].output_text == "Got both."
    user_parts = client.models.calls[0]["contents"][0].parts
    assert user_parts[0].inline_data.mime_type == "image/png"
    assert user_parts[0].inline_data.data == b"hello"
    assert user_parts[1].inline_data.mime_type == "application/pdf"
    assert user_parts[1].inline_data.data == b"pdf"
