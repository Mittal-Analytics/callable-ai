from openai.types.responses.response_usage import ResponseUsage

from callable_ai import (
    AIModel,
    get_abs_cost,
    get_client,
    get_model_options,
    parse_responses_usage,
)
from callable_ai.openrouter import OpenRouterCompletionUsage

SESSION_ID = "session-1"


def get_model(provider="openrouter", **kwargs) -> AIModel:
    return AIModel(
        name="provider/model",
        api_key="secret",
        provider=provider,
        base_url="https://openrouter.example/v1",
        extra_headers={
            "HTTP-Referer": "https://example.com",
            "X-Title": "Example AI",
        },
        input_tokens_cost_usd=1,
        input_tokens_cached_cost_usd=0.5,
        input_tokens_cache_write_cost_usd=1.25,
        output_tokens_cost_usd=2,
        output_tokens_reasoning_cost_usd=2,
        **kwargs,
    )


def test_client_uses_model_base_url():
    client = get_client(get_model())

    assert str(client.base_url) == "https://openrouter.example/v1/"
    assert client.api_key == "secret"
    assert "secret" not in repr(get_model())


def test_openrouter_options_use_model_configuration():
    model = get_model(openrouter_providers=["provider/fp8"])

    assert get_model_options(model, "high", prompt_cache_key=SESSION_ID) == {
        "extra_headers": {
            "HTTP-Referer": "https://example.com",
            "X-Title": "Example AI",
        },
        "extra_body": {
            "session_id": SESSION_ID,
            "provider": {"only": ["provider/fp8"]},
            "cache_control": {"type": "ephemeral"},
            "reasoning": {"effort": "high", "summary": "concise"},
        },
    }


def test_extra_headers_are_used_for_any_provider():
    model = get_model(provider="compatible-provider")
    options = get_model_options(model, None, prompt_cache_key=SESSION_ID)

    assert options == {
        "extra_headers": {
            "HTTP-Referer": "https://example.com",
            "X-Title": "Example AI",
        }
    }
    assert options["extra_headers"] is model.extra_headers


def test_cost_uses_model_prices_and_currency_rate():
    model = get_model(usd_to_inr_rate=100)

    assert (
        get_abs_cost(
            {
                "prompt_tokens": 1_000_000,
                "prompt_tokens_details": {"cached_tokens": 500_000},
                "completion_tokens": 1_000_000,
                "completion_tokens_details": {"reasoning_tokens": 250_000},
                "total_tokens": 2_000_000,
            },
            model,
        )
        == 275
    )


def test_responses_usage_handles_missing_token_details():
    usage = ResponseUsage.model_construct(
        input_tokens=100,
        input_tokens_details=None,
        output_tokens=20,
        output_tokens_details=None,
        total_tokens=120,
    )

    assert parse_responses_usage(usage) == {
        "prompt_tokens": 100,
        "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "completion_tokens": 20,
        "completion_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 120,
    }


def test_cost_bills_cache_writes_at_their_own_price():
    usage: OpenRouterCompletionUsage = {
        "prompt_tokens": 1_000_000,
        "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 400_000},
        "completion_tokens": 0,
        "total_tokens": 1_000_000,
    }
    # 600k fresh tokens at $1 and 400k writes at $1.25 per million.
    assert get_abs_cost(usage, get_model(usd_to_inr_rate=100)) == 110


def test_responses_usage_reads_openrouter_cache_writes():
    usage = ResponseUsage.model_validate(
        {
            "input_tokens": 14415,
            "input_tokens_details": {"cache_write_tokens": 14411, "cached_tokens": 0},
            "output_tokens": 4,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 14419,
        }
    )

    assert parse_responses_usage(usage)["prompt_tokens_details"] == {
        "cached_tokens": 0,
        "cache_write_tokens": 14411,
    }


def test_cost_bills_web_searches_and_ignores_missing_price():
    usage: OpenRouterCompletionUsage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }

    priced_model = get_model(web_search_cost_usd=10, usd_to_inr_rate=100)
    assert get_abs_cost(usage, priced_model, number_of_web_searches=2) == 2.0

    unpriced_model = get_model(web_search_cost_usd=None, usd_to_inr_rate=100)
    assert get_abs_cost(usage, unpriced_model, number_of_web_searches=2) == 0
