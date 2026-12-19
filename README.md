# callable-ai

A callable-first AI harness from Mittal Analytics. Install it as `callable-ai`
and import it as `callable_ai`. It provides:

- streaming, non-streaming and structured LLM responses;
- tool-call handling, reusable tool helpers and message-history repair;
- token-cost calculation;
- OpenRouter routing and provider preferences;
- compatibility fixes for Chinese models; and
- `dj-evals` events for model requests and tool calls.

The application keeps its API keys. The model declares which provider and base URL
the harness should use:

```python
from callable_ai import AIModel, get_client, get_structured_response
from pydantic import BaseModel


class Summary(BaseModel):
    text: str


conversation_id = "session-1"
model = AIModel(
    name="openai/gpt-5.4",
    api_key="...",
    provider="openrouter",
    base_url="https://openrouter.ai/api/v1",
    input_tokens_cost_usd=2.5,
    input_tokens_cached_cost_usd=0.25,
    input_tokens_cache_write_cost_usd=2.5,
    output_tokens_cost_usd=15,
    output_tokens_reasoning_cost_usd=15,
)

async with get_client(model) as client:
    async for event in get_structured_response(
        client=client,
        ai_model=model,
        input=[{"role": "user", "content": "Summarise this."}],
        tools=[],
        text_format=Summary,
        reasoning_effort="low",
        prompt_cache_key=conversation_id,
    ):
        print(event)
```

`get_response`, `get_streaming_response` and `get_structured_response` reuse the
required `prompt_cache_key` for tool-call follow-ups and OpenRouter routing.

## Tool helpers

Use `format_docstring` to customize a reusable tool description and
`partial_with_doc` to bind arguments that should not be exposed to the model:

```python
from callable_ai import (
    ToolCallResult,
    format_docstring,
    get_streaming_response,
    partial_with_doc,
)


@format_docstring(entity="company")
def answer_question(_company_id: int, question: str) -> ToolCallResult:
    """Answer a question about a {entity}.

    Args:
        - question: Question asked by the user.
    """
    return {"content": f"{_company_id}: {question}"}


company_tool = partial_with_doc(answer_question, _company_id=123)
conversation_id = "session-1"

async for event in get_streaming_response(
    prompt_cache_key=conversation_id,
    ai_model=model,
    messages=[{"role": "user", "content": "What changed?"}],
    tools=[company_tool],
    reasoning_effort="low",
):
    print(event)
```

`company_tool` exposes only `question`; its bound company ID stays private. Tools
return `ToolCallResult`; async generators may yield `EvalEvent` updates first.

## Instructions and system messages

`get_response` and `get_structured_response` accept an optional `instructions`
string in addition to `input`, and forward it on every tool-call follow-up and
retry.

To verify how providers handle `instructions` alongside multiple
`role="system"` messages, each model was tested with the following yellow-balls
probe (every subset of `{1, 5, 7, 11}` has a unique sum: all four = `24`,
both system messages + user = `13`, `instructions` + user = `16`, last system
only + user = `12`):

```text
instructions: We put 11 yellow balls in the bag.
system:       We have put 3 red balls, 2 blue balls, and 1 yellow ball in the bag.
user:         We put 5 yellow balls in the bag. How many yellow balls are in the bag in total? Add up all yellow balls from every message and reply with just the breakdown and total.
system:       We add 7 more yellow balls in the bag.
```

| Provider (model tested) | Multiple `role="system"` | `instructions` | `instructions` + `system` messages | Answer (observed breakdown) |
| --- | --- | --- | --- | --- |
| OpenAI direct (`gpt-6.3-astra`) | Yes (`13`) | Yes (`16`) | Yes (prepended) | `24` (`11 + 1 + 5 + 7`) |
| OpenAI via OpenRouter (`openai/gpt-6.3-astra`) | Yes (`13`) | Yes (`16`) | Yes (prepended) | `24` (`11 + 1 + 5 + 7`) |
| Meta via OpenRouter (`meta/muse-glimmer-1.5`) | Yes (`13`) | Yes (`16`) | Yes (prepended) | `24` (`11 + 1 + 5 + 7`) |
| Anthropic via OpenRouter (`anthropic/claude-sonnet-5.5`) | Yes (`13`) | Yes (`16`) | Yes (prepended) | `24` (`11 + 1 + 5 + 7`) |
| DeepSeek via OpenRouter (`deepseek/deepseek-v4.1-flash`) | Yes (`13`) | Yes (`16`) | Yes (prepended) | `24` (`11 + 1 + 5 + 7`) |
| xAI Grok via OpenRouter (`x-ai/grok-4.7`) | Yes (`13`) | Yes (`16`) | Yes (prepended) | `24` (`11 + 1 + 5 + 7`) |
| MiniMax via OpenRouter (`minimax/minimax-m4`) | Yes (`13`) | Yes (`16`) | Yes (prepended) | `24` (`11 + 1 + 5 + 7`) |
| Gemini via OpenRouter (`google/gemini-4-hydrogen`) | Yes (`13`, hoisted) | Yes (`16`) | Yes (hoisted before `user`) | `24` (`11 + 1 + 7 + 5`) |
| Gemini direct (`gemini-4-neon`, OpenAI-compat) | No (`12` via `/chat/completions`, keeps last `system` only) | No (`404` on `/responses`) | No (`404` on `/responses`) | `12` (`7 + 5` on `/chat/completions`) |

Notes:

- OpenAI, Meta, Anthropic (`claude-sonnet-5.5`), DeepSeek, xAI Grok and MiniMax
  (`minimax-m4`) preserve the interleaved order (`instructions` → first
  `system` → `user` → second `system`).
- Gemini on OpenRouter (`google/gemini-4-hydrogen`) keeps every message, but
  hoists `instructions` and all `role="system"` messages ahead of `user`
  (`11 → 1 → 7 → 5`).
- Google's direct OpenAI-compatible endpoint
  (`https://generativelanguage.googleapis.com/v1beta/openai/`) does not expose
  the `/responses` endpoint (`404`), and on `/chat/completions` it overwrites
  earlier `role="system"` messages with the last one (dropping the `1` yellow
  ball and returning `7 + 5 = 12`, both when interleaved and when consecutive).

### Multi-turn chronology

Appending Turn 1's assistant answer (`24`) to `input` and sending a Turn 2
follow-up with a new `instructions` value and a new `role="system"` message:

```text
instructions: Added 30 yellow balls in the bag.
user:         Added 1 more yellow ball. How many yellow balls are there now? Also, did your previous answer surprise you or do you want to update it? Explain briefly.
system:       Added 20 more yellow balls in the bag.
```

If all messages were kept chronologically, the total would be `75`
(`11 + 1 + 5 + 7 + 1 + 20 + 30`). Instead, every tested model answered **`64`**
(`30 + 1 + 5 + 7 + 1 + 20`) and treated its own Turn 1 answer (`24`) as an error:

| Provider (model tested) | Context order seen on Turn 2 | Turn 2 answer |
| --- | --- | --- |
| OpenAI direct (`gpt-6.3-astra`) | `instr(30)` → `sys(1)` → `user(5)` → `sys(7)` → `asst(24)` → `user(1)` → `sys(20)` | `64` |
| OpenAI via OpenRouter (`openai/gpt-6.3-astra`) | `instr(30)` → `sys(1)` → `user(5)` → `sys(7)` → `asst(24)` → `user(1)` → `sys(20)` | `64` |
| Meta via OpenRouter (`meta/muse-glimmer-1.5`) | `instr(30)` → `sys(1)` → `user(5)` → `sys(7)` → `asst(24)` → `user(1)` → `sys(20)` | `64` |
| Anthropic via OpenRouter (`anthropic/claude-sonnet-5.5`) | `instr(30)` → `sys(1)` → `user(5)` → `sys(7)` → `asst(24)` → `user(1)` → `sys(20)` | `64` |
| DeepSeek via OpenRouter (`deepseek/deepseek-v4.1-flash`) | `instr(30)` → `sys(1)` → `user(5)` → `sys(7)` → `asst(24)` → `user(1)` → `sys(20)` | `64` |
| xAI Grok via OpenRouter (`x-ai/grok-4.7`) | `instr(30)` → `sys(1)` → `user(5)` → `sys(7)` → `asst(24)` → `user(1)` → `sys(20)` | `64` |
| MiniMax via OpenRouter (`minimax/minimax-m4`) | `instr(30)` → `sys(1)` → `user(5)` → `sys(7)` → `asst(24)` → `user(1)` → `sys(20)` | `64` |
| Gemini via OpenRouter (`google/gemini-4-hydrogen`) | `instr(30)` → `sys(1)` → `sys(7)` → `sys(20)` → `user(5)` → `asst(24)` → `user(1)` | `64` |

Practical guidance:

- **`instructions` is ephemeral and always at position 0:** changing it on a
  later turn replaces the previous turn's `instructions` before Turn 1 (causing
  models to think earlier answers referencing the old `instructions` were
  hallucinated) and invalidates the prompt-cache prefix. Use `instructions` for
  a stable global system prompt, or when intentionally swapping the global
  prompt without mutating `input`.
- **Mid-conversation `role="system"` is provider-dependent:** OpenAI, Meta,
  Anthropic (`claude-sonnet-5.5`), DeepSeek, xAI Grok and MiniMax (`minimax-m4`)
  keep Turn 2's `system` message in chronological order, whereas Gemini on
  OpenRouter (`google/gemini-4-hydrogen`) hoists it ahead of Turn 1's `user`
  message (which also invalidates the prefix cache).
- For chronological mid-conversation updates that behave consistently and
  preserve prompt caching across all providers, use `role="user"` messages or
  tool outputs.

## Publishing a new version

The [release workflow](.github/workflows/release.yml) publishes version tags to
PyPI using trusted publishing. Configure `callable-ai` as a trusted publisher on
PyPI before its first release. From a clean working tree, publish the next patch
release with:

```bash
uv version --bump patch
version=$(uv version --short)

uv run pytest
uv run pre-commit run --all-files

git add pyproject.toml uv.lock
git commit -m "Release version $version"
git tag -a "v$version" -m "v$version"
git push origin main "v$version"
```

The tag must match the version in `pyproject.toml`, with a `v` prefix. Use
`--bump minor` or `--bump major` when appropriate. PyPI versions are immutable,
so every release needs a new version.
