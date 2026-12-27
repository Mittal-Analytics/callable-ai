# Changelog

## 0.2.4 - 2026-12-27

### Fixed

- Extracted `input_image` and `input_file` items in `function_call_output` into Gemini multimodal `FunctionResponsePart` payloads in `callable_ai.google` instead of serializing raw base64 text inside the JSON response.
- Applied `AI_RESPONSE_TIMEOUT_SECONDS` and `model.extra_headers` via `HttpOptions` in `google.get_client`, and built static request config before creating the client to avoid leaking clients on invalid config.

### Added

- Added `input_file` support (and data-URI parameter handling such as `;charset=utf-8`) for `role="user"` messages in `callable_ai.google`.

### Changed

- Shared tool-call execution loop across `responses.py` and `google.py`, and widened `ToolCallResult["content"]` to accept structured multimodal output lists.

## 0.2.3 - 2026-12-27

### Added

- Added `callable_ai.google` (`google.get_client`, `google.get_response`, `google.get_structured_response`) backed by `google-genai` while accepting and returning OpenAI Responses API types, with automatic web-search tool translation, grounding citations, `thought_signature` preservation, prompt safety-block mapping, and thinking + search costing.

## 0.2.2 - 2026-12-20

### Added

- Allowed provider-hosted cloud tool dicts (e.g. `{"type": "web_search"}`, `{"type": "openrouter:web_search"}`) alongside Python callables in `tools` via the exported `Tool` type.
- Wired up `number_of_web_searches` billing in `get_response`, `get_structured_response`, and `get_streaming_response` (using OpenRouter's `server_tool_use_details.web_search_requests` and OpenAI's `web_search_call` items).

### Fixed

- Guarded `get_abs_cost` when `number_of_web_searches` is non-zero and `AIModel.web_search_cost_usd` is `None`.

## 0.2.1 - 2026-12-19

### Added

- Added optional `instructions` parameter to `get_response` and `get_structured_response`, forwarded across tool-call follow-ups and structured-output retries.
- Documented provider behavior for `instructions` and multiple `role="system"` messages in `README.md`.

## 0.2.0 - 2026-10-08

### Breaking

- `AIModel.input_tokens_cache_write_cost_usd` is now required. Anthropic and OpenAI GPT-5.6+ bill cache writes at 1.25x input; use the input price for providers without a write premium.

### Changed

- Enabled OpenRouter's automatic prompt caching on all requests. Anthropic models only cache marked prompts, so tool-call turns now reread history at the cached input price.
- Costing bills OpenRouter's `cache_write_tokens` at the cache-write price, on both APIs.

## 0.1.10 - 2026-09-17

### Changed

- Required OpenAI SDK 3.14.1 or newer (below 4), using HTTPX2 and the operating-system certificate store.
- Replaced private parsing helpers with the official `responses.parse`, which skips explicitly marked commentary.
- Structured-output validation errors now occur before the failed response is appended to history.

## 0.1.9 - 2026-09-17

### Fixed

- Deferred structured-response parsing until tool calls finish, allowing plain-text commentary on tool turns.
- Retained model output in history when structured-output validation fails, allowing corrective follow-ups.

## 0.1.8 - 2026-09-04

### Fixed

- Emitted only the final cumulative usage reported by streaming providers.

## 0.1.7 - 2026-09-04

### Fixed

- Preserved OpenRouter Gemini signature-only reasoning details without emitting malformed text events.
- Removed unsupported request fields from Google OpenAI-compatible streaming calls.

## 0.1.6 - 2026-09-01

### Changed

- Replaced the streaming `user` argument with a required `prompt_cache_key` across all response entry points.
- Reused `prompt_cache_key` as the OpenRouter session ID for sticky provider routing across tool-call follow-ups.
- Removed the OpenRouter `middle-out` message transform.

## 0.1.5 - 2026-09-01

### Changed

- Renamed the distribution from `mittal-ai` to `callable-ai`.
- Renamed the Python package from `mittal_ai` to `callable_ai`.

## 0.1.4 - 2026-09-01

### Added

- Added typed callable tools that may return directly, await a result, or stream progress events.
- Added normalized tool-call events for streaming responses.

### Changed

- Tool calls now run concurrently while forwarding progress events.
- Interrupted responses now cancel running tools and repair their message history.
- Removed the Django and `dj-evals` runtime dependencies.

## 0.1.3 - 2026-08-21

### Fixed

- Preserved nested argument details when parsing multiline tool docstrings.

## 0.1.2 - 2026-08-21

### Changed

- Lowered the minimum supported Django version to 5.1 and removed the upper bound.
- Updated the pre-commit hooks.

## 0.1.1 - 2026-08-21

### Added

- Added trusted publishing through GitHub Actions.
- Documented the PyPI release process.
