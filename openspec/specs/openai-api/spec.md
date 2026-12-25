# openai-api Specification

## Purpose

Defines the OpenAI-compatible HTTP endpoints, request/response translations, model naming rules, thinking-summary normalization, and backend routing contracts exposed by `Vertext-AI-Proxy`.

## Requirements

### Requirement: Explicit Google Model Identifiers and Normalization
The proxy SHALL normalize unprefixed Google model names with a `google/` prefix when `proxy.auto_prefix_model` is enabled, and SHALL NOT silently rewrite OpenAI proprietary model aliases to Google models on extended endpoints.

#### Scenario: Model identifier prefix normalization
- **WHEN** a client submits an unprefixed Google model identifier (such as `gemini-3.8-flash`, `learnlm-*`, or `imagen-*`) with `auto_prefix_model` enabled
- **THEN** the proxy normalizes it to `google/<model>` before forwarding upstream

#### Scenario: Vendor-prefixed identifier preserved
- **WHEN** a client submits an identifier already containing `/` (such as `google/gemini-3.8-flash` or `meta/llama-3`)
- **THEN** the proxy preserves the identifier unchanged

#### Scenario: OpenAI proprietary alias not rewritten
- **WHEN** a client supplies an OpenAI proprietary model alias such as `whisper-1`, `tts-1`, or `dall-e-3` to `/v1/images/*` or `/v1/audio/*`
- **THEN** the proxy does not silently rewrite it to a hardcoded Google model alias

### Requirement: Thinking Summary Mode Configuration
The proxy SHALL support `proxy.thinking_summary_mode` accepting `"off"`, `"stream"` (default), or `"all"` to control automatic thinking-summary enablement only for supported Gemini thinking models without overriding explicit client settings.

#### Scenario: Default stream-only automatic enablement
- **WHEN** `proxy.thinking_summary_mode` is `"stream"` (or omitted) and the client does not specify explicit thinking-summary settings
- **THEN** the proxy enables thinking summaries automatically on streaming requests for supported Gemini thinking models, and omits automatic injection on non-streaming requests

#### Scenario: Off and all modes
- **WHEN** `proxy.thinking_summary_mode` is `"off"` or `"all"`
- **THEN** `"off"` disables automatic injection for all requests, while `"all"` enables it for both streaming and non-streaming requests on supported models

#### Scenario: Respect explicit client settings and non-thinking models
- **WHEN** a client explicitly configures thinking summaries (e.g., `reasoning.summary` or upstream thinking config) or targets a non-thinking model (such as `gemini-1.*`, non-thinking `gemini-2.0-*`, embedding, image, TTS, audio, or live models)
- **THEN** the proxy preserves explicit client preferences and does not inject automatic thinking-summary flags onto unsupported models

### Requirement: Model Listing and Single-Model Retrieval
The proxy SHALL expose `GET /v1/models` and `GET /v1/models/{model}` backed by Vertex AI's regional PublisherModel API with pagination, 1-hour in-memory caching, error logging, and configuration fallback.

#### Scenario: Query regional model list with pagination
- **WHEN** an authorized client calls `GET /v1/models`
- **THEN** the proxy queries the PublisherModel endpoint matching `gcp.location`, follows `nextPageToken` pagination (`pageSize=100`, up to 20 pages), merges configured models, caches the result for 1 hour, and emits both short and `google/`-prefixed OpenAI `model` objects

#### Scenario: Upstream model listing failure falls back to config
- **WHEN** the upstream PublisherModel API returns a non-200 status or raises an error
- **THEN** the proxy logs the HTTP status and extracted upstream error message and falls back to `proxy.models` (or stops pagination on subsequent pages)

#### Scenario: Retrieve a single model by identifier
- **WHEN** an authorized client calls `GET /v1/models/{model}` using either an unprefixed or `google/`-prefixed identifier present in the catalog
- **THEN** the proxy returns HTTP 200 with that single OpenAI `model` object

#### Scenario: Retrieve a non-existent model
- **WHEN** an authorized client calls `GET /v1/models/{model}` for an identifier absent from the catalog
- **THEN** the proxy returns HTTP 404 Not Found with an OpenAI-compatible error payload (`code: "model_not_found"`)

### Requirement: Chat Completions Proxying and Reasoning Normalization
The proxy SHALL expose `POST /v1/chat/completions` forwarding requests to Vertex AI's OpenAI-compatible endpoint with real-time SSE streaming and normalizing upstream thought content into standard `reasoning_content`.

#### Scenario: Forward non-streaming and streaming chat completions
- **WHEN** an authorized client sends `POST /v1/chat/completions` with `stream` omitted, `false`, or `true`
- **THEN** the proxy normalizes the model prefix, injects the GCP OAuth Bearer token, and forwards the response (streaming SSE chunks in real time when `stream` is `true`)

#### Scenario: Normalize streaming Google thought deltas
- **WHEN** a streaming SSE chunk carries `extra_content.google.thought: true` on `choice.delta` with string `content`
- **THEN** the proxy moves that text out of `delta.content` and appends it to `delta.reasoning_content`

#### Scenario: Normalize non-streaming thought markers and think blocks
- **WHEN** a non-streaming response message lacks `reasoning_content` and either starts with a `<think>...</think>` block or carries `extra_content.google.thought: true`
- **THEN** the proxy extracts the reasoning text into `message.reasoning_content` and strips it from `message.content`

### Requirement: Embeddings Proxying and Schema Translation
The proxy SHALL expose `POST /v1/embeddings` translating OpenAI embedding payloads (including optional `dimensions` and `encoding_format`) to Vertex AI `:predict` or `:embedContent`/`:batchEmbedContents`, returning float arrays or little-endian IEEE 754 `float32` Base64 strings.

#### Scenario: Single and batch traditional model embeddings
- **WHEN** an authorized client calls `POST /v1/embeddings` with a traditional model (e.g., `text-embedding-004` or `gemini-embedding-001`) and a string or list `input`
- **THEN** the proxy maps each item to a prediction instance for `:predict`, forwards optional `dimensions` as `parameters.outputDimensionality`, and returns OpenAI embedding objects preserving input indices

#### Scenario: Gemini multimodal embedding single and batch generation
- **WHEN** an authorized client calls `POST /v1/embeddings` with `gemini-embedding-2` (with or without `google/` prefix) and optional `dimensions`
- **THEN** the proxy routes single input to `:embedContent` and list input to `:batchEmbedContents` with `outputDimensionality` when specified, returning embeddings preserving input order

#### Scenario: Base64 and default float encoding formats
- **WHEN** `encoding_format` is `"base64"`
- **THEN** the proxy packs each returned vector as little-endian IEEE 754 `float32` bytes (`<Nf`) and Base64-encodes it into `data[i].embedding`; when omitted or `"float"`, it returns JSON float arrays

#### Scenario: Invalid input or encoding_format rejected
- **WHEN** a client sends an empty string, empty array `input`, or unsupported `encoding_format` (e.g., `"int8"` or `"hex"`)
- **THEN** the proxy rejects the request with HTTP 400 Bad Request and an OpenAI-compatible `invalid_request_error` payload

### Requirement: Responses API Creation, Streaming, and Thought Signature Replay
The proxy SHALL expose `POST /v1/responses` translating OpenAI Responses requests (text, multimodal, instructions, function tools, reasoning, structured output) to Vertex AI Interactions API or `:generateContent`/`:streamGenerateContent`, including multi-turn `step_list` encoding and `thought_signature` preservation.

#### Scenario: Non-streaming and streaming response creation
- **WHEN** an authorized client sends `POST /v1/responses` with a valid Google model and `stream` omitted, `false`, or `true`
- **THEN** the proxy invokes the active backend and returns HTTP 200 with a standard OpenAI `response` object or semantic SSE event stream (`response.created`, `response.in_progress`, `response.output_item.added`, `response.content_part.added`, `response.output_text.delta`, `response.output_text.done`, `response.content_part.done`, `response.output_item.done`, `response.completed`)

#### Scenario: Function tools and multi-turn Interactions step_list encoding
- **WHEN** an authorized client provides `function` tools or replays multi-turn history containing messages, `function_call`, or `function_call_output` items
- **THEN** the proxy translates them to the active backend format (`tools` + `function_result` inside an Interactions `step_list` containing `user_input`/`model_output` steps for multi-turn Interactions requests, or `functionDeclarations` + `functionResponse` for `:generateContent`)

#### Scenario: Preserve and replay thought_signature for stateless tool calls
- **WHEN** a model emits a `function_call` alongside a thinking signature (`thought.signature` / SSE `thought_signature` delta in Interactions API, or `thoughtSignature` in `:generateContent`, including on `thought: true` parts) and the client replays `function_call` + `function_call_output` items in a subsequent stateless request
- **THEN** the proxy extracts and caches the signature per `call_id` (scoped within a single turn, resetting on `function_result`/`user_input` boundaries and unsigned `thought` steps), replays it on the next turn (sharing `reasoning.encrypted_content` across contiguous parallel `function_call` items and recovering missing signatures via `GET /interactions/{previous_response_id}` when available), and falls back to `skip_thought_signature_validator` when uncached

#### Scenario: Invalid or empty Responses input handling
- **WHEN** an authorized client sends `POST /v1/responses` with missing `model` or empty/invalid `input`
- **THEN** the proxy rejects the request with HTTP 400 Bad Request and an OpenAI-compatible error payload

### Requirement: Configurable Responses Backend Routing with Vertex AI Interactions API
The proxy SHALL support `proxy.responses_backend` accepting `"auto"` (default), `"interactions"`, or `"local"` to route `/v1/responses` between Vertex AI's native Interactions API (`/v1beta1/projects/{project}/locations/{location}/interactions`) and the local `:generateContent` + in-memory store backend.

#### Scenario: Interactions backend creates and chains server-side state
- **WHEN** `proxy.responses_backend` is `"interactions"` or `"auto"` (with `aiplatform.interactions.*` permissions) and a client chains requests with `previous_response_id`
- **THEN** the proxy sends only the incremental `input` with `previous_interaction_id` to Vertex AI `POST /interactions`

#### Scenario: Interactions streaming response ID behavior for store false versus store true
- **WHEN** a streaming `POST /v1/responses` request is routed to Vertex AI Interactions API
- **THEN** if `store` is `false` and upstream lifecycle SSE events (`interaction.created`, `interaction.status_update`, `interaction.completed`) emit empty `id: ""` / `interaction_id: ""`, the proxy retains a local placeholder `int_*` identifier (not persisted upstream and unusable with `previous_response_id` or `GET /v1/responses/{id}`); when `store` is `true`, the proxy adopts and returns the real upstream Interaction ID (e.g., `v1_*`)

#### Scenario: Interactions backend delegates retrieve, delete, and cancel upstream
- **WHEN** a client calls `GET`, `DELETE`, or `POST .../cancel` on `/v1/responses/{response_id}` for an upstream Interactions ID
- **THEN** the proxy forwards the corresponding `/interactions/{id}` request to Vertex AI and translates the result (or returns OpenAI 404 when not found)

#### Scenario: Auto mode falls back on HTTP 403 with cooldown
- **WHEN** `proxy.responses_backend` is `"auto"` and Vertex AI `POST /interactions` responds with HTTP 403
- **THEN** the proxy logs a warning, enters a soft cooldown (default `300s`), and transparently serves requests via the local `:generateContent` + in-memory store backend

#### Scenario: Auto mode routes local IDs and unsupported models directly to local backend
- **WHEN** `proxy.responses_backend` is `"auto"` and either `response_id`/`previous_response_id` matches a local `resp_*` record or (without an upstream `previous_response_id`) the model matches built-in legacy models (`gemini-2.5-*`, `gemini-2.0-*`, `gemini-1.5-*`, `gemini-3-flash-preview`, `gemini-3-pro-preview`) or `proxy.interactions_unsupported_models` (exact or trailing `*` prefix)
- **THEN** the proxy routes directly to the local `:generateContent` / `:streamGenerateContent` + in-memory store backend without calling `/interactions`

#### Scenario: Explicit interactions and local modes
- **WHEN** `proxy.responses_backend` is `"interactions"` and Vertex AI returns HTTP 403
- **THEN** the proxy surfaces HTTP 403 without fallback; when set to `"local"`, it handles all `/v1/responses` operations exclusively via `:generateContent` + in-memory store

### Requirement: Responses API Bounded In-Memory State Management
The proxy SHALL maintain a bounded LRU+TTL in-memory store for local Responses records (when `store` is not `false`) to support `previous_response_id`, `GET`, `DELETE`, and `POST .../cancel` without external databases.

#### Scenario: Multi-turn continuation and missing previous_response_id
- **WHEN** a client passes an existing local `previous_response_id`
- **THEN** the proxy reconstructs prior history and appends new input; if the ID is missing or expired, it returns HTTP 404 with an OpenAI-compatible error payload

#### Scenario: Retrieve, delete, and cancel stored or in-flight responses
- **WHEN** a client calls `GET`, `DELETE`, or `POST .../cancel` on a local response ID
- **THEN** `GET` returns the stored object, `DELETE` removes it and returns `{"id": "<response_id>", "object": "response.deleted", "deleted": true}`, and `cancel` signals cancellation and returns `status: "cancelled"`

#### Scenario: Opt out of response storage
- **WHEN** a client sends `POST /v1/responses` with `"store": false`
- **THEN** the proxy skips persisting the record in the local store and subsequent `GET /v1/responses/{response_id}` returns HTTP 404

### Requirement: Image Generation and Editing Translation
The proxy SHALL expose `POST /v1/images/generations` and `POST /v1/images/edits`, routing `imagen-*` models to `:predict` and `gemini-*` image models to `:generateContent` without blocking `response_format` values.

#### Scenario: Imagen and Gemini image generation
- **WHEN** an authorized client sends `POST /v1/images/generations` with an `imagen-*` or `gemini-*` image model and non-empty `prompt`
- **THEN** the proxy routes `imagen-*` to `:predict` and `gemini-*` to `:generateContent`, returning HTTP 200 with `{"created": <ts>, "data": [{"b64_json": "..."}]}`

#### Scenario: Image editing via multipart upload and no format blocking
- **WHEN** an authorized client uploads `image`, `prompt`, `model`, and optional `mask` via `multipart/form-data` to `POST /v1/images/edits` (with any `response_format` value on either image endpoint)
- **THEN** the proxy does not reject based on `response_format` and returns edited images produced by the corresponding Vertex AI endpoint

### Requirement: Audio Speech, Transcription, and Translation Adaptation
The proxy SHALL expose `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`, and `POST /v1/audio/translations` backed by Vertex AI Gemini `:generateContent` without external transcoding binaries or `response_format` blocking.

#### Scenario: Audio speech passthrough and stdlib WAV/PCM conversion
- **WHEN** an authorized client calls `POST /v1/audio/speech` with a Google TTS model, `input`, `voice`, and any `response_format`
- **THEN** the proxy passes through upstream audio bytes and `Content-Type` by default, converting between `audio/L16` PCM and `audio/wav` via Python's stdlib when `"wav"` or `"pcm"` conversion is explicitly needed

#### Scenario: Audio transcription and translation
- **WHEN** an authorized client uploads an audio `file` and Google model to `/v1/audio/transcriptions` or `/v1/audio/translations` (supporting `json`, `text`, `verbose_json`, `srt`, `vtt`)
- **THEN** the proxy encodes audio inline for Gemini `:generateContent` and returns the transcription or English translation; empty files are rejected with HTTP 400
