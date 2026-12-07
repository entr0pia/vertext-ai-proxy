# Proposal

## Why

The OpenAI Embeddings API supports `encoding_format: "base64"`, which encodes float32 embedding vectors as compact Base64 strings to reduce payload size and match clients that explicitly request or parse Base64 embeddings. Google Vertex AI / Gemini native embedding endpoints (`:predict` and `:embedContent`) only return raw JSON float arrays (`values: list[float]`) and do not natively support Base64 output. Currently, `Vertext-AI-Proxy` accepts `encoding_format` in `EmbeddingRequest` but ignores it and always returns `list[float]`, causing protocol mismatch for clients explicitly requesting `"base64"`.

## What Changes

- Update `EmbeddingObject.embedding` schema in `schemas/embeddings.py` to support `list[float] | str` so OpenAI-compatible responses can serialize either float arrays (`encoding_format="float"`) or Base64 strings (`encoding_format="base64"`).
- Implement proxy-side IEEE 754 little-endian `float32` Base64 encoding in `EmbeddingService` when `request.encoding_format == "base64"`, applying consistently across both traditional `:predict` models (e.g. `text-embedding-004`, `gemini-embedding-001`) and Gemini `:embedContent` models (e.g. `gemini-embedding-2`).
- Keep `encoding_format="float"` (the schema default when omitted) returning `list[float]` unchanged, and reject unsupported `encoding_format` values with HTTP 400 (`invalid_request_error`).
- Add unit, SDK compatibility (accounting for `openai` Python SDK's implicit Base64 request and `float32` decoding precision), and live E2E tests covering both `float` and `base64` formats.

## Capabilities

### New Capabilities
<!-- None: this change extends the existing OpenAI embeddings proxy capability. -->

### Modified Capabilities
- `openai-proxy`: Extend the `Embeddings Proxying and Schema Translation` requirement so `POST /v1/embeddings` honors `encoding_format: "base64"` by encoding upstream float vectors into little-endian IEEE 754 float32 Base64 strings across both `:predict` and `:embedContent` backends, while preserving `"float"` as default and rejecting invalid values.

## Impact

- **Code**:
  - `src/vertext_ai_proxy/schemas/embeddings.py` (`EmbeddingObject.embedding` union type)
  - `src/vertext_ai_proxy/services/embedding_service.py` (helper to encode `list[float]` -> Base64 `str` using stdlib `struct` and `base64`, applied to both `_create_predict_embeddings` and `_create_gemini_embeddings`)
- **Tests**:
  - `tests/test_embeddings.py` (unit/route tests for `encoding_format="base64"`, `"float"`, invalid values, batch + dimensions)
  - `tests/test_openai_sdk_compat.py` (update default SDK test assertion to float32 `pytest.approx` and add explicit `encoding_format="base64"` & `"float"` assertions)
  - Live E2E test with official `openai.OpenAI` SDK against running proxy
- **Dependencies**: None (uses Python standard library `struct` and `base64` only).
