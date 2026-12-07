# Design

## Context

See [proposal.md](proposal.md) for motivation. Currently:
- `EmbeddingRequest` in `src/vertext_ai_proxy/schemas/embeddings.py` already validates `encoding_format: Literal["float", "base64"] = "float"`.
- `EmbeddingObject.embedding` is strictly typed as `list[float]`.
- `EmbeddingService` in `src/vertext_ai_proxy/services/embedding_service.py` has two upstream paths (`_create_predict_embeddings` for `:predict` and `_create_gemini_embeddings` for `:embedContent`), both returning raw `list[float]` values regardless of `request.encoding_format`.
- Upstream Vertex AI / Gemini embedding APIs only return JSON float arrays (`values: list[float]`) and do not accept an encoding format parameter.

## Goals / Non-Goals

**Goals:**
- Encode upstream `list[float]` vectors into OpenAI-compliant little-endian IEEE 754 `float32` Base64 strings when `request.encoding_format == "base64"`.
- Apply encoding uniformly across both `:predict` and `:embedContent` service paths without duplicating logic.
- Maintain zero new external dependencies (use Python stdlib `struct` and `base64` only).
- Ensure full compatibility with official `openai` Python SDK (both implicit default Base64 mode and explicit `encoding_format="float"` / `"base64"`).

**Non-Goals:**
- Sending `encoding_format` to upstream Vertex AI APIs (unsupported upstream).
- Supporting non-OpenAI formats such as `int8`, `uint8`, `binary`, or `float16`.
- Refactoring batch transport for `gemini-embedding-2` (keep existing concurrent `:embedContent` behavior unchanged).

## Decisions

### 1. Binary Representation: Little-Endian IEEE 754 `float32` (`<Nf`)
- **Decision**: Pack vector values using `struct.pack(f"<{len(values)}f", *values)` and encode with `base64.b64encode(...).decode("ascii")`.
- **Rationale**: Matches the OpenAI Embeddings API wire specification and the decoding logic inside the official `openai` Python SDK (`struct.unpack` / `numpy.frombuffer(..., dtype="float32")` in little-endian order).
- **Alternatives Considered**:
  - `array.array("f", values).tobytes()` — host endianness dependent (requires `byteswap()` on big-endian hosts); `struct.pack(f"<{len(values)}f", ...)` is explicit, portable, and equally fast for typical embedding dimensions (256–3072).
  - `numpy` — unnecessary heavy runtime dependency.

### 2. Shared Formatting Helper in `EmbeddingService`
- **Decision**: Add a pure helper method or module-level function `_format_embedding(values: list[float], encoding_format: Literal["float", "base64"]) -> list[float] | str` in `embedding_service.py` and call it when constructing `EmbeddingObject` in both `_create_predict_embeddings` and `_create_gemini_embeddings`.
- **Rationale**: Keeps the transformation in one place, trivial to unit-test in isolation, and guarantees identical behavior across all embedding models.

### 3. Schema Union Type on `EmbeddingObject`
- **Decision**: Change `EmbeddingObject.embedding` from `list[float]` to `list[float] | str`.
- **Rationale**: Directly mirrors OpenAI's `Embedding` object schema and allows `result.model_dump()` in `routers/v1/embeddings.py` to serialize both formats cleanly without router changes.

## Risks / Trade-offs

- **Official `openai` Python SDK implicit `base64` & `float32` precision**: When callers omit `encoding_format` in `openai.OpenAI` / `openai.AsyncOpenAI`, the SDK automatically sends `"encoding_format": "base64"` and decodes the Base64 `float32` response back into Python `list[float]`. Because JSON `0.1` (float64) rounds to `0.10000000149011612` after `float32` packing, existing strict equality assertions in `tests/test_openai_sdk_compat.py` (e.g. `assert emb.data[0].embedding == [0.1, 0.2, 0.3, 0.4]`) will fail due to expected `float32` precision loss.
  - **Mitigation**: Update `test_sdk_embeddings_create` in `tests/test_openai_sdk_compat.py` to verify decoded values with `pytest.approx(..., rel=1e-6)` for default SDK calls, and add dedicated assertions for explicit `encoding_format="float"` (exact float equality) and explicit `encoding_format="base64"` (raw Base64 string returned by SDK).
- **Empty vector edge case**: If upstream unexpectedly returns an empty `values` list `[]`, `struct.pack("<0f")` produces `b""` and Base64 encodes cleanly to `""` without raising an exception.
