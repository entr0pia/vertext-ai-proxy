# Tasks

## 1. Schema and Encoding Helper

- [x] 1.1 Update `EmbeddingObject.embedding` in `src/vertext_ai_proxy/schemas/embeddings.py` from `list[float]` to `list[float] | str`, and add unit tests in `tests/test_schemas.py` verifying serialization of both float lists and Base64 strings as well as 400 rejection of invalid `encoding_format` values (verified via `$env:PYTHONUTF8=1; uv run pytest tests/test_schemas.py`).
- [x] 1.2 Add `_format_embedding(values: list[float], encoding_format: Literal["float", "base64"]) -> list[float] | str` in `src/vertext_ai_proxy/services/embedding_service.py` using stdlib `struct.pack(f"<{len(values)}f", *values)` and `base64.b64encode(...).decode("ascii")`, handling empty vectors cleanly (verified via unit assertions in `tests/test_embeddings.py`).

## 2. Embedding Service Integration

- [x] 2.1 Apply `_format_embedding` in `_create_predict_embeddings` and `_create_gemini_embeddings` inside `src/vertext_ai_proxy/services/embedding_service.py`, and add route tests in `tests/test_embeddings.py` covering `encoding_format="base64"` (single, batch, and with `dimensions`), default `"float"`, and invalid `encoding_format` returning HTTP 400 across both `:predict` and `:embedContent` paths (verified via `$env:PYTHONUTF8=1; uv run pytest tests/test_embeddings.py`).
- [x] 2.2 Update `tests/test_openai_sdk_compat.py` so default `sdk.embeddings.create(...)` validates float32 decoded values with `pytest.approx(..., rel=1e-6)`, and add explicit `encoding_format="float"` (exact float array) and `encoding_format="base64"` (raw Base64 string decodable to float32) SDK tests (verified via `$env:PYTHONUTF8=1; uv run pytest tests/test_openai_sdk_compat.py`).

## 3. Full Verification and Live E2E Testing

- [x] 3.1 Run the full automated test suite (`$env:PYTHONUTF8=1; uv run pytest -v`) and confirm all tests pass with zero regressions.
- [x] 3.2 Run live end-to-end verification against the local proxy server (`http://127.0.0.1:8766/v1`) using the official `openai.OpenAI` SDK with `gemini-embedding-001` and `gemini-embedding-2` for default, explicit `encoding_format="float"`, and explicit `encoding_format="base64"` (decoding Base64 float32 bytes and verifying vector dimensions and cosine similarity).

## Workflow follow-up

- Run `openspec validate --specs` and archive the change via `/openspec-archive-change` (using `YYYY-MM-DD-NN-support-embeddings-base64-encoding` naming) after E2E verification succeeds.
