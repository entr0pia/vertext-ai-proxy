# proxy-runtime Specification

## Purpose

Defines the runtime architecture, configuration, security guardrails, upstream authentication, transport behavior, observability, health reporting, versioning, and CLI scaffolding for `Vertext-AI-Proxy`.

## Requirements

### Requirement: Configuration File Loading and Runtime Defaults
The proxy SHALL load configuration from YAML files with precedence `explicit path -> config.local.yaml -> config.yaml -> defaults`, binding to `127.0.0.1:8766` by default and honoring proxy, timeout, verbosity, and memory-store limits.

#### Scenario: Local override file precedence
- **WHEN** both `config.yaml` and `config.local.yaml` exist in the working directory
- **THEN** the proxy loads settings from `config.local.yaml` with precedence over `config.yaml`

#### Scenario: Default host and port settings
- **WHEN** the server configuration omits `host` or `port`
- **THEN** the proxy defaults to binding strictly to `127.0.0.1` on port `8766`

#### Scenario: Outbound HTTP proxy and upstream timeout configuration
- **WHEN** `proxy.http_proxy` or `gcp.timeout_seconds` is configured
- **THEN** the proxy configures its managed `httpx.AsyncClient` with the specified proxy URL and applies `gcp.timeout_seconds` to upstream requests (defaulting to `120` seconds)

#### Scenario: Response store bounds configuration
- **WHEN** `proxy.response_store_max_items` or `proxy.response_store_ttl_seconds` is configured
- **THEN** the proxy configures the in-memory Responses store with those positive bounds (defaulting to `500` items and `3600` seconds)

### Requirement: Startup Security Validation of API Keys
The proxy SHALL validate `proxy.api_keys` during application startup and abort immediately if the list is empty or contains known placeholder or example keys.

#### Scenario: Unreplaced placeholder key detected
- **WHEN** the application starts and `proxy.api_keys` contains a placeholder key (such as `sk-vertex-local-test`, `sk-change-me`, `sk-example-key`, `sk-my-vertex-proxy-key`, `sk-placeholder`, or any key starting with `sk-change-this`)
- **THEN** startup aborts immediately with a security error instructing the operator to configure custom keys in `config.local.yaml`

#### Scenario: Empty key list provided
- **WHEN** the application starts and `proxy.api_keys` is empty or missing
- **THEN** startup aborts immediately with an error requiring at least one valid key

#### Scenario: Valid custom keys provided
- **WHEN** `proxy.api_keys` contains one or more valid non-placeholder keys
- **THEN** validation succeeds and startup proceeds normally

### Requirement: Proxy API Key Authentication and Error Envelope
The proxy SHALL authenticate incoming `/v1/*` requests in constant time against `proxy.api_keys` via `Authorization: Bearer <key>` or `api-key` headers and return root-level OpenAI error payloads for failures.

#### Scenario: Valid API key provided
- **WHEN** a client supplies a key matching any entry in `proxy.api_keys` via `Authorization: Bearer <key>` or `api-key`
- **THEN** the proxy authorizes the request and processes it normally

#### Scenario: Missing or invalid API key provided
- **WHEN** a client sends a missing, empty, or invalid API key
- **THEN** the proxy rejects the request with HTTP 401 Unauthorized and `{"error": {"message": ..., "type": ..., "param": ..., "code": "invalid_api_key"}}`

#### Scenario: Standard OpenAI error envelope on API exceptions
- **WHEN** the proxy raises an `OpenAIAPIException`
- **THEN** the exception handler returns root-level `{"error": {"message": ..., "type": ..., "param": ..., "code": ...}}` rather than nesting under FastAPI's `detail` field

### Requirement: Google Cloud OAuth Token Lifecycle
The proxy SHALL acquire Google Cloud OAuth 2.0 access tokens from service account credentials, cache them in memory, and refresh them automatically before expiration.

#### Scenario: Acquire and inject OAuth Bearer token
- **WHEN** the proxy dispatches an authorized request to Vertex AI
- **THEN** it replaces client credentials with a valid Google Cloud OAuth Bearer token derived from the configured service account file

#### Scenario: Automatic token refresh before expiry
- **WHEN** the cached Google Cloud access token is expired or nearing expiration
- **THEN** the proxy refreshes the token against Google OAuth before sending upstream requests

### Requirement: Startup Warmup, Health Endpoint, and Dynamic Versioning
The proxy SHALL expose `GET /healthz`, resolve its runtime version dynamically, log its version on startup, and perform non-fatal background warmup of OAuth tokens and the model catalog when creating a managed HTTP client.

#### Scenario: Health check response
- **WHEN** a client sends `GET /healthz`
- **THEN** the proxy returns HTTP 200 with `{"status": "healthy", "project_id": ..., "location": ...}` without requiring client API key authentication

#### Scenario: Non-fatal startup warmup and version log
- **WHEN** the server starts with its managed HTTP client and token manager
- **THEN** it logs `Vertex AI OpenAI Proxy v<version> started` (including `verbosity` when greater than `0`) and launches a background warmup task fetching the OAuth token and model list without crashing startup if warmup fails

#### Scenario: Dynamic version resolution priority
- **WHEN** `vertext_ai_proxy._version` resolves `__version__`
- **THEN** it prefers `project.version` from the source tree's `pyproject.toml` when matching `vertext-ai-proxy`, falls back to `importlib.metadata.version("vertext-ai-proxy")`, and finally returns `"0.0.0.dev0"` if unavailable

### Requirement: Unbuffered SSE Transport
The proxy SHALL request identity encoding and consume upstream SSE streams incrementally without buffering or leaking compressed payloads to clients.

#### Scenario: Upstream SSE pass-through settings
- **WHEN** the proxy opens an upstream streaming request for SSE endpoints
- **THEN** it sends `Accept-Encoding: identity` and forwards SSE events incrementally with `Content-Type: text/event-stream` and disabled proxy buffering

### Requirement: Tiered Verbosity and Safe Tracing
The proxy SHALL support verbosity levels `0..3` via `server.verbosity` or CLI `-v`/`-vv`/`-vvv` flags (CLI taking precedence), progressively logging request diagnostics while redacting secrets and skipping binary or SSE payloads.

#### Scenario: CLI verbosity overrides config
- **WHEN** `vap run` is invoked with `-v`, `-vv`, or `-vvv` alongside `server.verbosity` in YAML
- **THEN** the CLI flag count (clamped to `0..3`) overrides the configured verbosity level

#### Scenario: Progressive logging across verbosity levels
- **WHEN** verbosity is set to `1`, `2`, or `3`
- **THEN** level `1` enables package `DEBUG` logs and request/error summaries, level `2` adds redacted headers and upstream error bodies (truncated at 16 KiB) plus `httpx` logs, and level `3` adds redacted truncated JSON body previews (8 KiB, skipping binary and SSE streams) and sets `httpcore`/`uvicorn` to `DEBUG`

#### Scenario: Sensitive header and JSON key redaction
- **WHEN** headers or JSON bodies are logged at verbosity level `2` or `3`
- **THEN** sensitive headers (such as `authorization`, `proxy-authorization`, `api-key`, `x-api-key`, `x-goog-api-key`, `cookie`, `set-cookie`) and sensitive JSON keys (such as `access_token`, `refresh_token`, `id_token`, `private_key`, `client_secret`, `api_key`, `authorization`) are redacted

### Requirement: Command Line Interface and Scaffolding
The proxy SHALL provide the `vap` CLI executable supporting `vap init`, `vap run`, and `-v`/`--version`.

#### Scenario: Initializing new configuration file with vap init
- **WHEN** a user executes `vap init` in a directory without `config.local.yaml`
- **THEN** the CLI creates `config.local.yaml` from the embedded template and prints setup instructions

#### Scenario: Overwrite protection on vap init
- **WHEN** a user executes `vap init` and `config.local.yaml` already exists without `--force`
- **THEN** the CLI leaves the existing file untouched and outputs a warning recommending `--force`

#### Scenario: Force overwrite on vap init
- **WHEN** a user executes `vap init --force` and `config.local.yaml` already exists
- **THEN** the CLI overwrites `config.local.yaml` with the default template

#### Scenario: Starting server and overriding host or port with vap run
- **WHEN** a user executes `vap run --host 0.0.0.0 --port 9000` in a directory with valid configuration
- **THEN** the CLI loads configuration, validates API keys, applies host/port/log-level/verbosity overrides, and launches Uvicorn
