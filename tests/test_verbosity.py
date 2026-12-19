import logging
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from vertext_ai_proxy.app import create_app
from vertext_ai_proxy.cli import build_parser
from vertext_ai_proxy.core.config import AppConfig, GCPConfig, ProxyConfig, ServerConfig
from vertext_ai_proxy.core.verbosity import (
    clamp_verbosity,
    configure_logging,
    create_httpx_event_hooks,
    format_body_preview,
    redact_headers,
    resolve_uvicorn_log_level,
)
from vertext_ai_proxy.services.model_service import ModelService
from vertext_ai_proxy.services.vertex_client import VertexClient


def test_clamp_and_uvicorn_log_level():
    assert clamp_verbosity(-1) == 0
    assert clamp_verbosity(0) == 0
    assert clamp_verbosity(2) == 2
    assert clamp_verbosity(5) == 3

    assert resolve_uvicorn_log_level("info", 0) == "info"
    assert resolve_uvicorn_log_level("warning", 1) == "warning"
    assert resolve_uvicorn_log_level("info", 2) == "info"
    assert resolve_uvicorn_log_level("warning", 3) == "debug"


def test_configure_logging_levels():
    configure_logging("warning", verbosity=0)
    assert logging.getLogger("vertext_ai_proxy").level == logging.WARNING

    configure_logging("info", verbosity=1)
    assert logging.getLogger("vertext_ai_proxy").level == logging.DEBUG

    configure_logging("info", verbosity=2)
    assert logging.getLogger("httpx").level == logging.INFO

    configure_logging("info", verbosity=3)
    assert logging.getLogger("httpx").level == logging.DEBUG
    assert logging.getLogger("httpcore").level == logging.DEBUG
    assert logging.getLogger("uvicorn").level == logging.DEBUG


def test_cli_verbosity_flags_and_version_preserved():
    parser = build_parser()
    assert parser.parse_args(["run"]).verbose == 0
    assert parser.parse_args(["run", "-v"]).verbose == 1
    assert parser.parse_args(["run", "-vv"]).verbose == 2
    assert parser.parse_args(["run", "-vvv"]).verbose == 3
    assert parser.parse_args(["run", "-vvvv"]).verbose == 4
    assert parser.parse_args(["run", "--verbose", "--verbose"]).verbose == 2

    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["-v"])
    assert exc.value.code == 0


def test_redact_headers():
    redacted = redact_headers(
        {
            "Authorization": "Bearer secret-token",
            "API-Key": "sk-123",
            "X-Goog-Api-Key": "gcp-456",
            "Cookie": "sid=abc",
            "Content-Type": "application/json",
        }
    )
    assert redacted["Authorization"] == "***"
    assert redacted["API-Key"] == "***"
    assert redacted["X-Goog-Api-Key"] == "***"
    assert redacted["Cookie"] == "***"
    assert redacted["Content-Type"] == "application/json"


def test_format_body_preview_security_and_truncation():
    assert format_body_preview(b"", "application/json") == "<empty>"

    binary_preview = format_body_preview(b"\x89PNG\r\n\x1a\n1234", "image/png")
    assert "binary" in binary_preview
    assert "image/png" in binary_preview
    assert "12 bytes" in binary_preview

    json_bytes = (
        '{"access_token":"secret","b64_json":"'
        + ("A" * 400)
        + '","nested":{"data_url":"data:image/png;base64,'
        + ("B" * 400)
        + '","ok":true}}'
    ).encode("utf-8")
    preview = format_body_preview(json_bytes, "application/json", max_bytes=8192)
    assert "secret" not in preview
    assert '"access_token": "***"' in preview
    assert "<base64 400 chars>" in preview
    assert "data:image/png;base64,<" in preview
    assert '"ok": true' in preview

    long_text = ("x" * 200).encode("utf-8")
    trunc = format_body_preview(long_text, "text/plain", max_bytes=50)
    assert "truncated" in trunc
    assert "total=200 bytes" in trunc


@pytest.mark.asyncio
async def test_httpx_event_hooks_levels(caplog):
    assert create_httpx_event_hooks(0) == {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/error":
            return httpx.Response(
                403,
                json={"error": {"status": "PERMISSION_DENIED", "message": "Spend cap breached"}},
            )
        if request.url.path == "/sse":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b"data: hello\n\n",
            )
        return httpx.Response(200, json={"result": "ok"})

    # Level 1: summary + error message, no headers, no 200 body
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="vertext_ai_proxy.trace"):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            event_hooks=create_httpx_event_hooks(1),
        ) as client:
            await client.get("http://upstream/error", headers={"Authorization": "Bearer top-secret"})
            await client.get("http://upstream/ok")
    text1 = caplog.text
    assert "-> 403" in text1
    assert "Spend cap breached" in text1
    assert "headers=" not in text1
    assert "top-secret" not in text1
    assert '{"result": "ok"}' not in text1

    # Level 2: redacted headers + error body
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="vertext_ai_proxy.trace"):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            event_hooks=create_httpx_event_hooks(2),
        ) as client:
            await client.get("http://upstream/error", headers={"Authorization": "Bearer top-secret"})
    text2 = caplog.text
    assert "headers=" in text2
    assert "'authorization': '***'" in text2
    assert "top-secret" not in text2
    assert "error body" in text2
    assert "Spend cap breached" in text2

    # Level 3: request & response payloads; SSE not blocked/read
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="vertext_ai_proxy.trace"):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            event_hooks=create_httpx_event_hooks(3),
        ) as client:
            await client.post("http://upstream/ok", json={"prompt": "hi", "api_key": "k-secret"})
            await client.get("http://upstream/sse")
    text3 = caplog.text
    assert "UPSTREAM >>> body" in text3
    assert "k-secret" not in text3
    assert "UPSTREAM <<< body" in text3
    assert '"result": "ok"' in text3
    assert "data: hello" not in text3


@pytest.mark.asyncio
async def test_model_service_logs_upstream_error_message(caplog):
    config = AppConfig(
        server=ServerConfig(verbosity=0),
        proxy=ProxyConfig(api_keys=["sk-test-key"], models=["gemini-2.5-flash"]),
        gcp=GCPConfig(project_id="test-proj", location="global"),
    )
    mock_token_manager = MagicMock()
    mock_token_manager.project_id = "test-proj"
    mock_token_manager.location = "global"
    mock_token_manager.get_access_token = AsyncMock(return_value="mock-token")

    mock_http_client = MagicMock(spec=httpx.AsyncClient)
    mock_http_client.get = AsyncMock(
        return_value=httpx.Response(
            403,
            json={"error": {"code": 403, "message": "Spend cap breached for project"}},
        )
    )
    client = VertexClient(config, mock_token_manager, mock_http_client)
    service = ModelService(client)

    with caplog.at_level(logging.WARNING, logger="vertext_ai_proxy.services.model_service"):
        resp = await service.get_models()

    assert resp.status_code == 200
    assert "403" in caplog.text
    assert "Spend cap breached for project" in caplog.text


def test_app_creates_client_with_verbosity_hooks():
    config = AppConfig(
        server=ServerConfig(verbosity=2),
        proxy=ProxyConfig(api_keys=["sk-test-key"]),
        gcp=GCPConfig(project_id="test-proj", location="global"),
    )
    mock_token_manager = MagicMock()
    mock_token_manager.project_id = "test-proj"
    mock_token_manager.location = "global"
    mock_token_manager.get_access_token = AsyncMock(return_value="mock-token")

    app = create_app(config=config, token_manager=mock_token_manager, warmup=False)
    hooks = app.state.client.http_client.event_hooks
    assert len(hooks.get("request", [])) == 1
    assert len(hooks.get("response", [])) == 1
