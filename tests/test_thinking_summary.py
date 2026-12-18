from datetime import datetime, timedelta, timezone
import json
from unittest.mock import AsyncMock, MagicMock

import httpx
from pydantic import ValidationError
import pytest
from google.oauth2 import service_account

from vertext_ai_proxy.app import create_app
from vertext_ai_proxy.core.auth import GCPTokenManager
from vertext_ai_proxy.core.config import AppConfig, GCPConfig, ProxyConfig
from vertext_ai_proxy.models import (
    should_enable_thinking_summary,
    supports_thinking_summary,
)
from vertext_ai_proxy.schemas.responses import ResponseCreateRequest
from vertext_ai_proxy.services.interactions_adapter import (
    translate_request_to_interactions,
)


def _create_mock_manager() -> GCPTokenManager:
    creds = MagicMock(spec=service_account.Credentials)
    creds.project_id = "test-project-123"
    creds.token = "mock-gcp-bearer-token"
    creds.expiry = datetime.now(timezone.utc) + timedelta(hours=1)
    creds.valid = True
    return GCPTokenManager(GCPConfig(location="global", timeout_seconds=30), credentials=creds)


def _create_streaming_mock_client(chunks: list[bytes]) -> AsyncMock:
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    async def fake_aiter_bytes():
        for chunk in chunks:
            yield chunk

    async def fake_aiter_lines():
        text = b"".join(chunks).decode("utf-8")
        for line in text.splitlines():
            yield line

    mock_stream_resp = MagicMock(spec=httpx.Response)
    mock_stream_resp.status_code = 200
    mock_stream_resp.headers = {"content-type": "text/event-stream"}
    mock_stream_resp.aiter_bytes = fake_aiter_bytes
    mock_stream_resp.aiter_lines = fake_aiter_lines
    mock_stream_resp.aclose = AsyncMock()

    mock_client.build_request = MagicMock(return_value=MagicMock())
    mock_client.send.return_value = mock_stream_resp
    return mock_client


def test_thinking_summary_mode_config_defaults_and_validation():
    assert ProxyConfig().thinking_summary_mode == "stream"
    assert ProxyConfig(thinking_summary_mode="off").thinking_summary_mode == "off"
    assert ProxyConfig(thinking_summary_mode="stream").thinking_summary_mode == "stream"
    assert ProxyConfig(thinking_summary_mode="all").thinking_summary_mode == "all"

    with pytest.raises(ValidationError):
        ProxyConfig(thinking_summary_mode="invalid")  # type: ignore[arg-type]


def test_thinking_summary_helpers():
    assert should_enable_thinking_summary("off", stream=False) is False
    assert should_enable_thinking_summary("off", stream=True) is False
    assert should_enable_thinking_summary("stream", stream=False) is False
    assert should_enable_thinking_summary("stream", stream=True) is True
    assert should_enable_thinking_summary("all", stream=False) is True
    assert should_enable_thinking_summary("all", stream=True) is True

    assert supports_thinking_summary("gemini-2.5-pro") is True
    assert supports_thinking_summary("google/gemini-2.5-flash") is True
    assert supports_thinking_summary("google/gemini-3-flash-preview") is True
    assert supports_thinking_summary("gemini-2.0-flash-thinking-exp") is True

    assert supports_thinking_summary("gemini-1.5-pro") is False
    assert supports_thinking_summary("google/gemini-2.0-flash") is False
    assert supports_thinking_summary("gemini-2.0-flash-lite") is False
    assert supports_thinking_summary("gemini-embedding-001") is False
    assert supports_thinking_summary("gemini-2.5-flash-image") is False
    assert supports_thinking_summary("imagen-3.0-generate-002") is False
    assert supports_thinking_summary(None) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "stream", "expected_injected"),
    [
        ("off", False, False),
        ("off", True, False),
        ("stream", False, False),
        ("stream", True, True),
        ("all", False, True),
        ("all", True, True),
    ],
)
async def test_chat_completions_thinking_summary_modes(
    mode: str, stream: bool, expected_injected: bool
):
    config = AppConfig(
        proxy=ProxyConfig(
            api_keys=["sk-test-key"],
            auto_prefix_model=True,
            thinking_summary_mode=mode,  # type: ignore[arg-type]
        ),
        gcp=GCPConfig(location="global"),
    )
    token_manager = _create_mock_manager()

    if stream:
        mock_client = _create_streaming_mock_client(
            [b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n', b"data: [DONE]\n\n"]
        )
    else:
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.post.return_value = httpx.Response(
            status_code=200,
            json={"id": "chatcmpl-1", "choices": [{"message": {"content": "ok"}}]},
            headers={"content-type": "application/json"},
        )

    app = create_app(config=config, token_manager=token_manager, http_client=mock_client)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-2.5-pro",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": stream,
            },
            headers={"Authorization": "Bearer sk-test-key"},
        )
        assert res.status_code == 200

    sent_payload = (
        mock_client.build_request.call_args.kwargs["json"]
        if stream
        else mock_client.post.call_args.kwargs["json"]
    )
    if expected_injected:
        assert sent_payload["extra_body"]["google"]["thinking_config"]["include_thoughts"] is True
    else:
        assert "extra_body" not in sent_payload
        assert "google" not in sent_payload


@pytest.mark.asyncio
async def test_chat_completions_respects_explicit_client_config_and_non_thinking_models():
    config = AppConfig(
        proxy=ProxyConfig(
            api_keys=["sk-test-key"],
            thinking_summary_mode="all",
        ),
        gcp=GCPConfig(location="global"),
    )
    token_manager = _create_mock_manager()
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post.return_value = httpx.Response(
        status_code=200,
        json={"id": "chatcmpl-1", "choices": [{"message": {"content": "ok"}}]},
        headers={"content-type": "application/json"},
    )
    app = create_app(config=config, token_manager=token_manager, http_client=mock_client)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. 客户端显式 include_thoughts=False -> 不覆盖
        await client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-2.5-pro",
                "messages": [{"role": "user", "content": "hi"}],
                "extra_body": {"google": {"thinking_config": {"include_thoughts": False}}},
            },
            headers={"Authorization": "Bearer sk-test-key"},
        )
        sent = mock_client.post.call_args.kwargs["json"]
        assert sent["extra_body"]["google"]["thinking_config"]["include_thoughts"] is False

        # 2. 客户端已有顶层 google.thinking_config -> 原地合并
        await client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-2.5-pro",
                "messages": [{"role": "user", "content": "hi"}],
                "google": {"thinking_config": {"thinking_budget": 2048}},
            },
            headers={"Authorization": "Bearer sk-test-key"},
        )
        sent = mock_client.post.call_args.kwargs["json"]
        assert sent["google"]["thinking_config"] == {
            "thinking_budget": 2048,
            "include_thoughts": True,
        }
        assert "extra_body" not in sent

        # 3. reasoning_effort="none" -> 不注入
        await client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-2.5-pro",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "none",
            },
            headers={"Authorization": "Bearer sk-test-key"},
        )
        sent = mock_client.post.call_args.kwargs["json"]
        assert "extra_body" not in sent

        # 4. 非思考模型 -> 不注入
        await client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-2.0-flash",
                "messages": [{"role": "user", "content": "hi"}],
            },
            headers={"Authorization": "Bearer sk-test-key"},
        )
        sent = mock_client.post.call_args.kwargs["json"]
        assert "extra_body" not in sent

        # 5. Gemini 2.5 + reasoning_effort -> 迁移为 thinking_budget 并移除顶层 reasoning_effort
        await client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-2.5-pro",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "high",
            },
            headers={"Authorization": "Bearer sk-test-key"},
        )
        sent = mock_client.post.call_args.kwargs["json"]
        assert "reasoning_effort" not in sent
        assert sent["extra_body"]["google"]["thinking_config"] == {
            "include_thoughts": True,
            "thinking_budget": 16384,
        }

        # 6. Gemini 3+ + reasoning_effort -> 迁移为 thinking_level 并移除顶层 reasoning_effort
        await client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-3-flash-preview",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "low",
            },
            headers={"Authorization": "Bearer sk-test-key"},
        )
        sent = mock_client.post.call_args.kwargs["json"]
        assert "reasoning_effort" not in sent
        assert sent["extra_body"]["google"]["thinking_config"] == {
            "include_thoughts": True,
            "thinking_level": "low",
        }


def test_interactions_adapter_thinking_summaries_mapping():
    req = ResponseCreateRequest(model="gemini-2.5-pro", input="hello")

    p_off = translate_request_to_interactions(req, {}, stream=True, thinking_summary_mode="off")
    assert "thinking_summaries" not in p_off.get("generation_config", {})

    p_stream_non = translate_request_to_interactions(
        req, {}, stream=False, thinking_summary_mode="stream"
    )
    assert "thinking_summaries" not in p_stream_non.get("generation_config", {})

    p_stream_yes = translate_request_to_interactions(
        req, {}, stream=True, thinking_summary_mode="stream"
    )
    assert p_stream_yes["generation_config"]["thinking_summaries"] == "auto"

    p_all_non = translate_request_to_interactions(
        req, {}, stream=False, thinking_summary_mode="all"
    )
    assert p_all_non["generation_config"]["thinking_summaries"] == "auto"

    # 客户端显式 summary="none" 优先于全局 all
    req_none = ResponseCreateRequest(
        model="gemini-2.5-pro", input="hello", reasoning={"summary": "none"}
    )
    p_override = translate_request_to_interactions(
        req_none, {}, stream=True, thinking_summary_mode="all"
    )
    assert p_override["generation_config"]["thinking_summaries"] == "none"


@pytest.mark.asyncio
async def test_responses_local_backend_thinking_summary_non_streaming_and_streaming():
    config = AppConfig(
        proxy=ProxyConfig(
            api_keys=["sk-test-key"],
            responses_backend="local",
            thinking_summary_mode="all",
        ),
        gcp=GCPConfig(location="global"),
    )
    token_manager = _create_mock_manager()

    # 1. 非流式：分离 thought part 到 reasoning.summary，正文不含思考文本
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post.return_value = httpx.Response(
        status_code=200,
        json={
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": "**Thinking step**", "thought": True},
                            {"text": "Final answer 42"},
                        ],
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 5,
                "thoughtsTokenCount": 20,
                "totalTokenCount": 35,
            },
        },
    )
    app = create_app(config=config, token_manager=token_manager, http_client=mock_client)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post(
            "/v1/responses",
            json={"model": "gemini-2.5-pro", "input": "calc"},
            headers={"Authorization": "Bearer sk-test-key"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["output_text"] == "Final answer 42"
        assert body["reasoning"]["summary"] == "**Thinking step**"
        sent = mock_client.post.call_args.kwargs["json"]
        assert sent["generationConfig"]["thinkingConfig"]["includeThoughts"] is True

    # 2. 流式：thought chunk 不混入 output_text.delta，汇总到最终 reasoning.summary
    chunk1 = json.dumps(
        {
            "candidates": [
                {"content": {"parts": [{"text": "Reasoning...", "thought": True}]}}
            ]
        }
    )
    chunk2 = json.dumps(
        {
            "candidates": [{"content": {"parts": [{"text": "Answer!"}]}}],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 2,
                "thoughtsTokenCount": 8,
                "totalTokenCount": 20,
            },
        }
    )
    stream_mock_client = _create_streaming_mock_client(
        [f"data: {chunk1}\n\ndata: {chunk2}\n\n".encode("utf-8")]
    )
    app_stream = create_app(
        config=config, token_manager=token_manager, http_client=stream_mock_client
    )
    transport_stream = httpx.ASGITransport(app=app_stream)
    async with httpx.AsyncClient(transport=transport_stream, base_url="http://test") as client:
        res = await client.post(
            "/v1/responses",
            json={"model": "gemini-2.5-pro", "input": "calc", "stream": True},
            headers={"Authorization": "Bearer sk-test-key"},
        )
        assert res.status_code == 200
        sse_text = res.text
        assert "event: response.completed" in sse_text
        # 解析最后一个 response.completed 事件
        completed_payload = None
        for block in sse_text.split("\n\n"):
            if "event: response.completed" in block:
                for line in block.splitlines():
                    if line.startswith("data:"):
                        completed_payload = json.loads(line[5:].strip())
        assert completed_payload is not None
        assert completed_payload["response"]["output_text"] == "Answer!"
        assert completed_payload["response"]["reasoning"]["summary"] == "Reasoning..."
        sent = stream_mock_client.build_request.call_args.kwargs["json"]
        assert sent["generationConfig"]["thinkingConfig"]["includeThoughts"] is True


@pytest.mark.asyncio
async def test_chat_completions_streaming_converts_google_thought_to_reasoning_content():
    config = AppConfig(
        proxy=ProxyConfig(
            api_keys=["sk-test-key"],
            thinking_summary_mode="stream",
        ),
        gcp=GCPConfig(location="global"),
    )
    token_manager = _create_mock_manager()

    thought_event = (
        'data: {"choices":[{"delta":{"content":"**Step 1** 思考中",'
        '"extra_content":{"google":{"thought":true}},"role":"assistant"}}]}\n\n'
    ).encode("utf-8")
    answer_event = (
        'data: {"choices":[{"delta":{"content":"最终答案 391","role":"assistant"}}]}\n\n'
    ).encode("utf-8")
    # 故意在 UTF-8 多字节字符中间切块，验证增量解码与行缓冲安全性
    split_at = len(thought_event) // 2
    mock_client = _create_streaming_mock_client(
        [thought_event[:split_at], thought_event[split_at:], answer_event, b"data: [DONE]\n\n"]
    )

    app = create_app(config=config, token_manager=token_manager, http_client=mock_client)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-2.5-flash",
                "messages": [{"role": "user", "content": "17*23"}],
                "stream": True,
            },
            headers={"Authorization": "Bearer sk-test-key"},
        )
        assert res.status_code == 200

    parsed_deltas: list[dict] = []
    for line in res.text.splitlines():
        if line.startswith("data:"):
            data = line[5:].strip()
            if data and data != "[DONE]":
                parsed_deltas.append(json.loads(data)["choices"][0]["delta"])

    assert len(parsed_deltas) == 2
    assert parsed_deltas[0]["reasoning_content"] == "**Step 1** 思考中"
    assert "content" not in parsed_deltas[0]
    assert parsed_deltas[1]["content"] == "最终答案 391"
    assert "reasoning_content" not in parsed_deltas[1]


@pytest.mark.asyncio
async def test_chat_completions_non_streaming_extracts_think_block_to_reasoning_content():
    config = AppConfig(
        proxy=ProxyConfig(
            api_keys=["sk-test-key"],
            thinking_summary_mode="all",
        ),
        gcp=GCPConfig(location="global"),
    )
    token_manager = _create_mock_manager()
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post.return_value = httpx.Response(
        status_code=200,
        json={
            "id": "chatcmpl-think",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "extra_content": {"google": {"thought": True}},
                        "content": "<think>\n**Calculating Product**\n17 * 23 = 391\n</think>\n\n391",
                    }
                }
            ],
        },
        headers={"content-type": "application/json"},
    )

    app = create_app(config=config, token_manager=token_manager, http_client=mock_client)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-2.5-flash",
                "messages": [{"role": "user", "content": "17*23"}],
                "stream": False,
            },
            headers={"Authorization": "Bearer sk-test-key"},
        )
        assert res.status_code == 200
        msg = res.json()["choices"][0]["message"]
        assert msg["reasoning_content"] == "**Calculating Product**\n17 * 23 = 391"
        assert msg["content"] == "391"
