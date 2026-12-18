import codecs
import json
import logging
import re
from collections.abc import AsyncGenerator
from typing import Any
from fastapi import Request, Response
from fastapi.responses import StreamingResponse

from vertext_ai_proxy.models import (
    normalize_model_name,
    should_enable_thinking_summary,
    supports_thinking_summary,
)
from vertext_ai_proxy.services.vertex_client import VertexClient

logger = logging.getLogger(__name__)

_LEADING_THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.DOTALL)


def _is_google_thought_container(obj: dict[str, Any]) -> bool:
    """判断 delta 或 message 是否带有 Vertex AI 的 extra_content.google.thought=true 标记。"""
    extra_content = obj.get("extra_content")
    if not isinstance(extra_content, dict):
        return False
    google_meta = extra_content.get("google")
    if not isinstance(google_meta, dict):
        return False
    return google_meta.get("thought") is True


def _transform_stream_chunk_line(line: str) -> str:
    """将带 extra_content.google.thought=true 的 SSE data 行转换为标准 delta.reasoning_content。"""
    if not line.startswith("data:"):
        return line

    # 保留原始换行符（\r\n 或 \n 或无）
    if line.endswith("\r\n"):
        body_part, newline = line[:-2], "\r\n"
    elif line.endswith("\n"):
        body_part, newline = line[:-1], "\n"
    else:
        body_part, newline = line, ""

    data_str = body_part[5:].strip()
    if not data_str or data_str == "[DONE]":
        return line

    try:
        payload = json.loads(data_str)
    except json.JSONDecodeError:
        return line

    if not isinstance(payload, dict):
        return line

    choices = payload.get("choices")
    if not isinstance(choices, list):
        return line

    modified = False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        if _is_google_thought_container(delta) and isinstance(delta.get("content"), str):
            thought_text = delta.pop("content")
            existing = delta.get("reasoning_content")
            if isinstance(existing, str):
                delta["reasoning_content"] = existing + thought_text
            else:
                delta["reasoning_content"] = thought_text
            modified = True

    if not modified:
        return line

    return f"data: {json.dumps(payload, ensure_ascii=False)}{newline}"


def _transform_non_streaming_thoughts(body: dict[str, Any]) -> bool:
    """将非流式响应中的思考摘要拆分到 message.reasoning_content，返回是否发生了修改。"""
    choices = body.get("choices")
    if not isinstance(choices, list):
        return False

    modified = False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        if message.get("reasoning_content"):
            continue

        content = message.get("content")
        if not isinstance(content, str):
            continue

        match = _LEADING_THINK_BLOCK_RE.match(content)
        if match:
            message["reasoning_content"] = match.group(1).strip()
            message["content"] = content[match.end():]
            modified = True
            continue

        if _is_google_thought_container(message):
            message["reasoning_content"] = content
            message["content"] = ""
            modified = True

    return modified


class ChatService:
    """处理下游 Chat Completions 请求向 Vertex AI OpenAPI 兼容端点的转发与流式透传。"""

    def __init__(self, client: VertexClient) -> None:
        self.client = client

    async def forward_chat_completions(
        self,
        request: Request,
        payload: dict[str, Any],
    ) -> Response:
        # 1. 模型名规范化：自动补全 google/ 前缀
        if "model" in payload and isinstance(payload["model"], str):
            original_model = payload["model"]
            payload["model"] = normalize_model_name(
                original_model, auto_prefix=self.client.config.proxy.auto_prefix_model
            )
            if payload["model"] != original_model:
                logger.debug(
                    f"Normalized model: '{original_model}' -> '{payload['model']}'"
                )

        target_url = self.client.get_openapi_url("chat/completions")
        access_token = await self.client.token_manager.get_access_token()

        headers: dict[str, str] = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
        }

        is_streaming = bool(payload.get("stream", False))
        self._apply_thinking_summary_config(payload, is_streaming=is_streaming)

        logger.debug(
            f"Forwarding chat request to: {target_url} (streaming={is_streaming}, model={payload.get('model')})"
        )

        if is_streaming:
            return await self._handle_streaming(target_url, headers, payload)
        else:
            return await self._handle_non_streaming(target_url, headers, payload)

    def _apply_thinking_summary_config(
        self,
        payload: dict[str, Any],
        *,
        is_streaming: bool,
    ) -> None:
        """按 thinking_summary_mode 配置为支持的 Gemini 模型自动注入思考摘要参数。"""
        if not should_enable_thinking_summary(
            self.client.config.proxy.thinking_summary_mode, is_streaming
        ):
            return

        if not supports_thinking_summary(payload.get("model")):
            return

        # 客户端显式禁用思考时不注入
        reasoning_effort = payload.get("reasoning_effort")
        if isinstance(reasoning_effort, str) and reasoning_effort.strip().lower() == "none":
            return

        extra_body = payload.get("extra_body")
        top_google = payload.get("google")

        # 检查客户端是否已在 extra_body.google.thinking_config 或顶层 google.thinking_config 中显式配置
        for container in (
            extra_body.get("google") if isinstance(extra_body, dict) else None,
            top_google if isinstance(top_google, dict) else None,
        ):
            if not isinstance(container, dict):
                continue
            tc = container.get("thinking_config")
            if isinstance(tc, dict):
                if "include_thoughts" in tc:
                    return
                if tc.get("thinking_budget") == 0:
                    return

        # 合并注入：若客户端已有顶层 google 且未传 extra_body，则注入顶层 google；
        # 否则注入 Vertex AI OpenAI 兼容端点识别的 extra_body.google.thinking_config
        if isinstance(top_google, dict) and not isinstance(extra_body, dict):
            tc = top_google.get("thinking_config")
            if not isinstance(tc, dict):
                tc = {}
                top_google["thinking_config"] = tc
            tc["include_thoughts"] = True
            self._merge_reasoning_effort_into_thinking_config(payload, tc)
            return

        if not isinstance(extra_body, dict):
            extra_body = {}
            payload["extra_body"] = extra_body

        google_cfg = extra_body.get("google")
        if not isinstance(google_cfg, dict):
            google_cfg = {}
            extra_body["google"] = google_cfg

        tc = google_cfg.get("thinking_config")
        if not isinstance(tc, dict):
            tc = {}
            google_cfg["thinking_config"] = tc

        tc["include_thoughts"] = True
        self._merge_reasoning_effort_into_thinking_config(payload, tc)

    @staticmethod
    def _merge_reasoning_effort_into_thinking_config(
        payload: dict[str, Any],
        thinking_config: dict[str, Any],
    ) -> None:
        """Vertex AI 禁止同时传递 reasoning_effort 和 thinking_config，合并迁移避免 400。"""
        if "reasoning_effort" not in payload:
            return

        raw_effort = payload.pop("reasoning_effort")
        if not isinstance(raw_effort, str) or not raw_effort.strip():
            return

        if "thinking_budget" in thinking_config or "thinking_level" in thinking_config:
            return

        effort = raw_effort.strip().lower()
        clean_model = str(payload.get("model") or "").split("/")[-1].lower()
        if clean_model.startswith("gemini-2.5"):
            budget_map = {
                "minimal": 512,
                "low": 1024,
                "medium": 4096,
                "high": 16384,
                "xhigh": 24576,
            }
            thinking_config["thinking_budget"] = budget_map.get(effort, 4096)
        else:
            level_map = {
                "minimal": "minimal",
                "low": "low",
                "medium": "medium",
                "high": "high",
                "xhigh": "high",
            }
            thinking_config["thinking_level"] = level_map.get(effort, "medium")

    async def _handle_streaming(
        self,
        target_url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> Response:
        req = self.client.http_client.build_request(
            "POST",
            target_url,
            headers=headers,
            json=payload,
            timeout=self.client.config.gcp.timeout_seconds,
        )
        upstream_response = await self.client.http_client.send(req, stream=True)

        if upstream_response.status_code != 200:
            error_body = await upstream_response.aread()
            await upstream_response.aclose()
            logger.error(
                f"Upstream returned error {upstream_response.status_code}: {error_body.decode('utf-8', errors='replace')}"
            )
            return Response(
                content=error_body,
                status_code=upstream_response.status_code,
                media_type="application/json",
            )

        async def stream_generator() -> AsyncGenerator[bytes, None]:
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            buffer = ""
            try:
                async for chunk in upstream_response.aiter_bytes():
                    if not chunk:
                        continue
                    buffer += decoder.decode(chunk, final=False)
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        transformed = _transform_stream_chunk_line(line + "\n")
                        yield transformed.encode("utf-8")

                tail = buffer + decoder.decode(b"", final=True)
                if tail:
                    yield _transform_stream_chunk_line(tail).encode("utf-8")
            except Exception as exc:
                logger.error(f"Error during SSE stream forwarding: {exc}")
            finally:
                await upstream_response.aclose()

        return StreamingResponse(
            stream_generator(),
            status_code=200,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def _handle_non_streaming(
        self,
        target_url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> Response:
        resp = await self.client.http_client.post(
            target_url,
            headers=headers,
            json=payload,
            timeout=self.client.config.gcp.timeout_seconds,
        )
        content = resp.content
        media_type = resp.headers.get("content-type", "application/json")
        if resp.status_code == 200 and "application/json" in media_type.lower():
            try:
                body = resp.json()
                if isinstance(body, dict) and _transform_non_streaming_thoughts(body):
                    content = json.dumps(body, ensure_ascii=False).encode("utf-8")
            except Exception:
                pass

        return Response(
            content=content,
            status_code=resp.status_code,
            media_type=media_type,
        )
