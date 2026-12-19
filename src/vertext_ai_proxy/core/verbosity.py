import json
import logging
import time
from typing import Any

import httpx

logger = logging.getLogger("vertext_ai_proxy.trace")

MAX_BODY_PREVIEW_BYTES = 8192
MAX_ERROR_BODY_BYTES = 16384
MAX_AUTO_READ_BYTES = 1024 * 1024  # 1 MiB

SENSITIVE_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "api-key",
        "x-api-key",
        "x-goog-api-key",
        "cookie",
        "set-cookie",
    }
)

SENSITIVE_JSON_KEYS: frozenset[str] = frozenset(
    {
        "access_token",
        "refresh_token",
        "id_token",
        "private_key",
        "client_secret",
        "api_key",
        "authorization",
    }
)

BINARY_CONTENT_PREFIXES: tuple[str, ...] = (
    "image/",
    "audio/",
    "video/",
    "application/octet-stream",
    "multipart/form-data",
)

TEXT_CONTENT_MARKERS: tuple[str, ...] = (
    "application/json",
    "+json",
    "text/",
    "application/x-www-form-urlencoded",
    "application/xml",
)


def clamp_verbosity(verbosity: int) -> int:
    """将话痨等级限制在 0..3 区间。"""
    return max(0, min(int(verbosity), 3))


def resolve_uvicorn_log_level(log_level: str, verbosity: int = 0) -> str:
    """解析传递给 Uvicorn 的日志级别；verbosity >= 3 时强制升至 debug。"""
    if clamp_verbosity(verbosity) >= 3:
        return "debug"
    return (log_level or "info").lower()


def configure_logging(log_level: str, verbosity: int = 0) -> None:
    """按 log_level 与话痨等级配置 vertext_ai_proxy 及底层 HTTP/ASGI 日志。"""
    level_num = clamp_verbosity(verbosity)
    pkg_logger = logging.getLogger("vertext_ai_proxy")

    if level_num >= 1:
        pkg_logger.setLevel(logging.DEBUG)
    else:
        pkg_logger.setLevel(getattr(logging, (log_level or "info").upper(), logging.INFO))

    if not pkg_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(message)s"))
        pkg_logger.addHandler(handler)

    if level_num >= 2:
        httpx_logger = logging.getLogger("httpx")
        httpx_logger.setLevel(logging.DEBUG if level_num >= 3 else logging.INFO)

    if level_num >= 3:
        for name in ("httpcore", "uvicorn", "uvicorn.error"):
            logging.getLogger(name).setLevel(logging.DEBUG)


def redact_headers(headers: Any) -> dict[str, str]:
    """脱敏 HTTP 请求/响应头中的凭据字段。"""
    result: dict[str, str] = {}
    items = headers.items() if hasattr(headers, "items") else []
    for k, v in items:
        key_str = str(k)
        if key_str.lower() in SENSITIVE_HEADER_NAMES:
            result[key_str] = "***"
        else:
            result[key_str] = str(v)
    return result


def _redact_json_value(value: Any) -> Any:
    """递归脱敏 JSON 结构中的敏感键，并折叠超长 base64 字符串。"""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            k_lower = str(k).lower()
            if k_lower in SENSITIVE_JSON_KEYS:
                cleaned[k] = "***"
            elif k_lower in ("b64_json", "data") and isinstance(v, str) and len(v) > 256:
                cleaned[k] = f"<base64 {len(v)} chars>"
            else:
                cleaned[k] = _redact_json_value(v)
        return cleaned
    if isinstance(value, list):
        return [_redact_json_value(item) for item in value]
    if isinstance(value, str) and value.startswith("data:") and ";base64," in value and len(value) > 256:
        header = value.split(";base64,", 1)[0]
        return f"{header};base64,<{len(value)} chars>"
    return value


def _is_binary_content_type(content_type: str) -> bool:
    ct = (content_type or "").lower().strip()
    return any(ct.startswith(prefix) for prefix in BINARY_CONTENT_PREFIXES)


def _is_text_content_type(content_type: str) -> bool:
    ct = (content_type or "").lower().strip()
    if not ct:
        return True
    return any(marker in ct for marker in TEXT_CONTENT_MARKERS)


def format_body_preview(
    content: bytes,
    content_type: str = "",
    max_bytes: int = MAX_BODY_PREVIEW_BYTES,
) -> str:
    """将 HTTP 消息体安全格式化为可打印文本（脱敏 + 截断 + 跳过二进制）。"""
    if not content:
        return "<empty>"

    ct_clean = (content_type or "").split(";", 1)[0].strip() or "unknown"
    if _is_binary_content_type(content_type) or not _is_text_content_type(content_type):
        return f"<binary content-type={ct_clean} size={len(content)} bytes>"

    truncated = False
    raw = content
    if len(content) > max_bytes:
        raw = content[:max_bytes]
        truncated = True

    text = raw.decode("utf-8", errors="replace")
    if "json" in content_type.lower() and not truncated:
        try:
            parsed = json.loads(text)
            redacted = _redact_json_value(parsed)
            text = json.dumps(redacted, ensure_ascii=False)
        except Exception:
            pass

    if len(text.encode("utf-8")) > max_bytes:
        text = text.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
        truncated = True

    if truncated:
        return f"{text} ... [truncated, total={len(content)} bytes]"
    return text


def _extract_error_summary(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            msg = data["error"].get("message")
            status = data["error"].get("status")
            if msg and status:
                return f"{status}: {msg}"
            if msg:
                return str(msg)
        if isinstance(data, list) and data:
            first = data[0]
            if isinstance(first, dict) and isinstance(first.get("error"), dict):
                return str(first["error"].get("message", ""))
    except Exception:
        pass
    return format_body_preview(response.content, response.headers.get("content-type", ""), max_bytes=512)


def _content_length_ok(headers: httpx.Headers) -> bool:
    raw_len = headers.get("content-length")
    if not raw_len:
        return True
    try:
        return int(raw_len) <= MAX_AUTO_READ_BYTES
    except ValueError:
        return True


def create_httpx_event_hooks(verbosity: int) -> dict[str, list[Any]]:
    """根据话痨等级构建 httpx.AsyncClient 的 request/response 事件钩子。"""
    level = clamp_verbosity(verbosity)
    if level <= 0:
        return {}

    async def on_request(request: httpx.Request) -> None:
        request.extensions["_vap_start_time"] = time.perf_counter()
        if level >= 2:
            logger.debug(
                f"UPSTREAM >>> {request.method} {request.url} "
                f"headers={redact_headers(request.headers)}"
            )
        if level >= 3:
            content_type = request.headers.get("content-type", "")
            if _is_binary_content_type(content_type):
                length_hint = request.headers.get("content-length", "unknown")
                logger.debug(
                    f"UPSTREAM >>> body <binary content-type={content_type.split(';', 1)[0]} "
                    f"content-length={length_hint}>"
                )
            else:
                try:
                    raw = request.content
                except httpx.RequestNotRead:
                    raw = b""
                if raw:
                    preview = format_body_preview(raw, content_type, MAX_BODY_PREVIEW_BYTES)
                    logger.debug(f"UPSTREAM >>> body {preview}")

    async def on_response(response: httpx.Response) -> None:
        req = response.request
        started = req.extensions.get("_vap_start_time")
        elapsed_ms = (time.perf_counter() - started) * 1000.0 if started is not None else -1.0
        elapsed_part = f" ({elapsed_ms:.1f}ms)" if elapsed_ms >= 0 else ""

        content_type = response.headers.get("content-type", "")
        is_sse = "text/event-stream" in content_type.lower()
        is_error = response.status_code >= 400

        logger.debug(
            f"UPSTREAM <<< {req.method} {req.url} -> {response.status_code}{elapsed_part}"
        )

        if level >= 2:
            logger.debug(
                f"UPSTREAM <<< headers={redact_headers(response.headers)}"
            )

        if is_sse:
            return

        if is_error and _content_length_ok(response.headers):
            try:
                await response.aread()
            except Exception as exc:
                logger.debug(f"UPSTREAM <<< failed to read error body: {exc}")
                return
            if level >= 2:
                body_preview = format_body_preview(
                    response.content, content_type, MAX_ERROR_BODY_BYTES
                )
                logger.debug(f"UPSTREAM <<< error body {body_preview}")
            else:
                summary = _extract_error_summary(response)
                logger.debug(f"UPSTREAM <<< error {summary}")
        elif level >= 3:
            if _is_binary_content_type(content_type) or not _content_length_ok(response.headers):
                length_hint = response.headers.get("content-length", "unknown")
                logger.debug(
                    f"UPSTREAM <<< body <skipped content-type={content_type.split(';', 1)[0] or 'unknown'} "
                    f"content-length={length_hint}>"
                )
                return
            try:
                await response.aread()
            except Exception as exc:
                logger.debug(f"UPSTREAM <<< failed to read response body: {exc}")
                return
            preview = format_body_preview(
                response.content, content_type, MAX_BODY_PREVIEW_BYTES
            )
            logger.debug(f"UPSTREAM <<< body {preview}")

    return {"request": [on_request], "response": [on_response]}
