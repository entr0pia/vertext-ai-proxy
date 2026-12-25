import asyncio
from collections import OrderedDict
from collections.abc import AsyncGenerator, Iterable
import json
import logging
import mimetypes
import re
import time
from typing import Any
import uuid

from fastapi import Response
from fastapi.responses import JSONResponse, StreamingResponse

from vertext_ai_proxy.core.exceptions import OpenAIAPIException
from vertext_ai_proxy.models import (
    should_enable_thinking_summary,
    supports_thinking_summary,
)
from vertext_ai_proxy.schemas.responses import (
    ResponseCreateRequest,
    ResponseDeleteResult,
)
from vertext_ai_proxy.services.interactions_adapter import (
    SKIP_THOUGHT_SIGNATURE_VALIDATOR,
    InteractionsSSETranslator,
    build_openai_response_object,
    empty_usage,
    extract_interaction_call_metadata,
    pick_non_empty,
    strip_model_prefix,
    translate_interaction_to_openai_response,
    translate_request_to_interactions,
)
from vertext_ai_proxy.services.response_store import ActiveResponseHandle, ResponseStore
from vertext_ai_proxy.services.vertex_client import VertexClient

logger = logging.getLogger(__name__)

_DATA_URI_RE = re.compile(r"^data:([^;]+);base64,(.+)$", re.DOTALL)
_DEFAULT_CALL_NAME_CACHE_LIMIT = 2000
_DEFAULT_INTERACTIONS_403_COOLDOWN_SECONDS = 300.0

# Vertex AI v1beta1 Interactions API 不支持的历史对话模型集合与前缀。
# 新代对话模型默认原生支持 Interactions API，此清单仅覆盖已冻结的遗留模型。
INTERACTIONS_UNSUPPORTED_MODEL_PREFIXES: tuple[str, ...] = (
    "gemini-1.5-",
    "gemini-2.0-",
    "gemini-2.5-",
)
INTERACTIONS_UNSUPPORTED_MODELS: frozenset[str] = frozenset(
    {
        "gemini-3-flash-preview",
        "gemini-3-pro-preview",
    }
)


def is_interactions_unsupported_model(
    model: str,
    extra_models: Iterable[str] | None = None,
) -> bool:
    """判断模型是否属于不支持 Vertex AI Interactions API 的模型。

    默认覆盖内置的已冻结历史对话模型清单，并叠加配置文件中用户手动补充的
    `proxy.interactions_unsupported_models`（支持精确模型名及末尾 `*` 前缀通配，
    自动忽略 `google/` 前缀与大小写）。
    """
    normalized = strip_model_prefix(model).strip().lower()
    if not normalized:
        return False
    if normalized in INTERACTIONS_UNSUPPORTED_MODELS:
        return True
    if normalized.startswith(INTERACTIONS_UNSUPPORTED_MODEL_PREFIXES):
        return True
    if extra_models:
        for raw_pattern in extra_models:
            pattern = strip_model_prefix(raw_pattern).strip().lower()
            if not pattern:
                continue
            if pattern.endswith("*"):
                prefix = pattern[:-1]
                if prefix and normalized.startswith(prefix):
                    return True
            elif normalized == pattern:
                return True
    return False


class ResponseService:
    """将 OpenAI Responses API 路由至 Vertex AI 原生 Interactions API 或本地 :generateContent 后端。"""

    def __init__(
        self,
        client: VertexClient,
        store: ResponseStore | None = None,
        interactions_cooldown_seconds: float = _DEFAULT_INTERACTIONS_403_COOLDOWN_SECONDS,
    ) -> None:
        self.client = client
        self.store = store or ResponseStore(
            max_items=client.config.proxy.response_store_max_items,
            ttl_seconds=client.config.proxy.response_store_ttl_seconds,
        )
        self._interactions_cooldown_seconds = interactions_cooldown_seconds
        self._interactions_cooldown_until: float = 0.0
        self._interaction_call_names: OrderedDict[str, str] = OrderedDict()
        self._thought_signatures: OrderedDict[str, str] = OrderedDict()
        self._active_interactions: dict[str, ActiveResponseHandle] = {}

    @property
    def backend_mode(self) -> str:
        return self.client.config.proxy.responses_backend

    def _is_interactions_in_cooldown(self) -> bool:
        return time.monotonic() < self._interactions_cooldown_until

    def _enter_interactions_cooldown(self, reason: str) -> None:
        self._interactions_cooldown_until = (
            time.monotonic() + self._interactions_cooldown_seconds
        )
        logger.warning(
            "Vertex AI Interactions API returned HTTP 403 (%s); "
            "falling back to local :generateContent + ResponseStore backend "
            "for %.0fs (auto mode). Grant roles/aiplatform.user to enable native Interactions.",
            reason,
            self._interactions_cooldown_seconds,
        )

    @staticmethod
    def _remember_lru_mapping(cache: OrderedDict[str, str], mapping: dict[str, str]) -> None:
        for key, value in mapping.items():
            if not key or not value:
                continue
            if key in cache:
                cache.move_to_end(key)
            cache[key] = value
        while len(cache) > _DEFAULT_CALL_NAME_CACHE_LIMIT:
            cache.popitem(last=False)

    def _remember_function_calls(self, mapping: dict[str, str]) -> None:
        self._remember_lru_mapping(self._interaction_call_names, mapping)

    def _remember_thought_signatures(self, mapping: dict[str, str]) -> None:
        self._remember_lru_mapping(self._thought_signatures, mapping)

    def _should_route_id_to_local(self, response_id: str) -> bool:
        mode = self.backend_mode
        if mode == "local":
            return True
        if mode == "interactions":
            return False
        # auto 模式：本地生成 ID 固定以 resp_ 开头，或已命中本地存储/活动表
        if response_id.startswith("resp_"):
            return True
        return self.store.get_response_or_active(response_id) is not None

    async def create_response(self, request: ResponseCreateRequest) -> Response:
        mode = self.backend_mode
        if mode == "local":
            return await self._create_local(request)

        if mode == "auto":
            prev_id = request.previous_response_id
            if prev_id and (
                prev_id.startswith("resp_") or self.store.get(prev_id) is not None
            ):
                return await self._create_local(request)
            if self._is_interactions_in_cooldown():
                return await self._create_local(request)
            if not prev_id and is_interactions_unsupported_model(
                request.model,
                extra_models=self.client.config.proxy.interactions_unsupported_models,
            ):
                logger.info(
                    "Model '%s' is marked as unsupported by Vertex AI Interactions API; "
                    "routing directly to local :generateContent + ResponseStore backend (auto mode).",
                    request.model,
                )
                return await self._create_local(request)
            return await self._create_interactions(request, allow_403_fallback=True)

        # mode == "interactions"
        return await self._create_interactions(request, allow_403_fallback=False)

    async def _resolve_interaction_history(
        self, request: ResponseCreateRequest
    ) -> tuple[dict[str, str], dict[str, str]]:
        known_names = dict(self._interaction_call_names)
        known_sigs = dict(self._thought_signatures)
        if not isinstance(request.input, list):
            return known_names, known_sigs

        missing_call_ids: set[str] = set()
        missing_sig_ids: set[str] = set()
        for item in request.input:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "function_call":
                call_id = str(item.get("call_id") or item.get("id") or "")
                fn_name = str(item.get("name") or "")
                if call_id and fn_name:
                    known_names[call_id] = fn_name
                raw_sig = pick_non_empty(
                    item.get("thought_signature"), item.get("signature")
                )
                if call_id and raw_sig is not None:
                    known_sigs[call_id] = raw_sig
                elif call_id and call_id not in known_sigs:
                    missing_sig_ids.add(call_id)
            elif item_type == "function_call_output":
                call_id = str(item.get("call_id") or "")
                if call_id and not item.get("name") and call_id not in known_names:
                    missing_call_ids.add(call_id)

        if (
            (missing_call_ids or missing_sig_ids)
            and request.previous_response_id
            and not request.previous_response_id.startswith("resp_")
        ):
            try:
                url = self.client.get_interaction_url(request.previous_response_id)
                headers = await self.client.get_auth_headers()
                resp = await self.client.http_client.get(
                    url,
                    headers=headers,
                    timeout=self.client.config.gcp.timeout_seconds,
                )
                if resp.status_code == 200:
                    recovered_names, recovered_sigs = extract_interaction_call_metadata(resp.json())
                    self._remember_function_calls(recovered_names)
                    self._remember_thought_signatures(recovered_sigs)
                    known_names.update(recovered_names)
                    known_sigs.update(recovered_sigs)
            except Exception as exc:
                logger.debug(
                    "Best-effort interaction metadata recovery via GET /interactions/%s failed: %s",
                    request.previous_response_id,
                    exc,
                )
        return known_names, known_sigs

    async def _create_interactions(
        self,
        request: ResponseCreateRequest,
        allow_403_fallback: bool,
    ) -> Response:
        function_call_names, thought_signatures = await self._resolve_interaction_history(request)
        payload = translate_request_to_interactions(
            request=request,
            function_call_names=function_call_names,
            stream=request.stream,
            thinking_summary_mode=self.client.config.proxy.thinking_summary_mode,
            thought_signatures=thought_signatures,
        )
        self._remember_function_calls(function_call_names)
        self._remember_thought_signatures(thought_signatures)

        if request.stream:
            return await self._handle_interactions_streaming(
                request=request,
                payload=payload,
                allow_403_fallback=allow_403_fallback,
            )
        return await self._handle_interactions_non_streaming(
            request=request,
            payload=payload,
            allow_403_fallback=allow_403_fallback,
        )

    async def _handle_interactions_non_streaming(
        self,
        request: ResponseCreateRequest,
        payload: dict[str, Any],
        allow_403_fallback: bool,
    ) -> Response:
        target_url = self.client.get_interactions_url()
        headers = await self.client.get_auth_headers()

        try:
            resp = await self.client.http_client.post(
                target_url,
                headers=headers,
                json=payload,
                timeout=self.client.config.gcp.timeout_seconds,
            )
        except Exception as exc:
            logger.error(f"Failed to connect to Vertex AI Interactions API: {exc}")
            raise OpenAIAPIException(
                status_code=502,
                message=f"Failed to connect to Vertex AI: {str(exc)}",
                code="upstream_connect_error",
                err_type="api_error",
            )

        if resp.status_code == 403 and allow_403_fallback:
            err_msg = self.client.extract_upstream_error_message(resp)
            self._enter_interactions_cooldown(err_msg)
            return await self._create_local(request)

        if resp.status_code != 200:
            err_msg = self.client.extract_upstream_error_message(resp)
            logger.error(
                f"Vertex AI Interactions API returned error {resp.status_code}: {err_msg}"
            )
            raise OpenAIAPIException(
                status_code=resp.status_code,
                message=f"Vertex AI Responses error: {err_msg}",
                code="upstream_error",
                err_type="api_error",
            )

        interaction_json = resp.json()
        discovered_calls: dict[str, str] = {}
        discovered_sigs: dict[str, str] = {}
        openai_resp = translate_interaction_to_openai_response(
            interaction=interaction_json,
            request=request,
            function_call_names=discovered_calls,
            thought_signatures=discovered_sigs,
        )
        self._remember_function_calls(discovered_calls)
        self._remember_thought_signatures(discovered_sigs)
        return JSONResponse(status_code=200, content=openai_resp)

    async def _handle_interactions_streaming(
        self,
        request: ResponseCreateRequest,
        payload: dict[str, Any],
        allow_403_fallback: bool,
    ) -> Response:
        target_url = self.client.get_interactions_url()
        headers = await self.client.get_auth_headers(
            extra={"Accept-Encoding": "identity", "Accept": "text/event-stream"}
        )

        req = self.client.http_client.build_request(
            "POST",
            target_url,
            headers=headers,
            json=payload,
            timeout=self.client.config.gcp.timeout_seconds,
        )
        try:
            upstream_response = await self.client.http_client.send(req, stream=True)
        except Exception as exc:
            logger.error(f"Failed to connect to Vertex AI Interactions streaming API: {exc}")
            raise OpenAIAPIException(
                status_code=502,
                message=f"Failed to connect to Vertex AI: {str(exc)}",
                code="upstream_connect_error",
                err_type="api_error",
            )

        if upstream_response.status_code != 200:
            await upstream_response.aread()
            await upstream_response.aclose()
            err_msg = self.client.extract_upstream_error_message(upstream_response)
            if upstream_response.status_code == 403 and allow_403_fallback:
                self._enter_interactions_cooldown(err_msg)
                return await self._create_local(request)
            raise OpenAIAPIException(
                status_code=upstream_response.status_code,
                message=f"Vertex AI Responses streaming error: {err_msg}",
                code="upstream_error",
                err_type="api_error",
            )

        discovered_calls: dict[str, str] = {}
        discovered_sigs: dict[str, str] = {}
        translator = InteractionsSSETranslator(
            request=request,
            function_call_names=discovered_calls,
            thought_signatures=discovered_sigs,
        )
        cancel_event = asyncio.Event()
        registered_id: str | None = None

        async def sse_generator() -> AsyncGenerator[str, None]:
            nonlocal registered_id
            try:
                async for raw_line in upstream_response.aiter_lines():
                    if cancel_event.is_set():
                        break

                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue

                    try:
                        event_json = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event_json, dict):
                        continue

                    frames = translator.process_event(event_json)
                    if registered_id is None and translator.created_emitted:
                        registered_id = translator.response_id
                        self._active_interactions[registered_id] = ActiveResponseHandle(
                            response_id=registered_id,
                            cancel_event=cancel_event,
                            partial_response=build_openai_response_object(
                                response_id=registered_id,
                                created_at=translator.created_at,
                                status="in_progress",
                                model=request.model,
                                output_items=[],
                                output_text="",
                                usage=empty_usage(),
                                request=request,
                            ),
                            store_on_cancel=request.store,
                        )
                    for frame in frames:
                        yield frame

                self._remember_function_calls(discovered_calls)
                self._remember_thought_signatures(discovered_sigs)
                for frame in translator.finalize_if_needed(cancelled=cancel_event.is_set()):
                    yield frame
            except Exception as exc:
                logger.error(f"Error during Interactions SSE stream translation: {exc}")
                failed_resp = build_openai_response_object(
                    response_id=translator.response_id,
                    created_at=translator.created_at,
                    status="failed",
                    model=request.model,
                    output_items=translator.output_items,
                    output_text=translator.accumulated_text,
                    usage=translator.latest_usage,
                    request=request,
                    error={"code": "internal_error", "message": str(exc)},
                )
                yield translator._emit("response.failed", {"response": failed_resp})
            finally:
                self._remember_function_calls(discovered_calls)
                self._remember_thought_signatures(discovered_sigs)
                if registered_id is not None:
                    self._active_interactions.pop(registered_id, None)
                await upstream_response.aclose()

        return StreamingResponse(
            sse_generator(),
            status_code=200,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def _create_local(self, request: ResponseCreateRequest) -> Response:
        # 1. 恢复 previous_response_id 上下文（如提供）
        prior_contents: list[dict[str, Any]] = []
        function_call_names: dict[str, str] = {}
        if request.previous_response_id:
            prev_record = self.store.get(request.previous_response_id)
            if prev_record is None:
                raise OpenAIAPIException(
                    status_code=404,
                    message=f"Previous response '{request.previous_response_id}' not found.",
                    code="not_found",
                    param="previous_response_id",
                    err_type="invalid_request_error",
                )
            prior_contents = [dict(c) for c in prev_record.gemini_contents]
            function_call_names = dict(prev_record.function_call_names)

        # 2. 翻译为 Vertex AI :generateContent 请求体
        system_texts, new_contents = self._translate_inputs(
            request.input,
            request.instructions,
            function_call_names,
        )
        all_contents = prior_contents + new_contents
        if not all_contents:
            raise OpenAIAPIException(
                status_code=400,
                message="Input must contain at least one non-empty user or tool content item.",
                code="invalid_parameter",
                param="input",
                err_type="invalid_request_error",
            )

        payload = self._build_vertex_payload(request, system_texts, all_contents)
        response_id = f"resp_{uuid.uuid4().hex[:24]}"
        created_at = int(time.time())

        if request.stream:
            return await self._handle_streaming(
                request=request,
                payload=payload,
                response_id=response_id,
                created_at=created_at,
                all_contents=all_contents,
                function_call_names=function_call_names,
            )

        return await self._handle_non_streaming(
            request=request,
            payload=payload,
            response_id=response_id,
            created_at=created_at,
            all_contents=all_contents,
            function_call_names=function_call_names,
        )

    async def get_response(self, response_id: str) -> JSONResponse:
        if self._should_route_id_to_local(response_id):
            result = self.store.get_response_or_active(response_id)
            if result is None:
                raise OpenAIAPIException(
                    status_code=404,
                    message=f"Response '{response_id}' not found.",
                    code="not_found",
                    param="response_id",
                    err_type="invalid_request_error",
                )
            return JSONResponse(status_code=200, content=result)

        url = self.client.get_interaction_url(response_id)
        headers = await self.client.get_auth_headers()
        try:
            resp = await self.client.http_client.get(
                url,
                headers=headers,
                timeout=self.client.config.gcp.timeout_seconds,
            )
        except Exception as exc:
            logger.error(f"Failed to retrieve Vertex AI interaction '{response_id}': {exc}")
            raise OpenAIAPIException(
                status_code=502,
                message=f"Failed to connect to Vertex AI: {str(exc)}",
                code="upstream_connect_error",
                err_type="api_error",
            )

        if resp.status_code == 404:
            raise OpenAIAPIException(
                status_code=404,
                message=f"Response '{response_id}' not found.",
                code="not_found",
                param="response_id",
                err_type="invalid_request_error",
            )
        if resp.status_code != 200:
            err_msg = self.client.extract_upstream_error_message(resp)
            raise OpenAIAPIException(
                status_code=resp.status_code,
                message=f"Vertex AI Responses error: {err_msg}",
                code="upstream_error",
                err_type="api_error",
            )

        discovered_calls: dict[str, str] = {}
        translated = translate_interaction_to_openai_response(
            interaction=resp.json(),
            function_call_names=discovered_calls,
        )
        self._remember_function_calls(discovered_calls)
        return JSONResponse(status_code=200, content=translated)

    async def delete_response(self, response_id: str) -> JSONResponse:
        if self._should_route_id_to_local(response_id):
            deleted = self.store.delete(response_id)
            if not deleted:
                raise OpenAIAPIException(
                    status_code=404,
                    message=f"Response '{response_id}' not found.",
                    code="not_found",
                    param="response_id",
                    err_type="invalid_request_error",
                )
            payload = ResponseDeleteResult(id=response_id)
            return JSONResponse(status_code=200, content=payload.model_dump())

        active = self._active_interactions.pop(response_id, None)
        if active is not None:
            active.cancel_event.set()
            if active.task and not active.task.done():
                active.task.cancel()

        url = self.client.get_interaction_url(response_id)
        headers = await self.client.get_auth_headers()
        try:
            resp = await self.client.http_client.delete(
                url,
                headers=headers,
                timeout=self.client.config.gcp.timeout_seconds,
            )
        except Exception as exc:
            logger.error(f"Failed to delete Vertex AI interaction '{response_id}': {exc}")
            raise OpenAIAPIException(
                status_code=502,
                message=f"Failed to connect to Vertex AI: {str(exc)}",
                code="upstream_connect_error",
                err_type="api_error",
            )

        if resp.status_code == 404:
            raise OpenAIAPIException(
                status_code=404,
                message=f"Response '{response_id}' not found.",
                code="not_found",
                param="response_id",
                err_type="invalid_request_error",
            )
        if resp.status_code not in (200, 204):
            err_msg = self.client.extract_upstream_error_message(resp)
            raise OpenAIAPIException(
                status_code=resp.status_code,
                message=f"Vertex AI Responses error: {err_msg}",
                code="upstream_error",
                err_type="api_error",
            )

        payload = ResponseDeleteResult(id=response_id)
        return JSONResponse(status_code=200, content=payload.model_dump())

    async def cancel_response(self, response_id: str) -> JSONResponse:
        if self._should_route_id_to_local(response_id):
            cancelled = self.store.cancel(response_id)
            if cancelled is None:
                raise OpenAIAPIException(
                    status_code=404,
                    message=f"Response '{response_id}' not found.",
                    code="not_found",
                    param="response_id",
                    err_type="invalid_request_error",
                )
            return JSONResponse(status_code=200, content=cancelled)

        active = self._active_interactions.get(response_id)
        if active is not None:
            active.cancel_event.set()
            if active.task and not active.task.done():
                active.task.cancel()

        url = self.client.get_interaction_cancel_url(response_id)
        headers = await self.client.get_auth_headers()
        try:
            resp = await self.client.http_client.post(
                url,
                headers=headers,
                timeout=self.client.config.gcp.timeout_seconds,
            )
        except Exception as exc:
            logger.error(f"Failed to cancel Vertex AI interaction '{response_id}': {exc}")
            raise OpenAIAPIException(
                status_code=502,
                message=f"Failed to connect to Vertex AI: {str(exc)}",
                code="upstream_connect_error",
                err_type="api_error",
            )

        if resp.status_code == 404:
            raise OpenAIAPIException(
                status_code=404,
                message=f"Response '{response_id}' not found.",
                code="not_found",
                param="response_id",
                err_type="invalid_request_error",
            )
        if resp.status_code != 200:
            err_msg = self.client.extract_upstream_error_message(resp)
            raise OpenAIAPIException(
                status_code=resp.status_code,
                message=f"Vertex AI Responses error: {err_msg}",
                code="upstream_error",
                err_type="api_error",
            )

        translated = translate_interaction_to_openai_response(interaction=resp.json())
        return JSONResponse(status_code=200, content=translated)

    async def _handle_non_streaming(
        self,
        request: ResponseCreateRequest,
        payload: dict[str, Any],
        response_id: str,
        created_at: int,
        all_contents: list[dict[str, Any]],
        function_call_names: dict[str, str],
    ) -> JSONResponse:
        target_url = self.client.get_generate_content_url(request.model, stream=False)
        headers = await self.client.get_auth_headers()

        initial_resp = self._build_openai_response(
            request=request,
            response_id=response_id,
            created_at=created_at,
            status="in_progress",
            output_items=[],
            output_text="",
            usage=self._empty_usage(),
        )

        async def _do_post() -> Any:
            return await self.client.http_client.post(
                target_url,
                headers=headers,
                json=payload,
                timeout=self.client.config.gcp.timeout_seconds,
            )

        task = asyncio.create_task(_do_post())
        handle = self.store.register_active(
            response_id=response_id,
            initial_response=initial_resp,
            task=task,
            store_on_cancel=request.store,
        )

        try:
            resp = await task
        except asyncio.CancelledError:
            cancelled_resp = self._build_openai_response(
                request=request,
                response_id=response_id,
                created_at=created_at,
                status="cancelled",
                output_items=[],
                output_text="",
                usage=self._empty_usage(),
            )
            if request.store:
                self.store.save(
                    response_id=response_id,
                    response=cancelled_resp,
                    gemini_contents=all_contents,
                    function_call_names=function_call_names,
                )
            return JSONResponse(status_code=200, content=cancelled_resp)
        except Exception as e:
            logger.error(f"Failed to connect to Vertex AI generateContent: {e}")
            raise OpenAIAPIException(
                status_code=502,
                message=f"Failed to connect to Vertex AI: {str(e)}",
                code="upstream_connect_error",
                err_type="api_error",
            )
        finally:
            self.store.unregister_active(response_id)

        if handle.cancel_event.is_set():
            cancelled_resp = self._build_openai_response(
                request=request,
                response_id=response_id,
                created_at=created_at,
                status="cancelled",
                output_items=[],
                output_text="",
                usage=self._empty_usage(),
            )
            if request.store:
                self.store.save(
                    response_id=response_id,
                    response=cancelled_resp,
                    gemini_contents=all_contents,
                    function_call_names=function_call_names,
                )
            return JSONResponse(status_code=200, content=cancelled_resp)

        if resp.status_code != 200:
            err_msg = self.client.extract_upstream_error_message(resp)
            logger.error(
                f"Vertex AI generateContent returned error {resp.status_code}: {err_msg}"
            )
            raise OpenAIAPIException(
                status_code=resp.status_code,
                message=f"Vertex AI Responses error: {err_msg}",
                code="upstream_error",
                err_type="api_error",
            )

        resp_json = resp.json()
        discovered_sigs: dict[str, str] = {}
        output_items, combined_text, model_parts, usage, reasoning_summary = (
            self._parse_vertex_response(
                resp_json, function_call_names, discovered_sigs
            )
        )
        self._remember_function_calls(function_call_names)
        self._remember_thought_signatures(discovered_sigs)

        final_resp = self._build_openai_response(
            request=request,
            response_id=response_id,
            created_at=created_at,
            status="completed",
            output_items=output_items,
            output_text=combined_text,
            usage=usage,
            reasoning_summary=reasoning_summary,
        )

        if request.store:
            updated_contents = list(all_contents)
            if model_parts:
                updated_contents.append({"role": "model", "parts": model_parts})
            self.store.save(
                response_id=response_id,
                response=final_resp,
                gemini_contents=updated_contents,
                function_call_names=function_call_names,
            )

        return JSONResponse(status_code=200, content=final_resp)

    async def _handle_streaming(
        self,
        request: ResponseCreateRequest,
        payload: dict[str, Any],
        response_id: str,
        created_at: int,
        all_contents: list[dict[str, Any]],
        function_call_names: dict[str, str],
    ) -> Response:
        target_url = self.client.get_generate_content_url(request.model, stream=True)
        headers = await self.client.get_auth_headers(
            extra={"Accept-Encoding": "identity", "Accept": "text/event-stream"}
        )

        req = self.client.http_client.build_request(
            "POST",
            target_url,
            headers=headers,
            json=payload,
            timeout=self.client.config.gcp.timeout_seconds,
        )
        try:
            upstream_response = await self.client.http_client.send(req, stream=True)
        except Exception as e:
            logger.error(f"Failed to connect to Vertex AI streamGenerateContent: {e}")
            raise OpenAIAPIException(
                status_code=502,
                message=f"Failed to connect to Vertex AI: {str(e)}",
                code="upstream_connect_error",
                err_type="api_error",
            )

        if upstream_response.status_code != 200:
            await upstream_response.aread()
            await upstream_response.aclose()
            err_msg = self.client.extract_upstream_error_message(upstream_response)
            raise OpenAIAPIException(
                status_code=upstream_response.status_code,
                message=f"Vertex AI Responses streaming error: {err_msg}",
                code="upstream_error",
                err_type="api_error",
            )

        initial_resp = self._build_openai_response(
            request=request,
            response_id=response_id,
            created_at=created_at,
            status="in_progress",
            output_items=[],
            output_text="",
            usage=self._empty_usage(),
        )
        handle = self.store.register_active(
            response_id=response_id,
            initial_response=initial_resp,
            store_on_cancel=request.store,
        )

        async def sse_generator() -> AsyncGenerator[str, None]:
            seq = 0

            def _emit(event_type: str, data: dict[str, Any]) -> str:
                nonlocal seq
                data["type"] = event_type
                data["sequence_number"] = seq
                seq += 1
                return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

            output_items: list[dict[str, Any]] = []
            model_parts: list[dict[str, Any]] = []
            thought_chunks: list[str] = []
            discovered_sigs: dict[str, str] = {}
            latest_thought_sig: str | None = None
            accumulated_text = ""
            text_item_id: str | None = None
            text_output_index: int | None = None
            latest_usage = self._empty_usage()

            try:
                yield _emit("response.created", {"response": initial_resp})
                yield _emit("response.in_progress", {"response": initial_resp})

                async for raw_line in upstream_response.aiter_lines():
                    if handle.cancel_event.is_set():
                        break

                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue

                    try:
                        chunk_json = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    usage_meta = chunk_json.get("usageMetadata")
                    if isinstance(usage_meta, dict):
                        latest_usage = self._extract_usage(usage_meta)

                    candidates = chunk_json.get("candidates") or []
                    if not candidates:
                        continue
                    parts = (candidates[0].get("content") or {}).get("parts") or []

                    for part in parts:
                        part_sig = pick_non_empty(part.get("thoughtSignature"))
                        if part_sig is not None:
                            latest_thought_sig = part_sig

                        if "text" in part and isinstance(part["text"], str):
                            delta_text = part["text"]
                            if not delta_text:
                                continue
                            if part.get("thought") is True:
                                thought_chunks.append(delta_text)
                                continue
                            if text_item_id is None:
                                text_item_id = f"msg_{uuid.uuid4().hex[:24]}"
                                text_output_index = len(output_items)
                                msg_item: dict[str, Any] = {
                                    "id": text_item_id,
                                    "type": "message",
                                    "status": "in_progress",
                                    "role": "assistant",
                                    "content": [],
                                }
                                output_items.append(msg_item)
                                yield _emit(
                                    "response.output_item.added",
                                    {
                                        "output_index": text_output_index,
                                        "item": msg_item,
                                    },
                                )
                                yield _emit(
                                    "response.content_part.added",
                                    {
                                        "item_id": text_item_id,
                                        "output_index": text_output_index,
                                        "content_index": 0,
                                        "part": {
                                            "type": "output_text",
                                            "text": "",
                                            "annotations": [],
                                        },
                                    },
                                )

                            accumulated_text += delta_text
                            yield _emit(
                                "response.output_text.delta",
                                {
                                    "item_id": text_item_id,
                                    "output_index": text_output_index,
                                    "content_index": 0,
                                    "delta": delta_text,
                                },
                            )

                        elif "functionCall" in part and isinstance(part["functionCall"], dict):
                            fn_call = part["functionCall"]
                            fn_name = str(fn_call.get("name", ""))
                            fn_args = fn_call.get("args") or {}
                            args_str = json.dumps(fn_args, ensure_ascii=False)
                            call_id = f"call_{uuid.uuid4().hex[:24]}"
                            fc_id = f"fc_{uuid.uuid4().hex[:24]}"
                            function_call_names[call_id] = fn_name
                            fc_sig = pick_non_empty(part.get("thoughtSignature"), latest_thought_sig)
                            fc_model_part: dict[str, Any] = {
                                "functionCall": {"name": fn_name, "args": fn_args}
                            }
                            if fc_sig is not None:
                                fc_model_part["thoughtSignature"] = fc_sig
                                discovered_sigs[call_id] = fc_sig
                            model_parts.append(fc_model_part)

                            fc_output_index = len(output_items)
                            fc_item_start: dict[str, Any] = {
                                "id": fc_id,
                                "type": "function_call",
                                "status": "in_progress",
                                "call_id": call_id,
                                "name": fn_name,
                                "arguments": "",
                            }
                            output_items.append(fc_item_start)
                            yield _emit(
                                "response.output_item.added",
                                {
                                    "output_index": fc_output_index,
                                    "item": fc_item_start,
                                },
                            )
                            yield _emit(
                                "response.function_call_arguments.delta",
                                {
                                    "item_id": fc_id,
                                    "output_index": fc_output_index,
                                    "delta": args_str,
                                },
                            )
                            yield _emit(
                                "response.function_call_arguments.done",
                                {
                                    "item_id": fc_id,
                                    "output_index": fc_output_index,
                                    "arguments": args_str,
                                },
                            )
                            fc_item_done = {
                                **fc_item_start,
                                "status": "completed",
                                "arguments": args_str,
                            }
                            output_items[fc_output_index] = fc_item_done
                            yield _emit(
                                "response.output_item.done",
                                {
                                    "output_index": fc_output_index,
                                    "item": fc_item_done,
                                },
                            )

                # 收尾打开的文本输出项
                if text_item_id is not None and text_output_index is not None:
                    model_parts.insert(0, {"text": accumulated_text})
                    final_part = {
                        "type": "output_text",
                        "text": accumulated_text,
                        "annotations": [],
                    }
                    yield _emit(
                        "response.output_text.done",
                        {
                            "item_id": text_item_id,
                            "output_index": text_output_index,
                            "content_index": 0,
                            "text": accumulated_text,
                        },
                    )
                    yield _emit(
                        "response.content_part.done",
                        {
                            "item_id": text_item_id,
                            "output_index": text_output_index,
                            "content_index": 0,
                            "part": final_part,
                        },
                    )
                    done_msg_item = {
                        "id": text_item_id,
                        "type": "message",
                        "status": "cancelled" if handle.cancel_event.is_set() else "completed",
                        "role": "assistant",
                        "content": [final_part],
                    }
                    output_items[text_output_index] = done_msg_item
                    yield _emit(
                        "response.output_item.done",
                        {
                            "output_index": text_output_index,
                            "item": done_msg_item,
                        },
                    )

                final_status = "cancelled" if handle.cancel_event.is_set() else "completed"
                final_resp = self._build_openai_response(
                    request=request,
                    response_id=response_id,
                    created_at=created_at,
                    status=final_status,
                    output_items=output_items,
                    output_text=accumulated_text,
                    usage=latest_usage,
                    reasoning_summary="".join(thought_chunks) if thought_chunks else None,
                )

                if request.store:
                    updated_contents = list(all_contents)
                    if model_parts:
                        updated_contents.append({"role": "model", "parts": model_parts})
                    self.store.save(
                        response_id=response_id,
                        response=final_resp,
                        gemini_contents=updated_contents,
                        function_call_names=function_call_names,
                    )

                terminal_event = (
                    "response.incomplete" if final_status == "cancelled" else "response.completed"
                )
                yield _emit(terminal_event, {"response": final_resp})
            except Exception as exc:
                logger.error(f"Error during Responses SSE stream translation: {exc}")
                failed_resp = self._build_openai_response(
                    request=request,
                    response_id=response_id,
                    created_at=created_at,
                    status="failed",
                    output_items=output_items,
                    output_text=accumulated_text,
                    usage=latest_usage,
                    error={"code": "internal_error", "message": str(exc)},
                )
                yield _emit("response.failed", {"response": failed_resp})
            finally:
                self._remember_function_calls(function_call_names)
                self._remember_thought_signatures(discovered_sigs)
                self.store.unregister_active(response_id)
                await upstream_response.aclose()

        return StreamingResponse(
            sse_generator(),
            status_code=200,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    def _translate_inputs(
        self,
        raw_input: str | list[dict[str, Any]],
        instructions: str | None,
        function_call_names: dict[str, str],
    ) -> tuple[list[str], list[dict[str, Any]]]:
        system_texts: list[str] = []
        if instructions and instructions.strip():
            system_texts.append(instructions.strip())

        if isinstance(raw_input, str):
            return system_texts, [{"role": "user", "parts": [{"text": raw_input}]}]

        contents: list[dict[str, Any]] = []
        pending_reasoning_sig: str | None = None
        for item in raw_input:
            if not isinstance(item, dict):
                continue

            item_type = item.get("type")
            if item_type == "reasoning":
                pending_reasoning_sig = pick_non_empty(
                    item.get("encrypted_content"), pending_reasoning_sig
                )
                continue

            if item_type == "function_call":
                fn_name = str(item.get("name", ""))
                call_id = str(item.get("call_id") or item.get("id") or "")
                if call_id and fn_name:
                    function_call_names[call_id] = fn_name
                raw_args = item.get("arguments", "{}")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        parsed_args = {"raw": raw_args}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                fc_sig = pick_non_empty(
                    item.get("thought_signature"),
                    item.get("signature"),
                    self._thought_signatures.get(call_id) if call_id else None,
                    pending_reasoning_sig,
                    SKIP_THOUGHT_SIGNATURE_VALIDATOR,
                )
                fc_part: dict[str, Any] = {
                    "functionCall": {"name": fn_name, "args": parsed_args}
                }
                if fc_sig is not None:
                    fc_part["thoughtSignature"] = fc_sig
                contents.append(
                    {
                        "role": "model",
                        "parts": [fc_part],
                    }
                )
                continue

            if item_type == "function_call_output":
                pending_reasoning_sig = None
                call_id = str(item.get("call_id", ""))
                fn_name = str(item.get("name") or function_call_names.get(call_id, "unknown_function"))
                raw_output = item.get("output", "")
                response_payload: dict[str, Any]
                if isinstance(raw_output, dict):
                    response_payload = raw_output
                elif isinstance(raw_output, str):
                    try:
                        decoded = json.loads(raw_output)
                        response_payload = (
                            decoded if isinstance(decoded, dict) else {"result": decoded}
                        )
                    except json.JSONDecodeError:
                        response_payload = {"result": raw_output}
                else:
                    response_payload = {"result": raw_output}
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": fn_name,
                                    "response": response_payload,
                                }
                            }
                        ],
                    }
                )
                continue

            # 普通消息条目（user / assistant / system / developer）
            pending_reasoning_sig = None
            role = str(item.get("role", "user")).lower()
            raw_content = item.get("content", "")
            parts = self._translate_message_content(raw_content)

            if role in ("system", "developer"):
                for p in parts:
                    if "text" in p and p["text"].strip():
                        system_texts.append(p["text"].strip())
                continue

            gemini_role = "model" if role == "assistant" else "user"
            if parts:
                contents.append({"role": gemini_role, "parts": parts})

        return system_texts, contents

    def _translate_message_content(
        self, raw_content: str | list[dict[str, Any]] | Any
    ) -> list[dict[str, Any]]:
        if isinstance(raw_content, str):
            return [{"text": raw_content}] if raw_content else []
        if not isinstance(raw_content, list):
            return []

        parts: list[dict[str, Any]] = []
        for entry in raw_content:
            if isinstance(entry, str):
                if entry:
                    parts.append({"text": entry})
                continue
            if not isinstance(entry, dict):
                continue

            part_type = entry.get("type")
            if part_type in ("input_text", "output_text", "text"):
                text_val = entry.get("text", "")
                if isinstance(text_val, str) and text_val:
                    parts.append({"text": text_val})
            elif part_type in ("input_image", "image_url"):
                image_url_field = entry.get("image_url")
                url_str = (
                    image_url_field.get("url", "")
                    if isinstance(image_url_field, dict)
                    else str(image_url_field or "")
                )
                if url_str:
                    parts.append(self._image_url_to_part(url_str))
            elif part_type == "input_file":
                file_data = entry.get("file_data")
                if isinstance(file_data, str) and file_data:
                    m = _DATA_URI_RE.match(file_data.strip())
                    if m:
                        parts.append(
                            {"inlineData": {"mimeType": m.group(1), "data": m.group(2)}}
                        )
                    else:
                        mime = str(entry.get("mime_type") or "application/octet-stream")
                        parts.append({"inlineData": {"mimeType": mime, "data": file_data}})
        return parts

    @staticmethod
    def _image_url_to_part(url_str: str) -> dict[str, Any]:
        stripped = url_str.strip()
        match = _DATA_URI_RE.match(stripped)
        if match:
            return {
                "inlineData": {
                    "mimeType": match.group(1),
                    "data": match.group(2),
                }
            }
        guessed_mime, _ = mimetypes.guess_type(stripped)
        return {
            "fileData": {
                "mimeType": guessed_mime or "image/jpeg",
                "fileUri": stripped,
            }
        }

    def _build_vertex_payload(
        self,
        request: ResponseCreateRequest,
        system_texts: list[str],
        contents: list[dict[str, Any]],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"contents": contents}

        if system_texts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_texts)}]
            }

        gen_config: dict[str, Any] = {}
        if request.temperature is not None:
            gen_config["temperature"] = request.temperature
        if request.top_p is not None:
            gen_config["topP"] = request.top_p
        if request.max_output_tokens is not None:
            gen_config["maxOutputTokens"] = request.max_output_tokens

        # Reasoning effort & 思考摘要映射
        reasoning_effort: str | None = None
        reasoning_summary_pref: str | None = None
        if isinstance(request.reasoning, dict):
            if request.reasoning.get("effort"):
                reasoning_effort = str(request.reasoning["effort"]).strip().lower()
                if reasoning_effort != "none":
                    clean_model = request.model.split("/")[-1].lower()
                    if clean_model.startswith("gemini-2.5"):
                        budget_map = {"minimal": 512, "low": 1024, "medium": 4096, "high": 16384}
                        gen_config["thinkingConfig"] = {
                            "thinkingBudget": budget_map.get(reasoning_effort, 4096)
                        }
                    else:
                        level_map = {
                            "minimal": "LOW",
                            "low": "LOW",
                            "medium": "MEDIUM",
                            "high": "HIGH",
                        }
                        gen_config["thinkingConfig"] = {
                            "thinkingLevel": level_map.get(reasoning_effort, "MEDIUM")
                        }
            if request.reasoning.get("summary"):
                reasoning_summary_pref = str(request.reasoning["summary"]).strip().lower()

        include_thoughts: bool | None = None
        if reasoning_summary_pref in ("none", "off"):
            include_thoughts = False
        elif reasoning_summary_pref:
            include_thoughts = True
        elif (
            reasoning_effort != "none"
            and supports_thinking_summary(request.model)
            and should_enable_thinking_summary(
                self.client.config.proxy.thinking_summary_mode,
                bool(request.stream),
            )
        ):
            include_thoughts = True

        if include_thoughts is True:
            gen_config.setdefault("thinkingConfig", {})["includeThoughts"] = True
        elif include_thoughts is False and "thinkingConfig" in gen_config:
            gen_config["thinkingConfig"]["includeThoughts"] = False

        # Structured output (text.format) 映射
        if isinstance(request.text, dict) and isinstance(request.text.get("format"), dict):
            fmt = request.text["format"]
            fmt_type = fmt.get("type")
            if fmt_type == "json_object":
                gen_config["responseMimeType"] = "application/json"
            elif fmt_type == "json_schema":
                gen_config["responseMimeType"] = "application/json"
                if isinstance(fmt.get("schema"), dict):
                    gen_config["responseSchema"] = fmt["schema"]

        if gen_config:
            payload["generationConfig"] = gen_config

        # Function tools 映射
        if request.tools:
            fn_decls: list[dict[str, Any]] = []
            for tool in request.tools:
                if not isinstance(tool, dict) or tool.get("type") != "function":
                    continue
                fn_spec = tool.get("function") if isinstance(tool.get("function"), dict) else tool
                name = fn_spec.get("name")
                if not name:
                    continue
                decl: dict[str, Any] = {"name": name}
                if fn_spec.get("description"):
                    decl["description"] = fn_spec["description"]
                if isinstance(fn_spec.get("parameters"), dict):
                    decl["parameters"] = fn_spec["parameters"]
                fn_decls.append(decl)
            if fn_decls:
                payload["tools"] = [{"functionDeclarations": fn_decls}]

        # tool_choice 映射
        if request.tool_choice is not None:
            if isinstance(request.tool_choice, str):
                mode_map = {"auto": "AUTO", "none": "NONE", "required": "ANY"}
                mapped_mode = mode_map.get(request.tool_choice.lower())
                if mapped_mode:
                    payload["toolConfig"] = {
                        "functionCallingConfig": {"mode": mapped_mode}
                    }
            elif isinstance(request.tool_choice, dict):
                fn_name = request.tool_choice.get("name")
                if not fn_name and isinstance(request.tool_choice.get("function"), dict):
                    fn_name = request.tool_choice["function"].get("name")
                if fn_name:
                    payload["toolConfig"] = {
                        "functionCallingConfig": {
                            "mode": "ANY",
                            "allowedFunctionNames": [fn_name],
                        }
                    }

        return payload

    def _parse_vertex_response(
        self,
        resp_json: dict[str, Any],
        function_call_names: dict[str, str],
        thought_signatures: dict[str, str] | None = None,
    ) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]], dict[str, Any], str | None]:
        output_items: list[dict[str, Any]] = []
        text_chunks: list[str] = []
        thought_chunks: list[str] = []
        model_parts: list[dict[str, Any]] = []
        latest_thought_sig: str | None = None

        candidates = resp_json.get("candidates") or []
        if candidates:
            parts = (candidates[0].get("content") or {}).get("parts") or []
            for part in parts:
                part_sig = pick_non_empty(part.get("thoughtSignature"))
                if part_sig is not None:
                    latest_thought_sig = part_sig

                if "text" in part and isinstance(part["text"], str):
                    if part.get("thought") is True:
                        if part["text"]:
                            thought_chunks.append(part["text"])
                        continue
                    text_chunks.append(part["text"])
                    model_parts.append({"text": part["text"]})
                elif "functionCall" in part and isinstance(part["functionCall"], dict):
                    fn_call = part["functionCall"]
                    fn_name = str(fn_call.get("name", ""))
                    fn_args = fn_call.get("args") or {}
                    call_id = f"call_{uuid.uuid4().hex[:24]}"
                    function_call_names[call_id] = fn_name
                    fc_sig = pick_non_empty(part.get("thoughtSignature"), latest_thought_sig)
                    fc_model_part: dict[str, Any] = {
                        "functionCall": {"name": fn_name, "args": fn_args}
                    }
                    if fc_sig is not None:
                        fc_model_part["thoughtSignature"] = fc_sig
                        if thought_signatures is not None:
                            thought_signatures[call_id] = fc_sig
                    model_parts.append(fc_model_part)
                    output_items.append(
                        {
                            "id": f"fc_{uuid.uuid4().hex[:24]}",
                            "type": "function_call",
                            "status": "completed",
                            "call_id": call_id,
                            "name": fn_name,
                            "arguments": json.dumps(fn_args, ensure_ascii=False),
                        }
                    )

        combined_text = "".join(text_chunks)
        if combined_text or not output_items:
            output_items.insert(
                0,
                {
                    "id": f"msg_{uuid.uuid4().hex[:24]}",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": combined_text,
                            "annotations": [],
                        }
                    ],
                },
            )

        usage = self._extract_usage(resp_json.get("usageMetadata") or {})
        reasoning_summary = "".join(thought_chunks) if thought_chunks else None
        return output_items, combined_text, model_parts, usage, reasoning_summary

    @staticmethod
    def _empty_usage() -> dict[str, Any]:
        return {
            "input_tokens": 0,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 0,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 0,
        }

    @staticmethod
    def _extract_usage(usage_meta: dict[str, Any]) -> dict[str, Any]:
        input_tokens = int(usage_meta.get("promptTokenCount", 0) or 0)
        output_tokens = int(usage_meta.get("candidatesTokenCount", 0) or 0)
        reasoning_tokens = int(usage_meta.get("thoughtsTokenCount", 0) or 0)
        cached_tokens = int(usage_meta.get("cachedContentTokenCount", 0) or 0)
        total_tokens = int(
            usage_meta.get("totalTokenCount", input_tokens + output_tokens + reasoning_tokens) or 0
        )
        return {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": cached_tokens},
            "output_tokens": output_tokens + reasoning_tokens,
            "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "total_tokens": total_tokens,
        }

    @staticmethod
    def _build_openai_response(
        request: ResponseCreateRequest,
        response_id: str,
        created_at: int,
        status: str,
        output_items: list[dict[str, Any]],
        output_text: str,
        usage: dict[str, Any],
        error: dict[str, Any] | None = None,
        reasoning_summary: str | None = None,
    ) -> dict[str, Any]:
        reasoning_obj: dict[str, Any] = (
            dict(request.reasoning)
            if isinstance(request.reasoning, dict)
            else {"effort": None, "summary": None}
        )
        reasoning_obj.setdefault("effort", None)
        reasoning_obj.setdefault("summary", None)
        if reasoning_summary is not None:
            reasoning_obj["summary"] = reasoning_summary

        return {
            "id": response_id,
            "object": "response",
            "created_at": created_at,
            "status": status,
            "error": error,
            "incomplete_details": {"reason": "cancelled"} if status == "cancelled" else None,
            "instructions": request.instructions,
            "max_output_tokens": request.max_output_tokens,
            "model": request.model,
            "output": output_items,
            "output_text": output_text,
            "parallel_tool_calls": True,
            "previous_response_id": request.previous_response_id,
            "reasoning": reasoning_obj,
            "store": request.store,
            "temperature": request.temperature,
            "text": request.text or {"format": {"type": "text"}},
            "tool_choice": request.tool_choice or "auto",
            "tools": request.tools or [],
            "top_p": request.top_p,
            "truncation": "disabled",
            "usage": usage,
            "metadata": request.metadata or {},
        }
