import json
import asyncio

import httpx
from fastapi import HTTPException

from app.core.output import InternalOutputMessage, InternalToolCallOutput
from app.core.types import InternalRequest
from app.database import parse_model_id
from app.protocols.ir import ir_to_anthropic_messages
from app.core.text import strip_billing_header
from app.services.http_pool import shared_client
from app.services.url_guard import pinned_request
from app.config import get_default
from app.services.logger import get_logger


_app_log = get_logger("app")


def _anthropic_message_url(api_base: str) -> str:
    base = (api_base or "").rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/messages"
    return f"{base}/v1/messages"


def _project_anthropic_tool(tool: dict, *, strip_custom_type: bool) -> dict | None:
    tool_type = tool.get("type")
    if tool_type and tool_type not in ("custom", "function"):
        return dict(tool)
    if strip_custom_type:
        return {key: value for key, value in tool.items() if key != "type"}
    if not tool.get("name"):
        return None
    projected = {
        "name": tool["name"],
        "description": tool.get("description", ""),
        "input_schema": tool.get("input_schema", {"type": "object", "properties": {}}),
    }
    if isinstance(tool.get("cache_control"), dict):
        projected["cache_control"] = dict(tool["cache_control"])
    return projected


def _build_anthropic_request_body(
    provider_info: dict,
    messages: list,
    body: dict,
    max_tokens: int,
    temperature,
    model: str,
    *,
    stream: bool = False,
    tool_format: str = "normalized",
) -> dict:
    mid = parse_model_id(model)
    req_body = {
        "model": mid.model_name,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if stream:
        req_body["stream"] = True
    if temperature is not None:
        req_body["temperature"] = temperature

    system = strip_billing_header(body.get("system"))
    if system:
        req_body["system"] = system

    tools = body.get("tools")
    if tools:
        projected_tools = []
        strip_custom_type = tool_format == "native_strip_type"
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            projected = _project_anthropic_tool(tool, strip_custom_type=strip_custom_type)
            if projected is not None:
                projected_tools.append(projected)
        if projected_tools:
            req_body["tools"] = projected_tools

    for key in ("stop_sequences", "top_p", "top_k"):
        if key in body and body[key] is not None:
            req_body[key] = body[key]

    tool_choice = body.get("tool_choice")
    if isinstance(tool_choice, str):
        if tool_choice == "auto":
            req_body["tool_choice"] = {"type": "auto"}
        elif tool_choice == "required":
            req_body["tool_choice"] = {"type": "any"}
        elif tool_choice == "none":
            req_body["tool_choice"] = {"type": "none"}
    elif isinstance(tool_choice, dict):
        choice_type = tool_choice.get("type")
        projected_choice = None
        if choice_type in ("auto", "any", "none"):
            projected_choice = {"type": choice_type}
        elif choice_type == "tool" and tool_choice.get("name"):
            projected_choice = {"type": "tool", "name": tool_choice["name"]}
        elif choice_type == "function" and isinstance(tool_choice.get("function"), dict) and tool_choice["function"].get("name"):
            projected_choice = {"type": "tool", "name": tool_choice["function"]["name"]}
        if projected_choice is not None:
            if isinstance(tool_choice.get("disable_parallel_tool_use"), bool):
                projected_choice["disable_parallel_tool_use"] = tool_choice["disable_parallel_tool_use"]
            req_body["tool_choice"] = projected_choice

    tc_type = (req_body.get("tool_choice") or {}).get("type")
    forces_tool = tc_type in ("any", "tool")

    provider_options = provider_info.get("provider_options", {}) or {}
    thinking = provider_options.get("thinking")
    req_thinking = body.get("anthropic_thinking")
    if thinking == "disabled":
        req_body["thinking"] = {"type": "disabled"}
    elif thinking == "enabled":
        if not forces_tool:
            thinking_config = _enabled_thinking_config(max_tokens, provider_options)
            if thinking_config:
                req_body["thinking"] = thinking_config
                req_body.pop("temperature", None)
    elif isinstance(req_thinking, dict):
        req_thinking_type = req_thinking.get("type")
        if req_thinking_type == "disabled":
            req_body["thinking"] = {"type": "disabled"}
        elif req_thinking_type == "enabled" and not forces_tool:
            thinking_config = _enabled_thinking_config(
                max_tokens,
                {"thinking_budget_tokens": req_thinking.get("budget_tokens")},
            )
            if thinking_config:
                req_body["thinking"] = thinking_config
                req_body.pop("temperature", None)
        elif req_thinking_type == "adaptive" and not forces_tool:
            req_body["thinking"] = dict(req_thinking)
            req_body.pop("temperature", None)
    return req_body


def _enabled_thinking_config(max_tokens: int, provider_options: dict) -> dict | None:
    try:
        budget = int(provider_options.get("thinking_budget_tokens") or get_default("anthropic_thinking_budget_tokens", 1024))
    except (TypeError, ValueError):
        budget = 1024
    budget = max(1024, budget)
    try:
        token_limit = int(max_tokens or 0)
    except (TypeError, ValueError):
        token_limit = 0
    if token_limit <= 1024:
        _app_log.warning(
            "[anthropic] skipping thinking: max_tokens=%s is too small for budget_tokens>=1024",
            token_limit,
        )
        return None
    if budget >= token_limit:
        budget = token_limit - 1
    return {"type": "enabled", "budget_tokens": budget}


def _http_exception_from_upstream(status_code: int, message: str) -> HTTPException:
    # 状态码与客户端文案统一取自 classify_for_client（上游 401/403 → 502 凭据文案，
    # 4xx 保留，5xx → 502）；上游原文（message）绝不进客户端 detail，由调用链
    # 的日志路径（_log_upstream_http_exception_failure / error_detail_for_log）落盘。
    from app.core.text import client_status_for_upstream_error, friendly_error_msg

    carrier = HTTPException(status_code=status_code, detail=f"Upstream: {message}")
    exc = HTTPException(
        status_code=client_status_for_upstream_error(carrier),
        detail=friendly_error_msg(carrier),  # 含内容安全/余额模式表，未命中时回统一文案
    )
    exc.__cause__ = carrier
    exc.upstream_status_code = status_code
    exc.upstream_message = message
    return exc


def _anthropic_headers(provider_info: dict) -> dict:
    headers = {
        "x-api-key": provider_info.get("api_key") or "sk-no-auth",
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    extra_headers = provider_info.get("upstream_headers")
    if isinstance(extra_headers, dict):
        for key, value in extra_headers.items():
            if key and value is not None:
                headers[str(key)] = str(value)
    return headers


def provider_request_timeout(provider_info: dict, default: int = 120) -> int:
    try:
        return max(1, min(3600, int(provider_info.get("request_timeout") or default)))
    except (TypeError, ValueError):
        return default


def provider_retry_count(provider_info: dict) -> int:
    try:
        return max(0, min(10, int(provider_info.get("retry_count") or 0)))
    except (TypeError, ValueError):
        return 0


def provider_retry_backoff(provider_info: dict) -> float:
    try:
        return max(0.0, min(60.0, float(provider_info.get("retry_backoff") or 0.5)))
    except (TypeError, ValueError):
        return 0.5


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code <= 599


def _upstream_error_message(resp) -> str:
    try:
        err_body = resp.json()
        return err_body.get("error", {}).get("message", resp.text[:300])
    except Exception:
        return resp.text[:300] or f"HTTP {resp.status_code}"


def _finish_reason_from_anthropic(stop_reason: str) -> str:
    return {"end_turn": "stop", "max_tokens": "length", "tool_use": "tool_calls"}.get(stop_reason or "", "stop")


def _anthropic_response_to_internal(data: dict) -> InternalOutputMessage:
    content_blocks = data.get("content", [])
    text_parts = [block.get("text", "") for block in content_blocks if block.get("type") == "text"]
    reasoning_parts = []
    redacted_thinking: list[str] = []
    for block in content_blocks:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "redacted_thinking":
            data_val = block.get("data")
            if data_val:
                redacted_thinking.append(str(data_val))
        if block_type in ("thinking", "redacted_thinking", "reasoning"):
            reasoning_text = block.get("thinking") or block.get("text") or block.get("reasoning") or ""
            if reasoning_text:
                reasoning_parts.append(reasoning_text)
    top_level_reasoning = data.get("reasoning_content") or data.get("thinking") or ""
    if top_level_reasoning:
        reasoning_parts.append(str(top_level_reasoning))
    tool_uses = [block for block in content_blocks if block.get("type") == "tool_use"]
    usage = data.get("usage", {})
    input_tokens = usage.get("input_tokens", 0) or 0
    output_tokens = usage.get("output_tokens", 0) or 0
    cache_read = usage.get("cache_read_input_tokens", 0) or 0
    cache_create = usage.get("cache_creation_input_tokens", 0) or 0
    normalized_prompt_tokens = input_tokens + cache_read + cache_create
    tool_calls = []
    for tool_use in tool_uses:
        tool_id = str(tool_use.get("id", ""))
        tool_calls.append(InternalToolCallOutput(
            id=tool_id,
            call_id=tool_id if tool_id.startswith("call_") else (f"call_{tool_id}" if tool_id else ""),
            name=tool_use.get("name", ""),
            arguments=json.dumps(tool_use.get("input", {}), ensure_ascii=False),
            raw=dict(tool_use),
        ))
    text = "\n".join(text_parts)
    reasoning = "\n".join(reasoning_parts)
    reasoning_signature = ""
    for block in content_blocks:
        if isinstance(block, dict) and block.get("type") == "thinking" and block.get("signature"):
            reasoning_signature = str(block.get("signature") or "")
            break
    if not text and not tool_calls:
        _app_log.warning(
            "[anthropic_output_adapter] empty output stop_reason=%s content_types=%s raw_keys=%s",
            data.get("stop_reason", ""),
            [block.get("type") for block in content_blocks if isinstance(block, dict)],
            list(data.keys()),
        )
    return InternalOutputMessage(
        role="assistant",
        text=text,
        reasoning=reasoning,
        reasoning_signature=reasoning_signature,
        redacted_thinking=redacted_thinking,
        tool_calls=tool_calls,
        finish_reason=_finish_reason_from_anthropic(data.get("stop_reason", "end_turn")),
        usage={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "prompt_tokens": normalized_prompt_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": normalized_prompt_tokens + output_tokens,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_create,
            # 与 OpenAI 路径同名，保证缓存命中统计跨协议口径一致。
            "prompt_cache_hit_tokens": cache_read,
            "prompt_cache_miss_tokens": cache_create,
        },
        raw=data,
    )


def anthropic_body_from_internal(internal: InternalRequest) -> tuple[list, dict]:
    """Convert an internal request into native Anthropic messages and request extras."""
    if not internal.messages:
        raise ValueError("InternalRequest.messages is required for Anthropic adapter")
    anthropic_messages, system_text = ir_to_anthropic_messages(internal.messages)
    body = {"system": system_text} if system_text else {}
    tools = internal.anthropic_tools()
    if tools:
        body["tools"] = tools
    if internal.tool_choice is not None:
        body["tool_choice"] = internal.tool_choice
    if "stop_sequences" in internal.extra and internal.extra["stop_sequences"] is not None:
        body["stop_sequences"] = internal.extra["stop_sequences"]
    elif "stop" in internal.extra and internal.extra["stop"] is not None:
        stop_val = internal.extra["stop"]
        body["stop_sequences"] = list(stop_val) if isinstance(stop_val, list) else [str(stop_val)]
    for key in ("top_p", "top_k", "anthropic_thinking"):
        if key in internal.extra:
            body[key] = internal.extra[key]
    return anthropic_messages, body


async def anthropic_messages_completion_for_internal(provider_info: dict, internal: InternalRequest):
    messages, body = anthropic_body_from_internal(internal)
    return await anthropic_messages_completion(
        provider_info,
        messages,
        body,
        internal.max_tokens,
        internal.temperature,
        internal.target_model,
    )


async def anthropic_messages_completion(
    provider_info: dict,
    messages: list,
    body: dict,
    max_tokens: int,
    temperature,
    model: str,
):
    """Call an Anthropic-compatible Messages endpoint and return internal output."""
    req_body = _build_anthropic_request_body(
        provider_info,
        messages,
        body,
        max_tokens,
        temperature,
        model,
    )
    timeout = provider_request_timeout(provider_info, 120)
    retries = provider_retry_count(provider_info)
    backoff = provider_retry_backoff(provider_info)
    last_exc = None
    # 请求时钉 IP：保存时校验过一次不等于连接时不重新解析，校验过的地址
    # 与实际连接地址必须同一个（bug-2026-10-05 R-1）。
    # extensions 仅在发生改写时传递，降级/原样路径的请求参数与旧行为一致。
    target = await pinned_request(_anthropic_message_url(provider_info.get("api_base") or ""))
    stream_kwargs = {"extensions": target.extensions} if target.extensions else {}
    async with shared_client(provider_info.get("api_base") or "", timeout) as client:
        for attempt in range(retries + 1):
            try:
                resp = await client.post(
                    target.url,
                    headers={**_anthropic_headers(provider_info), **target.headers},
                    json=req_body,
                    **stream_kwargs,
                )
                if resp.status_code == 200:
                    return _anthropic_response_to_internal(resp.json())
                if attempt < retries and _is_retryable_status(resp.status_code):
                    await asyncio.sleep(backoff * (2 ** attempt))
                    continue
                raise _http_exception_from_upstream(resp.status_code, _upstream_error_message(resp))
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < retries:
                    await asyncio.sleep(backoff * (2 ** attempt))
                    continue
                raise
    raise last_exc or RuntimeError("Anthropic upstream request failed")
