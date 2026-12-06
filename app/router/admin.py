import time
import json
import traceback
import re

import anyio
from functools import partial
from fastapi import BackgroundTasks
import httpx
from fastapi import APIRouter, HTTPException, Header
from fastapi.responses import JSONResponse
from typing import Optional
from datetime import datetime, timedelta, timezone
from app.database import (
    get_providers, get_provider, add_provider, update_provider, delete_provider,
    get_users, get_user, add_user, update_user, delete_user,
    add_user_api_key, update_user_api_key, delete_user_api_key,
    get_routing_rules, get_routing_rule, add_routing_rule, update_routing_rule, delete_routing_rule,
    get_fallback_policies, get_fallback_policy, add_fallback_policy, update_fallback_policy, delete_fallback_policy,
    get_global_stats, reset_global_stats, reset_user_stats,
    get_history_stats,
    get_db,
    find_provider_by_model, parse_model_id,
    get_preprocessors, upsert_preprocessor, delete_preprocessor as delete_preprocessor_config,
    get_image_generators, upsert_image_generator, delete_image_generator as delete_image_generator_config,
    set_model_image_generation,
    reset_model_responses_capability,
)
from app.core.policy import apply_fallback_policy, apply_routing_rules
from app.config import defaults_written_on_disk, get_config, reload_config
from app.core import settings_schema
from app.core.runtime_config import apply_runtime_config, registered_hooks
from app.adapters.anthropic import anthropic_messages_completion_for_internal
from app.adapters.openai import chat_kwargs_from_internal, chat_messages_from_internal
from app.adapters.output import response_to_internal_output
from app.core.text import mask_key
from app.core.types import InternalMessage, InternalRequest, text_part
from app.router.auth import require_admin_session
from app.services.discovery import refresh_provider_models, refresh_all_providers, check_provider_health, check_all_provider_health
from app.services.http_pool import shared_client
from app.services.lite_llm import create_chat_completion, get_available_models
from app.services.routing_targets import provider_for_log, resolve_provider
from app.router.proxy import (
    get_request_log, get_model_stats, clear_request_log,
    get_timeline_data, get_model_distribution, get_timeline_model_data,
)
from app.database import (
    list_request_logs, count_request_logs, get_request_log as db_get_request_log,
    delete_request_log as db_delete_request_log, clear_request_logs,
)
from app.services.logger import available_log_channels, get_logger, list_log_dates, read_log_entries
from app.models import ProviderCreate, ProviderUpdate, StatsResponse

router = APIRouter()
_app_log = get_logger("app")


def _redact_secret(entry: dict | None) -> dict:
    """Strip a stored secret from an admin read response.

    Mirrors the convention already used by ``/admin/image-generation``: the
    client gets ``has_api_key`` instead of the value, and an empty ``api_key``
    on write means "keep what is stored" (see ``_preserve_secret_if_blank``).
    """
    if not isinstance(entry, dict):
        return entry
    redacted = dict(entry)
    redacted["has_api_key"] = bool(redacted.get("api_key"))
    redacted["api_key"] = ""
    return redacted


def _preserve_secret_if_blank(payload: dict, existing: dict | None) -> dict:
    """Drop a blank api_key from an update payload so the stored value survives."""
    if payload.get("api_key"):
        return payload
    if existing and existing.get("api_key"):
        payload = dict(payload)
        payload.pop("api_key", None)
    return payload


async def _validated_upstream(url: str, *, field: str = "api_base", required: bool = True) -> str:
    """Reject non-http(s) schemes and metadata endpoints supplied by the caller.

    ``required=False`` 用于保存类端点：空的 api_base 属于“尚未配置”，由各端点
    自己的必填校验处理，不在这里拦截。
    """
    from app.services.url_guard import UnsafeUpstreamURL, validate_upstream_url_async

    if not str(url or "").strip():
        if not required:
            return ""
        raise HTTPException(status_code=400, detail=f"{field} is required")
    try:
        return await validate_upstream_url_async(str(url), field=field)
    except UnsafeUpstreamURL as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/providers")
async def list_providers(authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    return [_redact_secret(p) for p in get_providers()]


@router.post("/providers")
async def create_provider(provider: ProviderCreate, background_tasks: BackgroundTasks, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    existing = get_provider(provider.id)
    if existing:
        raise HTTPException(status_code=400, detail="Provider with this ID already exists")
    await _validated_upstream(provider.api_base, required=False)
    created = add_provider(provider.model_dump())
    return _redact_secret(created)


@router.put("/providers/{provider_id}")
async def update_provider_endpoint(provider_id: str, updates: ProviderUpdate, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    existing = get_provider(provider_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Provider not found")
    update_data = {k: v for k, v in updates.model_dump().items() if v is not None}
    update_data = _preserve_secret_if_blank(update_data, existing)
    if "api_base" in update_data:
        await _validated_upstream(update_data["api_base"], required=False)
    updated = update_provider(provider_id, update_data)
    return _redact_secret(updated)


@router.delete("/providers/{provider_id}")
async def delete_provider_endpoint(provider_id: str, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    if not delete_provider(provider_id):
        raise HTTPException(status_code=404, detail="Provider not found")
    return {"status": "deleted", "provider_id": provider_id}


@router.post("/providers/{provider_id}/refresh")
async def refresh_provider(provider_id: str, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    if not get_provider(provider_id):
        raise HTTPException(status_code=404, detail="Provider not found")
    result = await refresh_provider_models(provider_id)
    return result


@router.post("/providers/refresh-all")
async def refresh_all(authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    results = await refresh_all_providers()
    return {"results": results}


@router.get("/providers/health-all")
async def provider_health_all(authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    return {"results": await check_all_provider_health()}


@router.get("/providers/{provider_id}/health")
async def provider_health(provider_id: str, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    if not get_provider(provider_id):
        raise HTTPException(status_code=404, detail="Provider not found")
    return await check_provider_health(provider_id)


@router.get("/models")
async def list_models(authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    # get_available_models 同步读 DB，并可能触发注册表缓存的全量 JSON 解析
    # （数百 KB），移出事件循环避免周期性卡顿。
    models = await anyio.to_thread.run_sync(get_available_models)
    return {"models": models}


def _test_latency_ms(start_time: float) -> int:
    return int((time.perf_counter() - start_time) * 1000)


def _test_preview(output) -> str:
    preview = (getattr(output, "text", "") or getattr(output, "reasoning", "") or "").strip()
    return preview[:500]


def _test_exception_details(exc: Exception, provider: dict | None = None) -> dict:
    """Extract actionable upstream diagnostics without exposing credentials."""
    response = getattr(exc, "response", None)
    status_code = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    response_body = ""
    if response is not None:
        try:
            response_body = response.text if isinstance(response.text, str) else str(response.text)
        except Exception:
            try:
                response_body = str(response.content)
            except Exception:
                response_body = ""
    # LiteLLM often flattens an upstream HTTP error into a plain APIError
    # string and drops the httpx response object. Preserve that text so WAF
    # diagnostics such as "error code: 1010" remain visible to operators.
    exception_text = str(exc)
    if not response_body:
        response_body = exception_text
    if status_code is None:
        match = re.search(r"\bHTTP(?:/\d(?:\.\d)?)?\s*(\d{3})\b|\bstatus(?:_code)?[=: ]+(\d{3})\b", exception_text, re.I)
        if match:
            status_code = int(next(group for group in match.groups() if group))
    api_base = str((provider or {}).get("api_base") or "").rstrip("/")
    return {
        "exception_type": type(exc).__name__,
        "http_status": status_code,
        "upstream_url": f"{api_base}/chat/completions" if api_base else "",
        "upstream_response": response_body[:4000],
        "traceback": traceback.format_exc(limit=12),
    }


def _model_test_request(model_id: str, provider_id: str) -> InternalRequest:
    mid = parse_model_id(model_id)
    return InternalRequest(
        endpoint="chat_completions",
        requested_model=mid.composite,
        target_model=mid.model_name,
        provider_id=provider_id,
        messages=[InternalMessage(role="user", parts=[text_part("请只回复 OK，用于连通性测试。")])],
        stream=False,
        temperature=0,
        max_tokens=16,
        raw_body={"model": mid.composite, "messages": []},
    )


async def _run_model_test(model_id: str) -> dict:
    mid = parse_model_id(model_id)
    if not mid.model_name:
        raise HTTPException(status_code=400, detail="model_id is required")
    provider_info = resolve_provider(mid.model_name, mid.provider_id)
    if not provider_info:
        raise HTTPException(status_code=404, detail="Model provider not found")

    provider_id = provider_for_log(provider_info, mid.provider_id)
    internal = _model_test_request(mid.composite, provider_id)
    provider_type = provider_info.get("provider_type", "openai")
    with anyio.fail_after(20):
        if provider_type == "anthropic":
            output = await anthropic_messages_completion_for_internal(provider_info, internal)
        else:
            response = await anyio.to_thread.run_sync(
                lambda: create_chat_completion(
                    model=internal.target_model,
                    messages=chat_messages_from_internal(internal),
                    provider_id=provider_id,
                    temperature=internal.temperature,
                    max_tokens=internal.max_tokens,
                    **chat_kwargs_from_internal(internal),
                ),
                abandon_on_cancel=True,
            )
            output = response_to_internal_output(response)
    return {
        "status": "ok",
        "provider_id": provider_id,
        "provider_type": provider_type,
        "model": internal.target_model,
        "preview": _test_preview(output),
        "usage": getattr(output, "usage", {}) or {},
    }


@router.post("/models/responses-capability/reset")
async def reset_responses_capability(body: dict, authorization: Optional[str] = Header(None)):
    """清除 Responses 能力探测缓存，下一次 /responses 请求将重新真实探测。

    body: {"model": "provider/model"} / {"model": "裸名"（跨 provider）} /
    {"provider_id": "x"[, "model": "m"]}。reset=0 表示未匹配任何 provider_models 行。
    供运维排障与冒烟测试使用；不改变任何管理员配置。
    """
    await require_admin_session(authorization)
    provider_id = str(body.get("provider_id") or "").strip()
    model = str(body.get("model") or "").strip()
    if not provider_id and not model:
        raise HTTPException(status_code=400, detail="provider_id or model is required")
    if not provider_id and "/" in model:
        candidate_pid = parse_model_id(model).provider_id or ""
        if candidate_pid and get_provider(candidate_pid):
            provider_id = candidate_pid
        else:
            with get_db() as db:
                has_bare_model = bool(
                    db.execute(
                        "SELECT 1 FROM provider_models WHERE model_id = ? OR model_name = ? LIMIT 1",
                        (model, model),
                    ).fetchone()
                )
            if not has_bare_model:
                raise HTTPException(status_code=404, detail="Provider not found")
    if provider_id and not get_provider(provider_id):
        raise HTTPException(status_code=404, detail="Provider not found")
    reset = reset_model_responses_capability(provider_id or None, model or None)
    return {"provider_id": provider_id or None, "model": model or None, "reset": reset}


@router.post("/models/test")
async def test_model(body: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    model_id = str(body.get("model_id") or "").strip()
    start_time = time.perf_counter()
    parsed_model = parse_model_id(model_id)
    provider_info = resolve_provider(parsed_model.model_name, parsed_model.provider_id) if parsed_model.model_name else None
    try:
        result = await _run_model_test(model_id)
        result["latency_ms"] = _test_latency_ms(start_time)
        return result
    except HTTPException:
        raise
    except Exception as exc:
        diagnostics = _test_exception_details(exc, provider_info)
        _app_log.warning(
            "Model test failed for %s: type=%s status=%s url=%s body=%s\n%s",
            model_id, diagnostics["exception_type"], diagnostics["http_status"],
            diagnostics["upstream_url"], diagnostics["upstream_response"], diagnostics["traceback"],
        )
        result = {
            "status": "fail",
            "model": model_id,
            "latency_ms": _test_latency_ms(start_time),
            "error": str(exc)[:500],
        }
        result.update(diagnostics)
        return result


_PREPROCESSOR_TEST_IMAGE = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


def _preprocessor_test_url(api_base: str) -> str:
    base = (api_base or "").rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


async def _run_preprocessor_test(preprocessor_id: str) -> dict:
    preprocessors = get_preprocessors()
    preprocessor = preprocessors.get(preprocessor_id)
    if not preprocessor_id:
        raise HTTPException(status_code=400, detail="preprocessor_id is required")
    if not preprocessor:
        raise HTTPException(status_code=404, detail="Preprocessor not found")
    api_base = preprocessor.get("api_base") or ""
    model = preprocessor.get("model") or ""
    if not api_base or not model:
        raise HTTPException(status_code=400, detail="Preprocessor api_base and model are required")

    timeout = min(max(int(preprocessor.get("timeout") or 20), 1), 20)
    headers = {"Content-Type": "application/json"}
    api_key = preprocessor.get("api_key") or ""
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "这是连通性测试图片，请简短回复 OK 或描述图片。"},
                {"type": "image_url", "image_url": {"url": _PREPROCESSOR_TEST_IMAGE}},
            ],
        }],
        "max_tokens": min(int(preprocessor.get("max_tokens") or 128), 128),
        "temperature": 0,
    }
    # P2-5：复用共享连接池（键为测试 URL 的 origin + 超时）；构造参数与旧写法一致。
    async with shared_client(_preprocessor_test_url(api_base), timeout) as client:
        # 管理员连通性测试同样走请求时钉 IP（bug-2026-10-05 R-1）。
        from app.services.url_guard import pinned_request
        target = await pinned_request(_preprocessor_test_url(api_base), field="preprocessor_api_base")
        resp = await client.post(target.url, headers={**headers, **target.headers}, json=payload, **({"extensions": target.extensions} if target.extensions else {}))
    if resp.status_code != 200:
        raise RuntimeError((resp.text or f"HTTP {resp.status_code}")[:500])
    data = resp.json()
    message = ((data.get("choices") or [{}])[0].get("message") or {})
    preview = str(message.get("content") or data.get("content") or "").strip()[:500]
    return {
        "status": "ok",
        "preprocessor_id": preprocessor_id,
        "model": model,
        "preview": preview,
        "usage": data.get("usage") or {},
    }


@router.post("/preprocessors/test")
async def test_preprocessor(body: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    preprocessor_id = str(body.get("preprocessor_id") or "").strip()
    start_time = time.perf_counter()
    try:
        result = await _run_preprocessor_test(preprocessor_id)
        result["latency_ms"] = _test_latency_ms(start_time)
        return result
    except HTTPException:
        raise
    except Exception as exc:
        _app_log.warning("Preprocessor test failed for %s: %s", preprocessor_id, exc)
        return {
            "status": "fail",
            "preprocessor_id": preprocessor_id,
            "latency_ms": _test_latency_ms(start_time),
            "error": str(exc)[:500],
        }


@router.get("/users")
async def list_users(authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    return {"users": get_users()}


@router.post("/users")
async def create_user(user_info: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    raw_username = user_info.get("username")
    if not isinstance(raw_username, str) or not raw_username.strip():
        raise HTTPException(status_code=400, detail="username is required and must be a string")
    username = raw_username.strip()
    if not isinstance(user_info.get("enabled", True), bool) and user_info.get("enabled") is not None:
        raise HTTPException(status_code=400, detail="enabled must be a boolean")
    try:
        return add_user(user_info)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/users/{username}")
async def update_user_endpoint(username: str, updates: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    if "enabled" in updates and not isinstance(updates["enabled"], bool):
        raise HTTPException(status_code=400, detail="enabled must be a boolean")
    user = update_user(username, updates)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.delete("/users/{username}")
async def delete_user_endpoint(username: str, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    if not delete_user(username):
        raise HTTPException(status_code=404, detail="User not found")
    return {"status": "deleted"}


def _normalize_allowed_models(value):
    """校验/归一化 allowed_models。

    字符串会被 json.dumps 存成 JSON 字符串，读取端退化为逐字符匹配，
    白名单行为不可预期；这里宽容单个非空字符串，拒绝其他非法类型。
    空字符串/空列表不能默认成 ["*"]，否则"清空白名单"会变成全模型放行。
    """
    if isinstance(value, str):
        if not value.strip():
            raise HTTPException(status_code=400, detail="allowed_models must not be empty")
        return [value.strip()]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise HTTPException(status_code=400, detail="allowed_models must be a list of strings")
    normalized = [item.strip() for item in value if item.strip()]
    if not normalized:
        raise HTTPException(status_code=400, detail="allowed_models must not be empty")
    return normalized


@router.post("/users/{username}/api-keys")
async def add_user_api_key_endpoint(username: str, key_info: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    allowed_models = key_info.get("allowed_models")
    if allowed_models is not None:
        allowed_models = _normalize_allowed_models(allowed_models)
    try:
        return add_user_api_key(
            username,
            key_info.get("name", "default"),
            allowed_models
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.put("/users/{username}/api-keys/{key}")
async def update_user_api_key_endpoint(username: str, key: str, updates: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    if "allowed_models" in updates:
        updates = dict(updates)
        updates["allowed_models"] = _normalize_allowed_models(updates["allowed_models"])
    result = update_user_api_key(username, key, updates)
    if not result:
        raise HTTPException(status_code=404, detail="API key not found")
    return result


@router.delete("/users/{username}/api-keys/{key}")
async def delete_user_api_key_endpoint(username: str, key: str, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    if not delete_user_api_key(username, key):
        raise HTTPException(status_code=404, detail="API key not found")
    return {"status": "deleted"}


@router.get("/stats")
async def get_stats(authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    stats = get_global_stats()

    def _stat_int(key: str) -> int:
        # global_stats 的 value 损坏为非数字时 get_global_stats 会原样返回字符串，
        # int() 直接抛异常会把统计页打成 500；这里降级为 0。
        try:
            return int(stats.get(key, 0) or 0)
        except (TypeError, ValueError):
            return 0

    total = _stat_int("total_calls")
    failed = _stat_int("failed_calls")
    degraded = _stat_int("degraded_calls")
    rejected = _stat_int("rejected_calls")
    cancelled = _stat_int("cancelled_calls")
    stateful_fallback_blocked = _stat_int("stateful_fallback_blocked_calls")
    image_generation_calls = _stat_int("image_generation_calls")
    image_generation_failed_calls = _stat_int("image_generation_failed_calls")
    image_generation_images = _stat_int("image_generation_images")
    image_generation_bytes = _stat_int("image_generation_bytes")
    success_rate = ((total - failed) / total * 100) if total > 0 else 100.0
    # Health rate treats fallback-recovered calls as unhealthy for ops visibility.
    health_rate = ((total - failed - degraded) / total * 100) if total > 0 else 100.0

    users_summary = []
    for u in get_users():
        u_stats = u.get("stats", {})
        users_summary.append({
            "username": u.get("username", ""),
            "total_calls": u_stats.get("total_calls", 0),
            "failed_calls": u_stats.get("failed_calls", 0),
            "total_tokens": u_stats.get("total_tokens", 0),
        })

    return StatsResponse(
        total_calls=total,
        failed_calls=failed,
        degraded_calls=degraded,
        rejected_calls=rejected,
        cancelled_calls=cancelled,
        stateful_fallback_blocked_calls=stateful_fallback_blocked,
        image_generation_calls=image_generation_calls,
        image_generation_failed_calls=image_generation_failed_calls,
        image_generation_images=image_generation_images,
        image_generation_bytes=image_generation_bytes,
        success_rate=round(success_rate, 2),
        health_rate=round(health_rate, 2),
        last_reset=stats.get("last_reset", ""),
        stats_by_model=get_model_stats(),
        request_log=get_request_log(),
        users=users_summary,
        timeline=get_timeline_data(),
        distribution=get_model_distribution(),
        timeline_models=get_timeline_model_data(),
    )


# -- Routing rules --

@router.get("/routing-rules")
async def list_routing_rules(authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    return {"rules": get_routing_rules()}


@router.post("/routing-rules")
async def create_routing_rule(rule: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    try:
        return add_routing_rule(rule)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.put("/routing-rules/{rule_id}")
async def update_routing_rule_endpoint(rule_id: str, updates: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    try:
        result = update_routing_rule(rule_id, updates)
    except ValueError as exc:
        # 非法 match_scope 等输入错误应返回 400，与创建端点保持一致。
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not result:
        raise HTTPException(status_code=404, detail="Rule not found")
    return result


@router.delete("/routing-rules/{rule_id}")
async def delete_routing_rule_endpoint(rule_id: str, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    if not delete_routing_rule(rule_id):
        raise HTTPException(status_code=404, detail="Rule not found")
    return {"status": "deleted"}


@router.post("/routing-rules/dry-run")
async def dry_run_routing_rule(body: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    requested_model = str(body.get("model") or body.get("requested_model") or "").strip()
    if not requested_model:
        raise HTTPException(status_code=400, detail="model is required")

    username = str(body.get("username") or "").strip()
    api_key_value = str(body.get("api_key") or body.get("api_key_value") or body.get("key") or "")
    resolved_model = str(body.get("resolved_model") or requested_model).strip()
    decision = apply_routing_rules(username, api_key_value, requested_model, resolved_model)

    provider_source = "target_provider" if decision.target_provider else "model_lookup"
    provider = get_provider(decision.target_provider) if decision.target_provider else find_provider_by_model(decision.target_model)
    mid = parse_model_id(requested_model)
    fallback_preview = apply_fallback_policy(
        provider.get("id", "") if provider else decision.target_provider,
        decision.target_model,
        str(body.get("fallback_trigger") or "http_5xx"),
    )

    return {
        "input": {
            "username": username,
            "api_key": mask_key(api_key_value) if api_key_value else "",
            "requested_model": requested_model,
            "resolved_model": resolved_model,
            "model_name": mid.model_name,
            "provider_id": mid.provider_id,
            "is_composite": mid.is_composite,
        },
        "routing": {
            "matched": decision.matched,
            "source": decision.source,
            "rule_id": decision.rule_id,
            "rule_name": decision.rule_name,
            "reason": decision.reason,
            "target_model": decision.target_model,
            "target_provider": decision.target_provider,
        },
        "fallback_preview": {
            "matched": fallback_preview.matched,
            "policy_id": fallback_preview.policy_id,
            "policy_name": fallback_preview.policy_name,
            "trigger": fallback_preview.trigger,
            "reason": fallback_preview.reason,
            "chain": [
                {"model": target.model, "provider_id": target.provider_id}
                for target in fallback_preview.chain
            ],
        },
        "provider": {
            "found": bool(provider),
            "source": provider_source,
            "id": provider.get("id", "") if provider else decision.target_provider,
            "name": provider.get("name", "") if provider else "",
            "provider_type": provider.get("provider_type", "") if provider else "",
            "enabled": bool(provider.get("enabled", False)) if provider else False,
        },
        "effective": {
            "model": decision.target_model,
            "provider_id": provider.get("id", "") if provider else decision.target_provider,
            "provider_type": provider.get("provider_type", "") if provider else "",
        },
    }


# -- Fallback policies --

@router.get("/fallback-policies")
async def list_fallback_policies(authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    return {"policies": get_fallback_policies()}


@router.post("/fallback-policies")
async def create_fallback_policy(policy: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    try:
        return add_fallback_policy(policy)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/fallback-policies/{policy_id}")
async def get_fallback_policy_endpoint(policy_id: str, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    policy = get_fallback_policy(policy_id)
    if not policy:
        raise HTTPException(status_code=404, detail="Fallback policy not found")
    return policy


@router.put("/fallback-policies/{policy_id}")
async def update_fallback_policy_endpoint(policy_id: str, updates: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    try:
        policy = update_fallback_policy(policy_id, updates)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not policy:
        raise HTTPException(status_code=404, detail="Fallback policy not found")
    return policy


@router.delete("/fallback-policies/{policy_id}")
async def delete_fallback_policy_endpoint(policy_id: str, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    if not delete_fallback_policy(policy_id):
        raise HTTPException(status_code=404, detail="Fallback policy not found")
    return {"status": "deleted", "policy_id": policy_id}


@router.post("/fallback-policies/dry-run")
async def dry_run_fallback_policy(body: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    model = str(body.get("model") or "").strip()
    if not model:
        raise HTTPException(status_code=400, detail="model is required")
    provider_id = str(body.get("provider_id") or body.get("provider") or "").strip()
    trigger = str(body.get("trigger") or body.get("error_type") or "http_5xx").strip()
    decision = apply_fallback_policy(provider_id, model, trigger)
    return {
        "input": {"provider_id": provider_id, "model": model, "trigger": trigger},
        "fallback": {
            "matched": decision.matched,
            "policy_id": decision.policy_id,
            "policy_name": decision.policy_name,
            "reason": decision.reason,
            "chain": [
                {"model": target.model, "provider_id": target.provider_id}
                for target in decision.chain
            ],
        },
    }


@router.get("/stats/history")
async def get_stats_history(from_ts: Optional[str] = None, to_ts: Optional[str] = None, granularity: Optional[str] = "day", authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    local_now = datetime.now().astimezone()
    if not to_ts:
        to_ts = local_now.strftime("%Y-%m-%d 23:59:59")
    else:
        to_ts = to_ts + " 23:59:59" if len(to_ts) == 10 else to_ts
    if not from_ts:
        from_ts = (local_now - timedelta(days=30)).strftime("%Y-%m-%d 00:00:00")
    else:
        from_ts = from_ts + " 00:00:00" if len(from_ts) == 10 else from_ts
    if granularity not in ("hour", "day", "week", "month"):
        granularity = "day"
    try:
        return await anyio.to_thread.run_sync(partial(get_history_stats, from_ts, to_ts, granularity, max_buckets=2000))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"invalid from_ts/to_ts: {exc}") from exc


@router.post("/stats/reset")
async def reset_stats(authorization: Optional[str] = Header(None)):
    username = await require_admin_session(authorization)
    # 注意：有意保留 request_records 历史明细（/admin/stats/history 仍可查），
    # 只归零计数器；历史曲线与总计数器口径不同属预期行为。
    reset_global_stats()
    reset_user_stats()
    clear_request_log()
    _app_log.warning("Stats reset by admin '%s'", username)
    return {"status": "ok", "message": "Stats cleared"}


# -- Preprocessor configuration --

@router.get("/preprocessors")
async def list_preprocessors(authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    preprocessors = get_preprocessors()
    # Also return model preprocessor flags from DB using composite IDs to avoid same-name ambiguity
    from app.database import get_db
    models = []
    with get_db() as db:
        rows = db.execute(
            "SELECT m.provider_id, m.model_id, m.preprocessor, p.name AS provider_name "
            "FROM provider_models m JOIN providers p ON p.id = m.provider_id "
            "WHERE m.enabled = 1 ORDER BY m.provider_id, m.model_id"
        ).fetchall()
        models = [{"model_id": f"{r['provider_id']}/{r['model_id']}", "provider_id": r["provider_id"],
                    "provider_name": r["provider_name"], "preprocessor": bool(r["preprocessor"])} for r in rows]
    return {"preprocessors": {k: _redact_secret(v) for k, v in preprocessors.items()}, "models": models}


@router.put("/preprocessors/{preprocessor_id}")
async def update_preprocessor(preprocessor_id: str, config: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    existing = get_preprocessors().get(preprocessor_id)
    config = _preserve_secret_if_blank(dict(config or {}), existing)
    if config.get("api_base"):
        await _validated_upstream(str(config["api_base"]), required=False)
    try:
        current = upsert_preprocessor(preprocessor_id, config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    current.pop("id", None)
    return {"id": preprocessor_id, "config": _redact_secret(current)}


@router.delete("/preprocessors/{preprocessor_id}")
async def delete_preprocessor(preprocessor_id: str, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    if delete_preprocessor_config(preprocessor_id):
        return {"status": "deleted"}
    raise HTTPException(status_code=404, detail="Preprocessor not found")


@router.post("/preprocessors/fetch-models")
async def fetch_preprocessor_models(body: dict,
                                    authorization: Optional[str] = Header(None)):
    """Fetch available models from a vision model server.

    地址与凭据改走请求体：GET query 会被前置代理与访问日志长期留存（S6）。
    """
    await require_admin_session(authorization)
    from app.services.discovery import model_list_urls, auth_headers
    import httpx
    body = dict(body or {})
    api_base = await _validated_upstream(str(body.get("api_base") or ""))
    api_key = str(body.get("api_key") or "")
    urls = model_list_urls(api_base, "openai")
    headers_list = auth_headers(api_key, "openai")
    last_error = ""
    # P2-5：同一组候选 URL 共享一个池化客户端（构造仅 timeout，与原一致）；
    # headers/extensions 均逐请求传递。若后续给本调用点加 follow_redirects，需显式
    # 传入以隔离池键（见 http_pool._pool_key 注释）。
    async with shared_client(urls[0], 10) as client:
        from app.services.url_guard import pinned_request
        for url in urls:
            for h in headers_list:
                try:
                    # 请求时钉 IP：校验地址与连接地址一致（bug-2026-10-05 R-1）。
                    target = await pinned_request(url, field="api_base")
                    request_kwargs = {"headers": {**h, **target.headers}}
                    if target.extensions:
                        request_kwargs["extensions"] = target.extensions
                    resp = await client.get(target.url, **request_kwargs)
                    resp.raise_for_status()
                    data = resp.json()
                    models = data.get("data") or data.get("models") or []
                    return {"models": [m.get("id") or m.get("name", "?") for m in models if isinstance(m, dict)]}
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    continue  # 尝试下一个 URL/凭据组合
    _app_log.warning("[preprocessors.fetch-models] %s failed: %s", api_base, last_error or "unknown")
    raise HTTPException(status_code=502, detail="Failed to fetch models from server")


@router.get("/models/registry/status")
async def model_registry_status(authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    from app.services.model_registry import registry_status
    return await anyio.to_thread.run_sync(registry_status)


@router.post("/models/registry/refresh")
async def model_registry_refresh(authorization: Optional[str] = Header(None)):
    """手动强制刷新在线模型能力注册表（OpenRouter 等）。

    保留"强制"语义（禁用时也可拉取），但禁用状态下结果不会应用到
    /v1/models，必须明确告知，避免"已更新(445)"但客户端毫无变化的误导。
    """
    await require_admin_session(authorization)
    from app.services.model_registry import fetch_and_store_registry, registry_enabled
    result = await fetch_and_store_registry()
    if result.get("status") != "ok":
        detail = f"registry refresh failed: {result.get('error', 'unknown')}"
        if not registry_enabled():
            # 禁用态下拉取失败时补上关键上下文，避免运维排查方向跑偏。
            detail += " (note: model_registry_enabled=false)"
        raise HTTPException(status_code=502, detail=detail)
    if not registry_enabled():
        result["note"] = "model_registry_enabled is false; fetched data is stored but NOT applied to /v1/models"
    return result


@router.put("/models/capabilities")
async def update_model_capabilities(body: dict, authorization: Optional[str] = Header(None)):
    """管理员手动覆盖模型能力元数据。

    body: {"model_id": "provider/model", "capabilities": {"context_window": 128000,
    "supports_vision": true, ...}}；字段传 null 表示清除覆盖、恢复跟随
    上游透传/内置启发式。被覆盖的键后续模型刷新不会被上游数据冲掉。
    """
    await require_admin_session(authorization)
    from app.database import set_model_capabilities
    from app.core.model_capabilities import normalize_capabilities

    model_id = str(body.get("model_id") or "")
    if not model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    capabilities = body.get("capabilities")
    if not isinstance(capabilities, dict):
        raise HTTPException(status_code=400, detail="capabilities must be an object")
    try:
        updated = set_model_capabilities(model_id, capabilities)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Model not found")
    return {"model_id": model_id, "capabilities": normalize_capabilities(capabilities)}


@router.put("/models/preprocessor")
async def toggle_model_preprocessor(body: dict, authorization: Optional[str] = Header(None)):
    """Toggle preprocessor on/off for a model. body: {"model_id": "provider/model", "enabled": true/false}"""
    await require_admin_session(authorization)
    from app.database import get_db, parse_model_id
    model_id = body.get("model_id", "")
    if not model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    enabled = body.get("enabled", False)
    if not isinstance(enabled, bool):
        raise HTTPException(status_code=400, detail="enabled must be a boolean")
    value = "1" if enabled else ""
    # Parse composite ID in provider/model format
    mid = parse_model_id(model_id)
    with get_db() as db:
        if mid.is_composite:
            db.execute(
                "UPDATE provider_models SET preprocessor = ? WHERE provider_id = ? AND model_id = ?",
                (value, mid.provider_id, mid.model_name)
            )
        else:
            db.execute(
                "UPDATE provider_models SET preprocessor = ? WHERE model_id = ?",
                (value, mid.model_name)
            )
    return {"model_id": model_id, "preprocessor": enabled}


@router.get("/image-generation")
async def list_image_generation(authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    from app.database import get_db
    with get_db() as db:
        rows = db.execute("SELECT m.provider_id, m.model_id, m.image_generation, p.name AS provider_name FROM provider_models m JOIN providers p ON p.id = m.provider_id WHERE m.enabled = 1 ORDER BY m.provider_id, m.model_id").fetchall()
    models = [{
        "model_id": (
            r["model_id"][len(r["provider_id"]) + 1:]
            if r["model_id"].startswith(f"{r['provider_id']}/")
            else r["model_id"]
        ),
        "provider_model": (
            r["model_id"]
            if r["model_id"].startswith(f"{r['provider_id']}/")
            else f"{r['provider_id']}/{r['model_id']}"
        ),
        "provider_id": r["provider_id"],
        "provider_name": r["provider_name"],
        "model_name": (
            r["model_id"][len(r["provider_id"]) + 1:]
            if r["model_id"].startswith(f"{r['provider_id']}/")
            else r["model_id"]
        ),
        "image_generation": bool(r["image_generation"]),
    } for r in rows]
    providers = {}
    for model in models:
        providers.setdefault(model["provider_id"], {"id": model["provider_id"], "name": model["provider_name"], "models": []})["models"].append(model)
    generators = {gid: _redact_secret(g) for gid, g in get_image_generators().items()}
    return {"generators": generators, "models": models, "providers": list(providers.values())}


@router.post("/image-generation/comfyui/analyze-workflow")
async def analyze_comfyui_workflow(body: dict, authorization: Optional[str] = Header(None)):
    """Inspect API-format workflow JSON and return safe dropdown choices."""
    await require_admin_session(authorization)
    from app.adapters.comfyui import analyze_workflow
    try:
        return analyze_workflow((body or {}).get("workflow"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/image-generation/comfyui/workflows")
async def list_comfyui_workflows(body: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    from app.adapters.comfyui import list_saved_workflows
    body = dict(body or {})
    try:
        workflows = await list_saved_workflows(
            await _validated_upstream(str(body.get("api_base") or "")),
            api_key=str(body.get("api_key") or ""),
            timeout=int(body.get("timeout") or 30),
        )
        return {"workflows": workflows}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/image-generation/comfyui/load-workflow")
async def load_comfyui_workflow(body: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    from app.adapters.comfyui import load_saved_workflow
    body = dict(body or {})
    try:
        workflow = await load_saved_workflow(
            await _validated_upstream(str(body.get("api_base") or "")),
            str(body.get("workflow_name") or ""),
            api_key=str(body.get("api_key") or ""),
            timeout=int(body.get("timeout") or 30),
        )
        return {"workflow": workflow}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/image-generation/test")
async def test_image_generation(body: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    from app.adapters.imagegen import generate_images
    from app.router.proxy import _resolved_image_generator
    generator_id = str(body.get("generator_id") or "").strip()
    generator = get_image_generators().get(generator_id) if generator_id else None
    if not generator:
        raise HTTPException(status_code=404, detail="Image generator not found")
    prompt = str(body.get("prompt") or "A simple red apple on a white background").strip()
    started = time.perf_counter()
    try:
        resolved = _resolved_image_generator({"id": generator_id, **generator})
        results = await generate_images(resolved, prompt=prompt, n=1)
        return {"status": "ok", "generator_id": generator_id, "model": resolved.get("model") or resolved.get("provider_model") or "", "image_count": len(results), "latency_ms": int((time.perf_counter() - started) * 1000)}
    except Exception as exc:
        return {"status": "error", "generator_id": generator_id, "error": str(exc), "latency_ms": int((time.perf_counter() - started) * 1000)}


@router.put("/image-generation/{generator_id}")
async def update_image_generation(generator_id: str, config: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    config = dict(config or {})
    backend_type = str(config.get("backend_type") or "existing_model")
    existing = get_image_generators().get(generator_id) or {}
    if backend_type in {"external_model", "comfyui"} and not str(config.get("api_key") or "").strip():
        # The admin read endpoint never returns stored secrets. An empty
        # password field therefore means "keep the current key", matching
        # provider and preprocessor configuration behavior.
        same_secret_scope = (
            str(existing.get("backend_type") or "") == backend_type
            and str(existing.get("api_base") or "").rstrip("/")
            == str(config.get("api_base") or "").rstrip("/")
        )
        if same_secret_scope:
            config.pop("api_key", None)
        else:
            # Never forward a credential retained from a different backend or
            # host when the administrator changes the generator target.
            config["api_key"] = ""
    provider_model = str(config.get("provider_model") or "").strip()
    if backend_type == "existing_model" and provider_model:
        mid = parse_model_id(provider_model)
        provider = get_provider(mid.provider_id) if mid.provider_id else find_provider_by_model(mid.model_name)
        valid_ids = {
            m.get("id") for m in (provider or {}).get("models", [])
            if m.get("enabled", True)
        }
        if not provider or not ({mid.model_name, f"{mid.provider_id}/{mid.model_name}"} & valid_ids):
            raise HTTPException(status_code=400, detail="provider_model must reference an enabled provider model")
    if backend_type == "existing_model" and not provider_model:
        raise HTTPException(status_code=400, detail="an existing provider model is required")
    if backend_type == "external_model" and (not config.get("api_base") or not config.get("model")):
        raise HTTPException(status_code=400, detail="external model requires api_base and model")
    if backend_type == "comfyui":
        from app.adapters.comfyui import normalize_workflow, validate_mapping
        if not config.get("api_base"):
            raise HTTPException(status_code=400, detail="ComfyUI requires api_base")
        try:
            config["workflow"] = normalize_workflow(config.get("workflow"))
            config["workflow_mapping"] = validate_mapping(
                config["workflow"], config.get("workflow_mapping") or {},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if backend_type not in {"existing_model", "external_model", "comfyui"}:
        raise HTTPException(status_code=400, detail="unsupported image-generation backend type")
    # 参数档位只接受已知值（M-22）：脏值会静默退回内置启发式，管理员应得到 400
    # 而不是“保存成功但行为不符”。
    if str(config.get("image_param_profile") or "").strip().lower() not in ("", "openai", "aspect_ratio"):
        raise HTTPException(status_code=400, detail="image_param_profile must be openai or aspect_ratio")
    try:
        current = upsert_image_generator(generator_id, config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    current.pop("id", None)
    return {"id": generator_id, "config": _redact_secret(current)}


@router.delete("/image-generation/{generator_id}")
async def delete_image_generation(generator_id: str, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    if delete_image_generator_config(generator_id):
        return {"status": "deleted"}
    raise HTTPException(status_code=404, detail="Image generator not found")


@router.put("/models/image-generation")
async def toggle_model_image_generation(body: dict, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    model_id = body.get("model_id", "")
    enabled = body.get("enabled", False)
    if not model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    if not isinstance(enabled, bool):
        raise HTTPException(status_code=400, detail="enabled must be a boolean")
    if not set_model_image_generation(model_id, enabled):
        raise HTTPException(status_code=404, detail="Model not found")
    return {"model_id": model_id, "image_generation": enabled}



# -- Request/Response detail logs --

_VALID_ENDPOINTS = {"chat_completions", "completions", "messages", "responses", "images_generations"}


# -- System log files --

_VALID_LOG_LEVELS = {"", "DEBUG", "INFO", "WARNING", "ERROR"}


@router.get("/system-logs/meta")
async def system_logs_meta(authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    return {
        "channels": [
            {"id": channel, "filename": filename}
            for channel, filename in available_log_channels().items()
        ],
        "dates": list_log_dates(),
    }


@router.get("/system-logs")
async def list_system_logs_endpoint(
    date: Optional[str] = None,
    channel: str = "app",
    level: str = "",
    q: str = "",
    limit: int = 200,
    offset: int = 0,
    authorization: Optional[str] = Header(None),
):
    await require_admin_session(authorization)
    dates = list_log_dates()
    selected_date = (date or (dates[0] if dates else datetime.now(timezone.utc).strftime("%Y-%m-%d"))).strip()
    level = str(level or "").upper().strip()
    if level not in _VALID_LOG_LEVELS:
        raise HTTPException(status_code=400, detail="invalid log level")
    try:
        data = await anyio.to_thread.run_sync(
            partial(
                read_log_entries,
                selected_date,
                channel,
                limit=max(1, min(int(limit), 1000)),
                offset=max(0, int(offset)),
                level=level,
                q=q,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        **data,
        "date": selected_date,
        "channel": channel,
        "level": level,
        "q": q or "",
    }


@router.get("/request-logs")
async def list_request_logs_endpoint(
    limit: int = 50,
    offset: int = 0,
    endpoint: Optional[str] = None,
    username: Optional[str] = None,
    status: Optional[str] = None,
    request_id: Optional[str] = None,
    authorization: Optional[str] = Header(None),
):
    await require_admin_session(authorization)
    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    if endpoint and endpoint not in _VALID_ENDPOINTS:
        raise HTTPException(status_code=400, detail="invalid endpoint")
    request_id = (request_id or "").strip() or None
    rows = await anyio.to_thread.run_sync(
        partial(
            list_request_logs,
            limit=limit,
            offset=offset,
            endpoint=endpoint,
            username=username,
            status=status,
            request_id=request_id,
            include_bodies=False,
        )
    )
    total = await anyio.to_thread.run_sync(
        partial(
            count_request_logs,
            endpoint=endpoint, username=username, status=status, request_id=request_id,
        )
    )
    return {"items": rows, "total": total, "limit": limit, "offset": offset}


@router.get("/request-logs/{log_id}")
async def get_request_log_endpoint(log_id: int, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    entry = db_get_request_log(int(log_id))
    if not entry:
        raise HTTPException(status_code=404, detail="request log not found")
    return entry


@router.delete("/request-logs/{log_id}")
async def delete_request_log_endpoint(log_id: int, authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    if not db_delete_request_log(int(log_id)):
        raise HTTPException(status_code=404, detail="request log not found")
    return {"status": "deleted", "log_id": int(log_id)}


@router.post("/request-logs/clear")
async def clear_request_logs_endpoint(authorization: Optional[str] = Header(None)):
    username = await require_admin_session(authorization)
    removed = clear_request_logs()
    _app_log.warning("Request logs cleared by admin '%s' (removed=%d)", username, removed)
    return {"status": "ok", "removed": removed}


# -- Config export / import --

_CONFIG_VERSION = 2
_IMPORT_MODES = {"skip", "replace", "merge"}
_USER_EXPORT_VERSION = 1


def _no_store(payload: dict) -> JSONResponse:
    """导出文件可能含可用凭据：禁止浏览器与中间代理缓存。"""
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


def _export_config(include_secrets: bool) -> dict:
    providers = get_providers()
    preprocessors = get_preprocessors()
    image_generators = get_image_generators()
    if not include_secrets:
        for p in providers:
            p["api_key"] = ""
            p.pop("upstream_headers", None)
        for p in preprocessors.values():
            p["api_key"] = ""
        for generator in image_generators.values():
            generator["api_key"] = ""
    return {
        "version": _CONFIG_VERSION,
        "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "include_secrets": include_secrets,
        "providers": providers,
        "preprocessors": preprocessors,
        "image_generators": image_generators,
        "routing_rules": get_routing_rules(),
        "fallback_policies": get_fallback_policies(),
        # 运行参数属于设置的一部分，随配置一起迁移。
        # 只导出磁盘上显式写了的键：把内置默认一起导出会让目标机器从此不再
        # 跟随新版本默认值（与“重置为默认=删键”同一语义）。
        "settings": defaults_written_on_disk(),
    }


def _export_users(include_secrets: bool = False) -> dict:
    users = get_users()
    if not include_secrets:
        # 与 config/export 保持一致：默认不导出可用凭据。导入时空 key 会被
        # 安全跳过（_import_user_api_key 返回 "skipped"），不会破坏恢复流程。
        for user in users:
            for entry in user.get("api_keys", []) or []:
                entry["key"] = ""
                entry["key_omitted"] = True
    return {
        "version": _USER_EXPORT_VERSION,
        "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "include_secrets": bool(include_secrets),
        "users": users,
    }


@router.get("/users/export")
async def export_users_endpoint(
    include_secrets: bool = False,
    authorization: Optional[str] = Header(None),
):
    await require_admin_session(authorization)
    return _no_store(_export_users(bool(include_secrets)))


def _validate_users_payload(payload) -> list:
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="users export must be a JSON object")
    users = payload.get("users", [])
    if not isinstance(users, list):
        raise HTTPException(status_code=400, detail="users must be a list")
    for entry in users:
        if not isinstance(entry, dict) or not str(entry.get("username") or "").strip():
            raise HTTPException(status_code=400, detail="each user must be an object with username")
        if "api_keys" in entry and not isinstance(entry.get("api_keys"), list):
            raise HTTPException(status_code=400, detail="api_keys must be a list")
    return users


def _safe_import_int(value) -> int:
    """导入文件里的统计字段可能是任意脏数据，非法值降级为 0 而不是 500。"""
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _import_user_api_key(username: str, entry: dict, mode: str) -> str:
    key = str(entry.get("key") or "").strip()
    if not key:
        return "skipped"
    allowed_models = entry.get("allowed_models") if isinstance(entry.get("allowed_models"), list) else ["*"]
    name = str(entry.get("name") or "default")
    enabled = bool(entry.get("enabled", True))
    existing_user = get_user(username)
    existing_key = next((item for item in (existing_user or {}).get("api_keys", []) if item.get("key") == key), None)
    if mode == "skip" and existing_key:
        return "skipped"
    if existing_key:
        update_user_api_key(username, key, {"name": name, "allowed_models": allowed_models, "enabled": enabled})
        return "updated"
    from app.database import get_db
    with get_db() as db:
        owner_row = db.execute("SELECT username FROM user_api_keys WHERE key = ?", (key,)).fetchone()
    if owner_row and owner_row["username"] != username:
        return "skipped"
    created_at = str(entry.get("created_at") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    stats = entry.get("stats") if isinstance(entry.get("stats"), dict) else {}
    with get_db() as db:
        db.execute(
            """
            INSERT INTO user_api_keys
                (key, username, name, allowed_models, enabled, total_calls, failed_calls, total_tokens, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key, username, name, json.dumps(allowed_models, ensure_ascii=False), 1 if enabled else 0,
                _safe_import_int(stats.get("total_calls")), _safe_import_int(stats.get("failed_calls")),
                _safe_import_int(stats.get("total_tokens")), created_at,
            ),
        )
    return "created"


def _import_user(entry: dict, mode: str) -> tuple[str, dict]:
    username = str(entry.get("username") or "").strip()
    existing = get_user(username)
    user_payload = {
        "username": username,
        "display_name": str(entry.get("display_name") or username),
        "enabled": bool(entry.get("enabled", True)),
    }
    if mode == "skip" and existing:
        user_outcome = "skipped"
    elif existing:
        if mode == "merge":
            update_user(username, {k: v for k, v in user_payload.items() if k != "username" and v not in (None, "")})
        else:
            update_user(username, {k: v for k, v in user_payload.items() if k != "username"})
        user_outcome = "updated"
    else:
        add_user(user_payload)
        user_outcome = "created"

    key_summary = {}
    if not (mode == "skip" and existing):
        for key_entry in entry.get("api_keys", []) or []:
            if isinstance(key_entry, dict):
                outcome = _import_user_api_key(username, key_entry, mode)
                key_summary[outcome] = key_summary.get(outcome, 0) + 1
    return user_outcome, key_summary


@router.post("/users/import")
async def import_users_endpoint(payload: dict, authorization: Optional[str] = Header(None)):
    username = await require_admin_session(authorization)
    mode = str(payload.get("mode") or "skip").lower()
    if mode not in _IMPORT_MODES:
        raise HTTPException(status_code=400, detail=f"mode must be one of {sorted(_IMPORT_MODES)}")
    users = _validate_users_payload(payload)
    summary = {"users": {}, "api_keys": {}}
    for entry in users:
        user_outcome, key_summary = _import_user(entry, mode)
        summary["users"][user_outcome] = summary["users"].get(user_outcome, 0) + 1
        for outcome, count in key_summary.items():
            summary["api_keys"][outcome] = summary["api_keys"].get(outcome, 0) + count
    _app_log.info("Users imported by '%s' mode=%s summary=%s", username, mode, summary)
    return {"status": "ok", "mode": mode, "summary": summary}


# -- 运行参数（config.json 的 defaults 段）--

_settings_log = get_logger("settings")


def _audit_settings(username: str, source: str, before: dict, changes: dict, removed=()) -> None:
    """运行参数变更审计。

    config.json 不入库、生产文件在 volume 里，没有版本历史可查；这份日志是唯一
    能回答“这个值是什么时候、被谁改的”的地方。
    """
    for key, value in (changes or {}).items():
        _settings_log.info(
            "admin=%s source=%s action=set key=%s old=%s new=%s", username, source, key, before.get(key), value
        )
    for key in removed or ():
        _settings_log.info(
            "admin=%s source=%s action=reset key=%s old=%s new=<内置默认>", username, source, key, before.get(key)
        )


def _patch_config_defaults(cfg, values: dict, remove: tuple[str, ...] = ()) -> None:
    """写入 defaults 段。

    写不进去必须响亮失败（500 = 网关自己的基础设施错误），不能退成“内存生效、
    重启丢失”的静默降级；也不走客户端错误映射器，因为这里没有上游参与。
    """
    try:
        cfg.patch("defaults", values, remove=remove)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"配置文件写入失败（{cfg.file_status()['path']}）：{exc}") from exc


def _settings_items() -> list[dict]:
    """schema + 磁盘显式写入的键 + 当前生效值，界面一次读完即可渲染。"""
    entries = settings_schema.schema()
    written = defaults_written_on_disk()
    live = get_config().config.get("defaults") or {}
    items: list[dict] = []
    for key, entry in entries.items():
        value = live.get(key, entry["default"])
        # danger = 当前值是否触发风险（服务端权威判定）；danger_rule = 规则本身，
        # 界面用它对待提交值做预检查，避免管理员提交后才看到 409。
        items.append({
            **entry,
            "value": value,
            "written": key in written,
            "source": "file" if key in written else "builtin",
            "danger_rule": entry.get("danger"),
            "danger": settings_schema.danger_for(key, value),
        })
    return items


def _read_only_config() -> dict:
    """顶层配置的只读展示。

    这些键改了必须重启：lifespan 里 init_db / init_logging 只跑一次，热改只会让
    文件与运行时不一致，比不让改更糟。
    """
    cfg = get_config().config
    return {
        "host": cfg.get("host"),
        "port": cfg.get("port"),
        "reload": cfg.get("reload"),
        "database": cfg.get("database"),
        "image_result_dir": cfg.get("image_result_dir"),
        "cors_allow_origins": cfg.get("cors_allow_origins"),
        "logging": cfg.get("logging"),
    }


@router.get("/settings")
async def get_settings(authorization: Optional[str] = Header(None)):
    await require_admin_session(authorization)
    cfg = get_config()
    return {
        "items": _settings_items(),
        "groups": [{"id": gid, "label": label} for gid, label in settings_schema.group_order()],
        "file": cfg.file_status(),
        "readOnly": _read_only_config(),
        "runtimeHooks": registered_hooks(),
    }


@router.put("/settings")
async def update_settings(payload: dict, authorization: Optional[str] = Header(None)):
    username = await require_admin_session(authorization)
    values = payload.get("values") if isinstance(payload, dict) else None
    if not isinstance(values, dict) or not values:
        raise HTTPException(status_code=400, detail="values 必须是非空 JSON 对象")
    cfg = get_config()
    before = dict(cfg.config.get("defaults") or {})
    try:
        normalized = settings_schema.validate_values(values, current=before)
    except settings_schema.SettingsValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    # 风险判定在服务端重做一遍，不信任界面：界面可以绕过，规则只有一份。
    dangers = [
        f"{key}={value}"
        for key, value in normalized.items()
        if settings_schema.danger_for(key, value)
    ]
    if dangers and payload.get("confirmDanger") is not True:
        # 这里只列键值；具体风险文案由界面按 schema 里的 danger 规则本地翻译，
        # 把 i18n 键拼进错误串只会让管理员看到一串代码标识。
        raise HTTPException(
            status_code=409,
            detail="以下取值会放宽限制或关闭保护，需勾选确认后重试：" + "、".join(dangers),
        )

    _patch_config_defaults(cfg, normalized)
    applied = apply_runtime_config()
    _audit_settings(username, "ui", before, normalized)
    return {
        "items": _settings_items(),
        "applied": applied,
        "failedHooks": {name: result for name, result in applied.items() if result != "applied"},
        "file": cfg.file_status(),
    }


@router.post("/settings/reset")
async def reset_settings(payload: dict, authorization: Optional[str] = Header(None)):
    """“重置为默认”= 从文件删除该键，而不是写回当前默认值。

    写回当前默认值会把值永久固化在文件里，此后网关升级带来的新默认值对该键失效；
    删除键才能让内置默认重新接管，也才是管理员期望的“恢复默认”。
    """
    username = await require_admin_session(authorization)
    keys = payload.get("keys") if isinstance(payload, dict) else None
    if not isinstance(keys, list) or not keys:
        raise HTTPException(status_code=400, detail="keys 必须是非空数组")
    unknown = [str(key) for key in keys if str(key) not in settings_schema.known_keys()]
    if unknown:
        raise HTTPException(status_code=400, detail=f"未知设置项：{'、'.join(unknown)}")

    cfg = get_config()
    before = dict(cfg.config.get("defaults") or {})
    _patch_config_defaults(cfg, {}, tuple(str(key) for key in keys))
    applied = apply_runtime_config()
    _audit_settings(username, "reset", before, {}, removed=tuple(str(key) for key in keys))
    return {
        "items": _settings_items(),
        "applied": applied,
        "failedHooks": {name: result for name, result in applied.items() if result != "applied"},
        "file": cfg.file_status(),
    }


@router.post("/config/reload")
async def reload_config_endpoint(authorization: Optional[str] = Header(None)):
    """从磁盘重读 config.json 并推送运行时对象。

    给“SSH 手改文件”这条工作流用的：以前必须重启整个网关才能生效，而网关同时
    承载管理页与在线流量，重启就是服务中断。
    """
    username = await require_admin_session(authorization)
    cfg = get_config()
    before = dict(cfg.config.get("defaults") or {})
    before_top = {key: cfg.config.get(key) for key in settings_schema.RESTART_REQUIRED_TOP_LEVEL}
    try:
        manager = reload_config()
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid config file: {exc}") from exc
    applied = apply_runtime_config()
    after = dict(manager.config.get("defaults") or {})
    changed = sorted(key for key in set(before) | set(after) if before.get(key) != after.get(key))
    top_changed = sorted(key for key in before_top if before_top.get(key) != manager.config.get(key))
    _audit_settings(username, "reload", before, {key: after[key] for key in changed if key in after})
    return {
        "file": manager.file_status(),
        "changedKeys": changed,
        # 顶层键不会热生效，单独报出来提醒管理员需要重启。
        "restartRequiredChangedKeys": top_changed,
        "applied": applied,
        "failedHooks": {name: result for name, result in applied.items() if result != "applied"},
    }


@router.get("/config/export")
async def export_config_endpoint(
    include_secrets: bool = False,
    authorization: Optional[str] = Header(None),
):
    await require_admin_session(authorization)
    return _no_store(_export_config(bool(include_secrets)))


def _validate_config_payload(payload) -> tuple[list, dict, dict, list, list]:
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="config must be a JSON object")
    providers = payload.get("providers", [])
    preprocessors = payload.get("preprocessors", {})
    image_generators = payload.get("image_generators", {})
    routing = payload.get("routing_rules", [])
    fallbacks = payload.get("fallback_policies", [])
    if not isinstance(providers, list):
        raise HTTPException(status_code=400, detail="providers must be a list")
    if not isinstance(preprocessors, dict):
        raise HTTPException(status_code=400, detail="preprocessors must be an object")
    if not isinstance(image_generators, dict):
        raise HTTPException(status_code=400, detail="image_generators must be an object")
    if not isinstance(routing, list):
        raise HTTPException(status_code=400, detail="routing_rules must be a list")
    if not isinstance(fallbacks, list):
        raise HTTPException(status_code=400, detail="fallback_policies must be a list")
    for entry in providers:
        if not isinstance(entry, dict) or not entry.get("id"):
            raise HTTPException(status_code=400, detail="each provider must be an object with id")
    for entry in routing:
        if not isinstance(entry, dict) or not entry.get("id"):
            raise HTTPException(status_code=400, detail="each routing_rule must be an object with id")
    for entry in fallbacks:
        if not isinstance(entry, dict) or not entry.get("id"):
            raise HTTPException(status_code=400, detail="each fallback_policy must be an object with id")
    for preprocessor_id, config in preprocessors.items():
        if not str(preprocessor_id or "").strip() or not isinstance(config, dict):
            raise HTTPException(status_code=400, detail="preprocessors must map ids to objects")
    for generator_id, config in image_generators.items():
        if not str(generator_id or "").strip() or not isinstance(config, dict):
            raise HTTPException(status_code=400, detail="image_generators must map ids to objects")
    return providers, preprocessors, image_generators, routing, fallbacks


async def _validate_imported_upstream_urls(providers, preprocessors, image_generators) -> None:
    """导入路径不得绕过保存时的上游地址校验（S6）。

    否则一份恶意导出文件可以把 file:// 或云元数据地址写进 providers，
    之后由健康检查、模型发现或代理请求直接发起。

    必须走 async DNS 校验（validate_upstream_url_async）：旧实现只做同步字面
    校验，连保存路径都有的“解析后命中元数据 IP”检查都缺失，一个解析到
    169.254.169.254 的域名可直接导入（bug-2026-10-05 M-4③）。
    """
    from app.services.url_guard import UnsafeUpstreamURL, validate_upstream_url_async

    async def check(value, field: str) -> None:
        base = str(value or "")
        if not base.strip():
            return
        try:
            await validate_upstream_url_async(base, field=field)
        except UnsafeUpstreamURL as exc:
            raise HTTPException(status_code=400, detail=f"{field}: {exc}") from exc

    for index, entry in enumerate(providers or []):
        if isinstance(entry, dict):
            await check(entry.get("api_base"), f"providers[{index}].api_base")
    for pid, config in (preprocessors or {}).items():
        if isinstance(config, dict):
            await check(config.get("api_base"), f"preprocessors[{pid}].api_base")
    for gid, config in (image_generators or {}).items():
        if isinstance(config, dict):
            await check(config.get("api_base"), f"image_generators[{gid}].api_base")


def _import_provider(entry: dict, mode: str) -> str:
    """Return one of 'created', 'updated', 'skipped'."""
    pid = str(entry.get("id") or "").strip()
    if not pid:
        return "skipped"
    existing = get_provider(pid)
    payload = dict(entry)
    # add_provider 依赖 name 字段；手工编辑的导入文件可能缺 name，
    # 不能让它变成 KeyError → 500，退而用 id 作为名称。
    payload.setdefault("name", pid)
    # Legacy config exports used one mixed ``extra_headers`` object.  Keep
    # imports backward-compatible while storing the two new concerns apart.
    legacy_headers = payload.pop("extra_headers", None)
    if isinstance(legacy_headers, dict):
        payload.setdefault(
            "provider_options",
            {key: value for key, value in legacy_headers.items() if key in {"thinking", "thinking_budget_tokens"}},
        )
        payload.setdefault(
            "upstream_headers",
            {key: value for key, value in legacy_headers.items() if key not in {"thinking", "thinking_budget_tokens"}},
        )
    if not payload.get("api_key"):
        payload.pop("api_key", None)
    if mode == "skip" and existing:
        return "skipped"
    if mode == "merge" and existing:
        merged = {**existing, **{k: v for k, v in payload.items() if v not in (None, "", [], {})}}
        update_provider(pid, merged)
        return "updated"
    if existing:
        update_provider(pid, payload)
        return "updated"
    add_provider(payload)
    return "created"


def _import_preprocessor(preprocessor_id: str, config: dict, mode: str) -> str:
    pid = str(preprocessor_id or "").strip()
    if not pid:
        return "skipped"
    existing = get_preprocessors().get(pid)
    payload = dict(config or {})
    if not payload.get("api_key"):
        payload.pop("api_key", None)
    if mode == "skip" and existing:
        return "skipped"
    if mode == "merge" and existing:
        payload = {**existing, **{k: v for k, v in payload.items() if v not in (None, "", [], {})}}
    upsert_preprocessor(pid, payload)
    return "updated" if existing else "created"


def _import_image_generator(generator_id: str, config: dict, mode: str) -> str:
    gid = str(generator_id or "").strip()
    if not gid:
        return "skipped"
    existing = get_image_generators().get(gid)
    payload = dict(config or {})
    if not payload.get("api_key"):
        payload.pop("api_key", None)
    if mode == "skip" and existing:
        return "skipped"
    if mode == "merge" and existing:
        payload = {**existing, **{k: v for k, v in payload.items() if v not in (None, "", [], {})}}
    upsert_image_generator(gid, payload)
    return "updated" if existing else "created"


def _import_routing_rule(entry: dict, mode: str) -> str:
    rid = str(entry.get("id") or "").strip()
    if not rid:
        return "skipped"
    existing = get_routing_rule(rid)
    payload = {k: entry.get(k) for k in (
        "name", "enabled", "username", "api_key_pattern", "match_model", "match_scope", "target_model", "target_provider"
    ) if k in entry}
    if mode == "skip" and existing:
        return "skipped"
    if existing:
        update_routing_rule(rid, payload)
        return "updated"
    add_routing_rule({**payload, "id": rid})
    return "created"


def _import_fallback_policy(entry: dict, mode: str) -> str:
    pid = str(entry.get("id") or "").strip()
    if not pid:
        return "skipped"
    existing = get_fallback_policy(pid)
    payload = {k: entry.get(k) for k in (
        "name", "enabled", "match_provider", "match_model", "triggers", "chain", "attempt_timeout"
    ) if k in entry}
    if mode == "skip" and existing:
        return "skipped"
    if existing:
        update_fallback_policy(pid, payload)
        return "updated"
    add_fallback_policy({**payload, "id": pid})
    return "created"


def _import_settings(payload: dict, mode: str, username: str) -> dict:
    """导入 payload 里的 settings 段（config.json defaults 的显式写入项）。

    逐键走与 PUT /admin/settings 完全相同的校验，非法键记入错误而不中断整份导入；
    写入同样只动指定键（patch），写后推送运行时对象。mode=skip 时整段保留现状。
    """
    raw = payload.get("settings")
    if raw is None:
        return {"applied": 0, "skipped": 0, "errors": []}
    if not isinstance(raw, dict):
        return {"applied": 0, "skipped": 0, "errors": ["settings 必须是 JSON 对象"]}
    if not raw:
        return {"applied": 0, "skipped": 0, "errors": []}
    if mode == "skip":
        return {"applied": 0, "skipped": len(raw), "errors": []}

    normalized: dict = {}
    errors: list[str] = []
    # 风险值在导入路径同样需要显式确认：否则一份导出文件就能静默禁用请求体上限、
    # 关掉 payload 脱敏或放宽 SSRF 边界，界面那条确认线就成了可绕过的摆设。
    confirmed = payload.get("confirmDanger") is True
    for key, value in raw.items():
        key_str = str(key)
        try:
            checked_val = settings_schema.validate(key_str, value)
        except settings_schema.SettingsValidationError as exc:
            errors.append(str(exc))
            continue
        danger = settings_schema.danger_for(key_str, checked_val)
        if danger and not confirmed:
            errors.append(f"{key}: 该取值会放宽限制或关闭保护，导入已拒绕（需 confirmDanger）")
            continue
        normalized[key_str] = checked_val
    if normalized:
        cfg = get_config()
        before = dict(cfg.config.get("defaults") or {})
        try:
            settings_schema.validate_cross_field_values(normalized, current=before)
        except settings_schema.SettingsValidationError as exc:
            errors.append(str(exc))
            for key_str in list(normalized):
                if key_str.startswith("loop_guard_"):
                    normalized.pop(key_str, None)
    if normalized:
        cfg = get_config()
        before = dict(cfg.config.get("defaults") or {})
        try:
            cfg.patch("defaults", normalized)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"settings 写入失败: {exc}")
        else:
            apply_runtime_config()
            _audit_settings(username, "import", before, normalized)
    return {"applied": len(normalized), "skipped": len(errors), "errors": errors}


@router.post("/config/import")
async def import_config_endpoint(payload: dict, authorization: Optional[str] = Header(None)):
    username = await require_admin_session(authorization)
    mode = str(payload.get("mode") or "skip").lower()
    if mode not in _IMPORT_MODES:
        raise HTTPException(status_code=400, detail=f"mode must be one of {sorted(_IMPORT_MODES)}")
    providers, preprocessors, image_generators, routing, fallbacks = _validate_config_payload(payload)
    await _validate_imported_upstream_urls(providers, preprocessors, image_generators)

    summary = {"providers": {}, "preprocessors": {}, "image_generators": {}, "routing_rules": {}, "fallback_policies": {}}
    errors: list[str] = []
    def _run(section: str, label: str, fn) -> None:
        # 单条导入失败不再让整个请求 500：记入 errors 后继续，
        # 避免损坏的导入文件把数据库留在半导入状态且无任何反馈。
        try:
            outcome = fn()
        except HTTPException as exc:
            outcome = "failed"
            errors.append(f"{label}: {exc.detail}")
        except Exception as exc:
            outcome = "failed"
            errors.append(f"{label}: {exc}")
        summary[section][outcome] = summary[section].get(outcome, 0) + 1

    for index, entry in enumerate(providers):
        _run("providers", f"providers[{index}]", lambda entry=entry: _import_provider(entry, mode))
    for preprocessor_id, config in preprocessors.items():
        _run("preprocessors", f"preprocessors[{preprocessor_id}]", lambda pid=preprocessor_id, cfg=config: _import_preprocessor(pid, cfg, mode))
    for generator_id, config in image_generators.items():
        _run("image_generators", f"image_generators[{generator_id}]", lambda gid=generator_id, cfg=config: _import_image_generator(gid, cfg, mode))
    for index, entry in enumerate(routing):
        _run("routing_rules", f"routing_rules[{index}]", lambda entry=entry: _import_routing_rule(entry, mode))
    for index, entry in enumerate(fallbacks):
        _run("fallback_policies", f"fallback_policies[{index}]", lambda entry=entry: _import_fallback_policy(entry, mode))

    settings_result = _import_settings(payload, mode, username)
    summary["settings"] = settings_result["applied"]
    errors.extend(settings_result["errors"])

    _app_log.info("Config imported by '%s' mode=%s summary=%s errors=%d", username, mode, summary, len(errors))
    return {"status": "ok" if not errors else "partial", "mode": mode, "summary": summary, "errors": errors}
