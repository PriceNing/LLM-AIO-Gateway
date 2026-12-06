import json
import time
import uuid
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any

import anyio
import asyncio

from app.core.outcome import (
    apply_outcome_to_details,
    is_client_disconnect_error,
    stats_counters_for_status,
)
from app.core.output import InternalOutputEvent, aclose_async_iterator
from app.core.text import error_detail_for_log, friendly_error_msg
from app.core.tool_leak import parse_leaked_tool_calls
from app.database import increment_global_stats, increment_user_usage
from app.protocols.egress import (
    render_anthropic_messages_sse,
    render_chat_completions_sse,
    render_completions_sse,
    render_responses_error_sse,
    render_responses_sse,
)
from app.services.logger import get_logger


_app_log = get_logger("app")
_error_log = get_logger("error")
_tool_log = get_logger("tool_calls")

RequestLogger = Callable[..., None]
RequestDetailRecorder = Callable[..., None]
RememberResponseChainKey = Callable[[str, str], None]
RememberReasoningContent = Callable[[str, str, Any], None]


async def iter_output_idle_timeout(
    events,
    *,
    idle_seconds: float | None,
    is_output: Callable[[Any], bool],
    error_factory: Callable[[float], BaseException],
):
    """已向客户端产出首个可见输出后，限制两次上游产出之间的空闲时长。

    为何要单独有这一层：``provider.request_timeout`` 透传给 httpx 后是**分段读超时**
    （不是总时长上限），它对“冷 prefill 静默”和“解码期间的块间静默”是同一个旋钮。
    本地长上下文引擎需要 300 秒容忍 prefill，同一个数值用在解码阶段就意味着真死
    也要 5 分钟才发现。本包装器只在**首个可见输出之后**计时，因此不会砍 prefill，
    也不与首字超时争权；两者天然对齐（首字前由 provider.request_timeout / fallback
    attempt_timeout 负责）。

    语义边界：本函数不判断“上游是否真的死了”，只给出一个与上游无关的静默上限；
    条件里不出现 provider/model 名称。任何上游产出（包括不可见的 usage/metadata 帧）
    都重新计时，因为它已经证明连接还活着。``idle_seconds`` 为 0/None 时零开销透传。

    注意：超时只能在事件循环层“停止等待”，不能把卡在同步 socket 读上的工作线程拉
    回来（liteLLM 同步流）；那条路径的收尾见 ``adapters.streaming.iter_stream_async``。
    """
    agen = events if hasattr(events, "__anext__") else events.__aiter__()
    if not idle_seconds or idle_seconds <= 0:
        try:
            async for item in agen:
                yield item
        finally:
            await aclose_async_iterator(agen)
        return

    started = False
    try:
        while True:
            try:
                if started:
                    with anyio.move_on_after(float(idle_seconds)) as scope:
                        item = await agen.__anext__()
                    if scope.cancelled_caught:
                        raise error_factory(float(idle_seconds))
                else:
                    item = await agen.__anext__()
            except StopAsyncIteration:
                return
            if not started and is_output(item):
                started = True
            yield item
    finally:
        # 被砍、报错、上层提前丢弃都要级联关闭内层上游流（S5 不变量）。
        await aclose_async_iterator(agen)


async def record_streaming_events(
    events,
    *,
    conv_key: str,
    tool_only_turns=None,
    remember_reasoning_content: RememberReasoningContent | None = None,
):
    accumulated_reasoning = ""
    has_text = False
    has_tools = False
    tool_ids = []

    def finalize() -> None:
        nonlocal accumulated_reasoning
        if accumulated_reasoning and remember_reasoning_content is not None:
            remember_reasoning_content(conv_key, accumulated_reasoning, tool_ids)
            _app_log.debug(
                "[stream_policy] STORED rc key=%s len=%d tool_ids=%d",
                conv_key[:60],
                len(accumulated_reasoning),
                len(tool_ids),
            )
            accumulated_reasoning = ""
        if tool_only_turns is not None:
            if has_tools and not has_text:
                count = tool_only_turns.increment(conv_key)
                _app_log.debug("[stream_policy] tool_only_increment key=%s count=%d", conv_key[:60], count)
            else:
                tool_only_turns.reset(conv_key)
                _app_log.debug(
                    "[stream_policy] tool_only_reset key=%s has_tools=%s has_text=%s",
                    conv_key[:60],
                    has_tools,
                    has_text,
                )

    finalized = False
    async for event in events:
        if event.kind == "text_delta" and event.text:
            has_text = True
        elif event.kind == "reasoning_delta" and event.reasoning:
            accumulated_reasoning += event.reasoning
        elif event.kind == "tool_call_start":
            has_tools = True
            if event.tool_call_id:
                tool_ids.append(event.tool_call_id)
        elif event.kind == "message_done":
            finalize()
            finalized = True
        yield event

    if not finalized:
        finalize()


async def stream_internal_output(
    *,
    events,
    endpoint: str,
    model: str,
    username: str,
    api_key_value: str,
    provider_id: str,
    requested_model: str,
    log_request: RequestLogger,
    record_request_log: RequestDetailRecorder | None = None,
    previous_response_id: str | None = None,
    conv_key: str = "",
    remember_response_chain_key: RememberResponseChainKey | None = None,
    remember_reasoning_content: RememberReasoningContent | None = None,
    tool_only_turns=None,
    base_details: dict[str, Any] | None = None,
    render_extra: dict[str, Any] | None = None,
    declared_tools: list | None = None,
):
    total_tokens = 0
    final_model = model
    final_provider_id = provider_id or ""
    visible_output_started = False
    saw_message_done = False
    stream_details: dict[str, Any] = {"stream": True, "fallback_status": "unused"}
    if base_details:
        stream_details.update(base_details)
        stream_details.setdefault("stream", True)
        stream_details.setdefault("fallback_status", "unused")
    streamed_text_parts: list[str] = []
    streamed_reasoning_parts: list[str] = []
    streamed_tool_calls: list[dict[str, Any]] = []
    active_tools: dict[int, dict[str, Any]] = {}
    streamed_usage: dict[str, Any] = {}
    stream_started_at = time.monotonic()
    first_output_at: float | None = None
    _app_log.debug(
        "[stream_orchestrator] START endpoint=%s provider=%s model=%s requested=%s conv_key=%s previous_response_id=%s",
        endpoint,
        provider_id or "",
        model,
        requested_model,
        conv_key[:60],
        previous_response_id or "",
    )

    async def metered_events():
        nonlocal total_tokens, final_model, final_provider_id, visible_output_started, stream_details
        nonlocal streamed_text_parts, streamed_reasoning_parts, streamed_tool_calls, streamed_usage
        nonlocal first_output_at, saw_message_done
        async for event in record_streaming_events(
            events,
            conv_key=conv_key,
            remember_reasoning_content=remember_reasoning_content,
            tool_only_turns=tool_only_turns,
        ):
            if event.kind == "metadata":
                final_model = str(event.metadata.get("model") or final_model)
                final_provider_id = str(event.metadata.get("provider_id") or final_provider_id)
                for key in (
                    "stream",
                    "attempt_index",
                    "fallback_status",
                    "fallback_reason",
                    "error_trigger",
                    "error_stage",
                    "attempted_model",
                    "attempted_provider",
                    "fallback_attempts",
                    "routing_matched",
                    "routing_rule_id",
                    "routing_rule_name",
                    "routing_reason",
                    "routed_model",
                    "routed_provider",
                    "upstream_endpoint",
                    "responses_mode",
                    "native_attempted",
                    "native_failure_endpoint",
                    "native_failure_status",
                    "native_failure_reason",
                    "native_failure_message",
                    "native_attempts",
                ):
                    if key in event.metadata:
                        stream_details[key] = event.metadata[key]
                continue
            if event.kind == "usage":
                total_tokens = event.usage.get("total_tokens", total_tokens) or total_tokens
                streamed_usage.update(event.usage or {})
            if event.kind in ("text_delta", "reasoning_delta"):
                if event.text or event.reasoning:
                    visible_output_started = True
                    if first_output_at is None:
                        first_output_at = time.monotonic()
                if event.kind == "text_delta" and event.text:
                    streamed_text_parts.append(event.text)
                elif event.kind == "reasoning_delta" and event.reasoning:
                    streamed_reasoning_parts.append(event.reasoning)
            elif event.kind == "tool_call_start":
                visible_output_started = True
                if first_output_at is None:
                    first_output_at = time.monotonic()
                if event.tool_call_id or event.name:
                    active_tools[event.tool_index] = {
                        "id": event.tool_call_id or "",
                        "name": event.name or "",
                        "arguments": "",
                    }
            elif event.kind == "tool_call_arguments_delta":
                entry = active_tools.get(event.tool_index)
                if entry is None:
                    entry = {
                        "id": event.tool_call_id or "",
                        "name": event.name or "",
                        "arguments": "",
                    }
                    active_tools[event.tool_index] = entry
                if event.name:
                    entry["name"] = event.name
                if event.tool_call_id:
                    entry["id"] = event.tool_call_id
                entry["arguments"] = event.arguments or (
                    (entry.get("arguments") or "") + (event.arguments_delta or "")
                )
            elif event.kind == "tool_call_done":
                entry = active_tools.pop(event.tool_index, None)
                if entry is None and (event.tool_call_id or event.name or event.arguments):
                    entry = {"id": "", "name": "", "arguments": ""}
                if entry is not None:
                    if event.name:
                        entry["name"] = event.name
                    if event.tool_call_id:
                        entry["id"] = event.tool_call_id
                    if event.arguments:
                        entry["arguments"] = event.arguments
                    streamed_tool_calls.append(entry)
            elif event.kind == "message_done":
                saw_message_done = True
                visible_output_started = True
                if first_output_at is None:
                    first_output_at = time.monotonic()
                for idx in sorted(active_tools):
                    streamed_tool_calls.append(active_tools[idx])
                active_tools.clear()
            yield event

    response_id = f"resp_{uuid.uuid4().hex}" if endpoint == "responses" else None
    if endpoint == "responses" and remember_response_chain_key is not None and conv_key:
        remember_response_chain_key(response_id, conv_key)

    upstream_events = metered_events()

    try:
        if endpoint == "chat_completions":
            async for line in render_chat_completions_sse(
                upstream_events,
                model=model,
                include_usage=bool((render_extra or {}).get("include_usage")),
            ):
                yield line
        elif endpoint == "completions":
            async for line in render_completions_sse(upstream_events, model=model):
                yield line
        elif endpoint == "messages":
            async for line in render_anthropic_messages_sse(upstream_events, model=model):
                yield line
        elif endpoint == "responses":
            async for line in render_responses_sse(
                upstream_events,
                model=model,
                previous_response_id=previous_response_id,
                response_id=response_id,
                extra=render_extra,
            ):
                yield line
        # 流式回程泄漏检测：只记录不修改（缓冲修复伤 TTFT 且泄漏长度无界，
        # 决策依据见 core/tool_leak 模块注释；命中数据用于评估是否值得升级）。
        if declared_tools and not streamed_tool_calls:
            try:
                leaked_blocks = parse_leaked_tool_calls("".join(streamed_text_parts), declared_tools)
            except Exception:
                leaked_blocks = None
            if leaked_blocks:
                stream_details["tool_leak_detected"] = len(leaked_blocks)
                _tool_log.warning(
                    "[tool_leak.detected_stream] endpoint=%s provider=%s model=%s blocks=%d (streaming passthrough, not repaired)",
                    endpoint, final_provider_id or "-", final_model, len(leaked_blocks),
                )
        success_details = apply_outcome_to_details(
            {**stream_details, "partial_output": False},
            success=True,
            partial_output=False,
        )
        _attach_stream_performance(success_details, streamed_usage, first_output_at, stream_started_at)
        counters = stats_counters_for_status(success_details.get("status", "ok"))
        await _invoke_log_request(
            log_request,
            username,
            api_key_value,
            final_model,
            final_provider_id,
            endpoint,
            counters.hard_success,
            total_tokens,
            requested_model,
            details=success_details,
        )
        await _invoke_record_request_log(
            record_request_log,
            success=counters.hard_success,
            status=success_details.get("status", "ok"),
            tokens=total_tokens,
            details=success_details,
            streamed_text_parts=streamed_text_parts,
            streamed_reasoning_parts=streamed_reasoning_parts,
            streamed_tool_calls=streamed_tool_calls,
            streamed_usage=streamed_usage,
            final_model=final_model,
            final_provider_id=final_provider_id,
            visible_output_started=visible_output_started,
            generation_started_at=first_output_at or stream_started_at,
            request_started_at=stream_started_at,
        )
        await _record_stream_stats(
            username,
            api_key_value,
            hard_success=counters.hard_success,
            total_tokens=total_tokens,
            degraded=counters.degraded,
            rejected=counters.rejected,
            cancelled=counters.cancelled,
        )
        _app_log.debug(
            "[stream_orchestrator] DONE endpoint=%s provider=%s model=%s total_tokens=%d status=%s",
            endpoint,
            final_provider_id,
            final_model,
            total_tokens,
            success_details.get("status"),
        )
    except BaseException as exc:
        if is_client_disconnect_error(exc):
            # 口径与 native 路径的 completed_output_item 对齐：
            # - 已流完的工具调用（tool_call_done）= 完成回合（Codex 会在工具项
            #   完成后主动关闭 SSE 再发后续请求），记成功；
            # - 收到 message_done 且已有文本产出 = 响应已完整，记成功；
            # - 只有部分文本、未完成回合 = 取消。
            closed_after_output = bool(streamed_tool_calls) or bool(
                saw_message_done and (streamed_text_parts or streamed_reasoning_parts)
            )
            logged_model = str(final_model or model or "-")
            logged_provider = str(final_provider_id or provider_id or "")
            if closed_after_output:
                if not saw_message_done:
                    if streamed_reasoning_parts and remember_reasoning_content is not None and conv_key:
                        remember_reasoning_content(
                            conv_key,
                            "".join(streamed_reasoning_parts),
                            [tc["id"] for tc in streamed_tool_calls if tc.get("id")],
                        )
                    if tool_only_turns is not None and conv_key:
                        if streamed_tool_calls and not streamed_text_parts:
                            tool_only_turns.increment(conv_key)
                        else:
                            tool_only_turns.reset(conv_key)
                success_details = apply_outcome_to_details(
                    {
                        **stream_details,
                        "stream": True,
                        "client_disconnected": True,
                        "stream_closed_after_output": True,
                    },
                    success=True,
                    partial_output=False,
                )
                _attach_stream_performance(success_details, streamed_usage, first_output_at, stream_started_at)
                counters = stats_counters_for_status(success_details.get("status", "ok"))
                with anyio.CancelScope(shield=True):
                    with anyio.move_on_after(5.0):
                        await _invoke_log_request(
                            log_request,
                            username,
                            api_key_value,
                            logged_model,
                            logged_provider,
                            endpoint,
                            counters.hard_success,
                            total_tokens,
                            requested_model,
                            details=success_details,
                        )
                        await _invoke_record_request_log(
                            record_request_log,
                            success=counters.hard_success,
                            status=success_details.get("status", "ok"),
                            tokens=total_tokens,
                            details=success_details,
                            streamed_text_parts=streamed_text_parts,
                            streamed_reasoning_parts=streamed_reasoning_parts,
                            streamed_tool_calls=streamed_tool_calls,
                            streamed_usage=streamed_usage,
                            final_model=logged_model,
                            final_provider_id=logged_provider,
                            visible_output_started=visible_output_started,
                            generation_started_at=first_output_at or stream_started_at,
                            request_started_at=stream_started_at,
                        )
                        await _record_stream_stats(
                            username,
                            api_key_value,
                            hard_success=counters.hard_success,
                            total_tokens=total_tokens,
                            degraded=counters.degraded,
                            rejected=counters.rejected,
                            cancelled=counters.cancelled,
                        )
            else:
                cancel_details = apply_outcome_to_details(
                    {
                        **stream_details,
                        "stream": True,
                        "client_disconnected": True,
                        "error_message": "client disconnected",
                        "status": "cancelled",
                    },
                    success=False,
                    partial_output=visible_output_started,
                )
                cancel_details["status"] = "cancelled"
                _attach_stream_performance(cancel_details, streamed_usage, first_output_at, stream_started_at)
                _app_log.warning(
                    "[%s_stream.cancelled] provider=%s model=%s partial=%s tokens=%d",
                    endpoint,
                    logged_provider or "-",
                    logged_model,
                    visible_output_started,
                    total_tokens,
                )
                with anyio.CancelScope(shield=True):
                    with anyio.move_on_after(5.0):
                        await _invoke_log_request(
                            log_request,
                            username,
                            api_key_value,
                            logged_model,
                            logged_provider,
                            endpoint,
                            False,
                            total_tokens,
                            requested_model,
                            details=cancel_details,
                        )
                        await _invoke_record_request_log(
                            record_request_log,
                            success=False,
                            status="cancelled",
                            tokens=total_tokens,
                            details=cancel_details,
                            streamed_text_parts=streamed_text_parts,
                            streamed_reasoning_parts=streamed_reasoning_parts,
                            streamed_tool_calls=streamed_tool_calls,
                            streamed_usage=streamed_usage,
                            final_model=logged_model,
                            final_provider_id=logged_provider,
                            visible_output_started=visible_output_started,
                            generation_started_at=first_output_at or stream_started_at,
                            request_started_at=stream_started_at,
                            error_message="client disconnected",
                        )
                        await _record_stream_stats(
                            username,
                            api_key_value,
                            hard_success=False,
                            total_tokens=0,
                            cancelled=True,
                        )
                if tool_only_turns is not None and conv_key:
                    tool_only_turns.reset(conv_key)
            if isinstance(exc, Exception) and not isinstance(exc, asyncio.CancelledError):
                return
            raise

        if not isinstance(exc, Exception):
            raise

        error_msg = friendly_error_msg(exc)
        exc_details = getattr(exc, "request_details", None)
        if not isinstance(exc_details, dict):
            exc_details = {}
        partial_output = bool(exc_details.get("partial_output", visible_output_started))
        failure_details = apply_outcome_to_details(
            {
                **stream_details,
                **exc_details,
                "stream": True,
                "error_message": exc_details.get("error_message") or error_msg,
            },
            success=False,
            partial_output=partial_output,
        )
        _attach_stream_performance(failure_details, streamed_usage, first_output_at, stream_started_at)
        counters = stats_counters_for_status(failure_details.get("status", "fail"))
        logged_model = str(
            failure_details.get("attempted_model")
            or final_model
            or model
            or "-"
        )
        logged_provider = str(
            failure_details.get("attempted_provider")
            or final_provider_id
            or provider_id
            or ""
        )
        _error_log.error("[%s_stream] %s", endpoint, error_detail_for_log(exc))
        await _invoke_log_request(
            log_request,
            username,
            api_key_value,
            logged_model,
            logged_provider,
            endpoint,
            False,
            total_tokens,
            requested_model,
            details=failure_details,
        )
        await _invoke_record_request_log(
            record_request_log,
            success=False,
            status=failure_details.get("status", "fail"),
            tokens=total_tokens,
            details=failure_details,
            streamed_text_parts=streamed_text_parts,
            streamed_reasoning_parts=streamed_reasoning_parts,
            streamed_tool_calls=streamed_tool_calls,
            streamed_usage=streamed_usage,
            final_model=logged_model,
            final_provider_id=logged_provider,
            visible_output_started=visible_output_started,
            generation_started_at=first_output_at or stream_started_at,
            request_started_at=stream_started_at,
            error_message=failure_details.get("error_message"),
        )
        await _record_stream_stats(
            username,
            api_key_value,
            hard_success=False,
            total_tokens=0,
            degraded=counters.degraded,
            rejected=counters.rejected,
            cancelled=counters.cancelled,
            stateful_fallback_blocked=bool(failure_details.get("stateful_fallback_blocked")),
        )
        if tool_only_turns is not None and conv_key:
            tool_only_turns.reset(conv_key)
        if endpoint == "responses":
            async for line in render_responses_error_sse(model=model, message=error_msg, previous_response_id=previous_response_id, response_id=response_id):
                yield line
        elif endpoint == "messages":
            yield f"event: error\ndata: {json.dumps({'type': 'error', 'error': {'type': 'server_error', 'message': error_msg}})}\n\n"
        else:
            yield f"data: {json.dumps({'error': {'message': error_msg, 'type': 'server_error'}})}\n\n"
            yield "data: [DONE]\n\n"
    finally:
        # 无论正常结束、报错还是客户端断开，都要关闭渲染链与上游流，
        # 避免上游 HTTP 连接只能等 GC 才释放（S5）。
        await aclose_async_iterator(upstream_events)
        await aclose_async_iterator(events)


async def _record_stream_stats(
    username: str,
    api_key_value: str,
    *,
    hard_success: bool,
    total_tokens: int,
    degraded: bool = False,
    rejected: bool = False,
    cancelled: bool = False,
    stateful_fallback_blocked: bool = False,
) -> None:
    def _write() -> None:
        stats_kwargs = {
            "degraded": degraded,
            "rejected": rejected,
            "cancelled": cancelled,
        }
        if stateful_fallback_blocked:
            stats_kwargs["stateful_fallback_blocked"] = True
        increment_global_stats(hard_success, **stats_kwargs)
        if username != "legacy":
            increment_user_usage(username, api_key_value, hard_success, total_tokens)

    try:
        await anyio.to_thread.run_sync(_write)
    except Exception as exc:  # noqa: BLE001 - 统计写入失败不得改变流终态
        _app_log.warning("[stream_log] stats update failed: %s", exc)


async def _invoke_log_request(log_request, *args, **kwargs) -> None:
    """`_log_request`（request_records/global_stats 的 SQLite 写）离开事件循环执行。

    流收尾与 `_invoke_record_request_log` 同口径：终态记账每请求必发生，留在
    循环上会拖慢所有在途流（bug-2026-10-05 M-10）。
    """
    if log_request is None:
        return
    try:
        await anyio.to_thread.run_sync(partial(log_request, *args, **kwargs))
    except Exception as exc:  # noqa: BLE001 - 记账失败不得改变流终态
        _app_log.warning("[stream_log] log_request failed: %s", exc)


async def _invoke_record_request_log(
    recorder: RequestDetailRecorder | None,
    *,
    success: bool,
    status: str,
    tokens: int,
    details: dict[str, Any],
    streamed_text_parts: list[str],
    streamed_reasoning_parts: list[str],
    streamed_tool_calls: list[dict[str, Any]],
    streamed_usage: dict[str, Any],
    final_model: str,
    final_provider_id: str,
    visible_output_started: bool,
    error_message: str | None = None,
    generation_started_at: float | None = None,
    request_started_at: float | None = None,
) -> None:
    if recorder is None:
        return
    try:
        # 请求日志包含完整 payload，是每请求最重的同步写入，必须离开事件循环（P1）。
        await anyio.to_thread.run_sync(partial(
            recorder,
            success=success,
            status=status,
            tokens=tokens,
            details=details,
            streamed_text="".join(streamed_text_parts),
            streamed_reasoning="".join(streamed_reasoning_parts),
            streamed_tool_calls=streamed_tool_calls,
            usage=streamed_usage,
            final_model=final_model,
            final_provider_id=final_provider_id,
            partial_output=visible_output_started,
            error_message=error_message,
            generation_started_at=generation_started_at,
            request_started_at=request_started_at,
        ))
    except Exception as exc:
        _app_log.warning("record_request_log callback failed: %s", exc)


def _attach_stream_performance(
    details: dict[str, Any],
    usage: dict[str, Any],
    first_output_at: float | None,
    stream_started_at: float,
) -> None:
    now = time.monotonic()
    duration_s = max(0.0, now - stream_started_at)
    generation_s = max(0.0, now - (first_output_at or stream_started_at))
    details["duration_ms"] = round(duration_s * 1000)
    details["generation_ms"] = round(generation_s * 1000)
    try:
        completion_tokens = max(0, int(
            (usage or {}).get("completion_tokens")
            or (usage or {}).get("output_tokens")
            or 0
        ))
    except (TypeError, ValueError):
        completion_tokens = 0
    details["completion_tokens"] = completion_tokens
    details["tps"] = round(completion_tokens / generation_s, 2) if generation_s > 0 else None
