import uuid

from app.adapters.streaming import iter_stream_async
from app.core.output import InternalOutputEvent, aclose_async_iterator
from app.core.think import extract_and_strip_think
from app.core.tool_args import sanitize_args, StreamingArgsSanitizer
from app.services.lite_llm import create_chat_completion_stream
from app.services.logger import get_logger


_app_log = get_logger("app")
_tool_log = get_logger("tool_calls")

_THINK_BUFFER_LIMIT = 64 * 1024
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def _looks_like_think_prefix(value: str) -> bool:
    """Whether the buffered text can still be the opening ``<think>`` tag."""
    stripped = value.lstrip()
    return _THINK_OPEN.startswith(stripped) or stripped.startswith(_THINK_OPEN)


def _has_complete_think_open(value: str) -> bool:
    return value.lstrip().startswith(_THINK_OPEN)


def _strip_think_prefix(value: str) -> str:
    stripped = value.lstrip()
    if stripped.startswith(_THINK_OPEN):
        return stripped[len(_THINK_OPEN):]
    if stripped.startswith("<think"):
        return stripped[len("<think"):]
    return stripped


def _tool_call_to_dict(tool_call) -> dict:
    if hasattr(tool_call, "model_dump"):
        data = tool_call.model_dump(exclude_none=True)
    elif isinstance(tool_call, dict):
        data = dict(tool_call)
    else:
        fn = getattr(tool_call, "function", None)
        data = {
            "index": getattr(tool_call, "index", None),
            "id": getattr(tool_call, "id", None),
            "type": getattr(tool_call, "type", "function"),
            "function": {
                "name": getattr(fn, "name", None) if fn else None,
                "arguments": getattr(fn, "arguments", "") if fn else "",
            },
        }
    if data.get("id") is not None and not isinstance(data["id"], str):
        data["id"] = str(data["id"])
    return data


def _infer_tool_index(tc_dict: dict, tool_states: dict[int, dict]) -> int:
    """部分 OpenAI 兼容上游的流式 tool_calls 不带 index。

    可达性：``_tool_call_to_dict`` 对 Pydantic 对象总是产出 ``index``（默认 0），
    因此本函数仅在“上游直接发送缺 index 的裸 dict”时被调用；若全部默认 0，
    多个并行工具调用会被合并串参。

    推断规则：已知 id 匹配现有状态则沿用；新 id 分配下一个紧凑下标；
    无 id 则延续最后一个（增量上下文）。
    """
    tc_id = str(tc_dict.get("id") or "")
    if tc_id:
        for idx, state in tool_states.items():
            if state.get("id") == tc_id:
                return idx
        # 用 len() 而非 max()+1：下标只作为内部键与 SSE index，紧凑分配可
        # 避免上游乱序 id 造成的空洞让客户端看到不连续的 tool_calls index。
        # 与显式 index 混用时 len() 可能撞上已占用的键（如 {0,2} 时 len=2），
        # 逐个跳过已占用槽位，保证不会把新调用合并进无关状态。
        candidate = len(tool_states)
        while candidate in tool_states:
            candidate += 1
        return candidate
    return max(tool_states) if tool_states else 0


async def iter_openai_chat_output_events(
    *,
    model,
    messages,
    provider_id,
    temperature,
    max_tokens,
    extra=None,
    strip_thinking=True,
):
    """Adapt liteLLM/OpenAI-compatible chat chunks into internal output events."""
    extra = dict(extra or {})
    stream_func = lambda: create_chat_completion_stream(
        model=model,
        messages=messages,
        provider_id=provider_id,
        temperature=temperature,
        max_tokens=max_tokens,
        **extra,
    )

    _app_log.debug(
        "[openai_stream_adapter] START provider=%s model=%s messages=%d tools=%d max_tokens=%s strip_thinking=%s",
        provider_id or "",
        model,
        len(messages),
        len(extra.get("tools") or []),
        max_tokens,
        strip_thinking,
    )

    yield InternalOutputEvent(kind="message_start", role="assistant")

    think_state = {
        "stripped": not strip_thinking,
        "buf": "",
        "overflowed": False,
    }
    tool_states: dict[int, dict] = {}
    tool_index_aliases: dict[int, int] = {}
    finish_reason = None
    saw_output = False
    saw_finish = False
    saw_answer_output = False
    saw_reasoning_output = False
    tolerated_tail_error = False

    inner_chunks = iter_stream_async(stream_func)
    try:
        async for chunk in inner_chunks:
            async for event in _events_from_openai_chunk(
                chunk,
                model=model,
                tool_states=tool_states,
                tool_index_aliases=tool_index_aliases,
                think_state=think_state,
            ):
                if event.kind in ("text_delta", "reasoning_delta", "tool_call_start", "tool_call_arguments_delta", "usage"):
                    saw_output = True
                if event.kind == "reasoning_delta":
                    saw_reasoning_output = True
                if event.kind in ("text_delta", "tool_call_start", "tool_call_arguments_delta"):
                    saw_answer_output = True
                if event.kind == "message_delta" and event.finish_reason:
                    finish_reason = event.finish_reason
                    saw_finish = True
                    continue
                if event.kind == "message_done":
                    finish_reason = event.finish_reason or finish_reason
                    saw_finish = saw_finish or bool(event.finish_reason)
                    continue
                yield event
    except Exception as exc:
        if saw_output and _is_litellm_tail_chunk_builder_error(exc):
            tolerated_tail_error = True
            _app_log.warning(
                "[openai_stream_adapter] tolerated liteLLM tail chunk-builder error provider=%s model=%s error=%s",
                provider_id or "",
                model,
                str(exc)[:240],
            )
        else:
            raise
    finally:
        await aclose_async_iterator(inner_chunks)

    if think_state["buf"]:
        # 未闭合的、但已明确以 <think> 开始的块仍属于 reasoning，不能泄漏到
        # 客户端正文。其余缓冲内容才按普通正文处理。
        buffered = think_state["buf"]
        if think_state.get("overflowed") or _has_complete_think_open(buffered):
            reasoning = _strip_think_prefix(buffered) if not think_state.get("overflowed") else buffered
            if reasoning:
                yield InternalOutputEvent(kind="reasoning_delta", reasoning=reasoning)
        else:
            yield InternalOutputEvent(kind="text_delta", text=buffered)
            saw_answer_output = True

    for idx, state in sorted(tool_states.items()):
        sanitizer = state.get("sanitizer")
        if sanitizer is not None:
            tail = sanitizer.flush()
            if tail:
                state["arguments"] += tail
                yield InternalOutputEvent(
                    kind="tool_call_arguments_delta",
                    tool_index=idx,
                    tool_call_id=state["id"],
                    call_id=state["call_id"],
                    name=state["name"],
                    arguments_delta=tail,
                    arguments=state["arguments"],
                )
        _tool_log.debug(
            "[openai_stream_adapter] tool_done index=%d id=%s name=%s args_chars=%d",
            idx,
            state["id"],
            state["name"],
            len(state["arguments"]),
        )
        if not (state["name"] or "").strip():
            # 上游只发了 id 没发 name。tool_call_start 已经发出，无法撤回，只能继续
            # 转发并在这里留下 ERROR 级痕迹：否则客户端存下无名调用、下一轮被严格上游
            # 整体拒绝（core.policy.sanitize_tool_history 负责在重放时清掉它）。
            _app_log.error(
                "[openai_stream_adapter] unnamed_tool_call provider=%s model=%s index=%d id=%s args_chars=%d",
                provider_id or "",
                model,
                idx,
                state["id"],
                len(state["arguments"]),
            )
        yield InternalOutputEvent(
            kind="tool_call_done",
            tool_index=idx,
            tool_call_id=state["id"],
            call_id=state["call_id"],
            name=state["name"],
            arguments=state["arguments"],
        )
    if not saw_finish and not saw_answer_output and not tool_states:
        # 静默截断守卫：上游从未发送 finish_reason，也没有产出任何可见回答
        # （正文/工具调用）。此前这里会合成 message_done(stop) 并记 ok，
        # 下游 harness（pi/Codex）把被服务端 watchdog 掉断的流当成正常
        # 空回合结束 → 任务未完成但 agent 停止（SuperGrok 2026-09-16 事故）。
        # 改为报错：客户端能看到 error 并可重试，而不是静默停住。
        _app_log.warning(
            "[openai_stream_adapter] silent truncation provider=%s model=%s stream closed without finish_reason or answer output (tolerated_tail_error=%s)",
            provider_id or "",
            model,
            tolerated_tail_error,
        )
        raise _silent_truncation_error(
            model=model,
            provider_id=provider_id or "",
            # 走到这里已经没有回答；仅完全空流允许 fallback 层做同目标退化重试。
            empty_stream=not saw_answer_output and not saw_reasoning_output,
            reasoning_only=bool(saw_reasoning_output and not saw_answer_output),
        )

    default_finish = "tool_calls" if tool_states else "stop"
    _app_log.debug(
        "[openai_stream_adapter] DONE provider=%s model=%s finish_reason=%s tool_calls=%d tolerated_tail_error=%s",
        provider_id or "",
        model,
        finish_reason or default_finish,
        len(tool_states),
        tolerated_tail_error,
    )
    yield InternalOutputEvent(kind="message_done", finish_reason=finish_reason or default_finish)


async def _events_from_openai_chunk(
    chunk,
    *,
    model,
    tool_states: dict[int, dict],
    think_state: dict,
    tool_index_aliases: dict[int, int] | None = None,
):
    finish_reason = None
    choice = chunk.choices[0] if getattr(chunk, "choices", None) else None
    if choice:
        finish_reason = getattr(choice, "finish_reason", None) or None
        delta = getattr(choice, "delta", None)
        if delta:
            role = getattr(delta, "role", None)
            if role:
                yield InternalOutputEvent(kind="message_start", role=role, raw=chunk)

            content = getattr(delta, "content", None)
            if content:
                _app_log.debug("[openai_stream_adapter] text_chunk chars=%d", len(content))
                if not think_state["stripped"]:
                    think_state["buf"] += content
                    if think_state.get("overflowed"):
                        candidate = think_state["buf"]
                        close = candidate.find(_THINK_CLOSE)
                        if close >= 0:
                            if candidate[:close]:
                                yield InternalOutputEvent(kind="reasoning_delta", reasoning=candidate[:close], raw=chunk)
                            visible = candidate[close + len(_THINK_CLOSE):]
                            think_state["buf"] = ""
                            think_state["overflowed"] = False
                            think_state["stripped"] = True
                            if visible:
                                yield InternalOutputEvent(kind="text_delta", text=visible, raw=chunk)
                        else:
                            # 保留闭合标签可能跨 chunk 的尾部，其余已确认是
                            # reasoning，可以及时发出，避免无界缓冲。
                            keep = len(_THINK_CLOSE) - 1
                            if len(candidate) > keep:
                                yield InternalOutputEvent(kind="reasoning_delta", reasoning=candidate[:-keep], raw=chunk)
                                think_state["buf"] = candidate[-keep:]
                    elif _THINK_CLOSE in think_state["buf"]:
                        visible, thinking = extract_and_strip_think(think_state["buf"])
                        if thinking:
                            _app_log.debug("[openai_stream_adapter] think_extracted chars=%d", len(thinking))
                            yield InternalOutputEvent(kind="reasoning_delta", reasoning=thinking, raw=chunk)
                        think_state["stripped"] = True
                        think_state["buf"] = ""
                        if visible:
                            yield InternalOutputEvent(kind="text_delta", text=visible, raw=chunk)
                    elif _looks_like_think_prefix(think_state["buf"]):
                        if len(think_state["buf"]) >= _THINK_BUFFER_LIMIT:
                            candidate = think_state["buf"]
                            keep = len(_THINK_CLOSE) - 1
                            if len(candidate) > keep:
                                reasoning = _strip_think_prefix(candidate[:-keep])
                                if reasoning:
                                    yield InternalOutputEvent(kind="reasoning_delta", reasoning=reasoning, raw=chunk)
                                think_state["buf"] = candidate[-keep:]
                            think_state["overflowed"] = True
                    else:
                        think_state["stripped"] = True
                        visible = think_state["buf"]
                        think_state["buf"] = ""
                        yield InternalOutputEvent(kind="text_delta", text=visible, raw=chunk)
                else:
                    yield InternalOutputEvent(kind="text_delta", text=content, raw=chunk)

            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                _app_log.debug("[openai_stream_adapter] reasoning_delta chars=%d", len(reasoning))
                yield InternalOutputEvent(kind="reasoning_delta", reasoning=reasoning, raw=chunk)

            tool_calls = getattr(delta, "tool_calls", None)
            if tool_calls:
                _tool_log.debug("[openai_stream_adapter] raw tool_calls count=%d model=%s", len(tool_calls), model)
                for tc in tool_calls:
                    tc_dict = _tool_call_to_dict(tc)
                    fn = tc_dict.get("function") or {}
                    tc_id = tc_dict.get("id") or ""
                    name = fn.get("name") or ""
                    args_delta = fn.get("arguments") or ""
                    raw_index = tc_dict.get("index")
                    raw_explicit_idx: int | None = None
                    try:
                        idx = int(raw_index)
                    except (TypeError, ValueError):
                        # 上游把 index 发成 "abc"/None/dict 时不得让整流 ValueError
                        # （bug-2026-10-05 L-8）；按"缺 index"路径推断。
                        idx = _infer_tool_index(tc_dict, tool_states)
                    else:
                        if idx < 0:
                            _tool_log.debug("[openai_stream_adapter] FILTERED spurious: id=%s idx=%s", tc_dict.get("id"), idx)
                            continue
                        raw_explicit_idx = idx
                        if tc_id:
                            matched_idx = next(
                                (
                                    existing_idx
                                    for existing_idx, existing_state in tool_states.items()
                                    if existing_state.get("has_real_id") and existing_state.get("id") == tc_id
                                ),
                                None,
                            )
                            if matched_idx is not None:
                                idx = matched_idx
                            elif (
                                idx in tool_states
                                and tool_states[idx].get("has_real_id")
                                and tool_states[idx].get("id") != tc_id
                            ):
                                # Some compatible providers emit index=0 for every parallel tool call.
                                idx = _infer_tool_index(tc_dict, tool_states)
                        elif tool_index_aliases is not None and idx in tool_index_aliases:
                            idx = tool_index_aliases[idx]
                    if idx < 0:
                        _tool_log.debug("[openai_stream_adapter] FILTERED spurious: id=%s idx=%s", tc_dict.get("id"), idx)
                        continue
                    if raw_explicit_idx is not None and tool_index_aliases is not None:
                        tool_index_aliases[raw_explicit_idx] = idx
                    if idx not in tool_states:
                        # 合成 id 必须全局唯一：旧实现用秒级时间戳+下标，两个并发用户
                        # 同一秒可碰撞，叠加 reasoning_tool_global_cache 的裸 id 索引会
                        # 造成跨用户推理内容注入（bug-2026-10-05 H-1）。
                        synth = uuid.uuid4().hex[:20]
                        call_id = tc_id if str(tc_id).startswith("call_") else (f"call_{tc_id}" if tc_id else f"call_{synth}")
                        tool_states[idx] = {
                            "id": tc_id or f"fc_{synth}",
                            "call_id": call_id,
                            "has_real_id": bool(tc_id),
                            "name": name,
                            "arguments": "",
                            "sanitizer": StreamingArgsSanitizer(),
                        }
                        _tool_log.debug(
                            "[openai_stream_adapter] tool_start index=%d id=%s name=%s",
                            idx,
                            tool_states[idx]["id"],
                            name,
                        )
                        yield InternalOutputEvent(
                            kind="tool_call_start",
                            tool_index=idx,
                            tool_call_id=tool_states[idx]["id"],
                            call_id=tool_states[idx]["call_id"],
                            name=name,
                            raw=tc_dict,
                        )
                    state = tool_states[idx]
                    if tc_id:
                        state["id"] = tc_id
                        state["has_real_id"] = True
                        state["call_id"] = tc_id if str(tc_id).startswith("call_") else f"call_{tc_id}"
                    if name:
                        state["name"] = name
                    if args_delta:
                        # 流式路径按分片增量修复（跨分片保持字符串状态），不再对
                        # 单个分片跑无状态扫描，也不再对累积串二次扫描：旧做法会
                        # 误改字符串值内的合法内容，且 delta 流与最终参数不一致
                        # （bug-2026-10-05 M-1）。
                        sanitizer = state.get("sanitizer")
                        if sanitizer is not None:
                            args_delta = sanitizer.feed(args_delta)
                        else:
                            args_delta = sanitize_args(args_delta)
                        state["arguments"] += args_delta
                        _tool_log.debug(
                            "[openai_stream_adapter] tool_args_delta index=%d id=%s chars=%d total_chars=%d",
                            idx,
                            state["id"],
                            len(args_delta),
                            len(state["arguments"]),
                        )
                        yield InternalOutputEvent(
                            kind="tool_call_arguments_delta",
                            tool_index=idx,
                            tool_call_id=state["id"],
                            call_id=state["call_id"],
                            name=state["name"],
                            arguments_delta=args_delta,
                            arguments=state["arguments"],
                            raw=tc_dict,
                        )

    usage_obj = getattr(chunk, "usage", None)
    if usage_obj:
        prompt_tokens = getattr(usage_obj, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage_obj, "completion_tokens", 0) or 0
        total_tokens = getattr(usage_obj, "total_tokens", 0) or 0
        cache_hit = getattr(usage_obj, "prompt_cache_hit_tokens", 0) or 0
        if not cache_hit:
            prompt_details = getattr(usage_obj, "prompt_tokens_details", None)
            if isinstance(prompt_details, dict):
                cache_hit = int(prompt_details.get("cached_tokens", 0) or 0)
            elif prompt_details is not None:
                cache_hit = int(getattr(prompt_details, "cached_tokens", 0) or 0)
        cache_miss = getattr(usage_obj, "prompt_cache_miss_tokens", 0) or 0
        completion_details = getattr(usage_obj, "completion_tokens_details", None)
        if isinstance(completion_details, dict):
            reasoning_tokens = int(completion_details.get("reasoning_tokens", 0) or 0)
        elif completion_details is not None:
            reasoning_tokens = int(getattr(completion_details, "reasoning_tokens", 0) or 0)
        else:
            reasoning_tokens = 0
        _app_log.debug(
            "[openai_stream_adapter] usage prompt=%d completion=%d total=%d cache_hit=%d cache_miss=%d",
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cache_hit,
            cache_miss,
        )
        usage_payload = {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "prompt_cache_hit_tokens": cache_hit,
            "prompt_cache_miss_tokens": cache_miss,
        }
        if reasoning_tokens:
            usage_payload["reasoning_tokens"] = reasoning_tokens
        yield InternalOutputEvent(
            kind="usage",
            usage=usage_payload,
            raw=chunk,
        )

    if finish_reason:
        yield InternalOutputEvent(kind="message_delta", finish_reason=finish_reason)


def _is_litellm_tail_chunk_builder_error(exc: Exception) -> bool:
    msg = str(exc)
    return "Error building chunks for logging/streaming usage calculation" in msg


def _silent_truncation_error(*, model: str, provider_id: str, empty_stream: bool, reasoning_only: bool = False) -> RuntimeError:
    """Confirmed upstream failure: stream closed with no finish and no answer."""
    exc = RuntimeError("upstream stream ended without a finish reason before sending any answer output")
    exc.confirmed_upstream = True
    exc.attempted_model = model
    exc.attempted_provider = provider_id or ""
    # 空流才允许 fallback 层做同目标退化重试；reasoning-only 不算 empty。
    exc.empty_stream_response = bool(empty_stream)
    exc.reasoning_only_stream = bool(reasoning_only)
    return exc
