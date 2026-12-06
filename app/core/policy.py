import re
import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from app.config import get_default
from app.core.loop_guard import (
    LoopGuardDecision,
    apply_loop_guard_soft_correction,
    apply_native_responses_soft_correction,
    evaluate_loop_guard,
    load_loop_guard_config,
)
from app.database import get_fallback_policies, get_routing_rules, parse_model_id
from app.core.types import InternalMessage, InternalPart, InternalRequest, reasoning_part
from app.core.text import mask_key, strip_billing_header
from app.core.tool_args import coerce_tool_arguments_json, sanitize_args
from app.services.logger import get_logger


_app_log = get_logger("app")


RequestPreprocessFunc = Callable[[InternalRequest, str, str, str], Awaitable[bool]]
ConversationKeyFunc = Callable[[str, list[InternalMessage], str], str]
ReasoningContextFunc = Callable[[str, list[InternalMessage]], tuple[str | None, dict]]


def _merge_compatible_messages(target: InternalMessage, source: InternalMessage) -> None:
    if _message_parts_are_text_only(target.parts) and _message_parts_are_text_only(source.parts):
        if target.parts and source.parts:
            target.parts[-1].text = f"{target.parts[-1].text}\n\n{source.parts[0].text}"
            target.parts.extend(source.parts[1:])
        elif source.parts:
            target.parts.extend(source.parts)
    else:
        target.parts.extend(source.parts)
    _merge_message_metadata(target, source)


def normalize_messages(request: InternalRequest) -> None:
    if not request.messages:
        return

    merged: list[InternalMessage] = []
    for msg in request.messages:
        if msg.role == "system":
            for part in msg.parts:
                if part.kind == "text" and part.text:
                    part.text = strip_billing_header(part.text)

        if merged and merged[-1].role == msg.role and msg.role in ("system", "user"):
            _merge_compatible_messages(merged[-1], msg)
            continue

        merged.append(msg)

    systems = [msg for msg in merged if msg.role == "system"]
    if len(systems) > 1:
        combined = systems[0]
        for extra in systems[1:]:
            _merge_compatible_messages(combined, extra)
        merged = [combined] + [msg for msg in merged if msg.role != "system"]

    request.messages = merged


def _message_parts_are_text_only(parts: list) -> bool:
    return all(part.kind == "text" for part in parts)


def _merge_message_metadata(target: InternalMessage, source: InternalMessage) -> None:
    if not target.name and source.name:
        target.name = source.name
    for key, value in source.raw.items():
        if key not in ("role", "content") and value and not target.raw.get(key):
            target.raw[key] = value
    for key, value in source.extensions.items():
        if value and not target.extensions.get(key):
            target.extensions[key] = value


def _ir_message_has_text(message: InternalMessage) -> bool:
    return any(part.kind == "text" and part.text.strip() for part in message.parts)


def _ir_message_has_tool_calls(message: InternalMessage) -> bool:
    return any(part.kind == "tool_call" for part in message.parts)


def _ir_message_has_reasoning(message: InternalMessage) -> bool:
    return any(part.kind == "reasoning" for part in message.parts)


def _ir_tool_call_ids(message: InternalMessage) -> list[str]:
    return [part.tool_call_id for part in message.parts if part.kind == "tool_call" and part.tool_call_id]


def _ir_tool_result_ids(message: InternalMessage) -> list[str]:
    return [part.tool_call_id for part in message.parts if part.kind == "tool_result" and part.tool_call_id]


def _ir_message_has_payload(message: InternalMessage) -> bool:
    return any(
        part.kind != "reasoning"
        and (part.kind != "text" or bool((part.text or "").strip()))
        for part in message.parts
    )


def request_has_tools(request: InternalRequest) -> bool:
    return bool(request.tools or request.extra.get("tools"))


def strip_tools(request: InternalRequest) -> None:
    request.extra.pop("tools", None)
    request.extra.pop("tool_choice", None)
    request.tools.clear()
    request.tool_choice = None


def fix_tool_args(request: InternalRequest) -> int:
    """Repair malformed tool-call argument JSON in internal messages."""
    fixed = 0
    for message in request.messages:
        for part in message.parts:
            if part.kind != "tool_call":
                continue
            if isinstance(part.raw_arguments, str) and "undefined" in part.raw_arguments:
                repaired = sanitize_args(part.raw_arguments)
                if repaired != part.raw_arguments:
                    part.raw_arguments = repaired
                    try:
                        part.arguments = json.loads(repaired) if repaired else {}
                    except json.JSONDecodeError:
                        part.arguments = None
                    fixed += 1
            if isinstance(part.raw_arguments, str):
                coerced = coerce_tool_arguments_json(part.raw_arguments)
                if coerced != part.raw_arguments:
                    part.raw_arguments = coerced
                    try:
                        part.arguments = json.loads(coerced) if coerced else {}
                    except json.JSONDecodeError:
                        part.arguments = {"input": coerced}
                    fixed += 1
            elif part.raw_arguments is None and not isinstance(part.arguments, dict):
                coerced = coerce_tool_arguments_json(part.arguments)
                part.raw_arguments = coerced
                try:
                    part.arguments = json.loads(coerced) if coerced else {}
                except json.JSONDecodeError:
                    part.arguments = {}
                fixed += 1
    return fixed


def sanitize_tool_history(messages: list[InternalMessage]) -> int:
    """Remove malformed tool-call/result pairs that strict Chat upstreams reject."""
    if not messages:
        return 0

    cleaned: list[InternalMessage] = []
    removed = 0
    index = 0

    while index < len(messages):
        message = messages[index]
        tool_call_parts = (
            [part for part in message.parts if part.kind == "tool_call"]
            if message.role == "assistant"
            else []
        )

        if tool_call_parts:
            # 无名 tool_call 属于协议级畸形：OpenAI Chat 规范里 function.name 必填，
            # Anthropic / Responses 投影同样无法表达。上游流式退化输出（只给 id 不给
            # name）一旦被客户端写进历史，重放给任何严格上游都会 400，且客户端无法靠
            # 重试恢复。先把它移出 call_ids，下方既有的 orphan-result 清理会连带丢弃
            # 对应的 tool_result，不需要新增分支。
            named_parts = [part for part in tool_call_parts if (part.name or "").strip()]
            if len(named_parts) != len(tool_call_parts):
                removed += len(tool_call_parts) - len(named_parts)
                message.parts = [
                    part for part in message.parts
                    if part.kind != "tool_call" or (part.name or "").strip()
                ]
                tool_call_parts = named_parts
            call_ids = [part.tool_call_id for part in tool_call_parts if part.tool_call_id]
            response_messages: list[InternalMessage] = []
            result_ids: list[str] = []
            next_index = index + 1
            while next_index < len(messages):
                candidate = messages[next_index]
                candidate_result_ids = _ir_tool_result_ids(candidate)
                if not candidate_result_ids:
                    break
                response_messages.append(candidate)
                result_ids.extend(candidate_result_ids)
                next_index += 1

            available_ids = set(result_ids)
            accepted_ids = {call_id for call_id in call_ids if call_id in available_ids}
            kept_call_ids: set[str] = set()

            def _keep_tool_call(part: InternalPart) -> bool:
                if part.kind != "tool_call":
                    return True
                call_id = part.tool_call_id
                if call_id not in accepted_ids or call_id in kept_call_ids:
                    return False
                kept_call_ids.add(call_id)
                return True

            message.parts = [part for part in message.parts if _keep_tool_call(part)]
            removed += len(tool_call_parts) - len(kept_call_ids)

            if _ir_message_has_payload(message):
                cleaned.append(message)
            else:
                removed += 1

            if response_messages:
                kept_result_ids: set[str] = set()
                for response_message in response_messages:
                    kept_parts: list[InternalPart] = []
                    for part in response_message.parts:
                        if part.kind != "tool_result":
                            kept_parts.append(part)
                            continue
                        result_id = part.tool_call_id
                        if result_id in accepted_ids and result_id not in kept_result_ids:
                            kept_result_ids.add(result_id)
                            kept_parts.append(part)
                        else:
                            removed += 1
                    response_message.parts = kept_parts
                    if response_message.parts:
                        cleaned.append(response_message)

            index = next_index
            continue

        if message.role == "tool" or any(part.kind == "tool_result" for part in message.parts):
            kept_parts = [part for part in message.parts if part.kind != "tool_result"]
            removed += len(message.parts) - len(kept_parts)
            message.parts = kept_parts
            if message.parts:
                cleaned.append(message)
            index += 1
            continue

        cleaned.append(message)
        index += 1

    if removed:
        messages[:] = cleaned
    return removed


def inject_reasoning_content(
    messages: list[InternalMessage],
    cached_rc: str | None,
    tool_map: dict,
    *,
    allow_empty: bool = False,
) -> int:
    """Restore reasoning_content on active assistant tool-call turns in IR v2."""
    candidate_indexes = []
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if msg.role == "assistant" and _ir_message_has_reasoning(msg):
            break
        if msg.role == "assistant" and not _ir_message_has_tool_calls(msg) and _ir_message_has_text(msg):
            break
        if msg.role == "assistant" and _ir_message_has_tool_calls(msg) and not _ir_message_has_reasoning(msg):
            candidate_indexes.append(idx)

    tool_id_turn_counts: dict[str, int] = {}
    if candidate_indexes and tool_map:
        for msg in messages:
            if msg.role != "assistant":
                continue
            for tid in set(_ir_tool_call_ids(msg)):
                tool_id_turn_counts[tid] = tool_id_turn_counts.get(tid, 0) + 1
    collided_ids = {tid for tid, count in tool_id_turn_counts.items() if count > 1}

    injected = 0
    for idx in reversed(candidate_indexes):
        msg = messages[idx]
        rc = None
        source = ""
        matched_tid = ""
        tids = _ir_tool_call_ids(msg)
        for tid in tids:
            if tid in tool_map and tid not in collided_ids:
                rc = tool_map[tid]
                source = "tool_map"
                matched_tid = tid
                break
        if rc is None:
            for tid in tids:
                if tid in tool_map:
                    rc = tool_map[tid]
                    source = "tool_map"
                    matched_tid = tid
                    break
        if rc is None and cached_rc is not None:
            rc = cached_rc
            source = "conv_fallback"
        elif rc is None and allow_empty:
            rc = ""
            source = "empty_fallback"
        if rc is not None:
            ext = {"injected_source": source}
            if matched_tid:
                ext["injected_tool_call_id"] = matched_tid
            msg.parts.insert(0, reasoning_part(rc, extensions=ext))
            injected += 1
    if injected or candidate_indexes or cached_rc is not None or tool_map:
        _app_log.debug(
            "[policy] reasoning_injection injected=%d candidates=%d cached_len=%d tool_map=%d",
            injected,
            len(candidate_indexes),
            len(cached_rc or ""),
            len(tool_map or {}),
        )
    return injected


def has_missing_reasoning_content_for_tool_calls(messages: list[InternalMessage]) -> bool:
    """Whether thinking-mode replay would need reasoning unavailable in history."""
    return any(
        message.role == "assistant"
        and _ir_message_has_tool_calls(message)
        and not _ir_message_has_reasoning(message)
        for message in messages
    )


@dataclass(slots=True)
class RouteTarget:
    model: str
    provider_id: str = ""


@dataclass(slots=True)
class RoutingDecision:
    requested_model: str
    resolved_model: str
    target: RouteTarget
    matched: bool = False
    rule_id: int | None = None
    rule_name: str = ""
    source: str = "default"
    reason: str = "no routing rule matched"

    @property
    def target_model(self) -> str:
        return self.target.model

    @property
    def target_provider(self) -> str:
        return self.target.provider_id


@dataclass(slots=True)
class FallbackDecision:
    target: RouteTarget
    trigger: str = ""
    matched: bool = False
    policy_id: str = ""
    policy_name: str = ""
    reason: str = "no fallback policy matched"
    chain: list[RouteTarget] = field(default_factory=list)
    # Seconds to wait on current attempt before proactive timeout→fallback.
    attempt_timeout: int = 60


@dataclass(slots=True)
class RequestPolicyResult:
    request: InternalRequest
    conv_key: str
    route_model: str
    route_provider: str
    routing: RoutingDecision
    modified_by_preprocessor: bool
    reasoning_injected: int = 0
    tool_only_limited: bool = False
    output_budget: str = ""
    loop_guard: LoopGuardDecision = field(default_factory=LoopGuardDecision)


def wildcard_match(pattern: str, value: str) -> bool:
    """Simple glob-style wildcard matching: * matches any sequence."""
    regex = re.escape(pattern).replace(r"\*", ".*")
    return bool(re.fullmatch(regex, value, re.IGNORECASE))


def _route_targets(raw_targets) -> list[RouteTarget]:
    targets = []
    for item in raw_targets or []:
        if isinstance(item, str):
            model = item.strip()
            provider_id = ""
        elif isinstance(item, dict):
            model = str(item.get("model") or item.get("target_model") or "").strip()
            provider_id = str(item.get("provider_id") or item.get("target_provider") or "").strip()
        else:
            continue
        if model:
            targets.append(RouteTarget(model=model, provider_id=provider_id))
    return targets


def fallback_trigger_enabled(triggers: dict, trigger: str) -> bool:
    return bool((triggers or {}).get(trigger))


def _target_label(provider_id: str, model: str) -> str:
    mid = parse_model_id(model)
    if provider_id and mid.is_composite and mid.provider_id == provider_id:
        return model
    if provider_id:
        return f"{provider_id}/{model}"
    return model


def apply_fallback_policy(provider_id: str, model: str, trigger: str = "") -> FallbackDecision:
    target = RouteTarget(model=model, provider_id=provider_id)
    policies = sorted(
        get_fallback_policies(),
        key=lambda policy: 1 if (policy.get("match_model", "*") or "*").strip() == "*" else 0,
    )
    for policy in policies:
        if not policy.get("enabled", True):
            continue
        match_provider = policy.get("match_provider", "")
        if match_provider and match_provider != provider_id:
            continue
        match_model = policy.get("match_model", "*") or "*"
        mid = parse_model_id(model)
        if not (
            wildcard_match(match_model, model)
            or (mid.is_composite and wildcard_match(match_model, mid.model_name))
        ):
            continue
        if trigger and not fallback_trigger_enabled(policy.get("triggers", {}), trigger):
            _app_log.info(
                "[fallback] policy_skipped policy_id=%s policy='%s' target=%s provider=%s trigger=%s reason=trigger_disabled",
                policy.get("id"),
                policy.get("name", ""),
                model,
                provider_id or "-",
                trigger,
            )
            continue
        chain = _route_targets(policy.get("chain"))
        if not chain:
            _app_log.debug(
                "[fallback] skipping policy_id=%s policy='%s' because chain is empty",
                policy.get("id", ""),
                policy.get("name", ""),
            )
            continue
        try:
            attempt_timeout = int(policy.get("attempt_timeout") or 60)
        except (TypeError, ValueError):
            attempt_timeout = 60
        attempt_timeout = max(5, min(3600, attempt_timeout))
        decision = FallbackDecision(
            target=target,
            trigger=trigger,
            matched=bool(chain),
            policy_id=policy.get("id", ""),
            policy_name=policy.get("name", ""),
            reason=f"matched fallback policy '{policy.get('name', '') or policy.get('id', '')}' for target '{_target_label(provider_id, model)}'",
            chain=chain,
            attempt_timeout=attempt_timeout,
        )
        _app_log.info(
            "[fallback] matched=%s policy_id=%s policy='%s' target=%s provider=%s trigger=%s chain=%d attempt_timeout=%ds reason=%s",
            decision.matched,
            decision.policy_id,
            decision.policy_name,
            model,
            provider_id or "-",
            trigger or "-",
            len(chain),
            decision.attempt_timeout,
            decision.reason,
        )
        return decision
    _app_log.debug(
        "[fallback] matched=False target=%s provider=%s trigger=%s reason=no policy matched",
        model,
        provider_id or "-",
        trigger or "-",
    )
    return FallbackDecision(target=target, trigger=trigger)


def apply_routing_rules(username: str, api_key_value: str, requested_model: str, resolved_model: str) -> RoutingDecision:
    """Apply user-defined routing rules and return a structured decision."""
    rules = get_routing_rules()
    # 请求模型在本次匹配中不变，只需解析一次（Q8）。
    mid = parse_model_id(requested_model)
    for rule in rules:
        if not rule.get("enabled", True):
            continue
        rule_user = rule.get("username", "")
        if rule_user and rule_user != username:
            continue
        key_pat = rule.get("api_key_pattern", "")
        if key_pat and key_pat not in api_key_value:
            continue
        match_model = rule.get("match_model", "")
        if not match_model:
            continue
        match_scope = str(rule.get("match_scope") or "any").lower()
        if match_scope == "unqualified":
            model_matches = not mid.is_composite and wildcard_match(match_model, requested_model)
        elif match_scope == "qualified":
            model_matches = mid.is_composite and wildcard_match(match_model, requested_model)
        else:
            # Legacy/default behaviour: a simple model alias also matches the
            # model component of a provider-qualified request.
            model_matches = wildcard_match(match_model, requested_model) or (
                mid.is_composite and wildcard_match(match_model, mid.model_name)
            )
        if not model_matches:
            continue
        target = rule.get("target_model", resolved_model)
        provider = rule.get("target_provider", "")
        target_model = target or resolved_model
        target_provider = provider or ""
        decision = RoutingDecision(
            requested_model=requested_model,
            resolved_model=resolved_model,
            target=RouteTarget(model=target_model, provider_id=target_provider),
            matched=True,
            rule_id=rule.get("id"),
            rule_name=rule.get("name", ""),
            source="routing_rule",
            reason=f"matched rule '{rule.get('name', '') or rule.get('id', '')}' for model '{match_model}'",
        )
        _app_log.info(
            "[routing] matched=%s rule_id=%s rule='%s' user=%s key=%s requested=%s resolved=%s target=%s provider=%s reason=%s",
            decision.matched,
            decision.rule_id,
            decision.rule_name,
            username,
            mask_key(api_key_value),
            decision.requested_model,
            decision.resolved_model,
            decision.target_model,
            decision.target_provider or "-",
            decision.reason,
        )
        return decision
    return RoutingDecision(
        requested_model=requested_model,
        resolved_model=resolved_model,
        target=RouteTarget(model=resolved_model, provider_id=""),
    )


def _positive_int(value: Any, fallback: int) -> int:
    """配置值解析：非法值回退到默认，显式 <=0 视为禁用（返回 0）。"""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return fallback
    return parsed if parsed > 0 else 0


def _reasoning_requested_by_client(request: InternalRequest) -> bool:
    """客户端本轮是否显式要求推理/思考（只看协议字段，不看模型名）。"""
    value = request.extra.get("enable_thinking")
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on")
    effort = request.extra.get("reasoning_effort")
    if effort is None:
        return False
    return str(effort).strip().lower() not in ("", "none", "off", "false", "0")


def apply_output_budget_policy(request: InternalRequest, capabilities: dict | None) -> str:
    """客户端未指定输出上限时，按模型能力注入合适的 completion 预算。

    推理类上游把思考内容与最终答案计入同一个 max_tokens 预算（协议事实，不是
    厂商特例）：沿用面向普通对话的 ``defaults.max_tokens`` 时，思考可能吃光额度，
    客户端看到空正文或停在半句的回答。因此对声明 ``supports_reasoning``（或客户端
    本轮要求推理）的模型，用 ``defaults.reasoning_max_tokens`` 抬高注入值。

    条件里不出现 provider/model 名称：是否上调完全来自能力数据与客户端协议字段。
    只上调、不下调：客户端显式传的上限一律尊重，能力数据缺失或偏小也不会压低
    既有请求的预算。返回注入来源（"" 表示未改动），供请求日志取证。
    """
    if request.metadata.get("max_tokens_specified"):
        return ""
    base = _positive_int(get_default("max_tokens", 16384), 16384)
    if base <= 0:
        # 管理员显式把 defaults.max_tokens 设为 0/负数 = 网关不注入输出上限，
        # 推理预算同样不注入，由上游自己的默认值接管。
        return ""
    caps = capabilities if isinstance(capabilities, dict) else {}
    reasoning = bool(caps.get("supports_reasoning")) or _reasoning_requested_by_client(request)
    target = base
    if reasoning:
        target = max(base, _positive_int(get_default("reasoning_max_tokens", 32768), 32768))
    if request.max_tokens >= target:
        return ""
    request.max_tokens = target
    return "reasoning" if reasoning else "default"


async def prepare_request_policy(
    request: InternalRequest,
    *,
    username: str,
    api_key_value: str,
    preprocess_request: RequestPreprocessFunc,
    conversation_cache_key: ConversationKeyFunc,
    reasoning_context: ReasoningContextFunc | None = None,
    tool_only_turns=None,
    tool_only_limit: int | None = None,
    normalize: bool = True,
    preprocess: bool = True,
    apply_ir_transforms: bool = True,
    apply_loop_guard: bool = True,
    log_label: str = "request",
    conv_key_override: str | None = None,
    capabilities_lookup: Callable[[str, str], dict] | None = None,
) -> RequestPolicyResult:
    """Apply request-side policy while keeping endpoint-specific output unchanged."""
    requested_model = request.requested_model
    if normalize:
        pre_norm = len(request.messages)
        normalize_messages(request)
        _app_log.debug(
            "[%s NORM] messages %d -> %d roles=%s",
            log_label,
            pre_norm,
            len(request.messages),
            [m.role for m in request.messages],
        )

    # 同一请求多次进入策略层时（如 /responses 先做最小策略、降级后再做完整
    # 策略），normalize 会改变消息指纹导致 conv_key 分裂：端点级缓存写在
    # key1，注入却查 key2，reasoning 永远命中不了。调用方可显式传入
    # 第一次计算的 conv_key 保证两次一致。
    conv_key = conv_key_override or conversation_cache_key(api_key_value, request.messages, request.previous_response_id)

    modified = False
    if preprocess:
        modified = await preprocess_request(
            request,
            requested_model,
            parse_model_id(requested_model).provider_id,
            requested_model,
        )
    _app_log.info(
        "[%s preprocess.result] requested=%s modified=%s messages=%d",
        log_label,
        requested_model,
        modified,
        len(request.messages),
    )

    routing = apply_routing_rules(
        username, api_key_value, requested_model, request.target_model
    )
    route_model = routing.target_model
    route_provider = routing.target_provider
    if route_model != request.target_model:
        _app_log.debug("[%s] ROUTED model=%s -> %s", log_label, request.target_model, route_model)
        request.target_model = route_model
    if route_provider:
        request.provider_id = route_provider
    # 注意：规则只改 model 不改 provider 时，复合请求（providerA/modelX）的
    # provider_id 会保留为 providerA（"provider 粘滞"）：用户显式指定了
    # provider，规则未声明 target_provider 则视为"同 provider 换模型"。
    # 如需跨 provider 重定向，规则必须显式填写 target_provider。
    _app_log.info(
        "[%s ROUTE] matched=%s source=%s rule_id=%s rule='%s' requested=%s resolved=%s target=%s provider=%s reason=%s",
        log_label,
        routing.matched,
        routing.source,
        routing.rule_id,
        routing.rule_name,
        routing.requested_model,
        routing.resolved_model,
        routing.target_model,
        routing.target_provider or "-",
        routing.reason,
    )
    output_budget = ""
    if capabilities_lookup is not None:
        caps = capabilities_lookup(request.target_model, request.provider_id) or {}
        output_budget = apply_output_budget_policy(request, caps)
        if output_budget:
            _app_log.info(
                "[%s OUTPUT_BUDGET] model=%s provider=%s source=%s max_tokens=%s supports_reasoning=%s",
                log_label,
                request.target_model,
                request.provider_id or "-",
                output_budget,
                request.max_tokens,
                bool(caps.get("supports_reasoning")),
            )

    injected = 0
    tool_map: dict = {}
    if reasoning_context is not None:
        cached_rc, tool_map = reasoning_context(conv_key, request.messages)
        if apply_ir_transforms:
            injected = inject_reasoning_content(request.messages, cached_rc, tool_map)

    if apply_ir_transforms:
        repaired_tool_history = sanitize_tool_history(request.messages)
        if repaired_tool_history:
            _app_log.warning(
                "[%s TOOL_HISTORY] removed=%d malformed_tool_items",
                log_label,
                repaired_tool_history,
            )
        fix_tool_args(request)

    loop_guard = LoopGuardDecision()
    if apply_loop_guard:
        lg_config = load_loop_guard_config()
        if apply_ir_transforms:
            if request.metadata.get("loop_guard_applied_ir"):
                cached_decision = request.metadata.get("loop_guard_decision")
                if isinstance(cached_decision, LoopGuardDecision):
                    loop_guard = cached_decision
            else:
                loop_guard = evaluate_loop_guard(
                    request.messages,
                    config=lg_config,
                    tool_reasoning_map=tool_map,
                )
                if loop_guard.action == "soft":
                    apply_loop_guard_soft_correction(request, loop_guard, config=lg_config)
                    request.metadata["loop_guard_applied_ir"] = True
                if loop_guard.action != "none":
                    request.metadata["loop_guard_decision"] = loop_guard
        else:
            if request.metadata.get("loop_guard_applied_native"):
                cached_decision = request.metadata.get("loop_guard_decision")
                if isinstance(cached_decision, LoopGuardDecision):
                    loop_guard = cached_decision
            else:
                loop_guard = evaluate_loop_guard(
                    request.messages,
                    config=lg_config,
                    tool_reasoning_map=tool_map,
                )
                if loop_guard.action == "soft":
                    apply_native_responses_soft_correction(request, loop_guard)
                    request.metadata["loop_guard_applied_native"] = True
                if loop_guard.action != "none":
                    request.metadata["loop_guard_decision"] = loop_guard

        if loop_guard.action in ("soft", "hard") and not request.metadata.get("loop_guard_logged"):
            request.metadata["loop_guard_logged"] = True
            _app_log.warning(
                "[%s LOOP_GUARD] action=%s rule=%s count=%d threshold=%d window=%d stripped_reasoning=%d tool=%s conv_key=%s model=%s provider=%s",
                log_label,
                loop_guard.action,
                loop_guard.rule,
                loop_guard.count,
                loop_guard.threshold,
                loop_guard.window,
                loop_guard.stripped_reasoning_count,
                loop_guard.tool_name or "-",
                (conv_key or "")[:60],
                request.target_model,
                request.provider_id or "-",
            )

    limited = False
    if apply_ir_transforms and tool_only_turns is not None and tool_only_limit is not None and tool_only_limit > 0:
        # tool_only_limit<=0 是管理员关闭断路器的意图；旧判定 `>= 0` 恒真，
        # 会把所有带 tools 的请求强制剥工具（bug-2026-10-05 M-18②）。
        if request_has_tools(request):
            current_turns = tool_only_turns.get(conv_key, 0)
            if current_turns >= tool_only_limit:
                strip_tools(request)
                limited = True
                _app_log.warning(
                    "[%s TOOL_ONLY_LIMIT] stripped tools conv_key=%s turns=%d limit=%d model=%s provider=%s",
                    log_label,
                    (conv_key or "")[:60],
                    current_turns,
                    tool_only_limit,
                    request.target_model,
                    request.provider_id or "-",
                )

    return RequestPolicyResult(
        request=request,
        conv_key=conv_key,
        route_model=route_model,
        route_provider=route_provider,
        routing=routing,
        modified_by_preprocessor=modified,
        reasoning_injected=injected,
        tool_only_limited=limited,
        output_budget=output_budget,
        loop_guard=loop_guard,
    )
