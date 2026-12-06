"""Tests for the stateless cross-turn loop guard (Rules 1-3, soft/hard, endpoints, schema)."""

import json
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from app.adapters.responses import native_responses_body
from app.config import default_config, load_config
from app.core import loop_guard as loop_guard_mod
from app.core.loop_guard import (
    LARGE_PAYLOAD_THRESHOLD,
    RULE_CONSECUTIVE_TOOL_REPEAT,
    RULE_OSCILLATING_TOOL_LOOP,
    RULE_REPEATED_REASONING,
    STRIPPED_REASONING_PLACEHOLDER,
    LoopGuardConfig,
    apply_loop_guard_soft_correction,
    build_loop_guard_hard_break_output,
    evaluate_loop_guard,
    load_loop_guard_config,
    tool_choice_requires_tool,
)
from app.core.outcome import routing_details_from_policy
from app.core.output import InternalOutputEvent, InternalOutputMessage
from app.core import policy as policy_mod
from app.core.policy import (
    RouteTarget,
    has_missing_reasoning_content_for_tool_calls,
    inject_reasoning_content,
    prepare_request_policy,
)
from app.core.settings_schema import SettingsValidationError, schema, validate, validate_values
from app.core.state import (
    conversation_cache_key,
    reasoning_context,
    remember_reasoning_content,
    tool_only_turns,
)
from app.services.responses_capability import (
    RESPONSES_CAPABILITY_PROBE_MARKER,
    responses_capability_expiry,
)
from app.core.types import (
    InternalMessage,
    InternalRequest,
    InternalTool,
    image_part,
    reasoning_part,
    text_part,
    tool_call_part,
    tool_result_part,
    unknown_part,
)
from app.database import (
    add_provider,
    add_user,
    add_user_api_key,
    get_global_stats,
    init_db,
    list_request_logs,
    set_model_responses_capability,
)
from app.protocols.ingress import anthropic_messages_to_internal, chat_completions_to_internal, responses_to_internal
from app.protocols.ir import ir_to_anthropic_messages, ir_to_openai_messages
from app.router import proxy
from main import app


@pytest.fixture(autouse=True)
def temp_db(tmp_path):
    import app.database as db_mod

    db_path = str(tmp_path / "test.db")
    config = load_config(str(tmp_path / "config.json"), force_reload=True)
    config.config = {
        "host": "0.0.0.0",
        "port": 8000,
        "database": db_path,
        "logging": {"enabled": False, "level": "INFO", "log_dir": "logs", "retention_days": 30, "console": False},
        "defaults": {"tool_only_limit": 0, "loop_guard_enabled": True},
    }
    config.save()
    db_mod._initialized = False
    init_db(db_path)
    yield
    db_mod._initialized = False


def _tool_turn(
    call_id: str,
    name: str,
    args: dict,
    result_text: str,
    *,
    reasoning: str = "",
    reasoning_ext: dict | None = None,
    anthropic_style: bool = False,
    is_error: bool = False,
) -> list[InternalMessage]:
    parts = []
    if reasoning:
        parts.append(reasoning_part(reasoning, extensions=reasoning_ext or {}))
    parts.append(
        tool_call_part(
            call_id,
            name,
            args,
            raw_arguments=json.dumps(args, ensure_ascii=False),
        )
    )
    res_ext = {"is_error": True} if is_error else {}
    return [
        InternalMessage(role="assistant", parts=parts),
        InternalMessage(
            role="user" if anthropic_style else "tool",
            parts=[tool_result_part(call_id, [text_part(result_text)], extensions=res_ext)],
        ),
    ]


def _make_request(messages: list[InternalMessage], *, tools: list[InternalTool] | None = None) -> InternalRequest:
    return InternalRequest(
        endpoint="chat_completions",
        requested_model="gpt-test",
        target_model="gpt-test",
        messages=messages,
        tools=tools
        if tools is not None
        else [InternalTool(name="bash", description="run", parameters={"type": "object", "properties": {"command": {"type": "string"}}})],
        tool_choice="auto",
    )


def test_normal_30_turn_distinct_tool_chain_does_not_trigger():
    msgs = [InternalMessage(role="user", parts=[text_part("Inspect 30 files")])]
    for i in range(30):
        msgs.extend(_tool_turn(f"c{i}", "bash", {"command": f"sed -n '1,20p' file_{i}.py"}, f"content {i}"))
    decision = evaluate_loop_guard(msgs)
    assert decision.action == "none"


def test_polling_command_with_changing_results_does_not_trigger():
    msgs = [InternalMessage(role="user", parts=[text_part("Wait for process")])]
    for i in range(10):
        msgs.extend(_tool_turn(f"c{i}", "bash", {"command": "ps aux | grep worker"}, f"tick={i} mem={100 + i}MB"))
    decision = evaluate_loop_guard(msgs)
    assert decision.action == "none"


def test_new_genuine_user_message_resets_scan_boundary():
    msgs = [InternalMessage(role="user", parts=[text_part("First task")])]
    for i in range(6):
        msgs.extend(_tool_turn(f"c{i}", "bash", {"command": "cat stuck.txt"}, "same output"))
    assert evaluate_loop_guard(msgs).action == "hard"

    # Once the user steps in with a fresh prompt, prior loop turns before it are ignored.
    msgs.append(InternalMessage(role="user", parts=[text_part("Stop reading stuck.txt and check other.py")]))
    msgs.extend(_tool_turn("c_new", "bash", {"command": "cat other.py"}, "def ok(): pass"))
    assert evaluate_loop_guard(msgs).action == "none"


def test_trailing_window_exemption_after_model_breaks_loop():
    msgs = [InternalMessage(role="user", parts=[text_part("Fix bug")])]
    for i in range(5):
        msgs.extend(_tool_turn(f"a{i}", "bash", {"command": "sed -n '1,20p' a.py"}, "same"))
    # Model switches to a genuinely different action on the latest turn.
    msgs.extend(_tool_turn("edit1", "edit", {"path": "a.py", "text": "fixed"}, "ok"))
    assert evaluate_loop_guard(msgs).action == "none"


def test_rule1_consecutive_repeat_soft_then_hard_and_key_order_normalization():
    msgs = [InternalMessage(role="user", parts=[text_part("Check file")])]
    for i in range(3):
        args = {"a": 1, "b": 2} if i % 2 == 0 else {"b": 2, "a": 1}
        msgs.extend(_tool_turn(f"c{i}", "read", args, "exact same body\r\n"))
    assert evaluate_loop_guard(msgs).action == "none"

    msgs.extend(_tool_turn("c3", "read", {"a": 1, "b": 2}, "exact same body"))
    soft = evaluate_loop_guard(msgs)
    assert soft.action == "soft"
    assert soft.rule == RULE_CONSECUTIVE_TOOL_REPEAT
    assert soft.count == 4
    assert soft.tool_name == "read"

    for i in (4, 5):
        msgs.extend(_tool_turn(f"c{i}", "read", {"a": 1, "b": 2}, "exact same body"))
    hard = evaluate_loop_guard(msgs)
    assert hard.action == "hard"
    assert hard.rule == RULE_CONSECUTIVE_TOOL_REPEAT
    assert hard.count == 6


def test_rule2_oscillating_tool_loop_ab_ab_and_anthropic_user_tool_result():
    msgs = [InternalMessage(role="user", parts=[text_part("Compare files")])]
    seq = ["A", "B", "A", "B", "A", "B", "A"]
    for i, tag in enumerate(seq):
        cmd = "grep -c '' a.txt" if tag == "A" else "sed -n '1,30p' b.txt"
        out = "120" if tag == "A" else "section content"
        msgs.extend(_tool_turn(f"c{i}", "bash", {"command": cmd}, out, anthropic_style=True))

    soft = evaluate_loop_guard(msgs)
    assert soft.action == "soft"
    assert soft.rule == RULE_OSCILLATING_TOOL_LOOP
    assert soft.count == 4
    assert soft.window == 8

    # Continue oscillating 4 more turns -> A appears 6x across extended window -> hard
    for j, tag in enumerate(["B", "A", "B", "A"], start=7):
        cmd = "grep -c '' a.txt" if tag == "A" else "sed -n '1,30p' b.txt"
        out = "120" if tag == "A" else "section content"
        msgs.extend(_tool_turn(f"c{j}", "bash", {"command": cmd}, out, anthropic_style=True))

    hard = evaluate_loop_guard(msgs)
    assert hard.action == "hard"
    assert hard.rule == RULE_OSCILLATING_TOOL_LOOP
    assert hard.count == 6


def test_rule3_repeated_reasoning_tweaked_commands_and_fallback_exemption():
    repeated_think = "Now update usage-src.txt content per final defaults.\n  Then run grep."
    msgs = [InternalMessage(role="user", parts=[text_part("Update docs")])]
    for i, cmd in enumerate(["head -30 a.txt", "head -40 a.txt", "head -50 a.txt"]):
        # Slight whitespace difference normalizes identically for Rule 3
        think = repeated_think if i != 1 else "Now update usage-src.txt content per final defaults.   Then run grep."
        msgs.extend(_tool_turn(f"c{i}", "bash", {"command": cmd}, f"lines {i}", reasoning=think))

    soft = evaluate_loop_guard(msgs)
    assert soft.action == "soft"
    assert soft.rule == RULE_REPEATED_REASONING
    assert soft.count == 3

    for i, cmd in enumerate(["head -60 a.txt", "head -70 a.txt"], start=3):
        msgs.extend(_tool_turn(f"c{i}", "bash", {"command": cmd}, f"lines {i}", reasoning=repeated_think))

    hard = evaluate_loop_guard(msgs)
    assert hard.action == "hard"
    assert hard.rule == RULE_REPEATED_REASONING
    assert hard.count == 5

    # Gateway conversation-level fallback injection must NEVER trip Rule 3.
    conv_msgs = [InternalMessage(role="user", parts=[text_part("Normal task")])]
    for i in range(4):
        conv_msgs.extend(_tool_turn(f"f{i}", "bash", {"command": f"ls dir_{i}"}, f"out_{i}"))
    inject_reasoning_content(conv_msgs, "shared fallback reasoning", {})
    assert evaluate_loop_guard(conv_msgs).action == "none"

    # Exact per-tool_call_id cached reasoning DOES feed Rule 3 when client omits reasoning.
    tool_map = {f"t{i}": "identical cached turn thinking repeated verbatim across turns" for i in range(3)}
    cached_msgs = [InternalMessage(role="user", parts=[text_part("Loop without client reasoning")])]
    for i in range(3):
        cached_msgs.extend(_tool_turn(f"t{i}", "bash", {"command": f"head -{10 * (i + 1)} a.txt"}, f"diff_{i}"))
    hit = evaluate_loop_guard(cached_msgs, tool_reasoning_map=tool_map)
    assert hit.action == "soft"
    assert hit.rule == RULE_REPEATED_REASONING


def test_disabled_loop_guard_returns_none():
    msgs = [InternalMessage(role="user", parts=[text_part("Check")])]
    for i in range(10):
        msgs.extend(_tool_turn(f"c{i}", "bash", {"command": "cat same"}, "same", reasoning="same think"))
    cfg = LoopGuardConfig(enabled=False)
    assert evaluate_loop_guard(msgs, config=cfg).action == "none"


def test_soft_correction_preserves_tools_prefix_cache_and_signatures():
    # OpenAI / DeepSeek shape with Rule 3 unsigned duplicate reasoning
    repeated_think = "Repeated unsigned reasoning block that exceeds thirty two characters easily."
    msgs = [
        InternalMessage(role="system", parts=[text_part("System prompt prefix.")]),
        InternalMessage(role="user", parts=[text_part("Run check")]),
    ]
    for i in range(3):
        msgs.extend(_tool_turn(f"c{i}", "bash", {"command": f"head -{20 + i * 10} a.txt"}, f"slice {i}", reasoning=repeated_think))
    req = _make_request(msgs)
    before_oai = ir_to_openai_messages(req.messages)

    decision = evaluate_loop_guard(req.messages)
    assert decision.action == "soft"
    assert decision.rule == RULE_REPEATED_REASONING
    assert decision.reasoning_hash
    stripped = apply_loop_guard_soft_correction(req, decision, config=LoopGuardConfig(strip_duplicate_reasoning=True))
    assert stripped == 3
    assert decision.stripped_reasoning_count == 3
    assert len(req.tools) == 1
    assert req.tool_choice == "auto"
    assert has_missing_reasoning_content_for_tool_calls(req.messages) is False

    after_oai = ir_to_openai_messages(req.messages)
    # Leading system + user prefix messages remain untouched.
    assert after_oai[0] == before_oai[0]
    assert after_oai[1] == before_oai[1]
    assert after_oai[-1]["role"] == "user"
    assert "Gateway Loop Guard" in after_oai[-1]["content"]
    # Duplicate unsigned reasoning replaced with protocol-safe placeholder on tool-call turns.
    assistant_msgs = [m for m in after_oai if m["role"] == "assistant"]
    assert all(m.get("reasoning_content") == STRIPPED_REASONING_PLACEHOLDER for m in assistant_msgs)

    # Anthropic signed thinking MUST NOT be stripped even on Rule 3, and nudge merges into trailing user message.
    anth_msgs = [InternalMessage(role="user", parts=[text_part("Check anthropic")])]
    for i in range(3):
        anth_msgs.append(
            InternalMessage(
                role="assistant",
                parts=[
                    reasoning_part(repeated_think, extensions={"signature": f"sig_{i}"}),
                    tool_call_part(f"tu_{i}", "bash", {"command": f"head -{20 + i * 10} a.txt"}, raw_arguments=json.dumps({"command": f"head -{20 + i * 10} a.txt"})),
                ],
            )
        )
        anth_msgs.append(
            InternalMessage(
                role="tool",
                parts=[tool_result_part(f"tu_{i}", [text_part(f"slice {i}")])],
            )
        )
    anth_req = InternalRequest(endpoint="messages", requested_model="claude-test", target_model="claude-test", messages=anth_msgs, tools=[InternalTool(name="bash")])
    anth_dec = evaluate_loop_guard(anth_req.messages)
    assert anth_dec.action == "soft"
    assert anth_dec.rule == RULE_REPEATED_REASONING
    assert apply_loop_guard_soft_correction(anth_req, anth_dec, config=LoopGuardConfig(strip_duplicate_reasoning=True)) == 0
    projected_anth, _ = ir_to_anthropic_messages(anth_req.messages)
    assert projected_anth[-1]["role"] == "user"
    assert [b["type"] for b in projected_anth[-1]["content"]] == ["tool_result", "text"]
    assert "Gateway Loop Guard" in projected_anth[-1]["content"][1]["text"]


@pytest.mark.asyncio
async def test_prepare_request_policy_soft_correction_never_strips_tools_and_logs(monkeypatch):
    payload = {
        "model": "gpt-test",
        "messages": [{"role": "user", "content": "Loop"}],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}}}],
        "tool_choice": "auto",
    }
    for i in range(4):
        payload["messages"].append({
            "role": "assistant",
            "reasoning_content": "same thought",
            "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": '{"command":"cat x"}'}}],
        })
        payload["messages"].append({"role": "tool", "tool_call_id": f"c{i}", "content": "unchanged"})

    req = chat_completions_to_internal(payload)
    warnings: list[str] = []
    monkeypatch.setattr(policy_mod._app_log, "warning", lambda fmt, *args: warnings.append(fmt % args if args else fmt))

    async def noop_preprocess(*_args, **_kwargs):
        return False

    result = await prepare_request_policy(
        req,
        username="alice",
        api_key_value="k",
        preprocess_request=noop_preprocess,
        conversation_cache_key=lambda *_a: "p:conv1",
        reasoning_context=lambda *_a: (None, {}),
        log_label="chat",
    )

    assert result.loop_guard.action == "soft"
    assert result.tool_only_limited is False
    assert len(req.tools) == 1
    assert req.tool_choice == "auto"
    assert req.messages[-1].role == "user"
    assert "Gateway Loop Guard" in req.messages[-1].parts[0].text
    assert any("[chat LOOP_GUARD]" in msg and "action=soft" in msg for msg in warnings)


def _setup_user_and_provider(provider_type: str, provider_id: str, model_id: str):
    add_provider({
        "id": provider_id,
        "name": provider_id,
        "provider_type": provider_type,
        "api_base": "https://upstream.invalid/v1" if provider_type == "openai" else "https://anth.invalid",
        "api_key": "sk-test",
        "models": [{"id": model_id}],
    })
    add_user({"username": "u_lg", "display_name": "LG"})
    return add_user_api_key("u_lg", "k_lg", ["*"])["key"]


@pytest.mark.parametrize("stream", [False, True])
def test_chat_completions_hard_break_end_to_end(monkeypatch, stream):
    api_key = _setup_user_and_provider("openai", "oai-lg", "qwen-test")
    upstream_calls = 0
    warnings: list[str] = []
    monkeypatch.setattr(policy_mod._app_log, "warning", lambda fmt, *args: warnings.append(fmt % args if args else fmt))

    async def fail_if_called(*_a, **_kw):
        nonlocal upstream_calls
        upstream_calls += 1
        raise AssertionError("upstream must not be called on hard loop break")

    monkeypatch.setattr(proxy, "_call_nonstream_with_fallbacks", fail_if_called)
    monkeypatch.setattr(proxy, "_stream_events_with_fallbacks", fail_if_called)

    messages = [{"role": "user", "content": "Inspect launch.ps1"}]
    for i in range(6):
        messages.append({
            "role": "assistant",
            "reasoning_content": "constant reasoning",
            "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": "bash", "arguments": '{"command":"sed -n 1,60p app/launch.ps1"}'}}],
        })
        messages.append({"role": "tool", "tool_call_id": f"call_{i}", "content": "line 1\nline 2"})

    client = TestClient(app)
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "oai-lg/qwen-test",
            "messages": messages,
            "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}}}],
            "stream": stream,
        },
        headers={"Authorization": f"Bearer {api_key}"},
    )

    assert resp.status_code == 200
    assert upstream_calls == 0
    assert any("[chat LOOP_GUARD]" in msg and "action=hard" in msg for msg in warnings)

    if not stream:
        body = resp.json()
        choice = body["choices"][0]
        assert choice["finish_reason"] == "stop"
        assert "consecutive_tool_repeat" in choice["message"]["content"]
        assert "bash" in choice["message"]["content"]
    else:
        raw = resp.text
        assert "data: [DONE]" in raw
        assert '"finish_reason": "stop"' in raw or '"finish_reason":"stop"' in raw
        assert "consecutive_tool_repeat" in raw

    logs = list_request_logs(limit=5)
    assert logs
    details = logs[0]["details"]
    assert logs[0]["status"] == "rejected"
    assert details["loop_guard_action"] == "hard"
    assert details["loop_guard_rule"] == RULE_CONSECUTIVE_TOOL_REPEAT
    assert details["upstream_endpoint"] == "gateway_loop_guard"
    stats = get_global_stats()
    assert int(stats.get("total_calls", 0) or 0) == 1
    assert int(stats.get("rejected_calls", 0) or 0) == 1
    assert int(stats.get("failed_calls", 0) or 0) == 1


@pytest.mark.parametrize("stream", [False, True])
def test_messages_endpoint_hard_break_end_to_end(monkeypatch, stream):
    api_key = _setup_user_and_provider("anthropic", "anth-lg", "claude-lg")
    upstream_calls = 0

    async def fail_if_called(*_a, **_kw):
        nonlocal upstream_calls
        upstream_calls += 1
        raise AssertionError("upstream must not be called on hard loop break")

    monkeypatch.setattr(proxy, "_call_nonstream_with_fallbacks", fail_if_called)
    monkeypatch.setattr(proxy, "_stream_events_with_fallbacks", fail_if_called)

    messages = [{"role": "user", "content": "Analyze"}]
    for i in range(5):
        messages.append({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Identical verbatim thinking loop reproduced across multiple steps."},
                {"type": "tool_use", "id": f"tu_{i}", "name": "bash", "input": {"command": f"head -{30 + i * 10} a.txt"}},
            ],
        })
        messages.append({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": f"tu_{i}", "content": f"diff {i}"}],
        })

    client = TestClient(app)
    resp = client.post(
        "/v1/messages",
        json={
            "model": "anth-lg/claude-lg",
            "messages": messages,
            "tools": [{"name": "bash", "description": "run", "input_schema": {"type": "object", "properties": {}}}],
            "max_tokens": 1024,
            "stream": stream,
        },
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert resp.status_code == 200
    assert upstream_calls == 0

    if not stream:
        data = resp.json()
        assert data["stop_reason"] == "end_turn"
        text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        assert "repeated_reasoning" in text
    else:
        raw = resp.text
        assert "event: message_start" in raw
        assert '"stop_reason": "end_turn"' in raw or '"stop_reason":"end_turn"' in raw
        assert "event: message_stop" in raw
        assert "repeated_reasoning" in raw


@pytest.mark.parametrize("stream", [False, True])
def test_responses_endpoint_hard_break_even_when_native_supported(monkeypatch, stream):
    api_key = _setup_user_and_provider("openai", "resp-lg", "codex-lg")
    set_model_responses_capability(
        "resp-lg",
        "codex-lg",
        status="supported",
        streaming=True,
        streaming_status="supported",
        error=RESPONSES_CAPABILITY_PROBE_MARKER,
        expires_at=responses_capability_expiry("supported"),
    )

    async def fail_if_called(*_a, **_kw):
        raise AssertionError("upstream must not be called on hard loop break")

    monkeypatch.setattr(proxy, "_native_response_with_fallbacks", fail_if_called)
    monkeypatch.setattr(proxy, "_call_nonstream_with_fallbacks", fail_if_called)
    monkeypatch.setattr(proxy, "_stream_events_with_fallbacks", fail_if_called)

    inp = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Inspect"}]}]
    for i in range(6):
        inp.append({
            "type": "function_call",
            "call_id": f"call_{i}",
            "name": "bash",
            "arguments": '{"command":"cat same.txt"}',
        })
        inp.append({
            "type": "function_call_output",
            "call_id": f"call_{i}",
            "output": "identical result",
        })

    client = TestClient(app)
    resp = client.post(
        "/v1/responses",
        json={
            "model": "resp-lg/codex-lg",
            "input": inp,
            "tools": [{"type": "function", "name": "bash", "parameters": {"type": "object", "properties": {}}}],
            "stream": stream,
        },
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert resp.status_code == 200
    if not stream:
        data = resp.json()
        assert data["object"] == "response"
        assert data["status"] == "completed"
        assert data["output"][0]["type"] == "message"
        assert "consecutive_tool_repeat" in data["output"][0]["content"][0]["text"]
    else:
        raw = resp.text
        assert "response.created" in raw
        assert "response.completed" in raw
        assert "data: [DONE]" in raw
        assert "consecutive_tool_repeat" in raw


def test_native_responses_soft_correction_with_tool_cache_reasoning(monkeypatch):
    api_key = _setup_user_and_provider("openai", "resp-soft", "codex-soft")
    set_model_responses_capability(
        "resp-soft",
        "codex-soft",
        status="supported",
        streaming=True,
        streaming_status="supported",
        error=RESPONSES_CAPABILITY_PROBE_MARKER,
        expires_at=responses_capability_expiry("supported"),
    )

    # Seed per-tool_call_id cached reasoning for tweaked commands (no reasoning sent in input)
    inp = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Check docs"}]}]
    from app.core.state import conversation_cache_key

    ir_tmp = responses_to_internal({"model": "resp-soft/codex-soft", "input": inp})
    real_conv_key = conversation_cache_key(api_key, ir_tmp.messages, "")
    for i in range(3):
        remember_reasoning_content(real_conv_key, "Copy-locked reasoning block repeated verbatim across turns.", [f"rcall_{i}"])
        inp.append({
            "type": "function_call",
            "call_id": f"rcall_{i}",
            "name": "bash",
            "arguments": json.dumps({"command": f"head -{20 + i * 10} a.txt"}),
        })
        inp.append({
            "type": "function_call_output",
            "call_id": f"rcall_{i}",
            "output": f"different slice {i}",
        })

    captured_body = {}

    async def fake_post_native(provider, internal):
        captured_body.update(native_responses_body(internal, stream=False))
        return {
            "id": "resp_up_1",
            "object": "response",
            "status": "completed",
            "model": "codex-soft",
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Stopped repeating."}]}],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        }

    monkeypatch.setattr(proxy, "post_native_response", fake_post_native)
    raw_input_len = len(inp)
    client = TestClient(app)
    resp = client.post(
        "/v1/responses",
        json={
            "model": "resp-soft/codex-soft",
            "input": inp,
            "tools": [{"type": "function", "name": "bash", "parameters": {"type": "object", "properties": {}}}],
            "stream": False,
        },
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert resp.status_code == 200
    assert len(captured_body["tools"]) == 1
    assert len(captured_body["input"]) == raw_input_len + 1
    assert captured_body["input"][-1]["role"] == "user"
    assert "Gateway Loop Guard" in captured_body["input"][-1]["content"][0]["text"]
    assert list_request_logs(limit=1)[0]["details"]["loop_guard_rule"] == RULE_REPEATED_REASONING


def test_loop_guard_settings_schema_validation_and_hot_reload():
    s = schema()
    expected_keys = {
        "loop_guard_enabled",
        "loop_guard_repeat_soft",
        "loop_guard_repeat_hard",
        "loop_guard_window_size",
        "loop_guard_window_soft",
        "loop_guard_window_hard",
        "loop_guard_reasoning_window",
        "loop_guard_reasoning_soft",
        "loop_guard_reasoning_hard",
        "loop_guard_strip_duplicate_reasoning",
    }
    assert expected_keys <= set(s)
    assert expected_keys <= set(default_config()["defaults"])
    for key in expected_keys:
        assert s[key]["group"] == "tools"

    assert validate("loop_guard_enabled", False) is False
    assert validate("loop_guard_repeat_soft", 0) == 0
    assert validate("loop_guard_repeat_hard", 12) == 12
    with pytest.raises(SettingsValidationError):
        validate("loop_guard_window_size", 1)

    load_config().patch("defaults", {"loop_guard_repeat_soft": 2})
    msgs = [InternalMessage(role="user", parts=[text_part("hi")])]
    for i in range(2):
        msgs.extend(_tool_turn(f"c{i}", "bash", {"command": "pwd"}, "/app"))
    decision = evaluate_loop_guard(msgs)
    assert decision.action == "soft"
    assert decision.count == 2


def test_rule3_ignores_short_boilerplate_reasoning():
    for short_text in ("OK", "...", "Let me check."):
        msgs = [InternalMessage(role="user", parts=[text_part("Inspect repository files")])]
        for i in range(6):
            msgs.extend(_tool_turn(f"s{i}", "bash", {"command": f"ls dir_{i}"}, f"out_{i}", reasoning=short_text))
        assert evaluate_loop_guard(msgs).action == "none"


def test_bounded_tail_lookback_hashes_only_window_turns(monkeypatch):
    hash_calls = 0
    orig_hash = loop_guard_mod._hash_tool_result

    def counting_hash(part):
        nonlocal hash_calls
        hash_calls += 1
        return orig_hash(part)

    monkeypatch.setattr(loop_guard_mod, "_hash_tool_result", counting_hash)

    msgs = [InternalMessage(role="user", parts=[text_part("Run 50 distinct steps")])]
    for i in range(50):
        msgs.extend(_tool_turn(f"c{i}", "bash", {"command": f"echo step_{i}"}, f"output_{i}"))

    decision = evaluate_loop_guard(msgs)
    assert decision.action == "none"
    # Default w_hard = 8 + 2*(6-4) = 12, rw_hard = 5 + 2*(5-3) = 9, repeat_hard = 6 -> only 12 tail turns hashed.
    assert hash_calls == 12


def test_chat_latest_user_text_skips_loop_guard_nudge():
    msgs = [InternalMessage(role="user", parts=[text_part("Draw a cat sitting by a window")])]
    for i in range(4):
        msgs.extend(_tool_turn(f"c{i}", "bash", {"command": "cat same.txt"}, "same output"))
    req = _make_request(msgs)
    decision = evaluate_loop_guard(req.messages)
    assert decision.action == "soft"
    apply_loop_guard_soft_correction(req, decision)
    assert req.messages[-1].extensions.get("loop_guard_nudge") is True
    assert proxy._chat_latest_user_text(req) == "Draw a cat sitting by a window"


@pytest.mark.asyncio
async def test_p0_1_reused_tool_call_id_across_turns_does_not_self_trigger_rule3():
    """6 healthy turns reusing call_0 without client reasoning must NOT self-trigger Rule 3."""
    api_key = "sk-p01-reused-call0"
    payload = {
        "model": "local-qwen",
        "messages": [{"role": "user", "content": "Inspect 6 distinct project files sequentially"}],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}}}],
    }
    base_ir = chat_completions_to_internal(payload)
    conv_key = conversation_cache_key(api_key, base_ir.messages, "")

    for i in range(6):
        # Local engines (vLLM/Ollama/llama.cpp) reuse call_0 every turn, overwriting tool_map["call_0"].
        remember_reasoning_content(
            conv_key,
            f"Step {i}: inspecting file_{i}.py because it handles module {i} initialization.",
            ["call_0"],
        )
        payload["messages"].append({
            "role": "assistant",
            "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": f"cat file_{i}.py"})}}],
        })
        payload["messages"].append({"role": "tool", "tool_call_id": "call_0", "content": f"contents of file_{i}.py"})

    req = chat_completions_to_internal(payload)

    async def noop_preprocess(*_args, **_kwargs):
        return False

    result = await prepare_request_policy(
        req,
        username="alice",
        api_key_value=api_key,
        preprocess_request=noop_preprocess,
        conversation_cache_key=conversation_cache_key,
        reasoning_context=reasoning_context,
        log_label="chat",
    )
    assert result.reasoning_injected == 6
    assert result.loop_guard.action == "none"

    # Native Responses path (direct evaluate_loop_guard with tool_reasoning_map, no IR injection) also skips collided call_0.
    raw_msgs = chat_completions_to_internal(payload).messages
    _, tmap = reasoning_context(conv_key, raw_msgs)
    assert evaluate_loop_guard(raw_msgs, tool_reasoning_map=tmap).action == "none"

    # Manual tool_map injection without injected_tool_call_id metadata on collided turns is also skipped.
    manual_msgs = [InternalMessage(role="user", parts=[text_part("Manual check")])]
    for i in range(5):
        manual_msgs.extend(
            _tool_turn(
                "call_0",
                "bash",
                {"command": f"ls dir_{i}"},
                f"out_{i}",
                reasoning="Overwritten injected reasoning text longer than thirty two chars.",
                reasoning_ext={"injected_source": "tool_map"},
            )
        )
    assert evaluate_loop_guard(manual_msgs).action == "none"

    # Client-supplied (non-injected) verbatim repeated reasoning still trips Rule 3 even if call_0 is reused.
    client_loop_msgs = [InternalMessage(role="user", parts=[text_part("Real reasoning loop")])]
    for i in range(5):
        client_loop_msgs.extend(
            _tool_turn(
                "call_0",
                "bash",
                {"command": f"head -{10 * (i + 1)} a.txt"},
                f"diff_{i}",
                reasoning="Client explicitly echoed identical reasoning verbatim across turns.",
            )
        )
    client_hit = evaluate_loop_guard(client_loop_msgs)
    assert client_hit.action == "hard"
    assert client_hit.rule == RULE_REPEATED_REASONING


@pytest.mark.asyncio
async def test_p0_1_same_api_key_cross_session_low_entropy_tool_id_no_leak_no_false_break():
    """Session A writing call_0 reasoning must not leak into new Session B under the same API key."""
    shared_api_key = "sk-p01-shared-key-cross-session"
    session_a_msgs = [InternalMessage(role="user", parts=[text_part("Session A: review secret acquisition terms")])]
    conv_key_a = conversation_cache_key(shared_api_key, session_a_msgs, "")
    secret_reasoning_a = "CONFIDENTIAL SESSION A REASONING: acquisition valuation is 42M USD."
    remember_reasoning_content(
        conv_key_a,
        secret_reasoning_a,
        ["call_0", "toolu_0", "functions.read_file:0", "call_read_file_12", "ReadFile_0"],
    )

    payload_b = {
        "model": "local-qwen",
        "messages": [{"role": "user", "content": "Session B: write a fresh hello world script"}],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}}}],
    }
    session_b_ids = [
        "call_0",
        "functions.read_file:0",
        "call_read_file_12",
        "ReadFile_0",
        "call_0",
        "functions.read_file:0",
    ]
    for i, tid in enumerate(session_b_ids):
        payload_b["messages"].append({
            "role": "assistant",
            "tool_calls": [{"id": tid, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": f"echo step_{i}"})}}],
        })
        payload_b["messages"].append({"role": "tool", "tool_call_id": tid, "content": f"step_{i}"})

    req_b = chat_completions_to_internal(payload_b)
    conv_key_b = conversation_cache_key(shared_api_key, req_b.messages, "")
    assert conv_key_b != conv_key_a

    cached_rc_b, tool_map_b = reasoning_context(conv_key_b, req_b.messages)
    assert cached_rc_b is None
    for leaked_candidate in ("call_0", "toolu_0", "functions.read_file:0", "call_read_file_12", "ReadFile_0"):
        assert leaked_candidate not in tool_map_b

    async def noop_preprocess(*_args, **_kwargs):
        return False

    result_b = await prepare_request_policy(
        req_b,
        username="alice",
        api_key_value=shared_api_key,
        preprocess_request=noop_preprocess,
        conversation_cache_key=conversation_cache_key,
        reasoning_context=reasoning_context,
        log_label="chat",
    )
    assert result_b.reasoning_injected == 0
    assert result_b.loop_guard.action == "none"
    for msg in req_b.messages:
        for part in msg.parts:
            assert secret_reasoning_a not in (part.text or "")


@pytest.mark.asyncio
async def test_p0_1_unique_tool_call_ids_via_tool_map_still_trigger_rule3_soft_and_hard():
    """Distinct non-colliding tool_call_ids restored via tool_map must still trigger Rule 3 soft & hard."""
    api_key = "sk-p01-unique-ids-rule3"
    repeated_thought = "Verbatim copy-locked reasoning restored strictly from per-turn tool_map cache."

    async def noop_preprocess(*_args, **_kwargs):
        return False

    def _build_payload(turns: int) -> tuple[dict, str]:
        payload = {
            "model": "local-qwen",
            "messages": [{"role": "user", "content": f"Diagnose unique loop ({turns} turns)"}],
            "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}}}],
        }
        ck = conversation_cache_key(api_key, chat_completions_to_internal(payload).messages, "")
        for i in range(turns):
            tid = f"call_uniq_{turns}_{i}"
            remember_reasoning_content(ck, repeated_thought, [tid])
            payload["messages"].append({
                "role": "assistant",
                "tool_calls": [{"id": tid, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": f"head -{20 + i * 10} a.txt"})}}],
            })
            payload["messages"].append({"role": "tool", "tool_call_id": tid, "content": f"distinct slice {i}"})
        return payload, ck

    soft_payload, _ = _build_payload(3)
    soft_req = chat_completions_to_internal(soft_payload)
    soft_res = await prepare_request_policy(
        soft_req,
        username="alice",
        api_key_value=api_key,
        preprocess_request=noop_preprocess,
        conversation_cache_key=conversation_cache_key,
        reasoning_context=reasoning_context,
        log_label="chat",
    )
    assert soft_res.reasoning_injected == 3
    assert soft_res.loop_guard.action == "soft"
    assert soft_res.loop_guard.rule == RULE_REPEATED_REASONING
    assert soft_res.loop_guard.stripped_reasoning_count == 3

    hard_payload, _ = _build_payload(5)
    hard_req = chat_completions_to_internal(hard_payload)
    hard_res = await prepare_request_policy(
        hard_req,
        username="alice",
        api_key_value=api_key,
        preprocess_request=noop_preprocess,
        conversation_cache_key=conversation_cache_key,
        reasoning_context=reasoning_context,
        log_label="chat",
    )
    assert hard_res.reasoning_injected == 5
    assert hard_res.loop_guard.action == "hard"
    assert hard_res.loop_guard.rule == RULE_REPEATED_REASONING


@pytest.mark.asyncio
async def test_p0_2_rule1_and_rule2_soft_correction_preserve_distinct_reasoning_and_thinking():
    """Rule 1/2 soft correction must keep distinct per-turn reasoning and never silence thinking."""
    add_provider({
        "id": "ds-think",
        "name": "DeepSeek Think",
        "provider_type": "openai",
        "api_base": "https://ds.invalid/v1",
        "api_key": "sk-ds",
        "provider_options": {"thinking": "enabled"},
        "models": [{"id": "deepseek-reasoner"}],
    })
    target = RouteTarget(model="deepseek-reasoner", provider_id="ds-think")

    # Rule 1: consecutive identical tool call/result, but distinct reasoning every turn.
    r1_thoughts = [
        f"Rule 1 distinct reasoning attempt #{i}: maybe the file updated after background flush {i}."
        for i in range(4)
    ]
    r1_msgs = [InternalMessage(role="user", parts=[text_part("Inspect status")])]
    for i, think in enumerate(r1_thoughts):
        r1_msgs.extend(_tool_turn(f"r1_{i}", "bash", {"command": "cat status.txt"}, "unchanged", reasoning=think))
    r1_req = _make_request(r1_msgs)
    r1_dec = evaluate_loop_guard(r1_req.messages)
    assert r1_dec.action == "soft"
    assert r1_dec.rule == RULE_CONSECUTIVE_TOOL_REPEAT

    assert apply_loop_guard_soft_correction(r1_req, r1_dec, config=LoopGuardConfig(strip_duplicate_reasoning=True)) == 0
    assert r1_dec.stripped_reasoning_count == 0
    assert has_missing_reasoning_content_for_tool_calls(r1_req.messages) is False
    r1_oai = ir_to_openai_messages(r1_req.messages)
    assert [m.get("reasoning_content") for m in r1_oai if m["role"] == "assistant"] == r1_thoughts

    r1_attempt = await proxy._internal_for_target_attempt(r1_req, target, is_fallback=False)
    assert not r1_attempt.extra.get("disable_thinking_for_missing_reasoning")

    # Rule 2: oscillating A/B tool loop, distinct reasoning every turn.
    r2_seq = ["A", "B", "A", "B", "A", "B", "A"]
    r2_thoughts = [
        f"Rule 2 distinct reasoning step #{i}: comparing branch {tag} against prior diff {i}."
        for i, tag in enumerate(r2_seq)
    ]
    r2_msgs = [InternalMessage(role="user", parts=[text_part("Compare A and B")])]
    for i, (tag, think) in enumerate(zip(r2_seq, r2_thoughts)):
        cmd = "cat a.txt" if tag == "A" else "cat b.txt"
        out = "content A" if tag == "A" else "content B"
        r2_msgs.extend(_tool_turn(f"r2_{i}", "bash", {"command": cmd}, out, reasoning=think))
    r2_req = _make_request(r2_msgs)
    r2_dec = evaluate_loop_guard(r2_req.messages)
    assert r2_dec.action == "soft"
    assert r2_dec.rule == RULE_OSCILLATING_TOOL_LOOP

    assert apply_loop_guard_soft_correction(r2_req, r2_dec, config=LoopGuardConfig(strip_duplicate_reasoning=True)) == 0
    assert has_missing_reasoning_content_for_tool_calls(r2_req.messages) is False
    r2_oai = ir_to_openai_messages(r2_req.messages)
    assert [m.get("reasoning_content") for m in r2_oai if m["role"] == "assistant"] == r2_thoughts

    r2_attempt = await proxy._internal_for_target_attempt(r2_req, target, is_fallback=False)
    assert not r2_attempt.extra.get("disable_thinking_for_missing_reasoning")


@pytest.mark.asyncio
async def test_p0_2_rule3_soft_correction_strips_only_matching_hash_and_keeps_thinking_enabled():
    """Rule 3 strips only unsigned parts matching reasoning_hash and keeps thinking-enabled upstreams valid."""
    add_provider({
        "id": "ds-think-r3",
        "name": "DeepSeek Think R3",
        "provider_type": "openai",
        "api_base": "https://ds.invalid/v1",
        "api_key": "sk-ds",
        "provider_options": {"thinking": "enabled"},
        "models": [{"id": "deepseek-reasoner"}],
    })
    target = RouteTarget(model="deepseek-reasoner", provider_id="ds-think-r3")

    unique_think = "Initial unique reasoning for turn 0 that does NOT match the later copy-locked loop."
    dup_think = "Copy-locked repeated reasoning block that should be stripped on Rule 3 soft correction."

    msgs = [InternalMessage(role="user", parts=[text_part("Investigate repository")])]
    msgs.extend(_tool_turn("u0", "bash", {"command": "ls"}, "file_list", reasoning=unique_think))
    for i in range(3):
        msgs.extend(_tool_turn(f"d{i}", "bash", {"command": f"head -{20 + i * 10} a.txt"}, f"slice_{i}", reasoning=dup_think))

    req = _make_request(msgs)
    dec = evaluate_loop_guard(req.messages)
    assert dec.action == "soft"
    assert dec.rule == RULE_REPEATED_REASONING
    assert dec.reasoning_hash
    assert len(dec.matched_message_indexes) == 3

    stripped = apply_loop_guard_soft_correction(req, dec, config=LoopGuardConfig(strip_duplicate_reasoning=True))
    assert stripped == 3
    assert dec.stripped_reasoning_count == 3

    # Turn 0 distinct reasoning is completely preserved; matched turns carry safe placeholder (no missing reasoning).
    assert has_missing_reasoning_content_for_tool_calls(req.messages) is False
    oai = ir_to_openai_messages(req.messages)
    assistant_oai = [m for m in oai if m["role"] == "assistant"]
    assert assistant_oai[0]["reasoning_content"] == unique_think
    for m in assistant_oai[1:]:
        assert m["reasoning_content"] == STRIPPED_REASONING_PLACEHOLDER
        assert dup_think not in m["reasoning_content"]

    # proxy._internal_for_target_attempt must NOT silently disable thinking on Rule 3 soft correction.
    attempt = await proxy._internal_for_target_attempt(req, target, is_fallback=False)
    assert not attempt.extra.get("disable_thinking_for_missing_reasoning")

    # Anthropic projection cleanly drops unsigned placeholder reasoning while keeping tool_use blocks valid.
    anth_msgs, _ = ir_to_anthropic_messages(req.messages)
    anth_assistants = [m for m in anth_msgs if m["role"] == "assistant"]
    assert len(anth_assistants) == 4
    for m in anth_assistants:
        assert all(b.get("type") != "thinking" for b in m["content"])
        assert any(b.get("type") == "tool_use" for b in m["content"])

    # Placeholder itself never re-triggers Rule 3.
    assert evaluate_loop_guard(req.messages).action == "none"

    # Pure text assistant turns (without tool_calls) remove duplicate reasoning completely with no placeholder.
    text_msgs = [InternalMessage(role="user", parts=[text_part("Draft summary")])]
    for i in range(3):
        text_msgs.append(
            InternalMessage(
                role="assistant",
                parts=[reasoning_part(dup_think), text_part(f"Draft paragraph {i}")],
            )
        )
    text_req = _make_request(text_msgs, tools=[])
    text_dec = evaluate_loop_guard(text_req.messages)
    assert text_dec.action == "soft"
    assert text_dec.rule == RULE_REPEATED_REASONING
    assert apply_loop_guard_soft_correction(text_req, text_dec) == 3
    text_oai = ir_to_openai_messages(text_req.messages)
    assert all("reasoning_content" not in m for m in text_oai if m["role"] == "assistant")


# ---------------------------------------------------------------------------
# P1-1: Bounded sampled hashing for large tool_result payloads (>64KB)
# ---------------------------------------------------------------------------

def test_p1_1_large_payload_performance_and_sampling_sensitivity():
    # 12 turns x 12MB base64 screenshots must complete well under 50ms.
    base_12mb = "A" * (12 * 1024 * 1024)
    msgs = [InternalMessage(role="user", parts=[text_part("Inspect desktop screenshots")])]
    for i in range(12):
        args = {"step": i}
        msgs.append(InternalMessage(
            role="assistant",
            parts=[tool_call_part(f"sc_{i}", "screenshot", args, raw_arguments=json.dumps(args))],
        ))
        msgs.append(InternalMessage(
            role="tool",
            parts=[tool_result_part(f"sc_{i}", [image_part({"kind": "base64", "media_type": "image/png", "data": base_12mb})])],
        ))

    t0 = time.perf_counter()
    decision = evaluate_loop_guard(msgs)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert decision.action == "none"
    assert elapsed_ms < 50.0, f"evaluate_loop_guard took {elapsed_ms:.2f}ms for 12x12MB screenshots"

    # Sensitivity checks for >64KB payloads (image base64 data, data-URI url, text, unknown raw)
    size = 128 * 1024
    orig = "X" * size
    diff_head = "Y" + orig[1:]
    diff_mid = orig[: size // 2] + "Z" + orig[size // 2 + 1 :]
    diff_tail = orig[:-1] + "W"
    diff_len = orig + "X"

    def _img_hash(data: str, media: str = "image/png") -> str:
        return loop_guard_mod._hash_tool_result(
            tool_result_part("c1", [image_part({"kind": "base64", "media_type": media, "data": data})])
        )

    h_orig = _img_hash(orig)
    assert h_orig == _img_hash(orig)
    assert h_orig != _img_hash(diff_head)
    assert h_orig != _img_hash(diff_mid)
    assert h_orig != _img_hash(diff_tail)
    assert h_orig != _img_hash(diff_len)
    assert h_orig != _img_hash(orig, media="image/jpeg")

    def _text_hash(text: str) -> str:
        return loop_guard_mod._hash_tool_result(tool_result_part("c1", [text_part(text)]))

    th_orig = _text_hash(orig)
    assert th_orig == _text_hash(orig)
    assert th_orig != _text_hash(diff_head)
    assert th_orig != _text_hash(diff_mid)
    assert th_orig != _text_hash(diff_tail)
    assert th_orig != _text_hash(diff_len)

    # Data-URI URL and unknown raw dict >64KB
    uh_orig = loop_guard_mod._hash_tool_result(
        tool_result_part("c1", [image_part({"kind": "url", "media_type": "image/png", "url": "data:image/png;base64," + orig})])
    )
    uh_tail = loop_guard_mod._hash_tool_result(
        tool_result_part("c1", [image_part({"kind": "url", "media_type": "image/png", "url": "data:image/png;base64," + diff_tail})])
    )
    assert uh_orig != uh_tail

    raw_orig = loop_guard_mod._hash_tool_result(
        tool_result_part("c1", [unknown_part({"blob": orig, "meta": 1})])
    )
    raw_mid = loop_guard_mod._hash_tool_result(
        tool_result_part("c1", [unknown_part({"blob": diff_mid, "meta": 1})])
    )
    assert raw_orig == loop_guard_mod._hash_tool_result(
        tool_result_part("c1", [unknown_part({"meta": 1, "blob": orig})])
    )
    assert raw_orig != raw_mid

    # Small/medium payloads (<= 64KB) keep 100% exact full SHA-256 sensitivity at any offset.
    medium = "M" * LARGE_PAYLOAD_THRESHOLD
    medium_1byte = medium[:20000] + "Q" + medium[20001:]
    assert _text_hash(medium) != _text_hash(medium_1byte)

    # Repeated identical >64KB screenshot tool results still trigger loop guard normally.
    loop_msgs = [InternalMessage(role="user", parts=[text_part("Keep looking")])]
    for i in range(4):
        loop_msgs.append(InternalMessage(
            role="assistant",
            parts=[tool_call_part(f"lc_{i}", "screenshot", {}, raw_arguments="{}")],
        ))
        loop_msgs.append(InternalMessage(
            role="tool",
            parts=[tool_result_part(f"lc_{i}", [image_part({"kind": "base64", "media_type": "image/png", "data": orig})])],
        ))
    assert evaluate_loop_guard(loop_msgs).action == "soft"


# ---------------------------------------------------------------------------
# P1-2: settings_schema cross-field validation & load_loop_guard_config warnings
# ---------------------------------------------------------------------------

def test_p1_2_settings_schema_rejects_one_and_cross_field_conflicts():
    # Non-zero thresholds must be >= 2; 0 disables; 1 is rejected.
    for key in (
        "loop_guard_repeat_soft",
        "loop_guard_repeat_hard",
        "loop_guard_window_soft",
        "loop_guard_window_hard",
        "loop_guard_reasoning_soft",
        "loop_guard_reasoning_hard",
    ):
        assert validate(key, 0) == 0
        assert validate(key, 2) == 2
        with pytest.raises(SettingsValidationError):
            validate(key, 1)

    # Window smaller than soft threshold -> rejected
    with pytest.raises(SettingsValidationError, match="loop_guard_window_size"):
        validate_values({"loop_guard_window_size": 2, "loop_guard_window_soft": 4})
    with pytest.raises(SettingsValidationError, match="loop_guard_window_size"):
        validate_values({"loop_guard_window_size": 2})  # against default window_soft=4
    with pytest.raises(SettingsValidationError, match="loop_guard_reasoning_window"):
        validate_values({"loop_guard_reasoning_window": 2, "loop_guard_reasoning_soft": 3})

    # Soft > hard or soft == hard (>0) -> rejected
    with pytest.raises(SettingsValidationError, match="loop_guard_repeat_hard"):
        validate_values({"loop_guard_repeat_soft": 8, "loop_guard_repeat_hard": 3})
    with pytest.raises(SettingsValidationError, match="loop_guard_repeat_hard"):
        validate_values({"loop_guard_repeat_soft": 4, "loop_guard_repeat_hard": 4})
    with pytest.raises(SettingsValidationError, match="loop_guard_window_hard"):
        validate_values({"loop_guard_window_soft": 6, "loop_guard_window_hard": 4})
    with pytest.raises(SettingsValidationError, match="loop_guard_reasoning_hard"):
        validate_values({"loop_guard_reasoning_soft": 5, "loop_guard_reasoning_hard": 3})

    # Valid combinations succeed
    assert validate_values({"loop_guard_repeat_soft": 0, "loop_guard_repeat_hard": 3}) == {
        "loop_guard_repeat_soft": 0,
        "loop_guard_repeat_hard": 3,
    }
    assert validate_values({"loop_guard_repeat_soft": 4, "loop_guard_repeat_hard": 0}) == {
        "loop_guard_repeat_soft": 4,
        "loop_guard_repeat_hard": 0,
    }
    assert validate_values({"loop_guard_repeat_soft": 8, "loop_guard_repeat_hard": 10}) == {
        "loop_guard_repeat_soft": 8,
        "loop_guard_repeat_hard": 10,
    }
    # Partial patch respects explicit current defaults
    assert validate_values({"loop_guard_repeat_soft": 8}, current={"loop_guard_repeat_hard": 10}) == {
        "loop_guard_repeat_soft": 8,
    }
    # Disabling loop_guard or editing unrelated keys is never blocked by broken existing config
    broken = {"loop_guard_repeat_soft": 8, "loop_guard_repeat_hard": 3}
    assert validate_values({"loop_guard_enabled": False}, current=broken) == {"loop_guard_enabled": False}
    assert validate_values({"max_tokens": 2048}, current=broken) == {"max_tokens": 2048}


def test_p1_2_load_loop_guard_config_warns_on_hand_edited_contradictions(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(loop_guard_mod._app_log, "warning", lambda fmt, *args: warnings.append(fmt % args if args else fmt))

    cfg = load_config()
    cfg.config["defaults"].update({
        "loop_guard_enabled": True,
        "loop_guard_repeat_soft": 1,
        "loop_guard_repeat_hard": 1,
        "loop_guard_window_size": 2,
        "loop_guard_window_soft": 4,
        "loop_guard_reasoning_window": 2,
        "loop_guard_reasoning_soft": 3,
    })
    load_loop_guard_config()
    assert len(warnings) == 1
    msg = warnings[0]
    assert "loop_guard_repeat_soft=1" in msg
    assert "loop_guard_window_size(2) < loop_guard_window_soft(4)" in msg
    assert "loop_guard_reasoning_window(2) < loop_guard_reasoning_soft(3)" in msg


# ---------------------------------------------------------------------------
# P1-3 & P1-4: Forced tool_choice 400 reject & hard-break status="rejected"
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tool_choice,expected", [
    (None, False),
    ("auto", False),
    ("none", False),
    ({"type": "auto"}, False),
    ({"type": "auto", "disable_parallel_tool_use": True}, False),
    ({"type": "none"}, False),
    ({"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "bash"}]}, False),
    ({"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": []}}, False),
    ("required", True),
    ({"type": "required"}, True),
    ({"type": "any"}, True),
    ({"type": "function", "function": {"name": "bash"}}, True),
    ({"type": "function", "name": "bash"}, True),
    ({"function": {"name": "bash"}}, True),
    ({"type": "tool", "name": "bash"}, True),
    ({"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "bash"}]}, True),
    ({"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": []}}, True),
    ({"type": "custom", "name": "apply_patch"}, True),
    ({"type": "file_search"}, True),
])
def test_p1_3_tool_choice_requires_tool_matrix(tool_choice, expected):
    assert tool_choice_requires_tool(tool_choice) is expected


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tool_choice", ["required", {"type": "function", "function": {"name": "bash"}}])
def test_p1_3_chat_hard_break_rejects_400_on_forced_tool_choice(monkeypatch, stream, tool_choice):
    api_key = _setup_user_and_provider("openai", "oai-fc", "qwen-fc")

    async def fail_if_called(*_a, **_kw):
        raise AssertionError("upstream must not be called on hard loop break")

    monkeypatch.setattr(proxy, "_call_nonstream_with_fallbacks", fail_if_called)
    monkeypatch.setattr(proxy, "_stream_events_with_fallbacks", fail_if_called)

    messages = [{"role": "user", "content": "Inspect"}]
    for i in range(6):
        messages.append({
            "role": "assistant",
            "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": "bash", "arguments": '{"command":"cat x"}'}}],
        })
        messages.append({"role": "tool", "tool_call_id": f"call_{i}", "content": "same"})

    ir_tmp = chat_completions_to_internal({"model": "oai-fc/qwen-fc", "messages": messages})
    conv_key = proxy._conversation_cache_key(api_key, ir_tmp.messages, "")
    tool_only_turns.increment(conv_key)
    assert tool_only_turns.get(conv_key, 0) == 1

    client = TestClient(app)
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "oai-fc/qwen-fc",
            "messages": messages,
            "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}}}],
            "tool_choice": tool_choice,
            "stream": stream,
        },
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["code"] == "loop_guard_hard_break"
    assert "consecutive_tool_repeat" in body["error"]["message"]
    assert tool_only_turns.get(conv_key, 0) == 0

    logs = list_request_logs(limit=5)
    assert logs[0]["status"] == "rejected"
    assert logs[0]["details"]["upstream_endpoint"] == "gateway_loop_guard"
    assert logs[0]["details"]["loop_guard_action"] == "hard"
    assert logs[0]["details"]["loop_guard_rejected_forced_tool_choice"] is True
    stats = get_global_stats()
    assert int(stats.get("rejected_calls", 0) or 0) == 1
    assert int(stats.get("failed_calls", 0) or 0) == 1


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tool_choice", [{"type": "any"}, {"type": "tool", "name": "bash"}])
def test_p1_3_messages_hard_break_rejects_400_on_forced_tool_choice(monkeypatch, stream, tool_choice):
    api_key = _setup_user_and_provider("anthropic", "anth-fc", "claude-fc")

    async def fail_if_called(*_a, **_kw):
        raise AssertionError("upstream must not be called on hard loop break")

    monkeypatch.setattr(proxy, "_call_nonstream_with_fallbacks", fail_if_called)
    monkeypatch.setattr(proxy, "_stream_events_with_fallbacks", fail_if_called)

    messages = [{"role": "user", "content": "Analyze"}]
    for i in range(6):
        messages.append({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": f"tu_{i}", "name": "bash", "input": {"command": "cat same"}}],
        })
        messages.append({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": f"tu_{i}", "content": "same"}],
        })

    client = TestClient(app)
    resp = client.post(
        "/v1/messages",
        json={
            "model": "anth-fc/claude-fc",
            "messages": messages,
            "tools": [{"name": "bash", "description": "run", "input_schema": {"type": "object", "properties": {}}}],
            "tool_choice": tool_choice,
            "max_tokens": 1024,
            "stream": stream,
        },
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["type"] == "error"
    assert body["error"]["type"] == "invalid_request_error"
    assert "consecutive_tool_repeat" in body["error"]["message"]

    logs = list_request_logs(limit=5)
    assert logs[0]["status"] == "rejected"
    assert logs[0]["details"]["upstream_endpoint"] == "gateway_loop_guard"
    assert logs[0]["details"]["loop_guard_action"] == "hard"
    stats = get_global_stats()
    assert int(stats.get("rejected_calls", 0) or 0) == 1
    assert int(stats.get("failed_calls", 0) or 0) == 1


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tool_choice", [
    "required",
    {"type": "function", "name": "bash"},
    {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "bash"}]},
])
def test_p1_3_responses_hard_break_rejects_400_on_forced_tool_choice(monkeypatch, stream, tool_choice):
    api_key = _setup_user_and_provider("openai", "resp-fc", "codex-fc")

    async def fail_if_called(*_a, **_kw):
        raise AssertionError("upstream must not be called on hard loop break")

    monkeypatch.setattr(proxy, "_native_response_with_fallbacks", fail_if_called)
    monkeypatch.setattr(proxy, "_call_nonstream_with_fallbacks", fail_if_called)
    monkeypatch.setattr(proxy, "_stream_events_with_fallbacks", fail_if_called)

    inp = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Inspect"}]}]
    for i in range(6):
        inp.append({
            "type": "function_call",
            "call_id": f"call_{i}",
            "name": "bash",
            "arguments": '{"command":"cat same.txt"}',
        })
        inp.append({
            "type": "function_call_output",
            "call_id": f"call_{i}",
            "output": "identical result",
        })

    client = TestClient(app)
    resp = client.post(
        "/v1/responses",
        json={
            "model": "resp-fc/codex-fc",
            "input": inp,
            "tools": [{"type": "function", "name": "bash", "parameters": {"type": "object", "properties": {}}}],
            "tool_choice": tool_choice,
            "stream": stream,
        },
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["code"] == "loop_guard_hard_break"
    assert "consecutive_tool_repeat" in body["error"]["message"]

    logs = list_request_logs(limit=5)
    assert logs[0]["status"] == "rejected"
    assert logs[0]["details"]["upstream_endpoint"] == "gateway_loop_guard"
    assert logs[0]["details"]["responses_mode"] == "gateway_loop_guard"
    assert logs[0]["details"]["loop_guard_action"] == "hard"
    stats = get_global_stats()
    assert int(stats.get("rejected_calls", 0) or 0) == 1
    assert int(stats.get("failed_calls", 0) or 0) == 1


@pytest.mark.parametrize("stream", [False, True])
def test_p1_4_synthetic_hard_break_counted_as_rejected_not_success(monkeypatch, stream):
    api_key = _setup_user_and_provider("anthropic", "anth-stat", "claude-stat")

    async def fail_if_called(*_a, **_kw):
        raise AssertionError("upstream must not be called on hard loop break")

    monkeypatch.setattr(proxy, "_call_nonstream_with_fallbacks", fail_if_called)
    monkeypatch.setattr(proxy, "_stream_events_with_fallbacks", fail_if_called)

    messages = [{"role": "user", "content": "Analyze"}]
    for i in range(6):
        messages.append({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": f"tu_{i}", "name": "bash", "input": {"command": "cat same"}}],
        })
        messages.append({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": f"tu_{i}", "content": "same"}],
        })

    client = TestClient(app)
    resp = client.post(
        "/v1/messages",
        json={
            "model": "anth-stat/claude-stat",
            "messages": messages,
            "tools": [{"name": "bash", "description": "run", "input_schema": {"type": "object", "properties": {}}}],
            "tool_choice": {"type": "auto"},
            "max_tokens": 1024,
            "stream": stream,
        },
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert resp.status_code == 200
    logs = list_request_logs(limit=5)
    assert logs[0]["status"] == "rejected"
    assert logs[0]["details"]["upstream_endpoint"] == "gateway_loop_guard"
    assert logs[0]["details"]["loop_guard_action"] == "hard"
    stats = get_global_stats()
    assert int(stats.get("total_calls", 0) or 0) == 1
    assert int(stats.get("rejected_calls", 0) or 0) == 1
    assert int(stats.get("failed_calls", 0) or 0) == 1


# ---------------------------------------------------------------------------
# P1-5: Second prepare_request_policy pass preserves loop_guard observability
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_p1_5_second_policy_pass_preserves_loop_guard_decision_without_duplicate_nudge():
    dup_reasoning = "Verbatim repeated reasoning loop across multiple assistant turns without progress."
    payload = {
        "model": "gpt-test",
        "messages": [{"role": "user", "content": "Loop"}],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}}}],
        "tool_choice": "auto",
    }
    for i in range(3):
        payload["messages"].append({
            "role": "assistant",
            "reasoning_content": dup_reasoning,
            "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": f"head -{10 * (i + 1)} a.txt"})}}],
        })
        payload["messages"].append({"role": "tool", "tool_call_id": f"c{i}", "content": f"slice {i}"})

    req = chat_completions_to_internal(payload)

    async def noop_preprocess(*_args, **_kwargs):
        return False

    first = await prepare_request_policy(
        req,
        username="alice",
        api_key_value="k",
        preprocess_request=noop_preprocess,
        conversation_cache_key=lambda *_a: "p:conv1",
        reasoning_context=lambda *_a: (None, {}),
        log_label="responses.pass1",
    )
    assert first.loop_guard.action == "soft"
    assert first.loop_guard.rule == RULE_REPEATED_REASONING
    assert first.loop_guard.stripped_reasoning_count == 3
    nudge_count_after_first = sum(1 for m in req.messages if m.extensions.get("loop_guard_nudge"))
    assert nudge_count_after_first == 1

    # Second pass with apply_ir_transforms=True must NOT append a second nudge
    # and MUST preserve the cached LoopGuardDecision for routing_details/logging.
    second = await prepare_request_policy(
        req,
        username="alice",
        api_key_value="k",
        preprocess_request=noop_preprocess,
        conversation_cache_key=lambda *_a: "p:conv1",
        reasoning_context=lambda *_a: (None, {}),
        log_label="responses.pass2",
    )
    nudge_count_after_second = sum(1 for m in req.messages if m.extensions.get("loop_guard_nudge"))
    assert nudge_count_after_second == 1
    assert second.loop_guard.action == "soft"
    assert second.loop_guard.rule == RULE_REPEATED_REASONING
    assert second.loop_guard.count == 3
    assert second.loop_guard.stripped_reasoning_count == 3
    details = routing_details_from_policy(second)
    assert details["loop_guard_action"] == "soft"
    assert details["loop_guard_rule"] == RULE_REPEATED_REASONING
    assert details["loop_guard_count"] == 3
    assert details["loop_guard_stripped_reasoning"] == 3


def test_p1_5_responses_two_pass_compat_persists_loop_guard_details(monkeypatch):
    api_key = _setup_user_and_provider("openai", "resp-2p", "qwen-2p")
    set_model_responses_capability(
        "resp-2p",
        "qwen-2p",
        status="unsupported",
        streaming=False,
        streaming_status="unsupported",
        error=RESPONSES_CAPABILITY_PROBE_MARKER,
        expires_at=responses_capability_expiry("unsupported"),
    )

    inp = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Inspect"}]}]
    for i in range(4):
        inp.append({
            "type": "function_call",
            "call_id": f"call_{i}",
            "name": "bash",
            "arguments": '{"command":"cat same.txt"}',
        })
        inp.append({
            "type": "function_call_output",
            "call_id": f"call_{i}",
            "output": "identical result",
        })

    observed_nudges = []

    async def fake_call_nonstream(policy, internal, **_kwargs):
        nudges = [m for m in internal.messages if m.extensions.get("loop_guard_nudge")]
        observed_nudges.append(len(nudges))
        assert policy.loop_guard.action == "soft"
        assert policy.loop_guard.rule == RULE_CONSECUTIVE_TOOL_REPEAT
        return (
            InternalOutputMessage(
                role="assistant",
                text="Switched to a new step.",
                finish_reason="stop",
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            ),
            {"id": "resp-2p", "provider_type": "openai"},
            "resp-2p",
        )

    monkeypatch.setattr(proxy, "_call_nonstream_with_fallbacks", fake_call_nonstream)

    client = TestClient(app)
    resp = client.post(
        "/v1/responses",
        json={
            "model": "resp-2p/qwen-2p",
            "input": inp,
            "tools": [{"type": "function", "name": "bash", "parameters": {"type": "object", "properties": {}}}],
            "stream": False,
        },
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert resp.status_code == 200
    assert observed_nudges == [1]

    logs = list_request_logs(limit=5)
    assert logs
    details = logs[0]["details"]
    assert details["loop_guard_action"] == "soft"
    assert details["loop_guard_rule"] == RULE_CONSECUTIVE_TOOL_REPEAT
    assert details["loop_guard_count"] == 4
    assert details["loop_guard_tool_name"] == "bash"
