"""Tests for the stateless cross-turn loop guard (Rules 1-3, soft/hard, endpoints, schema)."""

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from app.adapters.responses import native_responses_body
from app.config import default_config, load_config
from app.core import loop_guard as loop_guard_mod
from app.core.loop_guard import (
    RULE_CONSECUTIVE_TOOL_REPEAT,
    RULE_OSCILLATING_TOOL_LOOP,
    RULE_REPEATED_REASONING,
    LoopGuardConfig,
    apply_loop_guard_soft_correction,
    build_loop_guard_hard_break_output,
    evaluate_loop_guard,
)
from app.core.output import InternalOutputEvent, InternalOutputMessage
from app.core import policy as policy_mod
from app.core.policy import inject_reasoning_content, prepare_request_policy
from app.core.settings_schema import SettingsValidationError, schema, validate
from app.core.state import remember_reasoning_content
from app.services.responses_capability import (
    RESPONSES_CAPABILITY_PROBE_MARKER,
    responses_capability_expiry,
)
from app.core.types import (
    InternalMessage,
    InternalRequest,
    InternalTool,
    reasoning_part,
    text_part,
    tool_call_part,
    tool_result_part,
)
from app.database import (
    add_provider,
    add_user,
    add_user_api_key,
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
    # OpenAI / DeepSeek shape with unsigned duplicate reasoning
    msgs = [
        InternalMessage(role="system", parts=[text_part("System prompt prefix.")]),
        InternalMessage(role="user", parts=[text_part("Run check")]),
    ]
    for i in range(4):
        msgs.extend(_tool_turn(f"c{i}", "bash", {"command": "cat a.txt"}, "same", reasoning="same loop thought"))
    req = _make_request(msgs)
    before_oai = ir_to_openai_messages(req.messages)

    decision = evaluate_loop_guard(req.messages)
    assert decision.action == "soft"
    stripped = apply_loop_guard_soft_correction(req, decision, config=LoopGuardConfig(strip_duplicate_reasoning=True))
    assert stripped == 4
    assert decision.stripped_reasoning_count == 4
    assert len(req.tools) == 1
    assert req.tool_choice == "auto"

    after_oai = ir_to_openai_messages(req.messages)
    # Leading system + user prefix messages remain untouched.
    assert after_oai[0] == before_oai[0]
    assert after_oai[1] == before_oai[1]
    assert after_oai[-1]["role"] == "user"
    assert "Gateway Loop Guard" in after_oai[-1]["content"]
    # Duplicate unsigned reasoning removed from matched turns.
    assert all("reasoning_content" not in m for m in after_oai if m["role"] == "assistant")

    # Anthropic signed/redacted thinking MUST NOT be stripped, and nudge merges into trailing user message.
    anth_msgs = [InternalMessage(role="user", parts=[text_part("Check anthropic")])]
    for i in range(4):
        anth_msgs.append(
            InternalMessage(
                role="assistant",
                parts=[
                    reasoning_part("signed loop thought", extensions={"signature": f"sig_{i}"}),
                    tool_call_part(f"tu_{i}", "bash", {"command": "cat a.txt"}, raw_arguments='{"command":"cat a.txt"}'),
                ],
            )
        )
        anth_msgs.append(
            InternalMessage(
                role="tool",
                parts=[tool_result_part(f"tu_{i}", [text_part("same")])],
            )
        )
    anth_req = InternalRequest(endpoint="messages", requested_model="claude-test", target_model="claude-test", messages=anth_msgs, tools=[InternalTool(name="bash")])
    anth_dec = evaluate_loop_guard(anth_req.messages)
    assert anth_dec.action == "soft"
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
    assert logs[0]["status"] == "ok"
    assert details["loop_guard_action"] == "hard"
    assert details["loop_guard_rule"] == RULE_CONSECUTIVE_TOOL_REPEAT
    assert details["upstream_endpoint"] == "gateway_loop_guard"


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
