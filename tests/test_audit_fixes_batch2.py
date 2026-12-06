"""Regression tests for Batch 2 audit fixes (native Responses, error mapping, policy)."""

import asyncio
import gzip
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.adapters import anthropic_streaming, responses as responses_adapter
from app.adapters.anthropic import _http_exception_from_upstream
from app.config import load_config
from app.core.model_capabilities import resolve_request_capabilities
from app.core.output import InternalOutputEvent
from app.core.policy import apply_fallback_policy
from app.core.state import TTLDict
from app.core.text import error_detail_for_log
from app.database import (
    add_fallback_policy,
    add_provider,
    add_user,
    add_user_api_key,
    get_model_responses_capability,
    init_db,
    set_model_capabilities,
    set_model_responses_capability,
)
from app.protocols.ingress import responses_to_internal
from app.router import proxy
from app.services.responses_capability import RESPONSES_CAPABILITY_PROBE_MARKER
from app.services.routing_targets import classify_upstream_error, upstream_status_code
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
        "defaults": {"tool_only_limit": 0},
    }
    config.save()
    db_mod._initialized = False
    init_db(db_path)
    yield
    db_mod._initialized = False


@pytest.mark.asyncio
async def test_wait_for_native_response_output_preserves_pre_output_frames():
    async def events():
        yield b'data: {"type":"response.created","response":{"id":"resp_1"}}\n\n'
        yield b'data: {"type":"response.in_progress","response":{"id":"resp_1"}}\n\n'
        yield b'data: {"type":"response.output_text.delta","delta":"hello"}\n\n'

    first = await proxy._wait_for_native_response_output(events())
    assert b'"response.created"' in first
    assert b'"response.in_progress"' in first
    assert b'"response.output_text.delta"' in first


@pytest.mark.asyncio
async def test_stream_native_response_decompresses_gzip_stream(monkeypatch):
    sse_bytes = (
        b'data: {"type":"response.created","response":{"id":"resp_gz"}}\n\n'
        b'data: {"type":"response.output_text.delta","delta":"ok"}\n\n'
        b'data: {"type":"response.completed","response":{"id":"resp_gz","output":[{"type":"message"}]}}\n\n'
    )
    seen_headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream", "Content-Encoding": "gzip"},
            content=gzip.compress(sse_bytes),
        )

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)

    class FakeShared:
        async def __aenter__(self):
            return client

        async def __aexit__(self, exc_type, exc, tb):
            await client.aclose()
            return False

    monkeypatch.setattr(responses_adapter, "shared_client", lambda *args, **kwargs: FakeShared())
    internal = responses_to_internal({"model": "gpt-test", "input": "hi", "stream": True})
    provider = {"id": "p", "api_base": "https://api.example.com/v1", "api_key": "k"}

    chunks = [chunk async for chunk in responses_adapter.stream_native_response(provider, internal)]
    joined = b"".join(chunks)
    assert seen_headers.get("accept-encoding") == "identity"
    assert b'"response.created"' in joined
    assert b'"response.output_text.delta"' in joined


@pytest.mark.asyncio
async def test_native_429_does_not_ban_tools_and_honors_attempt_timeout(monkeypatch):
    add_provider({
        "id": "p1",
        "name": "P1",
        "provider_type": "openai",
        "api_base": "https://p1.invalid/v1",
        "api_key": "key",
        "models": [{"id": "m1"}],
    })
    add_provider({
        "id": "p2",
        "name": "P2",
        "provider_type": "openai",
        "api_base": "https://p2.invalid/v1",
        "api_key": "key",
        "models": [{"id": "m2"}],
    })
    set_model_responses_capability(
        "p1", "m1", status="supported", error=RESPONSES_CAPABILITY_PROBE_MARKER, expires_at="2999-01-01T00:00:00+00:00",
    )
    set_model_responses_capability(
        "p2", "m2", status="supported", error=RESPONSES_CAPABILITY_PROBE_MARKER, expires_at="2999-01-01T00:00:00+00:00",
    )

    # First: 429 on tool-bearing request must NOT record tool-shape unsupported
    req = httpx.Request("POST", "https://p1.invalid/v1/responses")

    async def rate_limited_post(provider, internal):
        raise httpx.HTTPStatusError("429", request=req, response=httpx.Response(429, text="slow down", request=req))

    monkeypatch.setattr(proxy, "post_native_response", rate_limited_post)
    internal = responses_to_internal({
        "model": "m1",
        "input": "call tool",
        "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}],
    })
    internal.provider_id = "p1"
    with pytest.raises(httpx.HTTPStatusError):
        await proxy._native_response_with_fallbacks(internal, stream=False, required_tool_types=set())

    cap = get_model_responses_capability("p1", "m1")
    assert cap.get("responses_tools_status") != "unsupported"

    # Second: fallback attempt_timeout switches from hung primary to fallback
    set_model_responses_capability(
        "p1", "m1", status="supported", error=RESPONSES_CAPABILITY_PROBE_MARKER, expires_at="2999-01-01T00:00:00+00:00",
    )
    add_fallback_policy({
        "id": "fb-native",
        "name": "Native Timeout Fallback",
        "enabled": True,
        "match_provider": "p1",
        "match_model": "m1",
        "triggers": {"timeout": True},
        "chain": ["p2/m2"],
        "attempt_timeout": 5,
    })

    # Make anyio.fail_after trigger immediately for primary without waiting 5s
    async def fake_post(provider, attempt):
        if provider["id"] == "p1":
            raise TimeoutError("slow")
        return {"object": "response", "id": "resp_fb", "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]}

    monkeypatch.setattr(proxy, "post_native_response", fake_post)
    resp, target, pid, attempts = await proxy._native_response_with_fallbacks(
        internal, stream=False, required_tool_types=set(),
    )
    assert resp["id"] == "resp_fb"
    assert pid == "p2"


@pytest.mark.asyncio
async def test_native_stream_probe_marker_deltaless_completion_and_error_logging(monkeypatch):
    add_provider({
        "id": "p-stream",
        "name": "PS",
        "provider_type": "openai",
        "api_base": "https://ps.invalid/v1",
        "api_key": "k",
        "models": [{"id": "m-stream"}],
    })
    recorded = {}
    monkeypatch.setattr(proxy, "_log_request", lambda *args, **kwargs: None)
    monkeypatch.setattr(proxy, "_record_request_log", lambda **kwargs: recorded.update(kwargs))
    monkeypatch.setattr(proxy, "_record_success_metrics", lambda *args, **kwargs: None)

    async def deltaless_events():
        yield b'data: {"type":"response.created","response":{"id":"resp_dl"}}\n\n'
        yield b'data: {"type":"response.completed","response":{"id":"resp_dl","output":[{"type":"message","content":[{"type":"output_text","text":"done"}]}],"usage":{"total_tokens":5}}}\n\n'

    frames = [
        frame async for frame in proxy._native_responses_stream_with_accounting(
            deltaless_events(),
            username="u",
            api_key_value="k",
            model="m-stream",
            provider_id="p-stream",
            requested_model="m-stream",
            policy=None,
            request_body={"tools": [{"type": "function", "name": "f"}]},
        )
    ]
    assert len(frames) == 2
    assert recorded["status"] == "ok"
    cap = get_model_responses_capability("p-stream", "m-stream")
    assert cap["responses_error"] == RESPONSES_CAPABILITY_PROBE_MARKER
    assert cap["responses_tools_status"] == "supported"

    # Mid-stream error logs terminal_error and returns cleanly after response.failed
    recorded_err = {}
    monkeypatch.setattr(proxy, "_record_request_log", lambda **kwargs: recorded_err.update(kwargs))

    async def failing_events():
        yield b'data: {"type":"response.output_text.delta","delta":"hi"}\n\n'
        raise RuntimeError("boom mid stream")

    err_frames = [
        frame async for frame in proxy._native_responses_stream_with_accounting(
            failing_events(),
            username="u",
            api_key_value="k",
            model="m-stream",
            provider_id="p-stream",
            requested_model="m-stream",
            policy=None,
            request_body={},
        )
    ]
    assert b'"response.failed"' in err_frames[-1]
    assert "boom mid stream" in recorded_err["error_message"]


@pytest.mark.asyncio
async def test_anthropic_401_not_retried_and_preserves_raw_error_for_log(monkeypatch):
    exc = _http_exception_from_upstream(401, "invalid api key sk-secret-123")
    assert exc.status_code == 502
    assert upstream_status_code(exc) == 401
    assert classify_upstream_error(exc) == "http_4xx"
    assert "invalid api key" in error_detail_for_log(exc)

    attempts = 0

    async def fake_once(**kwargs):
        nonlocal attempts
        attempts += 1
        if False:
            yield None
        raise _http_exception_from_upstream(401, "bad key")

    class FakeShared:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, exc_type, exc_val, tb):
            return False

    monkeypatch.setattr(anthropic_streaming, "_iter_anthropic_stream_once", fake_once)
    monkeypatch.setattr(anthropic_streaming, "shared_client", lambda *args, **kwargs: FakeShared())

    with pytest.raises(HTTPException) as raised:
        async for _ in anthropic_streaming.iter_anthropic_output_events(
            provider_info={"id": "anth", "api_base": "https://anth.invalid", "api_key": "k", "retry_count": 3, "retry_backoff": 0},
            messages=[{"role": "user", "content": "hi"}],
            body={},
            max_tokens=16,
            temperature=0.5,
            model="claude-test",
        ):
            pass
    assert attempts == 1
    assert upstream_status_code(raised.value) == 401


def test_classify_upstream_error_status_before_timeout_text_and_protocol_error():
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    err400 = httpx.HTTPStatusError(
        "Bad request: invalid timeout parameter",
        request=req,
        response=httpx.Response(400, text="invalid timeout parameter", request=req),
    )
    assert classify_upstream_error(err400) == "http_4xx"
    assert classify_upstream_error(httpx.RemoteProtocolError("peer closed")) == "connection_error"
    assert classify_upstream_error(httpx.ProxyError("proxy failed")) == "connection_error"


def test_log_upstream_http_exception_failure_records_fail_and_attempted_target(monkeypatch):
    logged = {}
    recorded = {}
    monkeypatch.setattr(proxy, "_log_request", lambda *args, **kwargs: logged.update({"model": args[2], "provider": args[3], "details": kwargs.get("details")}))
    monkeypatch.setattr(proxy, "_record_request_log", lambda **kwargs: recorded.update(kwargs))
    monkeypatch.setattr(proxy, "increment_global_stats", lambda *args, **kwargs: None)
    monkeypatch.setattr(proxy, "increment_user_usage", lambda *args, **kwargs: None)

    exc = HTTPException(status_code=429, detail="rate limited")
    proxy._attach_request_details(exc, attempted_model="fb-model", attempted_provider="fb-prov")
    proxy._log_upstream_http_exception_failure(
        "messages",
        exc,
        username="alice",
        api_key_value="k",
        requested_model="req-model",
        model="prim-model",
        provider_id="prim-prov",
        body={},
    )
    assert recorded["status"] == "fail"
    assert recorded["final_model"] == "fb-model"
    assert recorded["final_provider"] == "fb-prov"
    assert logged["model"] == "fb-model"


def test_apply_fallback_policy_skips_empty_chain():
    add_fallback_policy({
        "id": "empty-first",
        "name": "Empty",
        "enabled": True,
        "match_provider": "p1",
        "match_model": "m1",
        "triggers": {"http_5xx": True},
        "chain": [],
    })
    add_fallback_policy({
        "id": "valid-second",
        "name": "Valid",
        "enabled": True,
        "match_provider": "",
        "match_model": "*",
        "triggers": {"http_5xx": True},
        "chain": ["p2/m2"],
    })
    decision = apply_fallback_policy("p1", "m1", "http_5xx")
    assert decision.matched is True
    assert decision.policy_id == "valid-second"


def test_resolve_request_capabilities_unqualified_model_uses_find_provider():
    add_provider({
        "id": "local",
        "name": "Local",
        "provider_type": "openai",
        "api_base": "http://127.0.0.1:8080/v1",
        "api_key": "k",
        "models": [{"id": "unqualified-custom"}],
    })
    set_model_capabilities("local/unqualified-custom", {"supports_reasoning": True, "context_window": 131072})
    caps = resolve_request_capabilities("unqualified-custom", "")
    assert caps.get("supports_reasoning") is True
    assert caps.get("context_window") == 131072


def test_ttl_dict_increment_drops_expired_entry():
    d = TTLDict(ttl_seconds=10, max_size=10)
    assert d.increment("k") == 1
    d._timestamps["k"] -= 100
    assert d.increment("k") == 1


def test_messages_endpoint_wires_tool_only_limit(monkeypatch):
    add_provider({
        "id": "anth-tol",
        "name": "Anth",
        "provider_type": "anthropic",
        "api_base": "https://anth.invalid",
        "api_key": "k",
        "models": [{"id": "claude-tol"}],
    })
    add_user({"username": "u_tol", "display_name": "U"})
    api_key = add_user_api_key("u_tol", "k", ["*"])["key"]
    load_config().patch("defaults", {"tool_only_limit": 2})

    seen_tools = []

    async def fake_nonstream(policy, internal, **kwargs):
        seen_tools.append(len(internal.tools))
        return (
            SimpleNamespace(
                role="assistant",
                text="",
                reasoning="",
                reasoning_signature="",
                tool_calls=[SimpleNamespace(id="t1", call_id="t1", name="run", arguments="{}")],
                finish_reason="tool_calls",
                usage={"total_tokens": 5, "input_tokens": 2, "output_tokens": 3},
                request_details={},
            ),
            {"id": "anth-tol", "provider_type": "anthropic"},
            "anth-tol",
        )

    monkeypatch.setattr(proxy, "_call_nonstream_with_fallbacks", fake_nonstream)
    client = TestClient(app)
    payload = {
        "model": "anth-tol/claude-tol",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t0", "name": "run", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0", "content": "ok"}]},
        ],
        "tools": [{"name": "run", "description": "run", "input_schema": {"type": "object", "properties": {}}}],
        "max_tokens": 64,
    }
    headers = {"Authorization": f"Bearer {api_key}"}
    assert client.post("/v1/messages", json=payload, headers=headers).status_code == 200
    assert client.post("/v1/messages", json=payload, headers=headers).status_code == 200
    assert client.post("/v1/messages", json=payload, headers=headers).status_code == 200
    assert seen_tools == [1, 1, 0]
