"""Regression tests for Batch 1 audit fixes (streaming lifecycle, shielding, S5 close, pool refs)."""

import asyncio
from types import SimpleNamespace

import anyio
import pytest
from starlette.requests import ClientDisconnect

from app.adapters import anthropic_streaming, openai_streaming
from app.core.output import InternalOutputEvent
from app.core.state import TTLDict
from app.core.streaming import iter_output_idle_timeout, stream_internal_output
from app.router import proxy
from app.services import http_pool


@pytest.mark.asyncio
async def test_iter_output_idle_timeout_zero_cascades_aclose_on_early_break():
    closed = False

    async def inner():
        nonlocal closed
        try:
            yield 1
            yield 2
            await asyncio.sleep(10)
        finally:
            closed = True

    wrapped = iter_output_idle_timeout(
        inner(),
        idle_seconds=0,
        is_output=lambda item: True,
        error_factory=lambda idle: TimeoutError(f"idle {idle}"),
    )
    async for item in wrapped:
        assert item == 1
        break
    await wrapped.aclose()
    assert closed is True


@pytest.mark.asyncio
async def test_iter_output_idle_timeout_does_not_hijack_pre_output_attempt_timeout():
    async def inner():
        if False:
            yield None
        raise TimeoutError("fallback attempt timeout after 5s")

    wrapped = iter_output_idle_timeout(
        inner(),
        idle_seconds=0.5,
        is_output=lambda item: True,
        error_factory=lambda idle: TimeoutError(f"upstream stream idle for {idle}s after output started"),
    )
    with pytest.raises(TimeoutError, match="fallback attempt timeout after 5s"):
        async for _ in wrapped:
            pass


@pytest.mark.asyncio
async def test_native_responses_stream_runs_accounting_inside_cancelled_cancel_scope(monkeypatch):
    recorded = []
    stream_closed = False

    async def events():
        nonlocal stream_closed
        try:
            yield b'data: {"type":"response.output_item.done","item":{"type":"message"}}\n\n'
            await asyncio.sleep(10)
        finally:
            stream_closed = True

    monkeypatch.setattr(proxy, "_log_request", lambda *args, **kwargs: recorded.append("log_request"))
    monkeypatch.setattr(proxy, "_record_request_log", lambda **kwargs: recorded.append(kwargs["status"]))
    monkeypatch.setattr(proxy, "_record_success_metrics", lambda *args, **kwargs: recorded.append("metrics"))

    async def run():
        with anyio.CancelScope() as scope:
            agen = proxy._native_responses_stream_with_accounting(
                events(),
                username="alice",
                api_key_value="k",
                model="m",
                provider_id="p",
                requested_model="m",
                policy=None,
                request_body={},
            )
            try:
                async for _frame in agen:
                    scope.cancel()
                    raise ClientDisconnect()
            except ClientDisconnect:
                pass
            finally:
                await agen.aclose()

    await run()
    assert stream_closed is True
    assert recorded == ["log_request", "ok", "metrics"]


@pytest.mark.asyncio
async def test_anthropic_streaming_closes_inner_stream_before_releasing_client(monkeypatch):
    order = []

    class FakeStream:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            order.append("resp_closed")
            return False

        async def aiter_lines(self):
            yield "event: content_block_delta"
            yield 'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}'
            yield ""
            await asyncio.sleep(60)

    class FakeClient:
        def stream(self, *args, **kwargs):
            return FakeStream()

    class FakeSharedClient:
        async def __aenter__(self):
            return FakeClient()

        async def __aexit__(self, exc_type, exc, tb):
            order.append("client_released")
            return False

    monkeypatch.setattr(anthropic_streaming, "shared_client", lambda *args, **kwargs: FakeSharedClient())

    agen = anthropic_streaming.iter_anthropic_output_events(
        provider_info={"id": "anth", "api_base": "https://anth.example", "api_key": "k"},
        messages=[{"role": "user", "content": "hi"}],
        body={},
        max_tokens=16,
        temperature=0.2,
        model="claude-test",
    )
    async for _ in agen:
        break
    await agen.aclose()
    assert order == ["resp_closed", "client_released"]


@pytest.mark.asyncio
async def test_openai_streaming_closes_inner_async_bridge_on_early_break(monkeypatch):
    bridge_closed = False

    async def fake_bridge(_func):
        nonlocal bridge_closed
        try:
            delta = SimpleNamespace(content="hi", reasoning_content=None, role=None, tool_calls=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=None)])
            await asyncio.sleep(60)
        finally:
            bridge_closed = True

    monkeypatch.setattr(openai_streaming, "iter_stream_async", fake_bridge)
    monkeypatch.setattr(openai_streaming, "create_chat_completion_stream", lambda **kwargs: iter(()))

    agen = openai_streaming.iter_openai_chat_output_events(
        model="m", messages=[], provider_id="p", temperature=0.7, max_tokens=16,
    )
    async for ev in agen:
        if ev.kind == "text_delta":
            break
    await agen.aclose()
    assert bridge_closed is True


@pytest.mark.asyncio
async def test_http_pool_acquire_eviction_cancel_does_not_leak_in_use(monkeypatch):
    http_pool._entries.clear()
    try:
        monkeypatch.setattr(http_pool, "_IDLE_TTL_SECONDS", 1.0)
        _, old_key = await http_pool.acquire("https://old.example/v1", 30)
        await http_pool.release(old_key)
        http_pool._entries[old_key].last_used -= 1000.0

        async def slow_aclose(client):
            await asyncio.sleep(10)

        monkeypatch.setattr(http_pool, "_safe_aclose", slow_aclose)

        with anyio.move_on_after(0.02):
            await http_pool.acquire("https://new.example/v1", 30)

        assert http_pool.in_use_count() == 0
    finally:
        http_pool._entries.clear()


@pytest.mark.asyncio
async def test_stream_internal_output_parallel_tools_and_closed_after_output(monkeypatch):
    recorded = {}
    remembered = []
    tool_turns = TTLDict(ttl_seconds=60, max_size=10)
    monkeypatch.setattr("app.core.streaming.increment_global_stats", lambda *args, **kwargs: None)
    monkeypatch.setattr("app.core.streaming.increment_user_usage", lambda *args, **kwargs: None)

    async def parallel_events():
        yield InternalOutputEvent(kind="tool_call_start", tool_index=0, tool_call_id="call_a", name="fn_a")
        yield InternalOutputEvent(kind="tool_call_start", tool_index=1, tool_call_id="call_b", name="fn_b")
        yield InternalOutputEvent(
            kind="tool_call_arguments_delta", tool_index=0, tool_call_id="call_a", name="fn_a", arguments='{"a":1}',
        )
        yield InternalOutputEvent(
            kind="tool_call_arguments_delta", tool_index=1, tool_call_id="call_b", name="fn_b", arguments='{"b":2}',
        )
        yield InternalOutputEvent(kind="tool_call_done", tool_index=0, tool_call_id="call_a", name="fn_a", arguments='{"a":1}')
        yield InternalOutputEvent(kind="tool_call_done", tool_index=1, tool_call_id="call_b", name="fn_b", arguments='{"b":2}')
        yield InternalOutputEvent(kind="message_done", finish_reason="tool_calls")

    async for _ in stream_internal_output(
        events=parallel_events(),
        endpoint="chat_completions",
        model="m",
        username="u",
        api_key_value="k",
        provider_id="p",
        requested_model="m",
        log_request=lambda *args, **kwargs: None,
        record_request_log=lambda **kwargs: recorded.update(kwargs),
        conv_key="conv_parallel",
        remember_reasoning_content=lambda ck, rc, ids: remembered.append((ck, rc, list(ids))),
        tool_only_turns=tool_turns,
    ):
        pass

    assert recorded["streamed_tool_calls"] == [
        {"id": "call_a", "name": "fn_a", "arguments": '{"a":1}'},
        {"id": "call_b", "name": "fn_b", "arguments": '{"b":2}'},
    ]
    assert tool_turns.get("conv_parallel") == 1

    # Now simulate client disconnect right after tool_call_done (before message_done)
    recorded_disconnect = {}

    async def disconnect_events():
        yield InternalOutputEvent(kind="reasoning_delta", reasoning="deep thought")
        yield InternalOutputEvent(kind="tool_call_start", tool_index=0, tool_call_id="call_c", name="fn_c")
        yield InternalOutputEvent(kind="tool_call_done", tool_index=0, tool_call_id="call_c", name="fn_c", arguments='{"c":3}')
        raise ClientDisconnect()

    async for _ in stream_internal_output(
        events=disconnect_events(),
        endpoint="responses",
        model="m",
        username="u",
        api_key_value="k",
        provider_id="p",
        requested_model="m",
        log_request=lambda *args, **kwargs: None,
        record_request_log=lambda **kwargs: recorded_disconnect.update(kwargs),
        conv_key="conv_parallel",
        remember_reasoning_content=lambda ck, rc, ids: remembered.append((ck, rc, list(ids))),
        tool_only_turns=tool_turns,
    ):
        pass

    assert recorded_disconnect["status"] == "ok"
    assert ("conv_parallel", "deep thought", ["call_c"]) in remembered
    assert tool_turns.get("conv_parallel") == 2
