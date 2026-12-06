import json
from types import SimpleNamespace

import pytest

from app.adapters.anthropic import (
    _anthropic_headers,
    _anthropic_response_to_internal,
    _build_anthropic_request_body,
    anthropic_body_from_internal,
)
from app.adapters.anthropic_streaming import _iter_anthropic_sse_events, iter_anthropic_output_events
from app.adapters.openai import chat_kwargs_from_internal
from app.adapters.openai_streaming import iter_openai_chat_output_events
from app.adapters.output import usage_dict
from app.core.images import _scan, extract_image_data_uris, normalize_image_content
from app.core.output import InternalOutputEvent, InternalOutputMessage, InternalToolCallOutput
from app.core.policy import fix_tool_args
from app.core.tool_leak import parse_leaked_tool_calls
from app.core.types import InternalMessage, InternalPart, InternalRequest, InternalTool
from app.protocols.egress import (
    render_anthropic_message,
    render_anthropic_messages_sse,
    render_chat_completion,
    render_chat_completions_sse,
    render_completion,
    render_responses_error_sse,
    render_responses_sse,
)
from app.protocols.ingress import (
    anthropic_messages_to_internal,
    chat_completions_to_internal,
    completions_to_internal,
    responses_to_internal,
)
from app.protocols.ir import ir_to_anthropic_messages, ir_to_openai_messages
from app.services.lite_llm import compatibility_patch_status


def test_openai_chat_kwargs_strips_anthropic_and_responses_extras():
    req = InternalRequest(
        endpoint="/v1/chat/completions",
        requested_model="gpt-test",
        target_model="gpt-test",
        messages=[InternalMessage(role="user", parts=[InternalPart(kind="text", text="hi")])],
        extra={
            "top_k": 40,
            "stop_sequences": ["DONE"],
            "anthropic_thinking": {"type": "enabled", "budget_tokens": 2048},
            "responses_tool_names": {"a": "ns__a"},
            "top_p": 0.9,
        },
    )
    kwargs = chat_kwargs_from_internal(req)
    assert "top_k" not in kwargs
    assert "stop_sequences" not in kwargs
    assert "anthropic_thinking" not in kwargs
    assert "responses_tool_names" not in kwargs
    assert kwargs["top_p"] == 0.9


@pytest.mark.asyncio
async def test_openai_streaming_splits_colliding_index_and_extracts_detail_usage(monkeypatch):
    def _chunk(tool_calls=None, finish_reason=None, usage=None):
        delta = SimpleNamespace(role=None, content=None, reasoning_content=None, tool_calls=tool_calls)
        choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
        return SimpleNamespace(choices=[choice], usage=usage)

    chunks = [
        _chunk(tool_calls=[SimpleNamespace(index=0, id="call_a", type="function", function=SimpleNamespace(name="first", arguments='{"x":1}'))]),
        _chunk(tool_calls=[SimpleNamespace(index=0, id="call_b", type="function", function=SimpleNamespace(name="second", arguments="{"))]),
        _chunk(tool_calls=[SimpleNamespace(index=0, id="", type="function", function=SimpleNamespace(name="", arguments='"y":2}'))]),
        _chunk(
            finish_reason=None,
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                prompt_cache_hit_tokens=0,
                prompt_cache_miss_tokens=0,
                prompt_tokens_details={"cached_tokens": 4},
                completion_tokens_details={"reasoning_tokens": 2},
            ),
        ),
    ]

    def _fake_stream(**_kwargs):
        return iter(chunks)

    monkeypatch.setattr("app.adapters.openai_streaming.create_chat_completion_stream", _fake_stream)
    events = [
        ev
        async for ev in iter_openai_chat_output_events(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            provider_id="p",
            temperature=0.7,
            max_tokens=100,
        )
    ]
    done_calls = [ev for ev in events if ev.kind == "tool_call_done"]
    assert len(done_calls) == 2
    assert [tc.name for tc in done_calls] == ["first", "second"]
    assert done_calls[0].tool_index == 0
    assert done_calls[1].tool_index == 1
    assert done_calls[0].arguments == '{"x":1}'
    assert done_calls[1].arguments == '{"y":2}'

    usage_events = [ev for ev in events if ev.kind == "usage"]
    assert usage_events[0].usage["prompt_cache_hit_tokens"] == 4
    assert usage_events[0].usage["reasoning_tokens"] == 2

    msg_done = [ev for ev in events if ev.kind == "message_done"][-1]
    assert msg_done.finish_reason == "tool_calls"


def test_output_usage_dict_extracts_nested_token_details():
    resp = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=12,
            completion_tokens=8,
            total_tokens=20,
            prompt_cache_hit_tokens=0,
            prompt_cache_miss_tokens=0,
            prompt_tokens_details={"cached_tokens": 6},
            completion_tokens_details={"reasoning_tokens": 3},
        )
    )
    parsed = usage_dict(resp)
    assert parsed["prompt_cache_hit_tokens"] == 6
    assert parsed["reasoning_tokens"] == 3


def test_anthropic_request_body_tools_tool_choice_headers_and_usage():
    body = _build_anthropic_request_body(
        {"provider_options": {"thinking": "enabled"}},
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        {
            "tools": [
                {"type": "web_search_20250305", "name": "web_search"},
                {
                    "name": "lookup",
                    "description": "d",
                    "input_schema": {"type": "object", "properties": {}},
                    "cache_control": {"type": "ephemeral"},
                },
            ],
            "tool_choice": "required",
        },
        4096,
        0.7,
        "claude-sonnet-4-6",
        tool_format="native_strip_type",
    )
    assert body["tools"][0] == {"type": "web_search_20250305", "name": "web_search"}
    assert body["tools"][1]["cache_control"] == {"type": "ephemeral"}
    assert body["tool_choice"] == {"type": "any"}
    assert "thinking" not in body  # Forced tool_choice cannot pair with enabled thinking

    headers = _anthropic_headers({"api_key": "k", "upstream_headers": {"anthropic-beta": "prompt-caching-2024-07-31"}})
    assert headers["anthropic-beta"] == "prompt-caching-2024-07-31"

    msg = _anthropic_response_to_internal({
        "content": [
            {"type": "redacted_thinking", "data": "opaque_123"},
            {"type": "text", "text": "ok"},
        ],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_input_tokens": 20,
            "cache_creation_input_tokens": 4,
        },
    })
    assert msg.redacted_thinking == ["opaque_123"]
    assert msg.usage["input_tokens"] == 10
    assert msg.usage["prompt_tokens"] == 34
    assert msg.usage["total_tokens"] == 39

    req = anthropic_messages_to_internal({
        "model": "claude-test",
        "messages": [{"role": "user", "content": "hi"}],
        "stop_sequences": ["STOP"],
        "thinking": {"type": "enabled", "budget_tokens": 2048},
    })
    assert req.extra["stop"] == ["STOP"]
    assert req.temperature is None
    _, mapped_body = anthropic_body_from_internal(req)
    assert mapped_body["stop_sequences"] == ["STOP"]
    assert mapped_body["anthropic_thinking"] == {"type": "enabled", "budget_tokens": 2048}


@pytest.mark.asyncio
async def test_anthropic_sse_blank_event_reset_and_stream_redacted_and_initial_tool_input(monkeypatch):
    async def _lines():
        yield "event: stale_event"
        yield ""
        yield 'data: {"type":"ping"}'
        yield ""

    parsed = [ev async for ev in _iter_anthropic_sse_events(_lines())]
    assert parsed == [("", '{"type":"ping"}')]

    class _FakeStreamResp:
        status_code = 200

        async def aiter_lines(self):
            lines = [
                "event: message_start",
                'data: {"type":"message_start","message":{"usage":{"input_tokens":15,"cache_read_input_tokens":5}}}',
                "",
                "event: content_block_start",
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"sec"}}',
                "",
                "event: content_block_stop",
                'data: {"type":"content_block_stop","index":0}',
                "",
                "event: content_block_start",
                'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"ping","input":{"host":"localhost"}}}',
                "",
                "event: content_block_stop",
                'data: {"type":"content_block_stop","index":1}',
                "",
                "event: message_stop",
                'data: {"type":"message_stop"}',
                "",
            ]
            for line in lines:
                yield line

    class _FakeClientCtx:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, *args, **kwargs):
            resp = _FakeStreamResp()

            class _StreamCtx:
                async def __aenter__(self_inner):
                    return resp

                async def __aexit__(self_inner, *args):
                    return False

            return _StreamCtx()

    monkeypatch.setattr("app.adapters.anthropic_streaming.shared_client", lambda *_a, **_kw: _FakeClientCtx())

    events = [
        ev
        async for ev in iter_anthropic_output_events(
            provider_info={"api_base": "http://127.0.0.1:9999", "api_key": "k"},
            messages=[{"role": "user", "content": [{"type": "text", "text": "go"}]}],
            body={},
            max_tokens=100,
            temperature=None,
            model="claude-test",
        )
    ]
    assert any(ev.kind == "redacted_thinking" and ev.redacted_thinking_data == "sec" for ev in events)
    arg_deltas = [ev for ev in events if ev.kind == "tool_call_arguments_delta"]
    assert arg_deltas[0].arguments == '{"host": "localhost"}'
    usages = [ev for ev in events if ev.kind == "usage"]
    assert len(usages) == 1
    assert usages[0].usage["input_tokens"] == 15
    assert usages[0].usage["prompt_cache_hit_tokens"] == 5


def test_core_guards_tool_leak_images_fix_args_and_litellm():
    # NaN / wrong JSON type rejected cleanly
    assert parse_leaked_tool_calls(
        "<tool_call><function=fn><parameter=x>NaN</parameter></function></tool_call>",
        tools=[InternalTool(name="fn", parameters={"type": "object", "properties": {"x": {"type": "number"}}})],
    ) is None
    assert parse_leaked_tool_calls(
        "<tool_call><function=fn><parameter=obj>[1, 2]</parameter></function></tool_call>",
        tools=[InternalTool(name="fn", parameters={"type": "object", "properties": {"obj": {"type": "object"}}})],
    ) is None

    # Duplicate verified data URI both stripped cleanly without counting as unverified
    import struct
    import zlib
    import base64

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + _chunk(b"tEXt", b"pad\x00" + b"x" * 60)
        + _chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
        + _chunk(b"IEND", b"")
    )
    b64 = base64.b64encode(png_bytes).decode("ascii")
    assert len(b64) >= 100
    uri = f"data:image/png;base64,{b64}"
    text = f"one {uri} two {uri}"
    verified, strip_spans, candidates = _scan(text)
    assert len(verified) == 1
    assert len(strip_spans) == 2
    assert len(candidates) == 2
    msgs = normalize_image_content([{"role": "user", "content": text}])
    assert msgs[0]["content"][0] == {"type": "text", "text": "one  two"}
    assert len([p for p in msgs[0]["content"] if p["type"] == "image_url"]) == 1
    assert len(extract_image_data_uris(text)) == 1

    # fix_tool_args must not clobber string literals containing "undefined" inside parsed dicts
    req_with_dict_args = InternalRequest(
        endpoint="/v1/chat/completions",
        requested_model="gpt-test",
        target_model="gpt-test",
        messages=[
            InternalMessage(
                role="assistant",
                parts=[
                    InternalPart(
                        kind="tool_call",
                        tool_call_id="c1",
                        name="f",
                        arguments={"note": "check undefined behavior"},
                        raw_arguments=None,
                    )
                ],
            )
        ],
    )
    assert fix_tool_args(req_with_dict_args) == 0
    assert req_with_dict_args.messages[0].parts[0].arguments["note"] == "check undefined behavior"

    # lite_llm compatibility status
    status = compatibility_patch_status()
    assert status == {"fields": True, "converter": True}

    # InternalRequest.anthropic_tools keeps built-ins + cache_control
    req = InternalRequest(
        endpoint="/v1/messages",
        requested_model="claude",
        target_model="claude",
        tools=[InternalTool(name="x", description="d", parameters={"type": "object"}, raw={"name": "x", "cache_control": {"type": "ephemeral"}})],
    )
    assert req.anthropic_tools()[0]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.asyncio
async def test_protocols_ir_ingress_egress_fixes():
    # Namespace collision qualification only for colliding short name
    req = responses_to_internal({
        "model": "gpt-test",
        "input": "hi",
        "text": {"format": {"type": "json_object"}},
        "tools": [
            {"type": "namespace", "name": "s1", "tools": [{"type": "function", "name": "dup", "parameters": {"type": "object", "properties": {}}}]},
            {"type": "namespace", "name": "s2", "tools": [{"type": "function", "name": "dup", "parameters": {"type": "object", "properties": {}}}]},
            {"type": "namespace", "name": "s3", "tools": [{"type": "function", "name": "uniq", "parameters": {"type": "object", "properties": {}}}]},
        ],
    })
    assert [t.name for t in req.tools] == ["s1__dup", "s2__dup", "uniq"]
    assert req.extra["response_format"] == {"type": "json_object"}

    # Completions excludes unsupported fields
    comp_req = completions_to_internal({"model": "m", "prompt": "hi", "suffix": "!", "echo": True, "logprobs": 2})
    assert "suffix" not in comp_req.extra
    assert "echo" not in comp_req.extra
    assert "logprobs" not in comp_req.extra

    # ir_to_openai_messages preserves assistant->tool adjacency when tool_result has an image
    ir_msgs = ir_to_openai_messages([
        InternalMessage(
            role="assistant",
            parts=[InternalPart(kind="tool_call", tool_call_id="c1", name="snap", raw_arguments="{}", arguments={})],
        ),
        InternalMessage(
            role="tool",
            parts=[InternalPart(kind="tool_result", tool_call_id="c1", parts=[InternalPart(kind="text", text="ok"), InternalPart(kind="image", source={"type": "url", "url": "https://ex/a.png"})])],
        ),
    ])
    assert [m["role"] for m in ir_msgs] == ["assistant", "tool", "user"]
    assert ir_msgs[0]["tool_calls"][0]["id"] == "c1"
    assert ir_msgs[1]["tool_call_id"] == "c1"
    assert ir_msgs[1]["content"] == "ok"

    # ir_to_anthropic_messages coalesces consecutive user/tool_result turns
    anth_msgs, _ = ir_to_anthropic_messages([
        InternalMessage(role="tool", parts=[InternalPart(kind="tool_result", tool_call_id="c1", parts=[InternalPart(kind="text", text="r1")])]),
        InternalMessage(role="user", parts=[InternalPart(kind="text", text="follow up")]),
    ])
    assert len(anth_msgs) == 1
    assert [b["type"] for b in anth_msgs[0]["content"]] == ["tool_result", "text"]

    # render_chat_completions_sse picks up late tool name & sets finish_reason=tool_calls
    async def _late_tool_events():
        yield InternalOutputEvent(kind="tool_call_start", tool_index=0, tool_call_id="", call_id="call_synth", name="")
        yield InternalOutputEvent(kind="tool_call_arguments_delta", tool_index=0, tool_call_id="call_real", name="search", arguments_delta='{"q":1}')
        yield InternalOutputEvent(kind="message_done", finish_reason="stop")

    frames = [f async for f in render_chat_completions_sse(_late_tool_events(), model="m")]
    payloads = [json.loads(f.removeprefix("data: ").strip()) for f in frames if f.startswith("data: {")]
    assert any(p["choices"][0]["delta"].get("tool_calls", [{}])[0].get("function", {}).get("name") == "search" for p in payloads)
    assert payloads[-1]["choices"][0]["finish_reason"] == "tool_calls"

    # render_completion uses object="text_completion"
    rendered_comp = render_completion(InternalOutputMessage(role="assistant", text="hi", finish_reason="stop"), model="m")
    assert rendered_comp["object"] == "text_completion"

    # render_anthropic_message includes redacted_thinking & tool_use
    rendered_anth = render_anthropic_message(
        InternalOutputMessage(
            role="assistant",
            redacted_thinking=["sec_blob"],
            tool_calls=[InternalToolCallOutput(id="", name="fn", arguments="[1]")],
            finish_reason="stop",
        ),
        model="claude",
    )
    assert rendered_anth["content"][0] == {"type": "redacted_thinking", "data": "sec_blob"}
    assert rendered_anth["content"][1]["id"].startswith("toolu_")
    assert rendered_anth["content"][1]["input"] == {"value": [1]}
    assert rendered_anth["stop_reason"] == "tool_use"

    # render_responses_sse monotonic sequence_number & unwrapping
    async def _resp_events():
        yield InternalOutputEvent(kind="message_start")
        yield InternalOutputEvent(kind="tool_call_start", tool_index=0, tool_call_id="fc_1", call_id="call_1", name="s1__dup")
        yield InternalOutputEvent(kind="tool_call_arguments_delta", tool_index=0, tool_call_id="fc_1", call_id="call_1", name="s1__dup", arguments_delta="{}")
        yield InternalOutputEvent(kind="tool_call_done", tool_index=0, tool_call_id="fc_1", call_id="call_1", name="s1__dup", arguments="{}")
        yield InternalOutputEvent(kind="message_done", finish_reason="tool_calls")

    resp_frames = [
        json.loads(f.split("data: ", 1)[1])
        async for f in render_responses_sse(_resp_events(), model="m", extra={"responses_namespace_tools": {"s1__dup": {"namespace": "s1", "name": "dup"}}})
        if f.startswith("data: {")
    ]
    seqs = [p["sequence_number"] for p in resp_frames if "sequence_number" in p]
    assert seqs == list(range(len(seqs)))
    done_ev = next(p for p in resp_frames if p.get("type") == "response.function_call_arguments.done")
    assert done_ev["name"] == "dup"
    assert render_chat_completion(InternalOutputMessage(role="assistant", text="ok"), model="m")["choices"][0]["message"]["content"] == "ok"
