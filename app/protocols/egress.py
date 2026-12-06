import json
import time
import uuid
from typing import Any

from app.adapters.output import tool_arguments_to_input
from app.core.output import InternalOutputEvent, InternalOutputMessage, InternalToolCallOutput
from app.protocols.ingress import custom_tool_input_from_arguments
from app.services.logger import get_logger
from app.adapters.imagegen import ImageGenerationResult
from app.config import get_default
from app.core.image_bridge import GATEWAY_IMAGE_DISPLAY_CALL_PREFIX
from app.core.image_orchestration import generated_image_asset_manifest
from app.core.image_results import image_preview_data_uri


_app_log = get_logger("app")
_tool_log = get_logger("tool_calls")


def render_responses_image_generation(results: list[ImageGenerationResult], *, model: str,
                                      previous_response_id: str | None = None,
                                      tool: dict | None = None) -> dict:
    def result_base64(result: ImageGenerationResult) -> str:
        """Return the Responses API image result without a data-URI prefix.

        Responses' image_generation_call.result is documented as base64 data.
        The images endpoint can still expose a data URI, but forwarding that
        wrapper through a Responses stream makes strict Codex clients abort.
        """
        value = result.data_uri or ""
        if value.startswith("data:") and "," in value:
            return value.split(",", 1)[1]
        return value

    output = []
    for result in results:
        item = {"type": "image_generation_call", "id": f"ig_{uuid.uuid4().hex}",
                "status": "completed", "result": result_base64(result),
                "output_format": result.output_format or result.mime_type.removeprefix("image/"),}
        if result.revised_prompt:
            item["revised_prompt"] = result.revised_prompt
        if result.size:
            item["size"] = result.size
        output.append(item)
    now = int(time.time())
    # Keep the bridge response shaped like a normal Responses response.  Codex
    # reads the lifecycle metadata as well as output_item.done; a minimal
    # response is accepted by the OpenAI SDK but can be discarded by stricter
    # Codex clients before it reaches the conversation renderer.
    return {
        "id": f"resp_{uuid.uuid4().hex}", "object": "response", "created_at": now,
        "completed_at": now, "status": "completed", "background": False,
        "error": None, "incomplete_details": None, "model": model,
        "previous_response_id": previous_response_id or None, "output": output,
        "parallel_tool_calls": True, "tool_choice": "auto",
        "tools": [tool] if isinstance(tool, dict) else [],
        "text": {"format": {"type": "text"}, "verbosity": "medium"},
        "store": False,
        "tool_usage": {"image_gen": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}},
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    }


async def render_responses_image_generation_sse(results: list[ImageGenerationResult], *, model: str,
                                                previous_response_id: str | None = None,
                                                tool: dict | None = None):
    response = render_responses_image_generation(results, model=model,
                                                 previous_response_id=previous_response_id,
                                                 tool=tool)
    initial = {**response, "status": "in_progress", "output": []}
    def frame(payload: dict) -> str:
        # Sub2API forwards data-only Responses SSE frames. Keep the event
        # discriminator in the JSON payload and do not add gateway-specific
        # SSE fields.
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    # The image upstream contract used by Sub2API does not require synthetic
    # lifecycle frames before the completed output item. Keep these standard
    # response lifecycle frames only; the image-specific result is emitted by
    # output_item.done below.
    yield frame({'type': 'response.created', 'response': initial})
    yield frame({'type': 'response.in_progress', 'response': initial})
    for index, item in enumerate(response["output"]):
        # This is the authoritative image event consumed by Sub2API and
        # Codex-compatible clients.
        yield frame({'type': 'response.output_item.done', 'output_index': index, 'item': item})
    # Sub2API's Codex Responses bridge preserves the completed image item in
    # both output_item.done and the terminal response snapshot. Its dedicated
    # /images adapter accepts an empty terminal output, but that is a different
    # protocol boundary; using that shape here makes Codex discard the turn.
    yield frame({'type': 'response.completed', 'response': response})
    yield "data: [DONE]\n\n"


def _anthropic_stop_reason(finish_reason: str) -> str:
    return {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}.get(
        finish_reason, "end_turn")


def _openai_usage_payload(usage: dict) -> dict:
    prompt = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
    completion = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
    payload = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": int(usage.get("total_tokens", prompt + completion) or (prompt + completion)),
    }
    prompt_details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    cached = int(
        usage.get("prompt_cache_hit_tokens")
        or usage.get("cache_read_input_tokens")
        or prompt_details.get("cached_tokens")
        or 0
    )
    if cached:
        payload["prompt_tokens_details"] = {"cached_tokens": cached}
    completion_details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
    reasoning = int(usage.get("reasoning_tokens") or completion_details.get("reasoning_tokens") or 0)
    if reasoning:
        payload["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return payload


def _chat_usage_chunk(chat_id: str, model: str, usage: dict) -> str:
    return f"data: {json.dumps({'id': chat_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model, 'choices': [], 'usage': usage}, ensure_ascii=False)}\n\n"


async def render_chat_completions_sse(events, *, model: str, include_usage: bool = False):
    chat_id = f"chatcmpl-{uuid.uuid4().hex}"
    has_text = False
    accumulated_reasoning = ""
    text_chars = 0
    tool_calls = set()
    tool_headers = set()
    usage_payload: dict | None = None

    _app_log.debug("[egress_chat_stream] START model=%s chat_id=%s", model, chat_id)

    async for event in events:
        if event.kind == "reasoning_delta":
            accumulated_reasoning += event.reasoning
            delta = {"reasoning_content": event.reasoning}
        elif event.kind == "text_delta":
            has_text = True
            text_chars += len(event.text)
            delta = {"content": event.text}
        elif event.kind == "message_start" and event.role:
            delta = {"role": event.role}
        elif event.kind == "tool_call_start":
            tool_calls.add(event.tool_index)
            if event.tool_call_id or event.name:
                tool_headers.add(event.tool_index)
            _tool_log.debug("[egress_chat_stream] tool_start index=%d id=%s name=%s", event.tool_index, event.tool_call_id, event.name)
            delta = {
                "tool_calls": [{
                    "index": event.tool_index,
                    "id": event.tool_call_id,
                    "type": "function",
                    "function": {"name": event.name, "arguments": ""},
                }]
            }
        elif event.kind == "tool_call_arguments_delta":
            header = event.tool_index not in tool_headers and bool(event.tool_call_id or event.name)
            tool_calls.add(event.tool_index)
            if header:
                tool_headers.add(event.tool_index)
            call = {
                "index": event.tool_index,
                "function": {"arguments": event.arguments_delta},
            }
            if header:
                call.update({
                    "id": event.tool_call_id,
                    "type": "function",
                    "function": {"name": event.name, "arguments": event.arguments_delta},
                })
            delta = {"tool_calls": [call]}
        elif event.kind == "usage":
            if event.usage:
                usage_payload = _openai_usage_payload(event.usage)
            continue
        elif event.kind == "message_done":
            done_reason = event.finish_reason or "stop"
            if done_reason == "stop" and tool_calls:
                done_reason = "tool_calls"
            yield _chat_chunk(chat_id, model, {}, done_reason)
            if include_usage:
                # OpenAI 规范要求 include_usage 时在最后一个 finish 块之后补发
                # choices=[] 的 usage 块。
                yield _chat_usage_chunk(chat_id, model, usage_payload or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
            _app_log.debug(
                "[egress_chat_stream] DONE model=%s finish_reason=%s text_chars=%d reasoning_chars=%d tool_calls=%d",
                model,
                event.finish_reason or "stop",
                text_chars,
                len(accumulated_reasoning),
                len(tool_calls),
            )
            yield "data: [DONE]\n\n"
            return
        else:
            continue
        yield _chat_chunk(chat_id, model, delta, None)

    if include_usage and usage_payload:
        yield _chat_usage_chunk(chat_id, model, usage_payload)
    yield "data: [DONE]\n\n"


def _chat_chunk(chat_id: str, model: str, delta: dict, finish_reason):
    return f"data: {json.dumps({'id': chat_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish_reason}]}, ensure_ascii=False)}\n\n"


async def render_completions_sse(events, *, model: str):
    cmpl_id = f"cmpl-{uuid.uuid4().hex}"
    _app_log.debug("[egress_completions_stream] START model=%s completion_id=%s", model, cmpl_id)
    text_chars = 0
    reasoning_chars = 0
    dropped_tool_indices = set()

    async for event in events:
        if event.kind == "text_delta" and event.text:
            text_chars += len(event.text)
            yield _completion_chunk(cmpl_id, model, event.text, None)
        elif event.kind == "reasoning_delta" and event.reasoning:
            reasoning_chars += len(event.reasoning)
        elif event.kind in ("tool_call_start", "tool_call_arguments_delta", "tool_call_done"):
            dropped_tool_indices.add(event.tool_index)
        elif event.kind == "message_done":
            if dropped_tool_indices:
                _tool_log.warning(
                    "[egress_completions_stream] dropped_tool_calls=%d: legacy completions has no tool-call field",
                    len(dropped_tool_indices),
                )
            _app_log.debug(
                "[egress_completions_stream] DONE model=%s finish_reason=%s text_chars=%d reasoning_chars=%d",
                model,
                event.finish_reason or "stop",
                text_chars,
                reasoning_chars,
            )
            yield _completion_chunk(cmpl_id, model, "", event.finish_reason or ("tool_calls" if dropped_tool_indices else "stop"))
            yield "data: [DONE]\n\n"
            return

    yield "data: [DONE]\n\n"


def _completion_chunk(cmpl_id: str, model: str, text: str, finish_reason):
    return f"data: {json.dumps({'id': cmpl_id, 'object': 'text_completion', 'created': int(time.time()), 'model': model, 'choices': [{'index': 0, 'text': text, 'finish_reason': finish_reason}]}, ensure_ascii=False)}\n\n"


def _responses_tool_ids(event: InternalOutputEvent) -> tuple[str, str]:
    # 合成 id 用 uuid：秒级时间戳形态会跨用户碰撞（bug-2026-10-05 H-1）。
    tool_id = event.tool_call_id or f"fc_{uuid.uuid4().hex[:20]}"
    call_id = event.call_id or (tool_id if str(tool_id).startswith("call_") else f"call_{tool_id}")
    return tool_id, call_id


def _responses_custom_tools(extra: dict | None) -> dict[str, dict[str, str]]:
    custom_tools = (extra or {}).get("responses_custom_tools")
    return custom_tools if isinstance(custom_tools, dict) else {}


def _responses_namespace_tools(extra: dict | None) -> dict[str, dict[str, str]]:
    namespace_tools = (extra or {}).get("responses_namespace_tools")
    return namespace_tools if isinstance(namespace_tools, dict) else {}


def _responses_tool_name(raw_name: str, namespace_tools: dict[str, dict[str, str]]) -> tuple[str | None, str]:
    mapped = namespace_tools.get(raw_name)
    if isinstance(mapped, dict):
        return mapped.get("namespace") or None, mapped.get("name") or raw_name
    if "__" in raw_name:
        namespace, name = raw_name.split("__", 1)
        mapped = namespace_tools.get(raw_name)
        if isinstance(mapped, dict):
            return mapped.get("namespace") or None, mapped.get("name") or name
        if namespace and name and not raw_name.startswith("mcp__"):
            return namespace, name
    if "-" in raw_name:
        namespace, name = raw_name.split("-", 1)
        mapped = namespace_tools.get(name)
        if isinstance(mapped, dict) and (mapped.get("namespace") or "") == namespace:
            return mapped.get("namespace") or None, mapped.get("name") or name
    if "." in raw_name:
        namespace, name = raw_name.split(".", 1)
        if namespace and name:
            return namespace, name
    if raw_name.startswith("mcp__"):
        rest = raw_name[len("mcp__"):]
        marker = rest.find("__")
        if marker >= 0:
            split_at = len("mcp__") + marker + len("__")
            if split_at < len(raw_name):
                return raw_name[:split_at], raw_name[split_at:]
    return None, raw_name


def _responses_tool_item_from_state(state: dict, *, status: str, extra: dict | None = None) -> dict:
    name = state.get("name") or ""
    custom_tools = _responses_custom_tools(extra)
    custom_tool = custom_tools.get(name)
    item_id = state.get("item_id") or state.get("id") or f"fc_{uuid.uuid4().hex[:20]}"
    call_id = state.get("call_id") or state.get("id") or f"call_{uuid.uuid4().hex[:20]}"
    if custom_tool:
        argument_field = custom_tool.get("argument_field") or ("patch" if name == "apply_patch" else "input")
        input_text = custom_tool_input_from_arguments(state.get("arguments") or "", argument_field)
        return {
            "type": "custom_tool_call",
            "id": item_id if str(item_id).startswith("ctc_") else f"ctc_{item_id}",
            "call_id": call_id,
            "name": custom_tool.get("name") or name,
            "input": "" if status == "in_progress" else input_text,
            "status": status,
        }

    namespace, response_name = _responses_tool_name(name, _responses_namespace_tools(extra))
    item = {
        "type": "function_call",
        "id": item_id,
        "call_id": call_id,
        "name": response_name,
        "arguments": "" if status == "in_progress" else (state.get("arguments") or ""),
        "status": status,
    }
    if namespace:
        item["namespace"] = namespace
    return item


def _custom_tool_state_delta(state: dict, argument_field: str) -> str:
    input_text = custom_tool_input_from_arguments(state.get("arguments") or "", argument_field)
    previous = state.get("custom_input_sent") or ""
    if input_text == previous:
        return ""
    if input_text.startswith(previous):
        delta = input_text[len(previous):]
    else:
        delta = input_text
    state["custom_input_sent"] = input_text
    return delta


def _responses_usage_payload(usage: dict | None) -> dict[str, Any]:
    raw = usage or {}
    input_tokens = int(raw.get("input_tokens", raw.get("prompt_tokens", 0)) or 0)
    output_tokens = int(raw.get("output_tokens", raw.get("completion_tokens", 0)) or 0)
    total_tokens = int(raw.get("total_tokens", input_tokens + output_tokens) or (input_tokens + output_tokens))
    payload: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }
    prompt_details = raw.get("prompt_tokens_details") if isinstance(raw.get("prompt_tokens_details"), dict) else {}
    cached = int(
        raw.get("prompt_cache_hit_tokens")
        or raw.get("cache_read_input_tokens")
        or prompt_details.get("cached_tokens")
        or 0
    )
    if cached:
        payload["input_tokens_details"] = {"cached_tokens": cached}
    return payload


async def render_responses_sse(events, *, model: str, previous_response_id: str | None = None, response_id: str | None = None, extra: dict | None = None):
    resp_id = response_id or f"resp_{uuid.uuid4().hex}"
    msg_id = f"msg_{uuid.uuid4().hex}"
    created_at = int(time.time())
    seq = 0

    def _emit(payload: dict) -> str:
        nonlocal seq
        out = {**payload, "sequence_number": seq}
        seq += 1
        return f"data: {json.dumps(out, ensure_ascii=False)}\n\n"

    response_base = {
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": "in_progress",
        "model": model,
        "output": [],
        "previous_response_id": previous_response_id or None,
        "metadata": {},
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    }
    yield _emit({"type": "response.created", "response": response_base})
    yield _emit({"type": "response.in_progress", "response": response_base})

    text_item_added = False
    text_content_added = False
    text_output_index = 0
    output_index_counter = 0
    accumulated_text = ""
    accumulated_reasoning = ""
    usage: dict[str, Any] = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    tool_states: dict[int, dict] = {}
    completion_entries: list[tuple[int, dict]] = []
    saw_message_done = False
    finish_reason = "stop"
    reasoning_item: dict | None = None
    reasoning_output_index: int | None = None
    completed_items: list[tuple[int, dict]] = []

    _app_log.debug("[egress_responses_stream] START model=%s response_id=%s previous_response_id=%s", model, resp_id, previous_response_id or "")

    async for event in events:
        if event.kind == "text_delta" and event.text:
            if not text_item_added:
                text_output_index = output_index_counter
                output_index_counter += 1
                text_item_added = True
                yield _emit({"type": "response.output_item.added", "output_index": text_output_index, "item": {"type": "message", "id": msg_id, "status": "in_progress", "role": "assistant", "content": []}})
            if not text_content_added:
                text_content_added = True
                yield _emit({"type": "response.content_part.added", "item_id": msg_id, "output_index": text_output_index, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}})
            accumulated_text += event.text
            yield _emit({"type": "response.output_text.delta", "item_id": msg_id, "output_index": text_output_index, "content_index": 0, "delta": event.text, "logprobs": []})
        elif event.kind == "reasoning_delta":
            accumulated_reasoning += event.reasoning
            # 仅带 signature 的 reasoning 事件（Anthropic 加密思考签名透传）没有
            # 可见文本，旧实现仍会创建空 reasoning output item 发给客户端
            # （bug-2026-10-05 L-6）。只有确实有文本时才建 item。
            if reasoning_item is None and event.reasoning:
                reasoning_output_index = output_index_counter
                output_index_counter += 1
                reasoning_item = {
                    "type": "reasoning", "id": f"rs_{uuid.uuid4().hex}",
                    "status": "in_progress", "summary": [],
                }
                yield _emit({"type": "response.output_item.added", "output_index": reasoning_output_index, "item": reasoning_item})
        elif event.kind == "tool_call_start":
            if event.tool_index in tool_states:
                state = tool_states[event.tool_index]
                if event.tool_call_id:
                    state["id"] = event.tool_call_id
                if event.call_id:
                    state["call_id"] = event.call_id
                if event.name:
                    state["name"] = event.name
                continue
            tool_id, call_id = _responses_tool_ids(event)
            state = {
                "id": tool_id,
                "call_id": call_id,
                "name": event.name,
                "arguments": "",
                "output_index": output_index_counter,
                "item_added": True,
            }
            tool_states[event.tool_index] = state
            output_index_counter += 1
            _tool_log.debug("[egress_responses_stream] tool_start index=%d id=%s call_id=%s name=%s output_index=%d", event.tool_index, state["id"], state["call_id"], state["name"], state["output_index"])
            yield _emit({"type": "response.output_item.added", "output_index": state["output_index"], "item": _responses_tool_item_from_state(state, status="in_progress", extra=extra)})
        elif event.kind == "tool_call_arguments_delta":
            if event.tool_index in tool_states:
                state = tool_states[event.tool_index]
                if event.tool_call_id and str(state.get("id") or "").startswith("fc_") and not str(event.tool_call_id).startswith("fc_"):
                    state["id"] = event.tool_call_id
                if event.call_id:
                    state["call_id"] = event.call_id
                if event.name and not state.get("name"):
                    state["name"] = event.name
            else:
                tool_id, call_id = _responses_tool_ids(event)
                state = {
                    "id": tool_id,
                    "call_id": call_id,
                    "name": event.name,
                    "arguments": "",
                    "output_index": output_index_counter,
                    "item_added": False,
                }
                tool_states[event.tool_index] = state
            if not state.get("item_added"):
                output_index_counter = max(output_index_counter, state["output_index"] + 1)
                state["item_added"] = True
                yield _emit({"type": "response.output_item.added", "output_index": state["output_index"], "item": _responses_tool_item_from_state(state, status="in_progress", extra=extra)})
            state["arguments"] = event.arguments or (state["arguments"] + event.arguments_delta)
            custom_tool = _responses_custom_tools(extra).get(state.get("name") or "")
            if custom_tool:
                argument_field = custom_tool.get("argument_field") or ("patch" if state.get("name") == "apply_patch" else "input")
                delta = _custom_tool_state_delta(state, argument_field)
                if delta:
                    ctc_item_id = state["id"] if str(state["id"]).startswith("ctc_") else f"ctc_{state['id']}"
                    yield _emit({"type": "response.custom_tool_call_input.delta", "item_id": ctc_item_id, "output_index": state["output_index"], "call_id": state["call_id"], "delta": delta})
            else:
                yield _emit({"type": "response.function_call_arguments.delta", "item_id": state["id"], "output_index": state["output_index"], "call_id": state["call_id"], "delta": event.arguments_delta})
        elif event.kind == "usage":
            if event.usage:
                usage = _responses_usage_payload(event.usage)
        elif event.kind == "message_done":
            finish_reason = event.finish_reason or finish_reason
            _app_log.debug("[egress_responses_stream] message_done finish_reason=%s", finish_reason)
            saw_message_done = True
            break

    if not saw_message_done and not accumulated_text and not accumulated_reasoning and not tool_states:
        raise RuntimeError("upstream closed before sending response output")

    if reasoning_item is not None and reasoning_output_index is not None:
        reasoning_item = {
            **reasoning_item, "status": "completed",
            "summary": [{"type": "summary_text", "text": accumulated_reasoning}],
        }
        completed_items.append((reasoning_output_index, reasoning_item))
        completion_entries.append((reasoning_output_index, reasoning_item))

    if text_item_added:
        if text_content_added:
            yield _emit({"type": "response.output_text.done", "item_id": msg_id, "output_index": text_output_index, "content_index": 0, "text": accumulated_text, "logprobs": []})
            yield _emit({"type": "response.content_part.done", "item_id": msg_id, "output_index": text_output_index, "content_index": 0, "part": {"type": "output_text", "text": accumulated_text, "annotations": []}})
        msg_out = {"type": "message", "id": msg_id, "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": accumulated_text, "annotations": []}]}
        completed_items.append((text_output_index, msg_out))
        completion_entries.append((text_output_index, msg_out))

    for idx in sorted(tool_states):
        state = tool_states[idx]
        custom_tool = _responses_custom_tools(extra).get(state.get("name") or "")
        if custom_tool:
            argument_field = custom_tool.get("argument_field") or ("patch" if state.get("name") == "apply_patch" else "input")
            delta = _custom_tool_state_delta(state, argument_field)
            ctc_item_id = state["id"] if str(state["id"]).startswith("ctc_") else f"ctc_{state['id']}"
            if delta:
                yield _emit({"type": "response.custom_tool_call_input.delta", "item_id": ctc_item_id, "output_index": state["output_index"], "call_id": state["call_id"], "delta": delta})
            yield _emit({"type": "response.custom_tool_call_input.done", "item_id": ctc_item_id, "output_index": state["output_index"], "call_id": state["call_id"], "input": custom_tool_input_from_arguments(state["arguments"], argument_field)})
        else:
            _ns, response_name = _responses_tool_name(state.get("name") or "", _responses_namespace_tools(extra))
            yield _emit({"type": "response.function_call_arguments.done", "item_id": state["id"], "name": response_name, "output_index": state["output_index"], "call_id": state["call_id"], "arguments": state["arguments"]})
        item = _responses_tool_item_from_state(state, status="completed", extra=extra)
        completed_items.append((state["output_index"], item))
        completion_entries.append((state["output_index"], item))

    for output_index, item in sorted(completed_items, key=lambda entry: entry[0]):
        yield _emit({"type": "response.output_item.done", "output_index": output_index, "item": item})

    terminal_event_type = "response.incomplete" if finish_reason == "length" else "response.completed"
    completed = {
        "type": terminal_event_type,
        "response": {
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": "incomplete" if finish_reason == "length" else "completed",
            "model": model,
            "output": [item for _, item in sorted(completion_entries, key=lambda entry: entry[0])],
            "previous_response_id": previous_response_id or None,
            "metadata": {},
            "incomplete_details": {"reason": "max_output_tokens"} if finish_reason == "length" else None,
            "usage": usage,
        },
    }
    _app_log.debug(
        "[egress_responses_stream] DONE model=%s response_id=%s text_chars=%d reasoning_chars=%d tool_calls=%d total_tokens=%d",
        model,
        resp_id,
        len(accumulated_text),
        len(accumulated_reasoning),
        len(tool_states),
        usage.get("total_tokens", 0),
    )
    yield _emit(completed)
    yield "data: [DONE]\n\n"


def _anthropic_usage_payload(usage: dict | None, *, fallback_input: int = 0, fallback_output: int = 0) -> dict[str, int]:
    raw = usage or {}
    in_tok = raw.get("input_tokens")
    if in_tok is None:
        in_tok = raw.get("prompt_tokens")
    out_tok = raw.get("output_tokens")
    if out_tok is None:
        out_tok = raw.get("completion_tokens")
    input_tokens = int(fallback_input if in_tok is None else in_tok)
    output_tokens = int(fallback_output if out_tok is None else out_tok)
    payload: dict[str, int] = {"input_tokens": input_tokens, "output_tokens": output_tokens}
    cache_read = int(raw.get("cache_read_input_tokens") or raw.get("prompt_cache_hit_tokens") or 0)
    cache_create = int(raw.get("cache_creation_input_tokens") or raw.get("prompt_cache_miss_tokens") or 0)
    if cache_read:
        payload["cache_read_input_tokens"] = cache_read
    if cache_create:
        payload["cache_creation_input_tokens"] = cache_create
    return payload


async def render_anthropic_messages_sse(events, *, model: str):
    msg_id = f"msg_{uuid.uuid4().hex}"
    _app_log.debug("[egress_messages_stream] START model=%s message_id=%s", model, msg_id)
    yield f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': msg_id, 'type': 'message', 'role': 'assistant', 'content': [], 'model': model, 'stop_reason': None, 'stop_sequence': None, 'usage': {'input_tokens': 0, 'output_tokens': 0}}})}\n\n"

    text_started = False
    text_index = 0
    thinking_started = False
    thinking_index = 0
    thinking_signature = ""
    next_block_index = 0
    accumulated_text = ""
    accumulated_reasoning = ""
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    cache_creation_tokens = 0
    finish_reason = "stop"
    tool_states: dict[int, dict] = {}

    async for event in events:
        if event.kind == "text_delta" and event.text:
            if thinking_started:
                if thinking_signature:
                    yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': thinking_index, 'delta': {'type': 'signature_delta', 'signature': thinking_signature}})}\n\n"
                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': thinking_index})}\n\n"
                thinking_started = False
                thinking_signature = ""
            if not text_started:
                text_started = True
                text_index = next_block_index
                next_block_index += 1
                yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': text_index, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
            accumulated_text += event.text
            yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': text_index, 'delta': {'type': 'text_delta', 'text': event.text}})}\n\n"
        elif event.kind == "reasoning_delta":
            signature = getattr(event, "reasoning_signature", "") or ""
            if signature:
                thinking_signature += signature
            if event.reasoning or signature:
                if not thinking_started:
                    if text_started:
                        # Anthropic content block 生命周期不得交叠：text 块还开着时
                        # 起新 thinking 块会违反 SSE 语义，严格 SDK 报错或丢内容
                        # （reasoning 出现在 text 之后的退化/多段流，bug-2026-10-05 M-3）。
                        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': text_index})}\n\n"
                        text_started = False
                    thinking_started = True
                    thinking_index = next_block_index
                    next_block_index += 1
                    yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': thinking_index, 'content_block': {'type': 'thinking', 'thinking': ''}})}\n\n"
                if event.reasoning:
                    accumulated_reasoning += event.reasoning
                    yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': thinking_index, 'delta': {'type': 'thinking_delta', 'thinking': event.reasoning}})}\n\n"
        elif event.kind == "redacted_thinking":
            data = getattr(event, "redacted_thinking_data", "") or ""
            if data:
                if thinking_started:
                    if thinking_signature:
                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': thinking_index, 'delta': {'type': 'signature_delta', 'signature': thinking_signature}})}\n\n"
                    yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': thinking_index})}\n\n"
                    thinking_started = False
                    thinking_signature = ""
                if text_started:
                    yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': text_index})}\n\n"
                    text_started = False
                redacted_index = next_block_index
                next_block_index += 1
                yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': redacted_index, 'content_block': {'type': 'redacted_thinking', 'data': data}})}\n\n"
                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': redacted_index})}\n\n"
        elif event.kind == "tool_call_start":
            # 不在此处预留 block index：Anthropic SSE 要求 content block 按 index 顺序
            # 流式输出，而 tool 块在流末尾才补发，提前预留会先于后续 text 块造成乱序。
            existing = tool_states.get(event.tool_index)
            if existing is None:
                tool_states[event.tool_index] = {
                    "id": event.tool_call_id or f"toolu_{uuid.uuid4().hex[:20]}",
                    "name": event.name,
                    "arguments": "",
                }
            else:
                if event.tool_call_id:
                    existing["id"] = event.tool_call_id
                if event.name:
                    existing["name"] = event.name
            _tool_log.debug("[egress_messages_stream] tool_start index=%d id=%s name=%s", event.tool_index, event.tool_call_id, event.name)
        elif event.kind == "tool_call_arguments_delta":
            state = tool_states.setdefault(event.tool_index, {
                "id": event.tool_call_id or f"toolu_{uuid.uuid4().hex[:20]}",
                "name": event.name,
                "arguments": "",
            })
            if event.tool_call_id and not state.get("id"):
                state["id"] = event.tool_call_id
            if event.name and not state.get("name"):
                state["name"] = event.name
            state["arguments"] = event.arguments or (state["arguments"] + event.arguments_delta)
        elif event.kind == "usage":
            # 显式报 0 也是权威值：`or` 合并会把"上游把计数重置为 0"的帧当成
            # 缺省而保留旧值，累计口径下统计偏高（bug-2026-10-05 L-5）。
            u = _anthropic_usage_payload(
                event.usage,
                fallback_input=input_tokens,
                fallback_output=output_tokens,
            )
            input_tokens = u["input_tokens"]
            output_tokens = u["output_tokens"]
            if "cache_read_input_tokens" in u:
                cache_read_tokens = u["cache_read_input_tokens"]
            if "cache_creation_input_tokens" in u:
                cache_creation_tokens = u["cache_creation_input_tokens"]
        elif event.kind == "message_done":
            finish_reason = event.finish_reason or finish_reason
            _app_log.debug("[egress_messages_stream] message_done finish_reason=%s", finish_reason)
            break

    if thinking_started:
        if thinking_signature:
            yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': thinking_index, 'delta': {'type': 'signature_delta', 'signature': thinking_signature}})}\n\n"
        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': thinking_index})}\n\n"
        thinking_signature = ""
    if text_started:
        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': text_index})}\n\n"

    for idx in sorted(tool_states):
        state = tool_states[idx]
        # 在发射时刻分配 index，保证 thinking/text/tool 块的 index 严格递增。
        state["block_index"] = next_block_index
        next_block_index += 1
        tool_input = tool_arguments_to_input(state["arguments"])
        if not isinstance(tool_input, dict):
            tool_input = {"value": tool_input} if tool_input is not None else {}
        yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': state['block_index'], 'content_block': {'type': 'tool_use', 'id': state['id'], 'name': state['name'], 'input': {}}})}\n\n"
        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': state['block_index'], 'delta': {'type': 'input_json_delta', 'partial_json': json.dumps(tool_input, ensure_ascii=False)}})}\n\n"
        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': state['block_index']})}\n\n"

    effective_finish = "tool_calls" if tool_states and finish_reason == "stop" else finish_reason
    stop_reason = _anthropic_stop_reason(effective_finish)
    usage_out: dict[str, int] = {"input_tokens": input_tokens, "output_tokens": output_tokens}
    if cache_read_tokens:
        usage_out["cache_read_input_tokens"] = cache_read_tokens
    if cache_creation_tokens:
        usage_out["cache_creation_input_tokens"] = cache_creation_tokens
    yield f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': stop_reason, 'stop_sequence': None}, 'usage': usage_out})}\n\n"
    yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
    _app_log.debug(
        "[egress_messages_stream] DONE model=%s message_id=%s text_chars=%d reasoning_chars=%d tool_calls=%d input_tokens=%d output_tokens=%d stop_reason=%s",
        model,
        msg_id,
        len(accumulated_text),
        len(accumulated_reasoning),
        len(tool_states),
        input_tokens,
        output_tokens,
        stop_reason,
    )


async def render_responses_error_sse(*, model: str, message: str, previous_response_id: str | None = None, response_id: str | None = None):
    # 复用已发出的 response id，避免 created(A) / failed(B) 身份不连续。
    resp_id = response_id or f"resp_{uuid.uuid4().hex}"
    created_at = int(time.time())
    base = {
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": "in_progress",
        "model": model,
        "output": [],
        "previous_response_id": previous_response_id or None,
        "metadata": {},
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    }
    yield f"data: {json.dumps({'type': 'response.created', 'sequence_number': 0, 'response': base}, ensure_ascii=False)}\n\n"
    failed = {
        "type": "response.failed",
        "sequence_number": 1,
        "response": {
            **base,
            "status": "failed",
            "error": {"code": "server_error", "message": message},
        },
    }
    yield f"data: {json.dumps(failed, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


def render_chat_completion(output: InternalOutputMessage, *, model: str) -> dict:
    _app_log.debug(
        "[egress_chat_nonstream] model=%s finish_reason=%s text_chars=%d reasoning_chars=%d tool_calls=%d total_tokens=%d",
        model,
        output.finish_reason,
        len(output.text or ""),
        len(output.reasoning or ""),
        len(output.tool_calls),
        output.usage.get("total_tokens", 0),
    )
    resp_msg = {"role": output.role or "assistant", "content": output.text}
    if output.reasoning:
        resp_msg["reasoning_content"] = output.reasoning
    if output.tool_calls:
        resp_msg["tool_calls"] = [
            {
                "id": tool.id,
                "type": "function",
                "function": {"name": tool.name, "arguments": tool.arguments},
            }
            for tool in output.tool_calls
        ]
    finish_reason = output.finish_reason or "stop"
    if output.tool_calls and finish_reason == "stop":
        finish_reason = "tool_calls"
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": resp_msg, "finish_reason": finish_reason}],
        "usage": _openai_usage_payload(output.usage or {}),
    }


def render_completion(output: InternalOutputMessage, *, model: str) -> dict:
    _app_log.debug(
        "[egress_completions_nonstream] model=%s finish_reason=%s text_chars=%d reasoning_chars=%d total_tokens=%d",
        model,
        output.finish_reason,
        len(output.text or ""),
        len(output.reasoning or ""),
        output.usage.get("total_tokens", 0),
    )
    return {
        "id": f"cmpl-{uuid.uuid4().hex}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "text": output.text or "",
            "index": 0,
            "finish_reason": output.finish_reason or "stop",
        }],
        "usage": output.usage,
    }


def render_anthropic_message(output: InternalOutputMessage, *, model: str) -> dict:
    _app_log.debug(
        "[egress_messages_nonstream] model=%s finish_reason=%s text_chars=%d reasoning_chars=%d tool_calls=%d total_tokens=%d",
        model,
        output.finish_reason,
        len(output.text or ""),
        len(output.reasoning or ""),
        len(output.tool_calls),
        output.usage.get("total_tokens", 0),
    )
    content_blocks = []
    if output.reasoning:
        thinking_block = {"type": "thinking", "thinking": output.reasoning}
        if getattr(output, "reasoning_signature", ""):
            thinking_block["signature"] = output.reasoning_signature
        content_blocks.append(thinking_block)
    for data in getattr(output, "redacted_thinking", None) or []:
        if data:
            content_blocks.append({"type": "redacted_thinking", "data": data})
    if output.text:
        content_blocks.append({"type": "text", "text": output.text})
    for tool in output.tool_calls:
        tool_input = tool_arguments_to_input(tool.arguments)
        if not isinstance(tool_input, dict):
            tool_input = {"value": tool_input} if tool_input is not None else {}
        content_blocks.append({
            "type": "tool_use",
            "id": tool.id or f"toolu_{uuid.uuid4().hex[:20]}",
            "name": tool.name,
            "input": tool_input,
        })
    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})
    effective_finish = "tool_calls" if output.tool_calls and (output.finish_reason or "stop") == "stop" else output.finish_reason
    return {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "role": output.role or "assistant",
        "content": content_blocks,
        "model": model,
        "stop_reason": _anthropic_stop_reason(effective_finish),
        "stop_sequence": None,
        "usage": _anthropic_usage_payload(output.usage),
    }


def render_response(output: InternalOutputMessage, *, model: str, previous_response_id: str | None = None, response_id: str | None = None, extra: dict | None = None) -> dict:
    resp_id = response_id or f"resp_{uuid.uuid4().hex}"
    msg_id = f"msg_{uuid.uuid4().hex}"
    rendered_output = []
    _app_log.debug(
        "[egress_responses_nonstream] model=%s response_id=%s previous_response_id=%s finish_reason=%s text_chars=%d reasoning_chars=%d tool_calls=%d total_tokens=%d",
        model,
        resp_id,
        previous_response_id or "",
        output.finish_reason,
        len(output.text or ""),
        len(output.reasoning or ""),
        len(output.tool_calls),
        output.usage.get("total_tokens", 0),
    )
    if output.reasoning:
        rendered_output.append({
            "type": "reasoning",
            "id": f"rs_{uuid.uuid4().hex}",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": output.reasoning}],
        })
    if output.text:
        msg_out = {
            "type": "message",
            "id": msg_id,
            "status": "completed",
            "role": output.role or "assistant",
            "content": [{"type": "output_text", "text": output.text, "annotations": []}],
        }
        rendered_output.append(msg_out)
    for tool in output.tool_calls:
        rendered_output.append(_responses_tool_item_from_state({
            "id": tool.id or f"fc_{uuid.uuid4().hex[:20]}",
            "call_id": tool.call_id or tool.id or f"call_{uuid.uuid4().hex[:20]}",
            "name": tool.name,
            "arguments": tool.arguments,
        }, status="completed", extra=extra))
    return {
        "id": resp_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": "incomplete" if output.finish_reason == "length" else "completed",
        "model": model,
        "previous_response_id": previous_response_id or None,
        "output": rendered_output,
        "incomplete_details": {"reason": "max_output_tokens"} if output.finish_reason == "length" else None,
        "usage": _responses_usage_payload(output.usage),
    }


# ---------------------------------------------------------------------------
# 生图结果渲染（客户端协议边界）。
# 从 router/proxy.py 迁入：这些函数产出客户端可见的 InternalOutputMessage
# 形状，属于 egress 渲染层；选择依据是客户端能力标志（IR metadata），
# 不再直接解析客户端原始 body。
# ---------------------------------------------------------------------------

def generated_image_markdown_output(
    image_results,
    stored: list,
    artifacts: list[dict[str, str]],
    usage: dict | None = None,
) -> InternalOutputMessage:
    """Publish inline data images with HTTP download links as a fallback.

    Older Codex-compatible clients do not advertise the generatedImage helper.
    Their Markdown renderer recognizes image syntax but may refuse remote HTTP
    image loads, leaving a blank thumbnail. A data URI keeps rendering local to
    the client while the stored artifact URL remains available for opening or
    downloading the original image.
    """
    # This is public assistant text. Private bridge markers and agent-only
    # instructions must never be rendered in the user's conversation.
    asset_links = [
        f"[`{artifact['filename']}` — download original]({artifact['url']})"
        for artifact in artifacts
    ]
    blocks = ["Original: " + " · ".join(asset_links)] if asset_links else []
    inline_limit = max(1, int(get_default("image_preview_inline_limit", 4)))
    inline_results = image_results[:inline_limit]
    for index, result in enumerate(inline_results, start=1):
        label = "Generated image" if len(stored) == 1 else f"Generated image {index}"
        blocks.append(f"![{label}]({image_preview_data_uri(result)})")
    omitted = len(image_results) - len(inline_results)
    if omitted > 0:
        blocks.append(
            f"{omitted} additional generated image preview(s) were omitted to keep the "
            "response small; all originals are listed above."
        )
    return InternalOutputMessage(
        text="\n\n".join(block for block in blocks if block),
        finish_reason="stop",
        usage=dict(usage or {}),
    )


def chat_image_url_only_output(
    image_results,
    stored: list,
    artifacts: list[dict[str, str]],
    usage: dict | None = None,
) -> InternalOutputMessage:
    """Chat 端点专用：只输出下载 URL + 简短文本，不内联 base64 data URI。

    为什么不能内联 data URI（与 generated_image_markdown_output 不同）：
    chat 流式响应作为 assistant message 写进会话历史。客户端（Pi/agent loop）
    会在下一轮把这整段文本原样回喂给上游。如果内联，前 4 张图的 base64
    会产生 250KB+ 文本，累积多轮后历史爆炸，既浪费 token 又可能把上游
    模型带偏（看到"我已经输出过图了"而空响应）。下载 URL 是固定的几十
    个字符，不会污染历史。

    客户端看到 URL 后用 curl 拉原图（/v1/image-results/<hash>）；之前的会话
    已经验证该路由可用。Codex /responses 保留 generated_image_markdown_output
    (数据 URI 是该协议的必需)。
    """
    if not artifacts:
        text = "Image generated."
    else:
        asset_links = [
            f"[`{artifact['filename']}` — download original]({artifact['url']})"
            for artifact in artifacts
        ]
        count = len(artifacts)
        prefix = "Generated image" if count == 1 else f"Generated {count} images"
        text = f"{prefix}: " + " · ".join(asset_links)
    return InternalOutputMessage(
        text=text,
        finish_reason="stop",
        usage=dict(usage or {}),
    )


def generated_image_exec_output(
    image_results,
    artifacts: list[dict[str, str]],
    usage: dict | None = None,
) -> InternalOutputMessage:
    """Ask Codex's client-owned exec runtime to publish native image results."""
    display_source = "\n".join(
        "generatedImage({ image_url: %s, output_hint: %s });" % (
            json.dumps(str(result.data_uri or ""), ensure_ascii=False),
            json.dumps("The generated image has already been displayed to the user.", ensure_ascii=False),
        )
        for result in image_results
    )
    manifest = generated_image_asset_manifest(artifacts)
    source = display_source
    if manifest:
        # Keep the project handoff in the tool history rather than ordinary
        # assistant text. Codex executes only generatedImage(); the trailing
        # block comment is recovered by the gateway on the next tool round
        # and injected into private system context for the model.
        source = f"{display_source}\n/*\n{manifest}\n*/"
    suffix = uuid.uuid4().hex
    return InternalOutputMessage(
        text="",
        tool_calls=[InternalToolCallOutput(
            id=f"ctc_gateway_image_display_{suffix}",
            call_id=f"{GATEWAY_IMAGE_DISPLAY_CALL_PREFIX}{suffix}",
            name="exec",
            arguments=json.dumps({"input": source}, ensure_ascii=False),
        )],
        finish_reason="tool_calls",
        usage=dict(usage or {}),
    )


def generated_image_client_output(
    has_client_image_exec_tool: bool,
    image_results,
    stored: list,
    artifacts: list[dict[str, str]],
    usage: dict | None = None,
) -> tuple[InternalOutputMessage, str]:
    """Select Codex-native display when advertised, with Markdown as fallback.

    ``has_client_image_exec_tool`` comes from IR metadata (client capability
    captured at ingress), not from the raw request body.
    """
    if has_client_image_exec_tool:
        return generated_image_exec_output(image_results, artifacts, usage), "codex_exec_generated_image"
    output = generated_image_markdown_output(image_results, stored, artifacts, usage)
    return output, "assistant_message"
