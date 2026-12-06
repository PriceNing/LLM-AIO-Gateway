import json
from typing import Any

from app.core.types import (
    InternalMessage,
    InternalPart,
    append_system_text,
    image_part,
    reasoning_part,
    text_part,
    tool_call_part,
    tool_result_part,
    unknown_part,
)
from app.core.text import strip_billing_header
from app.core.tool_args import coerce_tool_arguments_json


def _parse_arguments(raw_arguments: Any) -> Any:
    if raw_arguments is None:
        return {}
    if isinstance(raw_arguments, str):
        try:
            return json.loads(raw_arguments) if raw_arguments else {}
        except json.JSONDecodeError:
            return None
    return raw_arguments


def _text_from_parts(parts: list[InternalPart]) -> str:
    return "\n".join(part.text for part in parts if part.kind == "text" and part.text)


def _append_anthropic_image_content(content: list[dict[str, Any]], part: InternalPart) -> None:
    source = part.source
    url = source.get("url") or ""
    block: dict[str, Any] | None = None
    if source.get("kind") == "base64":
        block = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": source.get("media_type") or "image/png",
                "data": source.get("data", ""),
            },
        }
    elif url.startswith("data:"):
        media = url.split(";")[0].replace("data:", "")
        data = url.split(",", 1)[1] if "," in url else ""
        block = {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}
    elif url:
        block = {"type": "image", "source": {"type": "url", "url": url}}
    elif source.get("file_id"):
        block = {"type": "image", "source": {"type": "file", "file_id": source.get("file_id")}}
    if block is not None:
        if part.extensions.get("cache_control"):
            block["cache_control"] = part.extensions["cache_control"]
        content.append(block)


def _anthropic_tool_result_content(parts: list[InternalPart]) -> Any:
    has_non_text = any(part.kind != "text" for part in parts or [])
    if not has_non_text:
        return _text_from_parts(parts) or "(tool output)"

    content: list[dict[str, Any]] = []
    for part in parts or []:
        if part.kind == "text":
            if part.text:
                content.append({"type": "text", "text": part.text})
        elif part.kind == "image":
            _append_anthropic_image_content(content, part)
        elif part.raw is not None:
            content.append(part.raw if isinstance(part.raw, dict) else {"type": "text", "text": str(part.raw)})
    return content or "(tool output)"


def _parts_to_openai_content(parts: list[InternalPart]) -> Any:
    text = _text_from_parts(parts)
    images = [part for part in parts if part.kind == "image"]
    unknown = [part.raw for part in parts if part.kind == "unknown" and part.raw is not None]
    if not images and not unknown:
        return text
    content = []
    for part in parts:
        if part.kind == "text" and part.text:
            content.append({"type": "text", "text": part.text})
        elif part.kind == "image":
            source = part.source
            if source.get("kind") == "url":
                image_url = {"url": source.get("url", "")}
                if source.get("detail"):
                    image_url["detail"] = source["detail"]
                content.append({"type": "image_url", "image_url": image_url})
            elif source.get("kind") == "base64":
                media = source.get("media_type") or "image/png"
                content.append({"type": "image_url", "image_url": {"url": f"data:{media};base64,{source.get('data', '')}"}})
            elif source.get("file_id"):
                # Anthropic file 源无法投影为 OpenAI 图片块，留痕而不是静默丢弃。
                content.append({"type": "text", "text": f"[image file_id: {source.get('file_id')}]"})
        elif part.kind == "unknown" and part.raw is not None:
            if isinstance(part.raw, dict) and part.raw.get("type") == "file":
                content.append(dict(part.raw))
            else:
                text = _unknown_part_text(part.raw)
                if text:
                    content.append({"type": "text", "text": text})
    return content


def _summarize_unknown_dict(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in ("data", "file_data", "b64_json") and isinstance(v, str) and len(v) > 128:
                out[k] = f"<{len(v)} chars>"
            else:
                out[k] = _summarize_unknown_dict(v)
        return out
    if isinstance(value, list):
        return [_summarize_unknown_dict(item) for item in value]
    return value


def _unknown_part_text(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        raw_type = raw.get("type", "unknown")
        if raw_type == "document":
            src = raw.get("source") if isinstance(raw.get("source"), dict) else {}
            label = raw.get("title") or src.get("media_type") or src.get("url") or "document"
            return f"[document: {label}]"
        if raw_type == "file":
            f = raw.get("file") if isinstance(raw.get("file"), dict) else {}
            label = f.get("filename") or f.get("file_id") or raw.get("filename") or "file"
            return f"[file: {label}]"
        for key in ("text", "content", "output", "name", "id"):
            value = raw.get(key)
            if isinstance(value, str) and value:
                return f"[{raw_type}: {value}]"
        sanitized = _summarize_unknown_dict(raw)
        return f"[{raw_type}: {json.dumps(sanitized, ensure_ascii=False, default=str)}]"
    return str(raw)


def _coerce_image_source(item: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize common OpenAI-compatible image part variants into IR source."""
    source_obj = item.get("source")
    image_url = item.get("image_url")
    image_obj = item.get("image")

    if isinstance(image_url, dict):
        source = {"kind": "url", "url": image_url.get("url", "")}
        detail = image_url.get("detail") or item.get("detail")
        if detail:
            source["detail"] = detail
        return source
    if isinstance(image_url, str) and image_url:
        source = {"kind": "url", "url": image_url}
        if item.get("detail"):
            source["detail"] = item.get("detail")
        return source

    for key in ("url", "uri"):
        if isinstance(item.get(key), str) and item[key]:
            source = {"kind": "url", "url": item[key]}
            if item.get("detail"):
                source["detail"] = item.get("detail")
            return source

    if isinstance(source_obj, str) and source_obj:
        source = {"kind": "url", "url": source_obj}
        if item.get("detail"):
            source["detail"] = item.get("detail")
        return source
    if isinstance(source_obj, dict):
        source_type = source_obj.get("type") or source_obj.get("kind")
        data = source_obj.get("data") or source_obj.get("base64")
        if source_type == "base64" or data:
            source = {
                "kind": "base64",
                "media_type": source_obj.get("media_type") or source_obj.get("mime_type") or source_obj.get("mimeType") or "image/png",
                "data": data or "",
            }
        else:
            source = {"kind": "url", "url": source_obj.get("url") or source_obj.get("uri") or ""}
        if item.get("detail"):
            source["detail"] = item.get("detail")
        return source

    if isinstance(image_obj, dict):
        nested = _coerce_image_source(image_obj)
        if nested:
            if item.get("detail") and not nested.get("detail"):
                nested["detail"] = item.get("detail")
            return nested
    if isinstance(image_obj, str) and image_obj:
        if image_obj.startswith("data:image"):
            return {"kind": "url", "url": image_obj}
        return {"kind": "base64", "media_type": item.get("media_type") or item.get("mime_type") or item.get("mimeType") or "image/png", "data": image_obj}

    data = item.get("data") or item.get("base64") or item.get("file_data")
    if isinstance(data, str) and data:
        if data.startswith("data:image"):
            return {"kind": "url", "url": data}
        media_type = item.get("media_type") or item.get("mime_type") or item.get("mimeType") or "image/png"
        if str(media_type).startswith("image/"):
            return {"kind": "base64", "media_type": media_type, "data": data}

    return None


def _parts_from_openai_content(content: Any) -> list[InternalPart]:
    if content is None:
        return []
    if isinstance(content, str):
        return [text_part(content)] if content else []
    if not isinstance(content, list):
        return [text_part(content)]

    parts = []
    for item in content:
        if isinstance(item, str):
            if item:
                parts.append(text_part(item, raw=item))
            continue
        if not isinstance(item, dict):
            parts.append(unknown_part(item))
            continue
        item_type = item.get("type")
        if item_type in ("text", "input_text", "output_text"):
            txt = item.get("text", "")
            if txt:
                parts.append(text_part(txt, raw=dict(item)))
        elif item_type in ("image_url", "input_image", "image", "file"):
            source = _coerce_image_source(item)
            if source:
                parts.append(image_part(source, raw=dict(item)))
            else:
                parts.append(unknown_part(dict(item)))
        else:
            parts.append(unknown_part(dict(item)))
    return parts


def _parts_from_responses_content(content: Any) -> list[InternalPart]:
    if isinstance(content, str):
        return [text_part(content)] if content else []
    if not isinstance(content, list):
        return []
    parts = []
    for item in content:
        if isinstance(item, str):
            if item:
                parts.append(text_part(item, raw=item))
            continue
        if not isinstance(item, dict):
            parts.append(unknown_part(item))
            continue
        item_type = item.get("type")
        if item_type in ("input_text", "output_text", "text"):
            txt = item.get("text", "")
            if txt:
                parts.append(text_part(txt, raw=dict(item)))
        elif item_type == "input_image":
            image_url = item.get("image_url")
            url = image_url.get("url", "") if isinstance(image_url, dict) else (image_url or "")
            if url:
                source = {"kind": "url", "url": url}
            elif item.get("file_id"):
                source = {"kind": "file", "file_id": item.get("file_id")}
            else:
                source = {"kind": "url", "url": ""}
            detail = item.get("detail") or (image_url.get("detail") if isinstance(image_url, dict) else None)
            if detail:
                source["detail"] = detail
            parts.append(image_part(source, raw=dict(item)))
        else:
            parts.append(unknown_part(dict(item)))
    return parts


def _reasoning_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for part in value:
            if isinstance(part, dict):
                parts.append(part.get("text", "") or part.get("reasoning", ""))
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        return value.get("text") or value.get("reasoning") or value.get("summary") or ""
    return ""


def openai_messages_to_ir(messages: list[dict[str, Any]]) -> list[InternalMessage]:
    result = []
    if not isinstance(messages, list):
        # 入口已对非 list 的 messages 返回 400；这里只做防御，避免
        # `for msg in messages or []` 对 123 这类真值标量抛 TypeError。
        return result
    for msg in messages:
        if not isinstance(msg, dict):
            result.append(InternalMessage(role="user", parts=[unknown_part(msg)], raw={}))
            continue
        role = msg.get("role", "user")
        if role == "developer":
            # OpenAI 新协议的 developer 角色承载系统指令，与 responses 入口保持一致映射为 system。
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"
        parts = _parts_from_openai_content(msg.get("content"))

        reasoning = msg.get("reasoning_content")
        if reasoning:
            reasoning_text = _reasoning_text(reasoning)
            if reasoning_text:
                parts.insert(0, reasoning_part(reasoning_text, raw=reasoning))

        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                parts.append(unknown_part(tc))
                continue
            func = tc.get("function", {}) if isinstance(tc.get("function"), dict) else {}
            raw_args = func.get("arguments", "")
            parts.append(tool_call_part(
                tc.get("id", ""),
                func.get("name", ""),
                _parse_arguments(raw_args),
                raw_arguments=raw_args,
                raw=dict(tc),
            ))

        if role == "tool":
            parts = [tool_result_part(msg.get("tool_call_id", ""), parts, raw=dict(msg))]

        result.append(InternalMessage(role=role, parts=parts, name=msg.get("name", ""), raw=dict(msg)))
    return result


def _anthropic_content_to_parts(content: Any) -> list[InternalPart]:
    if content is None:
        return []
    if isinstance(content, str):
        return [text_part(content)] if content else []
    if not isinstance(content, list):
        return [text_part(content)]

    parts = []
    for block in content:
        if not isinstance(block, dict):
            parts.append(unknown_part(block))
            continue
        block_type = block.get("type")
        if block_type == "text":
            txt = block.get("text", "")
            if txt:
                extensions = {"cache_control": block.get("cache_control")} if block.get("cache_control") else {}
                parts.append(text_part(txt, raw=dict(block), extensions=extensions))
        elif block_type == "image":
            src = block.get("source", {}) if isinstance(block.get("source"), dict) else {}
            source = {
                "kind": src.get("type", "unknown"),
                "media_type": src.get("media_type"),
                "data": src.get("data"),
            }
            # url / file 类型的 source 必须保留引用字段，否则图片在出口投影时被静默丢弃。
            if src.get("url"):
                source["url"] = src.get("url")
            if src.get("file_id"):
                source["file_id"] = src.get("file_id")
            extensions = {"cache_control": block["cache_control"]} if block.get("cache_control") else {}
            parts.append(image_part(source, raw=dict(block), extensions=extensions))
        elif block_type == "tool_use":
            extensions = {"cache_control": block["cache_control"]} if block.get("cache_control") else {}
            parts.append(tool_call_part(
                block.get("id", ""),
                block.get("name", ""),
                block.get("input", {}),
                raw_arguments=block.get("input", {}),
                raw=dict(block),
                extensions=extensions,
            ))
        elif block_type == "tool_result":
            extensions = {"is_error": True} if block.get("is_error") else {}
            if block.get("cache_control"):
                extensions["cache_control"] = block["cache_control"]
            parts.append(tool_result_part(
                block.get("tool_use_id", ""),
                _anthropic_content_to_parts(block.get("content", "")),
                raw=dict(block),
                extensions=extensions,
            ))
        elif block_type == "thinking":
            extensions = {}
            if block.get("signature"):
                extensions["signature"] = block.get("signature")
            parts.append(reasoning_part(
                block.get("thinking", "") or block.get("text", ""),
                raw=dict(block),
                extensions=extensions,
            ))
        elif block_type == "redacted_thinking":
            extensions = {"redacted": True}
            if block.get("data"):
                extensions["data"] = block.get("data")
            parts.append(reasoning_part(
                block.get("thinking", "") or block.get("text", "") or block.get("data", ""),
                raw=dict(block),
                extensions=extensions,
            ))
        else:
            parts.append(unknown_part(dict(block)))
    return parts


def anthropic_messages_to_ir(messages: list[dict[str, Any]], system: Any = "") -> list[InternalMessage]:
    result = []
    system = strip_billing_header(system)
    if system:
        if isinstance(system, list):
            result.append(InternalMessage(role="system", parts=_anthropic_content_to_parts(system), raw={"system": system}))
        else:
            result.append(InternalMessage(role="system", parts=[text_part(system)], raw={"system": system}))
    # 入口已对非 list 的 messages 返回 400；这里只做防御，避免
    # `for msg in messages or []` 对 123 这类真值标量抛 TypeError。
    for msg in messages if isinstance(messages, list) else []:
        if not isinstance(msg, dict):
            result.append(InternalMessage(role="user", parts=[unknown_part(msg)], raw={}))
            continue
        role = msg.get("role", "user")
        if role not in ("user", "assistant"):
            role = "user"
        result.append(InternalMessage(role=role, parts=_anthropic_content_to_parts(msg.get("content", "")), raw=dict(msg)))
    return result


def _custom_argument_field(name: str) -> str:
    return "patch" if name == "apply_patch" else "input"


def _custom_tool_arguments(item: dict[str, Any], custom_tools: dict[str, dict[str, str]]) -> str:
    name = str(item.get("name") or "")
    argument_field = custom_tools.get(name, {}).get("argument_field") or _custom_argument_field(name)
    return json.dumps({argument_field: item.get("input") or ""}, ensure_ascii=False)


def responses_input_to_ir(
    input_data: Any,
    instructions: str = "",
    custom_tools: dict[str, dict[str, str]] | None = None,
) -> list[InternalMessage]:
    custom_tools = custom_tools or {}
    if isinstance(input_data, str):
        messages = []
        if instructions:
            messages.append(InternalMessage(role="system", parts=[text_part(instructions)], raw={"instructions": instructions}))
        messages.append(InternalMessage(role="user", parts=[text_part(input_data)], raw={"input": input_data}))
        return messages
    messages = []
    if instructions:
        messages.append(InternalMessage(role="system", parts=[text_part(instructions)], raw={"instructions": instructions}))
    if not isinstance(input_data, list):
        return messages

    last_tool_assistant_idx = None
    tool_call_assistant_idx = {}
    # Codex 的典型序列是 [reasoning, function_call, ...]，reasoning 出现在它所属的
    # function_call 组之前；先暂存，等下一个 assistant/function_call 消息出现时再挂载。
    pending_reasoning: list[str] = []
    # 仅允许 reasoning item 回填到"紧随其后、尚未产生工具输出"的 function_call 组。
    reasoning_backfill_ok = False
    i = 0
    while i < len(input_data):
        item = input_data[i]
        if not isinstance(item, dict):
            i += 1
            continue
        item_type = item.get("type", "")

        if item_type == "additional_tools":
            i += 1
            continue

        if item_type == "message" or (not item_type and "role" in item):
            role = item.get("role", "user")
            if role == "developer":
                role = "system"
            if role not in ("system", "user", "assistant", "tool"):
                role = "user"
            # 任何 message item 都打断"reasoning 紧跟 function_call"的相邻性。
            reasoning_backfill_ok = False
            parts = _parts_from_responses_content(item.get("content", ""))
            rc = item.get("reasoning_content")
            if role == "assistant" and pending_reasoning:
                combined = "\n\n".join([*pending_reasoning, *([rc] if rc else [])])
                pending_reasoning.clear()
                rc = combined
            elif role != "assistant" and pending_reasoning:
                # reasoning 归属于紧随其后的 assistant 回合；中间插入 user/system
                # 消息后，暂存的 reasoning 已过期，不得跨回合误挂。
                pending_reasoning.clear()
            if role == "assistant" and rc:
                parts.insert(0, reasoning_part(rc, raw=rc))
            if role == "system":
                append_system_text(messages, _text_from_parts(parts) or "", raw=dict(item))
            else:
                messages.append(InternalMessage(role=role, parts=parts, raw=dict(item)))
            i += 1

        elif "role" in item:
            role = item.get("role", "user")
            if role == "developer":
                role = "system"
            if role not in ("system", "user", "assistant", "tool"):
                role = "user"
            reasoning_backfill_ok = False
            parts = _parts_from_responses_content(item.get("content", ""))
            if role == "assistant" and pending_reasoning:
                parts.insert(0, reasoning_part("\n\n".join(pending_reasoning), raw=dict(item)))
                pending_reasoning.clear()
            elif role != "assistant" and pending_reasoning:
                pending_reasoning.clear()
            if role == "system":
                append_system_text(messages, _text_from_parts(parts) or "", raw=dict(item))
            else:
                messages.append(InternalMessage(role=role, parts=parts, raw=dict(item)))
            i += 1

        elif item_type in ("function_call", "custom_tool_call"):
            tool_parts = []
            fc_items = []
            while i < len(input_data) and isinstance(input_data[i], dict) and input_data[i].get("type") in ("function_call", "custom_tool_call"):
                fc = input_data[i]
                fc_items.append(fc)
                fc_type = fc.get("type")
                raw_arguments = _custom_tool_arguments(fc, custom_tools) if fc_type == "custom_tool_call" else fc.get("arguments", "")
                tool_parts.append(tool_call_part(
                    fc.get("call_id", ""),
                    fc.get("name", ""),
                    _parse_arguments(raw_arguments),
                    raw_arguments=raw_arguments,
                    raw=dict(fc),
                ))
                i += 1
            rc = next((fc.get("reasoning_content") for fc in fc_items if isinstance(fc, dict) and fc.get("reasoning_content")), None)
            if pending_reasoning:
                combined = "\n\n".join([*pending_reasoning, *([rc] if rc else [])])
                pending_reasoning.clear()
                rc = combined
            if messages and messages[-1].role == "assistant" and not any(part.kind == "tool_call" for part in messages[-1].parts):
                prev = messages[-1]
                # 保留上一条 assistant 的可见正文：OpenAI/Anthropic 都允许 content 与
                # tool_calls 共存，改写成 reasoning 会让正文在多数上游丢失。
                if rc and not any(part.kind == "reasoning" for part in prev.parts):
                    prev.parts.insert(0, reasoning_part(rc, raw=rc))
                prev.parts.extend(tool_parts)
                last_tool_assistant_idx = len(messages) - 1
            else:
                parts = []
                if rc:
                    parts.append(reasoning_part(rc, raw=rc))
                parts.extend(tool_parts)
                messages.append(InternalMessage(role="assistant", parts=parts, raw={"type": "function_call_group", "items": fc_items}))
                last_tool_assistant_idx = len(messages) - 1
            reasoning_backfill_ok = True
            for part in tool_parts:
                if part.tool_call_id:
                    tool_call_assistant_idx[str(part.tool_call_id)] = last_tool_assistant_idx

        elif item_type in ("function_call_output", "custom_tool_call_output"):
            reasoning_backfill_ok = False
            call_id = str(item.get("call_id", ""))
            rc = item.get("reasoning_content")
            assistant_idx = tool_call_assistant_idx.get(call_id, last_tool_assistant_idx)
            if rc and assistant_idx is not None:
                assistant = messages[assistant_idx]
                if assistant.role == "assistant" and not any(part.kind == "reasoning" for part in assistant.parts):
                    assistant.parts.insert(0, reasoning_part(rc, raw=rc))
            messages.append(InternalMessage(
                role="tool",
                parts=[tool_result_part(call_id, _parts_from_responses_content(item.get("output", "")), raw=dict(item))],
                raw=dict(item),
            ))
            i += 1

        elif item_type == "reasoning":
            rc = _reasoning_text(item.get("reasoning_content") or item.get("summary") or item.get("text") or item.get("content"))
            if rc:
                attached = False
                # 紧跟在 function_call 之后（尚未出现工具输出）的 reasoning 回填到该组。
                if reasoning_backfill_ok and last_tool_assistant_idx is not None:
                    assistant = messages[last_tool_assistant_idx]
                    if assistant.role == "assistant" and not any(part.kind == "reasoning" for part in assistant.parts):
                        assistant.parts.insert(0, reasoning_part(rc, raw=dict(item)))
                        attached = True
                if not attached:
                    pending_reasoning.append(rc)
            i += 1

        elif item_type == "input_image":
            part = _parts_from_responses_content([item])[0]
            for msg in reversed(messages):
                if msg.role == "user":
                    msg.parts.append(part)
                    break
            else:
                messages.append(InternalMessage(role="user", parts=[part], raw=dict(item)))
            i += 1

        else:
            i += 1
    return messages


def _tool_result_is_error(part: InternalPart) -> bool:
    if part.extensions.get("is_error"):
        return True
    return bool(isinstance(part.raw, dict) and part.raw.get("is_error"))


def _merge_openai_system_contents(contents: list[Any]) -> Any:
    if not contents:
        return ""
    if all(isinstance(item, str) for item in contents):
        return "\n\n".join(item for item in contents if item)
    merged: list[Any] = []
    for item in contents:
        if isinstance(item, list):
            merged.extend(item)
        elif isinstance(item, str) and item:
            merged.append({"type": "text", "text": item})
        elif item not in (None, ""):
            merged.append(item)
    return merged or ""


def ir_to_openai_messages(
    messages: list[InternalMessage],
    *,
    include_reasoning_content: bool = True,
) -> list[dict[str, Any]]:
    result = []
    # llama.cpp/Qwen templates reject both late system turns and more than one
    # system turn. Collapse every system message into a single leading prompt.
    system_contents: list[Any] = []
    conversation = [msg for msg in (messages or []) if msg.role != "system"]
    for msg in messages or []:
        if msg.role == "system":
            system_contents.append(_parts_to_openai_content(msg.parts))
    if system_contents:
        result.append({"role": "system", "content": _merge_openai_system_contents(system_contents)})
    index = 0
    while index < len(conversation):
        msg = conversation[index]
        if msg.role in ("user", "tool") and any(part.kind == "tool_result" for part in msg.parts):
            response_start = index
            response_messages = []
            while index < len(conversation):
                candidate = conversation[index]
                if candidate.role not in ("user", "tool") or not any(part.kind == "tool_result" for part in candidate.parts):
                    break
                response_messages.append(candidate)
                index += 1

            tool_results = [
                part
                for response_message in response_messages
                for part in response_message.parts
                if part.kind == "tool_result"
            ]
            if response_start > 0:
                previous = conversation[response_start - 1]
                if previous.role == "assistant":
                    call_order = {
                        part.tool_call_id: position
                        for position, part in enumerate(previous.parts)
                        if part.kind == "tool_call" and part.tool_call_id
                    }
                    if call_order:
                        tool_results.sort(key=lambda part: call_order.get(part.tool_call_id, len(call_order)))

            hoisted_images: list[InternalPart] = []
            for part in tool_results:
                text_parts = [sub for sub in part.parts if sub.kind != "image"]
                image_parts = [sub for sub in part.parts if sub.kind == "image"]
                hoisted_images.extend(image_parts)
                content = _parts_to_openai_content(text_parts)
                if isinstance(content, str):
                    if not content and image_parts:
                        content = "[tool returned image]"
                    if _tool_result_is_error(part) and not content.lstrip().lower().startswith("[error"):
                        content = f"[error] {content}" if content else "[error] (tool output)"
                elif isinstance(content, list) and _tool_result_is_error(part):
                    content = [{"type": "text", "text": "[error]"}, *content]
                result.append({"role": "tool", "tool_call_id": part.tool_call_id, "content": content or "(tool output)"})
            pending_user_parts: list[InternalPart] = list(hoisted_images)
            for response_message in response_messages:
                if response_message.role != "user":
                    continue
                pending_user_parts.extend(part for part in response_message.parts if part.kind != "tool_result")
            if pending_user_parts:
                result.append({"role": "user", "content": _parts_to_openai_content(pending_user_parts)})
            continue

        out = {"role": msg.role}
        content = _parts_to_openai_content(msg.parts)
        out["content"] = (content or None) if msg.role == "assistant" else content

        tool_calls = []
        for part in msg.parts:
            if part.kind == "tool_call":
                raw_args = part.raw_arguments
                if raw_args is None:
                    raw_args = json.dumps(part.arguments if part.arguments is not None else {}, ensure_ascii=False)
                elif not isinstance(raw_args, str):
                    raw_args = json.dumps(raw_args, ensure_ascii=False)
                raw_args = coerce_tool_arguments_json(raw_args)
                tool_calls.append({
                    "id": part.tool_call_id,
                    "type": "function",
                    "function": {"name": part.name, "arguments": raw_args},
                })
        if tool_calls:
            out["tool_calls"] = tool_calls
            if msg.role == "assistant" and not out.get("content"):
                out["content"] = None

        # include_reasoning_content=False：上游声明不接受消息级 reasoning_content
        # 扩展（严格 OpenAI 官方会 400），投影时剥离（bug-2026-10-05 L-1）。
        if include_reasoning_content:
            reasoning = "\n".join(part.text for part in msg.parts if part.kind == "reasoning" and part.text)
            if reasoning:
                out["reasoning_content"] = reasoning
        result.append(out)
        index += 1
    return result


def _append_anthropic_user_blocks(anthropic_messages: list[dict[str, Any]], blocks: list[dict[str, Any]]) -> None:
    if not blocks:
        return
    if anthropic_messages and anthropic_messages[-1].get("role") == "user":
        prev_content = anthropic_messages[-1].get("content")
        if isinstance(prev_content, list):
            prev_content.extend(blocks)
            return
        if isinstance(prev_content, str):
            anthropic_messages[-1]["content"] = ([{"type": "text", "text": prev_content}] if prev_content else []) + blocks
            return
    anthropic_messages.append({"role": "user", "content": list(blocks)})


def ir_to_anthropic_messages(messages: list[InternalMessage]) -> tuple[list[dict[str, Any]], Any]:
    anthropic_messages = []
    system_parts = []
    for msg in messages or []:
        if msg.role == "system":
            system_parts.extend(_parts_to_anthropic_content(msg.parts))
        elif msg.role == "user":
            content = _parts_to_anthropic_content(msg.parts)
            if not msg.parts and anthropic_messages and anthropic_messages[-1].get("role") == "user":
                continue
            _append_anthropic_user_blocks(anthropic_messages, content)
        elif msg.role == "assistant":
            content = _parts_to_anthropic_content(msg.parts)
            # 仅当消息本来有内容、但全部是被丢弃的无签名 reasoning 时才跳过：
            # 空 content 会被 Anthropic 以 "non-empty content" 拒绝；而原本就空的
            # 消息保持既有行为（空文本块），不扩大语义变更面。
            if (
                all(block.get("type") == "text" and not block.get("text") for block in content)
                and any(part.kind == "reasoning" for part in msg.parts)
            ):
                continue
            anthropic_messages.append({"role": "assistant", "content": content})
        elif msg.role == "tool":
            tool_blocks = []
            for part in msg.parts:
                if part.kind == "tool_result":
                    block = {"type": "tool_result", "tool_use_id": part.tool_call_id, "content": _anthropic_tool_result_content(part.parts)}
                    if _tool_result_is_error(part):
                        block["is_error"] = True
                    if part.extensions.get("cache_control"):
                        block["cache_control"] = part.extensions["cache_control"]
                    tool_blocks.append(block)
            _append_anthropic_user_blocks(anthropic_messages, tool_blocks)
    system = ""
    if system_parts:
        if all(part.get("type") == "text" and not part.get("cache_control") for part in system_parts):
            system = "\n\n".join(part.get("text", "") for part in system_parts if part.get("text"))
        else:
            system = system_parts
    return anthropic_messages, system


def _parts_to_anthropic_content(parts: list[InternalPart]) -> list[dict[str, Any]]:
    content = []
    for part in parts or []:
        if part.kind == "text":
            block = {"type": "text", "text": part.text}
            if part.extensions.get("cache_control"):
                block["cache_control"] = part.extensions["cache_control"]
            content.append(block)
        elif part.kind == "image":
            _append_anthropic_image_content(content, part)
        elif part.kind == "tool_call":
            args = part.arguments if part.arguments is not None else _parse_arguments(part.raw_arguments)
            if isinstance(args, str):
                args = _parse_arguments(args)
            if not isinstance(args, dict):
                # Anthropic 要求 tool_use.input 必须是对象；合法但顶层为
                # array/string/number 的 OpenAI 参数需要保留语义并包成对象。
                args = {"value": args} if args is not None else {}
            block = {"type": "tool_use", "id": part.tool_call_id, "name": part.name, "input": args}
            if part.extensions.get("cache_control"):
                block["cache_control"] = part.extensions["cache_control"]
            content.append(block)
        elif part.kind == "tool_result":
            block = {"type": "tool_result", "tool_use_id": part.tool_call_id, "content": _anthropic_tool_result_content(part.parts)}
            if _tool_result_is_error(part):
                block["is_error"] = True
            if part.extensions.get("cache_control"):
                block["cache_control"] = part.extensions["cache_control"]
            content.append(block)
        elif part.kind == "reasoning":
            if part.extensions.get("redacted") or (isinstance(part.raw, dict) and part.raw.get("type") == "redacted_thinking"):
                data = part.extensions.get("data")
                if not data and isinstance(part.raw, dict):
                    data = part.raw.get("data", "")
                content.append({"type": "redacted_thinking", "data": data or ""})
            else:
                signature = part.extensions.get("signature")
                if not signature and isinstance(part.raw, dict):
                    signature = part.raw.get("signature")
                if signature:
                    content.append({"type": "thinking", "thinking": part.text, "signature": signature})
                # 无签名的 thinking 块会被 Anthropic 上游以 400 拒绝（扩展思考多轮
                # 要求回传带签名块），这里直接丢弃，避免把跨协议转换来的
                # reasoning_content 变成非法载荷。
        elif part.raw is not None:
            if isinstance(part.raw, dict) and part.raw.get("type") == "document":
                content.append(dict(part.raw))
            else:
                text = _unknown_part_text(part.raw)
                if text:
                    content.append({"type": "text", "text": text})
    return content or [{"type": "text", "text": ""}]
