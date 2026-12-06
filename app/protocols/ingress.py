import copy
import json
from typing import Any

from fastapi import HTTPException

from app.config import get_default
from app.services.logger import get_logger

_app_log = get_logger("app")
from app.core.types import InternalRequest, is_valid_tool_choice, tools_from_chat
from app.protocols.ir import (
    anthropic_messages_to_ir,
    openai_messages_to_ir,
    responses_input_to_ir,
)
from app.core.text import strip_billing_header
from app.protocols.responses_features import request_flags as responses_request_flags


_INCOMPLETE_JSON_PREFIXES = ("{", "[", '"')

_TOOLS_ERROR_DETAIL = 'tools must be a list of tool objects, each {"type": "function", ...}'
_TOOL_CHOICE_ERROR_DETAIL = (
    'tool_choice must be null, one of "auto"/"none"/"required", '
    'or an object with a valid "type"'
)


def _validate_client_tool_fields(body: dict[str, Any], *, strict_tool_choice: bool = True) -> None:
    """入口单点校验 tools / tool_choice 形状，非法一律 400。

    两类客户端输入错误曾被报成网关故障：

    * ``body.get("tools", [])`` 的默认值只在**键缺失**时生效。客户端显式传
      ``null`` 或标量时，``len()``、切片与 ``tools_from_chat()`` 的迭代会抛
      TypeError，把请求打成裸 500——其中三处崩点还位于日志表达式里。
      诊断代码不应该有能力让请求失败，因此入口先拦，日志侧另有
      ``_tools_count`` / ``_tools_preview`` 兜底。
    * 非法 ``tool_choice`` 被原样透传给下游客户端库，库侧校验异常被归类为
      upstream failure（500「请联系管理员」），但请求根本没有发出去，
      会把排查引向上游，并可能触发 fallback 层无意义的同目标重试。

    判定规则与 ``core.types.is_valid_tool_choice`` 共用，适配器侧同源。
    """
    if "tools" in body and not isinstance(body.get("tools"), list):
        raise HTTPException(status_code=400, detail=_TOOLS_ERROR_DETAIL)
    if "tool_choice" in body and not is_valid_tool_choice(
        body.get("tool_choice"), strict_dict_types=strict_tool_choice,
    ):
        _app_log.warning(
            "[ingress] rejected malformed tool_choice type=%s value=%r",
            type(body.get("tool_choice")).__name__, body.get("tool_choice"),
        )
        raise HTTPException(status_code=400, detail=_TOOL_CHOICE_ERROR_DETAIL)


def _count_if_list(value: Any) -> int:
    """日志用的安全计数。

    ``body.get("messages", [])`` 的默认值只在键缺失时生效，客户端显式传
    ``null`` 或标量时 ``len()`` 会抛 TypeError——与 F1 同一 bug 类，只是字段
    不同。诊断代码不应该具备让请求失败的能力。
    """
    return len(value) if isinstance(value, list) else 0


def _validate_messages_field(body: dict[str, Any]) -> None:
    """messages 必须缺席或为 list；显式 null/标量一律 400。

    只给真正消费 ``messages`` 字段的两个入口用（chat_completions / messages）；
    ``/completions`` 用 ``prompt``、``/responses`` 用 ``input``，不得因为一个
    无关的同名残留字段而拒请求。
    """
    if "messages" in body and not isinstance(body.get("messages"), list):
        raise HTTPException(
            status_code=400,
            detail='messages must be a list of message objects, each {"role": ..., "content": ...}',
        )


def _validate_instructions_field(body: dict[str, Any]) -> None:
    """instructions 缺席/null/字符串之外一律 400（bug-2026-10-05 M-13）。

    旧实现把任意真值直传给 text_part/日志表达式，int 在 len() 处 TypeError → 裸
    500，dict 则把非字符串正文带进 IR 在更深处崩——都是“客户端输入被报成
    服务器故障”同一故障类，在入口单点拦成 400。
    """
    instructions = body.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise HTTPException(status_code=400, detail="instructions must be a string")


def thinking_fields_from_body(body: dict[str, Any] | None) -> dict[str, Any]:
    """Whitelist thinking controls from Chat, Completions, Messages, or Responses.

    Chat clients send top-level reasoning_effort. Responses clients such as
    Codex send nested reasoning.effort. Both must land in InternalRequest.extra
    and request-log details without leaking the rest of raw_body.
    """
    if not isinstance(body, dict):
        return {}
    fields: dict[str, Any] = {}
    for key in ("reasoning_effort", "chat_template_kwargs", "enable_thinking"):
        if key in body:
            fields[key] = body[key]
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and "reasoning_effort" not in fields:
        effort = reasoning.get("effort")
        if effort is not None and effort != "":
            fields["reasoning_effort"] = effort
    anthropic_thinking = body.get("thinking")
    if isinstance(anthropic_thinking, dict):
        fields["anthropic_thinking"] = dict(anthropic_thinking)
        if "enable_thinking" not in fields:
            thinking_type = str(anthropic_thinking.get("type") or "").lower()
            if thinking_type in ("enabled", "adaptive"):
                fields["enable_thinking"] = True
            elif thinking_type == "disabled":
                fields["enable_thinking"] = False
    if "enable_thinking" not in fields:
        template_kwargs = fields.get("chat_template_kwargs")
        if isinstance(template_kwargs, dict) and "enable_thinking" in template_kwargs:
            fields["enable_thinking"] = template_kwargs["enable_thinking"]
        elif "reasoning_effort" in fields:
            fields["enable_thinking"] = str(fields["reasoning_effort"]).lower() not in (
                "", "none", "off", "false", "0"
            )
    return fields


def _validate_numeric_field(body: dict[str, Any], key: str, *, allow_negative: bool = False) -> None:
    """数值字段只接受 JSON 数字（bool 不是数字）。

    旧实现把 "100"/true/dict 原样透传，到 lite_llm 的 max()/litellm 参数层
    才 TypeError → 裸 500（bug-2026-10-05 L-2）。入口单点拦成 400；范围
    （0/负数）维持既有语义不变，仍由下游/上游处理。
    """
    value = body.get(key)
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HTTPException(status_code=400, detail=f"{key} must be a number")


def _max_tokens_from_body(body: dict[str, Any]) -> int:
    for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        _validate_numeric_field(body, key)
    max_tokens = body.get("max_tokens")
    if max_tokens is None:
        max_tokens = body.get("max_completion_tokens")
    if max_tokens is None:
        max_tokens = body.get("max_output_tokens")
    if max_tokens is None:
        max_tokens = get_default("max_tokens", 16384)
    return max_tokens


def _max_tokens_specified(body: dict[str, Any]) -> bool:
    """客户端是否显式给出了输出上限。

    只有未指定时策略层才允许注入/上调默认预算；显式传值（含 0）一律尊重原意。
    """
    return any(body.get(key) is not None for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"))


def _temperature_from_body(body: dict[str, Any]):
    _validate_numeric_field(body, "temperature")
    if "temperature" in body:
        return body.get("temperature")
    if body.get("top_p") is not None:
        return None
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and str(thinking.get("type") or "").lower() in ("enabled", "adaptive"):
        return None
    return get_default("temperature", 0.7)


def _completion_prompt_to_text(prompt: Any) -> str:
    if isinstance(prompt, list):
        return "\n".join(str(item) for item in prompt)
    if prompt is None:
        return ""
    return str(prompt)


def _strip_schema_extra_fields(schema: Any) -> Any:
    if not isinstance(schema, dict):
        return schema
    cleaned = {key: _strip_schema_extra_fields(value) for key, value in schema.items() if key != "additionalProperties"}
    return cleaned


def _chat_function_parameters(schema: dict[str, Any]) -> dict[str, Any]:
    """Make only the function-schema root Chat-compatible.

    Keep nested JSON Schema semantics intact.  Some OpenAI-compatible
    providers reject a missing root ``required`` as though it were null, and
    require the root itself to declare ``type: object`` instead of an
    ``anyOf``/``oneOf`` of object variants.
    """
    cleaned = _strip_schema_extra_fields(copy.deepcopy(schema))

    def resolve_ref(node: dict[str, Any]) -> dict[str, Any] | None:
        ref = node.get("$ref")
        if not isinstance(ref, str) or not ref.startswith("#/"):
            return None
        target: Any = cleaned
        for part in ref[2:].split("/"):
            if not isinstance(target, dict):
                return None
            target = target.get(part.replace("~1", "/").replace("~0", "~"))
        return target if isinstance(target, dict) else None

    def root_properties(node: Any, seen: set[int] | None = None) -> dict[str, Any]:
        """Collect properties through root combiners without walking property values."""
        if not isinstance(node, dict):
            return {}
        seen = seen or set()
        marker = id(node)
        if marker in seen:
            return {}
        seen.add(marker)

        properties: dict[str, Any] = {}

        def merge(incoming: dict[str, Any]) -> None:
            for name, definition in incoming.items():
                definition = copy.deepcopy(definition)
                current = properties.get(name)
                if current is None:
                    properties[name] = definition
                elif current != definition:
                    variants = current.get("anyOf") if isinstance(current, dict) and set(current) == {"anyOf"} else None
                    if not isinstance(variants, list):
                        variants = [current]
                    if definition not in variants:
                        properties[name] = {"anyOf": [*variants, definition]}

        if isinstance(node.get("properties"), dict):
            merge(node["properties"])
        referenced = resolve_ref(node)
        if referenced is not None:
            merge(root_properties(referenced, seen))
        for combiner in ("allOf", "anyOf", "oneOf"):
            branches = node.get(combiner)
            if isinstance(branches, list):
                for branch in branches:
                    merge(root_properties(branch, seen))
        return properties

    # A JSON Schema may declare ``type: object`` and still put the actual
    # variants in a root anyOf/oneOf.  Chat providers validate that union as
    # the function root and reject it, so root combiners take precedence over
    # the otherwise-valid object fast path.
    has_root_union = any(isinstance(cleaned.get(key), list) for key in ("anyOf", "oneOf"))
    if has_root_union:
        result = {
            key: copy.deepcopy(value)
            for key, value in cleaned.items()
            if key not in ("type", "properties", "required", "anyOf", "oneOf", "allOf", "additionalProperties")
        }
        result.update({"type": "object", "properties": root_properties(cleaned), "required": []})
        return result

    if cleaned.get("type") == "object" or isinstance(cleaned.get("properties"), dict):
        cleaned["type"] = "object"
        if not isinstance(cleaned.get("required"), list):
            cleaned["required"] = []
        return cleaned

    # Function arguments must have an object root in Chat Completions.  This
    # also handles a root $ref/allOf whose referenced schema omits an explicit
    # object type.
    properties = root_properties(cleaned)
    result = {
        key: copy.deepcopy(value)
        for key, value in cleaned.items()
        if key not in ("type", "properties", "required", "$ref", "allOf", "additionalProperties")
    }
    result.update({"type": "object", "properties": properties, "required": []})
    return result


def _normalize_chat_tool(tool: dict[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(tool)
    function = normalized.get("function")
    if isinstance(function, dict) and isinstance(function.get("parameters"), dict):
        function["parameters"] = _chat_function_parameters(function["parameters"])
    return normalized


def _custom_tool_argument_field(tool: dict[str, Any]) -> str:
    name = str(tool.get("name") or "")
    if name == "apply_patch":
        return "patch"
    return "input"


def _custom_tool_parameters(tool: dict[str, Any]) -> dict[str, Any]:
    argument_field = _custom_tool_argument_field(tool)
    return {
        "type": "object",
        "properties": {
            argument_field: {
                "type": "string",
                "description": "Raw custom tool input.",
            }
        },
        "required": [argument_field],
    }


def _colliding_namespace_tool_names(tools: list[Any] | None) -> set[str]:
    seen_namespaces: dict[str, set[str]] = {}
    for tool in tools or []:
        if not isinstance(tool, dict) or tool.get("type") != "namespace":
            continue
        namespace = str(tool.get("name") or "")
        for sub_tool in tool.get("tools") or []:
            if not isinstance(sub_tool, dict):
                continue
            sub_name = str(sub_tool.get("name") or "")
            if sub_name:
                seen_namespaces.setdefault(sub_name, set()).add(namespace)
    return {name for name, nss in seen_namespaces.items() if len(nss) > 1}


def _namespace_tool_name(namespace: str, name: str, *, colliding_names: set[str] | None = None) -> str:
    """Return the Chat-facing name for a Responses namespace function.

    Keep the original function name so Chat Completions models continue to see
    Codex tools such as spawn_agent or imagegen, qualifying only when the same
    short name appears across multiple namespaces.
    """
    if colliding_names and name in colliding_names and namespace:
        return f"{namespace}__{name}"
    return name


def _namespace_map_key(namespace: str, name: str) -> str:
    if namespace and name:
        return f"{namespace}.{name}"
    return name


def _responses_custom_tool_to_chat_tool(tool: dict[str, Any], *, override_name: str | None = None) -> dict[str, Any] | None:
    name = override_name or str(tool.get("name") or "")
    if not name:
        return None
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": tool.get("description") or "Provide the raw custom tool input.",
            "parameters": _custom_tool_parameters(tool),
        },
    }


def responses_tools_to_chat_tools(tools: list[Any] | None) -> list[dict[str, Any]]:
    converted = []
    names: set[str] = set()
    colliding_names = _colliding_namespace_tool_names(tools)

    def append_unique(tool: dict[str, Any]) -> None:
        function = tool.get("function") if isinstance(tool.get("function"), dict) else {}
        name = str(function.get("name") or "")
        if name and name in names:
            return
        if name:
            names.add(name)
        converted.append(tool)

    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        if "function" in tool:
            append_unique(_normalize_chat_tool(tool))
            continue
        tool_type = tool.get("type")
        if tool_type == "namespace":
            namespace = str(tool.get("name") or "")
            for sub_tool in tool.get("tools") or []:
                if not isinstance(sub_tool, dict):
                    continue
                sub_type = sub_tool.get("type")
                sub_name = _namespace_tool_name(
                    namespace, str(sub_tool.get("name") or ""), colliding_names=colliding_names,
                )
                if sub_type == "function":
                    append_unique(_responses_function_tool_to_chat_tool(
                        sub_tool,
                        override_name=sub_name,
                    ))
                elif sub_type == "custom":
                    converted_custom = _responses_custom_tool_to_chat_tool(
                        sub_tool,
                        override_name=sub_name,
                    )
                    if converted_custom:
                        append_unique(converted_custom)
            continue
        if tool_type == "custom":
            converted_custom = _responses_custom_tool_to_chat_tool(tool)
            if converted_custom:
                append_unique(converted_custom)
            continue
        if tool_type != "function":
            continue
        append_unique(_responses_function_tool_to_chat_tool(tool))
    return converted


def _responses_function_tool_to_chat_tool(tool: dict[str, Any], *, override_name: str | None = None) -> dict[str, Any]:
    function_fields = {
        key: copy.deepcopy(value)
        for key, value in tool.items()
        if key not in ("type", "strict", "additionalProperties")
    }
    if override_name:
        function_fields["name"] = override_name
    params = function_fields.get("parameters")
    if isinstance(params, dict):
        function_fields["parameters"] = _chat_function_parameters(params)
    return {"type": "function", "function": function_fields}


def _responses_request_tools(body: dict[str, Any]) -> list[dict[str, Any]]:
    tools = []
    if isinstance(body.get("tools"), list):
        tools.extend(tool for tool in body["tools"] if isinstance(tool, dict))
    input_data = body.get("input")
    if isinstance(input_data, list):
        tools.extend(_responses_additional_tools_from_input(input_data))
    return tools


def _register_custom_tool_aliases(
    custom_tools: dict[str, dict[str, str]],
    tool: dict[str, Any],
    *,
    namespace: str = "",
    colliding_names: set[str] | None = None,
) -> None:
    name = str(tool.get("name") or "")
    if not name:
        return
    mapped = {"name": name, "argument_field": _custom_tool_argument_field(tool)}
    if not (colliding_names and name in colliding_names):
        custom_tools[name] = mapped
    if namespace:
        custom_tools[f"{namespace}__{name}"] = mapped
        custom_tools[_namespace_map_key(namespace, name)] = mapped
        custom_tools[f"{namespace}-{name}"] = mapped


def responses_tool_maps(tools: list[Any] | None) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    namespace_tools: dict[str, dict[str, str]] = {}
    custom_tools: dict[str, dict[str, str]] = {}
    colliding_names = _colliding_namespace_tool_names(tools)
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        tool_type = tool.get("type")
        name = str(tool.get("name") or "")
        if tool_type == "namespace" and name:
            for sub_tool in tool.get("tools") or []:
                if not isinstance(sub_tool, dict):
                    continue
                sub_type = sub_tool.get("type")
                sub_name = str(sub_tool.get("name") or "")
                if not sub_name:
                    continue
                if sub_type == "custom":
                    _register_custom_tool_aliases(
                        custom_tools, sub_tool, namespace=name, colliding_names=colliding_names,
                    )
                    continue
                if sub_type != "function":
                    continue
                mapped = {"namespace": name, "name": sub_name}
                if sub_name not in colliding_names:
                    namespace_tools[sub_name] = mapped
                namespace_tools[f"{name}__{sub_name}"] = mapped
                namespace_tools[_namespace_map_key(name, sub_name)] = mapped
                namespace_tools[f"{name}-{sub_name}"] = mapped
        elif tool_type == "custom" and name:
            _register_custom_tool_aliases(custom_tools, tool)
        elif tool_type == "function" and name == "apply_patch":
            custom_tools[name] = {"name": name, "argument_field": _single_string_parameter_name(tool) or _custom_tool_argument_field(tool)}
    return namespace_tools, custom_tools


def _single_string_parameter_name(tool: dict[str, Any]) -> str | None:
    params = tool.get("parameters")
    if not isinstance(params, dict):
        return None
    props = params.get("properties")
    if not isinstance(props, dict) or len(props) != 1:
        return None
    name, schema = next(iter(props.items()))
    if isinstance(schema, dict) and schema.get("type") == "string":
        return str(name)
    return None


def custom_tool_input_from_arguments(arguments: Any, argument_field: str) -> str:
    if isinstance(arguments, dict):
        value = arguments.get(argument_field)
        return value if isinstance(value, str) else json.dumps(arguments, ensure_ascii=False)
    raw = str(arguments or "")
    try:
        parsed = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        if raw.lstrip().startswith(_INCOMPLETE_JSON_PREFIXES):
            return ""
        return raw
    if isinstance(parsed, dict) and isinstance(parsed.get(argument_field), str):
        return parsed[argument_field]
    return raw


def _responses_additional_tools_from_input(input_data: Any) -> list[dict[str, Any]]:
    additional_tools = []
    if not isinstance(input_data, list):
        return additional_tools

    for item in input_data:
        if not isinstance(item, dict) or item.get("type") != "additional_tools":
            continue
        tools = item.get("tools")
        if not isinstance(tools, list):
            continue
        for tool in tools:
            if isinstance(tool, dict):
                additional_tools.append(dict(tool))
    return additional_tools


def chat_completions_to_internal(body: dict[str, Any]) -> InternalRequest:
    model = body.get("model")
    _validate_client_tool_fields(body)
    _validate_messages_field(body)
    _app_log.debug("[ingress] chat_completions model=%s stream=%s msgs=%d tools=%s",
                   model, body.get("stream"), _count_if_list(body.get("messages")), bool(body.get("tools")))
    extra_keys = {
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "response_format",
        "user",
        "parallel_tool_calls",
    }
    extra = {key: body[key] for key in extra_keys if key in body}
    text_cfg = body.get("text")
    if isinstance(text_cfg, dict) and isinstance(text_cfg.get("format"), dict) and "response_format" not in extra:
        fmt = text_cfg["format"]
        fmt_type = fmt.get("type")
        if fmt_type == "json_object":
            extra["response_format"] = {"type": "json_object"}
        elif fmt_type == "json_schema":
            if isinstance(fmt.get("json_schema"), dict):
                extra["response_format"] = copy.deepcopy(fmt)
            else:
                schema_body = {k: copy.deepcopy(v) for k, v in fmt.items() if k != "type"}
                extra["response_format"] = {"type": "json_schema", "json_schema": schema_body}
    extra.update(thinking_fields_from_body(body))
    tool_choice = body.get("tool_choice")
    if tool_choice is not None:
        extra["tool_choice"] = tool_choice
    messages = openai_messages_to_ir(body.get("messages", []))
    return InternalRequest(
        endpoint="chat_completions",
        requested_model=model,
        target_model=model,
        messages=messages,
        provider_id=body.get("provider_id", ""),
        tools=tools_from_chat(body.get("tools")),
        tool_choice=tool_choice,
        stream=body.get("stream", False),
        temperature=_temperature_from_body(body),
        max_tokens=_max_tokens_from_body(body),
        previous_response_id=body.get("previous_response_id") or "",
        extra=extra,
        raw_body=body,
        metadata={"max_tokens_specified": _max_tokens_specified(body)},
    )


def completions_to_internal(body: dict[str, Any]) -> InternalRequest:
    model = body.get("model")
    _validate_client_tool_fields(body)
    prompt = _completion_prompt_to_text(body.get("prompt", ""))
    _app_log.debug("[ingress] completions model=%s stream=%s prompt_len=%d",
                   model, body.get("stream"), len(prompt))
    extra_keys = {
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "user",
    }
    extra = {key: body[key] for key in extra_keys if key in body}
    text_cfg = body.get("text")
    if isinstance(text_cfg, dict) and isinstance(text_cfg.get("format"), dict) and "response_format" not in extra:
        fmt = text_cfg["format"]
        fmt_type = fmt.get("type")
        if fmt_type == "json_object":
            extra["response_format"] = {"type": "json_object"}
        elif fmt_type == "json_schema":
            if isinstance(fmt.get("json_schema"), dict):
                extra["response_format"] = copy.deepcopy(fmt)
            else:
                schema_body = {k: copy.deepcopy(v) for k, v in fmt.items() if k != "type"}
                extra["response_format"] = {"type": "json_schema", "json_schema": schema_body}
    extra.update(thinking_fields_from_body(body))
    messages = openai_messages_to_ir([{"role": "user", "content": prompt}])
    return InternalRequest(
        endpoint="completions",
        requested_model=model,
        target_model=model,
        messages=messages,
        provider_id=body.get("provider_id", ""),
        stream=body.get("stream", False),
        temperature=_temperature_from_body(body),
        max_tokens=_max_tokens_from_body(body),
        extra=extra,
        raw_body=body,
        metadata={"prompt": prompt, "max_tokens_specified": _max_tokens_specified(body)},
    )


def anthropic_messages_to_internal(body: dict[str, Any]) -> InternalRequest:
    model = body.get("model")
    _validate_client_tool_fields(body)
    _validate_messages_field(body)
    _app_log.debug("[ingress] messages model=%s stream=%s msgs=%d tools=%s",
                   model, body.get("stream"), _count_if_list(body.get("messages")), bool(body.get("tools")))
    system_prompt = strip_billing_header(body.get("system", ""))
    anthropic_messages = body.get("messages", [])
    messages = anthropic_messages_to_ir(anthropic_messages, system_prompt)

    tool_choice = body.get("tool_choice")
    disable_parallel = False
    if isinstance(tool_choice, dict):
        disable_parallel = bool(tool_choice.get("disable_parallel_tool_use"))
        if tool_choice.get("type") in ("auto",) and not disable_parallel:
            tool_choice = None
    elif tool_choice == "auto":
        tool_choice = None

    # Preserve optional thinking controls when this endpoint is routed to an
    # OpenAI-compatible upstream. Responses-style reasoning.effort is mapped
    # onto reasoning_effort by thinking_fields_from_body().
    extra = thinking_fields_from_body(body)
    if disable_parallel:
        extra["parallel_tool_calls"] = False
    if "stop_sequences" in body:
        extra["stop"] = body["stop_sequences"]
    elif "stop" in body:
        extra["stop"] = body["stop"]
    for key in ("top_p", "top_k"):
        if key in body:
            extra[key] = body[key]

    return InternalRequest(
        endpoint="messages",
        requested_model=model,
        target_model=model,
        messages=messages,
        provider_id=body.get("provider_id", ""),
        system="",
        tools=tools_from_chat(body.get("tools")),
        tool_choice=tool_choice,
        stream=body.get("stream", False),
        temperature=_temperature_from_body(body),
        max_tokens=_max_tokens_from_body(body),
        previous_response_id=body.get("previous_response_id") or "",
        extra=extra,
        raw_body=body,
        metadata={"anthropic_input_count": len(anthropic_messages), "max_tokens_specified": _max_tokens_specified(body)},
    )


def responses_to_internal(body: dict[str, Any]) -> InternalRequest:
    model = body.get("model")
    # Responses 的 tool_choice 值空间更大且原生路径会回放整个 body，
    # 只拦不可能是任何协议合法形状的值（见 is_valid_tool_choice 注释）。
    _validate_client_tool_fields(body, strict_tool_choice=False)
    _validate_instructions_field(body)
    input_data = body.get("input", "")
    instructions = body.get("instructions") or ""
    input_count = _count_if_list(input_data)
    _app_log.debug("[ingress] responses model=%s stream=%s input_items=%d instructions_len=%d",
                   model, body.get("stream"), input_count, len(instructions))
    request_tools = _responses_request_tools(body)
    namespace_tools, custom_tools = responses_tool_maps(request_tools)
    messages = responses_input_to_ir(input_data, instructions, custom_tools=custom_tools)

    # Only Chat-compatible fields go in extra. The full cleaned body is retained
    # separately for a native Responses upstream and must never leak into Chat.
    extra_keys = {
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "response_format",
        "user",
        "parallel_tool_calls",
    }
    extra = {key: body[key] for key in extra_keys if key in body}
    text_cfg = body.get("text")
    if isinstance(text_cfg, dict) and isinstance(text_cfg.get("format"), dict) and "response_format" not in extra:
        fmt = text_cfg["format"]
        fmt_type = fmt.get("type")
        if fmt_type == "json_object":
            extra["response_format"] = {"type": "json_object"}
        elif fmt_type == "json_schema":
            if isinstance(fmt.get("json_schema"), dict):
                extra["response_format"] = copy.deepcopy(fmt)
            else:
                schema_body = {k: copy.deepcopy(v) for k, v in fmt.items() if k != "type"}
                extra["response_format"] = {"type": "json_schema", "json_schema": schema_body}
    extra.update(thinking_fields_from_body(body))

    if namespace_tools:
        extra["responses_namespace_tools"] = namespace_tools
    if custom_tools:
        extra["responses_custom_tools"] = custom_tools

    tool_choice = body.get("tool_choice")
    if tool_choice is not None:
        extra["tool_choice"] = tool_choice
    if tool_choice == "auto":
        tool_choice = None
        extra.pop("tool_choice", None)

    converted_tools = responses_tools_to_chat_tools(request_tools)
    if converted_tools:
        extra["tools"] = converted_tools

    return InternalRequest(
        endpoint="responses",
        requested_model=model,
        target_model=model,
        messages=messages,
        provider_id=body.get("provider_id", ""),
        system=instructions,
        tools=tools_from_chat(converted_tools),
        tool_choice=tool_choice,
        stream=body.get("stream", False),
        temperature=_temperature_from_body(body),
        max_tokens=_max_tokens_from_body(body),
        previous_response_id=body.get("previous_response_id") or "",
        extra=extra,
        raw_body=body,
        metadata={
            "input_is_list": isinstance(input_data, list),
            "instructions": instructions,
            "max_tokens_specified": _max_tokens_specified(body),
            "responses_native": {"request_body": copy.deepcopy(body)},
            # Responses wire-level request flags (协议边界，见 responses_features)。
            # 端点/策略代码只读这里，不再直接解析客户端原始 body。
            **responses_request_flags(body),
        },
    )
