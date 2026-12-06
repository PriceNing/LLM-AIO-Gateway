"""Stateless cross-turn loop guard for agentic multi-turn tool sessions.

Replaces the coarse ``tool_only_limit`` (which stripped ``tools`` and broke
both prompt prefix KV caches and template-native tool parsing) with three
complementary detectors scoped strictly to assistant/tool turns *after* the
last genuine user message:

1. ``consecutive_tool_repeat``: N consecutive turns emit the same canonical
   ``(tool_name, arguments)`` call(s) and receive unchanged ``tool_result``
   content hashes.
2. ``oscillating_tool_loop``: Within the last W tool turns, the latest
   ``(tool_name, arguments, result_hash)`` signature recurs >= M times
   (catching A -> B -> A -> B alternation).
3. ``repeated_reasoning``: Within recent assistant turns, normalized
   non-empty reasoning content repeats verbatim >= N times (catching
   copy-locked induction heads even when arguments vary slightly).

Dispositions are two-stage and never strip ``tools``:
- ``soft``: append a concise tail correction nudge (and optionally clear
  unsigned duplicate ``reasoning`` parts from the matched turns).
- ``hard``: short-circuit without calling upstream and synthesize a graceful
  ``finish_reason="stop"`` assistant response returning control to the user.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from app.config import get_default
from app.core.output import InternalOutputMessage
from app.core.types import InternalMessage, InternalPart, InternalRequest, reasoning_part, text_part
from app.services.logger import get_logger


_app_log = get_logger("app")


RULE_CONSECUTIVE_TOOL_REPEAT = "consecutive_tool_repeat"
RULE_OSCILLATING_TOOL_LOOP = "oscillating_tool_loop"
RULE_REPEATED_REASONING = "repeated_reasoning"

MIN_REASONING_CHARS = 32
STRIPPED_REASONING_PLACEHOLDER = "[duplicate reasoning omitted]"

# Payloads <= 64 KiB keep exact full SHA-256 hashing so normal text/JSON/polling
# outputs are compared verbatim; payloads > 64 KiB (e.g. multi-MB base64
# screenshots) use deterministic bounded sampling to avoid blocking the event loop.
LARGE_PAYLOAD_THRESHOLD = 65_536
LARGE_PAYLOAD_SAMPLE_WINDOW = 4_096
_LARGE_CONTAINER_SAMPLE_ITEMS = 64
_LARGE_PARTS_LIMIT = 256

_RULE_PRIORITY = {
    RULE_CONSECUTIVE_TOOL_REPEAT: 3,
    RULE_OSCILLATING_TOOL_LOOP: 2,
    RULE_REPEATED_REASONING: 1,
}

_RULE_LABELS_ZH = {
    RULE_CONSECUTIVE_TOOL_REPEAT: "连续重复工具调用且结果未变化",
    RULE_OSCILLATING_TOOL_LOOP: "滑动窗口交替重复工具调用",
    RULE_REPEATED_REASONING: "思考过程（reasoning）逐字复读",
}

_RULE_LABELS_EN = {
    RULE_CONSECUTIVE_TOOL_REPEAT: "consecutive identical tool call with unchanged result",
    RULE_OSCILLATING_TOOL_LOOP: "oscillating tool call loop within sliding window",
    RULE_REPEATED_REASONING: "verbatim repeated reasoning across turns",
}


@dataclass(slots=True)
class LoopGuardConfig:
    enabled: bool = True
    repeat_soft: int = 4
    repeat_hard: int = 6
    window_size: int = 8
    window_soft: int = 4
    window_hard: int = 6
    reasoning_window: int = 5
    reasoning_soft: int = 3
    reasoning_hard: int = 5
    strip_duplicate_reasoning: bool = True


@dataclass(slots=True)
class LoopGuardDecision:
    action: Literal["none", "soft", "hard"] = "none"
    rule: str = ""
    count: int = 0
    threshold: int = 0
    window: int = 0
    tool_name: str = ""
    arguments_preview: str = ""
    reasoning_hash: str = ""
    reasoning_preview: str = ""
    matched_message_indexes: list[int] = field(default_factory=list)
    stripped_reasoning_count: int = 0

    def to_details(self) -> dict[str, Any]:
        if self.action == "none":
            return {}
        details: dict[str, Any] = {
            "loop_guard_action": self.action,
            "loop_guard_rule": self.rule,
            "loop_guard_count": self.count,
            "loop_guard_threshold": self.threshold,
        }
        if self.window > 0:
            details["loop_guard_window"] = self.window
        if self.tool_name:
            details["loop_guard_tool_name"] = self.tool_name
        preview = self.arguments_preview or self.reasoning_preview
        if preview:
            details["loop_guard_preview"] = preview
        if self.stripped_reasoning_count > 0:
            details["loop_guard_stripped_reasoning"] = self.stripped_reasoning_count
        return details


@dataclass(slots=True)
class _AssistantTurn:
    msg_index: int
    tool_name: str = ""
    arguments_preview: str = ""
    tool_sig: tuple[tuple[str, str, str], ...] | None = None
    reasoning_hash: str = ""
    reasoning_preview: str = ""


def _read_bool(key: str, fallback: bool) -> bool:
    raw = get_default(key, fallback)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in ("true", "1", "yes", "on"):
            return True
        if norm in ("false", "0", "no", "off"):
            return False
    return fallback


def _read_int(key: str, fallback: int, *, minimum: int = 0, maximum: int = 100) -> int:
    raw = get_default(key, fallback)
    if isinstance(raw, bool):
        return fallback
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return fallback
    return max(minimum, min(maximum, value))


def _raw_int_value(key: str) -> int | None:
    raw = get_default(key, None)
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def load_loop_guard_config() -> LoopGuardConfig:
    cfg = LoopGuardConfig(
        enabled=_read_bool("loop_guard_enabled", True),
        repeat_soft=_read_int("loop_guard_repeat_soft", 4, minimum=0, maximum=50),
        repeat_hard=_read_int("loop_guard_repeat_hard", 6, minimum=0, maximum=100),
        window_size=_read_int("loop_guard_window_size", 8, minimum=2, maximum=50),
        window_soft=_read_int("loop_guard_window_soft", 4, minimum=0, maximum=50),
        window_hard=_read_int("loop_guard_window_hard", 6, minimum=0, maximum=100),
        reasoning_window=_read_int("loop_guard_reasoning_window", 5, minimum=2, maximum=20),
        reasoning_soft=_read_int("loop_guard_reasoning_soft", 3, minimum=0, maximum=20),
        reasoning_hard=_read_int("loop_guard_reasoning_hard", 5, minimum=0, maximum=50),
        strip_duplicate_reasoning=_read_bool("loop_guard_strip_duplicate_reasoning", True),
    )

    warnings: list[str] = []
    for key, val in (
        ("loop_guard_repeat_soft", cfg.repeat_soft),
        ("loop_guard_repeat_hard", cfg.repeat_hard),
        ("loop_guard_window_soft", cfg.window_soft),
        ("loop_guard_window_hard", cfg.window_hard),
        ("loop_guard_reasoning_soft", cfg.reasoning_soft),
        ("loop_guard_reasoning_hard", cfg.reasoning_hard),
    ):
        if val == 1:
            warnings.append(f"{key}=1 (non-zero threshold should be >= 2; 1 triggers on first turn)")
    for key in ("loop_guard_window_size", "loop_guard_reasoning_window"):
        raw_val = _raw_int_value(key)
        if raw_val is not None and raw_val < 2:
            warnings.append(f"{key}={raw_val} (< 2; clamped to 2)")
    if cfg.enabled:
        if cfg.repeat_soft > 0 and cfg.repeat_hard > 0 and cfg.repeat_soft >= cfg.repeat_hard:
            warnings.append(
                f"loop_guard_repeat_soft({cfg.repeat_soft}) >= loop_guard_repeat_hard({cfg.repeat_hard}) (soft rule unreachable)"
            )
        if cfg.window_soft > 0 and cfg.window_hard > 0 and cfg.window_soft >= cfg.window_hard:
            warnings.append(
                f"loop_guard_window_soft({cfg.window_soft}) >= loop_guard_window_hard({cfg.window_hard}) (soft rule unreachable)"
            )
        if cfg.window_soft > 0 and cfg.window_size < cfg.window_soft:
            warnings.append(
                f"loop_guard_window_size({cfg.window_size}) < loop_guard_window_soft({cfg.window_soft}) (window rule disabled)"
            )
        if cfg.reasoning_soft > 0 and cfg.reasoning_hard > 0 and cfg.reasoning_soft >= cfg.reasoning_hard:
            warnings.append(
                f"loop_guard_reasoning_soft({cfg.reasoning_soft}) >= loop_guard_reasoning_hard({cfg.reasoning_hard}) (soft rule unreachable)"
            )
        if cfg.reasoning_soft > 0 and cfg.reasoning_window < cfg.reasoning_soft:
            warnings.append(
                f"loop_guard_reasoning_window({cfg.reasoning_window}) < loop_guard_reasoning_soft({cfg.reasoning_soft}) (reasoning rule disabled)"
            )
    if warnings:
        _app_log.warning("[loop_guard] inconsistent configuration detected: %s", "; ".join(warnings))
    return cfg


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _is_genuine_user_message(msg: InternalMessage) -> bool:
    if msg.role != "user":
        return False
    if msg.extensions.get("loop_guard_nudge"):
        return False
    return not any(part.kind == "tool_result" for part in (msg.parts or []))


def _is_tool_result_carrier(msg: InternalMessage) -> bool:
    if msg.role == "tool":
        return True
    return msg.role == "user" and any(part.kind == "tool_result" for part in (msg.parts or []))


def _canonical_arguments(part: InternalPart) -> tuple[str, str]:
    if part.arguments is not None:
        canonical = json.dumps(
            part.arguments,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        return canonical, canonical[:160]
    raw = part.raw_arguments
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped:
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                collapsed = _collapse_ws(stripped)
                return collapsed, collapsed[:160]
            canonical = json.dumps(
                parsed,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                default=str,
            )
            return canonical, canonical[:160]
        return "{}", "{}"
    canonical = json.dumps(
        raw if raw is not None else {},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return canonical, canonical[:160]


def _tool_result_is_error(part: InternalPart) -> bool:
    if part.extensions.get("is_error"):
        return True
    return bool(isinstance(part.raw, dict) and part.raw.get("is_error"))


def _sampled_str_digest(
    text: str,
    *,
    window: int = LARGE_PAYLOAD_SAMPLE_WINDOW,
) -> str:
    """Deterministic bounded SHA-256 over length + head/middle/tail slices."""
    length = len(text)
    mid_start = max(0, (length - window) // 2)
    h = hashlib.sha256()
    h.update(f"sampled_str:len={length}:w={window}\0".encode("ascii"))
    h.update(text[:window].encode("utf-8", errors="replace"))
    h.update(b"\0")
    h.update(text[mid_start : mid_start + window].encode("utf-8", errors="replace"))
    h.update(b"\0")
    h.update(text[-window:].encode("utf-8", errors="replace"))
    return h.hexdigest()


def _sampled_bytes_digest(
    data: bytes | bytearray | memoryview,
    *,
    window: int = LARGE_PAYLOAD_SAMPLE_WINDOW,
) -> str:
    """Deterministic bounded SHA-256 over byte length + head/middle/tail slices."""
    mv = memoryview(data)
    length = len(mv)
    mid_start = max(0, (length - window) // 2)
    h = hashlib.sha256()
    h.update(f"sampled_bytes:len={length}:w={window}\0".encode("ascii"))
    h.update(mv[:window])
    h.update(b"\0")
    h.update(mv[mid_start : mid_start + window])
    h.update(b"\0")
    h.update(mv[-window:])
    return h.hexdigest()


def _exceeds_size_budget(obj: Any, budget: int = LARGE_PAYLOAD_THRESHOLD, *, _depth: int = 0) -> bool:
    """Return True as soon as estimated serialized size of ``obj`` exceeds ``budget``."""
    remaining = budget
    stack: list[tuple[Any, int]] = [(obj, _depth)]
    while stack:
        cur, depth = stack.pop()
        if depth > 16:
            return True
        if isinstance(cur, str):
            remaining -= len(cur) + 2
        elif isinstance(cur, (bytes, bytearray, memoryview)):
            remaining -= len(cur) + 4
        elif isinstance(cur, dict):
            if len(cur) > 2048:
                return True
            remaining -= len(cur) * 4 + 2
            if remaining < 0:
                return True
            for k, v in cur.items():
                if isinstance(k, str):
                    remaining -= len(k)
                    if remaining < 0:
                        return True
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            if len(cur) > 4096:
                return True
            remaining -= len(cur) * 2 + 2
            if remaining < 0:
                return True
            for item in cur:
                stack.append((item, depth + 1))
        elif cur is None or isinstance(cur, (bool, int, float)):
            remaining -= 8
        else:
            # Unknown object: avoid calling unbounded str() before checking.
            return True
        if remaining < 0:
            return True
    return False


def _update_hash_bounded_value(h: "hashlib._Hash", obj: Any, *, depth: int = 0) -> None:
    """Incrementally hash arbitrarily large nested structures in bounded time."""
    if depth > 8:
        h.update(f"depth:{type(obj).__name__}".encode("ascii"))
        return
    if obj is None:
        h.update(b"null")
    elif isinstance(obj, bool):
        h.update(b"true" if obj else b"false")
    elif isinstance(obj, (int, float)):
        h.update(f"num:{obj!r}".encode("ascii", errors="replace"))
    elif isinstance(obj, str):
        if len(obj) <= LARGE_PAYLOAD_THRESHOLD:
            h.update(b"str:")
            h.update(obj.encode("utf-8", errors="replace"))
        else:
            h.update(f"sstr:{_sampled_str_digest(obj)}".encode("ascii"))
    elif isinstance(obj, (bytes, bytearray, memoryview)):
        if len(obj) <= LARGE_PAYLOAD_THRESHOLD:
            h.update(f"bytes:{len(obj)}:".encode("ascii"))
            h.update(obj)
        else:
            h.update(f"sbytes:{_sampled_bytes_digest(obj)}".encode("ascii"))
    elif isinstance(obj, dict):
        keys = sorted(obj.keys(), key=lambda k: str(k))
        n = len(keys)
        h.update(f"dict:{n}:".encode("ascii"))
        if n <= _LARGE_CONTAINER_SAMPLE_ITEMS:
            sampled_keys = keys
        else:
            half = _LARGE_CONTAINER_SAMPLE_ITEMS // 3
            mid = (n - half) // 2
            sampled_keys = keys[:half] + keys[mid : mid + half] + keys[-half:]
        for k in sampled_keys:
            ks = str(k)
            if len(ks) <= LARGE_PAYLOAD_THRESHOLD:
                h.update(ks.encode("utf-8", errors="replace"))
            else:
                h.update(f"sstr:{_sampled_str_digest(ks)}".encode("ascii"))
            h.update(b"=")
            _update_hash_bounded_value(h, obj[k], depth=depth + 1)
            h.update(b";")
    elif isinstance(obj, (list, tuple)):
        n = len(obj)
        h.update(f"list:{n}:".encode("ascii"))
        if n <= _LARGE_CONTAINER_SAMPLE_ITEMS:
            sampled_items = obj
        else:
            half = _LARGE_CONTAINER_SAMPLE_ITEMS // 3
            mid = (n - half) // 2
            sampled_items = list(obj[:half]) + list(obj[mid : mid + half]) + list(obj[-half:])
        for item in sampled_items:
            _update_hash_bounded_value(h, item, depth=depth + 1)
            h.update(b",")
    else:
        raw_repr = repr(obj)
        if len(raw_repr) <= LARGE_PAYLOAD_THRESHOLD:
            h.update(raw_repr.encode("utf-8", errors="replace"))
        else:
            h.update(f"srepr:{_sampled_str_digest(raw_repr)}".encode("ascii"))


def _hash_structured_bounded(obj: Any) -> str:
    """Exact JSON serialization for <=64KB payloads; bounded sampled hash for >64KB."""
    if not _exceeds_size_budget(obj, LARGE_PAYLOAD_THRESHOLD):
        return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    h = hashlib.sha256()
    h.update(b"sampled_obj\0")
    _update_hash_bounded_value(h, obj)
    return f"sampled:{h.hexdigest()}"


def _hash_tool_result(part: InternalPart) -> str:
    # Keep digits, timestamps, counters, and error flags verbatim (only normalize
    # CRLF/outer whitespace) so legitimate polling commands whose output changes
    # hash differently every turn. Payloads <= 64 KiB preserve exact SHA-256
    # semantics; payloads > 64 KiB use deterministic bounded sampling.
    hasher = hashlib.sha256()
    first_chunk = True

    def _feed_chunk(chunk: str) -> None:
        nonlocal first_chunk
        if not first_chunk:
            hasher.update(b"\0")
        first_chunk = False
        hasher.update(chunk.encode("utf-8", errors="replace"))

    _feed_chunk(f"err:{int(_tool_result_is_error(part))}")

    sub_parts = part.parts or []
    if len(sub_parts) > _LARGE_PARTS_LIMIT:
        half = _LARGE_PARTS_LIMIT // 3
        mid = (len(sub_parts) - half) // 2
        _feed_chunk(f"parts_count:{len(sub_parts)}")
        iter_parts = list(sub_parts[:half]) + list(sub_parts[mid : mid + half]) + list(sub_parts[-half:])
    else:
        iter_parts = sub_parts

    for sub in iter_parts:
        if sub.kind == "text":
            raw_text = sub.text or ""
            if len(raw_text) <= LARGE_PAYLOAD_THRESHOLD:
                norm_text = raw_text.replace("\r\n", "\n").strip()
                _feed_chunk(f"t:{norm_text}")
            else:
                _feed_chunk(f"t_sampled:{_sampled_str_digest(raw_text)}")
        elif sub.kind == "image":
            src = sub.source or {}
            kind = src.get("kind") or ""
            media = src.get("media_type") or ""
            url = src.get("url")
            data = src.get("data")
            file_id = src.get("file_id")
            if url:
                if isinstance(url, str) and len(url) <= LARGE_PAYLOAD_THRESHOLD:
                    img_ref = f"url:{url}"
                elif isinstance(url, str):
                    img_ref = f"url_sampled:{_sampled_str_digest(url)}"
                else:
                    img_ref = f"url_obj:{_hash_structured_bounded(url)}"
            elif data:
                if isinstance(data, str):
                    if len(data) <= LARGE_PAYLOAD_THRESHOLD:
                        data_hash = hashlib.sha256(data.encode("utf-8", errors="replace")).hexdigest()
                        img_ref = f"b64:{data_hash}"
                    else:
                        img_ref = f"b64_sampled:{_sampled_str_digest(data)}"
                elif isinstance(data, (bytes, bytearray, memoryview)):
                    if len(data) <= LARGE_PAYLOAD_THRESHOLD:
                        data_hash = hashlib.sha256(data).hexdigest()
                        img_ref = f"b64_bytes:{data_hash}"
                    else:
                        img_ref = f"b64_bytes_sampled:{_sampled_bytes_digest(data)}"
                else:
                    img_ref = f"b64_obj:{_hash_structured_bounded(data)}"
            elif file_id:
                if isinstance(file_id, str) and len(file_id) <= LARGE_PAYLOAD_THRESHOLD:
                    img_ref = f"fid:{file_id}"
                elif isinstance(file_id, str):
                    img_ref = f"fid_sampled:{_sampled_str_digest(file_id)}"
                else:
                    img_ref = f"fid_obj:{_hash_structured_bounded(file_id)}"
            else:
                img_ref = _hash_structured_bounded(src)
            _feed_chunk(f"i:{kind}:{media}:{img_ref}")
        else:
            _feed_chunk(f"u:{sub.kind}:{_hash_structured_bounded(sub.raw)}")

    if not part.parts and part.text:
        raw_text = part.text
        if len(raw_text) <= LARGE_PAYLOAD_THRESHOLD:
            _feed_chunk(f"t:{raw_text.replace(chr(13) + chr(10), chr(10)).strip()}")
        else:
            _feed_chunk(f"t_sampled:{_sampled_str_digest(raw_text)}")

    return hasher.hexdigest()


def _hash_reasoning_text(text: str) -> str:
    norm = _collapse_ws(text)
    if not norm or len(norm) < MIN_REASONING_CHARS:
        return ""
    return hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()


def _collided_tool_call_ids(messages: list[InternalMessage]) -> set[str]:
    """Return tool_call_ids reused across more than one assistant turn."""
    turn_counts: dict[str, int] = {}
    for msg in messages:
        if msg.role != "assistant":
            continue
        seen_in_turn = {
            part.tool_call_id
            for part in (msg.parts or [])
            if part.kind == "tool_call" and part.tool_call_id
        }
        for tid in seen_in_turn:
            turn_counts[tid] = turn_counts.get(tid, 0) + 1
    return {tid for tid, count in turn_counts.items() if count > 1}


def _extract_turn_reasoning(
    msg: InternalMessage,
    tool_calls: list[InternalPart],
    tool_reasoning_map: dict[str, Any] | None,
    collided_tool_call_ids: set[str] | None = None,
) -> tuple[str, str]:
    collided = collided_tool_call_ids or set()
    parts_text: list[str] = []
    for part in msg.parts or []:
        if part.kind != "reasoning":
            continue
        if part.extensions.get("redacted") or (
            isinstance(part.raw, dict) and part.raw.get("type") == "redacted_thinking"
        ):
            continue
        if part.extensions.get("loop_guard_stripped"):
            continue
        injected_source = part.extensions.get("injected_source")
        # Never treat gateway conversation-level fallback injection as the model's
        # actual turn reasoning, or multi-turn fallback replay would trip Rule 3.
        if injected_source in ("conv_fallback", "empty_fallback"):
            continue
        if injected_source == "tool_map":
            # A tool_call_id reused across turns (e.g. local engines emitting
            # call_0 every turn) overwrites earlier turns in tool_map; skip such
            # collided injections so gateway injection never self-triggers Rule 3.
            injected_tid = str(part.extensions.get("injected_tool_call_id") or "")
            if injected_tid:
                if injected_tid in collided:
                    continue
            else:
                turn_tids = [call.tool_call_id for call in tool_calls if call.tool_call_id]
                if not turn_tids or any(tid in collided for tid in turn_tids):
                    continue
        elif injected_source:
            continue
        if part.text:
            parts_text.append(part.text)

    combined = "\n".join(parts_text)
    if not combined.strip() and tool_reasoning_map and tool_calls:
        for call in tool_calls:
            if (
                call.tool_call_id
                and call.tool_call_id not in collided
                and call.tool_call_id in tool_reasoning_map
            ):
                candidate = tool_reasoning_map.get(call.tool_call_id)
                if isinstance(candidate, str) and candidate.strip():
                    combined = candidate
                    break

    norm = _collapse_ws(combined)
    if not norm or len(norm) < MIN_REASONING_CHARS:
        return "", ""
    digest = hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()
    return digest, norm[:120]


def _window_bounds(cfg: LoopGuardConfig) -> tuple[int, int, int, int]:
    w_soft = max(2, cfg.window_size)
    # Allow a 2-cycle (A -> B -> A -> B -> ...) to accumulate enough hits to
    # trigger hard circuit-breaking even when window_hard > w_soft / 2.
    w_hard = (
        max(w_soft, w_soft + 2 * max(0, cfg.window_hard - cfg.window_soft))
        if cfg.window_soft > 0
        else max(w_soft, cfg.window_hard * 2)
    )
    rw_soft = max(2, cfg.reasoning_window)
    rw_hard = (
        max(rw_soft, rw_soft + 2 * max(0, cfg.reasoning_hard - cfg.reasoning_soft))
        if cfg.reasoning_soft > 0
        else max(rw_soft, cfg.reasoning_hard * 2)
    )
    return w_soft, w_hard, rw_soft, rw_hard


def _extract_turns(
    messages: list[InternalMessage],
    tool_reasoning_map: dict[str, Any] | None = None,
    *,
    config: LoopGuardConfig | None = None,
) -> list[_AssistantTurn]:
    if not messages:
        return []

    cfg = config or load_loop_guard_config()
    _w_soft, w_hard, _rw_soft, rw_hard = _window_bounds(cfg)
    repeat_need = max(cfg.repeat_soft, cfg.repeat_hard)
    tool_need = max(repeat_need, w_hard if (cfg.window_soft > 0 or cfg.window_hard > 0) else 0)
    assistant_need = max(repeat_need, rw_hard if (cfg.reasoning_soft > 0 or cfg.reasoning_hard > 0) else 0)
    if tool_need <= 0 and assistant_need <= 0:
        return []

    last_user_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if _is_genuine_user_message(messages[idx]):
            last_user_idx = idx
            break

    start_idx = last_user_idx + 1
    if start_idx >= len(messages):
        return []

    # Collect only the bounded tail needed by the configured windows before
    # hashing large tool_result payloads on long agent sessions.
    assistant_seen = 0
    tool_seen = 0
    earliest_assistant = -1
    for idx in range(len(messages) - 1, start_idx - 1, -1):
        msg = messages[idx]
        if msg.role != "assistant":
            continue
        earliest_assistant = idx
        assistant_seen += 1
        if any(part.kind == "tool_call" for part in (msg.parts or [])):
            tool_seen += 1
        if assistant_seen >= assistant_need and tool_seen >= tool_need:
            break

    if earliest_assistant < 0:
        return []

    collided_ids = _collided_tool_call_ids(messages)
    turns: list[_AssistantTurn] = []
    pos = earliest_assistant
    total = len(messages)
    while pos < total:
        msg = messages[pos]
        if msg.role != "assistant":
            pos += 1
            continue

        tool_calls = [part for part in (msg.parts or []) if part.kind == "tool_call"]
        result_parts: list[InternalPart] = []
        next_pos = pos + 1
        while next_pos < total and _is_tool_result_carrier(messages[next_pos]):
            for part in messages[next_pos].parts or []:
                if part.kind == "tool_result":
                    result_parts.append(part)
            next_pos += 1

        results_by_id: dict[str, str] = {}
        fallback_anon_hash: str | None = None
        for rpart in result_parts:
            rhash = _hash_tool_result(rpart)
            if rpart.tool_call_id:
                results_by_id[rpart.tool_call_id] = rhash
            elif len(tool_calls) == 1 and len(result_parts) == 1:
                fallback_anon_hash = rhash

        tool_sig: tuple[tuple[str, str, str], ...] | None = None
        primary_name = ""
        args_preview = ""
        if tool_calls:
            triples: list[tuple[str, str, str]] = []
            all_matched = True
            for call in tool_calls:
                cname = (call.name or "").strip()
                cargs, cpreview = _canonical_arguments(call)
                if not primary_name and cname:
                    primary_name = cname
                    args_preview = cpreview
                cid = call.tool_call_id
                if cid and cid in results_by_id:
                    rhash = results_by_id[cid]
                elif not cid and fallback_anon_hash is not None:
                    rhash = fallback_anon_hash
                else:
                    all_matched = False
                    break
                if not cname:
                    all_matched = False
                    break
                triples.append((cname, cargs, rhash))
            if all_matched and triples:
                tool_sig = tuple(sorted(triples))

        reasoning_hash, reasoning_preview = _extract_turn_reasoning(
            msg,
            tool_calls,
            tool_reasoning_map,
            collided_tool_call_ids=collided_ids,
        )
        turns.append(
            _AssistantTurn(
                msg_index=pos,
                tool_name=primary_name,
                arguments_preview=args_preview,
                tool_sig=tool_sig,
                reasoning_hash=reasoning_hash,
                reasoning_preview=reasoning_preview,
            )
        )
        pos = next_pos

    return turns


def _pick_higher_decision(candidates: list[LoopGuardDecision]) -> LoopGuardDecision:
    if not candidates:
        return LoopGuardDecision()
    severity = {"none": 0, "soft": 1, "hard": 2}
    return max(
        candidates,
        key=lambda item: (severity.get(item.action, 0), _RULE_PRIORITY.get(item.rule, 0), item.count),
    )


def evaluate_loop_guard(
    messages: list[InternalMessage],
    *,
    config: LoopGuardConfig | None = None,
    tool_reasoning_map: dict[str, Any] | None = None,
) -> LoopGuardDecision:
    """Inspect post-user assistant/tool turns and return any soft/hard decision."""
    cfg = config or load_loop_guard_config()
    if not cfg.enabled or not messages:
        return LoopGuardDecision()

    turns = _extract_turns(messages, tool_reasoning_map=tool_reasoning_map, config=cfg)
    if not turns:
        return LoopGuardDecision()

    w_soft, w_hard, rw_soft, rw_hard = _window_bounds(cfg)
    candidates: list[LoopGuardDecision] = []
    latest = turns[-1]

    # Rule 1: consecutive identical (tool, canonical_args, result_hash)
    if latest.tool_sig is not None and (cfg.repeat_soft > 0 or cfg.repeat_hard > 0):
        matched_indexes: list[int] = []
        for turn in reversed(turns):
            if turn.tool_sig == latest.tool_sig:
                matched_indexes.append(turn.msg_index)
            else:
                break
        streak = len(matched_indexes)
        matched_indexes.reverse()
        if cfg.repeat_hard > 0 and streak >= cfg.repeat_hard:
            candidates.append(
                LoopGuardDecision(
                    action="hard",
                    rule=RULE_CONSECUTIVE_TOOL_REPEAT,
                    count=streak,
                    threshold=cfg.repeat_hard,
                    tool_name=latest.tool_name,
                    arguments_preview=latest.arguments_preview,
                    matched_message_indexes=matched_indexes,
                )
            )
        elif cfg.repeat_soft > 0 and streak >= cfg.repeat_soft:
            candidates.append(
                LoopGuardDecision(
                    action="soft",
                    rule=RULE_CONSECUTIVE_TOOL_REPEAT,
                    count=streak,
                    threshold=cfg.repeat_soft,
                    tool_name=latest.tool_name,
                    arguments_preview=latest.arguments_preview,
                    matched_message_indexes=matched_indexes,
                )
            )

    # Rule 2: oscillating loop within sliding window of tool turns
    if latest.tool_sig is not None and (cfg.window_soft > 0 or cfg.window_hard > 0):
        tool_turns = [t for t in turns if t.tool_sig is not None]
        soft_slice = tool_turns[-w_soft:]
        soft_matches = [t.msg_index for t in soft_slice if t.tool_sig == latest.tool_sig]

        hard_slice = tool_turns[-w_hard:]
        hard_matches = [t.msg_index for t in hard_slice if t.tool_sig == latest.tool_sig]

        if (
            cfg.window_hard > 0
            and len(hard_matches) >= cfg.window_hard
            and (cfg.window_soft == 0 or len(soft_matches) >= min(cfg.window_soft, cfg.window_hard))
        ):
            candidates.append(
                LoopGuardDecision(
                    action="hard",
                    rule=RULE_OSCILLATING_TOOL_LOOP,
                    count=len(hard_matches),
                    threshold=cfg.window_hard,
                    window=w_hard,
                    tool_name=latest.tool_name,
                    arguments_preview=latest.arguments_preview,
                    matched_message_indexes=hard_matches,
                )
            )
        elif cfg.window_soft > 0 and len(soft_matches) >= cfg.window_soft:
            candidates.append(
                LoopGuardDecision(
                    action="soft",
                    rule=RULE_OSCILLATING_TOOL_LOOP,
                    count=len(soft_matches),
                    threshold=cfg.window_soft,
                    window=w_soft,
                    tool_name=latest.tool_name,
                    arguments_preview=latest.arguments_preview,
                    matched_message_indexes=soft_matches,
                )
            )

    # Rule 3: verbatim repeated non-empty reasoning within sliding assistant window
    if latest.reasoning_hash and (cfg.reasoning_soft > 0 or cfg.reasoning_hard > 0):
        r_soft_slice = turns[-rw_soft:]
        r_soft_matches = [t.msg_index for t in r_soft_slice if t.reasoning_hash == latest.reasoning_hash]

        r_hard_slice = turns[-rw_hard:]
        r_hard_matches = [t.msg_index for t in r_hard_slice if t.reasoning_hash == latest.reasoning_hash]

        if (
            cfg.reasoning_hard > 0
            and len(r_hard_matches) >= cfg.reasoning_hard
            and (cfg.reasoning_soft == 0 or len(r_soft_matches) >= min(cfg.reasoning_soft, cfg.reasoning_hard))
        ):
            candidates.append(
                LoopGuardDecision(
                    action="hard",
                    rule=RULE_REPEATED_REASONING,
                    count=len(r_hard_matches),
                    threshold=cfg.reasoning_hard,
                    window=rw_hard,
                    reasoning_hash=latest.reasoning_hash,
                    reasoning_preview=latest.reasoning_preview,
                    matched_message_indexes=r_hard_matches,
                )
            )
        elif cfg.reasoning_soft > 0 and len(r_soft_matches) >= cfg.reasoning_soft:
            candidates.append(
                LoopGuardDecision(
                    action="soft",
                    rule=RULE_REPEATED_REASONING,
                    count=len(r_soft_matches),
                    threshold=cfg.reasoning_soft,
                    window=rw_soft,
                    reasoning_hash=latest.reasoning_hash,
                    reasoning_preview=latest.reasoning_preview,
                    matched_message_indexes=r_soft_matches,
                )
            )

    return _pick_higher_decision(candidates)


def build_soft_correction_prompt(decision: LoopGuardDecision) -> str:
    if decision.rule == RULE_REPEATED_REASONING:
        detail_zh = f"最近连续/滑窗内已 {decision.count} 次产出完全相同的思考过程。"
        detail_en = f"Identical reasoning repeated {decision.count} times in recent turns."
    elif decision.rule == RULE_OSCILLATING_TOOL_LOOP:
        tool_hint = f" `{decision.tool_name}`" if decision.tool_name else ""
        detail_zh = f"最近 {decision.window} 轮内工具{tool_hint} 携带相同参数且返回未变化，已重复 {decision.count} 次。"
        detail_en = f"Tool{tool_hint} with identical arguments and unchanged output recurred {decision.count} times within the last {decision.window} turns."
    else:
        tool_hint = f" `{decision.tool_name}`" if decision.tool_name else ""
        detail_zh = f"工具{tool_hint} 已连续 {decision.count} 次以相同参数调用且返回结果完全一致。"
        detail_en = f"Tool{tool_hint} returned the exact same output {decision.count} times in a row with identical arguments."

    return (
        f"[Gateway Loop Guard / 死循环纠偏提示] {detail_zh} ({detail_en})\n"
        "请立即停止重复相同操作或复读相同思考：改用不同的验证/推进步骤；若所需信息已在上下文中或任务确实受阻，请直接总结现状并向用户汇报，不要再次重复刚才的调用。"
        " (Do not repeat the same call or copy prior reasoning. Take a distinct next step or report the current state/blocker directly to the user.)"
    )


def _is_strippable_reasoning_part(part: InternalPart) -> bool:
    return (
        part.kind == "reasoning"
        and not part.extensions.get("signature")
        and not part.extensions.get("redacted")
        and not part.extensions.get("loop_guard_stripped")
        and not (isinstance(part.raw, dict) and part.raw.get("type") == "redacted_thinking")
        and not (isinstance(part.raw, dict) and part.raw.get("signature"))
    )


def apply_loop_guard_soft_correction(
    request: InternalRequest,
    decision: LoopGuardDecision,
    *,
    config: LoopGuardConfig | None = None,
) -> int:
    """Append a tail nudge without stripping tools; optionally strip unsigned duplicate reasoning."""
    cfg = config or load_loop_guard_config()
    stripped = 0
    if (
        cfg.strip_duplicate_reasoning
        and decision.rule == RULE_REPEATED_REASONING
        and decision.reasoning_hash
        and decision.matched_message_indexes
    ):
        target_hash = decision.reasoning_hash
        for idx in decision.matched_message_indexes:
            if not (0 <= idx < len(request.messages)):
                continue
            msg = request.messages[idx]
            if msg.role != "assistant" or not msg.parts:
                continue
            strippable_indexes = [
                p_idx for p_idx, part in enumerate(msg.parts)
                if _is_strippable_reasoning_part(part)
            ]
            if not strippable_indexes:
                continue
            combined_strippable = "\n".join(
                msg.parts[p_idx].text for p_idx in strippable_indexes if msg.parts[p_idx].text
            )
            if _hash_reasoning_text(combined_strippable) == target_hash:
                to_strip = set(strippable_indexes)
            else:
                to_strip = {
                    p_idx
                    for p_idx in strippable_indexes
                    if _hash_reasoning_text(msg.parts[p_idx].text) == target_hash
                }
            if not to_strip:
                continue
            kept = [part for p_idx, part in enumerate(msg.parts) if p_idx not in to_strip]
            # Only strip when at least one non-reasoning part remains, keeping
            # Anthropic/OpenAI assistant turns structurally valid.
            if any(part.kind != "reasoning" for part in kept):
                has_tool_calls = any(part.kind == "tool_call" for part in kept)
                has_remaining_reasoning = any(part.kind == "reasoning" and part.text for part in kept)
                if has_tool_calls and not has_remaining_reasoning:
                    # Keep a short non-repeating placeholder on tool-call turns so
                    # thinking-enabled OpenAI-compatible upstreams (DeepSeek/Kimi/Qwen)
                    # neither reject missing reasoning_content nor have thinking
                    # silently disabled by proxy._internal_for_target_attempt.
                    kept.insert(
                        0,
                        reasoning_part(
                            STRIPPED_REASONING_PLACEHOLDER,
                            extensions={"loop_guard_stripped": True},
                        ),
                    )
                msg.parts = kept
                stripped += 1

    decision.stripped_reasoning_count = stripped
    nudge = build_soft_correction_prompt(decision)
    request.messages.append(
        InternalMessage(
            role="user",
            parts=[text_part(nudge)],
            extensions={"loop_guard_nudge": True},
        )
    )
    return stripped


def apply_native_responses_soft_correction(request: InternalRequest, decision: LoopGuardDecision) -> bool:
    """Append a trailing user nudge to native Responses body without mutating ``raw_body``."""
    native_meta = request.metadata.get("responses_native")
    base_body = (
        native_meta.get("request_body")
        if isinstance(native_meta, dict) and isinstance(native_meta.get("request_body"), dict)
        else request.raw_body
    )
    if not isinstance(base_body, dict):
        return False
    input_items = base_body.get("input")
    if not isinstance(input_items, list):
        return False
    nudge = build_soft_correction_prompt(decision)
    copied_body = dict(base_body)
    copied_body["input"] = [
        *input_items,
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": nudge}],
        },
    ]
    if isinstance(native_meta, dict):
        native_meta["request_body"] = copied_body
    else:
        request.metadata["responses_native"] = {"request_body": copied_body}
    return True


def tool_choice_requires_tool(tool_choice: Any) -> bool:
    """Return True when the client's ``tool_choice`` contractually forces a tool call.

    Handles OpenAI Chat, Anthropic Messages, and OpenAI Responses IR shapes:
    - Non-forcing: ``None``, ``"auto"``, ``"none"``, ``{"type": "auto"}``,
      ``{"type": "none"}``, ``{"type": "allowed_tools", "mode": "auto", ...}``.
    - Forcing: ``"required"``, ``{"type": "required"}``, ``{"type": "any"}``,
      ``{"type": "function", ...}``, ``{"type": "tool", ...}``, legacy
      ``{"function": {"name": ...}}``, ``{"type": "allowed_tools", "mode": "required", ...}``,
      and Responses hosted/custom forced tool objects (e.g. ``custom``/``mcp``/``file_search``).
    """
    if tool_choice is None:
        return False
    if isinstance(tool_choice, str):
        return tool_choice.strip().lower() in ("required", "any")
    if not isinstance(tool_choice, dict):
        return False

    raw_type = tool_choice.get("type")
    if raw_type is None:
        fn = tool_choice.get("function")
        return bool((isinstance(fn, dict) and fn.get("name")) or tool_choice.get("name"))

    tc_type = str(raw_type).strip().lower()
    if tc_type in ("", "auto", "none"):
        return False
    if tc_type in ("required", "any", "function", "tool"):
        return True
    if tc_type == "allowed_tools":
        mode = tool_choice.get("mode")
        if mode is None and isinstance(tool_choice.get("allowed_tools"), dict):
            mode = tool_choice["allowed_tools"].get("mode")
        return str(mode or "").strip().lower() == "required"
    # Responses API typed tool choices (custom, mcp, file_search, web_search_preview,
    # image_generation, code_interpreter, etc.) explicitly force invoking that tool.
    return True


def build_loop_guard_hard_break_error_message(decision: LoopGuardDecision) -> str:
    """Build a clear non-retryable 4xx error message when forced tool_choice blocks text fallback."""
    label_en = _RULE_LABELS_EN.get(decision.rule, decision.rule)
    window_note = f" within window={decision.window}" if decision.window > 0 else ""
    tool_note = f" on tool '{decision.tool_name}'" if decision.tool_name else ""
    return (
        f"[Gateway Loop Guard] Hard circuit-break triggered ({decision.rule}: {label_en}; "
        f"count={decision.count} >= threshold={decision.threshold}{window_note}{tool_note}). "
        "Request rejected with 400 because tool_choice requires a tool call, so a plain-text "
        "stop response would violate the caller's tool_choice contract. Change strategy, relax "
        "tool_choice, or intervene instead of retrying the same loop."
    )


def build_loop_guard_hard_break_output(decision: LoopGuardDecision) -> InternalOutputMessage:
    """Synthesize a graceful assistant stop message when hard circuit-break trips."""
    label_zh = _RULE_LABELS_ZH.get(decision.rule, decision.rule)
    label_en = _RULE_LABELS_EN.get(decision.rule, decision.rule)
    window_note = f"（滑窗 {decision.window} 轮）" if decision.window > 0 else ""

    lines = [
        f"[Gateway Loop Guard] 已触发跨轮死循环硬熔断（规则 `{decision.rule}`：{label_zh} / {label_en}）。",
        f"- 检测计数：重复 {decision.count} 次（阈值 {decision.threshold}）{window_note}。",
    ]
    if decision.tool_name:
        lines.append(f"- 重复工具：`{decision.tool_name}`")
    if decision.arguments_preview:
        lines.append(f"- 重复参数预览：`{decision.arguments_preview}`")
    elif decision.reasoning_preview:
        lines.append(f"- 重复思考摘要：`{decision.reasoning_preview}`")
    lines.append("网关已停止继续请求上游模型，并将控制权交还给你；请检查当前上下文、调整提示或手动介入后继续。")

    details = {
        **decision.to_details(),
        "upstream_endpoint": "gateway_loop_guard",
    }
    return InternalOutputMessage(
        role="assistant",
        text="\n".join(lines),
        reasoning="",
        tool_calls=[],
        finish_reason="stop",
        usage={
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
        request_details=details,
    )
