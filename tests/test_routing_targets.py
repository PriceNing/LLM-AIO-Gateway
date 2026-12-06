"""Tests for app/services/routing_targets.py"""
import pytest
from fastapi import HTTPException
import httpx

from app.core.policy import RouteTarget
from app.services.routing_targets import (
    adapter_provider_id,
    candidate_targets,
    classify_upstream_error,
    is_same_target_retryable,
    provider_for_log,
)


# --- adapter_provider_id / provider_for_log ---

def test_adapter_provider_id_prefers_info():
    assert adapter_provider_id({"id": "p1"}, "p2") == "p1"


def test_adapter_provider_id_falls_back_to_arg():
    assert adapter_provider_id(None, "p2") == "p2"
    assert adapter_provider_id({}, "p2") == "p2"


def test_adapter_provider_id_neither():
    assert adapter_provider_id(None, "") == ""


def test_provider_for_log_matches_adapter():
    assert provider_for_log({"id": "x"}, "y") == "x"
    assert provider_for_log(None, "y") == "y"


# --- candidate_targets ---

def test_candidate_targets_no_fallback():
    primary = RouteTarget(model="m1", provider_id="p1")
    targets = candidate_targets(primary, None)
    assert len(targets) == 1
    assert targets[0].model == "m1"


def test_candidate_targets_deduplicates():
    primary = RouteTarget(model="m1", provider_id="p1")
    dup = RouteTarget(model="m1", provider_id="p1")
    targets = candidate_targets(primary, [dup])
    assert len(targets) == 1


def test_candidate_targets_removes_empty_model():
    primary = RouteTarget(model="m1", provider_id="p1")
    empty = RouteTarget(model="", provider_id="p2")
    targets = candidate_targets(primary, [empty])
    assert len(targets) == 1


def test_candidate_targets_preserves_chain_order():
    primary = RouteTarget(model="m1", provider_id="p1")
    fb1 = RouteTarget(model="m2", provider_id="p2")
    fb2 = RouteTarget(model="m3", provider_id="p3")
    targets = candidate_targets(primary, [fb1, fb2])
    assert [(t.model, t.provider_id) for t in targets] == [
        ("m1", "p1"), ("m2", "p2"), ("m3", "p3")
    ]


def test_candidate_targets_skips_duplicates_in_chain():
    primary = RouteTarget(model="m1", provider_id="p1")
    fb1 = RouteTarget(model="m1", provider_id="p1")
    fb2 = RouteTarget(model="m2", provider_id="p2")
    fb3 = RouteTarget(model="m2", provider_id="p2")
    targets = candidate_targets(primary, [fb1, fb2, fb3])
    assert [(t.model, t.provider_id) for t in targets] == [
        ("m1", "p1"), ("m2", "p2")
    ]


# --- classify_upstream_error ---

def test_classify_http_429():
    assert classify_upstream_error(HTTPException(status_code=429)) == "http_429"


def test_classify_http_5xx():
    for code in (500, 502, 503, 504):
        assert classify_upstream_error(HTTPException(status_code=code)) == "http_5xx"


def test_classify_http_4xx():
    assert classify_upstream_error(HTTPException(status_code=400)) == "http_4xx"
    assert classify_upstream_error(HTTPException(status_code=404)) == "http_4xx"
    assert classify_upstream_error(HTTPException(status_code=422)) == "http_4xx"
    assert classify_upstream_error(HTTPException(status_code=408)) == "timeout"


def test_classify_http_unknown_status():
    assert classify_upstream_error(HTTPException(status_code=100)) == "unknown"
    assert classify_upstream_error(HTTPException(status_code=301)) == "unknown"


def test_classify_timeout_error():
    assert classify_upstream_error(TimeoutError("timed out")) == "timeout"


def test_classify_httpx_timeout():
    assert classify_upstream_error(httpx.TimeoutException("read timeout")) == "timeout"


def test_classify_httpx_connect_error():
    assert classify_upstream_error(httpx.ConnectError("refused")) == "connection_error"


def test_classify_httpx_network_error():
    assert classify_upstream_error(httpx.NetworkError("unreachable")) == "connection_error"


def test_classify_httpx_status_error_uses_response_status():
    request = httpx.Request("POST", "https://example.test/v1/responses")
    response = httpx.Response(502, request=request)
    assert classify_upstream_error(httpx.HTTPStatusError("bad gateway", request=request, response=response)) == "http_5xx"


def test_classify_builtin_connection_error():
    assert classify_upstream_error(ConnectionError("reset")) == "connection_error"


def test_classify_text_timeout():
    assert classify_upstream_error(RuntimeError("Request timed out")) == "timeout"


def test_classify_timeout_preferred_over_status_code_408():
    """liteLLM Timeout often sets status_code=408; still classify as timeout."""

    class FakeTimeout(Exception):
        status_code = 408

        def __str__(self):
            return "APITimeoutError - Request timed out."

    assert classify_upstream_error(FakeTimeout()) == "timeout"


def test_classify_timeout_by_exception_name():
    class APITimeoutError(Exception):
        status_code = 408

    assert classify_upstream_error(APITimeoutError("boom")) == "timeout"


def test_classify_text_timed_out():
    assert classify_upstream_error(RuntimeError("connection timed out")) == "timeout"


def test_classify_text_429():
    assert classify_upstream_error(RuntimeError("Got 429 from upstream")) == "http_429"


def test_classify_text_rate_limit():
    assert classify_upstream_error(RuntimeError("rate limit exceeded")) == "http_429"


def test_classify_text_5xx():
    assert classify_upstream_error(RuntimeError("server error 502")) == "http_5xx"


def test_classify_text_http_504():
    # Note: "timeout" appears before 5xx check in classify, so this is classified as timeout
    assert classify_upstream_error(RuntimeError("http 504 gateway timeout")) == "timeout"


def test_classify_text_pure_503():
    assert classify_upstream_error(RuntimeError("upstream returned 503")) == "http_5xx"


def test_classify_internal_bug_types_do_not_masquerade_as_connection_error():
    # bug-2026-10-05 M-20②：网关自身缺陷（Python 内置错误类型且无任何可分类
    # 信号）不得归 connection_error，否则启用该触发器的策略会让内部 bug 跑完
    # 整条 fallback 链。
    assert classify_upstream_error(ValueError("something weird")) == "unknown"
    assert classify_upstream_error(KeyError("boom")) == "unknown"
    assert classify_upstream_error(TypeError("bad operand")) == "unknown"


def test_classify_generic_runtime_error_keeps_availability_semantics():
    # 上游失败常以 RuntimeError 包装（litellm/自有适配器惯例），无连接字样时
    # 仍归 connection_error，可用性回退语义不得收窄。
    assert classify_upstream_error(RuntimeError("something weird")) == "connection_error"


def test_classify_empty_message():
    assert classify_upstream_error(RuntimeError("")) == "connection_error"


def test_classify_429_substring_does_not_trigger_rate_limit():
    # M-20①：429 必须是独立状态码，token 数/端口/模型名里的子串不算。
    assert classify_upstream_error(RuntimeError("used 14293 tokens")) != "http_429"
    assert classify_upstream_error(RuntimeError("port 8429 busy")) != "http_429"
    assert classify_upstream_error(RuntimeError("model gpt-429 not found")) != "http_429"


def test_classify_wrapped_httpx_timeout_as_timeout():
    wrapped = HTTPException(status_code=502, detail="Upstream request failed.")
    wrapped.__cause__ = httpx.TimeoutException("read timeout")
    assert classify_upstream_error(wrapped) == "timeout"


def test_classify_wrapped_connect_error_as_connection_error():
    wrapped = HTTPException(status_code=502, detail="Upstream request failed.")
    wrapped.__cause__ = httpx.ConnectError("refused")
    assert classify_upstream_error(wrapped) == "connection_error"


def test_same_target_retryable_timeout_and_5xx():
    assert is_same_target_retryable(TimeoutError("timed out"))
    assert is_same_target_retryable(HTTPException(status_code=502))
    assert is_same_target_retryable(HTTPException(status_code=429))
    assert is_same_target_retryable(httpx.ConnectError("refused"))
    assert not is_same_target_retryable(RuntimeError("primary unavailable"))
    assert not is_same_target_retryable(HTTPException(status_code=400))
    assert not is_same_target_retryable(TimeoutError("fallback attempt timeout after 60s"))
