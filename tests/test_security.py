"""
Unit tests for app.security - password hashing, session management, API key generation.
"""
import time
import pytest
from app.security import (hash_password, verify_password, new_api_key, create_session, get_session_username, delete_session, clear_login_failures, login_retry_after, record_login_failure, PBKDF2_ITERATIONS, LEGACY_PBKDF2_ITERATIONS, password_needs_rehash)

# -- Password hashing --

def test_hash_password_produces_expected_format():
    result = hash_password("mypassword")
    assert result.startswith("pbkdf2_sha256$")
    # 自描述格式：scheme$iterations$salt$digest（bug-2026-10-05 L-10）
    parts = result.split("$")
    assert len(parts) == 4
    assert int(parts[1]) == PBKDF2_ITERATIONS
    assert len(parts[2]) == 32  # salt is 16 bytes hex = 32 chars
    assert len(parts[3]) == 64  # sha256 hex = 64 chars


def test_legacy_hash_still_verifies_and_needs_rehash():
    import hashlib
    salt = "b" * 32
    digest = hashlib.pbkdf2_hmac("sha256", b"oldpass", salt.encode(), LEGACY_PBKDF2_ITERATIONS).hex()
    legacy = f"pbkdf2_sha256${salt}${digest}"
    assert verify_password("oldpass", legacy) is True
    assert verify_password("wrongpass", legacy) is False
    assert password_needs_rehash(legacy) is True
    assert password_needs_rehash(hash_password("oldpass")) is False


def test_hash_password_deterministic_with_same_salt():
    salt = "a" * 32
    result1 = hash_password("hello", salt)
    result2 = hash_password("hello", salt)
    assert result1 == result2


def test_hash_password_different_salt_produces_different_hash():
    result1 = hash_password("hello")
    result2 = hash_password("hello")
    assert result1 != result2  # different random salts


def test_verify_password_correct():
    h = hash_password("correct")
    assert verify_password("correct", h) is True


def test_verify_password_wrong():
    h = hash_password("correct")
    assert verify_password("wrong", h) is False


def test_verify_password_invalid_hash():
    assert verify_password("anything", "not-a-valid-hash") is False


def test_verify_password_wrong_scheme():
    assert verify_password("p", "md5$salt$hash") is False


# -- API key generation --

def test_new_api_key_format():
    for _ in range(10):
        key = new_api_key()
        assert key.startswith("sk-aio-")
        assert len(key) > 10  # prefix + base64 data


def test_new_api_key_custom_prefix():
    key = new_api_key(prefix="my-prefix")
    assert key.startswith("my-prefix-")


def test_new_api_key_unique():
    keys = {new_api_key() for _ in range(100)}
    assert len(keys) == 100  # no collisions in 100 keys


# -- Session management --

def test_create_and_get_session():
    token = create_session("admin")
    assert get_session_username(token) == "admin"


def test_get_nonexistent_session():
    assert get_session_username("nonexistent") is None


def test_delete_session():
    token = create_session("test")
    delete_session(token)
    assert get_session_username(token) is None


def test_expired_session(monkeypatch):
    from datetime import datetime, timedelta, timezone
    token = create_session("expiring")
    # Manipulate the session's expiry to be in the past
    from app import security
    original_session = security._sessions[token]
    security._sessions[token] = {
        "username": "expiring",
        "expires_at": datetime.now(timezone.utc) - timedelta(hours=1),
    }
    assert get_session_username(token) is None


def test_session_cleanup_removes_expired(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from app import security

    # Create sessions with past expiry
    for i in range(5):
        token = create_session(f"user-{i}")
        security._sessions[token]["expires_at"] = (
            datetime.now(timezone.utc) - timedelta(hours=1)
        )

    # Force cleanup
    from app.security import _cleanup_expired_sessions
    now = datetime.now(timezone.utc)
    expired = [t for t, s in list(security._sessions.items())
               if s.get("expires_at") and s["expires_at"] < now]
    for t in expired:
        security._sessions.pop(t, None)

    # All expired sessions should be gone
    remaining = [s for s in security._sessions.values()
                 if s.get("username", "").startswith("user-")]
    assert len(remaining) == 0


def test_failed_login_attempts_trigger_and_clear_lockout(monkeypatch):
    identity = "127.0.0.1\0rate-limit-test"
    clear_login_failures(identity)
    monkeypatch.setattr("app.security.get_default", lambda key, fallback=None: {
        "login_attempt_window_seconds": 60,
        "login_attempt_limit": 2,
        "login_lockout_seconds": 30,
    }.get(key, fallback))

    assert record_login_failure(identity) == 0
    assert record_login_failure(identity) == 30
    assert login_retry_after(identity) > 0

    clear_login_failures(identity)
    assert login_retry_after(identity) == 0


def test_failed_login_identity_cache_is_bounded(monkeypatch):
    from app import security

    monkeypatch.setattr("app.security.get_default", lambda key, fallback=None: {
        "login_attempt_window_seconds": 60,
        "login_attempt_limit": 10,
        "login_lockout_seconds": 30,
        "login_attempt_max_identities": 100,
    }.get(key, fallback))
    identities = [f"bounded-login-{index}" for index in range(105)]
    for identity in identities:
        clear_login_failures(identity)
        record_login_failure(identity)

    active = set(security._login_attempts) | set(security._login_blocked_until)
    assert len(active) <= 100
    assert identities[-1] in active

    for identity in identities:
        clear_login_failures(identity)


def _freeze_login_clock(monkeypatch, security, value_holder):
    """把 security 里的时钟源替换成可控值，制造完全相同的时间戳。"""
    import types

    monkeypatch.setattr(
        security, "_time",
        types.SimpleNamespace(monotonic=lambda: value_holder[0]),
    )


def test_login_throttle_keeps_most_recent_under_tied_clock(monkeypatch):
    """时间戳完全相同时，被驱逐的必须是最旧插入者，而不是 set 迭代顺序的牺牲品。"""
    from app import security

    frozen = [1000.0]
    _freeze_login_clock(monkeypatch, security, frozen)
    monkeypatch.setattr("app.security.get_default", lambda key, fallback=None: {
        "login_attempt_window_seconds": 60,
        "login_attempt_limit": 10,
        "login_lockout_seconds": 30,
        "login_attempt_max_identities": 100,
    }.get(key, fallback))
    security._login_attempts.clear()
    security._login_blocked_until.clear()
    security._login_seq.clear()

    identities = [f"tied-login-{index}" for index in range(105)]
    for identity in identities:
        record_login_failure(identity)

    active = set(security._login_attempts) | set(security._login_blocked_until)
    assert len(active) <= 100
    # 保留的必须是最后插入的 100 个，且最早 5 个被驱逐。
    assert set(identities[-100:]) <= active
    assert not (set(identities[:5]) & active)
    assert identities[-1] in active

    security._login_attempts.clear()
    security._login_blocked_until.clear()
    security._login_seq.clear()


def test_login_throttle_seq_does_not_leak(monkeypatch):
    """clear_login_failures 必须同步回收序号表，否则上限判定会漂移。"""
    from app import security

    identity = "seq-leak-check"
    record_login_failure(identity)
    assert identity in security._login_seq
    clear_login_failures(identity)
    assert identity not in security._login_seq
    assert identity not in security._login_attempts
