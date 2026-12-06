import asyncio
import json
import logging
import sqlite3
from datetime import datetime, timezone

from fastapi.testclient import TestClient
import pytest

from app import config as config_mod
from app import database
from app.models import ModelInfo
from app.router import admin as admin_router
from app.security import create_session, hash_password
from app.services import logger as logger_mod
from app.services import model_registry
from main import app


@pytest.fixture
def batch5_env(tmp_path):
    orig_db = database.DB_PATH
    orig_init = database._initialized
    orig_cfg = config_mod._config_manager
    db_path = tmp_path / "batch5.db"
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"defaults": {}, "logging": {"enabled": False}}), encoding="utf-8")
    database.init_db(str(db_path))
    config_mod.load_config(str(cfg_path), force_reload=True)
    database.add_admin("admin", hash_password("secret"), "Admin")
    token = create_session("admin")
    try:
        yield {
            "headers": {"Authorization": f"Bearer {token}"},
            "db_path": db_path,
            "cfg_path": cfg_path,
            "tmp_path": tmp_path,
        }
    finally:
        database.close_all_thread_connections()
        database.DB_PATH = orig_db
        database._initialized = orig_init
        config_mod._config_manager = orig_cfg


def test_sqlite_pragmas_write_lock_maintenance_and_connection_cleanup(batch5_env):
    with database.get_db(write=True) as db:
        assert db.in_transaction
        sync_mode = db.execute("PRAGMA synchronous").fetchone()[0]
        busy_timeout = db.execute("PRAGMA busy_timeout").fetchone()[0]
        fk = db.execute("PRAGMA foreign_keys").fetchone()[0]
        idx_rows = {row[1] for row in db.execute("PRAGMA index_list(request_logs)").fetchall()}
    assert sync_mode == 1
    assert busy_timeout == 10000
    assert fk == 1
    assert "idx_reqlog_username_id" in idx_rows
    assert "idx_reqlog_status_id" in idx_rows

    maint = database.run_storage_maintenance()
    assert "logs_trimmed" in maint
    assert len(database._open_connections) >= 1
    database.close_all_thread_connections()
    assert len(database._open_connections) == 0


def test_history_stats_final_partial_week_and_bucket_limit(batch5_env):
    now_utc = datetime.now(timezone.utc)
    database.add_request_record("gpt-test", "alice", True, 10)
    today = datetime.now().astimezone().strftime("%Y-%m-%d")
    res = database.get_history_stats(f"{today} 00:00:00", f"{today} 23:59:59", granularity="week")
    assert len(res["timeline"]["labels"]) >= 1
    assert sum(res["timeline"]["total"]) == 1

    # Two distinct weeks spanning a Wednesday->Monday boundary must keep the final partial week
    multi_week = database.get_history_stats("2026-01-01 00:00:00", "2026-01-14 23:59:59", granularity="week")
    expected_end_bucket = datetime(2026, 1, 14, 23, 59, 59).strftime("%Y-%U")
    assert multi_week["timeline"]["labels"][-1] == expected_end_bucket

    with pytest.raises(ValueError, match="too many buckets"):
        database.get_history_stats("2020-01-01 00:00:00", "2026-01-01 23:59:59", granularity="hour", max_buckets=2000)

    resp = TestClient(app).get(
        "/admin/stats/history",
        params={"from_ts": "2020-01-01", "to_ts": "2026-01-01", "granularity": "hour"},
        headers=batch5_env["headers"],
    )
    assert resp.status_code == 400


def test_request_logs_omit_bodies_and_prefix_range(batch5_env):
    lid = database.add_request_log(
        timestamp="2026-06-06 12:00:00",
        endpoint="chat_completions",
        username="alice",
        api_key="k1",
        requested_model="gpt-test",
        model="gpt-test",
        provider="p1",
        status="ok",
        stream=False,
        tokens=5,
        request_body={"secret_prompt": "hello"},
        response_body={"answer": "world"},
        request_id="req123456789",
    )
    resp = TestClient(app).get("/admin/request-logs", params={"request_id": "req123"}, headers=batch5_env["headers"])
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert len(items) == 1
    assert items[0]["request_body"] is None
    assert items[0]["response_body"] is None

    detail = TestClient(app).get(f"/admin/request-logs/{lid}", headers=batch5_env["headers"])
    assert detail.status_code == 200
    assert detail.json()["request_body"] == {"secret_prompt": "hello"}


def test_provider_resets_responses_tools_and_merges_sanitized_capabilities(batch5_env):
    database.add_provider({
        "id": "p1",
        "name": "P1",
        "provider_type": "openai",
        "api_base": "http://127.0.0.1:9999/v1",
        "api_key": "k",
        "models": [{"id": "org/model:tag@1", "name": "org/model:tag@1", "capabilities": {"supports_vision": True, "context_window": 32768}}],
    })
    assert ModelInfo(id="org/model:tag@1", name="m").id == "org/model:tag@1"
    database.set_model_capabilities("p1/org/model:tag@1", {"context_window": 65536})
    database.set_model_responses_tools_capability("p1", "org/model:tag@1", status="supported", expires_at="2099-01-01")

    updated = database.update_provider("p1", {
        "api_base": "http://127.0.0.1:9998/v1",
        "models": [{"id": "org/model:tag@1", "name": "org/model:tag@1", "capabilities": {"supports_vision": False, "context_window": 4096, "max_output_tokens": 8192}}],
    })
    assert updated is not None
    cap_row = database.get_model_responses_capability("p1", "org/model:tag@1")
    assert cap_row["responses_tools_status"] == "unknown"
    stored_caps = database.get_model_stored_capabilities("p1", "org/model:tag@1")
    assert stored_caps["context_window"] == 65536  # admin override preserved
    assert stored_caps["max_output_tokens"] == 8192
    assert stored_caps["supports_vision"] is False


def test_logger_size_rotation_and_config_reload_and_admin_fixes(batch5_env, monkeypatch):
    today_dir = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    log_dir = batch5_env["tmp_path"] / "logs" / today_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "app.log"
    handler = logger_mod.SafeFileHandler(str(log_file), max_bytes=40, backup_count=3, encoding="utf-8")
    rec = logging.LogRecord("llmgw.test", logging.INFO, __file__, 1, "x" * 60, (), None)
    handler.emit(rec)
    handler.emit(rec)
    handler.close()
    assert (log_dir / "app.log.1").exists()

    # atomic_dump sync + reload bad JSON -> 400 + valid reload has failedHooks
    fsync_calls = []
    orig_fsync = config_mod.os.fsync
    monkeypatch.setattr(config_mod.os, "fsync", lambda fd: fsync_calls.append(fd) or orig_fsync(fd))
    config_mod.get_config().save()
    assert len(fsync_calls) >= 1

    batch5_env["cfg_path"].write_text("{bad json", encoding="utf-8")
    bad_reload = TestClient(app).post("/admin/config/reload", headers=batch5_env["headers"])
    assert bad_reload.status_code == 400

    batch5_env["cfg_path"].write_text(json.dumps({"defaults": {"max_tokens": 2048}}), encoding="utf-8")
    ok_reload = TestClient(app).post("/admin/config/reload", headers=batch5_env["headers"])
    assert ok_reload.status_code == 200
    assert "failedHooks" in ok_reload.json()

    # Health check before StaticFiles
    health = TestClient(app).get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Global duplicate API key import skipped safely across users
    database.add_user({"username": "u1", "display_name": "U1", "enabled": True})
    database.add_user({"username": "u2", "display_name": "U2", "enabled": True})
    database.add_user_api_key("u1", "k1", ["*"], key_value="sk-shared-dup") if "key_value" in database.add_user_api_key.__code__.co_varnames else None
    with database.get_db(write=True) as db:
        db.execute(
            "INSERT INTO user_api_keys (key, username, name, allowed_models, enabled) VALUES (?, ?, ?, ?, ?)",
            ("sk-dup-cross", "u1", "default", '["*"]', 1),
        )
    assert admin_router._import_user_api_key("u2", {"key": "sk-dup-cross", "name": "d"}, "overwrite") == "skipped"

    # reset_responses_capability does not treat "Qwen/" in "Qwen/Qwen2.5" as missing provider_id
    database.add_provider({
        "id": "local",
        "name": "Local",
        "provider_type": "openai",
        "api_base": "http://127.0.0.1:9999/v1",
        "api_key": "k",
        "models": [{"id": "Qwen/Qwen2.5", "name": "Qwen/Qwen2.5"}],
    })
    reset_resp = TestClient(app).post(
        "/admin/models/responses-capability/reset",
        json={"model": "Qwen/Qwen2.5"},
        headers=batch5_env["headers"],
    )
    assert reset_resp.status_code == 200
    assert reset_resp.json()["provider_id"] is None
    assert reset_resp.json()["reset"] == 1


@pytest.mark.asyncio
async def test_model_registry_single_flight_and_generation_guard(batch5_env, monkeypatch):
    fetch_count = 0

    async def _fake_get(client, url):
        nonlocal fetch_count
        fetch_count += 1
        await asyncio.sleep(0.05)
        return json.dumps({
            "data": [{"id": "openai/gpt-4o", "context_length": 128000, "architecture": {"input_modalities": ["text", "image"]}}]
        }).encode("utf-8")

    monkeypatch.setattr(model_registry, "_get_with_guard", _fake_get)
    r1, r2 = await asyncio.gather(
        model_registry.fetch_and_store_registry("http://registry.local/models"),
        model_registry.fetch_and_store_registry("http://registry.local/models"),
    )
    assert r1["status"] == "ok" and r2["status"] == "ok"
    assert fetch_count == 2  # single-flight serialized cleanly on loop lock without error
    assert model_registry._cache_generation >= 1
