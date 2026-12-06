from types import SimpleNamespace
import asyncio
import os
import sqlite3
import time

from fastapi.testclient import TestClient
import pytest

from app import database
from app.adapters.comfyui import _headers as comfyui_headers
from app.adapters.imagegen import ImageGenerationResult, _headers as imagegen_headers
from app.core.image_batch import ImageInvocationCache
from app.core.image_bridge import (
    IMAGE_BRIDGE_TOOL_NAME,
    configure_internal_image_bridge,
    should_inject_image_bridge,
)
from app.core.image_orchestration import run_image_bridge
from app.core.image_results import (
    cleanup_image_results,
    find_image_result,
    store_image_results,
)
from app.core.output import InternalOutputEvent, InternalOutputMessage, InternalToolCallOutput
from app.core.policy import RoutingDecision
from app.core.state import image_generation_budget, charge_image_generation_budget
from app.core.types import InternalMessage, InternalPart, InternalRequest, InternalTool
from app.router import proxy
from main import app
from tests.image_fixtures import png_data_uri


def _clear_budget():
    with image_generation_budget._lock:
        image_generation_budget._data.clear()


@pytest.fixture
def batch4_app_db(tmp_path, monkeypatch):
    orig_db = database.DB_PATH
    orig_init = database._initialized
    db_file = tmp_path / "batch4.db"
    image_dir = tmp_path / "generated-images"
    database.init_db(str(db_file))
    _clear_budget()

    database.add_provider({
        "id": "chat",
        "name": "Chat",
        "provider_type": "openai",
        "api_base": "http://127.0.0.1:9999/v1",
        "api_key": "k",
        "models": [{"id": "chat-model", "name": "chat-model"}],
    })
    database.set_model_image_generation("chat/chat-model", True)
    database.upsert_image_generator("default", {
        "backend_type": "external_model",
        "api_base": "http://127.0.0.1:9998/v1",
        "api_key": "ik",
        "model": "img-model",
        "enabled": True,
        "image_param_profile": "aspect_ratio",
    })
    database.add_user({"username": "alice", "display_name": "Alice", "enabled": True})
    key = database.add_user_api_key("alice", "default", ["chat/chat-model"])["key"]
    monkeypatch.setattr("app.core.image_results.image_result_directory", lambda: image_dir)
    monkeypatch.setattr("app.router.proxy._conversation_cache_key", lambda *a, **kw: "batch4:conv:key")
    try:
        yield {"headers": {"Authorization": f"Bearer {key}"}, "db_path": db_file, "image_dir": image_dir}
    finally:
        _clear_budget()
        database.close_thread_connection()
        database.DB_PATH = orig_db
        database._initialized = orig_init


def test_image_param_profile_persisted_and_migrated(tmp_path):
    db_file = tmp_path / "migrate.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute("""
        CREATE TABLE image_generators (
            id TEXT PRIMARY KEY,
            backend_type TEXT NOT NULL DEFAULT 'existing_model',
            provider_model TEXT NOT NULL DEFAULT '',
            api_base TEXT NOT NULL DEFAULT '',
            model TEXT NOT NULL DEFAULT '',
            api_key TEXT NOT NULL DEFAULT '',
            timeout INTEGER NOT NULL DEFAULT 180,
            enabled INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT ''
        )
    """)
    conn.execute("""
        CREATE TABLE provider_models (
            provider_id TEXT,
            model_id TEXT,
            model_name TEXT,
            enabled INTEGER DEFAULT 1
        )
    """)
    conn.commit()
    database._migrate_image_generation(conn)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(image_generators)").fetchall()}
    conn.close()
    assert "image_param_profile" in cols

    orig_db = database.DB_PATH
    orig_init = database._initialized
    try:
        database.close_thread_connection()
        database.init_db(str(tmp_path / "roundtrip.db"))
        saved = database.upsert_image_generator("g1", {"backend_type": "external_model", "image_param_profile": "aspect_ratio"})
        assert saved["image_param_profile"] == "aspect_ratio"
        cleared = database.upsert_image_generator("g1", {"image_param_profile": ""})
        assert cleared["image_param_profile"] == ""
    finally:
        database.close_thread_connection()
        database.DB_PATH = orig_db
        database._initialized = orig_init


def test_image_batch_cancelled_future_eviction_and_waiter_isolation(monkeypatch):
    cache = ImageInvocationCache()
    claim1 = cache.claim("k1", ttl_seconds=60, max_entries=10)
    claim1.future.cancel()
    claim2 = cache.claim("k1", ttl_seconds=60, max_entries=10)
    assert claim2.owner is True
    assert claim2.future is not claim1.future

    async def _run_waiter_isolation():
        proxy.image_invocation_cache.clear()
        orig_generate = proxy._generate_with_configured_backend
        gate = asyncio.Event()

        async def _slow_gen(prompt, args, *, generator=None):
            await gate.wait()
            return [ImageGenerationResult(png_data_uri())], {"backend_type": "external_model"}

        monkeypatch.setattr(proxy, "_generate_with_configured_backend", _slow_gen)
        monkeypatch.setattr(proxy, "store_image_results", lambda items: [])
        monkeypatch.setattr(proxy, "generation_results_from_stored", lambda items, **kw: [ImageGenerationResult(png_data_uri())])

        owner_task = asyncio.create_task(proxy._generate_and_store_cached(
            prompt="cat", arguments={}, generator={}, cache_key="iso-key",
        ))
        await asyncio.sleep(0.02)

        waiter1 = asyncio.create_task(proxy._generate_and_store_cached(prompt="cat", arguments={}, generator={}, cache_key="iso-key"))
        waiter2 = asyncio.create_task(proxy._generate_and_store_cached(prompt="cat", arguments={}, generator={}, cache_key="iso-key"))
        await asyncio.sleep(0.02)
        waiter1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter1
        gate.set()
        res_owner, _, _ = await owner_task
        res_waiter2, _, _ = await waiter2
        assert res_owner[0].data_uri.startswith("data:image/png;base64,")
        assert res_waiter2[0].data_uri.startswith("data:image/png;base64,")
        proxy.image_invocation_cache.clear()
        monkeypatch.setattr(proxy, "_generate_with_configured_backend", orig_generate)

    asyncio.run(_run_waiter_isolation())


@pytest.mark.asyncio
async def test_image_orchestration_budget_exhaustion_and_refund():
    _clear_budget()
    policy = SimpleNamespace(conv_key="conv-budget-1")
    internal = InternalRequest(
        endpoint="/v1/chat/completions",
        requested_model="m",
        target_model="m",
        messages=[InternalMessage(role="user", parts=[InternalPart(kind="text", text="draw")])],
        tools=[InternalTool(name=IMAGE_BRIDGE_TOOL_NAME, description="gen", parameters={"type": "object"})],
    )

    async def _boom_exec(invocations, progress=None):
        raise RuntimeError("backend died")

    with pytest.raises(RuntimeError, match="backend died"):
        await run_image_bridge(
            internal,
            policy=policy,
            model="m",
            temperature=0.7,
            max_tokens=100,
            base_details={},
            running_details={},
            configured_generator={},
            planner_output=InternalOutputMessage(
                tool_calls=[InternalToolCallOutput(id="c1", call_id="c1", name=IMAGE_BRIDGE_TOOL_NAME, arguments='{"prompt":"x"}')]
            ),
            planner_provider_info={},
            planner_provider_id="p",
            has_client_image_exec_tool=False,
            call_model=lambda *a, **kw: None,
            execute_invocations=_boom_exec,
            build_artifacts=lambda *a, **kw: [],
            render_client_output=lambda r, s, art, u: (InternalOutputMessage(text="ok"), "markdown"),
            latest_user_text=lambda: "draw",
            record_running=lambda: 1,
            on_progress=lambda d: None,
            describe_upstream=lambda o, pid: ({}, "m", pid),
            merge_upstream=lambda a, b: {**a, **b},
        )
    assert (image_generation_budget.get("conv-budget-1") or 0) == 0

    charge_image_generation_budget("conv-budget-2", 50)
    policy2 = SimpleNamespace(conv_key="conv-budget-2")
    cont_calls = []

    async def _cont_model(pol, req, **kw):
        cont_calls.append(len(req.tools))
        return InternalOutputMessage(text="Sorry, budget reached.", finish_reason="stop", usage={"total_tokens": 2}), {}, "p"

    outcome = await run_image_bridge(
        internal,
        policy=policy2,
        model="m",
        temperature=0.7,
        max_tokens=100,
        base_details={},
        running_details={},
        configured_generator={},
        planner_output=InternalOutputMessage(
            tool_calls=[InternalToolCallOutput(id="c2", call_id="c2", name=IMAGE_BRIDGE_TOOL_NAME, arguments='{"prompt":"y"}')]
        ),
        planner_provider_info={},
        planner_provider_id="p",
        has_client_image_exec_tool=False,
        call_model=_cont_model,
        execute_invocations=_boom_exec,
        build_artifacts=lambda *a, **kw: [],
        render_client_output=lambda r, s, art, u: (InternalOutputMessage(text="ok"), "markdown"),
        latest_user_text=lambda: "draw",
        record_running=lambda: 1,
        on_progress=lambda d: None,
        describe_upstream=lambda o, pid: ({}, "m", pid),
        merge_upstream=lambda a, b: {**a, **b},
    )
    assert outcome is not None
    assert cont_calls == [0]
    assert outcome.image_output.tool_calls == []
    assert "budget reached" in outcome.image_output.text.lower()
    _clear_budget()


def test_image_bridge_respects_tool_choice_and_headers():
    assert should_inject_image_bridge(image_enabled=True, tool_choice="none") is False
    assert should_inject_image_bridge(image_enabled=True, tool_choice={"type": "function", "function": {"name": "other"}}) is False
    assert should_inject_image_bridge(image_enabled=True, tool_choice="required") is True

    req = InternalRequest(
        endpoint="/v1/chat/completions",
        requested_model="m",
        target_model="m",
        messages=[InternalMessage(role="user", parts=[InternalPart(kind="text", text="hi")])],
        tool_choice="required",
    )
    configure_internal_image_bridge(req, {"tool_choice": "required"})
    assert req.tool_choice == "required"
    assert req.extra["tool_choice"] == "required"

    assert imagegen_headers({"api_key": "k", "upstream_headers": {"X-A": "1"}, "extra_headers": {"X-B": "2"}})["X-A"] == "1"
    assert comfyui_headers({"api_key": "k", "upstream_headers": {"X-A": "1"}, "extra_headers": {"X-B": "2"}})["X-B"] == "2"


def test_image_results_ttl_enforcement_and_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr("app.core.image_results.get_default", lambda k, d=None: 60 if k == "image_result_ttl_seconds" else d)
    stored = store_image_results([ImageGenerationResult(png_data_uri())], directory=tmp_path)
    token = stored[0].token
    assert find_image_result(token, directory=tmp_path) is not None

    old = time.time() - 120
    os.utime(stored[0].path, (old, old))
    assert find_image_result(token, directory=tmp_path) is None
    assert not stored[0].path.exists()

    stored2 = store_image_results([ImageGenerationResult(png_data_uri())], directory=tmp_path)
    os.utime(stored2[0].path, (old, old))
    cleanup_image_results(directory=tmp_path)
    assert not stored2[0].path.exists()


def test_chat_stream_bridge_emits_progress_before_generation_and_cleans_running_log_on_failure(batch4_app_db, monkeypatch):
    order = []

    async def fake_stream(internal, **kwargs):
        order.append("stream_call")
        yield InternalOutputEvent(kind="tool_call_start", tool_index=0, tool_call_id="c1", name=IMAGE_BRIDGE_TOOL_NAME)
        yield InternalOutputEvent(kind="tool_call_arguments_delta", tool_index=0, tool_call_id="c1", name=IMAGE_BRIDGE_TOOL_NAME, arguments_delta='{"prompt":"apple"}')
        yield InternalOutputEvent(kind="tool_call_done", tool_index=0, tool_call_id="c1", name=IMAGE_BRIDGE_TOOL_NAME, arguments='{"prompt":"apple"}')
        yield InternalOutputEvent(kind="message_done", finish_reason="tool_calls")

    orig_run = proxy.run_image_bridge

    async def spy_run_bridge(*args, **kwargs):
        order.append("run_bridge")
        return await orig_run(*args, **kwargs)

    async def fake_generate(config, **kwargs):
        order.append("generate")
        return [ImageGenerationResult(png_data_uri())]

    async def fake_cont(pol, req, **kw):
        return InternalOutputMessage(text="Done", finish_reason="stop", usage={"total_tokens": 5}), {}, "chat"

    monkeypatch.setattr(proxy, "_stream_events_with_fallbacks", fake_stream)
    monkeypatch.setattr(proxy, "run_image_bridge", spy_run_bridge)
    monkeypatch.setattr(proxy, "generate_images", fake_generate)
    monkeypatch.setattr(proxy, "_call_nonstream_with_fallbacks", fake_cont)

    resp = TestClient(app).post(
        "/v1/chat/completions",
        headers=batch4_app_db["headers"],
        json={"model": "chat/chat-model", "stream": True, "messages": [{"role": "user", "content": "draw apple"}]},
    )
    assert resp.status_code == 200
    assert order == ["stream_call", "run_bridge", "generate"]
    assert "正在生成图片" in resp.text

    async def fake_nonstream_planner(pol, req, **kw):
        return InternalOutputMessage(
            tool_calls=[InternalToolCallOutput(id="c2", call_id="c2", name=IMAGE_BRIDGE_TOOL_NAME, arguments='{"prompt":"fail"}')],
            finish_reason="tool_calls",
            usage={"total_tokens": 3},
        ), {"id": "chat"}, "chat"

    async def fail_generate(config, **kwargs):
        raise RuntimeError("image backend crashed")

    monkeypatch.setattr(proxy, "_call_nonstream_with_fallbacks", fake_nonstream_planner)
    monkeypatch.setattr(proxy, "generate_images", fail_generate)
    fail_resp = TestClient(app).post(
        "/v1/chat/completions",
        headers=batch4_app_db["headers"],
        json={"model": "chat/chat-model", "stream": False, "messages": [{"role": "user", "content": "draw fail"}]},
    )
    assert fail_resp.status_code >= 500
    with database.get_db() as db:
        running_rows = db.execute("SELECT COUNT(*) FROM request_logs WHERE status = 'running'").fetchone()[0]
    assert running_rows == 0
