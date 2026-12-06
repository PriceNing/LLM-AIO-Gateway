import sys
import io
import asyncio
import contextlib
import re
import time
# Windows cmd.exe uses GBK by default, which can't encode emoji (e.g. OK).
# Reconfigure stdout/stderr to UTF-8 so diagnostic prints don't crash.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from app import __version__
from app.config import load_config, get_config, get_default
from app.core.body_limit import RequestBodyLimitMiddleware
from app.core.runtime_config import apply_runtime_config
from app.services.logger import get_logger, init_logging, set_request_id, generate_request_id
from app.router import admin, auth, proxy

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "app" / "web" / "static"


# 客户端可自带的 request id 白名单：可见 ASCII、无空格/控制字符，长度受限，
# 避免污染日志行与前缀查询。
_CLIENT_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")


class RequestIdMiddleware(BaseHTTPMiddleware):
    """Assign a unique request_id to every HTTP request for log tracing."""
    async def dispatch(self, request: Request, call_next):
        # 客户端 id 只在通过白名单校验时采用：旧实现原样信任任意头值，
        # 伪造/超长/控制字符会污染日志关联与 request_id 前缀查询
        # （bug-2026-10-05 L-20）。不合格一律换成服务端 uuid。
        client_rid = request.headers.get("X-Request-ID") or ""
        if _CLIENT_REQUEST_ID_RE.fullmatch(client_rid):
            rid = client_rid
        else:
            rid = generate_request_id()
        set_request_id(rid)
        start = time.perf_counter()
        access_log = get_logger("access")
        error_log = get_logger("error")
        try:
            response = await call_next(request)
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            error_log.exception(
                "[http.exception] method=%s path=%s elapsed_ms=%d error=%s",
                request.method,
                request.url.path,
                elapsed_ms,
                exc,
            )
            raise
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        response.headers["X-Request-ID"] = rid
        access_log.info(
            "[http] method=%s path=%s status=%d elapsed_ms=%d",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response


def _maintenance_interval() -> int:
    """存储维护周期（秒）：每轮现读，且走 get_default。

    以前只在启动时读一次、还直接摸 cfg.config["defaults"]，绕过统一读取口，
    导致设置页改完不生效。下限 5 秒防止把维护循环调成忙等。
    """
    try:
        interval = int(get_default("storage_maintenance_interval_seconds", 60))
    except (TypeError, ValueError):
        interval = 60
    return max(5, interval)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.core.outcome import set_shutting_down
    # 停机标志必须在启动段重置：同进程重复 lifespan（TestClient、嵌入式、
    # 未来可能的多轮启停）若沿用上一轮的 True，后续请求的 CancelledError
    # 会被永久归因为"服务端停机取消"（bug-2026-10-05 R-6）。
    set_shutting_down(False)
    from app.database import init_db, run_storage_maintenance, close_all_thread_connections
    cfg = load_config()
    db_path = cfg.config.get("database", "data.db")
    init_db(db_path)

    init_logging(cfg.config.get("logging"))

    # 把配置推送到“结构上定死”的运行时对象（TTL 缓存上限、内存请求日志 maxlen、
    # litellm 全局超时）。管理页写入与 /admin/config/reload 走同一个入口。
    logger = get_logger("app")
    runtime_applied = apply_runtime_config()
    logger.info("[runtime_config] startup applied=%s", runtime_applied)
    # 启动期依赖版本自检（P1-6）：只告警不阻断，环境差异留给运维处置。
    from app.core.version_check import check_litellm_version
    check_litellm_version()
    stop_maintenance = asyncio.Event()

    async def _maintenance_loop():
        """周期裁剪请求日志并清理过期历史记录（P7/Q4）。"""
        while not stop_maintenance.is_set():
            interval = _maintenance_interval()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop_maintenance.wait(), timeout=interval)
            if stop_maintenance.is_set():
                break
            try:
                result = await asyncio.to_thread(run_storage_maintenance)
                logger.debug("[storage.maintenance] %s", result)
            except Exception as exc:
                logger.warning("[storage.maintenance] failed: %s", exc)
            try:
                # 日志保留清理也要周期性执行，否则长驻进程只在启动时清一次，
                # logs/ 会无限增长。
                from app.services.logger import cleanup_old_logs
                await asyncio.to_thread(cleanup_old_logs)
            except Exception as exc:
                logger.warning("[storage.maintenance] log cleanup failed: %s", exc)
            try:
                from app.core.image_results import cleanup_image_results
                await asyncio.to_thread(cleanup_image_results)
            except Exception as exc:
                logger.warning("[storage.maintenance] image cleanup failed: %s", exc)
            try:
                # 在线模型能力注册表：超过 TTL 才拉取（默认 7 天），
                # 失败不影响既有缓存，离线部署可在 config 中关闭。
                from app.services.model_registry import refresh_registry_if_stale
                registry_result = await refresh_registry_if_stale()
                if registry_result:
                    logger.info("[model_registry] refresh %s models=%s", registry_result.get("status"), registry_result.get("models", "-"))
            except Exception as exc:
                logger.warning("[model_registry] refresh failed: %s", exc)

    maintenance_task = asyncio.create_task(_maintenance_loop())
    try:
        yield
    finally:
        from app.core.outcome import set_shutting_down
        set_shutting_down(True)
        stop_maintenance.set()
        maintenance_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await maintenance_task
        # 后台线程与主线程缓存的 SQLite 连接需显式释放（Q7）。
        from app.security import stop_session_cleanup
        stop_session_cleanup()
        from app.services.http_pool import aclose_shared_clients
        await aclose_shared_clients()
        with contextlib.suppress(Exception):
            await asyncio.to_thread(close_all_thread_connections)
        close_all_thread_connections()


app = FastAPI(title="LLM AIO Gateway", version=__version__, lifespan=lifespan)

app.add_middleware(RequestBodyLimitMiddleware)
app.add_middleware(RequestIdMiddleware)
# 默认仍为 "*" 以免破坏既有部署；生产环境应在 config.json 的
# cors_allow_origins 里填写具体来源（S9）。
_cors_origins = get_config().config.get("cors_allow_origins") or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=[str(origin) for origin in _cors_origins],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router, prefix="/auth", tags=["auth"])
app.include_router(admin.router, prefix="/admin", tags=["admin"])
app.include_router(proxy.router, prefix="/v1", tags=["proxy"])

# Also mount proxy routes at root level for SDKs (OpenCode, etc.) that resolve
# {baseURL}/chat/completions via JS URL semantics, which drops the base path.
app.include_router(proxy.router, prefix="", tags=["proxy-root"])

@app.get("/health")
async def health():
    return {"status": "ok", "version": __version__}


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    cfg = load_config(force_reload=True)
    uvicorn.run(
        "main:app",
        host=cfg.config.get("host", "0.0.0.0"),
        port=int(cfg.config.get("port", 8000)),
        reload=bool(cfg.config.get("reload", False)),
        timeout_graceful_shutdown=20,
    )
