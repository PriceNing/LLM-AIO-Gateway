"""
Structured logging system with date-based directories, automatic cleanup,
and per-channel log level override.

Config (in config.json):
  "logging": {
    "enabled": true,         // master switch
    "level": "INFO",         // DEBUG | INFO | WARNING | ERROR (default for all channels)
    "log_dir": "logs",       // root directory for log files
    "retention_days": 30,    // auto-delete directories older than this
    "console": false,        // also print to stderr
    "channels": {            // optional per-channel level override
      "tool_calls": "DEBUG",
      "request": "DEBUG"
    }
  }

Log files per day (under logs/YYYY-MM-DD/):
  access.log    - HTTP request summaries (with elapsed_ms)
  error.log     - errors and exceptions
  app.log       - general application messages + liteLLM internal logs
  tool_calls.log - raw tool-call data for debugging
  request.log   - raw request metadata for debugging (by default at DEBUG level)

Each line is JSON with keys: ts, request_id, level, logger, msg
"""

import json
import logging
import os
import sys
import time
import uuid
import threading
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

# Per-request tracing ID, set by middleware in main.py
_request_id: ContextVar[str] = ContextVar("request_id", default="")

_LOG_MANAGER: Optional["LogManager"] = None

LEVEL_MAP = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
}


def _default_logging_config() -> dict:
    return {
        "enabled": True,
        "level": "INFO",
        "log_dir": "logs",
        "retention_days": 30,
        "console": False,
    }


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            "request_id": _request_id.get(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info and record.exc_info[1]:
            entry["exc"] = str(record.exc_info[1])
        return json.dumps(entry, ensure_ascii=False, default=str)


class SafeFileHandler(logging.FileHandler):
    """FileHandler that recreates directories and follows UTC day rollover.

    Application modules keep logger instances for the lifetime of the process,
    so ``LogManager.get_logger()`` may not run again after midnight. Rotate at
    emit time as well, otherwise those long-lived loggers reopen and continue
    writing the previous day's file after its handler was closed.
    """

    def __init__(self, filename, *args, max_bytes: int = 100 * 1024 * 1024, backup_count: int = 5, **kwargs):
        initial = Path(filename).resolve()
        self._daily_root = initial.parent.parent
        self._daily_name = initial.name
        self.max_bytes = max(0, int(max_bytes or 0))
        self.backup_count = max(1, int(backup_count or 1))
        super().__init__(str(initial), *args, **kwargs)

    def _current_day(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _rotate_size_backups(self, target: Path) -> None:
        for idx in range(self.backup_count - 1, 0, -1):
            src = target.with_name(f"{target.name}.{idx}")
            dst = target.with_name(f"{target.name}.{idx + 1}")
            if src.exists():
                try:
                    os.replace(src, dst)
                except OSError:
                    pass
        first = target.with_name(f"{target.name}.1")
        try:
            os.replace(target, first)
        except OSError:
            pass

    def _rollover_if_needed(self) -> None:
        target = (self._daily_root / self._current_day() / self._daily_name).resolve()
        if Path(self.baseFilename) != target:
            if self.stream:
                self.stream.close()
                self.stream = None
            self.baseFilename = str(target)
        if self.max_bytes > 0 and target.exists():
            try:
                size = target.stat().st_size
            except OSError:
                size = 0
            if size >= self.max_bytes:
                if self.stream:
                    self.stream.close()
                    self.stream = None
                self._rotate_size_backups(target)

    def emit(self, record: logging.LogRecord) -> None:
        self._rollover_if_needed()
        super().emit(record)

    def _open(self):
        Path(self.baseFilename).parent.mkdir(parents=True, exist_ok=True)
        return super()._open()


class LogManager:
    # Map logger name suffix -> log file name
    _CHANNELS = {
        "access": "access.log",
        "error": "error.log",
        "app": "app.log",
        "tool_calls": "tool_calls.log",
        "request": "request.log",
        # 运行参数变更审计：config.json 不入库（gitignore）且生产在 volume 里，
        # 没有 VCS 历史可查，「谁在什么时候把哪个键改成了什么」只能靠这份日志。
        "settings": "settings.log",
    }

    @classmethod
    def channels(cls) -> dict[str, str]:
        return dict(cls._CHANNELS)

    def __init__(self):
        self._lock = threading.Lock()
        self._handlers: dict[str, logging.FileHandler] = {}
        self._date_str = ""
        self._configured_log_dir = ""
        self._log_dir = "logs"
        self._retention_days = 30
        self._enabled = True
        self._level = logging.INFO
        self._console = False
        self._channel_levels: dict[str, int] = {}
        self._litellm_captured = False

    def configure(self, config: Optional[dict] = None) -> None:
        with self._lock:
            if config is None:
                config = {}
            self._cfg = {**_default_logging_config(), **config}
            self._log_dir = self._cfg["log_dir"]
            self._retention_days = int(self._cfg["retention_days"])
            self._enabled = bool(self._cfg["enabled"])
            self._level = LEVEL_MAP.get(str(self._cfg["level"]).upper(), logging.INFO)
            self._console = bool(self._cfg.get("console", False))

            # Per-channel level overrides (e.g. {"tool_calls": "DEBUG"})
            self._channel_levels = {}
            for ch_name, ch_level in self._cfg.get("channels", {}).items():
                if ch_name in self._CHANNELS:
                    self._channel_levels[ch_name] = LEVEL_MAP.get(
                        str(ch_level).upper(), logging.DEBUG)

            if self._enabled:
                self._ensure_handlers()
                self._cleanup_old_logs()
                self._capture_litellm_logs()
                self._emit_startup_diagnostics()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def log_dir(self) -> str:
        return self._log_dir

    def get_logger(self, name: str) -> logging.Logger:
        logger = logging.getLogger(f"llmgw.{name}")
        logger.propagate = False

        # Resolve effective level: per-channel override > global > disabled
        channel_key = name.split(".")[-1] if "." in name else name
        if not self._enabled:
            logger.setLevel(logging.CRITICAL + 10)
        elif channel_key in self._channel_levels:
            logger.setLevel(self._channel_levels[channel_key])
        else:
            logger.setLevel(self._level)

        if not self._enabled:
            return logger

        with self._lock:
            self._ensure_handlers()
            handler = self._handlers.get(channel_key, self._handlers.get("app"))
            if handler and handler not in logger.handlers:
                # Remove previous FileHandlers because configure() may have created new handlers,
                # while old handlers may still be attached to loggers, causing duplicate output.
                for h in list(logger.handlers):
                    if isinstance(h, logging.FileHandler):
                        logger.removeHandler(h)
                        h.close()
                logger.addHandler(handler)

            if self._console:
                if not any(isinstance(h, logging.StreamHandler) and h.stream == sys.stderr
                           for h in logger.handlers):
                    ch = logging.StreamHandler(sys.stderr)
                    ch.setFormatter(JsonFormatter())
                    logger.addHandler(ch)

        return logger

    def _today_dir(self) -> Path:
        return Path(self._log_dir) / datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _ensure_handlers(self) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today == self._date_str and self._configured_log_dir == str(self._log_dir) and self._handlers:
            return

        for h in self._handlers.values():
            h.close()
        self._handlers.clear()

        day_dir = self._today_dir()
        day_dir.mkdir(parents=True, exist_ok=True)

        for channel, filename in self._CHANNELS.items():
            path = day_dir / filename
            handler = SafeFileHandler(str(path), encoding="utf-8")
            handler.setFormatter(JsonFormatter())
            handler.setLevel(logging.DEBUG)  # let logger level control filtering
            self._handlers[channel] = handler

        self._date_str = today
        self._configured_log_dir = str(self._log_dir)

    def _cleanup_old_logs(self) -> None:
        import shutil
        root = Path(self._log_dir)
        if not root.exists():
            return
        # retention_days 下限 1：配置为 0 时 cutoff=now 会把当天正在写入的
        # 日期目录也判为过期（Linux 下句柄继续写已删除文件，Windows 下静默失败）。
        retention_days = max(1, int(self._retention_days or 1))
        cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
        for entry in root.iterdir():
            if entry.is_dir():
                try:
                    dir_date = datetime.strptime(entry.name, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
                # 过期日期目录整个删除。以前只删空目录，而非空过期目录永远
                # 不会被清空（代码库内没有任何删除旧日志文件的路径），
                # retention_days 形同虚设，logs/ 无限增长直到占满磁盘。
                if dir_date < cutoff:
                    shutil.rmtree(entry, ignore_errors=True)
            elif entry.is_file():
                # 旧版本直接写在根目录的散落日志文件，按 mtime 过期删除。
                try:
                    mtime = datetime.fromtimestamp(entry.stat().st_mtime, timezone.utc)
                    if mtime < cutoff:
                        entry.unlink(missing_ok=True)
                except OSError:
                    pass

    def _capture_litellm_logs(self) -> None:
        """Route liteLLM's own log output into our app.log channel."""
        try:
            handler = self._handlers.get("app")
            if not handler:
                return
            for logger_name in ("LiteLLM", "litellm", "LiteLLM Router", "LiteLLM Proxy"):
                litellm_logger = logging.getLogger(logger_name)
                litellm_logger.setLevel(self._level)
                if handler not in litellm_logger.handlers:
                    for h in list(litellm_logger.handlers):
                        if isinstance(h, SafeFileHandler):
                            litellm_logger.removeHandler(h)
                    litellm_logger.addHandler(handler)
        except Exception:
            pass  # liteLLM logger capture is best-effort
        self._litellm_captured = True

    def _emit_startup_diagnostics(self) -> None:
        try:
            app_logger = logging.getLogger("llmgw.app")
            app_logger.debug(
                "[logging] configured enabled=%s level=%s log_dir=%s console=%s channels=%s",
                self._enabled,
                logging.getLevelName(self._level),
                self._log_dir,
                self._console,
                {k: logging.getLevelName(v) for k, v in self._channel_levels.items()},
            )
            for channel, handler in self._handlers.items():
                app_logger.debug("[logging] handler channel=%s file=%s", channel, getattr(handler, "baseFilename", ""))
        except Exception:
            pass  # liteLLM handler removal is best-effort


def init_logging(config: Optional[dict] = None) -> LogManager:
    """Initialize the logging system. Called once at app startup."""
    global _LOG_MANAGER
    mgr = get_log_manager()  # Reuse the instance created at import time to avoid stale handlers
    mgr.configure(config)
    return mgr


def get_log_manager() -> LogManager:
    global _LOG_MANAGER
    if _LOG_MANAGER is None:
        _LOG_MANAGER = LogManager()
    return _LOG_MANAGER


def get_logger(name: str) -> logging.Logger:
    return get_log_manager().get_logger(name)


def cleanup_old_logs() -> None:
    """供后台维护任务周期调用：长驻进程运行期间也要执行日志保留清理，
    而不是只在启动 configure() 时清一次。"""
    mgr = get_log_manager()
    if not mgr._enabled:
        return
    try:
        mgr._cleanup_old_logs()
    except Exception:
        pass


def available_log_channels() -> dict[str, str]:
    return LogManager.channels()


def _configured_log_dir() -> str:
    manager_dir = get_log_manager().log_dir
    if manager_dir:
        return str(manager_dir)
    try:
        from app.config import get_config
        logging_config = get_config().config.get("logging") or {}
        return str(logging_config.get("log_dir") or manager_dir)
    except Exception:
        return manager_dir


def list_log_dates() -> list[str]:
    root = Path(_configured_log_dir())
    if not root.exists():
        return []
    dates = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        try:
            datetime.strptime(entry.name, "%Y-%m-%d")
        except ValueError:
            continue
        dates.append(entry.name)
    return sorted(dates, reverse=True)


def _log_file_path(date: str, channel: str) -> Path:
    channels = available_log_channels()
    if channel not in channels:
        raise ValueError("invalid log channel")
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("invalid log date") from exc

    root = Path(_configured_log_dir()).resolve()
    path = (root / date / channels[channel]).resolve()
    if root != path and root not in path.parents:
        raise ValueError("invalid log path")
    return path


def read_log_entries(
    date: str,
    channel: str,
    *,
    limit: int = 200,
    offset: int = 0,
    level: str = "",
    q: str = "",
) -> dict:
    path = _log_file_path(date, channel)
    limit = max(1, min(int(limit), 1000))
    offset = max(0, int(offset))
    level = str(level or "").upper().strip()
    q = str(q or "").lower().strip()

    if not path.exists():
        return {"items": [], "total": 0, "limit": limit, "offset": offset, "path": str(path)}

    # 两遍扫描（bug-2026-10-05 L-22）：第一遍只做匹配判定、记录命中行号，
    # 第二遍只解析当前页需要的行。旧实现把全文件所有匹配行都解析成 dict 并
    # 保留 raw 文本再切片，大日志文件下内存/延迟随文件线性放大。
    def _matches(raw: str) -> bool:
        if q and q not in raw.lower():
            return False
        if level:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = None
            entry_level = str(parsed.get("level") or "").upper() if isinstance(parsed, dict) else ""
            if entry_level != level:
                return False
        return True

    matched_lines: list[int] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh, start=1):
            raw = line.rstrip("\r\n")
            if not raw:
                continue
            if _matches(raw):
                matched_lines.append(line_no)

    total = len(matched_lines)
    # 新→旧排序后取分页窗口；page_by_no 供第二遍按行号回读。
    newest_first = sorted(matched_lines, reverse=True)
    page_nos = set(newest_first[offset:offset + limit])
    items = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh, start=1):
            if line_no not in page_nos:
                continue
            raw = line.rstrip("\r\n")
            try:
                entry = json.loads(raw)
                if not isinstance(entry, dict):
                    entry = {"msg": raw}
            except json.JSONDecodeError:
                entry = {"msg": raw}
            entry.setdefault("ts", "")
            entry.setdefault("request_id", "")
            entry.setdefault("level", "")
            entry.setdefault("logger", "")
            entry.setdefault("msg", raw)
            entry["line"] = line_no
            entry["raw"] = raw
            items.append(entry)
    items.sort(key=lambda entry: entry["line"], reverse=True)

    return {
        "items": items,
        "total": total,
        "limit": limit,
        "offset": offset,
        "path": str(path),
    }


def set_request_id(rid: str = "") -> None:
    _request_id.set(rid)


def get_request_id() -> str:
    return _request_id.get() or ""


def generate_request_id() -> str:
    return uuid.uuid4().hex[:12]
