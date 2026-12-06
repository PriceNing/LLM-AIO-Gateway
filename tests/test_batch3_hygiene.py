"""批次 3 工程卫生回归锁（P1-6 / P2-1 / P2-2 / P2-6）。

覆盖：依赖声明、启动期 litellm 版本自检行为、config.example.json 与代码默认值不漂移、
CI 工作流关键接线。所有断言只读，不改共享环境。
"""

import json
import logging
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


# -- P1-6：依赖声明 --

def test_requirements_declare_direct_import_dependencies():
    """starlette 被代码直接 import（body_limit），必须显式声明而不是蹭 fastapi 传递依赖。"""
    lines = [line.strip() for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    assert any(line.startswith("starlette") for line in lines), "starlette 需显式列入 requirements.txt"


def test_requirements_free_of_unused_bcrypt():
    """密码哈希统一 hashlib.pbkdf2_hmac；bcrypt 无源码引用，不得回流到运行依赖。"""
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "bcrypt" not in text


def test_pyproject_declares_python_support_range():
    tomllib = pytest.importorskip("tomllib")
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    # 支持范围单一声明位：PEP 621 requires-python（ruff 亦从它推断下限）
    assert data["project"]["requires-python"] == ">=3.10,<3.13"
    assert data["tool"]["ruff"]["target-version"] == "py310"


# -- P1-6：启动期 litellm 版本自检（只告警、绝不抛错） --

@pytest.fixture
def capture_app_warnings():
    """直接把 handler 挂到 llmgw.app：init_logging 会关掉 propagate，caplog 不可靠。"""
    from app.services.logger import get_logger

    log = get_logger("app")
    records: list[logging.LogRecord] = []

    class _Handler(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Handler(level=logging.DEBUG)
    original_level = log.level
    log.setLevel(logging.DEBUG)
    log.addHandler(handler)
    try:
        yield records
    finally:
        log.removeHandler(handler)
        log.setLevel(original_level)


def test_litellm_version_check_match_is_silent(capture_app_warnings, monkeypatch):
    from app.core import version_check

    monkeypatch.setattr(version_check, "installed_version", lambda pkg: version_check.PINNED_LITELLM_VERSION)
    assert version_check.check_litellm_version() is None
    assert [r for r in capture_app_warnings if r.levelno >= logging.WARNING] == []


def test_litellm_version_check_mismatch_warns_without_raising(capture_app_warnings, monkeypatch):
    from app.core import version_check

    monkeypatch.setattr(version_check, "installed_version", lambda pkg: "9.9.9")
    message = version_check.check_litellm_version()
    assert message and "9.9.9" in message and version_check.PINNED_LITELLM_VERSION in message
    warnings = [r for r in capture_app_warnings if r.levelno == logging.WARNING]
    assert len(warnings) == 1, "不匹配必须且只记录一条 WARNING"
    assert "[version_check]" in warnings[0].getMessage()


def test_litellm_version_check_missing_metadata_is_tolerated(capture_app_warnings, monkeypatch):
    """无法判定（未安装/元数据缺失）时不得抛错阻断启动，也不误报警。"""
    from app.core import version_check

    monkeypatch.setattr(version_check, "installed_version", lambda pkg: None)
    assert version_check.check_litellm_version() is None
    assert [r for r in capture_app_warnings if r.levelno >= logging.WARNING] == []


# -- P2-2：config.example.json 与代码默认值一致性 --

def test_config_example_defaults_match_code_exactly():
    """示例文件 defaults 与 default_config()["defaults"] 键集合及值完全一致，防止再次漂移。"""
    from app.config import default_config

    example = json.loads((ROOT / "config.example.json").read_text(encoding="utf-8"))
    code_defaults = default_config()["defaults"]
    example_defaults = example["defaults"]
    assert set(example_defaults) == set(code_defaults), (
        f"仅示例有: {set(example_defaults) - set(code_defaults)}; "
        f"仅代码有: {set(code_defaults) - set(example_defaults)}"
    )
    for key in code_defaults:
        assert example_defaults[key] == code_defaults[key], f"defaults.{key} 值漂移"


# -- P2-1：CI 工作流接线 --

def test_ci_workflow_exists_with_required_triggers_and_steps():
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    triggers = workflow[True] if True in workflow else workflow.get("on")  # YAML 1.1 会把 on 解析为 True
    assert {"pull_request", "push", "workflow_dispatch"} <= set(triggers)
    assert triggers["push"]["branches"] == ["main"]

    jobs = workflow["jobs"]
    steps = [step for job in jobs.values() for step in job["steps"]]
    run_all = "\n".join(str(step.get("run", "")) for step in steps)
    assert "ruff check ." in run_all
    assert "pytest -q" in run_all
    assert "check_error_mapping.py --skip-counts" in run_all

    python_versions = " ".join(
        str(job.get("strategy", {}).get("matrix", {}).get("python-version", "")) for job in jobs.values()
    )
    assert python_versions.strip(), "矩阵里必须声明 Python 版本"
    assert "3.13" not in python_versions, "支持范围不含 3.13（litellm 钉版依赖 imghdr）"
    # 现有 release 工作流不被破坏：仍在且仍跑全量测试
    release = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))
    assert any("pytest tests/ -q" in str(step.get("run", "")) for job in release["jobs"].values() for step in job["steps"])
