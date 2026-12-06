"""启动期依赖版本自检（P1-6）。

`requirements.txt` 把 litellm 钉在 1.83.14（防止 monkey-patch 破坏），部署环境若装了
其它版本，行为可能与测试基线不一致。本模块在 lifespan 里对比运行时版本与钉版，
**只记一条 WARNING，绝不抛错、不阻断启动或测试**。

Python 3.13 移除了 `imghdr`，litellm 钉版依赖它，因此支持范围为 3.10–3.12；
版本不匹配时提示里一并说明。
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from app.services.logger import get_logger

PINNED_LITELLM_VERSION = "1.83.14"


def installed_version(package: str) -> str | None:
    """已安装分发包的版本号；未安装/元数据缺失返回 None（无从判定，不告警）。"""
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def check_litellm_version() -> str | None:
    """比对运行时 litellm 版本与钉版；不一致记录 WARNING 并返回该消息。

    一致或无法判定时返回 None。调用方（lifespan）忽略返回值即可。
    """
    log = get_logger("app")
    actual = installed_version("litellm")
    if actual is None or actual == PINNED_LITELLM_VERSION:
        return None
    message = (
        f"[version_check] litellm runtime version {actual} != pinned {PINNED_LITELLM_VERSION} "
        f"(requirements.txt); behavior may diverge from the tested baseline "
        f"(supported Python: 3.10-3.12, litellm pin needs imghdr removed in 3.13)"
    )
    log.warning(message)
    return message
