"""Python 3.10 兼容性回归锁（支持范围 3.10–3.12，单一声明位在 pyproject requires-python）。

覆盖排查清单里可静态固化的项：
1. app/ 不得出现仅 Python 3.11+/3.12+ 可用的标准库符号（datetime.UTC、tomllib、StrEnum、
   typing.Self、asyncio.TaskGroup、Path.walk、add_note 等；ruff 现有规则集不含这类检查）；
   行级正则之外补 AST ImportFrom 检查，覆盖跨行括号写法 `from datetime import (\\n    UTC,\\n)`。
2. 全仓 .py 必须能在 ast feature_version=(3,10) 下解析——except*、PEP 695 类型参数与
   type 别名等较新语法会被拒。
3. re 独占量词 / 原子组（3.11 起支持）只看真正传给 re.* 的模式参数，普通文案不误报。
4. f-string 表达式内复用同引号或含反斜杠（3.12 PEP 701 才允许）：仅在 >=3.12 上用 tokenize
   逐物理 token 判定外层分隔符，避免隐式拼接多段 f-string 造成误报；3.10/3.11 的解释器本身
   已拒绝这些构造，扫描器在 <3.12 上按约定直接返回空。
5. 运行期行为锁：会话过期判定与 Responses 能力新鲜度在 Python 3.10 语义下同样成立。

所有断言只读，不改共享环境。本文件自身定义了被搜索的字面量，故文件级扫描排除自己（其语法均为
3.10 可用写法），合成样本通过显式真值表断言。
"""

import ast
import io
import re
import sys
import tokenize
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()
SAMPLE_LABEL = "<sample>"

# app/ 禁止项：均为 Python 3.11+ / 3.12+ 才存在的标准库成员（行级文本规则）。
BANNED_IN_APP: dict[str, str] = {
    "datetime.UTC": r"(?m)^[ \t]*from datetime import[^\n]*\bUTC\b|\bdatetime\.UTC\b",
    "tomllib": r"\btomllib\b",
    "enum.StrEnum / ReprEnum": r"\b(?:StrEnum|ReprEnum)\b",
    "typing Self/Never/LiteralString/NotRequired/Required/Unpack/assert_never/dataclass_transform": (
        r"from typing import[^\n]*\b(?:Self|Never|LiteralString|NotRequired|Required|Unpack|"
        r"assert_never|dataclass_transform)\b"
        r"|\btyping\.(?:Self|Never|LiteralString|NotRequired|Required|Unpack|assert_never|"
        r"dataclass_transform)\b"
    ),
    "asyncio TaskGroup/timeout/Runner": r"\basyncio\.(?:TaskGroup|timeout|Runner)\b",
    "contextlib.chdir": r"\bcontextlib\.chdir\b",
    "ExceptionGroup / except* / add_note": (
        r"\bBaseExceptionGroup\b|\bExceptionGroup\b|except\s*\*|\.add_note\("
    ),
    "hashlib.file_digest": r"\bhashlib\.file_digest\b",
    "logging.getLevelNamesMapping": r"\bgetLevelNamesMapping\b",
    # Path.walk 是 3.12 新增；ast.walk 同名不同物，按接收者排除。
    "Path.walk": r"(?<!ast)\.walk\(",
}

# re 独占量词 / 原子组（Python 3.11 起支持）：只看传给下列调用的模式参数。
RE_PATTERN_FUNCS = frozenset({
    "compile", "search", "match", "fullmatch", "sub", "subn", "split", "findall", "finditer",
})
REGEX_ATOMIC_QUANTIFIER = re.compile(r"\(\?>|\*\+|\+\+|\?\+|\{\d+(,\d*)?\}\+")

# f-string 真值表：(样本源码, 是否应命中)。仅 >=3.12 可判定正例。
FSTRING_TRUTH_TABLE: list[tuple[str, bool]] = [
    ('y = f"{d["k"]}"', True),                       # 双引号 f-string 内复用同引号（PEP 701）
    ("y = f'{d['k']}'", True),                       # 单引号 f-string 内复用同引号（PEP 701）
    ("y = f\"{s['\\n'].strip()}\"", True),           # 表达式内含反斜杠（PEP 701）
    ("y = f\"{x['a']}\"", False),                    # 跨引号嵌套：3.10 起即合法（全仓 262 处）
    ("y = f'{x[\"a\"]}'", False),                    # 同上，方向相反
    ('y = f"a {x}" \'b\'', False),                   # 隐式拼接多段：不得整段取首字符判分隔符
    ("y = f'{\"a\"}' f\"{'b'}\"", False),            # 隐式拼接多段、混用单双引号
]


def _py_files(*dirs: str) -> list[Path]:
    files: list[Path] = []
    for name in dirs:
        base = ROOT / name
        if base.is_file() and base.suffix == ".py":
            files.append(base)
        else:
            files.extend(sorted(base.rglob("*.py")))
    return [
        f for f in files
        if "__pycache__" not in f.parts and ".git" not in f.parts and f.resolve() != SELF
    ]


def _sources_for(paths: list[Path]) -> list[tuple[str, str]]:
    return [(str(p.relative_to(ROOT)), p.read_text(encoding="utf-8")) for p in paths]


def _line_rule_hits(sources: list[tuple[str, str]], rules: dict[str, str]) -> list[str]:
    hits: list[str] = []
    for label, src in sources:
        for lineno, line in enumerate(src.splitlines(), start=1):
            for rule, pattern in rules.items():
                if re.search(pattern, line):
                    hits.append(f"{rule}: {label}:{lineno}: {line.strip()}")
    return hits


def _datetime_utc_ast_hits(sources: list[tuple[str, str]]) -> list[str]:
    """AST 级补漏：行级正则抓不到跨行括号 import（`from datetime import (\\n    UTC,\\n)`）。"""
    hits: list[str] = []
    for label, src in sources:
        try:
            tree = ast.parse(src, filename=label)
        except SyntaxError as exc:  # pragma: no cover - 语法本身坏掉由门禁 2 负责报
            hits.append(f"datetime.UTC (ast ImportFrom): {label}:{exc.lineno}: 无法解析")
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.module != "datetime":
                continue
            for alias in node.names:
                if alias.name == "UTC":
                    text = src.splitlines()[node.lineno - 1].strip()
                    hits.append(f"datetime.UTC (ast ImportFrom): {label}:{node.lineno}: {text}")
    return hits


def _regex_call_pattern_hits(sources: list[tuple[str, str]]) -> list[str]:
    """只检查真正作为模式传给 re.* 的字符串：直接常量，或同文件内 NAME = "..." 简单赋值后传入。

    普通文案（日志/提示词里的 "C++" 之类）不参与判定，避免未来出现误报。
    """
    hits: list[str] = []
    for label, src in sources:
        try:
            tree = ast.parse(src, filename=label)
        except SyntaxError as exc:  # pragma: no cover
            hits.append(f"re atomic quantifier: {label}:{exc.lineno}: 无法解析")
            continue
        bound: dict[str, tuple[int, str]] = {}
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                bound.setdefault(node.targets[0].id, (node.lineno, node.value.value))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "re"
                and func.attr in RE_PATTERN_FUNCS
            ):
                continue
            pattern_node = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords or [] if kw.arg == "pattern"), None
            )
            resolved: tuple[int, str] | None = None
            if isinstance(pattern_node, ast.Constant) and isinstance(pattern_node.value, str):
                resolved = (pattern_node.lineno, pattern_node.value)
            elif isinstance(pattern_node, ast.Name) and pattern_node.id in bound:
                resolved = bound[pattern_node.id]
            if resolved is not None and REGEX_ATOMIC_QUANTIFIER.search(resolved[1]):
                line = src.splitlines()[resolved[0] - 1].strip()
                hits.append(f"re atomic quantifier: {label}:{resolved[0]}: {line[:70]}")
    return hits


def _fstring_312_only_hits(sources: list[tuple[str, str]]) -> list[str]:
    """PEP 701 才允许的 f-string 写法：表达式内复用外层同引号、或表达式内含反斜杠。

    <3.12 直接返回空：3.10/3.11 的 tokenizer/ast 本身就拒绝这些构造，且 CPython 3.10 下
    `ast.get_source_segment` 对多行或隐式拼接 f-string 的 col_offset 会偏移造成误报。
    >=3.12 用 tokenize 逐物理 token 判定：每段隐式拼接各有自己的 FSTRING_START 分隔符。
    """
    if sys.version_info < (3, 12):
        return []
    hits: list[str] = []
    for label, src in sources:
        # stack 元素为 (该段 f-string 的分隔符, 当前花括号深度)
        stack: list[tuple[str, int]] = []
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(src + "\n").readline))
        except (tokenize.TokenError, SyntaxError) as exc:  # pragma: no cover
            hits.append(f"f-string PEP701: {label}:1: 无法 tokenize（{exc}）")
            continue
        for tok in tokens:
            kind = tokenize.tok_name[tok.type]
            if kind == "FSTRING_START":
                stack.append((tok.string.lstrip("fFrRbB"), 0))
            elif kind == "FSTRING_END":
                if stack:
                    stack.pop()
            elif not stack:
                continue
            delim, depth = stack[-1] if stack else ("", 0)
            if kind == "OP" and tok.string in "{}":
                stack[-1] = (delim, depth + (1 if tok.string == "{" else -1))
            elif depth > 0:
                # 表达式区域内的字面量/文本：判定同引号与反斜杠（FSTRING_MIDDLE 属字面文本区，不参与）
                quote = "'" if tok.string[:1] == "'" else '"'
                same_quote = tok.string[:1] in "'\"" and quote == delim
                if same_quote or "\\" in tok.string:
                    reason = "same-quote nesting" if same_quote else "backslash in expression"
                    hits.append(f"f-string PEP701 ({reason}): {label}:{tok.start[0]}: {tok.line.strip()}")
    return sorted(hits)


def _scan_sources(sources: list[tuple[str, str]], rules: dict[str, str]) -> list[str]:
    """行级正则 + datetime.UTC 的 AST ImportFrom 检查（两套扫描共用）。"""
    return sorted(_line_rule_hits(sources, rules) + _datetime_utc_ast_hits(sources))


def _combined_scan(dirs: list[str], rules: dict[str, str]) -> list[str]:
    sources = _sources_for(_py_files(*dirs))
    return _scan_sources(sources, rules)


# -- 静态门禁 --

def test_app_free_of_python_311_plus_features():
    """app/ 命中任何仅 3.11+/3.12+ 可用的标准库符号都算回归（datetime.UTC 曾命中）。"""
    assert _combined_scan(["app"], BANNED_IN_APP) == []
    # 自检：行级正则只能抢单行写法，跨行括号写法必须依赖 AST ImportFrom 补捕。
    single, multi = "from datetime import UTC, timedelta\n", "from datetime import (\n    UTC,\n)\n"
    line_rules = {"datetime.UTC": BANNED_IN_APP["datetime.UTC"]}
    assert len(_line_rule_hits([("<single>", single)], line_rules)) == 1
    assert len(_line_rule_hits([("<multi>", multi)], line_rules)) == 0      # 行级正则的盲区
    assert len(_datetime_utc_ast_hits([("<single>", single)])) == 1
    assert len(_datetime_utc_ast_hits([("<multi>", multi)])) == 1            # AST 检查补上


def test_tests_and_tools_py310_gaps_stay_guarded():
    """tests/tools 唯一既知项是 tomllib，且必须由 importorskip 保护（3.10 下跳过而非失败）；
    ast.walk 与 Path.walk 同名不同物，排除后不得再有其它命中。"""
    offenders = [h for h in _combined_scan(["tests", "tools"], BANNED_IN_APP) if h.split(":")[0] != "tomllib"]
    assert offenders == []
    tomllib_lines = _line_rule_hits(_sources_for(_py_files("tests", "tools")), {"tomllib": r"\btomllib\b"})
    assert tomllib_lines, "tomllib 引用点变化时同步更新本守卫的预期"
    assert all(("importorskip" in line or ".loads(" in line) for line in tomllib_lines)
    # 共用的 AST 检查在本目录同样有效（跨行括号 import）。
    sample = [("sample", "from datetime import (\n    UTC as _UTC,\n)\n")]
    assert len(_datetime_utc_ast_hits(sample)) == 1
    assert any(h.split(":")[0] == "datetime.UTC (ast ImportFrom)" for h in _scan_sources(sample, BANNED_IN_APP))


def test_all_python_source_parses_under_feature_version_py310():
    """语法层门禁：全仓 .py（含 main.py）必须能被 Python 3.10 语法解析。"""
    bad: list[str] = []
    for path in _py_files("main.py", "app", "tests", "tools"):
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 10))
        except SyntaxError as exc:
            bad.append(f"{path.relative_to(ROOT)}:{exc.lineno}: {exc.msg}")
    assert bad == []


def test_no_atomic_or_possessive_regex_quantifiers():
    """re 独占量词/原子组是 3.11 新增；只看传给 re.* 的模式参数，普通文案不参与判定。"""
    sources = _sources_for(_py_files("main.py", "app", "tests", "tools"))
    assert sorted(_regex_call_pattern_hits(sources)) == []
    # 自检：直接常量、关键字参数、同文件赋值绑定都要能抓到；普通文案与 escape 不得误报。
    sample = "\n".join([
        "import re",
        'BOUND = r"a{2,}+"',                                  # 同文件简单赋值绑定
        "re.search(BOUND, s)",
        're.compile("x++")',                                   # 直接常量位置参数
        're.findall("(?>a)a", s)',                             # 原子组
        're.sub(pattern="d?+", repl="", string=s)',           # pattern= 关键字参数
        'LOG_TEXT = "C++ is a fine language"',                 # 普通文案：不得误报
        're.escape("plain-plus+")',                            # 非模式参数：不参与判定
    ])
    hits = _regex_call_pattern_hits([("<sample>", sample)])
    # 预期命中：绑定行 2（NAME 解析）与调用行 4/5/6；普通文案与 re.escape 不参与判定。
    assert sorted(int(h.split(":")[2]) for h in hits) == [2, 4, 5, 6], hits
    assert not any("C++" in h or "plain-plus+" in h for h in hits)


def test_no_python_312_only_fstring_constructs():
    """f-string 同引号嵌套 / 表达式内反斜杠属 PEP 701（3.12），feature_version 门控抓不到，单独立锁。"""
    assert sorted(_fstring_312_only_hits(_sources_for(_py_files("main.py", "app", "tests", "tools")))) == []
    # 真值表：<3.12 时扫描器按约定返回空，正例只在可判定的解释器上断言。
    for src, expect_hit in FSTRING_TRUTH_TABLE:
        got = bool(_fstring_312_only_hits([(SAMPLE_LABEL, src)]))
        if sys.version_info < (3, 12):
            assert got is False, src
            continue
        assert got is expect_hit, src


# -- 运行期行为锁 --

def test_security_session_expiry_uses_timezone_utc_only():
    """会话过期判定依赖 tz-aware now；模块不得再引入 datetime.UTC（Python 3.10 无此名）。"""
    from app import security

    assert not hasattr(security, "UTC")
    token = security.create_session("py310-compat-user")
    try:
        assert security.get_session_username(token) == "py310-compat-user"
        security._sessions[token]["expires_at"] = datetime.now(timezone.utc) - timedelta(minutes=1)
        assert security.get_session_username(token) is None
    finally:
        security.delete_session(token)


def test_capability_freshness_accepts_offset_and_z_suffix():
    """写入侧格式（+00:00）与 Z 后缀在 Python 3.10 上必须得到相同的新鲜度判定。"""
    from app.services.responses_capability import (
        parse_iso_utc,
        responses_capability_is_fresh,
        responses_tools_capability_is_fresh,
    )

    now = datetime.now(timezone.utc)
    future, past = now + timedelta(days=1), now - timedelta(days=1)
    offset_key, tools_key = "responses_expires_at", "responses_tools_expires_at"
    cases = [
        (future.isoformat(), True),                        # 本仓写入侧统一格式
        (future.strftime("%Y-%m-%dT%H:%M:%SZ"), True),     # 3.11 才原生可解析的 Z 形式
        (past.isoformat(), False),
        (past.strftime("%Y-%m-%dT%H:%M:%SZ"), False),
    ]
    assert parse_iso_utc(cases[1][0]).utcoffset() == timedelta(0)
    for value, expected in cases:
        assert responses_capability_is_fresh({offset_key: value}) is expected
        assert responses_tools_capability_is_fresh({tools_key: value}) is expected

    # 非法/缺失输入维持既有兜底：判为不新鲜，绝不抛错。
    for fresh, key in ((responses_capability_is_fresh, offset_key),
                       (responses_tools_capability_is_fresh, tools_key)):
        assert fresh(None) is False
        assert fresh({}) is False
        assert fresh({key: ""}) is False
        assert fresh({key: "not-a-timestamp"}) is False
        assert fresh({key: None}) is False
