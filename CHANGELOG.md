# Changelog

All notable changes to LLM AIO Gateway will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.15.4] - 2026-12-07

### Fixed
- **`loop_guard` 注入自触发、跨会话思考串流与软纠偏误删修复（批次 1）**：
  - 加固 `reasoning_tool_cache` / `reasoning_tool_global_cache` 与思考注入来源标记，避免 `tool_map` / 回退注入造成规则 3 自触发，同时隔离跨会话思考内容串流风险；
  - 精确限定软纠偏时的重复思考剥离范围，仅剥离命中复读的未签名重复思考块，保留非重复思考及带签名块，并修复 Anthropic SSE 相关流式处理边界。
- **`loop_guard` 性能与协议/观测边界加固（批次 2）**：
  - 大载荷工具参数与结果改为受上界约束的采样哈希，避免超大 JSON/文本反复整段序列化拖慢请求；
  - `settings_schema` 新增跨键约束校验（如软/硬阈值大小关系与窗口上下界），并在 `/admin/settings` API 统一拦截非法跨键组合；
  - 强制 `tool_choice` 指向已被策略约束的非法场景时明确返回 `400`，不再静默异常或误报 500；
  - `loop_guard` 硬熔断终态归入 `rejected` 统计口径（`app/core/outcome.py`），提升指标与日志一致性；
  - 修复 `/responses` 路径二段式观测与详情记录，确保原生/兼容转发与熔断详情完整落盘。

### Added / Changed
- **工程卫生、CI 与连接池复用（批次 3）**：
  - 新增 GitHub Actions CI 工作流（`.github/workflows/ci.yml`），在 Python 3.10 与 3.12 上自动执行 `ruff check .`、`pytest -q` 与 `check_error_mapping.py --skip-counts`；
  - 新增 `pyproject.toml` 声明 Python 支持范围（`>=3.10,<3.13`）与 `ruff` 基础规则（`E9`/`F63`/`F7`/`F82`）；
  - 新增启动期 `litellm` 钉版自检（`app/core/version_check.py`，接入 `main.py` lifespan，不匹配仅记录 WARNING 不阻断启动）；
  - 将 `comfyui`、`imagegen`、`discovery`、`model_registry` 及管理端探测统一接入共享 `http_pool` 复用与生命周期管理；
  - 同步 `config.example.json`、前后端设置文案、`README.md` / `README_en.md` 安全与部署说明。

### Tests
- 扩展 `tests/test_loop_guard.py`、`tests/test_admin_settings_api.py`、`tests/test_http_pool.py`、`tests/test_outcome.py`、`tests/test_protocol_adapter_fixes.py`、`tests/test_proxy_messages.py`、`tests/test_settings_schema.py` 等回归测试，并新增 `tests/test_batch3_hygiene.py`；全量 **1380 passed**（较 0.15.3 +62）。

## [0.15.3] - 2026-12-06

### Added
- **跨轮死循环熔断器（`app/core/loop_guard.py`）**：默认启用（`loop_guard_enabled=True`），无状态扫描最后一个真实 `user` 消息之后、受上界约束的近期助手/工具轮次（自动忽略 `tool_result` 载体与网关纠偏消息），提供三道互补规则：
  - **规则 1（连环相同调用 `consecutive_tool_repeat`）**：连续重复相同 `(tool_name, 规范化 arguments)` 且对应 `tool_result` 哈希未变化（软 4 / 硬 6）；轮询类命令只要输出变化即豁免。
  - **规则 2（交替震荡窗口 `oscillating_tool_loop`）**：最近 8 轮窗口内同一 `(tool_name, arguments, result_hash)` 累计达标（软 4 / 硬 6），拦截 A→B→A→B 交替循环。
  - **规则 3（思考块逐字复读 `repeated_reasoning`）**：最近 5 轮窗口内规范化空白后完全一致且长度 ≥ 32 字符的非空思考内容重复达标（软 3 / 硬 5）；支持客户端回传及按 `tool_call_id` 缓存的思考内容，并排除仅来自 `conv_fallback` 的注入以防自触发。
- **两级非破坏性处置（永不调用 `strip_tools()`）**：
  - **软纠偏**：保留 `tools` 与前缀 KV 缓存，在请求末尾追加简短纠偏提示，并可选剥离命中历史中的未签名重复 `reasoning_content`（严格保留带签名的 Anthropic `thinking` / `redacted_thinking` 块，且不干扰图像桥接的用户意图提取）。
  - **硬熔断**：达到硬阈值时不再请求上游，由网关直接合成合法的正常结束文本响应（`finish_reason="stop"` / Anthropic `stop_reason="end_turn"`），全面覆盖 `/chat/completions`、`/messages` 与 `/responses`（含原生与 compat 路径、流式 SSE 与非流式 JSON）。
- **可观测性与热更新配置**：软纠偏与硬熔断均记录结构化 `WARNING` 日志并写入 `request_logs.details.loop_guard`；`app/config.py`、`config.example.json` 与 `app/core/settings_schema.py` 新增全套可热更新的 `loop_guard_*` 配置项；Web 管理页设置文案与请求详情弹窗同步展示死循环熔断信息。

### Tests
- 新增 `tests/test_loop_guard.py`（21 个单元测试与端到端路由回归用例），覆盖正常长链路/轮询变化豁免、规则 1–3 检测、短思考/窗口边界、软纠偏与签名保护、以及三大协议流式/非流式硬熔断；全量 **1318 passed**（较 0.15.2 +21）。

## [0.15.2] - 2026-12-06

### Fixed
- **流式生命周期、取消清理与连接池引用安全**：`iter_output_idle_timeout` 在 `idle_timeout<=0` 或异常退出时级联关闭上游流；屏蔽流式与非流式终态记账、日志写入免受客户端取消中断；`iter_stream_async` 在清理阶段彻底关闭底层传输连接；`http_pool` 客户端在重载/回收前追踪活跃引用，避免在途流被提前关闭；客户端主动断连准确记录为 `cancelled`。
- **原生 Responses、回退策略与错误分类**：原生 Responses 转发移除 `Accept-Encoding` 避免上游压缩流解析异常；将 HTTP `408` 归入 `timeout` 触发器以支持超时回退；`attempt_timeout` 准确隔离首包等待与流中静默超时；约束携带状态参数（如 `previous_response_id`）时的跨模型回退边界；修复 `TTLDict` 过期/容量清理与部分模型能力解析细节。
- **OpenAI / Anthropic / Responses 协议保真与工具调用修复**：修复 Anthropic/OpenAI SSE 解析边界、多块 thinking/text/tool_use 状态切换、usage 与缓存 token 统计（含 Pydantic v2 `reasoning_content` 字段注入及 `prompt_tokens_details` 字典/对象兼容）；加固畸形工具参数清理、图像数据 URI 扫描与 `tool_leak` 抢救校验；完善 `ingress`/`ir`/`egress` 多模态与函数调用往返保真。
- **图像桥接、并发预算与 SQLite 存储健壮性**：修复图像桥接与批次并发协调、预算扣减及定时清理任务（将 `cleanup_image_results` 接入周期维护循环）；修复 SQLite 连接跨线程追踪与优雅关闭（`close_all_thread_connections`），为 `request_logs` 新增 `(username, id)` 与 `(status, id)` 复合索引，并完善管理端统计时间桶限制与输入校验。
- **运行日志、注册表刷新与后台任务容错**：加固 `model_registry` 并发刷新锁与失败退避、日志轮转与读取分页边界、配置加载与管理端异常细节返回。

### Changed
- **离线前端资产与容器健康检查**：将 Chart.js 静态资源内置到 `app/web/static/vendor/chart.umd.min.js`，消除内网管理页对外部 CDN 的依赖；新增 `GET /health` 端点（返回 `{"status": "ok", "version": ...}`）、`Dockerfile` `HEALTHCHECK`、`uvicorn` `timeout_graceful_shutdown=20` 与 `docker-compose.yml` `stop_grace_period: 30s`。

### Tests
- 新增 `tests/test_audit_fixes_batch1.py` 至 `batch5.py` 共 37 个回归用例并更新既有相关断言；全量 **1297 passed**（较 0.15.1 +37）。

## [0.15.1] - 2026-12-06

### Fixed
- **默认关闭 `tool_only_limit` 断路器（`20 -> 0`），避免长链路 Agent 在连续多轮工具调用时被静默剥离 `tools`。** 此前默认 20 轮纯工具回合会在第 21 轮静默清空请求的 `tools` 与 `tool_choice`，导致上游 KV 前缀缓存整体失效，并使上游因未声明工具而把模型输出的工具调用片段原样以文本退回并 `stop`。现在 `app/config.py`、`app/core/state.py`、`config.example.json` 默认值均改为 `0`（关闭），仍保留配置项供管理员按需设为正整数开启。
- **`prepare_request_policy` 触发 `strip_tools(request)` 时补打结构化 WARNING 日志。** 记录 `log_label`、截断 60 字符的 `conv_key`、当前计数值 `turns`、阈值 `limit`、`target_model` 与 `provider_id`，消除静默剥工具的排障盲区。

### Changed
- **设置页 schema 与文案同步。** 移除 `tool_only_limit <= 0` 的 `danger` 警告规则及对应 `settings.danger.toolOnlyLimitOff` 译文键，更新中英文 `settings.hint.toolOnlyLimit` 说明文案以匹配默认关闭语义。

### Tests
- 更新 `tests/test_settings_schema.py` 与 `tests/test_runtime_config.py`，并在 `tests/test_protocol_ingress.py` 新增默认配置 25 轮不剥工具与正整数阈值剥工具并输出 WARNING 日志的用例；全量 **1260 passed**（较 0.15.0 +2）。

## [0.15.0] - 2026-10-05

深度架构审查修复批次（H-1~6 / M-1~24 / L-1~24 / R-1~7），覆盖缓存隔离、SSRF 防护、并发安全、流式协议正确性、事件循环阻塞边界、安全加固。

### Fixed
- **全局 reasoning 缓存跨用户泄漏 + 合成 tool_call_id 可碰撞（H-1）。** 缓存键加 api_key 哈希前缀；合成 tool_call id 改 uuid4。
- **Responses 内部映射表泄漏进 litellm kwargs → Chat 降级路径必然 500（H-2）。** `chat_kwargs_from_internal` 剔除 `responses_` 前缀内部键。
- **Anthropic 上游 → Chat 流式输出 tool_calls index 空洞（H-3）。** block 全局序号→紧凑 tool index 映射。
- **native Responses 流式路径上游连接释放完全依赖 GC（H-4）。** accounting→idle_timeout→iter_sse_frames→prefixed 全链 try/finally aclose 级联。
- **图像幂等等待者以 ~2460s 超时阻塞 anyio 线程池（H-5）。** 等待者改 `asyncio.wrap_future`，退出线程池。
- **非法/非对象 JSON 请求体 → 四个代理端点全部返回裸 500（H-6）。** 端点入口统一 JSON 解析校验 → 400 + request_id。
- **流式分片上运行 `sanitize_args` 损坏合法内容（M-1/M-2）。** 分片原样透传，仅 tool_call_done 做一次修复；sanitize 改连续反斜杠奇偶判定。
- **Anthropic SSE 出口 content block 交叠/乱序关闭（M-3）。** thinking 开始前先关闭 text 块。
- **SSRF 防护：DNS rebinding TOCTOU + 元数据域名后缀绕过（M-4）。** IPv4-mapped 解包/IPv6 ULA 拦截/主机名后缀匹配/imagegen 下载 IP 钉住（Host/SNI/Connection:close）/导入路径异步 DNS 校验；NXDOMAIN 拒绝做成 `url_guard_require_resolvable` 开关（默认关，兼容离线/分裂 DNS）。
- **完整 API Key 明文泄漏进日志（M-5）。** conv_key 用 sha256(api_key) 派生；日志侧统一掩码。
- **登录限流身份基于裸客户端 IP：反代后全局共享（M-6）。** `login_throttle_trusted_hops` + XFF 可信跳数解析。
- **改密/禁用管理员后旧会话不失效（M-7）。** 改密/禁用时 `revoke_sessions_for_username`。
- **fallback 候选去重失效：同一物理目标被重复尝试（M-8）。** `target_identity` 归一化去重（provider 解析+复合名拆解）。
- **chat 流式图像桥接：拦截 message_done 后上游流未显式关闭（M-9）。** `_live_bridge_events` return 前显式 aclose source_events。
- **事件循环上的同步阻塞不一致（M-10）。** 非流式终态记账、统计写库、失败日志全数挪线程；预处理两段查库挪线程。
- **`ConfigManager.patch` 无锁读改写 + 固定临时文件名（M-11）。** 加 `threading.RLock` + `tempfile.mkstemp`。
- **设置校验对 `"nan"` / `"inf"` 失守（M-12）。** int/OverflowError 也捕获。
- **生图预算：TOCTOU 双花 + 失败不退还（M-15）。** `TTLDict.reserve` 原子检查+扣减；失败批次退还预算。
- **placeholder 冲刷按单事件判定 → 客户端文本丢字符（M-16）。** 冲刷判定用累积文本，不再逐事件。
- **first-output 超时被"尚未发给客户端"的事件提前解除（M-17）。** 占位符事件不再解除 attempt_timeout。
- **tool-only 断路器：部分路径只检查不计数；`limit=0` 语义反转（M-18）。** responses 非流式补 increment/reset；limit>0 守卫。
- **`message_to_events` 缺 `tool_call_done` → 流式记账丢多工具场景（M-19）。** 逐工具发 tool_call_done。
- **错误分类文本启发式误判（M-20）。** 429 用非数字边界正则；内部 bug 异常类型归 unknown，RuntimeError 保持 connection_error 可用性语义。
- **Responses 专有 tool_choice 投影到 Chat 时本地 SDK 拒绝 → 误报 500（M-21）。** `_chat_tool_choice` 不可投影 dict 丢弃+WARNING。
- **`_is_grok_image_backend` 违反兼容补丁边界规则（M-22）。** `image_param_profile` 配置字段+内置规则表替代 grok if 分支。
- **会话指纹过弱，推理缓存跨会话串流（M-23）。** 指纹改为前 3 条用户消息全文 sha256 摘要（不再 200/2000 截断）；response_chain 命中增加 principal 段校验，跨调用方不再直接返回存储键。
- **`ImageInvocationCache` 孤儿条目永不逐出（M-24）。** claim 带 in-flight 时效，僵尸条目 set_exception。
- **DNS 钉 IP 机制接入所有网关自有 HTTP 上游路径（R-1）。** Anthropic、Responses、imagegen、ComfyUI、discovery、model registry、preprocessing 和管理端探测等路径；保留 `Host`/SNI 语义。
- **imagegen 的 `allow_private_hosts=True` 绕过绝对禁止地址检查（R-2）。** metadata、link-local、multicast、reserved、未指定及 IPv4-mapped 地址仍恒封，并继续钉 IP。
- **生图预算 continuation 按张扣预算 + 退款只退本轮扣减量 + 过期窗口退款丢弃（R-3）。**
- **health check 加 `Semaphore(8)` 上限（R-4）。**
- **discovery 改流式读取，逐 chunk 累计超上限即中断（R-5）。**
- **lifespan 启动段 `set_shutting_down(False)`（R-6）。**
- **PBKDF2 升 600k 轮并改自描述格式 `scheme$iterations$salt$digest`（L-10）。** 旧哈希可校验、登录成功时透明升级。

### Added
- `url_guard_require_resolvable` 设置项（NXDOMAIN 拒绝开关，默认关，兼容离线/分裂 DNS）。
- `login_throttle_trusted_hops` 设置项（XFF 可信跳数，默认 0）。
- `image_param_profile` 配置字段（替代 grok if 分支）。

### Tests
- 新增 `tests/conftest.py`、`tests/test_anthropic_sse_parser.py`、`tests/test_log_reader_pagination.py`、`tests/test_r_series_fixes.py`；全量 **1258 passed**（较 0.14.5 +42）。

### Fixed
- **畸形 `tools` 不再把请求打成裸 500（F1）。** 客户端传 `tools: 123 / 1.5 / true / null / "notalist" / {"a":1}` 时，网关返回 HTTP 500 且 body 是纯文本 `Internal Server Error`（不是网关标准 JSON 错误形状），而同样的输入直连上游是 400。崩点有 4 处，其中 **3 处在日志/诊断表达式里**：`body.get("tools", [])` 的默认值只在**键缺失**时生效，客户端显式传 `null` 时拿到的是 `None`，于是 `len(None)`、`None[:10]`、`123[:10]` 直接抛异常——一行 debug 日志就有能力让整个请求失败。现在两层都收口：入口（`protocols.ingress._validate_client_tool_fields`，四个 `*_to_internal()` 共用）对非 list 的 `tools` 直接 400 `invalid_request_error`，文案对齐上游；日志侧新增 `_tools_count()` / `_tools_preview()` 助手（`isinstance` 判定后才取 `len`/切片），`core.types.tools_from_chat()` 也改为非 list 直接返回空表（`for tool in tools or []` 对 `123` 不生效）。`tools: [1, 2]`（list 内含非 dict 项）保持既有的逐项跳过宽容行为，未收紧。
- **畸形 `tool_choice` 不再被误报成「上游故障」（F2）。** `tool_choice: 123 / [] / 0` 曾被 `adapters/openai._chat_tool_choice()` 原样透传给下游客户端库，库侧校验异常被归类为 upstream failure → 500「Upstream request failed. Please retry later or contact the administrator.」，但**请求根本没有发出去**（同样的值直连上游是 200）。把客户端输入错误报成上游故障会误导排查方向（去查上游而不是查请求体），并可能让 fallback 层做无意义的同目标重试。现在入口按白名单校验（`None` / `"auto"|"none"|"required"` / 带合法 `type` 的 dict，`function`/`tool` 还需能解析出工具名）→ 400，判定规则收敛在 `core.types.is_valid_tool_choice()` 供入口与适配器同源使用；适配器对「不可能是任何协议合法形状」的值（非 None/str/dict）抛 `ValueError` 作为最后一道防线。
  Responses 入口用 `strict_dict_types=False`：它的 `tool_choice` 值空间比 Chat 大得多（`file_search` / `web_search` / `mcp` / `image_generation` 等），且原生路径会把整个 body 回放给上游、由上游校验，网关不在这里猜；dict 仍透传，交给上游用正确的 4xx 拒绝。
- **同一 bug 类的遗漏：`messages` / `instructions` 显式 null 也会裸 500。** F1 只 fuzz 了 `tools`，但「`body.get(key, default)` 的默认值只在键缺失时生效」这个陷阱对其它字段同样成立。实测：`messages: null` / `messages: 123` 在 `protocols.ingress` 的 debug 日志行（`len(body.get("messages", []))`）与 `ir.openai_messages_to_ir` / `anthropic_messages_to_ir` 的 `for msg in messages or []`（`123 or []` 为真值，迭代抛 TypeError）两处都会炸；`instructions: null` 在 `router/proxy.py` 的 `len(body.get("instructions", ""))` 炸。现按同一原则收口：两个真正消费 `messages` 的入口（chat_completions / messages）对非 list 返回 400（`/completions` 用 `prompt`、`/responses` 用 `input`，不因无关的同名残留字段拒请求），IR 层两个解析器改为非 list 直接返回空表，日志侧新增 `_count_if_list()` 并把 `instructions_len` 改成 `isinstance` 判定后取长度。

### Docs
- 四个文档（`README.md` / `README_en.md` / `AGENTS.md` / `CLAUDE.md`）的全量测试计数从 `1152 passed` 同步到 `1216 passed`。0.14.4 发版时漏改，导致 `tools/scripts/check_error_mapping.py` 的检查 4（文档计数 vs 实际收集数）持续 FAIL——该检查是发布流水线的一部分，计数不同步会卡住发版。

### Tests
- 新增 `tests/test_malformed_tools_and_choice.py`（50 例）：畸形 `tools` / `messages` 在各入口都返回 400 且是网关标准 JSON 错误形状（不含堆栈、不含「Upstream request failed」）、`_tools_count`/`_tools_preview` 与 IR 解析器对同一组畸形值不抛异常、畸形 `tool_choice` 返回 400、合法 `tool_choice` 形状（含 `{"type":"function","function":{"name":...}}`、`{"type":"any"}` → `required` 投影）不被新校验误伤、`tools: [1,2]` 宽容行为保留、`instructions: null` 与合法请求同形（差分断言；已用临时回退验证修复前为纯文本 500、修复后绿）。全量 **1216 passed**，`check_error_mapping.py` 四项全 PASS。

## [0.14.4] - 2026-10-04

### Fixed
- **`<think>` 标签被拆到多个 chunk 时不再漏入正文。** 逐 token 流式的上游第一帧几乎必然是 `<` 或 `<t`，原缓冲逻辑要求缓冲区完整包含 `<think>` 才开始剥离，导致开标签之前的内容泄漏进正文。现在缓冲区能判断「当前内容是否仍可能是开标签前缀」，并在确认开标签后正确剥离；缓冲区上限 64 KiB，超限时按 reasoning 发出而非无界增长。
- **Anthropic `tool_use.input` 必须是对象。** OpenAI 工具调用参数顶层为 array/string/number 时（合法 JSON），直接赋给 `input` 会被 Anthropic 上游拒绝。现在将非对象参数包成 `{"value": args}`，保留语义不丢弃。
- **legacy `/completions` 流式不再静默丢弃工具调用。** 该端点响应格式无 tool-call 字段，原代码直接丢弃且不记录。现在丢弃时记 WARNING 日志（含丢弃数量），`finish_reason` 改为 `tool_calls`（有工具调用被丢弃时），便于排查客户端为何收不到工具调用。
- **`/completions` 流式工具调用帧格式修正。** 原代码每个 `arguments_delta` chunk 都发出完整的 `tool_calls` delta（含 `id`/`name`），不符合流式协议（header 帧只在第一个 chunk 发 `id`/`name`，后续 chunk 只发 `arguments`）。现在用 `tool_headers` 集合跟踪已发过 header 的 index，后续 chunk 只发 `arguments`。
- **`reasoning_part` 不再对非字符串内容调 `str()`。** 改用 `_reasoning_text()` 处理，避免 dict/list 等非字符串 reasoning 内容被序列化成 Python repr 字符串发给上游。

### Added
- **`max_output_tokens` 作为 `max_tokens` 的别名**（Responses API 用这个名字）；`stop_sequences`、`top_p`、`top_k` 从请求体透传到 extra 参数。
- **设置页 reset/reload 失败时显示警告 toast。** 后端 `PUT /admin/settings` 响应新增 `failedHooks` 字段（记录哪些运行时推送钩子执行失败），前端在 `failedHooks` 非空时改为 warning toast 并列出失败的钩子名。

### Tests
- 新增 `tests/test_confirmed_bug_fixes.py`、`tests/test_egress_tool_call_frames.py`、`tests/test_updated_gateway_findings.py`；全量 **1166 passed**（较 0.14.3 +14）。

## [0.14.3] - 2026-10-03

### Added
- **流式新增块间空闲超时 `stream_idle_timeout_seconds`（默认 0 = 关闭，设置页“上游”可改，写入即生效）。** 背景：`provider.request_timeout` 透传给 httpx 后是**分段读超时**，不是总时长上限（实测：每秒一个 chunk 的 25s 流在 `timeout=5` 下完整跑完；发三块后静默则在 5s 报错）。因此它对“冷 prefill 静默”和“解码期间的块间静默”是同一个旋钮：本地长上下文引擎需要 300 秒容忍 prefill，同一个值用在解码阶段就意味着真死流也要 5 分钟才发现（2026-10-03 事故里上游被楔死后，网关每条请求都要静默 120s 才换目标）。新旋钮只在**已向客户端产出首个可见输出之后**计时，任何上游产出（包括不可见的 usage/metadata 帧）都重新计时，因此不会砍 prefill、也不与首字超时争权；超时后按上游超时处理（504），且因为已经产出，**绝不重试也不换目标**（否则客户端会看到重复内容）。
  实现位置 `core.streaming.iter_output_idle_timeout`，同时接入两条流式入口：`_stream_events_with_fallbacks`（IR 事件流，覆盖 chat/completions/messages/responses 兼容路径）与 `_native_responses_stream_with_accounting`（native Responses 原始 SSE 直通）。报错时输出可 grep 的 `[stream.idle_timeout]` 日志（model / provider / idle_s），补上“网关何时放弃这条流”的取证缺口。

### Fixed
- **中途放弃上游流时必须释放上游 HTTP 连接（单槽推理引擎被一次超时楔死的根因）。** 2026-10-03 生产事故：上游为 `total_slots: 1` 的本地推理引擎，一次会话压缩请求在流式中途被 `provider.request_timeout=120` 砍掉（litellm `MidStreamFallbackError`）后，上游侧那条连接长期停在 `ESTAB` 且 `Send-Q=95568` 不清零，同时另有 3 条 `CLOSE-WAIT`（说明别的适配层会正常发 FIN）。引擎已生成完毕，但 server 握着全局执行锁卡在 `send()` 上永不返回，后续请求全部堵在锁上，只能人工重启。
  根因不在“超时设多少”，而在关闭只做到了 Python 生成器层：`adapters/streaming.py` 退出时调 `getattr(stream_gen, "close", None)`，而 litellm 1.83 的流式包装器 `CustomStreamWrapper` **只有异步 `aclose()`、没有同步 `close()`**（实测 `has close: False`），于是上游 httpx 响应的释放完全依赖 CPython 引用计数；而引用又被异常 `__traceback__` 拽着（traceback → 上游迭代器帧 → httpx 响应 → 连接），只要本请求还活着就不释放——同一请求内三次 120s 尝试把这段时间叠加成 ~4 分钟，足够把单槽上游楔死。现于**工作线程自己的栈里**（此刻它确定不在 socket 读上，跨线程关 httpx 同步响应不安全）额外关闭包装器内层的 `completion_stream`（`openai.Stream.close()` / `httpx.Response.close()` 均为幂等同步关闭），任何提前 return / 异常 / 客户端断开路径都不再留下“半开且不再读”的上游流。
  缺陷范围仅限 `provider_type == "openai"` 的 liteLLM 同步流路径：Anthropic / native Responses 适配层本来就在 `async with client.stream(...)` 里，已被现有 `aclose_async_iterator` 链正确关闭。

### Tests
- 新增 6 个不依赖 GC 的关闭闸门（`tests/test_streaming.py`）：按 litellm 包装器形状（可迭代、只有 `aclose`、内层流挂 `completion_stream`）分别断言客户端提前断开、中途异常放弃、正常跑完、关闭失败只留 WARNING 不阻断流、以及“既无 `close` 也无 `completion_stream` 时不得产生告警”（保留既有契约）；并断言工作线程不会误用异步 `aclose`。已验证前 4 条在修复前全红、修复后全绿。
- 新增 9 个块间空闲超时用例：`core.streaming.iter_output_idle_timeout` 的 5 条语义闸门（关闭时零开销透传、首个可见输出之后才计时、**首字之前的静默绝不砍**、不可见的 usage/metadata 帧同样重新计时、被砍时级联关闭上游流），以及端到端 4 条（IR 流被砍后**只有一次尝试**且已输出内容不重复、默认 0 时 1 秒静默不受影响、新键已进设置页 schema 且范围受限、native Responses 原始 SSE 直通路径同样被砍）。全量 **1152 passed**。

## [0.14.2] - 2026-10-01

### Fixed
- **修复 v0.14.1 的启动致命回归（旧库无法启动，生产部署失败并崩溃重启循环）。** 0.14.1 为了按 `request_id` 检索，把 `CREATE INDEX IF NOT EXISTS idx_reqlog_request_id ON request_logs(request_id)` 写进了 `_SCHEMA`。而 `init_db()` 的顺序是先 `executescript(_SCHEMA)`、后 `migrate()`：对已存在的库，`CREATE TABLE IF NOT EXISTS` 是空操作（旧表没有 `request_id` 列），紧接的 `CREATE INDEX` 在 `executescript` 里抛 `sqlite3.OperationalError: no such column: request_id`，lifespan 直接退出。全新库（包括所有测试用的临时库）不会触发，所以 1133 个用例全绿仍漏掉了这条真实启动路径。现索引只在 `request_logs_db.migrate()` 里 `ALTER TABLE` 补列之后创建，`_SCHEMA` 不再引用迁移列。
- 数据无损：失败发生在 `executescript` 中途，之前语句全为 `IF NOT EXISTS` 空操作，`migrate()` 未执行，本地与生产 `data.db` 均为 `PRAGMA integrity_check ok`，未残留半截列。

### Tests
- 新增启动路径回归闸门 `tests/test_database_migration.py` + `tests/fixtures/schema_v0.14.0.sql`（发布版本 schema 快照）：用旧库跑真实 `init_db()`，断言不报错、表齐全、哨兵旧行保留、重复重启幂等、升级后无需人工迁移即可写入并按 `request_id` 检索。已验证这些用例在 0.14.1 代码下全部失败、修复后全部通过（参数化自 schema 快照，以后任何列/索引顺序错误都会在这里先炸，而不是在生产第一次启动时炸）。
  另附 `test_schema_snapshots_exist` 自检：快照缺失 / 为空 / 已含新列时**直接红**。否则 `parametrize` 会生成 0 个用例，套件静默全绿而闸门已经消失——`release.yml` 的 `test → build → release → container` 全靠 `pytest tests/ -q` 卡住，这条闸门是全世界拉 GHCR 镜像的用户唯一的保护点，它失效必须响。全量 **1137 passed**。


### Docs
- `AGENTS.md` / `CLAUDE.md` 新增 Schema 顺序铁律：`_SCHEMA` 不得引用仅由 `migrate()` 新增的列；新增列的索引只在 `migrate()` 里建；schema 变更由 `tests/test_database_migration.py` 用发布版本 schema 快照兜住，新增列/索引后要把当时 `_SCHEMA` 另存为新的 `tests/fixtures/schema_v<版本>.sql`。

### Upgrade
- **不要直接部署 v0.14.1**（已发布的镜像对任何已有数据库都会启动失败）。从 0.14.0 及更早版本升级时，新镜像首次启动会自动 `ALTER TABLE` 补列，无需手工迁移；若已误部 0.14.1，先回滚到 0.14.0，再部 0.14.2。

## [0.14.1] - 2026-10-01

### Fixed
- **无名 tool_call 不再会永久砸死会话**：上游流式退化输出（只发 `id` + `arguments`、不发 `function.name`）会被客户端原样存进历史，下一轮重放到严格 OpenAI 兼容上游（实测 MiMo token-plan 端点）直接 `400 Param Incorrect | messages[i].tool_calls[j] is missing a function name`，整个会话永久不可用且无法靠重试恢复。现在 `core/policy.sanitize_tool_history()` 会把 `function.name` 为空的 tool_call 连同其 `tool_result`（走现有 orphan 清理）一起从出向 payload 中剔除；仅依赖协议字段（name 缺失），不含任何厂商/模型分支。两个输出适配器（`adapters/openai_streaming.py`、`adapters/output.py`）不悄悄改写上游输出，但会记 `unnamed_tool_call` ERROR，便于溯源。
- **客户端 `request_id` 现在落库可查**：`request_logs` 表此前没有 `request_id` 列，用户报错里的 12 位 id 在 admin 面板无从检索，只能登服务器 `grep logs/<date>/error.log`。新增列（带 `idx_reqlog_request_id` 索引，`migrate()` 对旧库 `ALTER TABLE` 补列并保留旧行）、写入路径（非流式与流式记录器均固定本次 id）、`GET /admin/request-logs?request_id=` 前缀匹配筛选，以及请求日志页的 Request ID 列/筛选框（点 id 直接筛到该请求）。

### Tests
- 10 个新用例：无名 tool_call 的历史清洗（并行调用/唯一调用/合法调用不误删）、端到端“污染历史重放前被洗掉”、流式 `unnamed_tool_call` ERROR、`request_id` 写入/筛选/更新不丢失/旧库迁移。全量 **1133 passed**（较 0.14.0 +10）。

## [0.14.0] - 2026-10-01

### Added
- **管理面板「设置」页**（`/admin/settings`）：三个标签——「运行参数」（按分组编辑 `config.json` 的 `defaults`，每行显示键名、当前值、内置默认值、来源标注、单位换算与范围提示；改动暂存于界面，点「保存」才落盘；已写入的键可单独「重置为默认」）、「备份与迁移」（原「配置导入/导出」，v2 起含运行参数，只含文件里显式写了的键）、「诊断」（只读：版本、配置文件路径与可写性、mtime、顶层配置（带「需重启」标记）、已注册的运行时推送钩子）。
- **`app/core/settings_schema.py`**：schema 驱动的设置元数据（分组、单位、上下界、值相关风险规则、i18n 提示），自动生成设置页内容，无需第二份硬编码列表。
- **`app/core/runtime_config.py`**：运行时推送钩子，配置写入后无需重启即可将新值推送到各子系统（TTL 缓存上限、内存日志 deque maxlen、litellm 超时）。
- **`ConfigManager.patch()`**：部分写入——从磁盘重读原文件、只动指定键、原子写回，保留管理员手改的其他内容；`_fill_defaults()` 使用 `setdefault`，不会把内置默认值固化进文件。
- **`resolve_request_capabilities()`**：请求路径能力解析统一入口（内置家族表 < 在线注册表 < 已存储），与 `/v1/models` 同一来源顺序；供 `apply_output_budget_policy()` 调用，不在端点/适配器里重复拼解析链。
- **`reasoning_max_tokens`（默认 32768）**：客户端未指定输出上限且路由目标声明 `supports_reasoning` 时注入（上游把思考内容与最终答案计入同一 completion 预算，沿用面向普通对话的 `max_tokens` 容易被思考吃光）；只上调，绝不压低客户端显式传入的上限；命中注入时请求日志 details 带 `output_budget` 字段。
- **`image_generation_budget_*` 与 `session_ttl_hours`** 在 `config.example.json` 中明确声明（此前代码已在读这三个键，但默认值里未声明，导致它们在配置文件里「隐形」）。
- **`settings` 日志频道**：每次设置写入记录审计（管理员、来源、旧值、新值），可在「系统日志」页按频道查看。
- 5 个新测试文件：`test_admin_settings_api.py`、`test_config_patch.py`、`test_output_budget.py`、`test_runtime_config.py`、`test_settings_schema.py`。

### Changed
- **`max_request_body_bytes` 默认值：33554432（32 MiB）→ 134217728（128 MiB）**。多轮带图对话会把历史图片以 base64 原样重发，体积天然偏大；32 MiB 上限在正常使用下会误拒合法请求。新默认值仍保持有界（schema 上限 512 MiB），设为 0/负数会禁用限制（设置页标红并要求勾选确认）。
- **`docker-entrypoint.sh`**：删除硬编码的 `defaults` JSON 块（它是第三处真源，已和 `config.py` 的 `default_config()` 漂移）；`defaults` 现由 `config.py` 在加载时通过 `setdefault` 补齐，容器内配置文件只写引导项（`host`/`port`/`database`/`logging`）。
- **`app/core/state.py`**：`TOOL_ONLY_LIMIT` 常量（import 时固化）改为 `tool_only_limit()` 函数（每次现读），使设置页修改后无需重启即可生效；各 TTL 缓存通过 `_CACHE_LIMITS` 登记表统一注册到 `runtime_config` 钩子，新增带 TTL/容量配置的缓存时在此登记，不另写推送逻辑。
- 管理导航：新增「设置」标签；原「配置导入/导出」归入「备份与迁移」子标签。

### Tests
- 5 个新测试文件覆盖设置 API、`ConfigManager.patch()` 语义、输出预算注入逻辑、运行时推送钩子、schema 生成；全量 **1123 passed**（较 0.13.1 +85）。

## [0.13.1] - 2026-09-22

### Changed
- **GPT-5 的 temperature 锁从模型名判断迁入能力层**：删除 `services/lite_llm.py` 里的 `_local_litellm_model_name()` / `_gpt5_temperature_supported()` / `_normalize_gpt5_temperature()`（`startswith("gpt-5")` / `startswith("gpt-5.1")` 硬编码），改为 `core/model_capabilities.py` 的两个能力键：`fixed_temperature`（无条件锁）与 `fixed_temperature_with_reasoning`（仅当请求带 `reasoning_effort` 时锁）。新函数 `model_temperature_locks()` 按“内置家族表 < 在线注册表 < 已存储（上游透传 + 管理员覆盖）”解析，`apply_temperature_lock()` 为纯函数且条件里不再出现任何模型名。行为与旧实现完全等价（旧版 4 个判定分支均有用例）；管理员现在可直接改锁值，无需改代码发版。该锁不对外广告（`capabilities_for_client_entry` 不投影），`/v1/models` 输出不变。
- `normalize_capabilities()` 新增浮点能力键校验（定义域 0.0–2.0，拒绝 bool / 越界 / 无法解析，保持"未知 = 不锁"），并新增 `_FLOAT_KEYS` 与 `_FLOAT_LIMITS` 的表一致性用例。
- `database.py` 新增 `get_model_stored_capabilities(provider_id, model)`，供请求路径按 provider/model 读取已持久化的能力（无行时返回空 dict，呯调用方回退到内置启发式）。

### Removed
- **删除 `services/lite_llm.py` 里的 liteLLM 视觉能力注入死代码**：`_model_name_suggests_vision()`（19 个模型名 marker）与 `build_completion_args()` 中向 `litellm.model_cost` 写 `{"supports_vision": True}` 占位条目的分支。证据：liteLLM 1.83.14 仅在 anthropic / gemini 的 `prompt_factory` 分支读 `supports_vision()`，`openai/` 前缀直接透传 `messages` 不做本地视觉校验；实测注册与否行为一致；全量测试对该块零依赖；网关自身不读 `model_cost`。保留它反而会往 `model_cost` 里塞入缺字段条目（`max_output_tokens: None`）。

### Fixed
- **网关不再把残缺或非位图的 data URI 提升为 `image_url` 附件**。此前 agent 工具输出被长度上限从中间切断后，一短 `%4==1` 的 base64 会被当作图片发给上游，换来 `400 invalid base64 format` —— 非法请求是网关自己组装出来的。`extract_image_data_uris()` 现在要求 base64 长度合法、可解码，且容器魔数与结束标记齐全（PNG `IEND`、JPEG `FFD9`、GIF `0x3B`、WebP `RIFF/VP8`）；无法证明是完整位图的格式（SVG 等）一律不动，不引入任何 provider/model 名称判断。
- `normalize_image_content()` 只改写 `role == "user"` 的消息。assistant / tool 文本里的 data URI 通常是工具日志或被截断的返回值，不再被当“要给模型看的图片”。
- 只删除“确实已被提取为附件”的那段 URI。未通过校验的载荷不再被从上下文里抹掉（此前会同时丢失文本、又送出一张坏图）。
- **上游 4xx 响应体现在会落到日志**。`error_detail_for_log()` 改为遍历 `__cause__` / `__context__` 异常链取 `response.text` 或 `body`；`iter_stream_async`、`[%s_stream]`、各端点 `FAILED:` 与 vision 预处理异常路径统一改用该 helper。此前上游返回的具体字段错误（如 `param: "invalid base64 format"`）被 liteLLM 包装后完全丢失，无法从日志定位。payload 单独限长（`max_chars // 2`），避免上游回整页 HTML 时挤掉报错文本本身；bytes 形式的 body 按 UTF-8 解码而不是输出 `b'...'` repr。
- **无结束标记的格式改用容器自洽长度**：WebP 校验 `RIFF` size 字段、BMP 校验 `BITMAPFILEHEADER.bfSize`，截断载荷不再被当作合法图片；TIFF 既无结束标记也无总长度字段（无法证明完整）→ 移出可提升集合，按"默认拒绝"处理。
- 修正 `_is_webp()` 的 chunk FourCC 位置（`WEBP` 在 8:12、`VP8 ` 在 12:16）：写错时真实 WebP 图片会被误拒。
- 删除已提升的 URI 改为**按位置**从后往前切除（不再用 `str.replace`）：base64 字符类包含 `=`，一个已验证的短 URI 可能恰好是另一个未验证长载荷的前缀，子串替换会把长载荷挖成碎片。
- 同一条消息里重复出现的同一份载荷只提升一次（与预处理层"同轮重复图片去重"口径一致）。

### Tests
- 新增 `tests/test_image_payload_validation.py`（完整性校验、角色边界、混合载荷、异常链取证、WebP/BMP 截断、前缀污染、去重）与 `tests/image_fixtures.py`（真实可解码的 PNG / JPEG / BMP / WebP 载荷与截断工具）；`test_lite_llm.py` 与 `test_proxy_image_fixes.py` 中“重复 base64 凑长度”的伪图片常量替换为真实位图。全量 **1038 passed**。

### Security
- `.gitignore` 新增服务器凭据类本地文件的条目（`tools/scripts/_remote_exec.py`、`.prod-server.local.md` 等）。此前它们仅靠 `.git/info/exclude` 忽略（不随仓库传播），且 SVN 侧完全未忽略，存在将明文服务器密码误 `svn add` 入库的风险。

### Docs
- `AGENTS.md` / `CLAUDE.md` 新增 **Compatibility Patch Boundary** 准则：为任何厂商/模型/客户端/工具名分支设下四道准入门（归属、无身份、普遍性、优先用现有机制），并明确禁止“上游 4xx 后改写请求使其成功”与“用 fallback 吸收参数错误”。
- 新增 `docs/compat-patch-audit.md`：存量兼容层逐项审计（归属判定 + 证据 + 待收敛项，如 GPT-5 temperature 应迁入能力层）。

## [0.13.0] - 2026-09-21

### Added
- **Per-conversation image-generation budget**: image generation cost is now controlled post-hoc by a per-conversation budget (`state.charge_image_generation_budget`, default 20 images/hour), replacing the removed pre-flight NLP intent gating.
- **Responses protocol modules extracted**: `app/protocols/responses_features.py` (client wire-format feature analysis, computed at the protocol boundary and written into `InternalRequest.metadata`) and `app/services/responses_capability.py` (native-Responses upstream capability state: probing, TTL freshness, negative caching, degradation) — both lifted out of `router/proxy.py` so endpoint code stays thin.

### Changed
- **Image bridge is now purely model-driven**: the gateway always injects the bridge tool for image-capable models (same `should_inject_image_bridge` gate for chat and responses; future /messages reuses it) and never gates on NLP intent. All correction / forced `tool_choice` / empty-response 502 logic is removed; if the model does not call the tool the response passes through untouched.
- **Bridge tool renamed** `llm_aio_image_generation` → `image_generation` (the hosted-tool name models already know from training corpora).
- **Chat streaming with the bridge is now true streaming**: text is forwarded token-by-token; if the model calls the bridge tool, the gateway executes image generation at end-of-stream and appends the result as a continuation of the same SSE stream (with a short "generating" notice). Non-bridge requests are unaffected. Chat image results are rendered as download URLs only (no inline base64) to avoid bloating conversation history.
- Request-log hygiene: the bridge's interim "running" log row is overwritten by the final log (shared `log_id`); mixed tool rounds keep `finish_reason=tool_calls` consistency.
- Admin UI: image-bridge related settings surfaced.

### 更新内容（中文）
- **每会话生图预算**：生图成本现由每会话预算后置控制（`state.charge_image_generation_budget`，默认 20 张/小时），取代移除的预检 NLP 意图门控。
- **Responses 协议模块抽离**：`app/protocols/responses_features.py`（客户端 wire 格式特征分析，在协议边界计算并写入 `InternalRequest.metadata`）与 `app/services/responses_capability.py`（native Responses 上游能力状态：探测、TTL 新鲜度、负向缓存、降级判断）——均从 `router/proxy.py` 迁出，端点代码保持精简。
- **生图桥接改为纯模型驱动**：对具备生图能力的模型恒定注入桥接工具（chat/responses 同一入口 `should_inject_image_bridge`，未来 /messages 直接复用），不再做任何 NLP 意图检测；删除全部 correction / 强制 tool_choice / 空响应 502 逻辑，模型不调用工具就原样 passthrough。
- **桥接工具改名** `llm_aio_image_generation` → `image_generation`（与宿主工具同名，模型训练语料中已知，提高调用命中率）。
- **Chat 流式桥接现为真流式**：文本逐 token 转发；模型调用桥接工具时，网关在流结束时执行生图并把结果作为同一 SSE 流的续轮追加（带简短"生成中"提示）。非桥接请求不受影响。Chat 图像结果仅渲染为下载 URL（不内联 base64），避免膨胀对话历史。
- 请求日志卫生：桥接临时"running"日志行被最终日志覆盖（共享 `log_id`）；混合工具轮保持 `finish_reason=tool_calls` 一致性。
- 管理 UI：暴露图像桥接相关设置。

### Tests
- `test_chat_image_bridge.py`（+211）+ `test_responses_native.py`（+63）+ `test_image_intent.py`（+62）+ `test_image_generation.py`（精简）；全量 **995 passed**。

## [0.12.3] - 2026-09-21

### Added
- **Image-generation bridge now shared across protocol endpoints**: the model-driven image-generation orchestration loop was lifted out of the `/responses` endpoint into a protocol-agnostic module (`app/core/image_orchestration.py`) operating on the internal representation, with all endpoint/client-specific behavior injected as callables. `/chat/completions` now supports the same image-generation bridge in non-streaming form, so image generation works uniformly across protocols.
- `app/core/image_intent.py` now exposes a pure-string `is_image_generation_intent_text()` helper, decoupling intent detection from the request object.
- **Note**: the Anthropic `/messages` endpoint does not yet support the image-generation bridge (not wired in this release).

### Changed
- `tools/live_eval/live_eval.py` image probes updated to cover the new cross-protocol bridge.

### 更新内容（中文）
- **图像生成桥接跨协议共享**：把「模型驱动生图」编排循环从 `/responses` 端点抽到协议无关模块（`app/core/image_orchestration.py`），基于内部表示（IR）运作，端点/客户端特定行为以可调用注入。`/chat/completions` 现以非流式形式支持同一图像生成桥接，图像生成在各协议端点行为统一。
- `app/core/image_intent.py` 现暴露纯字符串函数 `is_image_generation_intent_text()`，把意图检测与请求对象解耦。
- **说明**：Anthropic `/messages` 端点暂未支持图像生成桥接（本次未接入）。
- `tools/live_eval/live_eval.py` 图像探针更新，覆盖新的跨协议桥接。

### Tests
- `test_chat_image_bridge.py`（新，240 行）+ `test_live_eval_probes.py`（+74）+ `test_image_intent.py`（+36）；全量 **996 passed**。

## [0.12.2] - 2026-09-21

### Fixed
- Chat stream adapters no longer mask silent truncation: if the upstream closes without a `finish_reason` and produced no answer (text/tool calls; reasoning-only counts as none), `iter_openai_chat_output_events` raises a confirmed-upstream error instead of synthesizing `message_done("stop")`. The error path records a failure and sends an error SSE so clients can retry (SuperGrok 2026-09-16 watchdog incident). Streams that already produced answer text/tool output without a finish chunk keep the legacy synthesized completion. Empty streams still participate in fallback / same-target degenerate retry.

### 更新内容（中文）
- 修复 Chat 流式适配器静默截断：上游不发 `finish_reason` 且无回答（正文/工具；仅 reasoning 不算）时改为报确认的上游失败并下发 error SSE，不再合成 `message_done("stop")` 记成功（SuperGrok 2026-09-16 服务端掐流事故）。已有正文/工具但缺 finish 的流仍走旧合成完成。空流仍可走 fallback / 同目标退化重试。

## [0.12.1] - 2026-09-16

### Added
- **`supports_reasoning` capability field**: `GET /v1/models` now also advertises whether a model supports reasoning. Sourced from builtin high-confidence families (o-series, gpt-5/6, claude-4, full deepseek line, qwen3, gemini-2.x, kimi-k2, ...), upstream/registry extraction (from `supported_parameters` containing `reasoning`/`include_reasoning`), normalized on write and read, positive-declaration only, with a three-state admin editor and a 🧠 badge in the panel.
- **Leaked tool-call rescue layer** (`core/tool_leak.py`, new module): some local inference frameworks (llama.cpp etc.) probabilistically fail to parse template-native XML tool calls into structured `tool_calls`, leaving raw markup in the message body; harnesses like Codex then treat the turn as plain text and end it (observed ~5% on llama.cpp b10884, causing hangs). On the non-stream IR normalization point this layer does a conservative, schema-driven rescue — only when (1) the turn declared tools, (2) the whole body is exactly 1..N well-formed, adjacent tool-call blocks, (3) every tool name matches the declared set, (4) every parameter name/type validates against the schema, and (5) block count/depth are within limits. Any single condition failing → pass through unchanged (prefer under-repair over mis-repair). Hits are counted as `tool_leak_repaired` in details + the `tool_calls` log channel; streaming is detect-only (`tool_leak_detected`) to avoid buffering that hurts TTFT. New config `repair_tool_leaks` (default on); wired into 5 non-stream return points + 5 stream call sites.

### Changed
- `discovery._pick_positive_int` now rejects bools so capability ints stay ints.

### 更新内容（中文）
- **`supports_reasoning` 能力字段**：`GET /v1/models` 现额外广播模型是否支持推理。来源：内置高置信家族（o 系、gpt-5/6、claude-4、deepseek 全系、qwen3、gemini-2.x、kimi-k2 等）、上游/注册表提取（`supported_parameters` 含 `reasoning`/`include_reasoning`）、写入与读取都归一化、只做正向声明，管理面板三态编辑 + 🧠 徽章。
- **泄漏工具调用抢救层**（`core/tool_leak.py`，新模块）：部分本地推理框架（llama.cpp 等）会概率性无法把模板原生 XML 工具调用解析成结构化 `tool_calls`，原始标记文本留在正文里；Codex 等 harness 收到后误判回合结束而卡死（llama.cpp b10884 实测 ~5%）。在非流式 IR 规范化点做保守、schema 驱动的抢救——仅当（1）本轮声明了工具、（2）正文整体恰好是 1..N 个良构且紧邻的工具调用块、（3）每个工具名命中声明集、（4）每个参数名/类型通过 schema 校验、（5）块数/深度在上限内，才把正文替换为结构化工具调用；任何一条不满足即原样透传（宁可漏修，绝不误伤）。命中记 `tool_leak_repaired` 进 details + `tool_calls` 日志通道；流式仅检测（`tool_leak_detected`）不做修改，避免缓冲伤 TTFT。新配置 `repair_tool_leaks`（默认开），接入 5 个非流式返回点 + 5 个流式调用点。

### Tests
- `test_tool_leak.py`（17 用例：事故同构样本、误伤防护矩阵、端点集成、流式检测、开关）+ `test_model_capabilities.py`（+4）；全量 **968 passed**。

## [0.12.0] - 2026-09-15

### Added
- **Model capability metadata system**: `GET /v1/models` now advertises per-model capabilities (context window, max output tokens, vision/tool support, input modalities, pricing), merged from four layers — builtin family heuristics, an online OpenRouter-style registry (persisted in the DB, TTL refresh with failure backoff, SSRF-guarded fetch), upstream `/models` passthrough, and admin overrides (`PUT /admin/models/capabilities`). Capability booleans are positive-declaration only; every value is normalized on both write and read paths.
- Client-visible upstream error status-code mapping via a single source of truth `classify_for_client()` in `core/text.py`: authoritative upstream status wins (4xx kept as-is), upstream 401/403 -> 502 with a dedicated gateway-credentials message, 408 / isinstance-level timeout evidence -> 504, upstream 5xx and non-4xx authoritative statuses -> 502, unclassifiable -> 500 (reserved for gateway bugs). Text heuristics can never veto an authoritative status nor imply a specific 4xx/429.
- `POST /admin/models/responses-capability/reset`: clears the native Responses probe cache per provider/model (also accepts bare model names cross-provider), giving ops and live-eval a deterministic re-probe hook.
- `InternalOutputMessage.request_details`: dedicated field for per-request upstream metadata (`upstream_endpoint`, fallback info), so liteLLM non-stream successes finally record it (previously silently dropped because `raw` is a `ModelResponse` object).
- Live-eval (`tools/live_eval/live_eval.py`): capability-gated probes from `/v1/models` metadata (skip without sending), four-state verdicts (pass/fail/skip/unsupported, 4xx-only rejections), per-case client x upstream protocol assertions with a 9-cell coverage matrix, `--ignore-capabilities` / `--require-matrix` / `--require-signal` / `--keep-capability-cache`, real 64x64 probe PNG (1x1 placeholders are rejected as invalid by upstreams), reasoning-model-safe probe budgets (512 tokens for Chat/Messages, 2048 via the protocol-correct `max_output_tokens` for Responses).
- Error-mapping baseline gate: `tools/scripts/check_error_mapping.py` (diff corpus / required assertions / hardcoded-status whitelist / doc count consistency) plus `tests/test_error_mapping_gate.py` so checks 1-3 run with every `pytest` invocation.
- README (zh/en): new "client-visible error status codes" contract section; AGENTS/CLAUDE: error-mapping invariants recorded.
- Tests: `test_request_details` / `test_upstream_error_status` / `test_live_eval_probes` / `test_error_mapping_gate`, image-backend status mapping parametrization; full test suite at **947 passed**.

### Fixed
- A native Responses request carrying tools that receives an authoritative 4xx (e.g. DeepSeek thinking mode rejecting a forced `tool_choice`, or an upstream rejecting Codex-style `custom` tools) now records a **tool-shape-level negative capability** (`responses_tools_status`/`responses_tools_expires_at` on `provider_models`, cleared by the admin reset endpoint) instead of demoting the model-wide native capability: subsequent tool-carrying `/responses` requests route straight to the Chat compatibility path — critical for client-owned tools where a silent downgrade after the fact is disallowed — while text/stream traffic stays on native. A native success with tools clears the negative. (Regression guard: `test_responses_native.py`.)
- `responses_error` capability-cache entries and the native-fallback warning now carry the full upstream response body (via `error_detail_for_log`), so rejection reasons are readable without digging through `request_logs`.

### Changed
- **Behavior change (external contract)**: Anthropic adapter paths no longer pass upstream 401/403 through and no longer echo raw upstream error text (including SSE `error` event messages) to clients; raw text now goes to server logs only and clients receive a safe message plus `request_id`.
- Proxy and image-generation endpoints no longer hardcode `status_code=500/502` for upstream failures — all route through the mapping function.
- `run-live-eval.bat` quick mode no longer pins a stale model id (uses `--limit 1`).

### 更新内容（中文）
- **模型能力元数据系统**：`GET /v1/models` 现广播每模型能力（上下文窗口、最大输出 token、视觉/工具支持、输入模态、定价），四层合并——内置家族启发式、在线 OpenRouter 式注册表（持久化、TTL 刷新+失败退避、SSRF 防护抓取）、上游 `/models` 透传、管理员覆盖（`PUT /admin/models/capabilities`）。能力布尔只做正向声明；所有值在写入与读取路径都归一化。
- 新增客户端可见上游错误状态码映射，单一事实来源 `classify_for_client()`：权威状态码优先（4xx 保留）、上游 401/403 → 502（独立凭据文案，不伪装成客户端 key 失效）、408/真实超时 → 504、上游 5xx 及非 4xx 权威状态 → 502、无法归类 → 500（保留给网关内部错）；文本启发式不得否决权威状态码或推出具体 4xx/429。
- 新增 `POST /admin/models/responses-capability/reset`：按 provider/模型清除原生 Responses 探测缓存（支持裸模型名跨 provider），为运维与冒烟提供确定性重探钩子。
- `InternalOutputMessage` 新增 `request_details` 专用字段：修复 liteLLM 非流式成功请求丢失 `upstream_endpoint` 等元数据的观测缺口（旧版往 `raw` 对象挂 dict 属性静默失败）。
- live-eval 冒烟工具：能力元数据门控探针、四态判定（pass/fail/skip/unsupported）、逐用例客户端×上游协议断言与 9 格覆盖矩阵、真实 64×64 探针图、推理模型友好的探针预算（Chat/Messages 512；Responses 改用协议合法的 `max_output_tokens` 并提至 2048）、四个新开关。
- 修复：含 tools 的原生 Responses 请求收到权威 4xx（如 thinking 模式拒绝强制 tool_choice、上游拒绝 Codex 式 custom 工具）时，改为记录**工具形态级负向能力**（`provider_models` 新增 `responses_tools_status`/`responses_tools_expires_at`，重置端点一并清除）：后续带工具请求直接走 Chat 兼容路径（client-owned 工具不允许事后静默降级，这点关键），文本/流式继续原生；带工具的原生成功会解除负向记录（`test_responses_native.py` 防回归）。
- 修复：能力缓存的 `responses_error` 与降级 warning 现包含上游响应体（`error_detail_for_log`），拒绝原因无需再翻 `request_logs`。
- 收口基线固化：`tools/scripts/check_error_mapping.py` 四项检查 + pytest 门禁用例；README/AGENTS/CLAUDE 写入错误映射契约。
- **对外行为变更**：Anthropic 路径上游 401/403 不再透传（改 502），上游错误原文（含 SSE error 事件）不再出现在客户端响应中，仅落服务端日志。
- 全量测试 **947 passed**。

## [0.11.0] - 2026-09-08

### Changed
- Comprehensive hardening and fixes across the gateway based on code review, covering the protocol layer, database, proxy orchestration, and image pipeline.
- Database migration idempotency fixed to avoid re-execution or inconsistent state.
- Admin pagination interaction and request-log statistics corrected for accurate, consistent data.
- Tightened protocol boundary handling (OpenAI/Anthropic/Responses) for more robust cross-protocol conversion.

### Added
- Admin UI responsive/mobile support: tablet and phone breakpoints (900px/600px), touch-scroll optimizations, and small-screen layout adjustments in `styles.css`.
- Extensive regression tests (test_database_admin_fixes / test_protocol_adapter_fixes / test_proxy_image_fixes) strengthening coverage of protocol adapters, database management, and the image pipeline.

## [0.10.3] - 2026-09-08

### Added
- Tool-history sanitization: removes malformed tool-call/tool-result pairs that strict Chat upstreams reject.
- Same-target first-byte retry: on a first-byte upstream failure (e.g. connection error), retry the same target once before falling back.

### Changed
- Connection-error classification walks the exception chain to detect real connection errors (httpx.ConnectError / NetworkError / ConnectionError), avoiding misclassifying generic RuntimeError as retryable.

## [0.10.2] - 2026-09-08

### Added
- Streaming performance metrics: request logs now record time-to-first-token (TTFT) and streaming generation duration for upstream performance visibility.

### Changed
- Image-intent detection strips Codex XML envelopes (`<environment_context>`, `<thread_title>`, etc.) to correctly identify real user image intent.
- Responses `thread_title` turns are recognized as system turns so title-generation and other meta requests no longer trigger the image bridge.
- Admin UI Chinese localization: unified UI copy (Fallback policies, Dry Run, API Key, etc.) into Chinese.

### Fixed
- Plural image-intent keywords (posters/images/avatars) now match correctly, restoring image generation for plural requests.

## [0.10.1] - 2026-09-08

### Fixed
- Hardened the native Responses capability probe so upstream support is detected more reliably, avoiding misclassification that caused unnecessary fallback or failures.
- Improved fallback handling for Responses requests: native Responses failures now fall back to the OpenAI Chat path more reliably.
- Fixed tool-history related errors: handles serialization/replay anomalies in Responses tool-call history, reducing 4xx failures.

### Changed
- Synced README and usage docs with 0.10.0 features, config options, and the full endpoint inventory.

## [0.10.0] - 2026-09-08

### Added
- Request body size limit (default 32 MiB, configurable) to prevent oversized JSON bodies from exhausting gateway memory.
- Shared upstream connection pool: Anthropic and native Responses adapters reuse TCP/TLS connections to direct upstreams; reference counting keeps in-flight streaming responses alive.
- Upstream URL validation (SSRF guard) rejecting non-http(s) schemes, cloud metadata endpoints, and reserved addresses; private addresses allowed by default for self-hosted inference.
- Codex-compatible image generation through `/responses` and `/images/generations`, with batch execution, short-lived originals, compressed previews, idempotent retries, and image statistics.
- Configurable request-log payload capture and structured secret redaction.
- Admin login attempt throttling and image-result download network/size safeguards.

### Changed
- Production startup now disables Uvicorn reload unless `reload` is explicitly enabled.
- Provider model discovery follows paginated model lists before replacing stored models.
- Live evaluation tools and examples use UTF-8 and their current `tools/live_eval/` paths.

## [0.9.0] - 2026-08-04

### Added
- Global image-generation backend configuration and per-chat-model image-generation switches.
- Generated-image request logging and usage statistics in the admin interface.

## [0.8.4] - 2026-08-02

### Changed
- Routing, streaming fallback, and Responses compatibility fixes.

## [0.1.0] - 2026-06-01

### Added
- FastAPI gateway exposing OpenAI Chat Completions, legacy Completions, Anthropic Messages, and OpenAI Responses endpoints at root and `/v1` paths.
- Protocol-neutral internal request/output representation with edge adapters for OpenAI/liteLLM and direct Anthropic Messages.
- Routing rules, fallback policies, image preprocessing, reasoning continuity, tool-call repair, and tool-only circuit breaking.
- Admin SPA for managing providers, API keys, users, routing rules, fallback policies, and live stats.
- Standalone (green) distribution pipeline using python-build-standalone and a Tkinter launcher.
- `tools/scripts/bump_version.py` to bump versions and keep documentation snippets in sync.
- GitHub Actions release workflow that cross-builds Windows/macOS/Linux green packages on tag push.

### Changed
- `main.py` reads the FastAPI version from `app.__version__` instead of a hard-coded constant.
- Self-update check in the launcher reads from the GitHub Releases API.

### Notes
- The single source of truth for the project version is `app/__init__.py.__version__`.
- Use `python tools/scripts/bump_version.py <new-version>` to cut a new release.
