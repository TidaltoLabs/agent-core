# CHANGELOG

## [1.5.1] - 2026-12-30

### 变更
- 全生态锁步对齐发布 `v1.5.1`（本仓无破坏变更，无功能代码改动）。
- 同步对齐内部依赖边界 `tidaltolabs-agent-protocol>=1.5.1,<2.0`、`tidaltolabs-agent-llm>=1.5.1,<2.0` 与 `uv.lock`。

## [1.5.0] - 2026-12-30

### 变更
- 全生态锁步对齐发布 `v1.5.0`（本仓无破坏变更，无功能代码改动）。
- 同步对齐内部依赖边界 `tidaltolabs-agent-protocol>=1.5.0,<2.0`、`tidaltolabs-agent-llm>=1.5.0,<2.0` 与 `uv.lock`。

## [1.4.1] - 2026-12-30

### 变更
- 全生态锁步对齐发布 `v1.4.1`（本仓无功能代码改动）。
- 同步对齐内部依赖边界 `tidaltolabs-agent-protocol>=1.4.1,<2.0`、`tidaltolabs-agent-llm>=1.4.1,<2.0` 与 `uv.lock`。

## [1.4.0] - 2026-12-30

### 新增与加固
- `agent_core.checkpoint` 新增 `ReadonlyStubInvocationError` 与 `build_readonly_stub_registry`，校验工具名非空、无重复且符合安全标识符规范，统一注册 `ToolRiskLevel.READ` 零 I/O 阻断桩（严守顶层 `__all__ == 80` 保持兼容）。
- `ToolReplayFixture` 新增 `clone()` 方法，共享不可变条目与索引并分配独立 `_consumed` 集合，隔离双维 `INV`/`DOM` FIFO 消费。
- `ToolReplayFixture.__init__` 改用 `freeze_json_value` 对 `_raw_args` 进行递归深度冻结，替代顶层浅拷贝，防止外部篡改嵌套容器污染 `lookup` 匹配与 `clone()` 共享引用。
- 同步锁步升级内部依赖边界 `tidaltolabs-agent-protocol>=1.4.0,<2.0`、`tidaltolabs-agent-llm>=1.4.0,<2.0`。

## [1.3.2] - 2026-12-30

### 新增与加固
- `ToolRecordReplayInterceptor` 新增只读 `stats_dict()` 导出离线录播命中/未命中统计（严守顶层 `__all__ == 80`）。
- `TraceToReplayFixtureBuilder._truncate_output` 新增 `_rollback_cut_for_markers()`，在按 `max_output_chars` 截断时自动回退避免切碎 `[REDACTED]`、自定义占位符、`[DEPTH_LIMITED]` 与 `[CIRCULAR]` 哨兵。
- 同步锁步升级内部依赖边界 `tidaltolabs-agent-protocol>=1.3.2,<2.0`、`tidaltolabs-agent-llm>=1.3.2,<2.0`。

## [1.3.1] - 2026-12-30

### 新增与修复
- **新增生产脱敏轨迹到回放夹具构建器（`agent_core.checkpoint`）**：导出 `TraceToReplayFixtureBuilder` 与不可变 `ReplayFixtureBuildResult`（保持顶层 `__all__` 80 符号不变），支持 `allowed_tools` 白名单过滤、`ignore_arg_keys` 动态键剔除、确定性 `sha256`、`skipped_reasons` 只读汇总及 `build_from_trajectories` / `build_from_cases`。
- **嵌套 JSON 字符串递归脱敏**：按大小写不敏感及 camel/Pascal/kebab/snake 规则归一化敏感键名，并对以 `{` 或 `[` 开头的字符串尝试 `json.loads` 递归脱敏；命中敏感键或深度截断时按规范 JSON 回写，未命中保持原串。
- **深度与循环引用防护**：递归脱敏增加 `max_depth=32` 深度限制（返回 `[DEPTH_LIMITED]`）与活动栈循环引用检测（返回 `[CIRCULAR]`），捕获 `json.loads` 的 `RecursionError` 兜底，并在过滤 `missing_result` 前安全序列化容器型结果（不修改调用方输入）。
- **`max_output_chars` 硬上限截断**：新增硬上限截断逻辑，`max_output_chars` 大于截断标记长度时保留前缀并拼接 `...[TRUNCATED]`，否则直接截断，保证输出总长度严格不超过 `max_output_chars`。
- **锁步依赖对齐**：锁步升版至 `1.3.1`，依赖对齐稳定版 `tidaltolabs-agent-protocol>=1.3.1,<2.0` 与 `tidaltolabs-agent-llm>=1.3.1,<2.0`。

## [1.3.0] - 2026-12-29

### 正式版切正说明（GA）
- 锁步切正发布正式版 `1.3.0`，依赖全面切换为稳定版 `tidaltolabs-agent-protocol>=1.3.0,<2.0` 与 `tidaltolabs-agent-llm>=1.3.0,<2.0`。
- **`agent_core.checkpoint` 与单调收紧覆盖**：统一导出 `SurfaceSpec`、`SurfaceValidator`、`HarnessBundle`、`HarnessCheckpoint`、`apply_checkpoint_overlay`（单调收紧）、双语 `evidence_boundary_block()` 与 `testing.py` 辅助函数；`apply_checkpoint_overlay` 支持自定义策略的 `ToolRiskLevel` 型 `risk_ceiling` 协议识别（`infer_mode_risk_ceiling` 零 `getattr`）及可选 `role_extractor` 归一化参数。
- **`ShadowWriteInterceptor` 与离线录播回放**：支持仅收紧参数 `deny_tools` 与 `deny_predicate`（仅返回 `None` 放行，异常、非法返回或空串/纯空白一律 Fail-Closed 拦截并记录 `denied_by_policy:predicate`，硬锁 `order=0` / `failure_policy="fail_closed"`）；新增 `ToolReplayEntry`、`ToolReplayFixture` 与 `ToolRecordReplayInterceptor`（硬锁 `order=1` / `fail_closed`）。
- **参数边界与提示词槽位解析**：`SurfaceSpec` 新增不可变 `hook_param_bounds` 与 `check_hook_param_bounds` 并接入 `SurfaceValidator`；`bundle.py` 新增纯函数 `resolve_prompt_slot` 并自 `agent_core.checkpoint` 统一导出。

## [1.3.0-rc.2] - 2026-12-29

### 新增与增强
- **`ShadowWriteInterceptor(deny_tools, deny_predicate)`（P0-E）**：新增仅收紧参数 `deny_tools` 与 `deny_predicate`，异常或非法返回一律 Fail-Closed 拦截，保持 `order=0` / `failure_policy="fail_closed"` 硬锁且绝不放宽非 READ 工具。
- **离线录播回放 `checkpoint/replay.py`（P0-E）**：新增 `ToolReplayEntry`、`ToolReplayFixture`（支持轨迹/JSON 加载、`ignore_keys` 摘要、同参 FIFO 与可选 `matcher`）与 `ToolRecordReplayInterceptor`（硬锁 `order=1` / `fail_closed`，支持 `fail_closed`/`shadow_stub`/`passthrough` 三种未命中策略），并自 `agent_core.checkpoint` 统一导出。
- **`SurfaceSpec.hook_param_bounds` 与 `resolve_prompt_slot`（P1-C）**：`SurfaceSpec` 新增不可变 `hook_param_bounds` 与 `check_hook_param_bounds` 校验方法（拒绝 bool/NaN/Inf/逆序区间/非法点分路径），`SurfaceValidator` 接入参数边界校验；`bundle.py` 新增纯函数 `resolve_prompt_slot` 并自 `agent_core.checkpoint` 导出。
- 依赖对齐 `tidaltolabs-agent-protocol>=1.3.0rc2,<2.0`、`tidaltolabs-agent-llm>=1.3.0rc2,<2.0`，锁步预发布对齐 `v1.3.0-rc.2`（PEP 440 `1.3.0rc2`）。

## [1.3.0-rc.1] - 2026-12-29

### 新增与安全加固
- **新增 `agent_core.checkpoint` 包**：`SurfaceSpec`、`HarnessBundle`/`HarnessCheckpoint`、`apply_checkpoint_overlay`（单调收紧）、`SurfaceValidator`、`ShadowWriteInterceptor`（旁路写拦截），以及双语 `evidence_boundary_block()` 与 `testing.py` 辅助函数；保持 `__all__` 80 符号兼容。
- **R08 红队加固**：严格保守 fail-closed `_pattern_covered_by`；路径/glob 拒绝控制字符、`re.DOTALL` 与 `[!...]` 禁跨 `/`；`script_refs` 无条件执行 `leak_globs` 扫描；`HarnessCheckpoint` 强校验 `checkpoint_id`/`runtime_key`；常驻预算覆盖全部注入字段并对齐 `_NarrowedAccessPolicy`/`safety_budgets`/`allow_subagent`；锁死 `ShadowWriteInterceptor` 默认 `order=0` 与 `failure_policy="fail_closed"`。
- 依赖对齐 `tidaltolabs-agent-protocol>=1.3.0rc1,<2.0`、`tidaltolabs-agent-llm>=1.3.0rc1,<2.0`，预发布对齐 `v1.3.0-rc.1`（PEP 440 `1.3.0rc1`）。

## [1.2.0] - 2026-12-21

### 正式版切正说明（GA）
- 经两大生产业务宿主（`huanxi-menagement` 与 `big-data-project`）基于 `v1.2.0-rc.3` 联合复验并签字 **`Go for v1.2.0 GA`**，且通过 `agent-kit` `R07` 终局深度自审与三轮双路红队复审（**`PASS · 0 P0 / 0 P1`**），与 `v1.2.0-rc.3` **零业务逻辑差异**锁步切正发布正式版 `1.2.0`。
- 汇总 `v1.2.0-rc.1 ~ rc.3` 核心演进：`LocaleProfile` / `AgentKitProfile`（含顶层导出与 3 新工厂、`fallback_builder` 透传）、`loop`/`guards`/`memory` 聚合门面、`testing` 双打、`compat_check`/`migrate` CLI（含 4 处误漏报修复）、`DisambiguationRouterHook`、`DisclosureMode` 三档与 `register_progressive_disclosure` / `with_pipeline` KV 前缀保真、`AgentContext.step: int = 0`、Step 1 `step_options_resolver` 单调化、占位元数据双认与 `resultKind` camelCase 兼容。

## [1.2.0-rc.3] - 2026-12-21

### 修复
- **`register_progressive_disclosure` 与 `with_pipeline` 披露模式同步保真（`P1-3`）**：
  - `AgentRuntimeApp.register_progressive_disclosure(disclosure_mode=...)` 传入非 `None` 时同步更新 `self.kernel._cfg = replace(self.kernel._cfg, disclosure_mode=disclosure_mode)` 与 `self.kernel._visibility_reconciler.set_disclosure_mode(disclosure_mode)`；
  - `ReconcileLoopKernel.with_pipeline(...)` 克隆新内核时按 `self._visibility_reconciler._disclosure_mode` 同步配置副本，确保即使直接调用过 `set_disclosure_mode` 或子代理启用 `preserve_tool_prefix=True`，克隆后的内核与工具可见性协调器均保持当前生效模式。
- **`compat_check` 四处误漏报修复（`P2`）**：
  - `_collect_exempt_loop_config_ids` 同步豁免传入带有效 `locale_profile=` 的 `AgentKitProfile` 及带有效 `prompt_catalog=` 的 `SubagentRunnerConfig` 的 `LoopConfig`；
  - `_merge_loop_envs` 将 `target.keys()` 纳入合并键集合，当 if/else 等全部分支均重绑定同一变量时正确清理旧 `LoopConfig` 绑定；
  - `AC003` 复用 `_is_non_none_expr` 校验 `profile=` / `prompt_catalog=` 非 `None`，检出 `AgentRuntimeApp(profile=None)` 等漏报；
  - `AC001` 处理 `ImportFrom` 时同步检查 `f"{mod}.{alias.name}" in removed_modules`，检出 `from tidaltolabs.agent_core import egress_guards`。
- **`AgentKitProfile.fallback_builder` 显式语种目录一致透传（`P2`）**：未显式传 `surface_guard` 时向 `self.output_surface_guard(prompt_catalog=kwargs["prompt_catalog"])` 透传显式目录，确保 `fb._catalog` 与 `fb._surface_guard._catalog` 同语种。
- **Step 1 `step_options_resolver` 消除首次建指纹固定双调（`P2`）**：`phases/loop_steps.py` 仅在 `bool(pre_fp) and pre_fp != post_fp` 或思考/预算档/禁用工具/槽位/压缩/外插消息/Token 偏移等字段发生变化时失效 `run.cached_step_llm`；Step 1 首次建立指纹时回填缓存指纹，使 `CallLlmPhaseHandler` 仍可检测后续变更。
- **结构化占位读侧兼容 camelCase `resultKind`（`P2`）**：`context.is_placeholder_tool_message` 与 `tool_batch_types.get_tool_message_result_kind` 同步支持 `meta.get("result_kind") or meta.get("resultKind")`（保持写侧 `make_tool_msg` 既有结构不变）。
- **发版校验脚本收紧（`P1-9` + `P2`）**：`.github/scripts/release_check.py` 收紧 CHANGELOG 版本节标题边界正则（杜绝 `1.2.0` 误匹配 `## [1.2.0-rc.2]`），并新增校验 `src/tidaltolabs/agent_core/__init__.py` `__version__` 与 `src/tidaltolabs/agent_core/migration_map.json` `"version"` 均与目标 PEP 440 版本严格一致。
- **`AgentContext.step` 步号同步与跨轮复位（支撑 `P1-12`）**：`AgentContext` 新增 `step: int = 0`，`ReconcileLoopKernel.stream_spec` 每轮启动复位 `ctx.step = 0`，`ReconcilePhaseHandler` 在 `state.step += 1` 后同步写入 `state.ctx.step = state.step`，供 `before_tool` 等钩子准确读取当前轮次步号且跨轮复用上下文不残留旧值。

### 测试
- 更新 `tests/test_subagent_and_app.py`、`tests/test_v12_rc2.py` 版本断言至 `1.2.0rc3`，调整 `tests/test_v12_rc1.py` 中 Step 1 消除双调后的 `step_options_resolver` 调用次数预期。
- 新增 `tests/test_v12_rc3.py`，覆盖 `frozen_prefix_guard` 透传与 `SubagentSpec(preserve_tool_prefix=True)` 工具前缀保真、`compat_check` 四处边界、`fallback_builder` 显式语种目录覆写一致性、Step 1 `step_options_resolver` 单调与 Step 2 指纹变更重解析、`resultKind` camelCase 读取兼容，以及 `release_check.py` 节边界正则与双文件版本校验。

## [1.2.0-rc.2] - 2026-12-20

### 新增
- **顶层导出与 `AgentKitProfile` 高频工厂补齐（`P2-3`）**：
  - `tidaltolabs.agent_core` 顶层导出 `LocaleProfile` 与 `AgentKitProfile`（`__all__` 约束同步放宽为 `<= 80`，当前 77 项）；
  - `AgentKitProfile` 新增 `working_memory(**kwargs)`、`subagent_runner_config(**kwargs)` 与 `micro_compact_messages(messages, **kwargs)` 三个工厂方法，默认注入 `self.prompt_catalog` 且显式参数优先级最高。

### 修复
- **占位工具消息判定兼容旧键（`P1-1`）**：`context.py` 的 `is_placeholder_tool_message(msg)` 兼容识别 `meta.get("is_placeholder") is True`、`meta.get("placeholder") is True` 及 `meta.get("result_kind") in PLACEHOLDER_RESULT_KINDS`。
- **`compat_check` 误报与建议文案修复（`P2-1`）**：
  - 区分支持 `profile=` 的目标（仅 `AgentRuntimeApp`）与仅支持 `prompt_catalog=` 的目标（`LoopConfig`/`LoopWorkingMemory`/`ContextGovernance`/`SubagentRunnerConfig` 等），避免对后者错误提示 `profile=`；
  - 同一作用域内已作为 `loop_config=` 传入带有效 `prompt_catalog=` 或 `profile=` 的 `AgentRuntimeApp(...)` 的 `LoopConfig(...)`（支持内联与简单变量引用）自动免报 `AC003`；
  - `migration_map.json` 的 `placeholder_string_patterns` 补充 `"本轮因人工确认请求已暂停"`、`"因人工确认暂停暂未执行"`、`"因人工确认请求已暂停"`。
- **`register_hook` 返回实际挂载实例（`P2-2`）**：`AgentRuntimeApp.register_hook(hook: _HookT) -> _HookT` 返回浅拷贝绑定语种/时区后的 `eff_hook`，忽略返回值的既有调用方完全向后兼容。

### 测试
- 新增 `v1.2.0-rc.2` 专项回归单测，覆盖 `is_placeholder_tool_message` 兼容判定、`compat_check` 区分文案与上下文免报及新增 `AC004` 中文暂停前缀、`register_hook` 返回拷贝实例、顶层导出与 `AgentKitProfile` 3 个新工厂方法（含显式覆写 `prompt_catalog` 优先级）。

## [1.2.0-rc.1] - 2026-12-20

### 新增
- **HITL 结构化结果类别与决策 `D41`（选项 A）**：
  - `context.py` 新增与 `tidaltolabs-agent-protocol>=1.2.0rc1` 完全同构的 `ToolResultKind`、`TOOL_RESULT_KINDS`、`PLACEHOLDER_RESULT_KINDS`（兼容运行期 `1.1.0` 依赖），`ToolResult` 新增 `result_kind: ToolResultKind = "executed"` 与只读派生属性 `is_placeholder`；
  - `tool_batch_types.py` 的 `make_tool_msg(...)` 支持 `result_kind` 与 `hitl_request_id`（仅非 `executed` 占位或带请求 ID 时写入 `metadata`，默认不污染既有 `metadata`），并新增导出 `get_tool_message_result_kind(msg)` 与 `is_placeholder_tool_message(msg)`；
  - `LoopConfig` 新增 `emit_hitl_waiting_placeholder: bool = False`（默认维持 `v1.1.0-rc.3` 对暂停工具不提前落盘占位消息的行为，开启时由内核落盘 `result_kind="hitl_waiting"` 占位）。
- **`LocaleProfile` / `AgentKitProfile` 与全链语种自动传播**：
  - 将 `prompts.py` 升格为 `prompts/` 包（`_en.py`、`_zh.py`、`profile.py`、`__init__.py`），彻底消除与 `prompts_zh.py` 的循环导入；保留 `prompts_zh.py` 作为向后兼容薄垫片；
  - 新增 `LocaleProfile`（`.en()`/`.zh()`）、`AgentKitProfile`（统一派生 `time_context_hook`、`output_retry_policy`、`output_surface_guard`、`fallback_builder`、`context_governance`、`sanitizer`）及 `SupportsPromptCatalogBinding` 协议；
  - `AgentRuntimeApp.__init__` 新增可选 `profile: AgentKitProfile | LocaleProfile | None = None`，优先级为 `显式 prompt_catalog > profile.prompt_catalog > loop_config.prompt_catalog > DEFAULT_PROMPT_CATALOG`；`register_hook` 自动识别 `SupportsPromptCatalogBinding` 传播目录并继承默认时区。
- **语义聚合门面、官方零依赖测试双打与统一 `compat_check` CLI**：
  - 新增 `loop.py`、`guards.py` 语义聚合门面，增强 `memory.py` 底部重导出压缩符号（保留全部既有 40 个细粒度模块路径与 `<= 75` 顶层导出约束）；
  - 新增零额外依赖（不导入 `pytest`）的 `testing.py`：`ScriptedReply`、`FakeChatClient`、`FakeDecisionClient`、`ScriptedLlmRouter`、`make_test_context`、`collect_turn_frames`；
  - 新增纯标准库 `compat_check.py`、`migrate.py` 及随 wheel 分发的 `migration_map.json`，实现 `AC001`~`AC004` 四类静态 AST 迁移检查规则。
- **P2-7 编排积木（决策 `D46`）**：
  - `ToolVisibilityReconciler` 与 `ProgressiveDisclosureHook` 新增 `disclosure_mode: Literal["dynamic_schema", "append_only_schema", "frozen_prefix_guard"] = "dynamic_schema"`；`frozen_prefix_guard` 整轮冻结工具 Schema 顺序（字节级不变），经尾注软引导与 `BeforeToolHook` 未解锁拦截兼顾渐进披露与 100% KV Prefix 命中；
  - `hooks/routing.py` 新增零词表纯协议消歧骨架 `DisambiguationRouterHook` 与 `DisambiguationConfig`（自动跳过 HITL 恢复轮，严格遵守 `failure_policy`）。

### 修复
- **P1-1 / P1-4 — 语种目录透传断点修复**：`AgentRuntimeApp` 自动将目录传播进 `LoopConfig.output_retry_policy`、`surface_guard`、`fallback_builder`；`SubagentRunner` 与 `PolymorphicSubtaskDispatcher` 为子代理 `working_memory` 注入 `self._catalog`；全部 7 个内置 Hook 实现 `SupportsPromptCatalogBinding`（为 `OutputSanitizerExitGateHook` 补齐 `prompt_catalog`）；`ModeFallbackProfile` 六个文案字段改为 `str | None = None` 并由 `StructuredFallbackBuilder` 渲染期动态回落。
- **P1-2 — 并发批取消双审计与丢结果修复**：`tool_batch.py` `batch_cancelled` 分支复用 `_early_exit_siblings` 先结算已短路与已完成兄弟结果，再关闭未执行兄弟并补齐 `result_kind="cancelled"` 占位。
- **P1-3 — `before_tool` 早退覆写短路结果修复**：取消或 `ToolPauseHitl` 早退前先结算前序已 `ToolShortCircuitOk`/`Err` 的条目，不再覆写为 `blocked` 占位。
- **P1-5 — 同一步冗余调谐与重复回调修复**：`phases/loop_steps.py` 仅在关键语义维度变化（`thinking`/`budget_tier`/压缩/显著水位变化）时作废 `step_options_resolver` 预解析缓存；`kernel.py` `_reconcile_all` 将尾注清理移至循环前并去重 `requeue=True` 二趟事件，避免重复调用 `budget_nudge_builder`。
- **配对守卫结构化占位与择真丢假**：`ensure_tool_call_pairing` 缺失补齐写入 `metadata={"result_kind": "pairing_repaired", "is_placeholder": True}`，同窗口存在旧占位与新真实结果时优先择真并静默丢弃旧占位。
- **Hook 透传与 P2 细节修复**：`hooks/pipeline.py` `run_after_tool` 透传 `result_kind`；`TurnFinalizeHook` 覆写 `terminal_phase_override="failed"` 且未指定 `finish_reason_override` 时自动对齐为 `circuit_breaker`；`CompactionOutcome` 携带可选 `usage` 并在 Tier 2 摘要处回加 `state.usage`；`SubagentFrameProjector` 计入 `reasoningTokens`；`McpToolAdapter._scope_state` LRU 淘汰跳过持锁初始化中的条目。

- **红队审查加固（6 P1 + 高价值 P2）**：
  - `tool_batch.py` 收口循环 4 条早退路径统一内聚 `_settle_short_circuits` 至 `_early_exit_siblings`，并给短路刷盘补齐 `try/finally` `asyncio.shield(persist(...))` 保护；`finalize_after_outcome` 与 `commit_executed_siblings` 兜底透传 `exec_res.result_kind`；
  - `phases/loop_steps.py` 恢复 `resolved_fingerprint` 比较并将 `disable_for_step`、`active_llm_slot`、外部消息注入及收紧的 Token 偏移阈值（`max(256, pre_est // 5)`）纳入缓存失效条件；
  - `hooks/builtins.py` & `output_guard.py` 封堵 `bind_prompt_catalog` 向下穿透越权（显式锁定 `_explicit_catalog` 绝不篡改内部子组件）；
  - `prompts/profile.py` 新增 `clone_and_bind_prompt_catalog`，`AgentRuntimeApp.__init__`、`register_hook`、`AgentKitProfile.resolved_loop_config` 与独立 `SubagentRunner` 均改为浅拷贝副本绑定，彻底消除跨租户/跨 App 共享实例原地语种污染；
  - `context.py` 新增 `route_initial_packs` 与共享 `resolve_effective_packs`，对齐 `frozen_prefix_guard` 软引导与 `ProgressiveDisclosureHook.before_tool` 硬拦截口径；
  - `compaction_helpers.py` 将 `matched_real_call_ids` 升级为 `(call_id, tool_name)` 二元组（兼容无名占位），避免同 `call_id` 异名工具误删孤儿占位；
  - `compat_check.py` 跳过 `dist`/`build`/`.ruff_cache`/`.tox`、禁用 `followlinks` 防环并容错非 UTF-8/不可读文件；`subagent/dispatcher.py` 兜底用量补传 `reasoningTokens`。
- **R06 终局盲审收口（1 P1 + 4 P2）**：
  - `subagent/runner.py` 在 `preserve_tool_prefix=False` 时不再向 `child_ctx` 继承父 `active_packs`/`route_initial_packs`/`extra_tool_names`，`reconcilers.py` 在 `spec.locked_tools is not None` 时跳过动态解锁引导尾注，彻底消除子代理与共享 `ProgressiveDisclosureHook.before_tool` 口径分裂；
  - `disclosure.py` `after_tool` 将 `route_initial_packs` 视为预设包基线支持 `expand_tool_access` 扩容合并；
  - `prompts/_en.py` & `prompts/_zh.py` 新增 `frozen_disclosure_notice` 与 `tool_not_unlocked_hint`，软引导与 `TOOL_NOT_UNLOCKED` 硬拦截按 `PromptCatalog` 双语输出并动态读取实际挂载的元工具名；
  - `tool_batch.py` 在 `after_tool` `pause_hitl` 分支为跳过兄弟占位消息补充 `hitl_request_id`；
  - `reconcilers.py` / `phases/loop_steps.py` / `hooks/routing.py` 统一回加 `usage` 时补 `increment_llm_calls=True`；`is_placeholder_tool_message` 单一实现下沉至 `context.py` 消除 `compaction_helpers.py` 重复逻辑。

### 测试
- `dev` 依赖新增 `hypothesis>=6.100`，新增 `tests/test_state_machine_properties.py` 穷举 `12×12=144` 全跃迁与随机事件序列 6 大全局不变量；
- 新增 `tests/test_v12_rc1.py` 全面覆盖 P1-1~P1-5、D41、D46、`LocaleProfile`/`AgentKitProfile`、语义门面、`testing.py`、`compat_check` CLI、`DisambiguationRouterHook` 与 P2 各项回归。

## [1.1.0] - 2026-12-20

### 正式版发布（GA）
- 经两大真实业务宿主（`huanxi-menagement` 与 `big-data-project`）基于 `v1.1.0-rc.3` 联合验收并签字确认 **`Go for v1.1.0 GA`**，正式由 `1.1.0rc3` 切正发布稳定版 `1.1.0`（PyPI `1.1.0`），内部依赖收敛为 `>=1.1.0,<2.0`。
- 完整能力与破坏性变更汇总见下方 `1.1.0-rc.1`、`1.1.0-rc.2` 与 `1.1.0-rc.3` 条目；本切正提交零业务逻辑改动。

## [1.1.0-rc.3] - 2026-12-20

### 修复
- **P1 — `ToolPauseHitl` 提前落库跳过消息污染修复（`tool_batch.py`）**：
  - `_fill_unhandled` 新增关键字参数 `exclude_call_ids: Collection[str] = ()`，仅将本次实际补齐的 `call_id` 写入 `handled_call_ids`；
  - `ToolPauseHitl` 暂停分支排除当前暂停的 `tc.id`，避免将 `hitl_paused_skip_reason` 提前落库覆盖后续审批恢复写回的真实工具结果。
- **P2 — 流式 `done` 块属性防御性读取（`phases/loop_steps.py`）**：
  - 将 `chunk.model` / `chunk.api` 直接属性访问统一改为 `getattr(..., None)` + 非空字符串校验，与 `thinking_signature`/`thinking_blocks`/`thought_signatures` 防御风格保持一致，兼容极简鸭子类型流块。
- **测试**：
  - 更新并发 `ToolPauseHitl` 批处理断言为仅落库兄弟工具结果，新增单工具触发 `ToolPauseHitl` 不写 `tool_results` 的回归单测；
  - 新增缺少 `model`/`api` 属性的鸭子类型 `Chunk` 回归单测。
- **锁步升版**：对齐 `tidaltolabs-agent-protocol` 与 `tidaltolabs-agent-llm` 依赖下界至 `>=1.1.0rc3,<2.0`，升版至 `1.1.0rc3`。

## [1.1.0-rc.2] - 2026-12-20

### 破坏性变更
- **规整五个 `>= 10` 参公开类构造器为声明式 Config 对象（零旧扁平兼容参数）**：
  - `IntentGuardHook(config: IntentGuardConfig | None = None, *, llm_fallback=None, conflict_arbitrator=None)`，新增 `IntentGuardConfig`（`tidaltolabs.agent_core.hooks`）；
  - `SchemaValidateAndRepairHook(config: SchemaRepairConfig | None = None, *, should_repair=None, schema_resolver=None, post_repair_validator=None)`，新增 `SchemaRepairConfig`（`tidaltolabs.agent_core.validation`）；
  - `SubagentRunner(registry, compaction=None, pipeline=None, kernel=None, *, config: SubagentRunnerConfig | None = None)`，新增 `SubagentRunnerConfig`（`tidaltolabs.agent_core.subagent` 与顶层导出）；
  - `McpToolAdapter(name, url, *, config: McpAdapterConfig | None = None)`，新增 `McpAdapterConfig`（`tidaltolabs.agent_core.tools`）；
  - `DeclarativePackRouterHook(pack_questions, *, config: PackRouterConfig | None = None)`，新增 `PackRouterConfig`（`tidaltolabs.agent_core.hooks`）。

### 新增与优化
- **`TimeContextSuffixHook` 挂载自动继承语种**：`locale` 默认值改为 `None`（独立构造仍默认英文中性 `DEFAULT_PROMPT_CATALOG`），新增 `bind_prompt_catalog(catalog)`；`AgentRuntimeApp.register_hook(...)` 挂载未显式指定 `locale`/`prompt_catalog` 的 `TimeContextSuffixHook` 时自动绑定控制平面 `PromptCatalog`。
- **锁步升版**：对齐 `tidaltolabs-agent-protocol` 与 `tidaltolabs-agent-llm` 依赖下界至 `>=1.1.0rc2,<2.0`，升版至 `1.1.0rc2`。

## [1.1.0-rc.1] - 2026-12-19

### M35a 增量重构与加固
- **Thinking 签名与 `reasoningTokens` 全链路保真（`P0-D`）**：
  - `TurnUsageState` 新增非负 `reasoning_tokens` 并在 `add_usage`、`merge_child_usage`、`to_dict()` 中累加/输出 `reasoningTokens`（严格 camelCase）；
  - `CallLlmPhaseHandler`（流式与非流式）完整捕获并透传 `thinking_signature`、`thinking_blocks`、`thought_signatures`、`source_model`、`source_api`；`thinking_delta` 帧支持透传 `signature`；
  - `ActToolsPhaseHandler` 完整保留多段 `thinking_blocks`（含各自 `signature` 与 `redacted_thinking`）、`LlmContentBlock(type="tool_call", ..., signature=...)` 及 `LlmMessage.metadata`（`thought_signatures`、`source_model`、`source_api`）。
- **`circuit_breaker` 终态与保留键防劫持（`P0-E` & `P0-A`）**：
  - `FinalizePhaseHandler` 与 `TurnRunContext.emit_finalizers_and_done` 将 `circuit_breaker` 终态统一对齐为 `phase="failed"`、`telemetry.status="error"`、`done.status="error"`；
  - `AgentContext` 新增受信任显式字段 `system_prefix_override` 与 `guard_system_prefix_append`，新增 `RESERVED_METADATA_KEYS` 与 `strip_reserved_metadata`；`app.create_context`、`IngressPhaseHandler`、`RoutePhaseHandler` 与 `SubagentRunner` 全面剥离/拒绝从 `metadata` 透传的保留键；
  - `SubagentRunner._run_inner` 流迭代补齐 `contextlib.aclosing(...)`，`ReconcileLoopKernel.stream_spec`/`stream_turn` 返回类型精确为 `AsyncGenerator[SseEventFrame, None]`。
- **低价值代码清理与超长文件瘦身**：
  - `prompts.py` 删除 307 行 `PromptCatalog(Protocol)` 镜像空壳，收敛为单一 `frozen=True` dataclass（`PromptCatalog = DefaultEnPromptCatalog`，723 → 413 LOC）；
  - 拆分 `compaction_helpers.py`（`compaction.py` 744 → 477 LOC，并移除死常量 `DEFAULT_MISSING_TOOL_RESULT_PLACEHOLDER`）、`hooks/routing.py`（`hooks/builtins.py` 663 → 511 LOC）、抽离 `format_step_start_payload` 至 `tool_batch_helpers.py`（`tool_batch.py` 659 → 635 LOC，清理 `_ = (...)` 为 `__all__`）；
  - `TurnState` 删除手写 25 参 `__init__`，改为标准 `@dataclass` 默认值 + `__post_init__` 共享绑定 `ctx.usage`（`state.py` 389 → 340 LOC）。
- **不可变契约与核心正确性加固**：
  - `ModeSpec`、`ToolSpec`、`ExecutionProfile`、`LoopConfig`、`TurnSpec`、`SubagentSpec`、`CompactionConfig` 全部启用 `kw_only=True`；新增 `freeze_json_value`/`thaw_json_value`，深冻结 `ModeSpec.model_slots`、`ToolSpec.parameters_schema` 与 `LoopConfig.concurrency_limits`，并在 `to_openai_tools`、`validation.py`、`reconcilers.py`、`tool_graph.py` 自动解冻保障 JSON/jsonschema 兼容；
  - `tool_batch_types.py` 新增 `build_iso_context` 与增强版 `merge_iso_context`，为并发工具隔离 `metadata`/`extras`/`active_packs`/`extra_tool_names`/`pack_router_scores`/`seen_tool_result_hashes` 副本；
  - `RECONCILER_ORDER_CUSTOM_DEFAULT` 由 `60` 调整为 `25`，确保预算（30）、思考（40）、配对（50）守卫始终拥有最终把关权；
  - `WorkingMemoryToolHook` 与 `ToolBatchExecutor.finalize_after_outcome` 改为先裁剪正文再拼接 `guidance_note`，杜绝尾注被 `ToolResultBudgetHook` / `compact_tool_output` 截掉；
  - `hooks/pipeline.py` `run_after_tool` 修复漏合并 `result_summary`；
  - 新增 `deduplicate_tool_calls` 并将 `ensure_tool_call_pairing` 升级为 FIFO `deque` 消费 + 重复 `call_id` 重映射，杜绝重复/空 ID 吃掉真实结果；
  - `CallLlmPhaseHandler` 补齐 `CONTEXT_LENGTH_EXCEEDED` 单次强压缩自愈路径（严防死循环）。
- **测试**：新增 `tests/test_m35a_hardening.py`；全仓 `ruff`/`mypy`/`pytest` 全绿（113 passed，覆盖率 91.62%）。

### M37-Fix 盲审 P0/P1 修复
- **高危审批取消/修订防重弹（`P0-C`）**：`RiskApprovalBeforeToolHook` 对 `cancel`/`revise` 放宽为匹配 `payload.toolName == spec.name` **或** `request_id == f"approval_{call.call_id}"`，终结前端仅回传 `request_id` 时无限重弹审批卡；`confirm` 放行分支继续严格强制校验 `toolName` 与 `hmac.compare_digest(argumentsHash)`。
- **冻结容器自环与并发嵌套隔离（`REPRO2`/`REPRO3`）**：`FrozenDict.__deepcopy__` 与 `FrozenList.__deepcopy__` 改为先建空壳并登记 `memo` 再通过基类方法填充，消除自环 `RecursionError` 并保持只读语义；`_clone_container` 对混入普通可变子对象的 `FrozenDict`/`FrozenList` 递归克隆隔离且维持只读外层与自环安全（纯不可变容器仍原样复用）；`_merge_dict_three_way` 增加 `not isinstance(t_val, FrozenDict)` 防护。
- **多前导 `system` 消息保真（`REPRO4`/`REPRO5`）**：`enforce_overflow_guard` 动态计算前导 `system` 数量（第 1/2/3 级均跳过全部前导 `system`）并向内部 `ensure_tool_call_pairing` 显式传入 `merge_system_messages=False`；`CallLlmPhaseHandler` 移除 `CONTEXT_LENGTH_EXCEEDED` 自愈路径中冗余的 `ensure_tool_call_pairing` 调用。
- **流式切模来源保真与 `DonePayload` 幽灵字段清理（`P0-D`/`P2`）**：`CallLlmPhaseHandler` 流式 `done` 分支读取 `chunk.model` / `chunk.api` 更新 `state.draft_source_model` / `state.draft_source_api`；`TurnRunContext.emit_finalizers_and_done` 移除 `DonePayload` Schema 外幽灵字段 `done_payload["status"]`（仅保留 `telemetry["status"]`）。
- **测试**：新增 `tests/test_m37_fix.py` 覆盖上述全部回归场景，同步更新 `tests/test_m35a_hardening.py` 对 `DonePayload` 幽灵字段的断言。

### 破坏性变更
- **状态模型与所有权收敛（`C69`）**：
  - `AgentContext` 用 `emitted_resources: EmittedResourceTracker` 替换 `emitted_chart_ids`/`emitted_artifact_ids`/`emitted_task_uids`，用 `usage: TurnUsageState` 替换 `executed_tool_steps: int`；
  - `TurnState` 将原平铺字段收敛为 `usage`、`compaction`（`CompactionState`）、`tools`（`ToolVisibilityState`）、`retries`（`RetryState`）四个正交子状态，彻底移除 `active_packs`/`extra_tool_names`/`latest_user_text` 三对双向 `@property` 代理（所有权统一归 `AgentContext`），并移除 `TurnRunContext` 重复重试计数器；
  - `TurnSpec` 移除 9 个旧布尔开关，统一收口为不可变 `ExecutionProfile`（`MAIN_TURN_PROFILE` / `SUBAGENT_PROFILE`）；消除 `phases/*` 对 `spec.is_subagent` 的控制流特判。
- **模块拆分、导出口收窄与领域纯化（`C69`, `C70`）**：
  - 拆分 6 个超长单文件为职责子包/模块（`hooks/{contracts,pipeline,builtins}`、`phases/{runtime,ingress_route,loop_steps,egress}`、`state.py` + `reconcilers.py` + `kernel.py`、`subagent/{projector,runner,dispatcher}`、`tools/{spec,adapters,registry}`、`event_stream.py` + `tool_batch_types.py` + `tool_batch.py`），并删除原扁平单文件（全 `src/` 单文件 `< 800 LOC`）；
  - 顶层 `tidaltolabs.agent_core.__all__` 从 184 符号收窄至 **74 个核心入口**，辅助实现需从对应子模块导入；
  - 彻底删除 `egress_guards.py` 以及 `output_guard.py` 中 `DEFAULT_BUSINESS_FALLBACK_PROFILE` / `DEFAULT_TECHNICAL_FALLBACK_PROFILE`；其中 `ReplyLanguageExitGateHook`、`is_english_dominant`、`SqlSafetyExitGateHook`、`build_business_fallback_profile`、`build_technical_fallback_profile` 移交 M32（`agent-plugins.egress`）；
  - 全部非 `prompts_zh.py` 运行期默认提示词、工具描述与异常文案改为英文中性，中文文案统一收口至 `DefaultZhPromptCatalog`。
- **高危审批强绑定（P0-3）**：
  - `RiskApprovalBeforeToolHook` 删除 `approval_` request_id 通配符放行，强制校验 `toolName` 与 `hmac.compare_digest(argumentsHash)`；`ToolRegistry.dispatch` 对未持有效一次性令牌的 `require_approval` 工具默认 Fail-Closed 返回 `TOOL_APPROVAL_REQUIRED` 并写入 `status="blocked"` 审计。

### 新增
- 新增 `prompts.py`（`PromptCatalog`、`DefaultEnPromptCatalog`、`DEFAULT_PROMPT_CATALOG`）与 `prompts_zh.py`（`DefaultZhPromptCatalog`、`LEGACY_MICRO_COMPACT_MARKERS`），并在 `AgentRuntimeApp`、`LoopConfig`、`ContextGovernance`、`DecisionPipeline`、`SubagentRunner` 等全链路透传 `prompt_catalog`。
- 新增 `TurnUsageState`、`EmittedResourceTracker`、`CompactionState`、`ToolVisibilityState`、`RetryState`、`ExecutionProfile`（`MAIN_TURN_PROFILE`/`SUBAGENT_PROFILE`）。
- 新增 `extract_message_text`（覆盖 `text`/`tool_call`/`tool_result`/`artifact_ref`，跳过 `thinking`/`redacted_thinking`）并从顶层导出。
- `AgentContext` 新增受控一次性审批账本（`grant_tool_approval`/`consume_tool_approval`/`revoke_tool_approval`）与 `compute_tool_args_hash`；`HitlResolution.__post_init__` 强制归一化 `cancel`/`revise` 与 `approved=False`。
- `ToolSpec`/`@local_tool` 新增 `scope_key`、`scope_key_resolver`、`resolve_scope_key` 与 `timeout_sec`；`LoopConfig` 新增 `default_tool_timeout_sec=60.0`；`ToolRegistry` 新增 `version`。
- `event_stream.py` 提供 `make_queue_sink` 与 `iter_coro_with_event_sink`；`TurnFinalizeOutcome` 新增 `finish_reason_override`；`SubagentResult` 新增 `llm_calls`；`SubagentFrameProjector` 新增 `close_open_steps`。
- 拆分 `tests/test_m02_true_lt_and_hardening.py` 为 4 个职责测试文件，新增 `tests/conftest.py` 与 `tests/test_m30_p0_p1_hardening.py`（含 PEP 420、LOC、`__all__` 与零运行期中文 AST 门禁）。

### 修复
- **P0-1**：替换 `compaction.py` 与 `tool_batch.py` 文本提取点为 `extract_message_text`，`_fallback_summary` 正确区隔 `user`/`assistant`/`tool` 角色标签。
- **P0-2**：`scope_key` / `scope_key_resolver` 全链路贯通 `before_tool`/`after_tool` 与 `WorkingMemoryToolHook`，`check_scope_tripped` 补齐 `.strip()` 归一化。
- **P0-3**：零 Hook 默认 Fail-Closed 拦截高危工具；`ToolBatchExecutor` 在 `finally` 撤销未消费审批令牌；统一 7 类 Hook `order`/`failure_policy` 契约，默认序为 `BeforeTool` `SchemaValidate(10) < WorkingMemory(20) < RiskApproval(30)`、`AfterTool` `WorkingMemory(10) < ToolResultBudget(20) < ProgressiveDisclosure(30)`；`BeforeTool`/`AfterTool` 挂载 `event_sink` 实时吐帧；`emit_audit_event` 隔离单监听器非 `CancelledError` 异常。
- **子代理 5 项修复**：`finally` 合并子代理用量至父 `TurnUsageState`；`asyncio.wait_for` 仅包消费流协程并在超时后闭合未结 `subagent_step`；`preserve_tool_prefix=True` 自动继承父系统前缀且不锁死渐进披露工具集；升级递归 `_safe_deepcopy` 并透传 `async_task_created`；`PolymorphicSubtaskDispatcher` 自定义 handler 隔离子上下文、超时、异常并在 `finally` 防双算合并用量。
- **P1/P2 收口**：修复 `ToolBatchExecutor.execute_step` 正常路径漏写 `outcome_box.append(outcome)`；修复 `micro_compact_messages(keep=0)` `-0` 切片与双语历史标记去重；`ensure_tool_call_pairing` 原地复用保幂等/保留 `metadata`/合成空 `call_id`；`CompactionOutcome.llm_failed` 激活真 Tier 2 熔断锁；4 级 `enforce_overflow_guard` 硬保底与自适应第 3 级缩短（既守 `hard_limit_tokens` 又保留 `tool_call` 对）；并发批早退 `_commit_executed_siblings` 保留真实兄弟结果及三处取消探测；`McpToolAdapter` 唯一递增 RPC `id`、多行 SSE 聚合与严格 `id` 不匹配抛 `MCP_RPC_ID_MISMATCH`；`OutputSurfaceGuard` `re.sub` 安全字面量替换；`IntentGuardHook` 快通仍检 `prompt_injection`；`AgentRuntimeApp` 自动刷新 `ToolGraph` 与 `register_mode` 原子校验既有工具；`ExitGate` `_append_retry_nudge` 避免 `[user,user]` 与 `assistant("")`；`search_tools` `producers` 改遍历 `extract_consumed_entities`；`terminal_phase_override="parked_hitl"` 对齐 `done.finishReason="hitl_paused"`。

## [1.0.0] - 2026-12-19

- **正式版 GA 发布**：基于 `v1.0.0-rc.3` 稳定基线正式升版至 `1.0.0`（PyPI `1.0.0`），内部依赖下界统一为 `>=1.0.0,<2.0`，保留 `ToolBatchExecutor` 批量落库与 `CancelledError` shield 护栏。

## [1.0.0-rc.3] - 2026-12-19

- 修复 `ToolBatchExecutor.execute_step` 批内逐条调用 `persist([tool_msg], "tool_results")` 的问题：改为聚合 `pending_tool_msgs` 在批次末尾及全部早退分支（`hitl_denied`/`pause_hitl`/`abort_loop`/异常）前统一单次落库，确保下游批量 `upsert_tool_results` 真正生效。
- 收紧 `httpx>=0.27,<1.0`；全 8 仓锁步对齐 `v1.0.0-rc.3`（PyPI `1.0.0rc3`）。

## [1.0.0-rc.2] - 2026-12-19

- `SubagentRunner.__init__` 新增 `loop_config: LoopConfig | None = None` 参数，支持完整透传并发分组、思考降级、独白控制等配置且不被旧独立参数默认值覆写。
- 同步内部依赖下界至 `>=1.0.0rc2,<2.0`。

## [1.0.0-rc.1] - 2026-12-18

- 内部 `tidaltolabs-agent-protocol` / `tidaltolabs-agent-llm` 依赖收紧至 `>=1.0.0rc1,<2.0`（附带主版本上界）；
- 全生态进入 `v1.0.0-rc.1` 公开 API 冻结期（`1.0.0rc1`）。

## [1.0.0-beta.12] - 2026-12-18

### 新增与优化
- **`GuardAllow.system_prefix_append` 与 Hook 增量拼接**：`DecisionPipeline.run_pre_turn_guards` 与 `RoutePhaseHandler` 支持按 Hook `order` 以 `"\n\n"` 拼接附加提示词并叠加以后的基础 `system_prefix`（同时兼容 `PreTurnGuardHook` 对 `ctx.metadata["system_prefix_override"]` 的增量修改）；
- **`AgentRuntimeApp` 无默认 `llm` 与类型契约对齐**：`AgentRuntimeApp.__init__` 支持 `llm: Any | None = None`，缺省时抛 `CoreError("LLM_NOT_CONFIGURED")`、`aclose()` 安全跳过 `self.llm is None`、`on_context_created` 支持同步与异步回调；`AgentContext.llm` 与 `maybe_compact_history` 放宽兼容 `SupportsJudgmentRouter`；
- 对齐 `tidaltolabs-agent-protocol` / `tidaltolabs-agent-llm` 依赖下界至 `>=1.0.0b12`，全生态锁步升版至 `1.0.0b12`。

## [1.0.0-beta.11] - 2026-12-17

### 新增与优化
- **`AgentRuntimeApp.create_context()` / `run_turn()` per-turn 透传与动态预算**：支持按轮次注入 `llm`、`system_prompt_override`、`context_window`、`micro_compact_trigger_tokens`、`overflow_hard_limit_tokens` 与 `on_context_created`，统一构造 `TurnSpec` 走 `kernel.stream_spec()`；
- **`system_prefix_override` 正式接线**：`RoutePhaseHandler` 明确系统提示词三级优先级 `TurnSpec.system_prompt_override > ctx.metadata["system_prefix_override"] > ModeSpec 默认解析`；
- **内置 Hook 扩展点补齐**：`ReplyLanguageExitGateHook` 新增 `on_enforced`（并从顶层导出 `LanguageEnforcedCallback`）与 `fallback_on_exception`；`SchemaValidateAndRepairHook` 支持 `post_repair_validator` 直接返回 `BeforeToolVerdict`；
- 对齐 `tidaltolabs-agent-protocol` / `tidaltolabs-agent-llm` 依赖下界至 `>=1.0.0b11`，全生态锁步升版至 `1.0.0b11`。

## [1.0.0-beta.10] - 2026-12-17

### 版本同步
- 依 `TidaltoLabs/agent-kit` 全生态严格锁步发版纪律，将 `tidaltolabs-agent-protocol` 与 `tidaltolabs-agent-llm` 依赖下界对齐至 `>=1.0.0b10`，随 `v1.0.0-beta.10`（PEP 440 `1.0.0b10`）统一升版。

## [1.0.0-beta.9] - 2026-12-17

### 版本同步
- 依 `TidaltoLabs/agent-kit` 全生态严格锁步发版纪律，将 `tidaltolabs-agent-protocol` 与 `tidaltolabs-agent-llm` 依赖下界对齐至 `>=1.0.0b9`，随 `v1.0.0-beta.9` 统一升版。

## [1.0.0-beta.8] - 2026-12-15

### 新增与加固
- **Depth=0/1 子代理步骤同构实时透传（`subagent.py`）**：`SubagentFrameProjector` 在处理子代理 `step_start` 与 `step_end` 时，同步透传并增量保留 `stepIndex`、`phase`、`category` 与 `resultSummary` 至父流 `subagent_step` 事件，并与全仓 `1.0.0b8` 锁步对齐。

## [1.0.0-beta.7] - 2026-12-14

### 新增与增强
- **零内存文件产物契约（`app.py`）**：`ArtifactResult` 保持前 4 字段顺序完全向后兼容，支持 `content: bytes` 与 `file_path: Path`（及 `delete_source_after_save`）严格互斥（`b""` 视为有效字节内容），新增 `is_file_backed` 属性；
- **异步任务去重与终态覆写接缝（`context.py` / `hooks.py` / `phases.py`）**：`AgentContext` 新增 `emitted_task_uids` 由 `next_frame` 自动登记并在 `emit_finalizers_and_done` 去重；`TurnFinalizeOutcome` 新增 `terminal_phase_override` 经 `validate_transition` 校验后支持终态钩子合法覆写至 `parked_hitl` 等协议终态。

## [1.0.0-beta.6] - 2026-12-14

### 破坏性清理与 RC API 冻结准备
- **强类型 `AgentContext` 收口 17 项魔法键（`C34`/`C35`）**：
  - `AgentContext` 新增 `turn_id`、`latest_user_text`、`active_mode`、`active_packs`、`extra_tool_names`、`executed_tool_steps`、`emitted_chart_ids`、`emitted_artifact_ids`、`seen_tool_result_hashes`、`hitl_approval_consumed`、`pack_router_scores`、`pack_router_fallback`、`dispatch_payload_store`、`is_cancelled_fn` 与统一 `await ctx.is_cancelled()`；
  - `TurnSpec` 新增 `micro_compact_trigger_tokens`、`overflow_hard_limit_tokens`、`annotate_tool_graph`；`TurnState` 彻底取消 `sync_packs_and_extra_metadata()` 双轨合并及旧 `metadata`/`extras` 魔法键读取；
  - `ContextBudgetReconciler` 改调 `LlmRouter.resolve_context_window()`（消除 `_slot_overrides` 穿透）并遵守 `ModeSpec.context_window_budget`；`SubagentRunner` 改调 `llm.list_slots()` 并在 `delegate_subtask`/`SubagentRunner.run` 强制校验 `mode.allow_subagent`。
- **水平触发调谐升级与瞬态尾注（`C36`/`C37`/`C38`）**：
  - `StateReconciler` 显式声明 `name`、`order`、`failure_policy` 并导出 `RECONCILER_ORDER_*` 标准槽位常量；支持 `ReconcileResult.requeue=True` 二趟收敛（受 `LoopConfig.max_reconcile_passes=2` 约束）；
  - 新增 `TurnState.ephemeral_tail_messages` 投影尾注通道，`BudgetNudgeReconciler` 用完即消、零历史残留；
  - 新增 `DispatchPayloadStore` 协议与线程/协程安全 `InMemoryDispatchPayloadStore`（TTL + LRU 上限）。
- **Decision 1A 与 Public API 彻底清洗（`C40`）**：
  - 彻底删除 `engine.py` 与 `AgentLoopEngine`、`ReconcileLoopKernel._make_frame`、`AuditHook`/`ToolRegistry.set_audit_hook`、`compaction.py` 0.x `dict` 兼容分支、`validation.pick_repaired_tool_call`、`__malformed_arguments__`、全部 `_` 私有导出与 `TurnState.compaction_helped_last`；
  - `ToolRegistry.add_audit_listener` 支持具名 `key` 幂等覆盖；修复 `ToolBatchExecutor` 短路审计经 `TextSanitizer` 脱敏并消除 `# type: ignore`；统一 `telemetry` 键名为 `camelCase`；`ModeSpec` 补齐 `description`。

## [1.0.0-beta.5] - 2026-12-14

### 新增与加固
- **Subagent 静态前缀 KV 缓存复用与防递归守卫（`subagent.py` / `kernel.py` / `phases.py`）**：
  - `TurnSpec` 新增 `initial_user_suffix_blocks: tuple[str, ...] = ()`，由 `RoutePhaseHandler` 并入首轮 `user` 尾部，确保 `run_turn_routers=False` 的子代理也能承载易变指令与上下文而不污染 `system[0]`；
  - `SubagentSpec` 新增 `static_system_prefix`、`user_context_blocks`、`preserve_tool_prefix`（对齐主循环 `active_packs`/`extra_tool_names` 与 `ToolGraph` 注解，通过每任务隔离挂载的 `_SubagentRecursionGuardHook` 拦截 `SUBAGENT_RECURSION_FORBIDDEN`）与 `artifact_collectors`；
  - 新增 `SubagentArtifactCollector` 协议与 `SubagentResult.artifacts`（支持单收集器异常隔离、并发隔离并经 `PolymorphicSubtaskDispatcher.build_tool` 与 `AgentRuntimeApp.register_subagent_tool` 透传）；
- **内核克隆与轮次隔离原语（`kernel.py` / `hooks.py`）**：
  - 新增 `DecisionPipeline.clone()` 与 `ReconcileLoopKernel.with_pipeline(pipeline)`（完整继承注册表、配置、`ToolGraph`、跃迁监听器与自定义协调器）；
  - `ReconcileLoopKernel.stream_spec` 按轮次注入并还原 `ctx.extras["_turn_id"]`，供下游钩子实现轮次级状态隔离。

## [1.0.0-beta.4] - 2026-12-13

### 新增与加固
- **80K KV 前缀缓存保护与窗口推断**：`CompactionConfig` 新增 `enable_tier1_pruning` / `enable_tier2_summary`，`ContextBudgetReconciler` 严格守护 0～80K 区间不破坏 vLLM 前缀缓存、修复未知/显式小窗口推断并引入 `tier2_compaction_failed` 单轮防抖锁；
- **多轮 HITL 与异步派发安全隔离（C17/C18）**：`HitlResolution` 新增 `action` / `custom_input`（`cancel` 强制 `approved=False`），`RoutePhaseHandler` 注入多轮修订提示；`RouteDispatchAsync` 新增公开 `summary_payload` 字段并与 `AgentRuntimeApp` 进程内暂存通道配合，确保受保护敏感字段绝不经 SSE 外泄；
- **LT 控制平面与子代理修复**：`TurnSummary` 透传终态 `phase`/`transitions`/`compacted_layers`；`ExitGate`/`Synthesis` 统一 `iter_with_sink`；`RuleAndDecisionGuardHook` 规范上报 `"rule"` 与保留前序 `enriched_signals`；`SubagentRunner` 继承 `_is_cancelled`、透传 `"warn"` 并支持 `emit_phase_changed`。

## [1.0.0-beta.3] - 2026-12-13

### 发布与工程基线
- 核心依赖升级对齐 `tidaltolabs-agent-protocol>=1.0.0b3` 与 `tidaltolabs-agent-llm>=1.0.0b3`，随全生态统一发布 `v1.0.0-beta.3`（PEP 440 `1.0.0b3`），内核逻辑与 `v1.0.0-beta.2` 保持一致；
- CI `release.yml` 将 PyPI OIDC `attestations` 从 `false` 恢复为 `true`（消除 `Loss of provenance`），并为 wheel 隔离烟雾测试增加 `--refresh`。

## [1.0.0-beta.2] - 2026-12-13

### 架构升级与可靠性/安全修复
- 核心依赖升级对齐 `tidaltolabs-agent-protocol>=1.0.0b2` 与 `tidaltolabs-agent-llm>=1.0.0b2`；
- **12 态真 Level-Triggered 状态机内核重构（`kernel.py` / `phases.py` / `tool_batch.py`）**：
  - 将原过程式循环改造为 8 个显式非终态 `PhaseHandler`（`IngressPhaseHandler`、`RoutePhaseHandler`、`ReconcilePhaseHandler`、`CallLlmPhaseHandler`、`ActToolsPhaseHandler`、`ExitGatePhaseHandler`、`SynthesisPhaseHandler`、`FinalizePhaseHandler`，覆盖含 `done`/`failed`/`cancelled`/`parked_hitl` 4 个终态在内的完整 12 态图），严格按 `ALLOWED_TRANSITIONS` 验证每步状态跃迁并实时向前端发射第 19 类 SSE 事件 `phase_changed`；
  - 将 6 类内置 `StateReconciler`（含 `BudgetNudgeReconciler(order=15)`）、统一无工具收口阶段 `synthesis` 与 `ToolBatchExecutor`（`tool_batch.py`：并发信号量限流、幂等/去重/审批拦截、超时取消隔离）解耦落盘，消除 1400 行巨型文件坏味道；
- **边界防护、出口闸与渐进披露加固（`hooks.py` / `disclosure.py` / `output_guard.py` / `egress_guards.py` / `subagent.py` / `app.py`）**：
  - 修复 `DecisionPipeline` 下 `PreTurnGuardHook`/`TurnRouterHook`/`TurnFinalizeHook`/`TurnErrorHook` 在 `fail_closed` 与 `CancelledError` 场景的异常边界与信号继承；
  - 修复 `ProgressiveDisclosureHook` 权限与渐进展开并发一致性；修复 `OutputSurfaceGuard` 脱敏误伤与 `egress_guards` 出口门控超时；`SubagentRunner` 与主代理彻底共享实时 `phase_changed` 与取消信号传递；
  - `AgentRuntimeApp` 新增公开只读查询接口 `list_modes()` 与 `list_capabilities()`，以及动态挂载扩展方法 `register_reconciler()`。

## [1.0.0-beta.1] - 2026-12-13

### 重大架构升级（水平触发内核 + 主从同构）
- 升级依赖 `tidaltolabs-agent-protocol>=1.0.0b1`、`tidaltolabs-agent-llm>=1.0.0b1`；
- **K8s 水平触发同构内核（`kernel.py` / `engine.py` / `app.py`）**：
  - 引入 `TurnSpec`、`TurnState`（挂载 `TurnPhase` 状态机与 `TransitionRecord` 跃迁轨迹）、`StateReconciler`、`ReconcileResult`、`TransitionListener` 与 `ReconcileLoopKernel`；
  - 内置五大水平协调器：`ExternalMessageReconciler(order=10)`、`ToolVisibilityReconciler(order=20)`（脏标记才重算 `openai_tools` 保 KV 缓存）、`ContextBudgetReconciler(order=30)`、`ProtocolPairingReconciler(order=40)`、`ThinkingPolicyReconciler(order=50)`；
  - `done.telemetry` 自动附带终态 `phase` 与全链路 `transitions`；
- **主代理与 Subagent 彻底同构（`subagent.py`）**：
  - 删除 `SubagentRunner` 原有平行手工 ReAct 循环，改为构造 `TurnSpec(is_subagent=True)` 交由同一 `ReconcileLoopKernel` 执行，并经 `SubagentFrameProjector` 实时投影 `subagent_step`；
- **渐进式工具披露与确定性图谱闭环（`tools.py` / `tool_graph.py` / `disclosure.py`）**：
  - 新增 `DisclosureDelta`、`ToolDisclosureEffect`、`ToolGraph`、`build_tool_graph`、`annotate_tool_parameters`、`rank_tools`；
  - 新增 `ToolResultBudgetHook`（SHA-256 同轮去重折叠 + 超长边界裁剪）、`ProgressiveDisclosureHook`、`create_search_tools_spec`、`create_expand_tools_spec` 及 `AgentRuntimeApp.register_progressive_disclosure()`；
- **上下文 4 档预算核算与判断调用收口（`compaction.py` / `hooks.py` / `validation.py` / `egress_guards.py`）**：
  - 新增 `BudgetAccount`（计入 `tools_tokens` 常量偏移）、`decide_budget_tier`、`compaction_helped` 防空转判据与 `apply_active_window_pruning`；
  - `DecisionPipeline` 统一基于 `failure_policy`（`fail_open` / `fail_closed`）执行异常隔离（不吞 `CancelledError`）；
  - 新增 `TimeContextSuffixHook`（KV 友好后缀本周日历对照）；
  - `SchemaValidateAndRepairHook`、`ReplyLanguageExitGateHook` 与 `ContextGovernance.maybe_compact_history` 统一切换至 `agent_llm.run_judgment` 执行有界判断。

## [0.8.0] - 2026-12-13

### 新增与优化
- 升级依赖 `tidaltolabs-agent-protocol>=0.5.1`；
- **全生命周期扩展抽象（`hooks.py` / `engine.py` / `app.py`）**：
  - 新增第 6 类与第 7 类决策点钩子 `TurnFinalizeHook`（`TurnSummary` / `TurnFinalizeOutcome`）与 `TurnErrorHook`（`TurnErrorOutcome`），覆盖正常完结、早退拦截、HITL 暂停、熔断与取消全出口；`TurnErrorHook` 在 `run_started` 后捕获普通异常（不吞 `asyncio.CancelledError`）并支持统一错误帧映射；
  - `LoopConfig` 新增 `step_options_resolver`（`StepOptionsContext` / `StepLlmDirective`，支持按步与累计 Token 动态覆盖采样参数与模型槽位）、`step_presentation_resolver`（`StepPresentation`，动态生成 `step_start` 标题/阶段/脱敏入参摘要/隐藏标记）、`budget_nudge_builder`、`on_micro_compacted`（仅在实际触发微压缩折叠时回调以保护未折叠 KV 前缀）、`run_started_extra_builder` 与 `stream_synthesis`（流式收口总结）；
  - 为 `PreTurnGuardHook`、`TurnRouterHook` 与 `TurnFinalizeHook` 挂接实时 `ctx.event_sink` 事件透传队列；
- **Subagent 对齐与引擎缺陷修复（`subagent.py` / `engine.py`）**：
  - `SubagentRunner` 同步接入 `step_options_resolver`、`step_presentation_resolver`、`enforce_overflow_guard(..., ensure_pairing=True)`，并在 `subagent_step` 补充 `toolName`、`argsSummary`、`latencyMs`、`ok`、`errorCode`；
  - 修复 `AfterToolOutcome.guidance_note` 在主循环中被静默丢弃的问题（自动拼入工具 Observation）；
  - 修复 `_normalize_tool_args()` 遇到损坏或非对象 JSON 字符串时静默吞成 `{}` 的问题，改为保留 `{"_raw": raw_args}` 以与 `SchemaValidateAndRepairHook` 联动校验。

## [0.7.0] - 2026-12-13

### 新增与优化
- 升级依赖 `tidaltolabs-agent-protocol>=0.5.0`、`tidaltolabs-agent-llm>=0.3.0`，新增可选依赖 `[validation]`（`jsonschema>=4.23`）；
- **执行引擎原生增强（`AgentLoopEngine` / `AgentRuntimeApp`）**：支持 `initial_packs` / `refresh_tools`（`AfterToolOutcome.refresh_tools`）渐进式工具披露与未刷新时 KV 缓存前缀锁定、`before_step` 步间外部消息注入、`on_step_persisted` 步级落库回调（严格先落库 `assistant_tool_calls` 后进 `before_tool`/HITL），以及取消或熔断时为同批未执行调用补齐配对占位；
- **协议配对守卫与超窗保护（`compaction.py`）**：新增原生 `LlmMessage` 级 `ensure_tool_call_pairing()`（合并唯一首部 `system`、收拢配对 `tool_result`、丢弃孤儿、补齐缺项占位），修复 `enforce_overflow_guard()` 保留 `tool_call` blocks 并提供 `ensure_pairing` 开关；
- **声明式 System 1 路由与终端展示契约**：新增 `DeclarativePackRouterHook`（`DecisionQuestion(type="noul")` 打分排序、HITL 续跑跳过、100% Fail-Open 兜底）；`ToolSpec` / `local_tool` 新增 `display_title`、`hidden_in_ui` 与 `is_meta` 并在 `step_start` 中透传；
- **生产安全与质量守卫**：`sanitizer.py` 新增 `strip_tag_characters`、`sanitize_untrusted_line` 与 `fenced_block` 防 Prompt Injection 围栏；新增 `validation.py`（`SchemaValidateAndRepairHook` 支持 `jsonschema`/纯标准库双路径校验与窄范围无历史侧路修复）；新增 `egress_guards.py`（`ReplyLanguageExitGateHook` 与 `UnfinishedTenseExitGateHook`）。

## [0.6.0] - 2026-12-11

### 新增与优化
- **新增通用输出守卫与防外溢兜底模块（`output_guard.py`）**：
  - `DraftInspection` / `OutputRetryPolicy`：支持参数化开关（`enabled`、`max_retries`）识别空输出、未闭合工具调用标签（`<tool_call>`/`<function=`）与误输出的内部推理草稿（`[本轮执行摘要]`/`内部推理记录`/`非最终输出`），生成带取证状态区分的精准纠偏指令；
  - `OutputSurfaceGuard`：支持可配置的 CoT 过渡前言剥离（`strip_cot_preamble`）、首行草稿标签清除、按模式替换内部工具/技术名词以及 `strip_dangling_placeholders()` 悬空占位符清理；
  - `ModeFallbackProfile` / `StructuredFallbackBuilder`（内置 `DEFAULT_BUSINESS_FALLBACK_PROFILE` 与 `DEFAULT_TECHNICAL_FALLBACK_PROFILE`）：在 Loop 步数耗尽、熔断中断或收口总结 LLM 失败时，构建结合真实进展与受阻原因的收口总结指令及双模式防技术术语外溢兜底文本；
- **执行引擎、Hook 与 Subagent 原生接线**：
  - `LoopConfig` 新增 `output_retry_policy`、`surface_guard`、`fallback_builder`；`AgentLoopEngine` 与 `SubagentRunner` 支持内部草稿拦截重试、Step 5 总结调用异常保护与自动降级兜底；
  - `OutputSanitizerExitGateHook` 新增可选 `retry_policy` 与 `surface_guard`，支持在 `PreExitGateHook` 链路直接拦回内部草稿并清洗输出表面；
  - 顶层 `__init__.py` 完整导出 `contains_word_boundary_hint` 及全部 `output_guard` 组件（移除跨包访问私有符号需求）。

## [0.5.0] - 2026-12-11

### 新增与优化
- 升级依赖 `tidaltolabs-agent-protocol>=0.4.0`（支持 18 类标准 SSE v1 事件）；
- **工具并发分组限流**：`ToolSpec` / `@local_tool` 新增 `concurrency_group`，`LoopConfig` 新增 `concurrency_limits` 与 `max_parallel_tools`，支持单步多只读工具内按连接池/资源组（如 `{"db_session": 1}`）精准排队串行而其他组并行执行；
- **工具后置 Hook 增强接缝**：`AfterToolOutcome` 新增 `step_retries`、`step_status_override`（支持 `"warn"` 软告警）、`result_summary`、`masked`、`max_observation_chars` 与 `pause_hitl` / `pause_finish_reason`（支持工具执行后即时触发 `disambiguation_required` 暂停）；
- **开放交付物与子代理溯源上下文**：`AgentContext` 新增 `emit_custom_artifact()`、`parent_step_id`、`subagent_id`，`SubagentRunner` 派生子上下文自动注入父步骤链路；
- **全路径结构化工具审计**：新增 `ToolAuditEvent` 与 `ToolRegistry.add_audit_listener()`，`dispatch()` 在 `TOOL_NOT_FOUND`、`CROSS_MODE_TOOL_FORBIDDEN`、`TOOL_ACCESS_DENIED`、`TOOL_RISK_DENIED` 与正常执行全路径自动脱敏触发审计事件。

## [0.4.0] - 2026-12-11

### 新增与优化
- 升级依赖 `tidaltolabs-agent-protocol>=0.3.0`，`AgentLoopEngine._make_frame` 改用零往返 `build_sse_frame()`；
- `AgentLoopEngine` 新增只读幂等工具并发批次调度（隔离拷贝上下文实时汇流 + 按原序后检）、`ThinkingDowngradePolicy` 思考渐进降级、`thinking_delta(done=true, elapsedMs=...)` 收口帧、畸形工具参数容错归一化、空响应轻量重试 `max_empty_retries`、`reset_monologue_before_tool_calls` 与 `circuit_breaker` + `reasonDetail` 熔断透传；
- `ToolSpec` / `local_tool` 新增 `concurrency_safe` 与 `is_concurrency_safe`；`McpToolAdapter` 补全 `initialize` + `notifications/initialized` 握手（兼容无状态 MCP 端点）与 HTTP 404/410 会话过期自动重握手重放；
- `IntentGuardHook` 导出 `contains_word_boundary_hint`，并新增 `extra_questions` 与 `conflict_arbitrator` 冲突仲裁回调；
- `SubagentRunner` 新增 `tc_idx` 唯一 `step_id` 与可选 `pipeline` 前后检闭环，新增并导出 `PolymorphicSubtaskDispatcher`。

## [0.3.0] - 2026-12-11

### 新增与优化
- 升级依赖 `tidaltolabs-agent-protocol>=0.2.0`（支持 17 类标准 SSE v1 事件）；
- `ReadOnlyPolicy` 补齐中缀写动词拦截（默认阻断 `delete|drop|alter|insert|upsert|trigger|restart|modify|write|edit|revoke` 并兼容合法审计动词），`ToolRegistry` 新增 `list_tools_by_stage()` 与未知工具 `difflib` + 分词近似候选纠错提示 `suggest_tool_names()`；
- `IntentGuardHook` 升级为三段式前置护栏：支持 `fast_allow_hints` 词边界零耗时快通、`cross_mode_hints` 跨模式引导及 `llm_fallback` 兜底（100% Fail-Open）；
- `SubagentRunner` 新增协作取消回调 `is_cancelled`、`timeout_sec` 整体超时保护、`SubagentResult.usage` Token 累计与 System 1 低质健康度 Fail-Open 回退全量；
- `AgentLoopEngine.stream_turn` 新增协作取消回调 `is_cancelled`，并在 `PreExitGateHook` 改写已流式正文或触发返工重试时自动发射 `content_reset` 事件。

## [0.2.0] - 2026-12-11

### 新增与优化
- 升级 `TextSanitizer`：补充 PEM 私钥、Basic 认证头、裸 JWT、企业 Webhook（钉钉/企微/Slack/飞书）、JSON 密钥字段规则，支持敏感键整值脱敏（豁免 `ref_token`/`prompt_tokens`/`cached_tokens` 等计数键）及嵌套深度/容器元素数限幅；
- 升级 `ContextGovernance` 与新增导出 `micro_compact_messages()`：同时兼容 `LlmMessage` 与 OpenAI `dict` 消息序列，补全 Layer 3 非系统消息兜底压窄；
- `LoopWorkingMemory` 新增 `key_normalizer`、`reset_scope()` 与 `clear_failed_signature()` 扩展钩子；依赖同步升级至 `tidaltolabs-agent-llm>=0.2.0`。

## [0.1.0] - 2026-12-10

### 新增
- 初始化 `tidaltolabs-agent-core`，落地 System 0 / 1 / 2 三层控制平面骨架；
- 交付扩展点（`Capability` / `ModeSpec` / 四级 `ToolRiskPolicy` / `ToolRegistry` / Local & MCP & HTTP `ToolAdapter`）、五大决策点 Hook 责任链（含内置 `IntentGuardHook` / `WorkingMemoryToolHook` / `RiskApprovalBeforeToolHook` / `OutputSanitizerExitGateHook`）与执行点引擎（`AgentLoopEngine` / `SubagentRunner` / `ContextGovernance` / `AgentRuntimeApp`）。
