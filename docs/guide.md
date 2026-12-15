# agent-core 使用指南

本指南介绍 `tidaltolabs-agent-core`（12 态水平触发内核）的核心工作机制、常用扩展点与工程最佳实践。

---

## 1. 应用装配入口（`AgentRuntimeApp`）

`AgentRuntimeApp` 是业务宿主配置模式、工具、钩子、执行器与运行回合的总装类：

1. **注册模式（`register_mode(ModeSpec)`）**：定义不同业务模式（如 `"chat"`、`"analyst"`、`"ops"`）的 `system_prompt`、`access_policy`、`risk_policy`、`model_slots` 与 `default_max_steps`。
2. **注册工具与适配器**：通过 `@local_tool` 装饰函数 + `register_tool()`，或挂载 `LocalToolAdapter` / `McpToolAdapter` / `HttpApiToolAdapter`。
3. **可选注册渐进披露与子代理**：
   - `app.register_progressive_disclosure(pack_descriptions=..., allowed_packs=...)` 自动挂载 `search_tools`、`expand_tool_access`、`ToolResultBudgetHook`、`ProgressiveDisclosureHook` 并构建 `ToolGraph`；
   - `app.register_subagent_tool(pack_descriptions=..., core_packs=('core',))` 注入同构 `delegate_subtask` 工具。
4. **挂载决策钩子与 Reconciler**：`app.register_hook(...)` 自动按接口分类进入 `DecisionPipeline`；`app.register_reconciler(...)` 注册到 `ReconcileLoopKernel`。

---

## 2. 7 大钩子流水线（`DecisionPipeline`）与调谐器（`StateReconciler`）

### 2.1 `DecisionPipeline` 7 类钩子

每类钩子按 `order` 从小到大执行：
1. **`PreTurnGuardHook`（`ingress`）**：返回 `GuardAllow` / `GuardRefuse` / `GuardSuggestMode`；内置 `IntentGuardHook` 支持关键词 + SystemOne 语义双通道判定与冲突仲裁。
2. **`TurnRouterHook`（`route`）**：返回 `RouteContinue` / `RouteDirectAnswer` / `RouteDispatchAsync` / `RouteHitlPause`；内置 `DeclarativePackRouterHook` 与 `TimeContextSuffixHook`。
3. **`BeforeToolHook`（`act_tools` 执行前）**：返回 `ToolProceed`（可带 `override_args`） / `ToolShortCircuitOk` / `ToolShortCircuitErr` / `ToolPauseHitl`；内置 `RiskApprovalBeforeToolHook`、`SchemaValidateAndRepairHook`、`WorkingMemoryToolHook`。
4. **`AfterToolHook`（`act_tools` 执行后）**：返回 `AfterToolOutcome`（控制观察文本截断、附加 SSE 事件、刷新可见工具、`pause_hitl`、中止循环）；内置 `ToolResultBudgetHook`、`ProgressiveDisclosureHook`。
5. **`PreExitGateHook`（`exit_gate`）**：模型停调工具准备结束时审查草稿，返回 `ExitAccept` 或 `ExitForceContinue(nudge_message)`；内置 `UnfinishedTenseExitGateHook`、`ReplyLanguageExitGateHook`、`OutputSanitizerExitGateHook`。
6. **`TurnFinalizeHook`（`finalize`）**：回合收尾改写最终答复文本、打补丁遥测、发射自定义事件或覆盖终态阶段。
7. **`TurnErrorHook`（全局异常捕获）**：将内部异常转化为面向用户的友好 `TurnErrorOutcome`。

### 2.2 水平触发调谐器（`StateReconciler`）与标准槽位顺序

进入每个 `call_llm` 步骤前，`ReconcileLoopKernel` 在 `reconcile` 阶段按 `order` 依次调谐 `TurnState`：

| 标准常量名 | 默认值 | 内置 Reconciler | `failure_policy` | 核心职责 |
|---|---|---|---|---|
| `RECONCILER_ORDER_EXTERNAL_MESSAGES` | `10` | `ExternalMessageReconciler` | `fail_open` | 并入异步到达的外部消息队列 |
| `RECONCILER_ORDER_BUDGET_NUDGE` | `15` | `BudgetNudgeReconciler` | `fail_open` | 剩余步数提示写入瞬态 `ephemeral_tail_messages` |
| `RECONCILER_ORDER_TOOL_VISIBILITY` | `20` | `ToolVisibilityReconciler` | `fail_closed` | 按 `sha1(mode, packs, extra, ...)` 增量重算可见工具 |
| `RECONCILER_ORDER_CONTEXT_BUDGET` | `30` | `ContextBudgetReconciler` | `fail_open` | 估算 `messages + tools` Token 并触发 4 档压实 |
| `RECONCILER_ORDER_THINKING_POLICY` | `40` | `ThinkingPolicyReconciler` | `fail_open` | 按步数与上下文比例决定本步是否开启 Thinking |
| `RECONCILER_ORDER_PROTOCOL_PAIRING` | `50` | `ProtocolPairingReconciler` | `fail_closed` | 补全缺失 `tool_result`、合并系统消息保证协议合法 |
| `RECONCILER_ORDER_CUSTOM_DEFAULT` | `60` | *(宿主自定义默认槽位)* | 自定义 | 若动态修改了上游条件（如解锁 pack），设 `ReconcileResult(requeue=True)` 可触发二趟收敛 |

---

## 3. 上下文预算治理与 KV 前缀保护

`ContextGovernance` 与 `ContextBudgetReconciler` 按 `window`（通过 `llm.resolve_context_window(slot, default=compaction.default_context_window)` 解析，严禁读私有属性）划分四档：
- **Tier 0（`< 35%`）**：正常全量保留；
- **Tier 1（`>= 35%` 或受 `micro_compact_trigger_tokens=80000` 保护）**：在超过 80K 前不抢跑裁剪历史工具前缀以最大化缓存命中；超阈值后折叠早期旧工具结果正文并触发 `on_micro_compacted`；
- **Tier 2（`>= 50%` 或 `history_compact_trigger_tokens=64000`）**：调用 `compactor` 模型生成滚动摘要并保留最近 `keep_recent_history_messages=6` 条（若单次总结异常则置单轮防抖锁 `tier2_compaction_failed`，避免死循环重试）；
- **Tier 3（`>= 85%` 或 `overflow_hard_limit_tokens=111400`）**：紧缩工具窗口与强制安全截断兜底，并在超硬限时发射 `context_compacted` 事件。

---

## 4. `LoopWorkingMemory` 熔断器与去重

- **只读工具缓存在单轮命中**：对 `cacheable=True` 工具按归一化参数指纹缓存结果，防止模型重复执行完全一致的只读查询；
- **双维度连续失败熔断**：
  - 按 `scope_key` 统计连续失败次数（默认 `scope_retry_limit = 3`）及相同错误原因连败（`same_reason_limit = 2`），先发出换路提示 `emit_retry_guidance`，超限后熔断该作用域；
  - 达到 `global_breaker_limit = 5` 或 `max_tripped_scopes = 2` 时强制中止工具循环，转入 `synthesis` 安全收尾。

---

## 5. 主从同构子代理与多态分发器

1. **`SubagentRunner`**：共享 `ReconcileLoopKernel` 主循环逻辑，`max_depth = 1` 严防多层递归爆炸；若开启 `preserve_tool_prefix=True`，子代理保持与主助手完全相同的 `tools` Schema 顺序，而由前置 Hook 对嵌套委派返回 `SUBAGENT_RECURSION_FORBIDDEN`。
2. **`SubagentFrameProjector`**：把子代理内部的 `step_start` / `step_end` 实时投影为主流的 `subagent_step` 事件（原样透传 `step_index`、`phase`、`category`、`result_summary`），也可通过 `SubagentArtifactCollector` 在子代理结束后回流结构化产物给主上下文。
3. **`PolymorphicSubtaskDispatcher`**：允许按 `subagent_type` 注册不同的 `SubagentSpec` 或纯代码 `SubtaskCustomHandler`，统一暴露单一 `dispatch_subtask` 工具入口。
