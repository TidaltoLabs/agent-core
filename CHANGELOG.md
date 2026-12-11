# CHANGELOG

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
