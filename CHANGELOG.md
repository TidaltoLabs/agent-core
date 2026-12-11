# CHANGELOG

## [0.2.0] - 2026-12-11

### 新增与优化
- 升级 `TextSanitizer`：补充 PEM 私钥、Basic 认证头、裸 JWT、企业 Webhook（钉钉/企微/Slack/飞书）、JSON 密钥字段规则，支持敏感键整值脱敏（豁免 `ref_token`/`prompt_tokens`/`cached_tokens` 等计数键）及嵌套深度/容器元素数限幅；
- 升级 `ContextGovernance` 与新增导出 `micro_compact_messages()`：同时兼容 `LlmMessage` 与 OpenAI `dict` 消息序列，补全 Layer 3 非系统消息兜底压窄；
- `LoopWorkingMemory` 新增 `key_normalizer`、`reset_scope()` 与 `clear_failed_signature()` 扩展钩子；依赖同步升级至 `tidaltolabs-agent-llm>=0.2.0`。

## [0.1.0] - 2026-12-10

### 新增
- 初始化 `tidaltolabs-agent-core`，落地 System 0 / 1 / 2 三层控制平面骨架；
- 交付扩展点（`Capability` / `ModeSpec` / 四级 `ToolRiskPolicy` / `ToolRegistry` / Local & MCP & HTTP `ToolAdapter`）、五大决策点 Hook 责任链（含内置 `IntentGuardHook` / `WorkingMemoryToolHook` / `RiskApprovalBeforeToolHook` / `OutputSanitizerExitGateHook`）与执行点引擎（`AgentLoopEngine` / `SubagentRunner` / `ContextGovernance` / `AgentRuntimeApp`）。
