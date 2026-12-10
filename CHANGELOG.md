# CHANGELOG

## [0.1.0] - 2026-12-10

### 新增
- 初始化 `tidaltolabs-agent-core`，落地 System 0 / 1 / 2 三层控制平面骨架；
- 交付扩展点（`Capability` / `ModeSpec` / 四级 `ToolRiskPolicy` / `ToolRegistry` / Local & MCP & HTTP `ToolAdapter`）、五大决策点 Hook 责任链（含内置 `IntentGuardHook` / `WorkingMemoryToolHook` / `RiskApprovalBeforeToolHook` / `OutputSanitizerExitGateHook`）与执行点引擎（`AgentLoopEngine` / `SubagentRunner` / `ContextGovernance` / `AgentRuntimeApp`）。
