# TidaltoLabs Agent Core (`agent-core`)

`TidaltoLabs/agent-kit` 的 L1 核心控制平面骨架，将生产级 Agent 拆解为 **System 0（控制平面）× System 1（概率决策融合）× System 2（慢思考与子代理执行）**：

- **扩展点**：`Capability`、`ModeSpec`、四级 `ToolRiskPolicy`（含内置严格只读 `ReadOnlyPolicy`）、`ToolRegistry` 与 `LocalToolAdapter` / `McpToolAdapter` / `HttpApiToolAdapter`。
- **决策点**：五大标准 Hook 责任链（`PreTurnGuardHook`、`TurnRouterHook`、`BeforeToolHook`、`AfterToolHook`、`PreExitGateHook`），支持与 System 1 `DecisionClient` 无缝融合与 100% Fail-Open。
- **执行点与上下文治理**：KV 前缀保鲜、3 层上下文压缩、`LoopWorkingMemory`（读缓存/失败去重/局部与全局熔断）、`AgentLoopEngine`、`SubagentRunner`（`max_depth=1`）与 `AgentRuntimeApp` 统一装配入口。

## 本地验证

```bash
uv run --extra dev ruff check .
uv run --extra dev mypy src tests
uv run --extra dev pytest --cov -q
```
