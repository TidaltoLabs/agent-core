# tidaltolabs-agent-core

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

`TidaltoLabs/agent-kit` 的 L1 核心控制平面骨架（Python `>=3.10`），基于控制反转（IoC）将复杂生产级 Agent 彻底拆分为 **System 0（控制平面）× System 1（概率决策融合）× System 2（慢思考执行引擎）**：

- **扩展点抽象**：`Capability`（积木能力插件协议）、`ModeSpec`、`ToolRiskPolicy`（含 `StandardRiskPolicy` 四级风险与严格只读 `ReadOnlyPolicy`）、`ToolRegistry` 与三大工具适配器（`LocalToolAdapter` / 完整握手与会话重连 `McpToolAdapter` / `HttpApiToolAdapter`）。
- **决策点抽象（System 0 五大 Hook 责任链）**：`PreTurnGuardHook`、`TurnRouterHook`、`BeforeToolHook`、`AfterToolHook`、`PreExitGateHook`，内置可开箱装配的 `IntentGuardHook`（含冲突仲裁与扩展问题）、`WorkingMemoryToolHook`、`RiskApprovalBeforeToolHook`、`OutputSanitizerExitGateHook`。
- **执行点与上下文治理**：严格锁定 `messages[0]` 与 `tools` 字节前缀的 KV 缓存保鲜机制、三层渐进式上下文压缩（`ContextGovernance`）、`AgentLoopEngine` ReAct 主循环（只读工具并发分批 + `concurrency_group` 连接组限流、`ThinkingDowngradePolicy`、`circuit_breaker` 熔断透传、工具后置 `pause_hitl` 消歧与 `ToolRegistry` 全路径结构化审计 `ToolAuditEvent`）与 `SubagentRunner` / `PolymorphicSubtaskDispatcher`（`max_depth=1` 硬锁、System 1 ToolPack 裁剪及实时 `subagent_step` 流透传）。

## 安装

```bash
pip install tidaltolabs-agent-core
# 或使用 uv
uv add tidaltolabs-agent-core
```

## 快速装配示例

```python
from tidaltolabs.agent_core import (
    AgentRuntimeApp,
    IntentGuardHook,
    ModeSpec,
    OutputSanitizerExitGateHook,
    ReadOnlyPolicy,
    RiskApprovalBeforeToolHook,
    StandardRiskPolicy,
    TurnInput,
    WorkingMemoryToolHook,
)
from tidaltolabs.agent_llm import LlmRouter

router = LlmRouter.from_file("llm.yaml")
app = AgentRuntimeApp(llm=router)

# 1. 注册多业务模式（普通运营 vs 物理锁定只读审计）
app.register_mode(ModeSpec(name="assistant", system_prompt="你是企业智能运营助手。", risk_policy=StandardRiskPolicy()))
app.register_mode(ModeSpec(name="strict_ro", system_prompt="你是严格只读审计助手。", risk_policy=ReadOnlyPolicy()))

# 2. 挂载 System 0 标准控制平面 Hook
app.register_hook(IntentGuardHook())
app.register_hook(RiskApprovalBeforeToolHook())
app.register_hook(WorkingMemoryToolHook())
app.register_hook(OutputSanitizerExitGateHook())

# 3. 一行启用隔离 Subagent（实时吐出 subagent_step 事件）
app.register_subagent_tool(pack_descriptions={"metrics": "业务指标查询", "logs": "系统日志排查"})

# 4. 流式运行单轮对话（产出强类型 SSE v1 事件帧）
async for frame in app.run_turn(TurnInput(message="分析本季度核心指标波动"), user_id=1001, username="alice"):
    print(frame.event, frame.seq)
```

## 本地验证

```bash
uv run --extra dev ruff check .
uv run --extra dev mypy src tests
uv run --extra dev pytest --cov=tidaltolabs.agent_core --cov-fail-under=85 -q
```

## 开源协议

[Apache-2.0](LICENSE)
