# tidaltolabs-agent-core

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

`TidaltoLabs/agent-kit` 的 **L1 水平触发控制平面与核心执行引擎**（PEP 420 原生命名空间包 `tidaltolabs.agent_core`，当前基准版本 `1.0.0b8`）。

提供 **12 态强约束 `ReconcileLoopKernel`**（零 `AgentLoopEngine` 历史包袱）、可重收敛的声明式 `StateReconciler` 调谐框架、7 类 `DecisionPipeline` 钩子、工具发现与渐进披露、`LoopWorkingMemory` 熔断器、四档上下文预算与 80K KV 前缀保护、输出出口门禁、以及支持 KV Prefix 复用的主从同构 `SubagentRunner` / `PolymorphicSubtaskDispatcher`。严禁耦合具体 Web 框架、ORM 或云厂商存储。

## 水平触发内核（ReconcileLoopKernel）总览

```mermaid
flowchart LR
    Ing["ingress: 前置卫士 PreTurnGuard"] --> Rt["route: 路由器 TurnRouter"]
    Rt -- "RouteDirectAnswer / RouteDispatchAsync / RouteHitlPause" --> Fin["finalize -> done / parked_hitl"]
    Rt -- "RouteContinue" --> Rec["reconcile: StateReconciler 多趟收敛"]
    Rec --> Call["call_llm: 流式推理 (附带 ephemeral_tail_messages)"]
    Call -- "有 ToolCall" --> Act["act_tools: ToolBatchExecutor 并发/串行执行"]
    Act -- "PauseHitl / Abort" --> Fin
    Act -- "继续调谐" --> Rec
    Call -- "无 ToolCall" --> Exit["exit_gate: ExitGate 语言/将来时/脱敏审查"]
    Exit -- "ExitForceContinue" --> Rec
    Exit -- "ExitAccept / 预算耗尽" --> Syn["synthesis: 综合收尾/结构化降级"] --> Fin
```

## 安装

当前总仓统一预发布基准为 **`1.0.0b8`**（要求 Python `>=3.11`）：

```bash
# uv（推荐）
uv add --prerelease=allow "tidaltolabs-agent-core==1.0.0b8"

# 包含 jsonschema 增强参数校验
uv add --prerelease=allow "tidaltolabs-agent-core[validation]==1.0.0b8"
```

## 快速上手

```python
import asyncio
from tidaltolabs.agent_llm import LlmRouter
from tidaltolabs.agent_core import (
    AgentRuntimeApp,
    ModeSpec,
    ToolResult,
    TurnInput,
    local_tool,
)

@local_tool(
    name="get_metric",
    description="按指标编码查询最新数值",
    parameters_schema={
        "type": "object",
        "required": ["code"],
        "properties": {"code": {"type": "string"}},
    },
    modes=("analyst",),
)
async def get_metric(args: dict, ctx) -> ToolResult:
    return ToolResult(ok=True, text=f"指标 {args['code']} 当前值为 1024")

async def main() -> None:
    router = LlmRouter.from_dict(...)  # 参见 agent-llm 配置说明
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="analyst", system_prompt="你是严谨的数据分析助手。"))
    app.register_tool(get_metric)

    async for frame in app.run_turn(
        TurnInput(message="帮我查一下 revenue_q4", mode="analyst"),
        user_id="u_1",
        conversation_uid="conv_1",
    ):
        print(frame.seq, frame.event, frame.payload)

    await app.aclose()
```

## 核心架构特性（`1.0.0b8` 基准）

- **12 态表驱动与双趟重收敛**：`ReconcileLoopKernel` 消费 `agent_protocol.ALLOWED_TRANSITIONS`，每次阶段变化实时发射 `phase_changed` 帧；`StateReconciler` 声明显式 `name` / `order` / `failure_policy`，支持 `ReconcileResult(requeue=True)`（受 `LoopConfig.max_reconcile_passes = 2` 防死循环上限保护）。
- **瞬态尾部投影（`ephemeral_tail_messages`）**：`BudgetNudgeReconciler` 的预算提示等瞬态信号写入每步清空的 `state.ephemeral_tail_messages`，仅在发往 LLM 瞬间拼接，**零持久历史污染**。
- **80K KV Cache 保护 + 四档压缩**：`ContextBudgetReconciler` 计入工具 Schema Token 常量偏移，默认微压缩门槛 `micro_compact_trigger_tokens = 80000`，滚动摘要触发 `history_compact_trigger_tokens = 64000` 并含 Tier 2 故障单轮防抖锁。
- **主从同构与 KV 前缀复用**：`SubagentSpec(preserve_tool_prefix=True)` 保留与主循环一致的工具前缀并通过前置 Hook 拦截嵌套委托（`SUBAGENT_RECURSION_FORBIDDEN`），白嫖推理引擎前缀缓存；支持 `SubagentFrameProjector` 透传 `step_index`/`phase`/`category`/`result_summary`。
- **异步分发敏感字段隔离**：`RouteDispatchAsync` 的完整 `payload` 存入可替换的 `DispatchPayloadStore`（默认内存 `InMemoryDispatchPayloadStore`，生产可挂 `agent-runtime` Redis 存储），SSE 仅透传脱敏 `summary_payload`。

## 文档导航

| 文档 | 内容摘要 | 适用读者 |
|---|---|---|
| [使用指南](docs/guide.md) | App 编排、12 态 Reconciler 槽位、7 类钩子生命周期、渐进工具披露、预算压实与子代理编排 | Agent 应用架构师与开发者 |
| [完整 API 与参数参考](docs/api-reference.md) | `AgentRuntimeApp`、`ReconcileLoopKernel`、`TurnSpec`、`LoopConfig`、`CompactionConfig`、`Hook`、`SubagentRunner` 与内置安全工具全参数表 | 深度扩展与钩子定制研发 |
| [跨仓对接契约](docs/integration.md) | 与 `agent-protocol`、`agent-llm`、`agent-runtime`、`agent-plugins` 的协作时序与生命周期约定 | 全栈系统集成研发 |

## 本地验证

```bash
uv run --extra dev ruff check .
uv run --extra dev mypy src tests
uv run --extra dev pytest --cov=tidaltolabs.agent_core --cov-fail-under=85 -q
```

## 开源协议

[Apache-2.0](LICENSE)
