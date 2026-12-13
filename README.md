# tidaltolabs-agent-core

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

`TidaltoLabs/agent-kit` 的 L1 核心控制平面与执行内核（Python `>=3.10`）。在 **System 0（控制平面）× System 1（概率决策融合）× System 2（水平触发执行引擎）** 分层基础上，采用 **Kubernetes 水平触发状态协调内核（`ReconcileLoopKernel`）** 驱动主代理与同构子代理，彻底取代脆弱的线性硬编码 ReAct 循环。

## 安装

当前稳定线为 `0.8.0`，`v1.0.0-beta.1` 水平触发同构版已作为 PEP 440 预发布版（`1.0.0b1`）上线 PyPI：

```bash
# 基础安装（v1.0.0-beta.1 预发布版）
pip install "tidaltolabs-agent-core==1.0.0b1"
# 或开启预发布解析
pip install --pre tidaltolabs-agent-core

# 若启用 SchemaValidateAndRepairHook（依赖 jsonschema），请安装 [validation] extra
pip install "tidaltolabs-agent-core[validation]==1.0.0b1"

# uv 项目中添加预发布依赖
uv add --prerelease=allow "tidaltolabs-agent-core[validation]>=1.0.0b1"
```

## 核心架构（`v1.0.0-beta.1`）

### 1. 水平触发状态协调内核（`kernel.py`）与主子代理同构（`subagent.py`）
- **单一执行内核 `ReconcileLoopKernel`**：基于不可变期望规格 **`TurnSpec`** 与当前观测状态 **`TurnState`** 持续收敛推进 11 态强类型生命周期 **`TurnPhase`**（`ingress` → `route` → `reconcile` → `call_llm` → `act_tools` → `exit_gate` → `parked_hitl` → `finalize` → `done` / `failed` / `cancelled`），产出标准 `TransitionRecord` 跃迁记录并写入 `done.telemetry`（`phase` 与 `transitions`）。
- **5 大内置步前状态协调器（`StateReconciler`）**：每次模型调用前在 `reconcile` 阶段按 `order` 顺序自动对齐状态，宿主也可通过 `app.register_reconciler(...)` 注册自定义协调器、`app.add_transition_listener(...)` 订阅跃迁事件：
  1. `ExternalMessageReconciler(order=10)`：排空 `before_step` 外部插话并安全注入对话序列；
  2. `ToolVisibilityReconciler(order=20)`：仅在 `tools_dirty` 时重算可见工具并刷新 KV 锁定 OpenAI Schema（含 `ToolGraph` 依赖提示注解）；
  3. `ContextBudgetReconciler(order=30)`：从 `ModelCapabilityRegistry` 解析上下文窗口，执行高水位微压缩与 4 档位裁剪/防空转检查及硬限无工具降级；
  4. `ProtocolPairingReconciler(order=40)`：强制头部唯一 `system` 与 `tool_call ↔ tool_result` 严格配对修复；
  5. `ThinkingPolicyReconciler(order=50)`：结合轮次深度与上下文水位动态推导 `effective_enable_thinking`。
- **主代理与 Subagent 完全同构**：`AgentLoopEngine` 与 `SubagentRunner` 均不再维护平行循环，而是构造不同作用域的 `TurnSpec` 交由同一 `ReconcileLoopKernel` 驱动；`SubagentFrameProjector` 将子代理生命周期帧实时映射为父流的 `subagent_step` 及图表/自定义产物事件。

### 2. 七大决策点 Hook 与故障隔离（`hooks.py`）
`DecisionPipeline` 统一编排七大扩展决策点，全部 Hook 均按 **`failure_policy: Literal["fail_open", "fail_closed"]`**（默认 `fail_open`）执行独立故障隔离：
- `PreTurnGuardHook`、`TurnRouterHook`、`BeforeToolHook`、`AfterToolHook`、`PreExitGateHook`、`TurnFinalizeHook`、`TurnErrorHook`。
- **内置开箱 Hook**：
  - `IntentGuardHook`、`DeclarativePackRouterHook`（基于 `agent-llm` System 1 的多包打分路由）
  - `TimeContextSuffixHook`（KV 友好型后缀本周日历注入，消除相对日期幻觉而不破坏 `messages[0]` 缓存前缀）
  - `RiskApprovalBeforeToolHook`、`WorkingMemoryToolHook`
  - `ToolResultBudgetHook`（SHA-256 同轮结果去重与单条裁剪）、`ProgressiveDisclosureHook`
  - `SchemaValidateAndRepairHook`（`[validation]`，不污染主历史与步数预算的窄范围侧路修复）
  - `OutputSanitizerExitGateHook`、`ReplyLanguageExitGateHook`、`UnfinishedTenseExitGateHook`

### 3. 工具契约、访问控制与渐进披露闭环（`tools.py` / `tool_graph.py` / `disclosure.py` / `policy.py`）
- **工具适配器与 `ToolSpec` 元数据**：内置 `LocalToolAdapter`（含 `@local_tool`）、`McpToolAdapter(name=..., url=...)`（完整握手与会话重连）、`HttpApiToolAdapter`；`ToolSpec` 支持 `display_title`、`hidden_in_ui`、`is_meta`、`concurrency_safe`、`concurrency_group`、`domain`、`result_scale`、`produces_entities`、`not_a_producer` 与 `effect: ToolDisclosureEffect`。
- **访问控制**：`ModeSpec` 组合 `ToolRiskPolicy`（`StandardRiskPolicy` 四级风险 vs `ReadOnlyPolicy` 严格只读）与 `AccessPolicy`（`AllowAllAccessPolicy` / `RoleBasedAccessPolicy`）。
- **渐进式披露工具图谱**：`ToolGraph` / `build_tool_graph` / `annotate_tool_parameters` / `rank_tools` 配合元工具工厂 `create_search_tools_spec`、`create_expand_tools_spec`，一行调用 `app.register_progressive_disclosure(...)` 即可闭环装配大工具集按包检索、动态解锁与结果裁剪。

### 4. 上下文治理、输出守卫与文本净化（`compaction.py` / `output_guard.py` / `sanitizer.py`）
- **4 档位预算核算**：`BudgetAccount`（将静态 `tools_tokens` 计入分母）+ `BudgetTier`（0~3）+ `decide_budget_tier` + `compaction_helped`（5% 净增益防空转）+ `apply_active_window_pruning` + `ensure_tool_call_pairing`；`ContextGovernance.maybe_compact_history` 内部通过 `agent-llm` `JudgmentSpec`/`run_judgment` 执行摘要压缩。
- **输出守卫**：`OutputRetryPolicy`、`OutputSurfaceGuard`、`StructuredFallbackBuilder`、`ModeFallbackProfile` 配合 `LoopConfig` 步级回调（`StepOptionsResolver`、`StepPresentationResolver`、`BeforeStepCallback`、`OnStepPersistedCallback`）。
- **不可信文本安全围栏**：`TextSanitizer`、`strip_tag_characters`、`sanitize_untrusted_line`、`fenced_block`（半角方括号全角化封死注入围栏）。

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
    TimeContextSuffixHook,
    TurnInput,
    WorkingMemoryToolHook,
)
from tidaltolabs.agent_llm import LlmRouter

router = LlmRouter.from_file("llm.yaml")
app = AgentRuntimeApp(llm=router)

# 1. 注册多业务模式（普通运营 vs 物理锁定只读审计）
app.register_mode(ModeSpec(name="assistant", system_prompt="你是企业智能运营助手。", risk_policy=StandardRiskPolicy()))
app.register_mode(ModeSpec(name="strict_ro", system_prompt="你是严格只读审计助手。", risk_policy=ReadOnlyPolicy()))

# 2. 挂载 System 0 标准控制平面 Hook（支持 failure_policy 隔离与 KV 友好后缀时间）
app.register_hook(IntentGuardHook())
app.register_hook(TimeContextSuffixHook())
app.register_hook(RiskApprovalBeforeToolHook())
app.register_hook(WorkingMemoryToolHook())
app.register_hook(OutputSanitizerExitGateHook())

# 3. 装配渐进式工具披露与同构隔离 Subagent（实时吐出 subagent_step 事件）
app.register_progressive_disclosure(pack_descriptions={"metrics": "业务指标查询", "logs": "系统日志排查"})
app.register_subagent_tool(pack_descriptions={"metrics": "业务指标查询", "logs": "系统日志排查"})

# 4. 流式运行单轮对话（显式指定已注册的 mode，产出强类型 SSE v1 事件帧）
async for frame in app.run_turn(
    TurnInput(message="分析本季度核心指标波动", mode="assistant"),
    user_id=1001,
    username="alice",
):
    print(frame.event, frame.seq)
```

## 跨包接缝契约

| 对接包 | 接缝边界与不变量 |
| --- | --- |
| `agent-protocol` | 内核输出 `StepStartPayload.hidden`（源自 `ToolSpec.is_hidden_in_ui` 或 `StepPresentation.hidden`）、`SubagentStepPayload`（源自 `SubagentFrameProjector`）以及 `done.telemetry` 中的 `phase` / `transitions` |
| `agent-llm` | `ContextBudgetReconciler` 调用 `router.resolve_capability(slot, is_slot=True)` 自动读取 `context_window`；压缩、参数修复与出口语言改写统一经 `JudgmentSpec`/`run_judgment` 调用 |
| `agent-runtime` | 仅经 `app.run_turn(..., is_cancelled=..., before_step=..., on_step_persisted=...)` 暴露无状态控制平面；严禁向 `agent-core` 引入 Web 框架或数据库 ORM 耦合 |
| `agent-plugins` | 业务插件通过 `app.register_capability(...)`、`app.register_hook(...)` 与 `app.add_transition_listener(...)` 注入 |

## 本地验证

```bash
uv run --extra dev ruff check .
uv run --extra dev mypy src tests
uv run --extra dev pytest --cov=tidaltolabs.agent_core --cov-fail-under=85 -q
```

## 开源协议

[Apache-2.0](LICENSE)