# agent-core 跨仓对接契约

`agent-core` 在整个生态中位于 L1 核心调度层：向下消费 `agent-protocol` 与 `agent-llm`，向上被 `agent-runtime` 驱动持久化与 HTTP 暴露，并加载 `agent-plugins` 提供的 `Capability` 插件。

---

## 1. 上下游交互时序

```mermaid
sequenceDiagram
    participant Runtime as "agent-runtime (AgentSessionService)"
    participant App as "agent-core (AgentRuntimeApp)"
    participant Kernel as "ReconcileLoopKernel"
    participant LLM as "agent-llm (LlmRouter)"
    participant Proto as "agent-protocol"

    Runtime->>App: "run_turn(TurnInput, is_cancelled, before_step, on_step_persisted)"
    App->>Kernel: "stream_spec(TurnSpec, AgentContext)"
    Kernel->>Proto: "validate_transition -> build_sse_frame('phase_changed')"
    Kernel->>LLM: "resolve_context_window(slot) & chat(slot).stream()"
    LLM-->>Kernel: "ChatStreamChunk (thinking / content / tool_call)"
    Kernel-->>Runtime: "yield SseEventFrame (含 done / error / hitl_request)"
    Runtime->>App: "DispatchPayloadStore.pop(task_uid) 执行 RouteDispatchAsync"
```

---

## 2. 分仓对接明细

### 2.1 与 `agent-protocol` 对接

- `ReconcileLoopKernel` 严格依赖 `agent_protocol.validate_transition` 与 `build_sse_frame`，禁止在内核之外私自篡改阶段或跳过 `phase_changed` 事件。
- `before_step` 与 `on_step_persisted` 回调透传的均为标准 `LlmMessage`（`agent_llm.types`）序列，由 `agent-runtime` 负责转成 `CanonicalMessage` 落库。

### 2.2 与 `agent-llm` 对接

- 预算模块通过 `llm.resolve_context_window(slot, default=...)` 获取有效窗口，结合 `StepOptionsResolver` 的 `StepLlmDirective.slot` 或 `llm.override_slot` 实现透明分步切模。
- 每当多步对话跨越不同模型/协议且涉及 `thinking` / 非文本块时，由 `agent_llm.prepare_handoff_messages` 对 `state.messages` 执行降级与 ID 规整。

### 2.3 与 `agent-runtime` 对接

- **异步载荷持久化切换**：单机环境 `AgentRuntimeApp` 默认使用内存 `InMemoryDispatchPayloadStore`；在多 Pod / 多 Worker 生产部署下，将 `agent_runtime.RedisDispatchPayloadStore` 注入 `AgentRuntimeApp(..., dispatch_payload_store=redis_store)`，使 `RouteDispatchAsync` 暂存的内部 `payload` 能被任意 Worker `AsyncJobManager` 安全消费。
- **审计与权限钩子**：工具每次执行后，`ToolRegistry` 通过 `ToolAuditListener` 向 `agent-runtime` 的 `AuditStore` 发送 `ToolAuditEvent`（包含 `parent_step_id`、`subagent_id`、`phase`）。
- **步骤持久化**：`on_step_persisted` 回调在每个 `act_tools` 轮次结束或终止前落盘新增消息，保证进程中断后可从对话库恢复历史。

### 2.4 与 `agent-plugins` 对接

- 所有业务能力插件均实现 `agent_core.Capability` Protocol（`name` / `version` / `install(app: AgentRuntimeApp)`），在 `install(app)` 中挂载专用工具、`BeforeToolHook`（如 `MultiRoundHitlConfirmHook`）、`TurnRouterHook`、`AsyncExecutionHandler` 或自定义 `ModeSpec`。
