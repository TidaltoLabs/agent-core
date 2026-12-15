# agent-core 完整 API 与参数参考

本文档列出 `tidaltolabs-agent-core==1.0.0b8` 的核心配置、应用门面、内核调度、钩子契约、预算/安全/子代理及全部工具适配器参数。

---

## 1. 应用入口与存储契约 (`app.py`, `context.py`)

### 1.1 `AgentRuntimeApp`

- `__init__(self, *, llm: LlmRouter, compaction_config: CompactionConfig | None = None, loop_config: LoopConfig | None = None, dispatch_payload_store: DispatchPayloadStore | None = None) -> None`
- 主要方法：
  - `register_mode(mode: ModeSpec) -> None` / `get_mode(name: str) -> ModeSpec` / `list_modes() -> dict[str, ModeSpec]`
  - `register_tool(spec: ToolSpec) -> None` / `mount_adapter(adapter: ToolAdapter) -> None` / `sync_adapters(ctx: AgentContext | None = None) -> int`
  - `register_hook(hook: Any) -> None` / `register_reconciler(reconciler: StateReconciler) -> None` / `add_transition_listener(listener: TransitionListener) -> None`
  - `register_progressive_disclosure(*, pack_descriptions=None, allowed_packs=None, include_search=True, include_expand=True, include_result_budget=True, max_result_chars=32000, modes=()) -> ToolGraph`
  - `register_subagent_tool(*, name='delegate_subtask', pack_descriptions=None, core_packs=('core',), max_steps=8, modes=()) -> ToolSpec`
  - `register_executor(handler: AsyncExecutionHandler) -> None` / `get_executor(task_kind: str) -> AsyncExecutionHandler | None`
  - `register_capability(cap: Capability) -> None` / `list_capabilities() -> dict[str, Capability]`
  - `run_turn(turn: TurnInput, *, user_id='anonymous', username='anonymous', principal=None, conversation_uid='', run_id='', is_cancelled=None, before_step=None, on_step_persisted=None) -> AsyncIterator[SseEventFrame]`
  - `async aclose() -> None`

### 1.2 `DispatchPayloadStore` / `ArtifactResult` / `TurnInput` / `AgentContext`

| 模型 / 类 | 关键字段与默认值 |
|---|---|
| `DispatchPayloadStore` | `stash(task_uid, payload, *, ttl_seconds=None)` / `pop(task_uid) -> dict \| None`（默认内存 `InMemoryDispatchPayloadStore(max_entries=512, default_ttl_seconds=300)`） |
| `ArtifactResult` | `filename`, `mime_type`, `content: bytes \| None = None`, `summary_payload = {}`, `file_path: Path \| None = None`, `delete_source_after_save = False`, `@property is_file_backed -> bool` |
| `TurnInput` | `message: str`, `mode = 'default'`, `history = ()`, `context_summary = None`, `hitl_resolution: HitlResolution \| None = None`, `metadata = {}` |
| `HitlResolution` | `request_id`, `selected_option_id = ''`, `selected_option_ids = []`, `approved = True`, `payload = {}`, `action: 'confirm'\|'revise'\|'cancel' = 'confirm'`, `custom_input = None` |
| `AgentContext` | 运行期上下文，提供 `emit_event(event_name, payload)`、`emit_custom_artifact(*, artifact_id, artifact_type, title='', mode='replace', data=None, ...)`、`is_cancelled()`，以及显式强类型字段 `turn_id`、`active_mode`、`active_packs`、`extra_tool_names`、`emitted_task_uids` 等 |

---

## 2. 内核配置与回合规格 (`kernel.py`)

### 2.1 `LoopConfig` 全参数

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `budget_nudge_remaining_steps` | `int` | `2` | 剩余多少步时自动注入瞬态预算提示 |
| `budget_nudge_steps` | `tuple[int, ...]` | `()` | 指定触发预算提示的绝对步号 |
| `max_exit_nudges` | `int` | `1` | `exit_gate` 强制继续的最大次数 |
| `max_empty_retries` | `int` | `1` | 模型空回复自动重试次数 |
| `enable_thinking` | `bool` | `True` | 默认是否开启思考 |
| `thinking_policy` | `ThinkingDowngradePolicy \| None` | `None` | 按步号/上下文比例自动关闭思考策略 |
| `reset_monologue_before_tool_calls` | `bool` | `False` | 工具调用前是否重置中间独白文本 |
| `concurrency_limits` | `Mapping[str, int]` | `{}` | 按 `concurrency_group` 限制并发工具槽位 |
| `max_parallel_tools` | `int` | `8` | 单步最大工具并发数 |
| `output_retry_policy` | `OutputRetryPolicy` | `OutputRetryPolicy()` | 空输出或泄露内部草稿/未闭合标签时重试策略 |
| `surface_guard` | `OutputSurfaceGuard \| None` | `None` | 输出表面卫士（清理草稿头、术语置换、悬空占位符） |
| `fallback_builder` | `StructuredFallbackBuilder \| None` | `None` | 降级综合 prompt 与结构化兜底文案生成器 |
| `step_options_resolver` | `StepOptionsResolver \| None` | `None` | 每步动态计算 `ChatOptions` 或切换 `StepLlmDirective.slot` |
| `step_presentation_resolver` | `StepPresentationResolver \| None` | `None` | 自定义前端步骤卡片标题/阶段/分类/隐藏标记 |
| `budget_nudge_builder` / `on_micro_compacted` / `run_started_extra_builder` | 回调 | `None` | 定制提示、微压缩通知与 `run_started` 附加元数据 |
| `stream_synthesis` | `bool` | `False` | `synthesis` 收尾阶段是否逐 Token 流式输出 |
| `max_reconcile_passes` | `int` | `2` | `ReconcileResult.requeue=True` 最大再调谐轮数 |

### 2.2 `TurnSpec` 强类型回合覆盖

允许单次调用（例如主回合或 `SubagentRunner`）强类型覆盖，零 `ctx.metadata` 魔法键：
`turn_input`、`mode`、`system_prompt_override = None`、`max_steps = None`、`default_slot = None`、`enable_thinking = None`、`locked_tools = None`、`excluded_tool_names = frozenset()`、`is_subagent = False`、`stream_llm = True`、`allow_hitl = True`、`run_pre_turn_guards = True`、`run_turn_routers = True`、`run_pre_exit_gates = True`、`run_turn_finalizers = True`、`emit_run_started = True`、`budget_nudge_enabled = True`、`synthesis_prompt_override = None`、`context_window = None`、`micro_compact_trigger_tokens = None`、`overflow_hard_limit_tokens = None`、`annotate_tool_graph = True`、`initial_user_suffix_blocks = ()`。

### 2.3 `ReconcileLoopKernel` 与 `StateReconciler`

- `ReconcileLoopKernel(*, registry, pipeline, compaction=None, config=None, reconcilers=(), transition_listeners=(), tool_graph=None)`
- 方法：`stream_turn(...)`、`stream_spec(spec, ctx, ...)`、`register_reconciler(reconciler)`、`with_pipeline(pipeline)`、`add_transition_listener(listener)` / `remove_transition_listener(listener)`、`set_tool_graph(tool_graph)`。
- `StateReconciler` Protocol：要求 `name: str`、`order: int`、`failure_policy: Literal['fail_open', 'fail_closed']` 与 `reconcile(state: TurnState) -> ReconcileResult | None`。

---

## 3. 上下文压实与工作记忆 (`compaction.py`, `memory.py`)

### 3.1 `CompactionConfig`

| 字段 | 默认值 | 说明 |
|---|---|---|
| `tool_output_max_chars` | `16000` | 单条工具输出进入历史前的最大字符数 |
| `micro_compact_trigger_tokens` | `80000` | KV Prefix 保护水线（低于此值不做历史工具折叠） |
| `history_compact_trigger_tokens` | `64000` | 触发滚动历史摘要阈值 |
| `overflow_hard_limit_tokens` | `111400` | 硬溢出保底裁剪阈值 |
| `keep_recent_tool_rounds` | `3` | Tier 1 保留最近工具轮数 |
| `keep_recent_history_messages` | `6` | Tier 2 摘要后保留最近原文消息数 |
| `soft_budget_ratio / mid_budget_ratio / hard_budget_ratio` | `0.35 / 0.5 / 0.85` | 四档比例判定边界 |
| `min_compact_gain_ratio` | `0.05` | 压实收益低于 5% 视为无效 |
| `tightened_keep_tool_rounds` | `2` | Tier 3 紧缩保留轮数 |
| `default_context_window` | `128000` | `llm.resolve_context_window(..., default=...)` 未登记模型兜底窗口 |
| `enable_tier1_pruning / enable_tier2_summary` | `True / True` | Tier 1/2 开关 |

### 3.2 `LoopPolicy` & `LoopWorkingMemory`

- `LoopPolicy(scope_retry_limit=3, global_breaker_limit=5, max_tripped_scopes=2, same_reason_limit=2)`。
- `LoopWorkingMemory` 方法：`pin_note`、`render_pinned_notes(max_items=12)`、`check_read_cache`、`check_failed_signature`、`clear_failed_signature`、`reset_scope`、`check_scope_tripped`、`record_outcome(...) -> CircuitBreakerDecision`。

---

## 4. 工具、适配器与工具图 (`tools.py`, `tool_graph.py`, `disclosure.py`)

- **`ToolSpec` 关键字段**：`name`, `description`, `parameters_schema`, `handler`, `modes`, `risk_level: ToolRiskLevel`, `pack='core'`, `stage=''`, `cacheable=False`, `allowed_roles=None`, `title=''`, `display_title=''`, `hidden_in_ui=False`, `is_meta=False`, `concurrency_safe=None`, `concurrency_group=None`, `domain=''`, `result_scale='none'`, `produces_entities=()`, `not_a_producer=False`, `effect: ToolDisclosureEffect | None = None`。
- **适配器**：`LocalToolAdapter(adapter_id, tools=())`、`McpToolAdapter(*, name, url, modes=(), pack='mcp', tool_prefix='', risk_level=ToolRiskLevel.READ, headers_provider=None, timeout_sec=30.0, http_client=None, isolate_session_per_user=True, max_sessions=512)`、`HttpApiToolAdapter(adapter_id, endpoints, *, timeout_sec=20.0, http_client=None)`。
- **工具关系图**：`build_tool_graph(tools, *, entity_domain_alias=None, known_no_producer=None) -> ToolGraph`、`annotate_tool_parameters(spec, graph)`、`rank_tools(query, tools, graph=None, *, limit=10)`。
- **渐进披露工具**：`create_search_tools_spec(...)`、`create_expand_tools_spec(...)`、`ToolResultBudgetHook`、`ProgressiveDisclosureHook`。

---

## 5. 内置钩子、安全策略、脱敏与子代理 (`hooks.py`, `egress_guards.py`, `output_guard.py`, `validation.py`, `policy.py`, `sanitizer.py`, `subagent.py`)

- **内置 Guard / Router / Exit / Repair 钩子**：
  - `IntentGuardHook(order=10, blocked_keywords=(), fast_allow_hints=(), cross_mode_hints=None, cross_mode_messages=None, refuse_message=..., use_system1=True, min_confidence=0.85, llm_fallback=None, extra_questions=None, conflict_arbitrator=None)`
  - `DeclarativePackRouterHook(pack_questions, *, core_packs=('core',), all_packs=None, threshold=0.25, slot='decision.router', order=20, hitl_pack_resolver=None, state_builder=None, on_routed=None)`
  - `TimeContextSuffixHook(order=90, timezone_name='Asia/Shanghai', locale='zh', now_fn=None, failure_policy='fail_open')`
  - `SchemaValidateAndRepairHook(order=15, max_attempts=3, repair_slot='chat.main', enable_repair=True, tolerate_name_drift=True, ...)`
  - `WorkingMemoryToolHook(order=20)`、`RiskApprovalBeforeToolHook(order=10)`
  - `UnfinishedTenseExitGateHook(order=15, ...)`、`ReplyLanguageExitGateHook(order=20, rewrite_slot='chat.main', min_letters=20, min_cjk_ratio=0.3, max_rewrites=2, max_tokens=2048, ...)`、`OutputSanitizerExitGateHook(order=90, ...)`
- **权限与风险策略 (`ModeSpec`)**：`ModeSpec(name, system_prompt, description='', access_policy=AllowAllAccessPolicy(), risk_policy=StandardRiskPolicy(), model_slots={'main':'chat.main','subagent':'chat.subagent','compactor':'chat.compactor','guard_decision':'decision.guard','router_decision':'decision.router'}, default_max_steps=16, context_window_budget=None, max_single_tool_result_chars=None, allow_subagent=True)`；可选 `RoleBasedAccessPolicy`、`ReadOnlyPolicy`。
- **文本与载荷脱敏 (`sanitizer.py`)**：`TextSanitizer`（`is_sensitive_key`、`sanitize_text`、`sanitize_payload`）、`fenced_block`、`sanitize_untrusted_line`、`strip_tag_characters`。
- **子代理 (`subagent.py`)**：`SubagentSpec`、`SubagentResult`、`SubagentRunner`、`SubagentFrameProjector`、`PolymorphicSubtaskDispatcher`、`SubagentArtifactCollector`。
- **错误体系 (`errors.py`)**：`CoreError(error_code, message, *, status_code=400)`、`ModeAccessError`（`MODE_ACCESS_DENIED`）、`ToolPolicyError`（`TOOL_POLICY_VIOLATION`）、`ToolExecutionError`（`TOOL_EXECUTION_ERROR`）。
