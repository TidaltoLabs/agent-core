"""K8s 水平触发状态协调内核（ReconcileLoopKernel）与表驱动 12 态同构控制流。"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from tidaltolabs.agent_llm import ChatOptions, LlmMessage, ToolCall
from tidaltolabs.agent_protocol import (
    TERMINAL_TURN_PHASES,
    SseEventFrame,
    TransitionRecord,
    TurnPhase,
    build_sse_frame,
    validate_transition,
)

from tidaltolabs.agent_core.compaction import (
    BudgetAccount,
    BudgetTier,
    ContextGovernance,
    apply_active_window_pruning,
    compaction_helped,
    decide_budget_tier,
    ensure_tool_call_pairing,
    estimate_messages_tokens,
    estimate_tools_tokens,
)
from tidaltolabs.agent_core.context import AgentContext, TurnInput
from tidaltolabs.agent_core.hooks import DecisionPipeline, FailurePolicy
from tidaltolabs.agent_core.output_guard import (
    OutputRetryPolicy,
    OutputSurfaceGuard,
    StructuredFallbackBuilder,
)
from tidaltolabs.agent_core.phases import (
    ActToolsPhaseHandler,
    CallLlmPhaseHandler,
    ExitGatePhaseHandler,
    FinalizePhaseHandler,
    IngressPhaseHandler,
    PhaseHandler,
    ReconcilePhaseHandler,
    RoutePhaseHandler,
    SynthesisPhaseHandler,
    TurnRunContext,
)
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.tool_batch import (
    StepPresentation,
    StepPresentationResolver,
    ToolBatchExecutor,
)
from tidaltolabs.agent_core.tool_batch import (
    _make_queue_sink as _make_queue_sink,
)
from tidaltolabs.agent_core.tool_batch import (
    compose_tool_observation as compose_tool_observation,
)
from tidaltolabs.agent_core.tool_batch import (
    normalize_tool_args as normalize_tool_args,
)
from tidaltolabs.agent_core.tool_graph import ToolGraph, annotate_tool_parameters
from tidaltolabs.agent_core.tools import ToolRegistry, ToolSpec

logger = logging.getLogger(__name__)

#: 步前外部消息注入回调（入参：当前 step_index 与 ctx，返回待追加到消息序列的 LlmMessage 列表）
BeforeStepCallback = Callable[[int, AgentContext], Awaitable[Sequence[LlmMessage]]]
#: 步级消息持久化回调（入参：刚产出的消息序列与节点类型如 assistant_tool_calls/tool_results/final_answer）
OnStepPersistedCallback = Callable[[Sequence[LlmMessage], str], Awaitable[None]]


@dataclass(frozen=True)
class ThinkingDowngradePolicy:
    """推理过程渐进降级策略（按步数阈值或上下文占比动态关闭 Thinking）。"""

    downgrade_after_step: int | None = None
    downgrade_on_context_ratio: float | None = None
    max_context_tokens: int = 32000

    def should_enable_thinking(self, *, base_enable: bool, step: int, estimated_tokens: int) -> bool:
        if not base_enable:
            return False
        if self.downgrade_after_step is not None and step > self.downgrade_after_step:
            return False
        if (
            self.downgrade_on_context_ratio is not None
            and self.max_context_tokens > 0
            and (estimated_tokens / self.max_context_tokens) >= self.downgrade_on_context_ratio
        ):
            return False
        return True


_normalize_tool_args = normalize_tool_args


@dataclass(frozen=True)
class StepOptionsContext:
    """传递给 StepOptionsResolver 的每步推理上下文。"""

    step: int
    is_synthesis: bool
    estimated_tokens: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cached_tokens: int
    executed_tool_steps: int
    base_enable_thinking: bool


@dataclass(frozen=True)
class StepLlmDirective:
    """StepOptionsResolver 返回的完整 LLM 调用指令（支持动态覆盖模型槽位）。"""

    options: ChatOptions
    slot: str | None = None


StepOptionsResolver = Callable[
    [StepOptionsContext, ModeSpec, AgentContext],
    ChatOptions | StepLlmDirective | Awaitable[ChatOptions | StepLlmDirective],
]
BudgetNudgeBuilder = Callable[[int, int, int, AgentContext], str | None]
MicroCompactedCallback = Callable[
    [int, int, AgentContext],
    Sequence[LlmMessage] | None | Awaitable[Sequence[LlmMessage] | None],
]
RunStartedExtraBuilder = Callable[
    [TurnInput, ModeSpec, AgentContext],
    Mapping[str, Any] | None | Awaitable[Mapping[str, Any] | None],
]


@dataclass(frozen=True)
class LoopConfig:
    """主循环执行配置（支持按并发分组限流、思考降级、输出守卫、独白控制与宿主扩展解析）。"""

    budget_nudge_remaining_steps: int = 2
    budget_nudge_steps: tuple[int, ...] = ()
    max_exit_nudges: int = 1
    max_empty_retries: int = 1
    enable_thinking: bool = True
    thinking_policy: ThinkingDowngradePolicy | None = None
    reset_monologue_before_tool_calls: bool = False
    concurrency_limits: Mapping[str, int] = field(default_factory=dict)
    max_parallel_tools: int = 8
    output_retry_policy: OutputRetryPolicy = field(default_factory=OutputRetryPolicy)
    surface_guard: OutputSurfaceGuard | None = None
    fallback_builder: StructuredFallbackBuilder | None = None
    step_options_resolver: StepOptionsResolver | None = None
    step_presentation_resolver: StepPresentationResolver | None = None
    budget_nudge_builder: BudgetNudgeBuilder | None = None
    on_micro_compacted: MicroCompactedCallback | None = None
    run_started_extra_builder: RunStartedExtraBuilder | None = None
    stream_synthesis: bool = False


@dataclass(frozen=True)
class TurnSpec:
    """主代理与子代理共享的不可变轮次规格声明（同构内核唯一入口契约）。"""

    turn_input: TurnInput
    mode: ModeSpec
    system_prompt_override: str | None = None
    max_steps: int | None = None
    default_slot: str | None = None
    enable_thinking: bool | None = None
    locked_tools: Sequence[ToolSpec] | None = None
    excluded_tool_names: frozenset[str] = field(default_factory=frozenset)
    is_subagent: bool = False
    stream_llm: bool = True
    allow_hitl: bool = True
    run_pre_turn_guards: bool = True
    run_turn_routers: bool = True
    run_pre_exit_gates: bool = True
    run_turn_finalizers: bool = True
    emit_run_started: bool = True
    budget_nudge_enabled: bool = True
    synthesis_prompt_override: str | None = None
    context_window: int | None = None
    initial_user_suffix_blocks: tuple[str, ...] = ()


@dataclass
class TurnState:
    """单轮状态机与水平触发调谐循环的强类型唯一观测状态。"""

    spec: TurnSpec
    mode: ModeSpec
    ctx: AgentContext
    phase: TurnPhase = "ingress"
    transitions: list[TransitionRecord] = field(default_factory=list)
    step: int = 0
    messages: list[LlmMessage] = field(default_factory=list)
    route_hints: dict[str, Any] = field(default_factory=dict)
    tools_dirty: bool = True
    cached_visible_specs: list[ToolSpec] = field(default_factory=list)
    cached_openai_tools: list[dict[str, Any]] = field(default_factory=list)
    budget_tier: BudgetTier = 0
    compaction_helped_last: bool = True
    tier1_compaction_helped_last: bool = True
    tier2_compaction_helped_last: bool = True
    disable_tools_for_step: bool = False
    effective_enable_thinking: bool = True
    pending_external_messages: list[LlmMessage] = field(default_factory=list)
    executed_tool_steps: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cached_tokens: int = 0
    last_step_observations: list[str] = field(default_factory=list)
    # beta.2 强类型收敛字段：消除热路径魔法 metadata/extras 键并保持与 ctx.metadata 双向同步
    active_packs: list[str] | None = None
    extra_tool_names: list[str] = field(default_factory=list)
    context_window_override: int | None = None
    latest_user_text: str = ""
    desired_tool_fingerprint: str = ""
    resolved_tool_fingerprint: str = ""
    pending_tool_calls: tuple[ToolCall, ...] = ()
    pending_hitl: Any | None = None
    draft_text: str = ""
    draft_thinking: str = ""
    retry_budget: dict[str, int] = field(default_factory=dict)
    terminal_reason: str = "stop"
    reason_detail: str | None = None
    error_outcome: Any | None = None
    active_llm_slot: str | None = None
    last_compacted_msg_count: int = 0
    tier2_compaction_failed: bool = False
    rolling_summary: str | None = None
    compacted_layers: list[str] = field(default_factory=list)
    budget_nudged_steps: set[int] = field(default_factory=set)
    _synced_active_packs: list[str] | None = field(default=None, init=False, repr=False)
    _synced_extra_tool_names: list[str] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.latest_user_text:
            self.latest_user_text = self.spec.turn_input.message
        if self.latest_user_text:
            self.ctx.metadata["latest_user_text"] = self.latest_user_text

        turn_meta = self.spec.turn_input.metadata
        if self.active_packs is None:
            raw_packs = self.ctx.metadata.get("active_packs", turn_meta.get("active_packs"))
            if raw_packs is not None:
                self.active_packs = list(raw_packs)
        if self.active_packs is not None:
            self.ctx.metadata["active_packs"] = list(self.active_packs)
            self._synced_active_packs = list(self.active_packs)

        if not self.extra_tool_names:
            raw_extra = self.ctx.metadata.get("extra_tool_names") or turn_meta.get("extra_tool_names")
            if raw_extra:
                self.extra_tool_names = list(raw_extra)
        if self.extra_tool_names:
            self.ctx.metadata["extra_tool_names"] = list(self.extra_tool_names)
            self._synced_extra_tool_names = list(self.extra_tool_names)

        if self.context_window_override is None:
            raw_win = self.ctx.metadata.get("_context_window", turn_meta.get("_context_window"))
            if raw_win is not None:
                self.context_window_override = int(raw_win)

    @staticmethod
    def _merge_synced_list(base: list[str], left: list[str], right: list[str]) -> list[str]:
        """当状态字段与 ctx.metadata 相对基线同时被修改时，按保序增量合并双方改动而不互相抹除。"""
        base_set = set(base)
        left_set = set(left)
        right_set = set(right)
        merged: list[str] = []
        for item in (*left, *right):
            if item in merged:
                continue
            if item in base_set:
                if item in left_set and item in right_set:
                    merged.append(item)
            else:
                merged.append(item)
        return merged

    def sync_packs_and_extra_metadata(self) -> None:
        """基于上次同步快照双向校准 active_packs 与 extra_tool_names，双方并发新增时执行合并。"""
        cur_meta_packs = self.ctx.metadata.get("active_packs")
        meta_packs_list = list(cur_meta_packs) if cur_meta_packs is not None else None
        state_packs_changed = self.active_packs != self._synced_active_packs
        meta_packs_changed = meta_packs_list != self._synced_active_packs
        if state_packs_changed and meta_packs_changed:
            if self.active_packs is not None and meta_packs_list is not None:
                merged_packs = self._merge_synced_list(
                    self._synced_active_packs or [],
                    self.active_packs,
                    meta_packs_list,
                )
                self.active_packs = merged_packs
                self.ctx.metadata["active_packs"] = list(merged_packs)
            else:
                chosen = self.active_packs if self.active_packs is not None else meta_packs_list
                self.active_packs = list(chosen) if chosen is not None else None
                if self.active_packs is not None:
                    self.ctx.metadata["active_packs"] = list(self.active_packs)
                else:
                    self.ctx.metadata.pop("active_packs", None)
        elif state_packs_changed:
            if self.active_packs is not None:
                self.ctx.metadata["active_packs"] = list(self.active_packs)
            else:
                self.ctx.metadata.pop("active_packs", None)
        elif meta_packs_changed:
            self.active_packs = list(meta_packs_list) if meta_packs_list is not None else None
        self._synced_active_packs = list(self.active_packs) if self.active_packs is not None else None

        cur_meta_extra = list(self.ctx.metadata.get("extra_tool_names") or ())
        state_extra_changed = self.extra_tool_names != self._synced_extra_tool_names
        meta_extra_changed = cur_meta_extra != self._synced_extra_tool_names
        if state_extra_changed and meta_extra_changed:
            merged_extra = self._merge_synced_list(
                self._synced_extra_tool_names,
                self.extra_tool_names,
                cur_meta_extra,
            )
            self.extra_tool_names = merged_extra
            if merged_extra:
                self.ctx.metadata["extra_tool_names"] = list(merged_extra)
            else:
                self.ctx.metadata.pop("extra_tool_names", None)
        elif state_extra_changed:
            if self.extra_tool_names:
                self.ctx.metadata["extra_tool_names"] = list(self.extra_tool_names)
            else:
                self.ctx.metadata.pop("extra_tool_names", None)
        elif meta_extra_changed:
            self.extra_tool_names = list(cur_meta_extra)
        self._synced_extra_tool_names = list(self.extra_tool_names)

    def transition_to(
        self,
        next_phase: TurnPhase,
        *,
        reason: str = "",
        step: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TransitionRecord | None:
        """严格校验合法阶段跃迁（非法跃迁或终态出边抛出 InvalidTransitionError），记录轨迹并同步 `ctx.phase`。"""
        if self.phase == next_phase and self.phase not in TERMINAL_TURN_PHASES:
            return None
        validate_transition(self.phase, next_phase)
        record = TransitionRecord(
            from_phase=self.phase,
            to_phase=next_phase,
            reason=reason,
            step=step if step is not None else self.step,
            timestamp_ms=int(time.time() * 1000),
            metadata=dict(metadata or {}),
        )
        self.transitions.append(record)
        self.phase = next_phase
        self.ctx.phase = next_phase
        return record


@dataclass(frozen=True)
class ReconcileResult:
    """单个 `StateReconciler` 调谐动作的结果说明。"""

    changed: bool = False
    reason: str = ""
    extra_messages: tuple[LlmMessage, ...] = ()
    events: tuple[tuple[str, dict[str, Any]], ...] = ()


class StateReconciler(Protocol):
    """K8s 水平触发状态协调器协议：在每步模型调用前校准真实运行状态至期望稳态。"""

    order: int

    async def reconcile(self, state: TurnState) -> ReconcileResult | None: ...


class TransitionListener(Protocol):
    """状态阶段跃迁观测监听器（供遥测、Tracing、评测覆盖率门禁使用）。"""

    async def on_transition(self, record: TransitionRecord, state: TurnState) -> None: ...


class ExternalMessageReconciler:
    """内置协调器（order=10）：排空并注入步间到达的外部插话/补偿消息。"""

    order: int = 10
    failure_policy: FailurePolicy = "fail_open"

    async def reconcile(self, state: TurnState) -> ReconcileResult | None:
        if not state.pending_external_messages:
            return None
        injected = list(state.pending_external_messages)
        state.pending_external_messages.clear()
        state.messages.extend(injected)
        return ReconcileResult(changed=True, reason="external_messages_injected")


class BudgetNudgeReconciler:
    """内置协调器（order=15）：统一在调谐阶段注入剩余步数预算收敛提示，使后续裁剪与配对生效。"""

    order: int = 15
    failure_policy: FailurePolicy = "fail_open"

    def __init__(self, config: LoopConfig) -> None:
        self._cfg = config

    async def reconcile(self, state: TurnState) -> ReconcileResult | None:
        if not state.spec.budget_nudge_enabled or state.step <= 1:
            return None
        max_steps = max(1, state.spec.max_steps if state.spec.max_steps is not None else state.mode.default_max_steps)
        thresholds: set[int] = set(self._cfg.budget_nudge_steps)
        if self._cfg.budget_nudge_remaining_steps > 0:
            thresholds.add(self._cfg.budget_nudge_remaining_steps)
        remaining = max_steps - state.step + 1
        if remaining not in thresholds:
            return None
        if state.step in state.budget_nudged_steps:
            return None
        state.budget_nudged_steps.add(state.step)

        if self._cfg.budget_nudge_builder is not None:
            custom_nudge = self._cfg.budget_nudge_builder(remaining, state.step, max_steps, state.ctx)
            if not custom_nudge:
                return None
            msg = LlmMessage.text("user", custom_nudge)
        else:
            notes = state.ctx.working_memory.render_pinned_notes()
            nudge = f"[系统预算提示] 仅剩约 {remaining} 步预算，请尽快收敛结论。"
            if notes:
                nudge = f"{nudge}\n\n{notes}"
            msg = LlmMessage.text("user", nudge)
        state.messages.append(msg)
        return ReconcileResult(changed=True, reason="budget_nudge_injected", extra_messages=(msg,))


class ToolVisibilityReconciler:
    """内置协调器（order=20）：基于期望工具指纹变化重算可见工具并更新 OpenAI Schema。"""

    order: int = 20
    failure_policy: FailurePolicy = "fail_closed"

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        tool_graph: ToolGraph | None = None,
    ) -> None:
        self._registry = registry
        self._tool_graph = tool_graph

    def set_tool_graph(self, tool_graph: ToolGraph | None) -> None:
        """动态更新控制平面工具关联图谱。"""
        self._tool_graph = tool_graph

    def _read_packs_and_extra(self, state: TurnState) -> tuple[list[str] | None, tuple[str, ...]]:
        packs = state.active_packs
        if packs is None:
            raw_packs = state.ctx.metadata.get("active_packs", state.route_hints.get("initial_packs"))
            packs = list(raw_packs) if raw_packs is not None else None
        extra_names = tuple(state.extra_tool_names or state.ctx.metadata.get("extra_tool_names") or ())
        return packs, extra_names

    def _compute_fingerprint(self, state: TurnState) -> str:
        packs, extra_names = self._read_packs_and_extra(state)
        annotate_flag = bool(self._tool_graph is not None and state.ctx.metadata.get("_annotate_tool_graph", True))
        payload = {
            "mode": state.mode.name,
            "packs": list(packs) if packs is not None else None,
            "extra": list(extra_names),
            "excluded": sorted(state.spec.excluded_tool_names),
            "locked": [s.name for s in state.spec.locked_tools] if state.spec.locked_tools is not None else None,
            "registry": [s.name for s in self._registry.list_all_specs()],
            "graph_id": id(self._tool_graph) if annotate_flag else None,
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _resolve_visible_specs(self, state: TurnState) -> list[ToolSpec]:
        spec = state.spec
        ctx = state.ctx
        mode = state.mode
        excluded = set(spec.excluded_tool_names)

        if spec.locked_tools is not None:
            return [s for s in spec.locked_tools if s.name not in excluded]

        packs, extra_names = self._read_packs_and_extra(state)

        if packs is None and not extra_names:
            return self._registry.list_tools(mode, ctx, exclude_names=excluded)

        selected: list[ToolSpec] = []
        seen: set[str] = set()
        if packs is not None:
            for item in self._registry.list_tools(mode, ctx, packs=packs, exclude_names=excluded):
                if item.name not in seen:
                    selected.append(item)
                    seen.add(item.name)
        if extra_names:
            extra_set = set(extra_names)
            for item in self._registry.list_tools(mode, ctx, exclude_names=excluded):
                if item.name in extra_set and item.name not in seen:
                    selected.append(item)
                    seen.add(item.name)
        return selected

    async def reconcile(self, state: TurnState) -> ReconcileResult | None:
        state.sync_packs_and_extra_metadata()
        fp = self._compute_fingerprint(state)
        state.desired_tool_fingerprint = fp
        if not state.tools_dirty and fp == state.resolved_tool_fingerprint:
            return None
        specs = self._resolve_visible_specs(state)
        state.cached_visible_specs = specs
        if self._tool_graph is not None and state.ctx.metadata.get("_annotate_tool_graph", True):
            state.cached_openai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": s.name,
                        "description": s.description,
                        "parameters": annotate_tool_parameters(s, self._tool_graph),
                    },
                }
                for s in specs
            ]
        else:
            state.cached_openai_tools = self._registry.to_openai_tools(specs)
        state.resolved_tool_fingerprint = fp
        state.tools_dirty = False
        return ReconcileResult(changed=True, reason="tools_schema_refreshed")


class ContextBudgetReconciler:
    """内置协调器（order=30）：含 tools_schema 常量偏移的 4 档预算评估、Tier 2 摘要、防空转裁剪与微压缩。"""

    order: int = 30
    failure_policy: FailurePolicy = "fail_open"

    def __init__(
        self,
        compaction: ContextGovernance,
        *,
        on_micro_compacted: MicroCompactedCallback | None = None,
    ) -> None:
        self._compaction = compaction
        self._on_micro_compacted = on_micro_compacted

    def _resolve_window(self, state: TurnState) -> int:
        explicit = state.ctx.metadata.get("_context_window")
        if explicit is not None:
            return int(explicit)
        if state.context_window_override is not None:
            return int(state.context_window_override)
        if state.spec.context_window is not None:
            return int(state.spec.context_window)
        cfg_default = self._compaction._cfg.default_context_window
        slot = state.active_llm_slot or state.spec.default_slot or state.mode.model_slots.get("main", "chat.main")
        try:
            cap = state.ctx.llm.resolve_capability(slot, is_slot=True)
            if cap.context_window > 0:
                if getattr(cap, "window_source", None) is not None:
                    return int(cap.context_window)
                # window_source 为 None 时：区分“未知模型默认 32K 兜底”与“ModelSpec/compat 显式声明小窗/大窗”
                if int(cap.context_window) not in {32_000, 32_768}:
                    return int(cap.context_window)
                # 若 cap 恰好为 32K 兜底值，进一步核查底层 ModelSpec 是否显式配置了该窗口
                cfg_obj = getattr(state.ctx.llm, "config", None)
                slots_map = getattr(cfg_obj, "slots", None)
                models_map = getattr(cfg_obj, "models", None)
                raw_overrides = getattr(state.ctx.llm, "_slot_overrides", None)
                slot_overrides = (
                    raw_overrides.get()
                    if raw_overrides is not None
                    and hasattr(raw_overrides, "get")
                    and not isinstance(raw_overrides, Mapping)
                    else raw_overrides
                )
                if isinstance(slots_map, Mapping) and isinstance(models_map, Mapping):
                    override_target = slot_overrides.get(slot) if isinstance(slot_overrides, Mapping) else None
                    binding = slots_map.get(slot)
                    target_id = override_target or (getattr(binding, "primary", None) if binding is not None else slot)
                    spec_obj = models_map.get(target_id) if target_id else None
                    if spec_obj is not None:
                        compat_map = getattr(spec_obj, "compat", None)
                        has_compat_ctx = (
                            isinstance(compat_map, Mapping)
                            and compat_map.get("context_window") is not None
                        )
                        spec_ctx = getattr(spec_obj, "context_window", 128_000)
                        if has_compat_ctx or (isinstance(spec_ctx, int) and spec_ctx != 128_000):
                            return int(cap.context_window)
        except Exception:
            pass
        return cfg_default

    def compute_hard_limit(self, state: TurnState, *, tools_tokens: int) -> int:
        """结合显式覆写或当前窗口与 tools_schema 偏移计算硬截断阈值。"""
        hard_limit_override = state.ctx.metadata.get("_overflow_hard_limit_tokens")
        if hard_limit_override is not None:
            return int(hard_limit_override)
        cfg = self._compaction._cfg
        window = self._resolve_window(state)
        return min(cfg.overflow_hard_limit_tokens, max(512, int(window * cfg.hard_budget_ratio) - tools_tokens))

    async def reconcile(self, state: TurnState) -> ReconcileResult | None:
        state.disable_tools_for_step = False
        extra_notes: list[LlmMessage] = []
        triggered_layers: list[str] = []
        changed = False
        before_tokens = estimate_messages_tokens(state.messages)

        # 当本轮有新消息追加时重置常规增益锁；若 Tier 2 已故障熔断则本轮不再解锁重复报错
        if len(state.messages) > state.last_compacted_msg_count:
            state.compaction_helped_last = True
            state.tier1_compaction_helped_last = True
            if not state.tier2_compaction_failed:
                state.tier2_compaction_helped_last = True

        # 1. 高水位微压缩（保持 on_micro_compacted 钩子契约）
        micro_notified = False
        state.messages, compacted_cnt = self._compaction.maybe_micro_compact(
            state.messages,
            trigger_tokens=state.ctx.metadata.get("_micro_compact_trigger_tokens"),
        )
        if compacted_cnt > 0:
            changed = True
            triggered_layers.append("micro")
            state.last_compacted_msg_count = len(state.messages)
            if self._on_micro_compacted is not None:
                notes = self._on_micro_compacted(compacted_cnt, state.step, state.ctx)
                if inspect.isawaitable(notes):
                    notes = await notes
                micro_notified = True
                if notes:
                    state.messages.extend(notes)
                    extra_notes.extend(notes)
                    state.last_compacted_msg_count = len(state.messages)

        # 2. 计入 tools_schema 常量偏移核算真实上下文占用
        cfg = self._compaction._cfg
        window = self._resolve_window(state)
        tools_tokens = estimate_tools_tokens(state.cached_openai_tools)
        msg_tokens = estimate_messages_tokens(state.messages)
        account = BudgetAccount(messages_tokens=msg_tokens, tools_tokens=tools_tokens, window=window)
        tier = decide_budget_tier(
            account.ratio,
            soft=cfg.soft_budget_ratio,
            mid=cfg.mid_budget_ratio,
            hard=cfg.hard_budget_ratio,
        )
        state.budget_tier = tier

        # KV 前缀缓存守护：在未达硬水位（tier < 3）且消息量仍低于 micro_compact_trigger_tokens 时，
        # 禁止 Tier 1 抢跑裁剪历史工具输出，确保 0 ~ micro_compact_trigger_tokens 区间零误剪
        raw_micro_override = state.ctx.metadata.get("_micro_compact_trigger_tokens")
        micro_trigger = max(
            64,
            int(raw_micro_override if raw_micro_override is not None else cfg.micro_compact_trigger_tokens),
        )
        tier1_allowed_by_watermark = msg_tokens >= micro_trigger or tier >= 3

        if cfg.enable_tier1_pruning and tier >= 1 and tier1_allowed_by_watermark and state.tier1_compaction_helped_last:
            keep_rounds = cfg.tightened_keep_tool_rounds if tier == 1 else max(1, cfg.tightened_keep_tool_rounds - 1)
            pruned, p_cnt = apply_active_window_pruning(state.messages, keep_recent_tool_rounds=keep_rounds)
            if p_cnt > 0:
                after_pruned_tokens = estimate_messages_tokens(pruned)
                state.tier1_compaction_helped_last = compaction_helped(
                    msg_tokens,
                    after_pruned_tokens,
                    min_gain_ratio=cfg.min_compact_gain_ratio,
                )
                state.messages = pruned
                state.last_compacted_msg_count = len(state.messages)
                changed = True
                triggered_layers.append("tier1_prune")
                if self._on_micro_compacted is not None and not micro_notified:
                    notes = self._on_micro_compacted(p_cnt, state.step, state.ctx)
                    if inspect.isawaitable(notes):
                        notes = await notes
                    micro_notified = True
                    if notes:
                        state.messages.extend(notes)
                        extra_notes.extend(notes)
                        state.last_compacted_msg_count = len(state.messages)
                # Tier 1 裁剪完成后重算真实水位档位再决定是否进入 Tier 2
                tier = decide_budget_tier(
                    BudgetAccount(
                        messages_tokens=estimate_messages_tokens(state.messages),
                        tools_tokens=tools_tokens,
                        window=window,
                    ).ratio,
                    soft=cfg.soft_budget_ratio,
                    mid=cfg.mid_budget_ratio,
                    hard=cfg.hard_budget_ratio,
                )
                state.budget_tier = tier

        # Tier >= 2 且常规工具窗裁剪未消解压力时，打通跨轮中段历史滚动摘要（Layer 2）；不被 Tier 1 低收益锁死
        keep_recent = max(2, cfg.keep_recent_history_messages)
        non_sys = [m for m in state.messages if m.role != "system"]
        sys_prefix = [m for m in state.messages if m.role == "system"]
        if (
            cfg.enable_tier2_summary
            and tier >= 2
            and not state.tier2_compaction_failed
            and state.tier2_compaction_helped_last
            and len(non_sys) > keep_recent
        ):
            before_t2 = estimate_messages_tokens(state.messages)
            compactor_slot = (
                state.mode.model_slots.get("compactor")
                or state.active_llm_slot
                or state.spec.default_slot
                or "chat.main"
            )
            try:
                outcome = await self._compaction.maybe_compact_history(
                    llm=state.ctx.llm,
                    compactor_slot=compactor_slot,
                    existing_summary=state.rolling_summary,
                    history=non_sys,
                    force=True,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("[agent-core] Tier 2 滚动摘要失败，本轮熔断不再重复调用：%s", exc, exc_info=True)
                state.tier2_compaction_failed = True
                state.tier2_compaction_helped_last = False
                state.last_compacted_msg_count = len(state.messages)
                outcome = None
            if outcome is not None and outcome.compacted and outcome.summary:
                summarized = [
                    *sys_prefix,
                    LlmMessage.text("user", f"【历史对话工作记忆摘要】\n{outcome.summary}"),
                    LlmMessage.text("assistant", "已了解历史对话核心上下文，请继续。"),
                    *outcome.kept_history,
                ]
                after_t2 = estimate_messages_tokens(summarized)
                if compaction_helped(before_t2, after_t2, min_gain_ratio=cfg.min_compact_gain_ratio):
                    state.messages = summarized
                    state.rolling_summary = outcome.summary
                    state.last_compacted_msg_count = len(state.messages)
                    changed = True
                    triggered_layers.append("tier2_summary")
                else:
                    state.tier2_compaction_helped_last = False
                    state.compaction_helped_last = False
                    state.last_compacted_msg_count = len(state.messages)

        # 3. 硬熔断与档位 3 诚实无工具降级（兼容 _overflow_hard_limit_tokens 显式覆写）
        eff_hard_limit = self.compute_hard_limit(state, tools_tokens=tools_tokens)
        state.messages, trimmed = self._compaction.enforce_overflow_guard(
            state.messages,
            hard_limit_tokens=eff_hard_limit,
            ensure_pairing=False,
        )
        if trimmed:
            state.last_compacted_msg_count = len(state.messages)
            changed = True
            triggered_layers.append("overflow_guard")

        if tier >= 3 and window > 0:
            after_account = BudgetAccount(
                messages_tokens=estimate_messages_tokens(state.messages),
                tools_tokens=tools_tokens,
                window=window,
            )
            if after_account.ratio >= cfg.hard_budget_ratio:
                state.disable_tools_for_step = True
                changed = True

        for layer in triggered_layers:
            if layer not in state.compacted_layers:
                state.compacted_layers.append(layer)

        events: tuple[tuple[str, dict[str, Any]], ...] = ()
        after_tokens = estimate_messages_tokens(state.messages)
        if triggered_layers and after_tokens < before_tokens:
            events = (
                (
                    "context_compacted",
                    {
                        "beforeTokens": before_tokens,
                        "afterTokens": after_tokens,
                        "keptMessages": len(state.messages),
                    },
                ),
            )

        return (
            ReconcileResult(
                changed=True,
                reason=f"budget_tier_{tier}",
                extra_messages=tuple(extra_notes),
                events=events,
            )
            if changed
            else None
        )


class ProtocolPairingReconciler:
    """内置协调器（order=40）：强保证唯一头部 system 及每条 tool_call ↔ tool 结果配对。"""

    order: int = 40
    failure_policy: FailurePolicy = "fail_closed"

    async def reconcile(self, state: TurnState) -> ReconcileResult | None:
        if not state.messages:
            return None
        repaired = ensure_tool_call_pairing(state.messages, merge_system_messages=True)
        if len(repaired) != len(state.messages) or any(
            a is not b for a, b in zip(repaired, state.messages, strict=True)
        ):
            state.messages = repaired
            return ReconcileResult(changed=True, reason="protocol_pairing_repaired")
        return None


class ThinkingPolicyReconciler:
    """内置协调器（order=50）：依据步数及窗口水位统一计算当步是否开启 Thinking。"""

    order: int = 50
    failure_policy: FailurePolicy = "fail_open"

    def __init__(self, config: LoopConfig) -> None:
        self._cfg = config

    async def reconcile(self, state: TurnState) -> ReconcileResult | None:
        base_enable = (
            state.spec.enable_thinking
            if state.spec.enable_thinking is not None
            else self._cfg.enable_thinking
        )
        eff = base_enable
        if self._cfg.thinking_policy is not None:
            est_tokens = estimate_messages_tokens(state.messages)
            eff = self._cfg.thinking_policy.should_enable_thinking(
                base_enable=base_enable,
                step=max(1, state.step),
                estimated_tokens=est_tokens,
            )
        prev = state.effective_enable_thinking
        state.effective_enable_thinking = eff
        if prev != eff:
            return ReconcileResult(changed=True, reason="thinking_policy_updated")
        return None


class ReconcileLoopKernel:
    """K8s 水平触发同构执行内核：表驱动 12 态阶段机，统一驱动主 Agent 与 Subagent 全生命周期。"""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        pipeline: DecisionPipeline,
        compaction: ContextGovernance | None = None,
        config: LoopConfig | None = None,
        reconcilers: Sequence[StateReconciler] = (),
        transition_listeners: Sequence[TransitionListener] = (),
        tool_graph: ToolGraph | None = None,
    ) -> None:
        self._registry = registry
        self._pipeline = pipeline
        self._compaction = compaction or ContextGovernance()
        self._cfg = config or LoopConfig()
        self._tool_graph = tool_graph
        self._visibility_reconciler = ToolVisibilityReconciler(self._registry, tool_graph=self._tool_graph)
        self._budget_reconciler = ContextBudgetReconciler(
            self._compaction,
            on_micro_compacted=self._cfg.on_micro_compacted,
        )
        self._reconcilers: list[StateReconciler] = [
            ExternalMessageReconciler(),
            BudgetNudgeReconciler(self._cfg),
            self._visibility_reconciler,
            self._budget_reconciler,
            ProtocolPairingReconciler(),
            ThinkingPolicyReconciler(self._cfg),
        ]
        self._custom_reconcilers: list[StateReconciler] = []
        for rec in reconcilers:
            self.register_reconciler(rec)
        self._transition_listeners: list[TransitionListener] = list(transition_listeners)
        self._phase_handlers: dict[TurnPhase, PhaseHandler] = {
            "ingress": IngressPhaseHandler(),
            "route": RoutePhaseHandler(),
            "reconcile": ReconcilePhaseHandler(),
            "call_llm": CallLlmPhaseHandler(),
            "act_tools": ActToolsPhaseHandler(),
            "exit_gate": ExitGatePhaseHandler(),
            "synthesis": SynthesisPhaseHandler(),
            "finalize": FinalizePhaseHandler(),
        }

    def set_tool_graph(self, tool_graph: ToolGraph | None) -> None:
        """为内核与工具可见性协调器动态注入最新的 ToolGraph。"""
        self._tool_graph = tool_graph
        self._visibility_reconciler.set_tool_graph(tool_graph)

    def register_reconciler(self, reconciler: StateReconciler) -> None:
        """注册自定义 `StateReconciler` 并按 `order` 排序。"""
        self._custom_reconcilers.append(reconciler)
        self._reconcilers.append(reconciler)
        self._reconcilers.sort(key=lambda r: getattr(r, "order", 100))

    def with_pipeline(self, pipeline: DecisionPipeline) -> ReconcileLoopKernel:
        """基于当前内核完整继承注册表、配置、ToolGraph、监听器与自定义协调器，仅替换 Hook 责任链。"""
        return ReconcileLoopKernel(
            registry=self._registry,
            pipeline=pipeline,
            compaction=self._compaction,
            config=self._cfg,
            reconcilers=tuple(self._custom_reconcilers),
            transition_listeners=tuple(self._transition_listeners),
            tool_graph=self._tool_graph,
        )

    def add_transition_listener(self, listener: TransitionListener) -> None:
        """添加阶段跃迁监听器（幂等去重）。"""
        if listener not in self._transition_listeners:
            self._transition_listeners.append(listener)

    def remove_transition_listener(self, listener: TransitionListener) -> None:
        """移除阶段跃迁监听器。"""
        if listener in self._transition_listeners:
            self._transition_listeners.remove(listener)

    async def _transition(
        self,
        state: TurnState,
        next_phase: TurnPhase,
        *,
        reason: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> TransitionRecord | None:
        rec = state.transition_to(next_phase, reason=reason, step=state.step, metadata=metadata)
        if rec is None:
            return None
        for listener in list(self._transition_listeners):
            try:
                await listener.on_transition(rec, state)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("[agent-core] TransitionListener 执行异常已忽略", exc_info=True)
        return rec

    async def _reconcile_all(self, state: TurnState) -> list[ReconcileResult]:
        results: list[ReconcileResult] = []
        for rec in self._reconcilers:
            policy: FailurePolicy = getattr(rec, "failure_policy", "fail_open")
            try:
                res = await rec.reconcile(state)
                if res is not None:
                    results.append(res)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "[agent-core] StateReconciler %s 执行异常（policy=%s）：%s",
                    type(rec).__name__,
                    policy,
                    exc,
                    exc_info=True,
                )
                if policy == "fail_closed":
                    raise
        return results

    @staticmethod
    def _make_frame(seq: int, event_name: str, payload: dict[str, Any]) -> SseEventFrame:
        return build_sse_frame(seq, event_name, payload)

    async def _resolve_step_llm(
        self,
        *,
        state: TurnState,
        is_synthesis: bool,
        default_slot: str,
    ) -> tuple[Any, ChatOptions, str]:
        """解析单步推理或收口总结使用的模型客户端、ChatOptions 与真实生效槽位。"""
        est_tokens = estimate_messages_tokens(state.messages)
        base_enable = state.effective_enable_thinking if not is_synthesis else False
        if self._cfg.step_options_resolver is not None:
            step_ctx = StepOptionsContext(
                step=state.step,
                is_synthesis=is_synthesis,
                estimated_tokens=est_tokens,
                total_prompt_tokens=state.total_prompt_tokens,
                total_completion_tokens=state.total_completion_tokens,
                total_cached_tokens=state.total_cached_tokens,
                executed_tool_steps=state.executed_tool_steps,
                base_enable_thinking=base_enable,
            )
            resolved = self._cfg.step_options_resolver(step_ctx, state.mode, state.ctx)
            if inspect.isawaitable(resolved):
                resolved = await resolved
            if isinstance(resolved, StepLlmDirective):
                target_slot = resolved.slot or default_slot
                return state.ctx.llm.chat(target_slot), resolved.options, target_slot
            return state.ctx.llm.chat(default_slot), resolved, default_slot

        if is_synthesis:
            return state.ctx.llm.chat(default_slot), ChatOptions(enable_thinking=False), default_slot

        return state.ctx.llm.chat(default_slot), ChatOptions(enable_thinking=base_enable), default_slot

    async def stream_turn(
        self,
        turn: TurnInput,
        mode: ModeSpec,
        ctx: AgentContext,
        *,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
        before_step: BeforeStepCallback | None = None,
        on_step_persisted: OnStepPersistedCallback | None = None,
    ) -> AsyncIterator[SseEventFrame]:
        """便捷入口：将 `TurnInput` + `ModeSpec` 封装为主代理 `TurnSpec` 并运行同构内核。"""
        spec = TurnSpec(turn_input=turn, mode=mode)
        async for frame in self.stream_spec(
            spec,
            ctx,
            is_cancelled=is_cancelled,
            before_step=before_step,
            on_step_persisted=on_step_persisted,
        ):
            yield frame

    async def stream_spec(
        self,
        spec: TurnSpec,
        ctx: AgentContext,
        *,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
        before_step: BeforeStepCallback | None = None,
        on_step_persisted: OnStepPersistedCallback | None = None,
    ) -> AsyncIterator[SseEventFrame]:
        """执行任意 `TurnSpec`（主代理或子代理）并持续产出强类型 SSE v1 事件帧。"""
        mode = spec.mode
        state = TurnState(spec=spec, mode=mode, ctx=ctx)
        ctx.phase = state.phase
        main_slot = spec.default_slot or mode.model_slots.get("main", "chat.main")
        max_steps = max(1, spec.max_steps if spec.max_steps is not None else mode.default_max_steps)

        batch_executor = ToolBatchExecutor(
            registry=self._registry,
            pipeline=self._pipeline,
            compaction=self._compaction,
            max_parallel_tools=self._cfg.max_parallel_tools,
            concurrency_limits=self._cfg.concurrency_limits,
            step_presentation_resolver=self._cfg.step_presentation_resolver,
        )
        run_ctx = TurnRunContext(
            kernel=self,
            state=state,
            turn_started=time.monotonic(),
            main_slot=main_slot,
            max_steps=max_steps,
            batch_executor=batch_executor,
            is_cancelled_fn=is_cancelled,
            before_step_fn=before_step,
            on_step_persisted_fn=on_step_persisted,
        )

        # 向 ctx.extras 注入当前取消探测回调、真实 ModeSpec 与单轮唯一 _turn_id（供子代理及钩子按轮次隔离状态）
        had_cancel_key = "_is_cancelled" in ctx.extras
        prev_cancel_val = ctx.extras.get("_is_cancelled")
        had_mode_key = "_active_mode_spec" in ctx.extras
        prev_mode_val = ctx.extras.get("_active_mode_spec")
        had_turn_id_key = "_turn_id" in ctx.extras
        prev_turn_id_val = ctx.extras.get("_turn_id")
        if is_cancelled is not None:
            ctx.extras["_is_cancelled"] = is_cancelled
        ctx.extras["_active_mode_spec"] = mode
        ctx.extras["_turn_id"] = uuid.uuid4().hex[:12]

        try:
            while state.phase not in TERMINAL_TURN_PHASES:
                handler = self._phase_handlers.get(state.phase)
                if handler is None:
                    raise RuntimeError(f"未找到阶段 {state.phase!r} 对应的 PhaseHandler")
                async for frame in handler.handle(run_ctx):
                    yield frame
        except asyncio.CancelledError:
            if state.phase not in TERMINAL_TURN_PHASES:
                await self._transition(state, "cancelled", reason="task_cancelled")
            raise
        except Exception as exc:
            phase_frame: SseEventFrame | None = None
            if state.phase not in TERMINAL_TURN_PHASES:
                phase_frame = await run_ctx.transition("failed", reason=type(exc).__name__)
            if phase_frame is not None:
                yield phase_frame
            err_outcome = await self._pipeline.run_turn_error_hooks(exc, spec.turn_input, mode, ctx)
            state.error_outcome = err_outcome
            if err_outcome is None:
                raise
            for extra_ev in err_outcome.extra_events:
                ev_type = str(extra_ev.get("event") or "error")
                ev_payload = dict(extra_ev.get("data") or extra_ev)
                yield run_ctx.next_frame(ev_type, ev_payload)
            yield run_ctx.next_frame(
                "error",
                {
                    "errorCode": err_outcome.error_code,
                    "message": err_outcome.message,
                    "retryable": err_outcome.retryable,
                },
            )
        finally:
            if had_cancel_key:
                ctx.extras["_is_cancelled"] = prev_cancel_val
            else:
                ctx.extras.pop("_is_cancelled", None)
            if had_mode_key:
                ctx.extras["_active_mode_spec"] = prev_mode_val
            else:
                ctx.extras.pop("_active_mode_spec", None)
            if had_turn_id_key:
                ctx.extras["_turn_id"] = prev_turn_id_val
            else:
                ctx.extras.pop("_turn_id", None)


__all__ = [
    "BeforeStepCallback",
    "BudgetNudgeReconciler",
    "ContextBudgetReconciler",
    "ExternalMessageReconciler",
    "LoopConfig",
    "MicroCompactedCallback",
    "OnStepPersistedCallback",
    "PhaseHandler",
    "ProtocolPairingReconciler",
    "ReconcileLoopKernel",
    "ReconcileResult",
    "RunStartedExtraBuilder",
    "StateReconciler",
    "StepLlmDirective",
    "StepOptionsContext",
    "StepOptionsResolver",
    "StepPresentation",
    "StepPresentationResolver",
    "ThinkingDowngradePolicy",
    "ThinkingPolicyReconciler",
    "ToolVisibilityReconciler",
    "TransitionListener",
    "TurnSpec",
    "TurnState",
    "_make_queue_sink",
    "_normalize_tool_args",
    "compose_tool_observation",
    "normalize_tool_args",
]
