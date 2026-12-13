"""K8s 水平触发状态协调内核（ReconcileLoopKernel）与主代理/子代理同构控制流原语。"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from tidaltolabs.agent_llm import ChatOptions, LlmContentBlock, LlmMessage, TokenUsage, ToolCall
from tidaltolabs.agent_protocol import SseEventFrame, TransitionRecord, TurnPhase, build_sse_frame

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
from tidaltolabs.agent_core.context import AgentContext, HitlResolution, ToolCallRequest, ToolResult, TurnInput
from tidaltolabs.agent_core.hooks import (
    AfterToolOutcome,
    DecisionPipeline,
    ExitForceContinue,
    GuardAllow,
    GuardRefuse,
    GuardSuggestMode,
    RouteDirectAnswer,
    RouteDispatchAsync,
    RouteHitlPause,
    ToolPauseHitl,
    ToolShortCircuitErr,
    ToolShortCircuitOk,
    TurnSummary,
)
from tidaltolabs.agent_core.output_guard import (
    OutputRetryPolicy,
    OutputSurfaceGuard,
    StructuredFallbackBuilder,
)
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.tool_graph import ToolGraph, annotate_tool_parameters
from tidaltolabs.agent_core.tools import ToolAuditEvent, ToolRegistry, ToolSpec

logger = logging.getLogger(__name__)


def _make_queue_sink(
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None],
) -> Callable[[str, dict[str, Any]], Awaitable[None]]:
    """构造绑定独立异步队列的事件推送回调。"""

    async def _sink(ev_name: str, ev_payload: dict[str, Any]) -> None:
        await queue.put((ev_name, ev_payload))

    return _sink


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


def normalize_tool_args(raw_args: Any) -> dict[str, Any]:
    """将工具参数统一归一化为 dict；损坏或非对象 JSON 字符串保留 `_raw` 原文供校验钩子识别。"""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        if not raw_args.strip():
            return {}
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
            return {"_raw": raw_args}
        except Exception:
            return {"_raw": raw_args}
    return {}


_normalize_tool_args = normalize_tool_args


def compose_tool_observation(observation_text: str, guidance_note: str | None) -> str:
    """将工具观测文本与后置引导备注去重拼接（供主循环与子代理共用）。"""
    if guidance_note and guidance_note not in observation_text:
        return f"{observation_text}\n\n{guidance_note}" if observation_text else guidance_note
    return observation_text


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


@dataclass(frozen=True)
class StepPresentation:
    """StepPresentationResolver 返回的动态步骤卡片展示信息。"""

    title: str
    stage: str = ""
    phase: str = ""
    category: str = ""
    args_summary: dict[str, Any] | None = None
    hidden: bool = False
    is_meta: bool = False


StepPresentationResolver = Callable[
    [ToolCallRequest, ToolSpec | None, ModeSpec, AgentContext],
    StepPresentation | None,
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


@dataclass
class TurnState:
    """单轮状态机与水平触发调谐循环的单一事实源。"""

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
    disable_tools_for_step: bool = False
    effective_enable_thinking: bool = True
    pending_external_messages: list[LlmMessage] = field(default_factory=list)
    executed_tool_steps: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cached_tokens: int = 0
    last_step_observations: list[str] = field(default_factory=list)

    def transition_to(
        self,
        next_phase: TurnPhase,
        *,
        reason: str = "",
        step: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TransitionRecord | None:
        """执行阶段状态跃迁，记录精确轨迹并同步 `ctx.phase`。"""
        if self.phase == next_phase:
            return None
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

    async def reconcile(self, state: TurnState) -> ReconcileResult | None:
        if not state.pending_external_messages:
            return None
        injected = list(state.pending_external_messages)
        state.pending_external_messages.clear()
        state.messages.extend(injected)
        return ReconcileResult(changed=True, reason="external_messages_injected")


class ToolVisibilityReconciler:
    """内置协调器（order=20）：仅在脏标记触发时重算可见工具并更新 KV 锁定的 OpenAI Schema。"""

    order: int = 20

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        tool_graph: ToolGraph | None = None,
    ) -> None:
        self._registry = registry
        self._tool_graph = tool_graph

    def _resolve_visible_specs(self, state: TurnState) -> list[ToolSpec]:
        spec = state.spec
        ctx = state.ctx
        mode = state.mode
        excluded = set(spec.excluded_tool_names)

        if spec.locked_tools is not None:
            return [s for s in spec.locked_tools if s.name not in excluded]

        packs = ctx.metadata.get("active_packs")
        if packs is None:
            packs = state.route_hints.get("initial_packs")
        extra_names = tuple(ctx.metadata.get("extra_tool_names") or ())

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
        if not state.tools_dirty:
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
        state.tools_dirty = False
        return ReconcileResult(changed=True, reason="tools_schema_refreshed")


class ContextBudgetReconciler:
    """内置协调器（order=30）：含 tools_schema 常量偏移的 4 档预算评估、防空转裁剪与微压缩。"""

    order: int = 30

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
        if state.spec.context_window is not None:
            return int(state.spec.context_window)
        cfg_default = self._compaction._cfg.default_context_window
        slot = state.spec.default_slot or state.mode.model_slots.get("main", "chat.main")
        try:
            cap = state.ctx.llm.resolve_capability(slot, is_slot=True)
            if cap.context_window > 0:
                return int(cap.context_window)
        except Exception:
            pass
        return cfg_default

    async def reconcile(self, state: TurnState) -> ReconcileResult | None:
        state.disable_tools_for_step = False
        extra_notes: list[LlmMessage] = []
        changed = False

        # 1. 高水位微压缩（保持 on_micro_compacted 钩子契约）
        state.messages, compacted_cnt = self._compaction.maybe_micro_compact(
            state.messages,
            trigger_tokens=state.ctx.metadata.get("_micro_compact_trigger_tokens"),
        )
        if compacted_cnt > 0:
            changed = True
            if self._on_micro_compacted is not None:
                notes = self._on_micro_compacted(compacted_cnt, state.step, state.ctx)
                if inspect.isawaitable(notes):
                    notes = await notes
                if notes:
                    state.messages.extend(notes)
                    extra_notes.extend(notes)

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

        if tier >= 1 and state.compaction_helped_last:
            keep_rounds = cfg.tightened_keep_tool_rounds if tier == 1 else max(1, cfg.tightened_keep_tool_rounds - 1)
            pruned, p_cnt = apply_active_window_pruning(state.messages, keep_recent_tool_rounds=keep_rounds)
            if p_cnt > 0:
                after_pruned_tokens = estimate_messages_tokens(pruned)
                state.compaction_helped_last = compaction_helped(
                    msg_tokens,
                    after_pruned_tokens,
                    min_gain_ratio=cfg.min_compact_gain_ratio,
                )
                state.messages = pruned
                changed = True

        # 3. 硬熔断与档位 3 诚实无工具降级（兼容 _overflow_hard_limit_tokens 显式覆写）
        hard_limit_override = state.ctx.metadata.get("_overflow_hard_limit_tokens")
        eff_hard_limit = (
            int(hard_limit_override)
            if hard_limit_override is not None
            else min(cfg.overflow_hard_limit_tokens, max(512, int(window * cfg.hard_budget_ratio) - tools_tokens))
        )
        state.messages, trimmed = self._compaction.enforce_overflow_guard(
            state.messages,
            hard_limit_tokens=eff_hard_limit,
            ensure_pairing=False,
        )
        if trimmed:
            changed = True

        if tier >= 3 and window > 0:
            after_account = BudgetAccount(
                messages_tokens=estimate_messages_tokens(state.messages),
                tools_tokens=tools_tokens,
                window=window,
            )
            if after_account.ratio >= cfg.hard_budget_ratio:
                state.disable_tools_for_step = True
                changed = True

        return (
            ReconcileResult(changed=True, reason=f"budget_tier_{tier}", extra_messages=tuple(extra_notes))
            if changed
            else None
        )


class ProtocolPairingReconciler:
    """内置协调器（order=40）：强保证唯一头部 system 及每条 tool_call ↔ tool 结果配对。"""

    order: int = 40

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
    """K8s 水平触发同构执行内核：统一驱动主 Agent 与 Subagent 全生命周期。"""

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
        self._reconcilers: list[StateReconciler] = [
            ExternalMessageReconciler(),
            ToolVisibilityReconciler(self._registry, tool_graph=self._tool_graph),
            ContextBudgetReconciler(self._compaction, on_micro_compacted=self._cfg.on_micro_compacted),
            ProtocolPairingReconciler(),
            ThinkingPolicyReconciler(self._cfg),
        ]
        for rec in reconcilers:
            self.register_reconciler(rec)
        self._transition_listeners: list[TransitionListener] = list(transition_listeners)

    def register_reconciler(self, reconciler: StateReconciler) -> None:
        """注册自定义 `StateReconciler` 并按 `order` 排序。"""
        self._reconcilers.append(reconciler)
        self._reconcilers.sort(key=lambda r: getattr(r, "order", 100))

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
    ) -> None:
        rec = state.transition_to(next_phase, reason=reason, step=state.step, metadata=metadata)
        if rec is None or not self._transition_listeners:
            return
        for listener in list(self._transition_listeners):
            try:
                await listener.on_transition(rec, state)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("[agent-core] TransitionListener 执行异常已忽略", exc_info=True)

    async def _reconcile_all(self, state: TurnState) -> None:
        for rec in self._reconcilers:
            await rec.reconcile(state)

    @staticmethod
    def _make_frame(seq: int, event_name: str, payload: dict[str, Any]) -> SseEventFrame:
        return build_sse_frame(seq, event_name, payload)

    @staticmethod
    def _should_refresh_tools(
        ctx: AgentContext,
        outcome: AfterToolOutcome,
        exec_res: ToolResult | None = None,
    ) -> bool:
        flag = bool(outcome.refresh_tools)
        if ctx.metadata.pop("_refresh_tools", False):
            flag = True
        if outcome.result_summary and outcome.result_summary.get("refresh_tools"):
            flag = True
        if exec_res is not None and isinstance(exec_res.summary, Mapping) and exec_res.summary.get("refresh_tools"):
            flag = True
        return flag

    async def _emit_short_circuit_audit(
        self,
        *,
        tc: ToolCall,
        norm_args: dict[str, Any],
        spec: ToolSpec | None,
        step_id: str,
        t0: float,
        ctx: AgentContext,
        status: str,
        ok: bool,
        error_code: str | None = None,
        reject_reason: str | None = None,
    ) -> None:
        """为前置 Hook 短路（缓存命中 / 拦截 / HITL 暂停）补发标准化工具审计事件。"""
        audit_ctx = replace(ctx, current_step_id=step_id)
        await self._registry.emit_audit_event(
            ToolAuditEvent(
                tool_name=tc.name,
                pack=spec.pack if spec is not None else "core",
                risk_level=spec.risk_level.value if spec is not None else "read",
                status=status,  # type: ignore[arg-type]
                ok=ok,
                latency_ms=int((time.monotonic() - t0) * 1000),
                error_code=error_code,
                reject_reason=reject_reason,
                args_summary=dict(norm_args),
                step_id=step_id,
                parent_step_id=ctx.parent_step_id,
                subagent_id=ctx.subagent_id,
                phase=ctx.phase or (spec.stage if spec is not None else ""),
            ),
            audit_ctx,
        )

    async def _resolve_short_circuit_verdict(
        self,
        *,
        verdict: ToolShortCircuitOk | ToolShortCircuitErr,
        tc: ToolCall,
        norm_args: dict[str, Any],
        spec: ToolSpec | None,
        step_id: str,
        t0: float,
        ctx: AgentContext,
    ) -> tuple[dict[str, Any], LlmMessage]:
        """统一处理前置 Hook 短路裁决：补发审计、构造 step_end 与 tool_result 消息。"""
        latency_ms = int((time.monotonic() - t0) * 1000)
        if isinstance(verdict, ToolShortCircuitOk):
            await self._emit_short_circuit_audit(
                tc=tc,
                norm_args=norm_args,
                spec=spec,
                step_id=step_id,
                t0=t0,
                ctx=ctx,
                status="cached",
                ok=True,
            )
            step_end_payload: dict[str, Any] = {
                "stepId": step_id,
                "status": "cached",
                "latencyMs": latency_ms,
                "summary": "命中本轮工作记忆缓存",
            }
            tool_msg = LlmMessage(
                role="tool",
                blocks=(
                    LlmContentBlock(
                        type="tool_result",
                        call_id=tc.id,
                        name=tc.name,
                        content=verdict.observation,
                    ),
                ),
            )
            return step_end_payload, tool_msg

        await self._emit_short_circuit_audit(
            tc=tc,
            norm_args=norm_args,
            spec=spec,
            step_id=step_id,
            t0=t0,
            ctx=ctx,
            status="blocked",
            ok=False,
            error_code=verdict.error_code,
            reject_reason=verdict.error_code,
        )
        step_end_payload = {
            "stepId": step_id,
            "status": "blocked",
            "latencyMs": latency_ms,
            "errorCode": verdict.error_code,
        }
        tool_msg = LlmMessage(
            role="tool",
            blocks=(
                LlmContentBlock(
                    type="tool_result",
                    call_id=tc.id,
                    name=tc.name,
                    content=verdict.hint,
                    is_error=True,
                ),
            ),
        )
        return step_end_payload, tool_msg

    def _finalize_after_outcome(
        self,
        *,
        tc: ToolCall,
        spec: ToolSpec | None,
        step_id: str,
        t0: float,
        exec_res: ToolResult,
        after_outcome: AfterToolOutcome,
        ctx: AgentContext,
    ) -> tuple[list[tuple[str, dict[str, Any]]], LlmMessage, AfterToolOutcome]:
        """统一收敛工具后检产物、自愈重试、step_end 状态及上下文压缩消息。"""
        emitted: list[tuple[str, dict[str, Any]]] = []
        for extra_ev in after_outcome.extra_events:
            ev_type = str(extra_ev.get("event") or "chart")
            ev_payload = dict(extra_ev.get("data") or extra_ev)
            if ev_type == "chart" and ev_payload.get("chartId"):
                ctx.extras.setdefault("emitted_chart_ids", set()).add(str(ev_payload["chartId"]))
            emitted.append((ev_type, ev_payload))

        for retry_ev in after_outcome.step_retries:
            emitted.append(("step_retry", {"stepId": step_id, **dict(retry_ev)}))

        end_status = after_outcome.step_status_override or ("ok" if exec_res.ok else "error")
        step_end_payload: dict[str, Any] = {
            "stepId": step_id,
            "status": end_status,
            "latencyMs": int((time.monotonic() - t0) * 1000),
            "ok": exec_res.ok,
            "toolCallId": tc.id,
            "masked": after_outcome.masked,
            "errorCode": None if exec_res.ok else exec_res.error_code,
        }
        if after_outcome.result_summary is not None:
            step_end_payload["resultSummary"] = after_outcome.result_summary
        if isinstance(exec_res.summary, Mapping) and exec_res.summary.get("brief"):
            step_end_payload["summary"] = str(exec_res.summary["brief"])
        emitted.append(("step_end", step_end_payload))

        raw_obs = compose_tool_observation(after_outcome.observation_text, after_outcome.guidance_note)
        compact_obs = self._compaction.compact_tool_output(
            raw_obs,
            max_chars=after_outcome.max_observation_chars,
        )
        tool_msg = LlmMessage(
            role="tool",
            blocks=(
                LlmContentBlock(
                    type="tool_result",
                    call_id=tc.id,
                    name=tc.name,
                    content=compact_obs,
                    is_error=not exec_res.ok,
                ),
            ),
        )
        return emitted, tool_msg, after_outcome

    async def _resolve_step_llm(
        self,
        *,
        state: TurnState,
        is_synthesis: bool,
        default_slot: str,
    ) -> tuple[Any, ChatOptions]:
        """解析单步推理或收口总结使用的模型客户端与 ChatOptions。"""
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
                return state.ctx.llm.chat(target_slot), resolved.options
            return state.ctx.llm.chat(default_slot), resolved

        if is_synthesis:
            return state.ctx.llm.chat(default_slot), ChatOptions(enable_thinking=False)

        return state.ctx.llm.chat(default_slot), ChatOptions(enable_thinking=base_enable)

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
        turn = spec.turn_input
        mode = spec.mode
        turn_started = time.monotonic()
        seq = 0
        state = TurnState(spec=spec, mode=mode, ctx=ctx)
        ctx.phase = state.phase

        def next_frame(event_name: str, payload: dict[str, Any]) -> SseEventFrame:
            nonlocal seq
            seq += 1
            return self._make_frame(seq, event_name, payload)

        async def _cancelled() -> bool:
            return bool(is_cancelled is not None and await is_cancelled())

        async def _persist(msgs: Sequence[LlmMessage], kind: str) -> None:
            if on_step_persisted is not None and msgs:
                await on_step_persisted(msgs, kind)

        async def _iter_with_sink(coro: Awaitable[Any], result_box: list[Any]) -> AsyncIterator[SseEventFrame]:
            stage_q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
            prev_sink = ctx.event_sink
            ctx.event_sink = _make_queue_sink(stage_q)

            async def _runner() -> Any:
                try:
                    return await coro
                finally:
                    await stage_q.put(None)

            task = asyncio.create_task(_runner())
            try:
                while True:
                    item = await stage_q.get()
                    if item is None:
                        break
                    yield next_frame(item[0], item[1])
                result_box.append(await task)
            finally:
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(BaseException):
                        await task
                ctx.event_sink = prev_sink

        # 模式准入检查（仅主代理入站执行，避免子代理重复拦权限）
        if not spec.is_subagent:
            mode.access_policy.check_mode_access(mode.name, ctx.principal)

        if spec.emit_run_started:
            started_payload: dict[str, Any] = {
                "runId": ctx.run_id,
                "conversationUid": ctx.conversation_uid,
                "mode": mode.name,
            }
            if not spec.is_subagent and self._cfg.run_started_extra_builder is not None:
                extra_started = self._cfg.run_started_extra_builder(turn, mode, ctx)
                if inspect.isawaitable(extra_started):
                    extra_started = await extra_started
                if extra_started:
                    merged_started = dict(extra_started)
                    merged_started.update(started_payload)
                    started_payload = merged_started
            yield next_frame("run_started", started_payload)

        def _usage_dict() -> dict[str, int]:
            return {
                "promptTokens": state.total_prompt_tokens,
                "completionTokens": state.total_completion_tokens,
                "totalTokens": state.total_prompt_tokens + state.total_completion_tokens,
                "cachedTokens": state.total_cached_tokens,
            }

        async def _finalize_and_emit_done(
            *,
            finish_reason: str,
            final_text: str,
            usage: dict[str, int],
            total_steps: int,
            executed_tool_steps: int,
            telemetry: Mapping[str, Any] | None,
            reason_detail: str | None = None,
            persist_final_answer: bool = True,
        ) -> AsyncIterator[SseEventFrame]:
            """统一执行 TurnFinalizeHook、落盘终稿、记录终态跃迁并输出 done 帧。"""
            if finish_reason not in ("hitl_paused", "disambiguation_required"):
                await self._transition(state, "finalize", reason=finish_reason)

            eff_final_text = final_text
            eff_telemetry = dict(telemetry or {})
            extra_done: dict[str, Any] = {}

            if spec.run_turn_finalizers and self._pipeline.turn_finalizers:
                summary = TurnSummary(
                    final_text=final_text,
                    finish_reason=finish_reason,
                    usage=dict(usage),
                    total_steps=total_steps,
                    total_ms=int((time.monotonic() - turn_started) * 1000),
                    executed_tool_steps=executed_tool_steps,
                    telemetry=dict(eff_telemetry),
                    reason_detail=reason_detail,
                )
                fin_box: list[Any] = []
                async for ev_frame in _iter_with_sink(
                    self._pipeline.run_turn_finalizers(summary, turn, mode, ctx),
                    fin_box,
                ):
                    yield ev_frame
                fin_out = fin_box[0]
                if fin_out.final_text_override is not None and fin_out.final_text_override != final_text:
                    eff_final_text = fin_out.final_text_override
                    if fin_out.emit_override_delta:
                        if final_text:
                            yield next_frame("content_reset", {"reason": "turn_finalize_override"})
                        if eff_final_text:
                            yield next_frame("content_delta", {"delta": eff_final_text})
                for extra_ev in fin_out.extra_events:
                    ev_type = str(extra_ev.get("event") or "custom_artifact")
                    ev_payload = dict(extra_ev.get("data") or extra_ev)
                    yield next_frame(ev_type, ev_payload)
                if fin_out.telemetry_patch:
                    eff_telemetry.update(fin_out.telemetry_patch)
                if fin_out.extra_done_fields:
                    extra_done.update(fin_out.extra_done_fields)

            if persist_final_answer and eff_final_text:
                await _persist([LlmMessage.text("assistant", eff_final_text)], "final_answer")

            if finish_reason == "cancelled":
                await self._transition(state, "cancelled", reason="turn_cancelled")
            elif finish_reason in ("hitl_paused", "disambiguation_required"):
                await self._transition(state, "parked_hitl", reason=finish_reason)
            else:
                await self._transition(state, "done", reason=finish_reason)

            eff_telemetry["phase"] = state.phase
            eff_telemetry["transitions"] = [t.model_dump(by_alias=True, mode="json") for t in state.transitions]

            done_payload: dict[str, Any] = {
                **extra_done,
                "finishReason": finish_reason,
                "usage": usage,
                "telemetry": eff_telemetry,
                "totalMs": int((time.monotonic() - turn_started) * 1000),
                "totalSteps": total_steps,
            }
            if reason_detail:
                done_payload["reasonDetail"] = reason_detail
            yield next_frame("done", done_payload)

        async def _execute_turn() -> AsyncIterator[SseEventFrame]:
            # 1. PreTurnGuardHook
            enriched_signals: dict[str, Any] = {}
            if spec.run_pre_turn_guards:
                guard_box: list[Any] = []
                async for ev_frame in _iter_with_sink(self._pipeline.run_pre_turn_guards(turn, mode, ctx), guard_box):
                    yield ev_frame
                guard_verdict = guard_box[0]
                if isinstance(guard_verdict, GuardRefuse):
                    yield next_frame("content_delta", {"delta": guard_verdict.message})
                    async for ev_frame in _finalize_and_emit_done(
                        finish_reason="refused",
                        final_text=guard_verdict.message,
                        usage={},
                        total_steps=0,
                        executed_tool_steps=0,
                        telemetry={"errorCode": guard_verdict.error_code},
                        persist_final_answer=False,
                    ):
                        yield ev_frame
                    return
                if isinstance(guard_verdict, GuardSuggestMode):
                    yield next_frame("content_delta", {"delta": guard_verdict.message})
                    async for ev_frame in _finalize_and_emit_done(
                        finish_reason="refused",
                        final_text=guard_verdict.message,
                        usage={},
                        total_steps=0,
                        executed_tool_steps=0,
                        telemetry={"suggestedMode": guard_verdict.target_mode},
                        persist_final_answer=False,
                    ):
                        yield ev_frame
                    return
                assert isinstance(guard_verdict, GuardAllow)
                enriched_signals = dict(guard_verdict.enriched_signals)

            # 2. TurnRouterHook
            await self._transition(state, "route", reason="turn_routing")
            user_directives: list[str] = []
            if spec.run_turn_routers:
                route_box: list[Any] = []
                async for ev_frame in _iter_with_sink(self._pipeline.run_turn_routers(turn, mode, ctx), route_box):
                    yield ev_frame
                route_verdict = route_box[0]
                if isinstance(route_verdict, RouteDirectAnswer):
                    for art in route_verdict.artifacts:
                        ev_name = str(art.get("event") or "chart")
                        ev_data = dict(art.get("data") or art)
                        yield next_frame(ev_name, ev_data)
                    yield next_frame("content_delta", {"delta": route_verdict.content})
                    async for ev_frame in _finalize_and_emit_done(
                        finish_reason="stop",
                        final_text=route_verdict.content,
                        usage={},
                        total_steps=0,
                        executed_tool_steps=0,
                        telemetry=enriched_signals,
                        persist_final_answer=True,
                    ):
                        yield ev_frame
                    return

                if isinstance(route_verdict, RouteHitlPause) and spec.allow_hitl:
                    await self._transition(state, "parked_hitl", reason="route_hitl_pause")
                    yield next_frame("hitl_request", route_verdict.request.model_dump(by_alias=True, exclude_none=True))
                    async for ev_frame in _finalize_and_emit_done(
                        finish_reason="hitl_paused",
                        final_text="",
                        usage={},
                        total_steps=0,
                        executed_tool_steps=0,
                        telemetry=enriched_signals,
                        persist_final_answer=False,
                    ):
                        yield ev_frame
                    return

                if isinstance(route_verdict, RouteDispatchAsync):
                    yield next_frame(
                        "async_task_created",
                        {
                            "taskUid": str(route_verdict.payload.get("taskUid") or f"tsk_{uuid.uuid4().hex[:10]}"),
                            "taskType": route_verdict.task_kind,
                            "title": str(route_verdict.payload.get("title") or route_verdict.task_kind),
                            "status": "queued",
                            "summaryPayload": route_verdict.payload,
                        },
                    )
                    yield next_frame("content_delta", {"delta": route_verdict.immediate_reply})
                    async for ev_frame in _finalize_and_emit_done(
                        finish_reason="stop",
                        final_text=route_verdict.immediate_reply,
                        usage={},
                        total_steps=0,
                        executed_tool_steps=0,
                        telemetry=enriched_signals,
                        persist_final_answer=True,
                    ):
                        yield ev_frame
                    return

                if hasattr(route_verdict, "candidate_hints") and route_verdict.candidate_hints:
                    state.route_hints = dict(route_verdict.candidate_hints)
                    if "initial_packs" in state.route_hints and "active_packs" not in ctx.metadata:
                        ctx.metadata["active_packs"] = list(state.route_hints["initial_packs"])
                if hasattr(route_verdict, "user_directives"):
                    user_directives = list(route_verdict.user_directives)

            # 3. 构造前缀不可变初始消息序列
            system_prefix = (
                spec.system_prompt_override
                if spec.system_prompt_override is not None
                else mode.resolve_system_prompt(ctx)
            )
            suffix_blocks = list(user_directives)
            if turn.hitl_resolution is not None:
                h_res: HitlResolution = turn.hitl_resolution
                suffix_blocks.append(
                    f"[系统 HITL 交互确认回执] request_id={h_res.request_id}, "
                    f"selected_option_id={h_res.selected_option_id}, "
                    f"approved={h_res.approved}, "
                    f"payload={json.dumps(h_res.payload, ensure_ascii=False)}"
                )
            state.messages = self._compaction.build_initial_messages(
                system_prefix=system_prefix,
                history=turn.history,
                user_message=turn.message,
                context_summary=turn.context_summary,
                user_suffix_blocks=suffix_blocks,
            )

            main_slot = spec.default_slot or mode.model_slots.get("main", "chat.main")
            max_steps = max(1, spec.max_steps if spec.max_steps is not None else mode.default_max_steps)
            exit_nudge_count = 0
            empty_retry_count = 0
            malformed_retry_count = 0
            malformed_draft_exhausted = False
            finish_reason = "stop"
            abort_reason_detail: str | None = None
            final_answer_text = ""

            nudge_thresholds: set[int] = set()
            if spec.budget_nudge_enabled:
                nudge_thresholds = set(self._cfg.budget_nudge_steps)
                if self._cfg.budget_nudge_remaining_steps > 0:
                    nudge_thresholds.add(self._cfg.budget_nudge_remaining_steps)

            parallel_sem = asyncio.Semaphore(max(1, int(self._cfg.max_parallel_tools)))
            group_sems: dict[str, asyncio.Semaphore] = {
                str(grp): asyncio.Semaphore(max(1, int(lim)))
                for grp, lim in self._cfg.concurrency_limits.items()
            }

            def _step_start_payload(
                step_idx: int,
                step_id: str,
                tc_obj: ToolCall,
                spec_obj: ToolSpec | None,
                norm_args_obj: dict[str, Any],
            ) -> dict[str, Any]:
                pres = (
                    self._cfg.step_presentation_resolver(
                        ToolCallRequest(call_id=tc_obj.id, name=tc_obj.name, arguments=norm_args_obj),
                        spec_obj,
                        mode,
                        ctx,
                    )
                    if self._cfg.step_presentation_resolver is not None
                    else None
                )
                if pres is not None:
                    title = pres.title or (spec_obj.effective_display_title if spec_obj else tc_obj.name)
                    stage = pres.stage or (spec_obj.stage if spec_obj else "")
                    phase_lbl = pres.phase
                    category = pres.category or (spec_obj.pack if spec_obj else "")
                    hidden = bool(pres.hidden or (spec_obj.is_hidden_in_ui if spec_obj else False))
                    is_meta = bool(pres.is_meta or (spec_obj.is_meta if spec_obj else False))
                    args_summary = pres.args_summary
                else:
                    title = spec_obj.effective_display_title if spec_obj else tc_obj.name
                    stage = spec_obj.stage if spec_obj else ""
                    phase_lbl = ""
                    category = spec_obj.pack if spec_obj else ""
                    hidden = bool(spec_obj.is_hidden_in_ui) if spec_obj else False
                    is_meta = bool(spec_obj.is_meta) if spec_obj else False
                    args_summary = None

                payload: dict[str, Any] = {
                    "stepId": step_id,
                    "toolName": tc_obj.name,
                    "title": title,
                    "stage": stage,
                    "stepIndex": step_idx,
                    "toolCallId": tc_obj.id,
                }
                if phase_lbl:
                    payload["phase"] = phase_lbl
                if category:
                    payload["category"] = category
                if args_summary is not None:
                    payload["argsSummary"] = args_summary
                if hidden:
                    payload["hidden"] = True
                if is_meta:
                    payload["isMeta"] = True
                return payload

            # 4. 水平触发状态调谐 + System 2 ReAct 主循环
            while state.step < max_steps:
                if await _cancelled():
                    finish_reason = "cancelled"
                    break

                state.step += 1
                step = state.step
                await self._transition(state, "reconcile", reason=f"step_{step}_reconcile")

                if before_step is not None:
                    injected = list(await before_step(step, ctx))
                    if injected:
                        state.pending_external_messages.extend(injected)

                await self._reconcile_all(state)

                remaining = max_steps - step + 1
                if remaining in nudge_thresholds and step > 1:
                    if self._cfg.budget_nudge_builder is not None:
                        custom_nudge = self._cfg.budget_nudge_builder(remaining, step, max_steps, ctx)
                        if custom_nudge:
                            state.messages.append(LlmMessage.text("user", custom_nudge))
                    else:
                        notes = ctx.working_memory.render_pinned_notes()
                        nudge = f"[系统预算提示] 仅剩约 {remaining} 步预算，请尽快收敛结论。"
                        if notes:
                            nudge = f"{nudge}\n\n{notes}"
                        state.messages.append(LlmMessage.text("user", nudge))

                await self._transition(state, "call_llm", reason=f"step_{step}_llm")
                step_text_parts: list[str] = []
                step_think_parts: list[str] = []
                step_tool_calls: tuple[ToolCall, ...] = ()
                step_usage = TokenUsage()
                cancelled_mid_stream = False
                think_started_at: float | None = None
                think_done_emitted = False

                chat_client, step_options = await self._resolve_step_llm(
                    state=state,
                    is_synthesis=False,
                    default_slot=main_slot,
                )
                effective_tools = [] if state.disable_tools_for_step else state.cached_openai_tools

                if spec.stream_llm:
                    async for chunk in chat_client.stream(
                        state.messages,
                        tools=effective_tools,
                        options=step_options,
                    ):
                        if await _cancelled():
                            cancelled_mid_stream = True
                            break
                        if chunk.kind == "thinking_delta" and chunk.delta:
                            if think_started_at is None:
                                think_started_at = time.monotonic()
                            step_think_parts.append(chunk.delta)
                            yield next_frame("thinking_delta", {"delta": chunk.delta})
                        elif chunk.kind == "content_delta" and chunk.delta:
                            if step_think_parts and not think_done_emitted:
                                elapsed_ms = int((time.monotonic() - (think_started_at or time.monotonic())) * 1000)
                                yield next_frame("thinking_delta", {"delta": "", "done": True, "elapsedMs": elapsed_ms})
                                think_done_emitted = True
                            step_text_parts.append(chunk.delta)
                            yield next_frame("content_delta", {"delta": chunk.delta})
                        elif chunk.kind == "done":
                            step_tool_calls = chunk.tool_calls
                            if chunk.usage is not None:
                                step_usage = chunk.usage
                else:
                    comp_resp = await chat_client.complete(
                        state.messages,
                        tools=effective_tools,
                        options=step_options,
                    )
                    if await _cancelled():
                        cancelled_mid_stream = True
                    else:
                        if comp_resp.thinking:
                            step_think_parts.append(comp_resp.thinking)
                        if comp_resp.content:
                            step_text_parts.append(comp_resp.content)
                            yield next_frame("content_delta", {"delta": comp_resp.content})
                        step_tool_calls = comp_resp.tool_calls
                        step_usage = comp_resp.usage

                state.total_prompt_tokens += step_usage.prompt_tokens
                state.total_completion_tokens += step_usage.completion_tokens
                state.total_cached_tokens += step_usage.cached_tokens

                if cancelled_mid_stream:
                    finish_reason = "cancelled"
                    break

                if spec.stream_llm and step_think_parts and not think_done_emitted:
                    elapsed_ms = int((time.monotonic() - (think_started_at or time.monotonic())) * 1000)
                    yield next_frame("thinking_delta", {"delta": "", "done": True, "elapsedMs": elapsed_ms})

                step_text = "".join(step_text_parts)
                step_think = "".join(step_think_parts)

                # 无工具调用 -> 进入收口门禁与草稿纠偏
                if not step_tool_calls:
                    await self._transition(state, "exit_gate", reason=f"step_{step}_exit_check")
                    retry_policy = self._cfg.output_retry_policy
                    inspection = retry_policy.inspect_draft(step_text)
                    if inspection.is_malformed_draft and step_text:
                        yield next_frame("content_reset", {"reason": "internal_draft_intercept"})

                    can_retry = False
                    if inspection.is_empty:
                        eff_empty_cap = min(
                            max(0, int(self._cfg.max_empty_retries)),
                            max(0, int(retry_policy.max_retries)),
                        )
                        can_retry = retry_policy.enabled and (step < max_steps) and empty_retry_count < eff_empty_cap
                        if can_retry:
                            empty_retry_count += 1
                    elif inspection.is_malformed_draft:
                        can_retry = retry_policy.should_retry(
                            inspection,
                            retry_count=malformed_retry_count,
                            has_remaining_step_budget=(step < max_steps),
                        )
                        if can_retry:
                            malformed_retry_count += 1

                    if can_retry:
                        state.messages.append(
                            LlmMessage.text(
                                "user",
                                retry_policy.build_retry_instruction(
                                    inspection,
                                    executed_tool_steps=state.executed_tool_steps,
                                ),
                            )
                        )
                        continue

                    if inspection.is_malformed_draft:
                        malformed_draft_exhausted = True
                        final_answer_text = ""
                        break

                    if spec.run_pre_exit_gates:
                        gate_verdict = await self._pipeline.run_pre_exit_gates(step_text, mode, ctx)
                        if (
                            isinstance(gate_verdict, ExitForceContinue)
                            and exit_nudge_count < self._cfg.max_exit_nudges
                        ):
                            exit_nudge_count += 1
                            if step_text:
                                yield next_frame("content_reset", {"reason": "exit_nudge_retry"})
                            state.messages.append(LlmMessage.text("assistant", step_text))
                            state.messages.append(LlmMessage.text("user", gate_verdict.nudge_message))
                            continue
                        final_answer_text = (
                            gate_verdict.final_text if hasattr(gate_verdict, "final_text") else step_text
                        )
                    else:
                        final_answer_text = step_text

                    if self._cfg.surface_guard is not None:
                        cleaned_text = self._cfg.surface_guard.clean(final_answer_text, mode=mode.name)
                    else:
                        cleaned_text = final_answer_text

                    if step_text and cleaned_text != step_text:
                        yield next_frame("content_reset", {"reason": "exit_gate_rewrite"})
                        if cleaned_text:
                            yield next_frame("content_delta", {"delta": cleaned_text})
                    final_answer_text = cleaned_text
                    break

                # 有工具调用 -> 进入 act_tools 阶段
                await self._transition(state, "act_tools", reason=f"step_{step}_act_tools")
                state.executed_tool_steps += len(step_tool_calls)
                ctx.extras["_executed_tool_steps"] = state.executed_tool_steps

                if self._cfg.reset_monologue_before_tool_calls and step_text:
                    yield next_frame("content_reset", {"reason": "tool_call_monologue"})

                norm_calls: list[tuple[ToolCall, dict[str, Any]]] = [
                    (tc, _normalize_tool_args(tc.arguments)) for tc in step_tool_calls
                ]
                asst_blocks: list[LlmContentBlock] = []
                if step_think:
                    asst_blocks.append(LlmContentBlock(type="thinking", thinking=step_think))
                if step_text:
                    asst_blocks.append(LlmContentBlock(type="text", text=step_text))
                for tc, norm_args in norm_calls:
                    asst_blocks.append(
                        LlmContentBlock(type="tool_call", call_id=tc.id, name=tc.name, arguments=norm_args)
                    )
                assistant_tool_msg = LlmMessage(role="assistant", blocks=tuple(asst_blocks))
                state.messages.append(assistant_tool_msg)
                # 必须在 run_before_tool（可能触发 HITL 暂停）之前持久化 assistant(tool_calls)
                await _persist([assistant_tool_msg], "assistant_tool_calls")

                # 将连续且无重复签名的 concurrency_safe 工具聚合成并发批次；写工具/重复签名保持严格串行
                batches: list[tuple[bool, list[tuple[ToolCall, dict[str, Any], ToolSpec | None]]]] = []
                cur_sigs: set[tuple[str, str]] = set()
                for tc, norm_args in norm_calls:
                    t_spec = self._registry.get(tc.name)
                    safe = bool(t_spec is not None and t_spec.is_concurrency_safe)
                    sig = (tc.name, json.dumps(norm_args, ensure_ascii=False, sort_keys=True, default=str))
                    if safe and batches and batches[-1][0] and sig not in cur_sigs:
                        batches[-1][1].append((tc, norm_args, t_spec))
                        cur_sigs.add(sig)
                    elif safe:
                        batches.append((True, [(tc, norm_args, t_spec)]))
                        cur_sigs = {sig}
                    else:
                        batches.append((False, [(tc, norm_args, t_spec)]))
                        cur_sigs = set()

                abort_triggered = False
                needs_refresh = False
                handled_call_ids: set[str] = set()

                async def _fill_unhandled_tool_calls(
                    reason_text: str,
                    _norm_calls: Sequence[tuple[ToolCall, dict[str, Any]]] = norm_calls,
                    _handled: set[str] = handled_call_ids,
                ) -> None:
                    missing_msgs = [
                        LlmMessage(
                            role="tool",
                            blocks=(
                                LlmContentBlock(
                                    type="tool_result",
                                    call_id=tc_item.id,
                                    name=tc_item.name,
                                    content=reason_text,
                                    is_error=True,
                                ),
                            ),
                        )
                        for tc_item, _na in _norm_calls
                        if tc_item.id and tc_item.id not in _handled
                    ]
                    if missing_msgs:
                        for tc_item, _na in _norm_calls:
                            if tc_item.id:
                                _handled.add(tc_item.id)
                        state.messages.extend(missing_msgs)
                        await _persist(missing_msgs, "tool_results")

                for is_concurrent_batch, items in batches:
                    if await _cancelled():
                        abort_triggered = True
                        finish_reason = "cancelled"
                        await _fill_unhandled_tool_calls("（本轮对话已被用户取消，此工具调用未执行。）")
                        break

                    if not is_concurrent_batch or len(items) < 2:
                        tc, norm_args, t_spec = items[0]
                        step_id = f"step_{step}_{tc.id or uuid.uuid4().hex[:6]}"
                        yield next_frame("step_start", _step_start_payload(step, step_id, tc, t_spec, norm_args))

                        call_req = ToolCallRequest(call_id=tc.id, name=tc.name, arguments=norm_args)
                        t0 = time.monotonic()
                        before_verdict = await self._pipeline.run_before_tool(call_req, t_spec, mode, ctx)

                        if isinstance(before_verdict, ToolPauseHitl):
                            if not spec.allow_hitl:
                                before_verdict = ToolShortCircuitErr(
                                    "SUBAGENT_HITL_BLOCKED",
                                    "子代理内部禁止触发交互阻断审批",
                                )
                            else:
                                await self._emit_short_circuit_audit(
                                    tc=tc,
                                    norm_args=norm_args,
                                    spec=t_spec,
                                    step_id=step_id,
                                    t0=t0,
                                    ctx=ctx,
                                    status="blocked",
                                    ok=False,
                                    reject_reason="HITL_APPROVAL_REQUIRED",
                                )
                                yield next_frame(
                                    "step_end",
                                    {
                                        "stepId": step_id,
                                        "status": "blocked",
                                        "latencyMs": int((time.monotonic() - t0) * 1000),
                                        "summary": "等待用户交互确认",
                                    },
                                )
                                yield next_frame(
                                    "hitl_request",
                                    before_verdict.request.model_dump(by_alias=True, exclude_none=True),
                                )
                                async for ev_frame in _finalize_and_emit_done(
                                    finish_reason="hitl_paused",
                                    final_text="",
                                    usage=_usage_dict(),
                                    total_steps=step,
                                    executed_tool_steps=state.executed_tool_steps,
                                    telemetry=enriched_signals,
                                    persist_final_answer=False,
                                ):
                                    yield ev_frame
                                return

                        if isinstance(before_verdict, (ToolShortCircuitOk, ToolShortCircuitErr)):
                            step_end_payload, tool_msg = await self._resolve_short_circuit_verdict(
                                verdict=before_verdict,
                                tc=tc,
                                norm_args=norm_args,
                                spec=t_spec,
                                step_id=step_id,
                                t0=t0,
                                ctx=ctx,
                            )
                            yield next_frame("step_end", step_end_payload)
                            state.messages.append(tool_msg)
                            if tc.id:
                                handled_call_ids.add(tc.id)
                            await _persist([tool_msg], "tool_results")
                            obs_txt = tool_msg.plain_text()
                            state.last_step_observations.append(f"- {tc.name}: {obs_txt.replace(chr(10), ' ')[:200]}")
                            continue

                        eff_args = (
                            before_verdict.override_args
                            if before_verdict.override_args is not None
                            else norm_args
                        )
                        event_queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
                        prev_step_id = ctx.current_step_id
                        prev_sink = ctx.event_sink
                        ctx.current_step_id = step_id
                        ctx.event_sink = _make_queue_sink(event_queue)

                        async def _run_dispatch(
                            _name: str = tc.name,
                            _args: dict[str, Any] = eff_args,
                            _q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = event_queue,
                        ) -> Any:
                            try:
                                return await self._registry.dispatch(
                                    _name,
                                    _args,
                                    mode,
                                    ctx,
                                    excluded_names=spec.excluded_tool_names,
                                )
                            finally:
                                await _q.put(None)

                        dispatch_task = asyncio.create_task(_run_dispatch())
                        try:
                            while True:
                                item = await event_queue.get()
                                if item is None:
                                    break
                                yield next_frame(item[0], item[1])
                            exec_res = await dispatch_task
                        finally:
                            if not dispatch_task.done():
                                dispatch_task.cancel()
                                with contextlib.suppress(BaseException):
                                    await dispatch_task
                            ctx.current_step_id = prev_step_id
                            ctx.event_sink = prev_sink

                        call_req = ToolCallRequest(
                            call_id=tc.id,
                            name=tc.name,
                            arguments=eff_args,
                            scope_key=exec_res.scope_key,
                        )
                        after_outcome = await self._pipeline.run_after_tool(
                            call_req,
                            exec_res,
                            t_spec,
                            mode,
                            ctx,
                        )
                        emitted, tool_msg, out_ref = self._finalize_after_outcome(
                            tc=tc,
                            spec=t_spec,
                            step_id=step_id,
                            t0=t0,
                            exec_res=exec_res,
                            after_outcome=after_outcome,
                            ctx=ctx,
                        )
                        for ev_type, ev_payload in emitted:
                            yield next_frame(ev_type, ev_payload)
                        state.messages.append(tool_msg)
                        if tc.id:
                            handled_call_ids.add(tc.id)
                        await _persist([tool_msg], "tool_results")
                        obs_txt = tool_msg.plain_text()
                        state.last_step_observations.append(f"- {tc.name}: {obs_txt.replace(chr(10), ' ')[:200]}")

                        if self._should_refresh_tools(ctx, out_ref, exec_res):
                            needs_refresh = True

                        if out_ref.pause_hitl is not None and spec.allow_hitl:
                            yield next_frame(
                                "hitl_request",
                                out_ref.pause_hitl.model_dump(by_alias=True, exclude_none=True),
                            )
                            async for ev_frame in _finalize_and_emit_done(
                                finish_reason=out_ref.pause_finish_reason,
                                final_text="",
                                usage=_usage_dict(),
                                total_steps=step,
                                executed_tool_steps=state.executed_tool_steps,
                                telemetry=enriched_signals,
                                persist_final_answer=False,
                            ):
                                yield ev_frame
                            return

                        if out_ref.abort_loop:
                            abort_triggered = True
                            if out_ref.abort_reason:
                                finish_reason = "circuit_breaker"
                                abort_reason_detail = out_ref.abort_reason
                            else:
                                finish_reason = "max_steps"
                            await _fill_unhandled_tool_calls("（本轮达到执行上限或熔断，后续工具调用已中止。）")
                            break
                        continue

                    # >=2 并发只读工具安全批次：串行前检 -> concurrency_group 限流并发 dispatch -> 按原序后检与发帧
                    batch_entries: list[dict[str, Any]] = []
                    for tc, norm_args, t_spec in items:
                        step_id = f"step_{step}_{tc.id or uuid.uuid4().hex[:6]}"
                        yield next_frame("step_start", _step_start_payload(step, step_id, tc, t_spec, norm_args))
                        t0 = time.monotonic()
                        call_req = ToolCallRequest(call_id=tc.id, name=tc.name, arguments=norm_args)
                        before_verdict = await self._pipeline.run_before_tool(call_req, t_spec, mode, ctx)
                        if isinstance(before_verdict, ToolPauseHitl):
                            if not spec.allow_hitl:
                                before_verdict = ToolShortCircuitErr(
                                    "SUBAGENT_HITL_BLOCKED",
                                    "子代理内部禁止触发交互阻断审批",
                                )
                            else:
                                await self._emit_short_circuit_audit(
                                    tc=tc,
                                    norm_args=norm_args,
                                    spec=t_spec,
                                    step_id=step_id,
                                    t0=t0,
                                    ctx=ctx,
                                    status="blocked",
                                    ok=False,
                                    reject_reason="HITL_APPROVAL_REQUIRED",
                                )
                                yield next_frame(
                                    "step_end",
                                    {
                                        "stepId": step_id,
                                        "status": "blocked",
                                        "latencyMs": int((time.monotonic() - t0) * 1000),
                                        "summary": "等待用户交互确认",
                                    },
                                )
                                yield next_frame(
                                    "hitl_request",
                                    before_verdict.request.model_dump(by_alias=True, exclude_none=True),
                                )
                                async for ev_frame in _finalize_and_emit_done(
                                    finish_reason="hitl_paused",
                                    final_text="",
                                    usage=_usage_dict(),
                                    total_steps=step,
                                    executed_tool_steps=state.executed_tool_steps,
                                    telemetry=enriched_signals,
                                    persist_final_answer=False,
                                ):
                                    yield ev_frame
                                return
                        batch_entries.append(
                            {
                                "tc": tc,
                                "norm_args": norm_args,
                                "spec": t_spec,
                                "step_id": step_id,
                                "t0": t0,
                                "verdict": before_verdict,
                            }
                        )

                    shared_queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
                    runnable_indices: list[int] = [
                        idx
                        for idx, ent in enumerate(batch_entries)
                        if not isinstance(ent["verdict"], (ToolShortCircuitOk, ToolShortCircuitErr))
                    ]
                    pending_completions = len(runnable_indices)
                    concurrent_results: dict[int, ToolResult] = {}

                    async def _exec_one(
                        idx: int,
                        ent: dict[str, Any],
                        _q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = shared_queue,
                        _out: dict[int, ToolResult] = concurrent_results,
                    ) -> None:
                        tc_obj = ent["tc"]
                        spec_obj: ToolSpec | None = ent["spec"]
                        bv = ent["verdict"]
                        eff = bv.override_args if bv.override_args is not None else ent["norm_args"]
                        grp_sem = (
                            group_sems.get(spec_obj.concurrency_group)
                            if spec_obj and spec_obj.concurrency_group
                            else None
                        )
                        iso_ctx = replace(ctx, current_step_id=ent["step_id"], event_sink=_make_queue_sink(_q))
                        try:
                            async with parallel_sem:
                                async with (grp_sem if grp_sem is not None else contextlib.nullcontext()):
                                    res = await self._registry.dispatch(
                                        tc_obj.name,
                                        eff,
                                        mode,
                                        iso_ctx,
                                        excluded_names=spec.excluded_tool_names,
                                    )
                                    _out[idx] = res
                        finally:
                            await _q.put(None)

                    tasks = [asyncio.create_task(_exec_one(idx, batch_entries[idx])) for idx in runnable_indices]
                    try:
                        while pending_completions > 0:
                            item = await shared_queue.get()
                            if item is None:
                                pending_completions -= 1
                                continue
                            yield next_frame(item[0], item[1])
                        if tasks:
                            await asyncio.gather(*tasks)
                    finally:
                        pending_tasks = [t for t in tasks if not t.done()]
                        for t in pending_tasks:
                            t.cancel()
                        if pending_tasks:
                            with contextlib.suppress(BaseException):
                                await asyncio.gather(*pending_tasks, return_exceptions=True)

                    for idx, ent in enumerate(batch_entries):
                        tc = ent["tc"]
                        norm_args = ent["norm_args"]
                        t_spec = ent["spec"]
                        step_id = ent["step_id"]
                        t0 = ent["t0"]
                        bv = ent["verdict"]

                        if isinstance(bv, (ToolShortCircuitOk, ToolShortCircuitErr)):
                            step_end_payload, tool_msg = await self._resolve_short_circuit_verdict(
                                verdict=bv,
                                tc=tc,
                                norm_args=norm_args,
                                spec=t_spec,
                                step_id=step_id,
                                t0=t0,
                                ctx=ctx,
                            )
                            yield next_frame("step_end", step_end_payload)
                            state.messages.append(tool_msg)
                            if tc.id:
                                handled_call_ids.add(tc.id)
                            await _persist([tool_msg], "tool_results")
                            obs_txt = tool_msg.plain_text()
                            state.last_step_observations.append(f"- {tc.name}: {obs_txt.replace(chr(10), ' ')[:200]}")
                            continue

                        eff_args = bv.override_args if bv.override_args is not None else norm_args
                        exec_res = concurrent_results[idx]
                        call_req = ToolCallRequest(
                            call_id=tc.id,
                            name=tc.name,
                            arguments=eff_args,
                            scope_key=exec_res.scope_key,
                        )
                        after_outcome = await self._pipeline.run_after_tool(
                            call_req,
                            exec_res,
                            t_spec,
                            mode,
                            ctx,
                        )
                        emitted, tool_msg, out_ref = self._finalize_after_outcome(
                            tc=tc,
                            spec=t_spec,
                            step_id=step_id,
                            t0=t0,
                            exec_res=exec_res,
                            after_outcome=after_outcome,
                            ctx=ctx,
                        )
                        for ev_type, ev_payload in emitted:
                            yield next_frame(ev_type, ev_payload)
                        state.messages.append(tool_msg)
                        if tc.id:
                            handled_call_ids.add(tc.id)
                        await _persist([tool_msg], "tool_results")
                        obs_txt = tool_msg.plain_text()
                        state.last_step_observations.append(f"- {tc.name}: {obs_txt.replace(chr(10), ' ')[:200]}")

                        if self._should_refresh_tools(ctx, out_ref, exec_res):
                            needs_refresh = True

                        if out_ref.pause_hitl is not None and spec.allow_hitl:
                            yield next_frame(
                                "hitl_request",
                                out_ref.pause_hitl.model_dump(by_alias=True, exclude_none=True),
                            )
                            async for ev_frame in _finalize_and_emit_done(
                                finish_reason=out_ref.pause_finish_reason,
                                final_text="",
                                usage=_usage_dict(),
                                total_steps=step,
                                executed_tool_steps=state.executed_tool_steps,
                                telemetry=enriched_signals,
                                persist_final_answer=False,
                            ):
                                yield ev_frame
                            return

                        if out_ref.abort_loop:
                            abort_triggered = True
                            if out_ref.abort_reason:
                                finish_reason = "circuit_breaker"
                                abort_reason_detail = out_ref.abort_reason
                            else:
                                finish_reason = "max_steps"
                            await _fill_unhandled_tool_calls("（本轮达到执行上限或熔断，后续工具调用已中止。）")
                            break

                    if abort_triggered:
                        break

                if abort_triggered:
                    break

                if needs_refresh:
                    state.tools_dirty = True
            else:
                finish_reason = "max_steps"

            # 5. 无工具安全收口与结构化兜底（已取消除外）
            if finish_reason != "cancelled" and not final_answer_text and (
                finish_reason in ("max_steps", "circuit_breaker")
                or malformed_draft_exhausted
                or empty_retry_count > 0
            ):
                retry_policy = self._cfg.output_retry_policy
                surface_guard = self._cfg.surface_guard or OutputSurfaceGuard()
                fallback_builder = self._cfg.fallback_builder or StructuredFallbackBuilder(surface_guard=surface_guard)
                notes = ctx.working_memory.render_pinned_notes()
                tripped = list(ctx.working_memory.tripped_scopes.keys())
                failure_reasons = [f"{k}：{v}" for k, v in ctx.working_memory.tripped_scopes.items()]
                chart_ids = list(ctx.extras.get("emitted_chart_ids") or ())
                summary_prompt = spec.synthesis_prompt_override or fallback_builder.build_synthesis_prompt(
                    user_message=turn.message,
                    mode=mode.name,
                    stop_reason=(finish_reason if finish_reason in ("max_steps", "circuit_breaker") else "empty_reply"),
                    checked_scopes=tripped,
                    failure_reasons=failure_reasons,
                    chart_ids=chart_ids,
                    extra_hard_rules=[notes] if notes else (),
                )
                synth_client, synth_opts = await self._resolve_step_llm(
                    state=state,
                    is_synthesis=True,
                    default_slot=main_slot,
                )
                synth_raw = ""
                streamed_deltas = False
                if self._cfg.stream_synthesis and spec.stream_llm:
                    synth_parts: list[str] = []
                    synth_usage = TokenUsage()
                    try:
                        async for chunk in synth_client.stream(
                            state.messages + [LlmMessage.text("user", summary_prompt)],
                            tools=(),
                            options=synth_opts,
                        ):
                            if chunk.kind == "content_delta" and chunk.delta:
                                synth_parts.append(chunk.delta)
                                streamed_deltas = True
                                yield next_frame("content_delta", {"delta": chunk.delta})
                            elif chunk.kind == "done" and chunk.usage is not None:
                                synth_usage = chunk.usage
                        state.total_prompt_tokens += synth_usage.prompt_tokens
                        state.total_completion_tokens += synth_usage.completion_tokens
                        state.total_cached_tokens += synth_usage.cached_tokens
                        synth_raw = "".join(synth_parts)
                    except Exception:
                        synth_raw = ""
                else:
                    try:
                        resp = await synth_client.complete(
                            state.messages + [LlmMessage.text("user", summary_prompt)],
                            tools=(),
                            options=synth_opts,
                        )
                        state.total_prompt_tokens += resp.usage.prompt_tokens
                        state.total_completion_tokens += resp.usage.completion_tokens
                        state.total_cached_tokens += resp.usage.cached_tokens
                        synth_raw = resp.content
                    except Exception:
                        synth_raw = ""

                synth_inspect = retry_policy.inspect_draft(synth_raw)
                if synth_inspect.is_empty or synth_inspect.is_malformed_draft:
                    if spec.is_subagent:
                        final_text = ""
                    else:
                        final_text = fallback_builder.build_fallback_text(
                            user_message=turn.message,
                            mode=mode.name,
                            checked_scopes=tripped,
                            failure_reasons=failure_reasons,
                            chart_ids=chart_ids,
                        )
                    if streamed_deltas:
                        yield next_frame("content_reset", {"reason": "invalid_synthesis_draft"})
                    if final_text:
                        yield next_frame("content_delta", {"delta": final_text})
                else:
                    if spec.run_pre_exit_gates:
                        gate_out = await self._pipeline.run_pre_exit_gates(synth_raw, mode, ctx)
                        cand_text = gate_out.final_text if hasattr(gate_out, "final_text") else synth_raw
                    else:
                        cand_text = synth_raw
                    final_text = surface_guard.clean(cand_text, mode=mode.name)
                    cand_inspect = retry_policy.inspect_draft(final_text)
                    if cand_inspect.is_empty or cand_inspect.is_malformed_draft:
                        final_text = (
                            ""
                            if spec.is_subagent
                            else fallback_builder.build_fallback_text(
                                user_message=turn.message,
                                mode=mode.name,
                                checked_scopes=tripped,
                                failure_reasons=failure_reasons,
                                chart_ids=chart_ids,
                            )
                        )
                        if streamed_deltas:
                            yield next_frame("content_reset", {"reason": "invalid_synthesis_draft"})
                        if final_text:
                            yield next_frame("content_delta", {"delta": final_text})
                    elif not streamed_deltas:
                        if final_text:
                            yield next_frame("content_delta", {"delta": final_text})
                    elif final_text != synth_raw:
                        yield next_frame("content_reset", {"reason": "exit_gate_rewrite"})
                        if final_text:
                            yield next_frame("content_delta", {"delta": final_text})
                final_answer_text = final_text

            if spec.is_subagent and state.last_step_observations and not final_answer_text:
                enriched_signals["subagentObservations"] = list(state.last_step_observations)

            async for ev_frame in _finalize_and_emit_done(
                finish_reason=finish_reason,
                final_text=final_answer_text,
                usage=_usage_dict(),
                total_steps=state.step,
                executed_tool_steps=state.executed_tool_steps,
                telemetry=enriched_signals,
                reason_detail=abort_reason_detail,
                persist_final_answer=bool(final_answer_text),
            ):
                yield ev_frame

        try:
            async for frame in _execute_turn():
                yield frame
        except asyncio.CancelledError:
            await self._transition(state, "cancelled", reason="task_cancelled")
            raise
        except Exception as exc:
            await self._transition(state, "failed", reason=type(exc).__name__)
            err_outcome = await self._pipeline.run_turn_error_hooks(exc, turn, mode, ctx)
            if err_outcome is None:
                raise
            for extra_ev in err_outcome.extra_events:
                ev_type = str(extra_ev.get("event") or "error")
                ev_payload = dict(extra_ev.get("data") or extra_ev)
                yield next_frame(ev_type, ev_payload)
            yield next_frame(
                "error",
                {
                    "errorCode": err_outcome.error_code,
                    "message": err_outcome.message,
                    "retryable": err_outcome.retryable,
                },
            )
