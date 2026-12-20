"""K8s 水平触发状态协调内核（ReconcileLoopKernel）与表驱动 12 态同构控制流。"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from dataclasses import replace
from typing import Any

from tidaltolabs.agent_llm import ChatOptions
from tidaltolabs.agent_protocol import TERMINAL_TURN_PHASES, SseEventFrame, TransitionRecord, TurnPhase

from tidaltolabs.agent_core.compaction import ContextGovernance, estimate_messages_tokens
from tidaltolabs.agent_core.context import AgentContext, TurnInput, TurnUsageState
from tidaltolabs.agent_core.hooks import DecisionPipeline, FailurePolicy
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
from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog
from tidaltolabs.agent_core.reconcilers import (
    RECONCILER_ORDER_BUDGET_NUDGE,
    RECONCILER_ORDER_CONTEXT_BUDGET,
    RECONCILER_ORDER_CUSTOM_DEFAULT,
    RECONCILER_ORDER_EXTERNAL_MESSAGES,
    RECONCILER_ORDER_PROTOCOL_PAIRING,
    RECONCILER_ORDER_THINKING_POLICY,
    RECONCILER_ORDER_TOOL_VISIBILITY,
    BudgetNudgeReconciler,
    ContextBudgetReconciler,
    ExternalMessageReconciler,
    ProtocolPairingReconciler,
    ThinkingPolicyReconciler,
    ToolVisibilityReconciler,
)
from tidaltolabs.agent_core.state import (
    MAIN_TURN_PROFILE,
    SUBAGENT_PROFILE,
    BeforeStepCallback,
    BudgetNudgeBuilder,
    CompactionState,
    ExecutionProfile,
    LoopConfig,
    MicroCompactedCallback,
    OnStepPersistedCallback,
    ReconcileResult,
    RetryState,
    RunStartedExtraBuilder,
    StateReconciler,
    StepLlmDirective,
    StepOptionsContext,
    StepOptionsResolver,
    ThinkingDowngradePolicy,
    ToolVisibilityState,
    TransitionListener,
    TurnSpec,
    TurnState,
)
from tidaltolabs.agent_core.tool_batch import (
    StepPresentation,
    StepPresentationResolver,
    ToolBatchExecutor,
    compose_tool_observation,
    normalize_tool_args,
)
from tidaltolabs.agent_core.tool_graph import ToolGraph
from tidaltolabs.agent_core.tools import ToolRegistry

logger = logging.getLogger(__name__)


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
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        self._registry = registry
        self._pipeline = pipeline
        self._cfg = config or LoopConfig()
        self._catalog: PromptCatalog = (
            prompt_catalog
            or self._cfg.prompt_catalog
            or (compaction.prompt_catalog if compaction is not None else None)
            or DEFAULT_PROMPT_CATALOG
        )
        self._compaction = compaction or ContextGovernance(prompt_catalog=self._catalog)
        self._tool_graph = tool_graph
        self._visibility_reconciler = ToolVisibilityReconciler(
            self._registry,
            tool_graph=self._tool_graph,
            prompt_catalog=self._catalog,
            disclosure_mode=self._cfg.disclosure_mode,
        )
        self._budget_reconciler = ContextBudgetReconciler(
            self._compaction,
            on_micro_compacted=self._cfg.on_micro_compacted,
            prompt_catalog=self._catalog,
        )
        self._reconcilers: list[StateReconciler] = [
            ExternalMessageReconciler(),
            BudgetNudgeReconciler(self._cfg, prompt_catalog=self._catalog),
            self._visibility_reconciler,
            self._budget_reconciler,
            ThinkingPolicyReconciler(self._cfg),
            ProtocolPairingReconciler(prompt_catalog=self._catalog),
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

    @property
    def pipeline(self) -> DecisionPipeline:
        """只读返回当前内核绑定的 System 0 决策链。"""
        return self._pipeline

    def set_tool_graph(self, tool_graph: ToolGraph | None) -> None:
        """为内核与工具可见性协调器动态注入最新的 ToolGraph。"""
        self._tool_graph = tool_graph
        self._visibility_reconciler.set_tool_graph(tool_graph)

    def register_reconciler(self, reconciler: StateReconciler) -> None:
        """注册自定义 `StateReconciler` 并按 `order` 排序。"""
        self._custom_reconcilers.append(reconciler)
        self._reconcilers.append(reconciler)
        self._reconcilers.sort(key=lambda r: r.order)

    def with_pipeline(self, pipeline: DecisionPipeline) -> ReconcileLoopKernel:
        """基于当前内核完整继承注册表、配置、ToolGraph、监听器与自定义协调器，仅替换 Hook 责任链。"""
        eff_mode = self._visibility_reconciler._disclosure_mode
        eff_cfg = (
            replace(self._cfg, disclosure_mode=eff_mode)
            if self._cfg.disclosure_mode != eff_mode
            else self._cfg
        )
        return ReconcileLoopKernel(
            registry=self._registry,
            pipeline=pipeline,
            compaction=self._compaction,
            config=eff_cfg,
            reconcilers=tuple(self._custom_reconcilers),
            transition_listeners=tuple(self._transition_listeners),
            tool_graph=self._tool_graph,
            prompt_catalog=self._catalog,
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
                logger.warning("[agent-core] TransitionListener exception ignored", exc_info=True)
        return rec

    async def _reconcile_all(self, state: TurnState) -> list[ReconcileResult]:
        results: list[ReconcileResult] = []
        max_passes = max(1, int(self._cfg.max_reconcile_passes))
        pending_requeue = False
        # P1-5：每步仅重置一次 budget_nudged_steps 并缓存其尾注；每趟清空尾注后回填，防自定义尾注叠加与重复回调
        state.compaction.budget_nudged_steps.discard(state.step)
        saved_budget_msgs: list[Any] = []
        seen_events: set[tuple[str, str]] = set()
        for pass_idx in range(max_passes):
            state.ephemeral_tail_messages.clear()
            if saved_budget_msgs:
                state.ephemeral_tail_messages.extend(saved_budget_msgs)
            should_requeue = False
            for rec in self._reconcilers:
                policy: FailurePolicy = rec.failure_policy
                try:
                    tail_before = len(state.ephemeral_tail_messages)
                    res = await rec.reconcile(state)
                    if (
                        isinstance(rec, BudgetNudgeReconciler)
                        and len(state.ephemeral_tail_messages) > tail_before
                    ):
                        saved_budget_msgs.extend(state.ephemeral_tail_messages[tail_before:])
                    if res is not None:
                        if res.events:
                            deduped_events: list[tuple[str, dict[str, Any]]] = []
                            for ev_type, ev_payload in res.events:
                                ev_key = (
                                    ev_type,
                                    json.dumps(ev_payload, sort_keys=True, ensure_ascii=False, default=str),
                                )
                                if ev_key not in seen_events:
                                    seen_events.add(ev_key)
                                    deduped_events.append((ev_type, ev_payload))
                            if len(deduped_events) != len(res.events):
                                res = ReconcileResult(
                                    changed=res.changed,
                                    reason=res.reason,
                                    requeue=res.requeue,
                                    events=tuple(deduped_events),
                                )
                        results.append(res)
                        if res.requeue:
                            should_requeue = True
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "[agent-core] StateReconciler %s failed (policy=%s): %s",
                        getattr(rec, "name", type(rec).__name__),
                        policy,
                        exc,
                        exc_info=True,
                    )
                    if policy == "fail_closed":
                        raise
            pending_requeue = should_requeue
            if not should_requeue or pass_idx + 1 >= max_passes:
                break
        if pending_requeue:
            logger.warning(
                "[agent-core] Reconcile loop reached max_reconcile_passes=%d with pending requeue (step=%d)",
                max_passes,
                state.step,
            )
        return results

    async def _resolve_step_llm(
        self,
        *,
        state: TurnState,
        is_synthesis: bool,
        default_slot: str,
    ) -> tuple[Any, ChatOptions, str]:
        """解析单步推理或收口总结使用的模型客户端、ChatOptions 与真实生效槽位。"""
        est_tokens = estimate_messages_tokens(state.messages) + estimate_messages_tokens(state.ephemeral_tail_messages)
        base_enable = state.effective_enable_thinking if not is_synthesis else False
        if self._cfg.step_options_resolver is not None:
            step_ctx = StepOptionsContext(
                step=state.step,
                is_synthesis=is_synthesis,
                estimated_tokens=est_tokens,
                total_prompt_tokens=state.usage.prompt_tokens,
                total_completion_tokens=state.usage.completion_tokens,
                total_cached_tokens=state.usage.cached_tokens,
                executed_tool_steps=state.usage.executed_tool_steps,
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
    ) -> AsyncGenerator[SseEventFrame, None]:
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
    ) -> AsyncGenerator[SseEventFrame, None]:
        """执行任意 `TurnSpec`（主代理或子代理）并持续产出强类型 SSE v1 事件帧。"""
        mode = spec.mode
        # 每轮创建全新共享 TurnUsageState 绑定至 ctx.usage 与 state.usage，finally 不覆写回旧空对象
        turn_usage = TurnUsageState()
        ctx.usage = turn_usage
        # 每轮启动时复位步号，避免跨轮复用 AgentContext 时残留上一轮步号
        ctx.step = 0
        init_thinking = spec.enable_thinking if spec.enable_thinking is not None else self._cfg.enable_thinking
        state = TurnState(
            spec=spec,
            mode=mode,
            ctx=ctx,
            effective_enable_thinking=init_thinking,
            usage=turn_usage,
        )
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
            default_tool_timeout_sec=self._cfg.default_tool_timeout_sec,
            prompt_catalog=self._catalog,
            emit_hitl_waiting_placeholder=self._cfg.emit_hitl_waiting_placeholder,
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

        prev_cancel_fn = ctx.is_cancelled_fn
        prev_active_mode = ctx.active_mode
        prev_turn_id = ctx.turn_id
        if is_cancelled is not None:
            ctx.is_cancelled_fn = is_cancelled
        ctx.active_mode = mode
        ctx.turn_id = uuid.uuid4().hex[:12]

        try:
            while state.phase not in TERMINAL_TURN_PHASES:
                handler = self._phase_handlers.get(state.phase)
                if handler is None:
                    raise RuntimeError(f"No PhaseHandler registered for phase {state.phase!r}")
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
                raw_data = extra_ev["data"] if "data" in extra_ev and extra_ev["data"] is not None else extra_ev
                ev_payload = dict(raw_data)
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
            ctx.is_cancelled_fn = prev_cancel_fn
            ctx.active_mode = prev_active_mode
            ctx.turn_id = prev_turn_id


__all__ = [
    "MAIN_TURN_PROFILE",
    "RECONCILER_ORDER_BUDGET_NUDGE",
    "RECONCILER_ORDER_CONTEXT_BUDGET",
    "RECONCILER_ORDER_CUSTOM_DEFAULT",
    "RECONCILER_ORDER_EXTERNAL_MESSAGES",
    "RECONCILER_ORDER_PROTOCOL_PAIRING",
    "RECONCILER_ORDER_THINKING_POLICY",
    "RECONCILER_ORDER_TOOL_VISIBILITY",
    "SUBAGENT_PROFILE",
    "BeforeStepCallback",
    "BudgetNudgeBuilder",
    "BudgetNudgeReconciler",
    "CompactionState",
    "ContextBudgetReconciler",
    "ExecutionProfile",
    "ExternalMessageReconciler",
    "LoopConfig",
    "MicroCompactedCallback",
    "OnStepPersistedCallback",
    "ProtocolPairingReconciler",
    "ReconcileLoopKernel",
    "ReconcileResult",
    "RetryState",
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
    "ToolVisibilityState",
    "TransitionListener",
    "TurnSpec",
    "TurnState",
    "compose_tool_observation",
    "normalize_tool_args",
]
