"""System 2 ReAct 主循环门面（基于 ReconcileLoopKernel 水平触发内核）。"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from tidaltolabs.agent_protocol import SseEventFrame

from tidaltolabs.agent_core.compaction import ContextGovernance
from tidaltolabs.agent_core.context import AgentContext, TurnInput
from tidaltolabs.agent_core.hooks import DecisionPipeline
from tidaltolabs.agent_core.kernel import (
    BeforeStepCallback,
    BudgetNudgeBuilder,
    LoopConfig,
    MicroCompactedCallback,
    OnStepPersistedCallback,
    ReconcileLoopKernel,
    RunStartedExtraBuilder,
    StateReconciler,
    StepLlmDirective,
    StepOptionsContext,
    StepOptionsResolver,
    StepPresentation,
    StepPresentationResolver,
    ThinkingDowngradePolicy,
    TransitionListener,
    TurnSpec,
    _make_queue_sink,
    _normalize_tool_args,
    compose_tool_observation,
    normalize_tool_args,
)
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.tools import ToolRegistry

__all__ = [
    "AgentLoopEngine",
    "BeforeStepCallback",
    "BudgetNudgeBuilder",
    "LoopConfig",
    "MicroCompactedCallback",
    "OnStepPersistedCallback",
    "RunStartedExtraBuilder",
    "StepLlmDirective",
    "StepOptionsContext",
    "StepOptionsResolver",
    "StepPresentation",
    "StepPresentationResolver",
    "ThinkingDowngradePolicy",
    "_make_queue_sink",
    "_normalize_tool_args",
    "compose_tool_observation",
    "normalize_tool_args",
]


class AgentLoopEngine:
    """System 2 ReAct 编排引擎门面，底层委托给同构 `ReconcileLoopKernel`。"""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        pipeline: DecisionPipeline,
        compaction: ContextGovernance | None = None,
        config: LoopConfig | None = None,
        kernel: ReconcileLoopKernel | None = None,
    ) -> None:
        self._registry = registry
        self._pipeline = pipeline
        self._compaction = compaction or ContextGovernance()
        self._cfg = config or LoopConfig()
        self.kernel = kernel or ReconcileLoopKernel(
            registry=self._registry,
            pipeline=self._pipeline,
            compaction=self._compaction,
            config=self._cfg,
        )

    def register_reconciler(self, reconciler: StateReconciler) -> None:
        """向底层水平触发内核注册自定义状态协调器。"""
        self.kernel.register_reconciler(reconciler)

    def add_transition_listener(self, listener: TransitionListener) -> None:
        """向底层水平触发内核添加状态跃迁观测监听器。"""
        self.kernel.add_transition_listener(listener)

    @staticmethod
    def _make_frame(seq: int, event_name: str, payload: dict[str, Any]) -> SseEventFrame:
        return ReconcileLoopKernel._make_frame(seq, event_name, payload)

    async def stream_spec(
        self,
        spec: TurnSpec,
        ctx: AgentContext,
        *,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
        before_step: BeforeStepCallback | None = None,
        on_step_persisted: OnStepPersistedCallback | None = None,
    ) -> AsyncIterator[SseEventFrame]:
        """按统一 `TurnSpec` 契约执行并产出 SSE v1 帧流。"""
        async for frame in self.kernel.stream_spec(
            spec,
            ctx,
            is_cancelled=is_cancelled,
            before_step=before_step,
            on_step_persisted=on_step_persisted,
        ):
            yield frame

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
        """执行单轮对话控制流并持续产出强类型 SSE v1 事件帧。"""
        async for frame in self.kernel.stream_turn(
            turn,
            mode,
            ctx,
            is_cancelled=is_cancelled,
            before_step=before_step,
            on_step_persisted=on_step_persisted,
        ):
            yield frame
