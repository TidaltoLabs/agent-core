"""单轮正交子状态、不可变执行档案（ExecutionProfile）、配置与协调器协议。"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from tidaltolabs.agent_llm import ChatOptions, LlmMessage, ToolCall
from tidaltolabs.agent_protocol import (
    TERMINAL_TURN_PHASES,
    HitlRequestPayload,
    TransitionRecord,
    TurnPhase,
    validate_transition,
)

from tidaltolabs.agent_core.compaction import BudgetTier
from tidaltolabs.agent_core.context import AgentContext, TurnInput, TurnUsageState
from tidaltolabs.agent_core.hooks import FailurePolicy, TurnErrorOutcome
from tidaltolabs.agent_core.output_guard import (
    OutputRetryPolicy,
    OutputSurfaceGuard,
    StructuredFallbackBuilder,
)
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.prompts import PromptCatalog
from tidaltolabs.agent_core.tool_batch import StepPresentationResolver
from tidaltolabs.agent_core.tools import ToolSpec

#: 步前外部消息注入回调（入参：当前 step_index 与 ctx，返回待追加到消息序列的 LlmMessage 列表）
BeforeStepCallback = Callable[[int, AgentContext], Awaitable[Sequence[LlmMessage]]]
#: 步级消息持久化回调（入参：刚产出的消息序列与节点类型如 assistant_tool_calls/tool_results/final_answer）
OnStepPersistedCallback = Callable[[Sequence[LlmMessage], str], Awaitable[None]]


@dataclass(frozen=True)
class ExecutionProfile:
    """不可变轮次执行能力档案（取代 TurnSpec 上的 9 个散落布尔开关）。"""

    name: str = "main"
    is_subagent: bool = False  # 仅作 phase_changed 协议元数据标签，严禁在 phases/* 做控制流 if 判断
    enforce_mode_access: bool = True
    emit_run_started: bool = True
    include_run_started_extras: bool = True
    run_pre_turn_guards: bool = True
    run_turn_routers: bool = True
    stream_llm: bool = True
    allow_hitl: bool = True
    budget_nudge_enabled: bool = True
    run_pre_exit_gates: bool = True
    synthesize_on_empty_reply: bool = True
    use_structured_fallback: bool = True
    run_turn_finalizers: bool = True
    emit_observations_on_empty_reply: bool = False


MAIN_TURN_PROFILE = ExecutionProfile(name="main")
SUBAGENT_PROFILE = ExecutionProfile(
    name="subagent",
    is_subagent=True,
    enforce_mode_access=False,
    emit_run_started=True,
    include_run_started_extras=False,
    run_pre_turn_guards=False,
    run_turn_routers=False,
    stream_llm=False,
    allow_hitl=False,
    budget_nudge_enabled=False,
    run_pre_exit_gates=False,
    synthesize_on_empty_reply=False,
    use_structured_fallback=False,
    run_turn_finalizers=False,
    emit_observations_on_empty_reply=True,
)


@dataclass
class CompactionState:
    """单轮上下文预算与三层压缩状态正交子对象。"""

    budget_tier: BudgetTier = 0
    tier1_helped_last: bool = True
    tier2_helped_last: bool = True
    tier2_failed: bool = False
    last_compacted_msg_count: int = 0
    rolling_summary: str | None = None
    compacted_layers: list[str] = field(default_factory=list)
    budget_nudged_steps: set[int] = field(default_factory=set)
    context_window_override: int | None = None


@dataclass
class ToolVisibilityState:
    """单轮可见工具集与指纹缓存正交子对象。"""

    dirty: bool = True
    visible_specs: list[ToolSpec] = field(default_factory=list)
    openai_tools: list[dict[str, Any]] = field(default_factory=list)
    desired_fingerprint: str = ""
    resolved_fingerprint: str = ""
    disable_for_step: bool = False


@dataclass
class RetryState:
    """单轮输出重试与出口催办计数正交子对象（单一事实来源）。"""

    empty_retries: int = 0
    exit_nudges: int = 0
    malformed_retries: int = 0
    budget: dict[str, int] = field(default_factory=dict)

    def record_empty(self) -> int:
        """递增空输出重试计数并同步写入观测字典。"""
        self.empty_retries += 1
        self.budget["empty"] = self.empty_retries
        return self.empty_retries

    def record_exit_nudge(self) -> int:
        """递增出口催办重试计数并同步写入观测字典。"""
        self.exit_nudges += 1
        self.budget["exit_nudge"] = self.exit_nudges
        return self.exit_nudges

    def record_malformed(self) -> int:
        """递增畸形草稿重试计数并同步写入观测字典。"""
        self.malformed_retries += 1
        self.budget["malformed"] = self.malformed_retries
        return self.malformed_retries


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
    """主循环执行配置（支持并发分组限流、工具超时、思考降级、输出守卫与提示词目录注入）。"""

    budget_nudge_remaining_steps: int = 2
    budget_nudge_steps: tuple[int, ...] = ()
    max_exit_nudges: int = 1
    max_empty_retries: int = 1
    enable_thinking: bool = True
    thinking_policy: ThinkingDowngradePolicy | None = None
    reset_monologue_before_tool_calls: bool = False
    concurrency_limits: Mapping[str, int] = field(default_factory=dict)
    max_parallel_tools: int = 8
    default_tool_timeout_sec: float | None = 60.0
    output_retry_policy: OutputRetryPolicy = field(default_factory=OutputRetryPolicy)
    surface_guard: OutputSurfaceGuard | None = None
    fallback_builder: StructuredFallbackBuilder | None = None
    step_options_resolver: StepOptionsResolver | None = None
    step_presentation_resolver: StepPresentationResolver | None = None
    budget_nudge_builder: BudgetNudgeBuilder | None = None
    on_micro_compacted: MicroCompactedCallback | None = None
    run_started_extra_builder: RunStartedExtraBuilder | None = None
    stream_synthesis: bool = False
    max_reconcile_passes: int = 2
    prompt_catalog: PromptCatalog | None = None


@dataclass(frozen=True)
class TurnSpec:
    """主代理与子代理共享的不可变轮次规格声明（以 ExecutionProfile 替代散落开关）。"""

    turn_input: TurnInput
    mode: ModeSpec
    profile: ExecutionProfile = MAIN_TURN_PROFILE
    system_prompt_override: str | None = None
    max_steps: int | None = None
    default_slot: str | None = None
    enable_thinking: bool | None = None
    locked_tools: Sequence[ToolSpec] | None = None
    excluded_tool_names: frozenset[str] = field(default_factory=frozenset)
    synthesis_prompt_override: str | None = None
    context_window: int | None = None
    micro_compact_trigger_tokens: int | None = None
    overflow_hard_limit_tokens: int | None = None
    annotate_tool_graph: bool = True
    initial_user_suffix_blocks: tuple[str, ...] = ()


@dataclass
class TurnState:
    """单轮状态机与水平触发调谐循环的强类型唯一观测状态（无双向代理属性）。"""

    spec: TurnSpec
    mode: ModeSpec
    ctx: AgentContext
    phase: TurnPhase = "ingress"
    transitions: list[TransitionRecord] = field(default_factory=list)
    step: int = 0
    messages: list[LlmMessage] = field(default_factory=list)
    ephemeral_tail_messages: list[LlmMessage] = field(default_factory=list)
    route_hints: dict[str, Any] = field(default_factory=dict)
    effective_enable_thinking: bool = True
    pending_external_messages: list[LlmMessage] = field(default_factory=list)
    last_step_observations: list[str] = field(default_factory=list)
    pending_tool_calls: tuple[ToolCall, ...] = ()
    pending_hitl: HitlRequestPayload | None = None
    draft_text: str = ""
    draft_thinking: str = ""
    terminal_reason: str = "stop"
    reason_detail: str | None = None
    error_outcome: TurnErrorOutcome | None = None
    active_llm_slot: str | None = None
    active_provider_id: str | None = None
    usage: TurnUsageState = field(default_factory=TurnUsageState)
    compaction: CompactionState = field(default_factory=CompactionState)
    tools: ToolVisibilityState = field(default_factory=ToolVisibilityState)
    retries: RetryState = field(default_factory=RetryState)

    def __init__(
        self,
        spec: TurnSpec,
        mode: ModeSpec,
        ctx: AgentContext,
        *,
        phase: TurnPhase = "ingress",
        transitions: list[TransitionRecord] | None = None,
        step: int = 0,
        messages: list[LlmMessage] | None = None,
        ephemeral_tail_messages: list[LlmMessage] | None = None,
        route_hints: dict[str, Any] | None = None,
        effective_enable_thinking: bool = True,
        pending_external_messages: list[LlmMessage] | None = None,
        last_step_observations: list[str] | None = None,
        pending_tool_calls: tuple[ToolCall, ...] = (),
        pending_hitl: HitlRequestPayload | None = None,
        draft_text: str = "",
        draft_thinking: str = "",
        terminal_reason: str = "stop",
        reason_detail: str | None = None,
        error_outcome: TurnErrorOutcome | None = None,
        active_llm_slot: str | None = None,
        active_provider_id: str | None = None,
        usage: TurnUsageState | None = None,
        compaction: CompactionState | None = None,
        tools: ToolVisibilityState | None = None,
        retries: RetryState | None = None,
    ) -> None:
        self.spec = spec
        self.mode = mode
        self.ctx = ctx
        self.phase = phase
        self.transitions = list(transitions) if transitions is not None else []
        self.step = step
        self.messages = list(messages) if messages is not None else []
        self.ephemeral_tail_messages = (
            list(ephemeral_tail_messages) if ephemeral_tail_messages is not None else []
        )
        self.route_hints = dict(route_hints) if route_hints is not None else {}
        self.effective_enable_thinking = effective_enable_thinking
        self.pending_external_messages = (
            list(pending_external_messages) if pending_external_messages is not None else []
        )
        self.last_step_observations = (
            list(last_step_observations) if last_step_observations is not None else []
        )
        self.pending_tool_calls = pending_tool_calls
        self.pending_hitl = pending_hitl
        self.draft_text = draft_text
        self.draft_thinking = draft_thinking
        self.terminal_reason = terminal_reason
        self.reason_detail = reason_detail
        self.error_outcome = error_outcome
        self.active_llm_slot = active_llm_slot
        self.active_provider_id = active_provider_id
        # 未显式传入 usage 时默认与 ctx.usage 共享同一实例引用，确保零镜像同步
        self.usage = usage if usage is not None else ctx.usage
        self.compaction = compaction if compaction is not None else CompactionState()
        self.tools = tools if tools is not None else ToolVisibilityState()
        self.retries = retries if retries is not None else RetryState()
        self.__post_init__()

    def __post_init__(self) -> None:
        if not self.ctx.latest_user_text and self.spec.turn_input.message:
            self.ctx.latest_user_text = self.spec.turn_input.message
        if self.compaction.context_window_override is None and self.spec.context_window is not None:
            self.compaction.context_window_override = int(self.spec.context_window)

    def transition_to(
        self,
        next_phase: TurnPhase,
        *,
        reason: str = "",
        step: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TransitionRecord | None:
        """严格校验合法阶段跃迁，记录轨迹并将只读镜像同步至 ctx.phase。"""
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
    """单个 `StateReconciler` 调谐动作的结果说明；`requeue=True` 可请求在本步触发二趟收敛。"""

    changed: bool = False
    reason: str = ""
    requeue: bool = False
    events: tuple[tuple[str, dict[str, Any]], ...] = ()


class StateReconciler(Protocol):
    """K8s 水平触发状态协调器协议：在每步模型调用前校准真实运行状态至期望稳态。"""

    name: str
    order: int
    failure_policy: FailurePolicy

    async def reconcile(self, state: TurnState) -> ReconcileResult | None: ...


class TransitionListener(Protocol):
    """状态阶段跃迁观测监听器（供遥测、Tracing、评测覆盖率门禁使用）。"""

    async def on_transition(self, record: TransitionRecord, state: TurnState) -> None: ...
