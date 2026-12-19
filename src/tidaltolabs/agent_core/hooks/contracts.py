"""System 0 七类决策点 Hook 协议契约与强类型裁决联合体定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from tidaltolabs.agent_protocol import FinishReason, HitlRequestPayload, TurnPhase

from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest, ToolResult, TurnInput
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.tools import ToolSpec

FailurePolicy = Literal["fail_open", "fail_closed"]


# ----------------------------------------------------------------------
# 1. PreTurnGuardHook：回合准入与安全守门
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class GuardAllow:
    """放行当前轮次，可选附加遥测信号与系统前缀增量。"""

    kind: Literal["allow"] = "allow"
    enriched_signals: dict[str, Any] = field(default_factory=dict)
    system_prefix_append: str | None = None


@dataclass(frozen=True)
class GuardRefuse:
    """直接拒绝当前轮次并返回说明消息。"""

    error_code: str
    message: str
    kind: Literal["refuse"] = "refuse"
    enriched_signals: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GuardSuggestMode:
    """拒绝当前模式并引导用户切换目标模式。"""

    target_mode: str
    message: str
    kind: Literal["suggest_mode"] = "suggest_mode"
    enriched_signals: dict[str, Any] = field(default_factory=dict)


GuardVerdict = GuardAllow | GuardRefuse | GuardSuggestMode


class PreTurnGuardHook(Protocol):
    """回合准入与安全守门 Hook 协议。"""

    order: int
    failure_policy: FailurePolicy

    async def evaluate(self, turn: TurnInput, mode: ModeSpec, ctx: AgentContext) -> GuardVerdict: ...


# ----------------------------------------------------------------------
# 2. TurnRouterHook：执行路径与快车道路由
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class RouteContinue:
    """继续进入标准水平触发主循环。"""

    kind: Literal["continue"] = "continue"
    user_directives: list[str] = field(default_factory=list)
    candidate_hints: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RouteDispatchAsync:
    """将请求快车道派发至异步后台任务执行点。"""

    task_kind: str
    payload: dict[str, Any]
    immediate_reply: str
    kind: Literal["dispatch_async"] = "dispatch_async"
    summary_payload: dict[str, Any] | None = None


@dataclass(frozen=True)
class RouteDirectAnswer:
    """跳过主循环直接输出答复与可选产物事件。"""

    content: str
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    kind: Literal["direct_answer"] = "direct_answer"


@dataclass(frozen=True)
class RouteHitlPause:
    """在路由阶段直接暂停等待用户交互确认。"""

    request: HitlRequestPayload
    kind: Literal["hitl_pause"] = "hitl_pause"


RouteVerdict = RouteContinue | RouteDispatchAsync | RouteDirectAnswer | RouteHitlPause


class TurnRouterHook(Protocol):
    """执行路径与快车道路由 Hook 协议。"""

    order: int
    failure_policy: FailurePolicy

    async def route(self, turn: TurnInput, mode: ModeSpec, ctx: AgentContext) -> RouteVerdict: ...


# ----------------------------------------------------------------------
# 3. BeforeToolHook：每次工具执行前拦截
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class ToolProceed:
    """放行工具调用，可选覆盖归一化参数。"""

    kind: Literal["proceed"] = "proceed"
    override_args: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolShortCircuitOk:
    """跳过真实调用并直接返回成功缓存观测。"""

    observation: str
    summary: dict[str, Any] = field(default_factory=dict)
    kind: Literal["short_circuit_ok"] = "short_circuit_ok"


@dataclass(frozen=True)
class ToolShortCircuitErr:
    """跳过真实调用并返回结构化错误提示。"""

    error_code: str
    hint: str
    kind: Literal["short_circuit_err"] = "short_circuit_err"


@dataclass(frozen=True)
class ToolPauseHitl:
    """挂起工具执行并向用户发出交互审批请求。"""

    request: HitlRequestPayload
    kind: Literal["pause_hitl"] = "pause_hitl"


BeforeToolVerdict = ToolProceed | ToolShortCircuitOk | ToolShortCircuitErr | ToolPauseHitl


class BeforeToolHook(Protocol):
    """工具前置拦截 Hook 协议。"""

    order: int
    failure_policy: FailurePolicy

    async def before_tool(
        self,
        call: ToolCallRequest,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> BeforeToolVerdict: ...


# ----------------------------------------------------------------------
# 4. AfterToolHook：工具执行后处理、工作记忆、熔断与证据抽取
# ----------------------------------------------------------------------


@dataclass
class AfterToolOutcome:
    """工具后置处理器返回的收敛结果。"""

    observation_text: str
    extra_events: list[dict[str, Any]] = field(default_factory=list)
    abort_loop: bool = False
    abort_reason: str | None = None
    guidance_note: str | None = None
    step_retries: list[dict[str, Any]] = field(default_factory=list)
    step_status_override: Literal["ok", "warn", "error", "cached", "blocked"] | None = None
    result_summary: dict[str, Any] | None = None
    masked: bool = False
    max_observation_chars: int | None = None
    pause_hitl: HitlRequestPayload | None = None
    pause_finish_reason: Literal["hitl_paused", "disambiguation_required"] = "hitl_paused"
    refresh_tools: bool = False


class AfterToolHook(Protocol):
    """工具后置处理 Hook 协议。"""

    order: int
    failure_policy: FailurePolicy

    async def after_tool(
        self,
        call: ToolCallRequest,
        result: ToolResult,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> AfterToolOutcome: ...


# ----------------------------------------------------------------------
# 5. PreExitGateHook：收口质量门控与输出脱敏
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class ExitAccept:
    """放行并可选改写最终答复文本。"""

    final_text: str
    kind: Literal["accept"] = "accept"


@dataclass(frozen=True)
class ExitForceContinue:
    """拦截当前草稿并强制回环继续执行。"""

    nudge_message: str
    kind: Literal["force_continue"] = "force_continue"


ExitVerdict = ExitAccept | ExitForceContinue


class PreExitGateHook(Protocol):
    """出口质量门禁 Hook 协议。"""

    order: int
    failure_policy: FailurePolicy

    async def check_exit(self, draft_text: str, mode: ModeSpec, ctx: AgentContext) -> ExitVerdict: ...


# ----------------------------------------------------------------------
# 6. TurnFinalizeHook：轮次终态收口与审计/证据聚合
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class TurnSummary:
    """传递给 TurnFinalizeHook 的单轮执行终态摘要（含目标终态 phase 与 LT 跃迁轨迹）。"""

    final_text: str
    finish_reason: str
    usage: dict[str, int]
    total_steps: int
    total_ms: int
    executed_tool_steps: int
    telemetry: dict[str, Any] = field(default_factory=dict)
    reason_detail: str | None = None
    phase: str | None = None
    transitions: tuple[dict[str, Any], ...] = ()
    compacted_layers: tuple[str, ...] = ()


@dataclass
class TurnFinalizeOutcome:
    """TurnFinalizeHook 返回的终态增强与覆盖裁决。"""

    extra_events: list[dict[str, Any]] = field(default_factory=list)
    final_text_override: str | None = None
    emit_override_delta: bool = True
    telemetry_patch: dict[str, Any] = field(default_factory=dict)
    extra_done_fields: dict[str, Any] = field(default_factory=dict)
    terminal_phase_override: TurnPhase | None = None
    finish_reason_override: FinishReason | None = None


class TurnFinalizeHook(Protocol):
    """轮次终态收口 Hook 协议。"""

    order: int
    failure_policy: FailurePolicy

    async def finalize_turn(
        self,
        summary: TurnSummary,
        turn: TurnInput,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> TurnFinalizeOutcome | None: ...


# ----------------------------------------------------------------------
# 7. TurnErrorHook：未捕获异常容错与失败审计映射
# ----------------------------------------------------------------------


@dataclass
class TurnErrorOutcome:
    """TurnErrorHook 将未捕获异常映射为标准 error SSE 帧的裁决。"""

    error_code: str
    message: str
    retryable: bool = False
    extra_events: list[dict[str, Any]] = field(default_factory=list)


class TurnErrorHook(Protocol):
    """未捕获异常映射 Hook 协议。"""

    order: int
    failure_policy: FailurePolicy

    async def on_turn_error(
        self,
        exc: Exception,
        turn: TurnInput,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> TurnErrorOutcome | None: ...


AnyDecisionHook = (
    PreTurnGuardHook
    | TurnRouterHook
    | BeforeToolHook
    | AfterToolHook
    | PreExitGateHook
    | TurnFinalizeHook
    | TurnErrorHook
)
