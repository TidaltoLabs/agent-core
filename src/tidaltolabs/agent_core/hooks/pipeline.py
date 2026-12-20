"""System 0 决策点 Hook 责任链调度器（统一 fail_closed / fail_open 策略）。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest, ToolResult, TurnInput
from tidaltolabs.agent_core.hooks.contracts import (
    AfterToolHook,
    AfterToolOutcome,
    BeforeToolHook,
    BeforeToolVerdict,
    ExitAccept,
    ExitForceContinue,
    ExitVerdict,
    GuardAllow,
    GuardRefuse,
    GuardSuggestMode,
    GuardVerdict,
    PreExitGateHook,
    PreTurnGuardHook,
    RouteContinue,
    RouteDirectAnswer,
    RouteDispatchAsync,
    RouteHitlPause,
    ToolPauseHitl,
    ToolProceed,
    ToolShortCircuitErr,
    ToolShortCircuitOk,
    TurnErrorHook,
    TurnErrorOutcome,
    TurnFinalizeHook,
    TurnFinalizeOutcome,
    TurnRouterHook,
    TurnSummary,
)
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog
from tidaltolabs.agent_core.tools import ToolSpec

logger = logging.getLogger(__name__)


def _hook_order(hook: Any, stage_attr: str | None = None) -> int:
    if stage_attr is not None and hasattr(hook, stage_attr):
        return int(getattr(hook, stage_attr))
    return int(getattr(hook, "order", 100))


class DecisionPipeline:
    """按 order 有序调度 System 0 全生命周期 Hook 责任链。"""

    def __init__(self, *, prompt_catalog: PromptCatalog | None = None) -> None:
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG
        self.pre_turn_guards: list[PreTurnGuardHook] = []
        self.turn_routers: list[TurnRouterHook] = []
        self.before_tool_hooks: list[BeforeToolHook] = []
        self.after_tool_hooks: list[AfterToolHook] = []
        self.pre_exit_gates: list[PreExitGateHook] = []
        self.turn_finalizers: list[TurnFinalizeHook] = []
        self.turn_error_hooks: list[TurnErrorHook] = []

    def register(self, hook: Any) -> None:
        """根据鸭子类型方法签名自动挂载至对应决策点责任链。"""
        if hasattr(hook, "evaluate"):
            self.pre_turn_guards.append(hook)
            self.pre_turn_guards.sort(key=lambda h: _hook_order(h))
        if hasattr(hook, "route"):
            self.turn_routers.append(hook)
            self.turn_routers.sort(key=lambda h: _hook_order(h))
        if hasattr(hook, "before_tool"):
            self.before_tool_hooks.append(hook)
            self.before_tool_hooks.sort(key=lambda h: _hook_order(h, "before_tool_order"))
        if hasattr(hook, "after_tool"):
            self.after_tool_hooks.append(hook)
            self.after_tool_hooks.sort(key=lambda h: _hook_order(h, "after_tool_order"))
        if hasattr(hook, "check_exit"):
            self.pre_exit_gates.append(hook)
            self.pre_exit_gates.sort(key=lambda h: _hook_order(h))
        if hasattr(hook, "finalize_turn"):
            self.turn_finalizers.append(hook)
            self.turn_finalizers.sort(key=lambda h: _hook_order(h))
        if hasattr(hook, "on_turn_error"):
            self.turn_error_hooks.append(hook)
            self.turn_error_hooks.sort(key=lambda h: _hook_order(h))

    def clone(self) -> DecisionPipeline:
        """浅复制当前责任链（各阶段列表独立），便于子代理按单次运行追加局部 Hook 且零并发竞态。"""
        copied = DecisionPipeline(prompt_catalog=self._catalog)
        copied.pre_turn_guards = list(self.pre_turn_guards)
        copied.turn_routers = list(self.turn_routers)
        copied.before_tool_hooks = list(self.before_tool_hooks)
        copied.after_tool_hooks = list(self.after_tool_hooks)
        copied.pre_exit_gates = list(self.pre_exit_gates)
        copied.turn_finalizers = list(self.turn_finalizers)
        copied.turn_error_hooks = list(self.turn_error_hooks)
        return copied

    async def run_pre_turn_guards(self, turn: TurnInput, mode: ModeSpec, ctx: AgentContext) -> GuardVerdict:
        merged_signals: dict[str, Any] = {}
        prefix_appends: list[str] = []
        for hook in self.pre_turn_guards:
            policy = getattr(hook, "failure_policy", "fail_open")
            try:
                verdict = await hook.evaluate(turn, mode, ctx)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "[agent-core] PreTurnGuardHook %s failed (policy=%s): %s",
                    type(hook).__name__,
                    policy,
                    exc,
                    exc_info=True,
                )
                if policy == "fail_closed":
                    return GuardRefuse(
                        "HOOK_GUARD_ERROR",
                        self._catalog.hook_guard_error_message,
                        enriched_signals=dict(merged_signals),
                    )
                continue
            if isinstance(verdict, GuardRefuse):
                combined = {**merged_signals, **verdict.enriched_signals}
                return GuardRefuse(
                    error_code=verdict.error_code,
                    message=verdict.message,
                    enriched_signals=combined,
                )
            if isinstance(verdict, GuardSuggestMode):
                combined = {**merged_signals, **verdict.enriched_signals}
                return GuardSuggestMode(
                    target_mode=verdict.target_mode,
                    message=verdict.message,
                    enriched_signals=combined,
                )
            merged_signals.update(verdict.enriched_signals)
            if isinstance(verdict.system_prefix_append, str) and verdict.system_prefix_append.strip():
                prefix_appends.append(verdict.system_prefix_append.strip())
        return GuardAllow(
            enriched_signals=merged_signals,
            system_prefix_append="\n\n".join(prefix_appends) if prefix_appends else None,
        )

    async def run_turn_routers(
        self,
        turn: TurnInput,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> RouteContinue | RouteDispatchAsync | RouteDirectAnswer | RouteHitlPause:
        directives: list[str] = []
        hints: dict[str, Any] = {}
        for hook in self.turn_routers:
            policy = getattr(hook, "failure_policy", "fail_open")
            try:
                verdict = await hook.route(turn, mode, ctx)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "[agent-core] TurnRouterHook %s failed (policy=%s): %s",
                    type(hook).__name__,
                    policy,
                    exc,
                    exc_info=True,
                )
                if policy == "fail_closed":
                    raise
                continue
            if isinstance(verdict, (RouteDispatchAsync, RouteDirectAnswer, RouteHitlPause)):
                return verdict
            directives.extend(verdict.user_directives)
            hints.update(verdict.candidate_hints)
        return RouteContinue(user_directives=directives, candidate_hints=hints)

    async def run_before_tool(
        self,
        call: ToolCallRequest,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
        *,
        scope_key_resolver: Callable[[dict[str, Any]], str] | None = None,
    ) -> BeforeToolVerdict:
        cur_call = call
        for hook in self.before_tool_hooks:
            policy = getattr(hook, "failure_policy", "fail_open")
            try:
                verdict = await hook.before_tool(cur_call, spec, mode, ctx)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "[agent-core] BeforeToolHook %s failed (policy=%s): %s",
                    type(hook).__name__,
                    policy,
                    exc,
                    exc_info=True,
                )
                if policy == "fail_closed":
                    return ToolShortCircuitErr(
                        "HOOK_BEFORE_TOOL_ERROR",
                        self._catalog.hook_before_tool_error(exc),
                    )
                continue
            if isinstance(verdict, (ToolShortCircuitOk, ToolShortCircuitErr, ToolPauseHitl)):
                return verdict
            if verdict.override_args is not None:
                next_scope = (
                    scope_key_resolver(verdict.override_args)
                    if scope_key_resolver is not None
                    else cur_call.scope_key
                )
                cur_call = ToolCallRequest(
                    call_id=cur_call.call_id,
                    name=cur_call.name,
                    arguments=verdict.override_args,
                    scope_key=next_scope,
                )
        return ToolProceed(override_args=cur_call.arguments)

    async def run_after_tool(
        self,
        call: ToolCallRequest,
        result: ToolResult,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
        *,
        allow_interrupts: bool = True,
    ) -> AfterToolOutcome:
        outcome = AfterToolOutcome(
            observation_text=result.text,
            extra_events=list(result.extra_events),
        )
        cur_result = result
        for hook in self.after_tool_hooks:
            policy = getattr(hook, "failure_policy", "fail_open")
            try:
                part = await hook.after_tool(call, cur_result, spec, mode, ctx)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "[agent-core] AfterToolHook %s failed (policy=%s): %s",
                    type(hook).__name__,
                    policy,
                    exc,
                    exc_info=True,
                )
                if policy == "fail_closed":
                    raise
                continue
            outcome.observation_text = part.observation_text
            outcome.extra_events.extend(part.extra_events)
            if part.step_retries:
                outcome.step_retries.extend(part.step_retries)
            if part.step_status_override is not None:
                outcome.step_status_override = part.step_status_override
            if part.result_summary is not None:
                outcome.result_summary = {**(outcome.result_summary or {}), **part.result_summary}
            if part.masked:
                outcome.masked = True
            if part.max_observation_chars is not None:
                outcome.max_observation_chars = part.max_observation_chars
            if part.refresh_tools:
                outcome.refresh_tools = True
            if part.guidance_note:
                outcome.guidance_note = part.guidance_note
            if allow_interrupts and part.pause_hitl is not None:
                outcome.pause_hitl = part.pause_hitl
                outcome.pause_finish_reason = part.pause_finish_reason
                break
            if allow_interrupts and part.abort_loop:
                outcome.abort_loop = True
                outcome.abort_reason = part.abort_reason
                break
            eff_err_msg = (
                outcome.observation_text
                if (not cur_result.ok and outcome.observation_text)
                else cur_result.error_message
            )
            cur_result = ToolResult(
                ok=cur_result.ok,
                data=cur_result.data,
                text=outcome.observation_text,
                summary={**(cur_result.summary or {}), **(outcome.result_summary or {})}
                if outcome.result_summary is not None
                else cur_result.summary,
                error_code=cur_result.error_code,
                error_message=eff_err_msg,
                scope_key=cur_result.scope_key,
                result_kind=cur_result.result_kind,
            )
        return outcome

    async def run_pre_exit_gates(self, draft_text: str, mode: ModeSpec, ctx: AgentContext) -> ExitVerdict:
        cur_text = draft_text
        for hook in self.pre_exit_gates:
            policy = getattr(hook, "failure_policy", "fail_open")
            try:
                verdict = await hook.check_exit(cur_text, mode, ctx)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "[agent-core] PreExitGateHook %s failed (policy=%s): %s",
                    type(hook).__name__,
                    policy,
                    exc,
                    exc_info=True,
                )
                if policy == "fail_closed":
                    raise
                continue
            if isinstance(verdict, ExitForceContinue):
                return verdict
            cur_text = verdict.final_text
        return ExitAccept(final_text=cur_text)

    async def run_turn_finalizers(
        self,
        summary: TurnSummary,
        turn: TurnInput,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> TurnFinalizeOutcome:
        """按 order 顺序执行全部终态收口钩子并聚合扩展事件、覆盖正文、终态覆写与遥测补丁。"""
        merged = TurnFinalizeOutcome()
        cur_text = summary.final_text
        cur_telemetry = dict(summary.telemetry)
        cur_phase = summary.phase
        for hook in self.turn_finalizers:
            cur_summary = TurnSummary(
                final_text=cur_text,
                finish_reason=summary.finish_reason,
                usage=summary.usage,
                total_steps=summary.total_steps,
                total_ms=summary.total_ms,
                executed_tool_steps=summary.executed_tool_steps,
                telemetry=cur_telemetry,
                reason_detail=summary.reason_detail,
                phase=cur_phase,
                transitions=summary.transitions,
                compacted_layers=summary.compacted_layers,
            )
            policy = getattr(hook, "failure_policy", "fail_open")
            try:
                part = await hook.finalize_turn(cur_summary, turn, mode, ctx)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "[agent-core] TurnFinalizeHook %s failed (policy=%s): %s",
                    type(hook).__name__,
                    policy,
                    exc,
                    exc_info=True,
                )
                if policy == "fail_closed":
                    raise
                continue
            if part is None:
                continue
            if part.extra_events:
                merged.extra_events.extend(part.extra_events)
            if part.telemetry_patch:
                merged.telemetry_patch.update(part.telemetry_patch)
                cur_telemetry.update(part.telemetry_patch)
            if part.extra_done_fields:
                merged.extra_done_fields.update(part.extra_done_fields)
            if part.final_text_override is not None:
                cur_text = part.final_text_override
                merged.final_text_override = part.final_text_override
                merged.emit_override_delta = part.emit_override_delta
            if part.terminal_phase_override is not None:
                merged.terminal_phase_override = part.terminal_phase_override
                cur_phase = part.terminal_phase_override
            if part.finish_reason_override is not None:
                merged.finish_reason_override = part.finish_reason_override
        return merged

    async def run_turn_error_hooks(
        self,
        exc: Exception,
        turn: TurnInput,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> TurnErrorOutcome | None:
        """按 order 顺序执行异常容错钩子，尊重 failure_policy（默认 fail_open 隔离）。"""
        for hook in self.turn_error_hooks:
            policy = getattr(hook, "failure_policy", "fail_open")
            try:
                outcome = await hook.on_turn_error(exc, turn, mode, ctx)
            except asyncio.CancelledError:
                raise
            except Exception as hook_exc:
                logger.warning(
                    "[agent-core] TurnErrorHook %s failed (policy=%s): %s",
                    type(hook).__name__,
                    policy,
                    hook_exc,
                    exc_info=True,
                )
                if policy == "fail_closed":
                    raise
                continue
            if outcome is not None:
                return outcome
        return None
