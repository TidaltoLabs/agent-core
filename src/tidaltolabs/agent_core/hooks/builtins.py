"""开箱即用内置决策点 Hook 实现（含参数哈希绑定审批与注入复核）。"""

from __future__ import annotations

import asyncio
import hmac
import inspect
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from tidaltolabs.agent_llm import DecisionQuestion
from tidaltolabs.agent_protocol import (
    HitlOption,
    HitlRequestPayload,
    strip_dangling_artifact_placeholders,
    strip_dangling_chart_placeholders,
)

from tidaltolabs.agent_core.context import (
    AgentContext,
    ToolCallRequest,
    ToolResult,
    TurnInput,
    compute_tool_args_hash,
)
from tidaltolabs.agent_core.hooks.contracts import (
    AfterToolOutcome,
    BeforeToolVerdict,
    ExitAccept,
    ExitForceContinue,
    ExitVerdict,
    FailurePolicy,
    GuardAllow,
    GuardRefuse,
    GuardSuggestMode,
    GuardVerdict,
    ToolPauseHitl,
    ToolProceed,
    ToolShortCircuitErr,
    ToolShortCircuitOk,
)
from tidaltolabs.agent_core.hooks.routing import (
    DeclarativePackRouterHook,
    DisambiguationConfig,
    DisambiguationEvaluator,
    DisambiguationRequestBuilder,
    DisambiguationRouterHook,
    PackRouterCallback,
    PackRouterConfig,
    PackRouterHitlResolver,
    PackRouterStateBuilder,
    TimeContextSuffixHook,
)
from tidaltolabs.agent_core.output_guard import OutputRetryPolicy, OutputSurfaceGuard
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog, clone_and_bind_prompt_catalog
from tidaltolabs.agent_core.sanitizer import TextSanitizer
from tidaltolabs.agent_core.tools import ToolSpec

_ASCII_WORD_RE = re.compile(r"^[a-z0-9]+$")


def contains_word_boundary_hint(low_text: str, token: str) -> bool:
    """对纯 ASCII 词启用词边界匹配，避免 `prom` 误命中 `prompt`。"""
    if _ASCII_WORD_RE.fullmatch(token):
        return bool(re.search(rf"(?<![a-z0-9_]){re.escape(token)}(?![a-z0-9_])", low_text))
    return token in low_text


GuardFallbackFn = Callable[[TurnInput, ModeSpec, AgentContext], Awaitable[GuardVerdict | None]]
ConflictArbitratorFn = Callable[
    [str, TurnInput, ModeSpec, AgentContext],
    Awaitable[GuardVerdict | None] | GuardVerdict | None,
]


@dataclass(frozen=True, kw_only=True)
class IntentGuardConfig:
    """IntentGuardHook 声明式配置参数。"""

    order: int = 10
    blocked_keywords: Sequence[str] = ()
    fast_allow_hints: Sequence[str] = ()
    cross_mode_hints: Mapping[str, Sequence[str]] | None = None
    cross_mode_messages: Mapping[str, str] | None = None
    refuse_message: str | None = None
    use_system1: bool = True
    check_injection_on_fast_allow: bool = True
    min_confidence: float = 0.85
    extra_questions: Mapping[str, DecisionQuestion] | None = None
    failure_policy: FailurePolicy = "fail_open"
    prompt_catalog: PromptCatalog | None = None


class IntentGuardHook:
    """内置前置护栏 Hook：规则快通（可选仍做 prompt_injection 复核）+ 跨模式引导 + System 1 兜底。"""

    def __init__(
        self,
        config: IntentGuardConfig | None = None,
        *,
        llm_fallback: GuardFallbackFn | None = None,
        conflict_arbitrator: ConflictArbitratorFn | None = None,
    ) -> None:
        cfg = config or IntentGuardConfig()
        self.order = cfg.order
        self.failure_policy: FailurePolicy = cfg.failure_policy
        self._explicit_catalog: PromptCatalog | None = cfg.prompt_catalog
        self._explicit_refuse_message: str | None = cfg.refuse_message
        self._catalog: PromptCatalog = cfg.prompt_catalog or DEFAULT_PROMPT_CATALOG
        self._blocked_keywords = tuple(k.lower() for k in cfg.blocked_keywords if k)
        self._fast_allow_hints = tuple(k.lower() for k in cfg.fast_allow_hints if k)
        self._cross_mode_hints: dict[str, tuple[str, ...]] = {
            target: tuple(k.lower() for k in hints if k)
            for target, hints in (cfg.cross_mode_hints or {}).items()
        }
        self._cross_mode_messages = dict(cfg.cross_mode_messages or {})
        self._refuse_message = (
            cfg.refuse_message if cfg.refuse_message is not None else self._catalog.guard_default_refuse_message
        )
        self._use_system1 = cfg.use_system1
        self._check_injection_on_fast_allow = cfg.check_injection_on_fast_allow
        self._min_confidence = cfg.min_confidence
        self._llm_fallback = llm_fallback
        self._extra_questions = dict(cfg.extra_questions or {})
        self._conflict_arbitrator = conflict_arbitrator

    def bind_prompt_catalog(self, catalog: PromptCatalog) -> None:
        """在未显式指定 prompt_catalog 时自动绑定控制平面提示词目录。"""
        if self._explicit_catalog is None:
            self._catalog = catalog
            if self._explicit_refuse_message is None:
                self._refuse_message = catalog.guard_default_refuse_message

    async def evaluate(self, turn: TurnInput, mode: ModeSpec, ctx: AgentContext) -> GuardVerdict:
        cat = self._catalog
        low = (turn.message or "").lower()
        for kw in self._blocked_keywords:
            if kw in low:
                return GuardRefuse(
                    "GUARD_BLOCKED_KEYWORD",
                    cat.guard_blocked_keyword_message,
                    enriched_signals={"guardSource": "rule", "guardRuleStage": "blocked_keyword"},
                )

        matched_fast = next((tok for tok in self._fast_allow_hints if contains_word_boundary_hint(low, tok)), None)
        matched_cross_target: str | None = None
        for target_mode, hints in self._cross_mode_hints.items():
            if target_mode == mode.name:
                continue
            if any(contains_word_boundary_hint(low, tok) for tok in hints):
                matched_cross_target = target_mode
                break

        if matched_fast is not None and matched_cross_target is not None and self._conflict_arbitrator is not None:
            arb = self._conflict_arbitrator(matched_cross_target, turn, mode, ctx)
            if inspect.isawaitable(arb):
                arb = await arb
            if arb is not None:
                return arb

        if matched_fast is not None:
            # 命中快通白名单时仍对 System 1 执行 prompt_injection 单题复核，封堵关键词夹带注入
            if self._use_system1 and self._check_injection_on_fast_allow:
                slot = mode.model_slots.get("guard_decision", "decision.guard")
                dec = ctx.llm.decision(slot)
                if dec.is_ready:
                    res = await dec.decide(
                        {"mode": mode.name, "message": turn.message[:1000]},
                        {
                            "prompt_injection": DecisionQuestion(
                                type="noul",
                                instructions=cat.guard_injection_question,
                            )
                        },
                    )
                    if res.ok:
                        inj = res.get("prompt_injection")
                        if inj and inj.diagnostics.healthy and (inj.noul or 0.0) >= self._min_confidence:
                            return GuardRefuse(
                                "GUARD_PROMPT_INJECTION",
                                cat.guard_prompt_injection_message,
                                enriched_signals={
                                    "guardSource": "decision_model",
                                    "guardLatencyMs": res.latency_ms,
                                    "system1Ready": True,
                                    "matchedRule": matched_fast,
                                },
                            )
            return GuardAllow(
                enriched_signals={
                    "guardSource": "rule",
                    "guardRuleStage": "fast_allow",
                    "matchedRule": matched_fast,
                }
            )

        if matched_cross_target is not None:
            msg = self._cross_mode_messages.get(
                matched_cross_target,
                cat.guard_suggest_mode_message(matched_cross_target),
            )
            return GuardSuggestMode(
                target_mode=matched_cross_target,
                message=msg,
                enriched_signals={"guardSource": "rule", "guardRuleStage": "cross_mode"},
            )

        if self._use_system1:
            slot = mode.model_slots.get("guard_decision", "decision.guard")
            dec = ctx.llm.decision(slot)
            if dec.is_ready:
                questions: dict[str, DecisionQuestion] = {
                    "prompt_injection": DecisionQuestion(
                        type="noul",
                        instructions=cat.guard_injection_question,
                    ),
                    "scope": DecisionQuestion(
                        type="choice",
                        instructions=cat.guard_scope_question,
                        criteria={
                            "in_scope": cat.guard_scope_in_criteria,
                            "out_of_scope": cat.guard_scope_out_criteria,
                        },
                    ),
                }
                for qk, qv in self._extra_questions.items():
                    if qk not in questions:
                        questions[qk] = qv
                res = await dec.decide(
                    {"mode": mode.name, "message": turn.message[:1000]},
                    questions,
                )
                if res.ok:
                    inj = res.get("prompt_injection")
                    if inj and inj.diagnostics.healthy and (inj.noul or 0.0) >= self._min_confidence:
                        return GuardRefuse(
                            "GUARD_PROMPT_INJECTION",
                            cat.guard_prompt_injection_message,
                            enriched_signals={
                                "guardSource": "decision_model",
                                "guardLatencyMs": res.latency_ms,
                                "system1Ready": True,
                            },
                        )

                    scope_ans = res.get("scope")
                    if (
                        scope_ans
                        and scope_ans.diagnostics.healthy
                        and scope_ans.choice == "out_of_scope"
                        and scope_ans.confidence >= self._min_confidence
                    ):
                        return GuardRefuse(
                            "GUARD_OUT_OF_SCOPE",
                            self._refuse_message,
                            enriched_signals={
                                "guardSource": "decision_model",
                                "guardLatencyMs": res.latency_ms,
                                "system1Ready": True,
                            },
                        )

                    extra_answers = {
                        qk: {
                            "choice": ans.choice,
                            "noul": ans.noul,
                            "confidence": ans.confidence,
                            "healthy": ans.diagnostics.healthy,
                        }
                        for qk in self._extra_questions
                        if (ans := res.get(qk)) is not None
                    }
                    if (
                        scope_ans
                        and scope_ans.diagnostics.healthy
                        and scope_ans.choice == "in_scope"
                        and scope_ans.confidence >= 0.60
                    ):
                        sigs: dict[str, Any] = {
                            "guardSource": "decision_model",
                            "guardLatencyMs": res.latency_ms,
                            "system1Ready": True,
                        }
                        if extra_answers:
                            sigs["extraAnswers"] = extra_answers
                        return GuardAllow(enriched_signals=sigs)

        if self._llm_fallback is not None:
            try:
                fb_verdict = await self._llm_fallback(turn, mode, ctx)
                if fb_verdict is not None:
                    return fb_verdict
            except asyncio.CancelledError:
                raise
            except Exception:
                if self.failure_policy == "fail_closed":
                    raise
                return GuardAllow(enriched_signals={"guardSource": "fail_open"})

        return GuardAllow(enriched_signals={"guardSource": "fail_open"})


class WorkingMemoryToolHook:
    """内置工作记忆治理 Hook：负责局部熔断拦截、幂等读缓存复用、失败去重及熔断计分。"""

    def __init__(
        self,
        *,
        order: int | None = None,
        before_order: int | None = None,
        after_order: int | None = None,
        failure_policy: FailurePolicy = "fail_open",
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        # 默认满足 BeforeTool: Schema(10) < WM(20) < Risk(30)；AfterTool: WM(10) < Budget(20) < Disclosure(30)
        self.order = order if order is not None else 20
        self.before_tool_order = before_order if before_order is not None else (order if order is not None else 20)
        self.after_tool_order = after_order if after_order is not None else (order if order is not None else 10)
        self.failure_policy: FailurePolicy = failure_policy
        self._explicit_catalog: PromptCatalog | None = prompt_catalog
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG

    def bind_prompt_catalog(self, catalog: PromptCatalog) -> None:
        """在未显式指定 prompt_catalog 时自动绑定控制平面提示词目录。"""
        if self._explicit_catalog is None:
            self._catalog = catalog

    async def before_tool(
        self,
        call: ToolCallRequest,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> BeforeToolVerdict:
        cat = self._catalog
        wm = ctx.working_memory
        tripped = wm.check_scope_tripped(call.scope_key)
        if tripped is not None:
            return ToolShortCircuitErr(
                "SCOPE_CIRCUIT_OPEN",
                cat.wm_scope_circuit_open(call.scope_key, tripped),
            )

        if spec is not None and spec.cacheable:
            cached = wm.check_read_cache(call.name, call.arguments)
            if cached is not None:
                return ToolShortCircuitOk(
                    observation=cat.wm_read_cache_reuse(call.name, cached),
                    summary={"cached": True},
                )

        prev_err = wm.check_failed_signature(call.name, call.arguments)
        if prev_err is not None:
            return ToolShortCircuitErr(
                "DUPLICATE_RETRY_BLOCKED",
                cat.wm_duplicate_retry_blocked(prev_err),
            )
        return ToolProceed()

    async def after_tool(
        self,
        call: ToolCallRequest,
        result: ToolResult,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> AfterToolOutcome:
        res_scope = (result.scope_key or "").strip()
        eff_scope = res_scope if (res_scope and res_scope != "default") else (call.scope_key or "default")
        decision = ctx.working_memory.record_outcome(
            call.name,
            call.arguments,
            ok=result.ok,
            cacheable=bool(spec.cacheable) if spec is not None else False,
            observation_text=result.text,
            error_code=result.error_code,
            error_message=result.error_message,
            scope_key=eff_scope,
        )
        obs = result.text if result.ok else (
            result.error_message or self._catalog.wm_tool_failed_fallback(result.error_code)
        )
        # guidance_note 独立经 AfterToolOutcome.guidance_note 传递并在裁剪后拼接，严防被后续 Budget Hook 截断
        return AfterToolOutcome(
            observation_text=obs,
            extra_events=[],
            abort_loop=decision.abort_loop,
            abort_reason=decision.abort_reason,
            guidance_note=decision.guidance_note or None,
        )


class RiskApprovalBeforeToolHook:
    """内置高风险写操作 HITL 审批拦截 Hook（Fail-Closed + 参数 SHA-256 哈希绑定 + 防 revise 放行）。"""

    def __init__(
        self,
        *,
        order: int = 30,
        failure_policy: FailurePolicy = "fail_closed",
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        self.order = order
        self.failure_policy: FailurePolicy = failure_policy
        self._explicit_catalog: PromptCatalog | None = prompt_catalog
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG

    def bind_prompt_catalog(self, catalog: PromptCatalog) -> None:
        """在未显式指定 prompt_catalog 时自动绑定控制平面提示词目录。"""
        if self._explicit_catalog is None:
            self._catalog = catalog

    def _build_approval_request(
        self,
        call: ToolCallRequest,
        spec: ToolSpec,
        expected_hash: str,
        *,
        reason: str | None = None,
    ) -> HitlRequestPayload:
        cat = self._catalog
        metadata: dict[str, Any] = {
            "toolName": spec.name,
            "arguments": dict(call.arguments),
            "argumentsHash": expected_hash,
        }
        if reason is not None:
            metadata["reason"] = reason
        return HitlRequestPayload(
            request_id=f"approval_{call.call_id}",
            kind="approval",
            prompt=cat.risk_approval_prompt(spec.title or spec.name),
            options=[
                HitlOption(id="approve", label=cat.approval_option_approve_label),
                HitlOption(id="reject", label=cat.approval_option_reject_label),
            ],
            metadata=metadata,
        )

    async def before_tool(
        self,
        call: ToolCallRequest,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> BeforeToolVerdict:
        if spec is None:
            return ToolProceed()
        cat = self._catalog
        verdict = mode.risk_policy.check_execution(spec, call.arguments, ctx)
        if verdict == "deny":
            return ToolShortCircuitErr("TOOL_RISK_DENIED", cat.risk_denied_hint(spec.name))
        if verdict != "require_approval":
            return ToolProceed()

        expected_hash = compute_tool_args_hash(spec.name, call.arguments)
        res = ctx.hitl_resolution
        if res is not None and not ctx.hitl_approval_consumed:
            payload_matches_tool = isinstance(res.payload, Mapping) and res.payload.get("toolName") == spec.name
            req_id_matches = res.request_id == f"approval_{call.call_id}"
            # 取消/修订允许按 toolName 或审批 request_id 匹配，避免前端未回传 toolName 时无限重弹
            if res.action == "cancel" and (payload_matches_tool or req_id_matches):
                ctx.hitl_approval_consumed = True
                return ToolShortCircuitErr("HITL_REJECTED", cat.risk_hitl_rejected_hint(spec.name))
            if res.action == "revise" and (payload_matches_tool or req_id_matches):
                return ToolShortCircuitErr("HITL_REVISION_REQUIRED", cat.approval_revision_required_hint)
            # 放行分支仍严格要求 toolName 与 argumentsHash 强绑定校验
            if payload_matches_tool and isinstance(res.payload, Mapping):
                provided_hash = res.payload.get("argumentsHash")
                if (
                    res.action == "confirm"
                    and res.approved is True
                    and isinstance(provided_hash, str)
                    and hmac.compare_digest(provided_hash, expected_hash)
                ):
                    ctx.hitl_approval_consumed = True
                    ctx.grant_tool_approval(spec.name, expected_hash)
                    return ToolProceed()

                # 参数哈希缺失或失配：不消费且不放行，重新下发审批卡并标注 arguments_mismatch
                return ToolPauseHitl(
                    request=self._build_approval_request(
                        call, spec, expected_hash, reason="arguments_mismatch"
                    )
                )

        return ToolPauseHitl(request=self._build_approval_request(call, spec, expected_hash))


class OutputSanitizerExitGateHook:
    """内置收口脱敏、伪摘要拦截与悬空占位符清理 Hook。"""

    def __init__(
        self,
        *,
        order: int = 90,
        sanitizer: TextSanitizer | None = None,
        retry_policy: OutputRetryPolicy | None = None,
        surface_guard: OutputSurfaceGuard | None = None,
        failure_policy: FailurePolicy = "fail_open",
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        self.order = order
        self.failure_policy: FailurePolicy = failure_policy
        self._explicit_catalog: PromptCatalog | None = prompt_catalog
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG
        self._explicit_sanitizer = sanitizer
        if sanitizer is not None:
            self._sanitizer = (
                clone_and_bind_prompt_catalog(sanitizer, prompt_catalog)
                if prompt_catalog is not None
                else sanitizer
            )
        else:
            self._sanitizer = TextSanitizer(prompt_catalog=self._catalog)
        if retry_policy is not None and prompt_catalog is not None and retry_policy.prompt_catalog is None:
            self._retry_policy: OutputRetryPolicy | None = replace(retry_policy, prompt_catalog=prompt_catalog)
        else:
            self._retry_policy = retry_policy
        if surface_guard is not None and prompt_catalog is not None:
            self._surface_guard: OutputSurfaceGuard | None = clone_and_bind_prompt_catalog(
                surface_guard, prompt_catalog
            )
        else:
            self._surface_guard = surface_guard

    def bind_prompt_catalog(self, catalog: PromptCatalog) -> None:
        """在未显式指定 prompt_catalog 时绑定目录并克隆传播至未锁定子组件（显式锁定绝不穿透）。"""
        if self._explicit_catalog is not None:
            return
        self._catalog = catalog
        self._sanitizer = clone_and_bind_prompt_catalog(self._sanitizer, catalog)
        if self._retry_policy is not None and self._retry_policy.prompt_catalog is None:
            self._retry_policy = replace(self._retry_policy, prompt_catalog=catalog)
        if self._surface_guard is not None:
            self._surface_guard = clone_and_bind_prompt_catalog(self._surface_guard, catalog)

    async def check_exit(self, draft_text: str, mode: ModeSpec, ctx: AgentContext) -> ExitVerdict:
        if self._retry_policy is not None:
            inspection = self._retry_policy.inspect_draft(draft_text)
            if inspection.is_malformed_draft:
                nudge = self._retry_policy.build_retry_instruction(
                    inspection,
                    executed_tool_steps=ctx.usage.executed_tool_steps,
                )
                return ExitForceContinue(nudge_message=nudge)
        valid_charts = ctx.emitted_resources.ids_for("chart")
        valid_artifacts = ctx.emitted_resources.ids_for("artifact")
        cleaned = draft_text
        if self._surface_guard is not None:
            cleaned = self._surface_guard.clean(cleaned, mode=mode.name)
            cleaned = self._surface_guard.strip_dangling_placeholders(cleaned, valid_charts)
        else:
            cleaned = strip_dangling_chart_placeholders(cleaned, valid_charts)
        cleaned = strip_dangling_artifact_placeholders(cleaned, valid_artifacts)
        cleaned = self._sanitizer.sanitize_text(cleaned)
        return ExitAccept(final_text=cleaned)


__all__ = [
    "ConflictArbitratorFn",
    "DeclarativePackRouterHook",
    "DisambiguationConfig",
    "DisambiguationEvaluator",
    "DisambiguationRequestBuilder",
    "DisambiguationRouterHook",
    "GuardFallbackFn",
    "IntentGuardConfig",
    "IntentGuardHook",
    "OutputSanitizerExitGateHook",
    "PackRouterCallback",
    "PackRouterConfig",
    "PackRouterHitlResolver",
    "PackRouterStateBuilder",
    "RiskApprovalBeforeToolHook",
    "TimeContextSuffixHook",
    "WorkingMemoryToolHook",
    "contains_word_boundary_hint",
]
