"""v1.2.0-rc.1 专项回归与新能力测试（D41/D46/P1-1~P1-5/Profile/门面/testing/compat_check/P2）。"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pytest
from tidaltolabs.agent_llm import (
    DecisionQuestion,
    JudgmentInput,
    JudgmentSpec,
    LlmContentBlock,
    LlmMessage,
    TokenUsage,
    ToolCall,
)
from tidaltolabs.agent_protocol import DonePayload, HitlOption, HitlRequestPayload

import tidaltolabs.agent_core.guards as guards_mod
import tidaltolabs.agent_core.loop as loop_mod
import tidaltolabs.agent_core.memory as memory_mod
import tidaltolabs.agent_core.prompts as prompts_mod
import tidaltolabs.agent_core.prompts_zh as prompts_zh_mod
from tidaltolabs.agent_core import (
    AgentContext,
    AgentRuntimeApp,
    CompactionConfig,
    ContextGovernance,
    HitlResolution,
    LoopConfig,
    ModeSpec,
    RiskApprovalBeforeToolHook,
    ToolCallRequest,
    ToolPauseHitl,
    ToolProceed,
    ToolResult,
    ToolShortCircuitErr,
    ToolShortCircuitOk,
    TurnFinalizeOutcome,
    TurnInput,
    TurnSpec,
    TurnState,
    WorkingMemoryToolHook,
    local_tool,
)
from tidaltolabs.agent_core.compaction import CompactionOutcome, ensure_tool_call_pairing
from tidaltolabs.agent_core.context import PLACEHOLDER_RESULT_KINDS, TOOL_RESULT_KINDS
from tidaltolabs.agent_core.hooks import (
    DisambiguationConfig,
    DisambiguationRouterHook,
    IntentGuardHook,
    OutputSanitizerExitGateHook,
    RouteContinue,
    RouteHitlPause,
)
from tidaltolabs.agent_core.hooks.routing import TimeContextSuffixHook
from tidaltolabs.agent_core.output_guard import (
    ModeFallbackProfile,
    OutputRetryPolicy,
    OutputSurfaceGuard,
    StructuredFallbackBuilder,
)
from tidaltolabs.agent_core.prompts import AgentKitProfile, LocaleProfile, SupportsPromptCatalogBinding
from tidaltolabs.agent_core.reconcilers import ContextBudgetReconciler, ToolVisibilityReconciler
from tidaltolabs.agent_core.state import ReconcileResult, StepOptionsContext
from tidaltolabs.agent_core.subagent import SubagentFrameProjector
from tidaltolabs.agent_core.testing import (
    FakeDecisionClient,
    ScriptedLlmRouter,
    ScriptedReply,
    collect_turn_frames,
    make_test_context,
)
from tidaltolabs.agent_core.tool_batch_types import (
    get_tool_message_result_kind,
    is_placeholder_tool_message,
    make_tool_msg,
)
from tidaltolabs.agent_core.tools import McpAdapterConfig, McpToolAdapter, ToolAuditEvent
from tidaltolabs.agent_core.validation import SchemaValidateAndRepairHook


def test_tool_result_kind_and_protocol_isomorphism() -> None:
    """验证 ToolResultKind 结构化标记、is_placeholder 与 metadata 零污染及协议同构。"""
    import tidaltolabs.agent_protocol as proto

    if hasattr(proto, "TOOL_RESULT_KINDS"):
        assert TOOL_RESULT_KINDS == proto.TOOL_RESULT_KINDS
    assert "executed" not in PLACEHOLDER_RESULT_KINDS
    assert {"hitl_waiting", "hitl_sibling_skipped", "cancelled", "aborted", "pairing_repaired"} <= (
        PLACEHOLDER_RESULT_KINDS
    )

    real_res = ToolResult(ok=True, text="ok")
    assert real_res.result_kind == "executed" and real_res.is_placeholder is False
    ph_res = ToolResult(ok=False, text="skip", result_kind="hitl_sibling_skipped")
    assert ph_res.is_placeholder is True

    tc = ToolCall(id="c1", name="t1", arguments={})
    real_msg = make_tool_msg(tc, "done")
    assert real_msg.metadata == {}
    assert get_tool_message_result_kind(real_msg) == "executed"
    assert is_placeholder_tool_message(real_msg) is False

    wait_msg = make_tool_msg(tc, "waiting", is_error=False, result_kind="hitl_waiting", hitl_request_id="req_1")
    assert wait_msg.metadata == {"result_kind": "hitl_waiting", "is_placeholder": True, "hitl_request_id": "req_1"}
    assert get_tool_message_result_kind(wait_msg) == "hitl_waiting"
    assert is_placeholder_tool_message(wait_msg) is True


async def test_after_tool_pipeline_preserves_result_kind() -> None:
    """验证 DecisionPipeline.run_after_tool 重建 ToolResult 时透传 result_kind。"""
    seen_kinds: list[str] = []

    class _HookA:
        order = 1

        async def after_tool(self, _c: Any, res: ToolResult, _s: Any, _m: Any, _ctx: Any) -> Any:
            from tidaltolabs.agent_core.hooks import AfterToolOutcome

            seen_kinds.append(res.result_kind)
            return AfterToolOutcome(observation_text=res.text + "_a")

    class _HookB:
        order = 2

        async def after_tool(self, _c: Any, res: ToolResult, _s: Any, _m: Any, _ctx: Any) -> Any:
            from tidaltolabs.agent_core.hooks import AfterToolOutcome

            seen_kinds.append(res.result_kind)
            return AfterToolOutcome(observation_text=res.text + "_b")

    app = AgentRuntimeApp(llm=ScriptedLlmRouter())
    app.register_hook(_HookA())
    app.register_hook(_HookB())
    ctx = make_test_context()
    await app.pipeline.run_after_tool(
        ToolCallRequest("c1", "t", {}),
        ToolResult(ok=True, text="x", result_kind="hitl_waiting"),
        None,
        ModeSpec(name="default", system_prompt="sys"),
        ctx,
    )
    assert seen_kinds == ["hitl_waiting", "hitl_waiting"]


async def test_d41_emit_hitl_waiting_placeholder_toggle() -> None:
    """验证决策 D41：默认 False 不落盘暂停工具占位，开启 True 时写入 hitl_waiting。"""

    async def _run(emit_flag: bool) -> list[LlmMessage]:
        router = ScriptedLlmRouter(
            [
                ScriptedReply(
                    tool_calls=(
                        ToolCall(id="tw1", name="t_a", arguments={}),
                        ToolCall(id="tw2", name="t_b", arguments={}),
                    )
                )
            ]
        )
        app = AgentRuntimeApp(llm=router, loop_config=LoopConfig(emit_hitl_waiting_placeholder=emit_flag))
        app.register_mode(ModeSpec(name="default", system_prompt="sys"))

        @local_tool(name="t_a", description="a", parameters_schema={"type": "object"}, concurrency_safe=True)
        async def t_a(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
            return ToolResult(ok=True, text="a")

        @local_tool(name="t_b", description="b", parameters_schema={"type": "object"}, concurrency_safe=True)
        async def t_b(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
            return ToolResult(ok=True, text="b")

        class _PauseB:
            order = 10

            async def before_tool(self, call: ToolCallRequest, _s: Any, _m: Any, _c: Any) -> Any:
                if call.name == "t_b":
                    return ToolPauseHitl(
                        request=HitlRequestPayload(
                            request_id="approval_tw2",
                            kind="approval",
                            prompt="ok?",
                            options=[HitlOption(id="y", label="yes")],
                        )
                    )
                return ToolProceed()

        app.register_tool(t_a)
        app.register_tool(t_b)
        app.register_hook(_PauseB())
        persisted: list[LlmMessage] = []

        async def _persist(msgs: Any, kind: str) -> None:
            if kind == "tool_results":
                persisted.extend(msgs)

        _ = await collect_turn_frames(app.run_turn(TurnInput(message="go"), on_step_persisted=_persist))
        return persisted

    msgs_default = await _run(False)
    assert [m.blocks[0].call_id for m in msgs_default] == ["tw1"]
    assert get_tool_message_result_kind(msgs_default[0]) == "hitl_sibling_skipped"

    msgs_on = await _run(True)
    by_id = {m.blocks[0].call_id: m for m in msgs_on}
    assert set(by_id) == {"tw1", "tw2"}
    assert get_tool_message_result_kind(by_id["tw1"]) == "hitl_sibling_skipped"
    assert get_tool_message_result_kind(by_id["tw2"]) == "hitl_waiting"
    assert by_id["tw2"].metadata.get("hitl_request_id") == "approval_tw2"


async def test_p1_2_batch_cancelled_commits_finished_siblings_without_double_audit() -> None:
    """验证 P1-2：并发批执行中取消时，先结算已完成兄弟且不发矛盾 blocked 双审计。"""
    cancelled = False
    fast_done = asyncio.Event()
    audits: list[ToolAuditEvent] = []

    router = ScriptedLlmRouter(
        [
            ScriptedReply(
                tool_calls=(
                    ToolCall(id="cf1", name="fast_t", arguments={}),
                    ToolCall(id="cs2", name="slow_t", arguments={}),
                )
            )
        ]
    )
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="default", system_prompt="sys"))

    async def _cap(ev: ToolAuditEvent, _c: AgentContext) -> None:
        audits.append(ev)

    app.registry.add_audit_listener(_cap, key="cap")

    @local_tool(name="fast_t", description="fast", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def fast_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        nonlocal cancelled
        fast_done.set()
        cancelled = True
        return ToolResult(ok=True, text="FAST_REAL_RESULT")

    @local_tool(name="slow_t", description="slow", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def slow_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        await asyncio.sleep(5.0)
        return ToolResult(ok=True, text="never")

    app.register_tool(fast_t)
    app.register_tool(slow_t)
    persisted: list[LlmMessage] = []

    async def _persist(msgs: Any, kind: str) -> None:
        if kind == "tool_results":
            persisted.extend(msgs)

    frames = await collect_turn_frames(
        app.run_turn(
            TurnInput(message="go"),
            is_cancelled=lambda: asyncio.sleep(0, result=cancelled),
            on_step_persisted=_persist,
        )
    )
    assert fast_done.is_set()
    assert frames[-1].event == "done" and frames[-1].payload.finish_reason == "cancelled"  # type: ignore[union-attr]
    by_id = {m.blocks[0].call_id: m for m in persisted}
    assert by_id["cf1"].blocks[0].content == "FAST_REAL_RESULT"
    assert get_tool_message_result_kind(by_id["cf1"]) == "executed"
    assert get_tool_message_result_kind(by_id["cs2"]) == "cancelled"
    fast_audits = [a for a in audits if a.tool_name == "fast_t"]
    assert len(fast_audits) == 1 and fast_audits[0].status == "ok"
    slow_audits = [a for a in audits if a.tool_name == "slow_t"]
    assert len(slow_audits) == 1 and slow_audits[0].status == "blocked"


async def test_p1_3_before_tool_early_exit_preserves_short_circuit_verdicts() -> None:
    """验证 P1-3：before_tool 命中 ToolPauseHitl 时先结算前序短路结果，不覆写为 blocked 占位。"""
    router = ScriptedLlmRouter(
        [
            ScriptedReply(
                tool_calls=(
                    ToolCall(id="sc1", name="t_cached", arguments={}),
                    ToolCall(id="sc2", name="t_pause", arguments={}),
                )
            )
        ]
    )
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="default", system_prompt="sys"))

    @local_tool(name="t_cached", description="c", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def t_cached(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="never")

    @local_tool(name="t_pause", description="p", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def t_pause(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="never")

    class _ScAndPause:
        order = 10

        async def before_tool(self, call: ToolCallRequest, _s: Any, _m: Any, _c: Any) -> Any:
            if call.name == "t_cached":
                return ToolShortCircuitOk(observation="REAL_CACHED_VAL", summary={"brief": "cache hit"})
            return ToolPauseHitl(
                request=HitlRequestPayload(
                    request_id="req_p2",
                    kind="approval",
                    prompt="pause?",
                    options=[HitlOption(id="y", label="yes")],
                )
            )

    app.register_tool(t_cached)
    app.register_tool(t_pause)
    app.register_hook(_ScAndPause())
    persisted: list[LlmMessage] = []

    async def _persist(msgs: Any, kind: str) -> None:
        if kind == "tool_results":
            persisted.extend(msgs)

    frames = await collect_turn_frames(app.run_turn(TurnInput(message="go"), on_step_persisted=_persist))
    step_ends = {f.payload.tool_call_id: f.payload.status for f in frames if f.event == "step_end"}  # type: ignore[union-attr]
    assert step_ends["sc1"] == "cached"
    assert step_ends["sc2"] == "blocked"
    assert len(persisted) == 1
    assert persisted[0].blocks[0].call_id == "sc1"
    assert persisted[0].blocks[0].content == "REAL_CACHED_VAL"
    assert get_tool_message_result_kind(persisted[0]) == "executed"


def test_pairing_guard_tags_repaired_and_prefers_real_over_placeholder() -> None:
    """验证配对守卫缺失补齐写 pairing_repaired，同窗口旧占位+新真实结果择真丢假。"""
    asst_missing = LlmMessage(
        role="assistant",
        blocks=(LlmContentBlock(type="tool_call", call_id="m1", name="q", arguments={}),),
    )
    repaired = ensure_tool_call_pairing([asst_missing])
    assert len(repaired) == 2
    assert repaired[1].metadata == {"result_kind": "pairing_repaired", "is_placeholder": True}

    tc = ToolCall(id="dup1", name="q", arguments={})
    stale_ph = make_tool_msg(tc, "waiting", is_error=False, result_kind="hitl_waiting")
    real_msg = make_tool_msg(tc, "REAL_DATA", is_error=False, result_kind="executed")
    asst_dup = LlmMessage(
        role="assistant",
        blocks=(LlmContentBlock(type="tool_call", call_id="dup1", name="q", arguments={}),),
    )
    deduped = ensure_tool_call_pairing([asst_dup, stale_ph, real_msg])
    assert len(deduped) == 2
    assert deduped[1].blocks[0].content == "REAL_DATA"
    assert is_placeholder_tool_message(deduped[1]) is False


async def test_p1_5_resolver_single_call_and_requeue_dedup() -> None:
    """验证 P1-5：step_options_resolver 同一步仅调 1 次；requeue=True 去重事件且不重复调 budget_nudge_builder。"""
    resolver_calls = 0
    nudge_calls = 0

    def _step_resolver(_ctx: StepOptionsContext, _m: ModeSpec, _a: AgentContext) -> Any:
        nonlocal resolver_calls
        resolver_calls += 1
        from tidaltolabs.agent_llm import ChatOptions

        return ChatOptions(enable_thinking=False)

    def _nudge_builder(rem: int, _step: int, _max: int, _ctx: AgentContext) -> str:
        nonlocal nudge_calls
        nudge_calls += 1
        return f"converge:{rem}"

    class _RequeueOnceRec:
        name = "requeue_once"
        order = 25
        failure_policy: Literal["fail_open", "fail_closed"] = "fail_open"

        def __init__(self) -> None:
            self.n = 0

        async def reconcile(self, state: TurnState) -> ReconcileResult | None:
            if state.step != 1:
                return None
            self.n += 1
            return ReconcileResult(
                changed=True,
                reason="requeue_test",
                requeue=(self.n == 1),
                events=(
                    (
                        "custom_artifact",
                        {"artifactId": "a1", "artifactType": "note", "title": "dedup", "data": {}},
                    ),
                ),
            )

    router = ScriptedLlmRouter(
        [
            ScriptedReply(tool_calls=(ToolCall(id="r1", name="noop", arguments={}),)),
            ScriptedReply(content="done"),
        ]
    )
    app = AgentRuntimeApp(
        llm=router,
        loop_config=LoopConfig(
            step_options_resolver=_step_resolver,
            budget_nudge_builder=_nudge_builder,
            budget_nudge_steps=(2,),
            budget_nudge_remaining_steps=0,
        ),
    )
    app.register_mode(ModeSpec(name="default", system_prompt="sys", default_max_steps=3))
    app.register_reconciler(_RequeueOnceRec())

    @local_tool(name="noop", description="n", parameters_schema={"type": "object"})
    async def noop(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    app.register_tool(noop)
    frames = await collect_turn_frames(app.run_turn(TurnInput(message="go")))
    # Step 1 因 pre_fp="" -> 初始工具指纹变更会重解析 1 次（2 次），Step 2 指纹未变命中缓存仅调 1 次（共 3 次）
    assert resolver_calls == 3
    assert nudge_calls == 1
    assert sum(1 for f in frames if f.event == "custom_artifact") == 1


async def test_p1_1_p1_4_locale_profile_and_agent_kit_profile_propagation() -> None:
    """验证 P1-1/P1-4：LocaleProfile.zh() 单点配置全链中文传播与 AgentKitProfile 工厂方法。"""
    router = ScriptedLlmRouter([ScriptedReply(content="ok")])
    zh_profile = AgentKitProfile(
        locale_profile=LocaleProfile.zh(),
        compaction_config=CompactionConfig(tool_output_max_chars=5000),
    )
    app = AgentRuntimeApp(llm=router, profile=zh_profile)
    assert app.prompt_catalog.locale == "zh"
    assert app.kernel._cfg.output_retry_policy.prompt_catalog is app.prompt_catalog
    assert app.compaction.config.tool_output_max_chars == 5000

    # 全部 7 个内置 Hook 实现 SupportsPromptCatalogBinding，且显式传参优先级更高
    time_hook = TimeContextSuffixHook(now_fn=lambda: datetime(2026, 12, 20, 12, 0, tzinfo=ZoneInfo("Asia/Shanghai")))
    wm_hook = WorkingMemoryToolHook()
    risk_hook = RiskApprovalBeforeToolHook()
    intent_hook = IntentGuardHook()
    schema_hook = SchemaValidateAndRepairHook()
    out_hook = OutputSanitizerExitGateHook(
        retry_policy=OutputRetryPolicy(),
        surface_guard=OutputSurfaceGuard(),
    )
    explicit_en_hook = RiskApprovalBeforeToolHook(prompt_catalog=prompts_mod.DEFAULT_PROMPT_CATALOG)

    from tidaltolabs.agent_core.disclosure import ToolResultBudgetHook

    budget_hook = ToolResultBudgetHook()
    for hk in (time_hook, wm_hook, risk_hook, intent_hook, schema_hook, out_hook, budget_hook, explicit_en_hook):
        assert isinstance(hk, SupportsPromptCatalogBinding)
        app.register_hook(hk)

    # P1-4：原共享 Hook 实例挂载到中文 App 时通过浅拷贝绑定，原实例绝不被原地篡改
    assert time_hook._timezone_name == "UTC"
    assert time_hook._catalog.locale == "en"
    assert wm_hook._catalog.locale == "en"
    assert risk_hook._catalog.locale == "en"
    assert intent_hook._catalog.locale == "en"
    assert schema_hook._catalog.locale == "en"
    assert out_hook._catalog.locale == "en"
    assert budget_hook._catalog.locale == "en"
    assert explicit_en_hook._catalog.locale == "en"

    # App 内部挂载的副本均为中文与 Asia/Shanghai，显式英文 Hook 副本保持英文
    bound_time = next(h for h in app.pipeline.turn_routers if isinstance(h, TimeContextSuffixHook))
    assert bound_time is not time_hook
    assert bound_time._timezone_name == "Asia/Shanghai"
    assert "时间日历参考" in bound_time.build_block()
    bound_wm = next(h for h in app.pipeline.before_tool_hooks if isinstance(h, WorkingMemoryToolHook))
    assert bound_wm._catalog.locale == "zh"
    risk_hooks = [h for h in app.pipeline.before_tool_hooks if isinstance(h, RiskApprovalBeforeToolHook)]
    assert [h._catalog.locale for h in risk_hooks] == ["zh", "en"]
    bound_intent = next(h for h in app.pipeline.pre_turn_guards if isinstance(h, IntentGuardHook))
    assert bound_intent._catalog.locale == "zh"
    bound_schema = next(h for h in app.pipeline.before_tool_hooks if isinstance(h, SchemaValidateAndRepairHook))
    assert bound_schema._catalog.locale == "zh"
    bound_out = next(h for h in app.pipeline.pre_exit_gates if isinstance(h, OutputSanitizerExitGateHook))
    assert bound_out._catalog.locale == "zh"
    assert bound_out._retry_policy is not None and bound_out._retry_policy.prompt_catalog is app.prompt_catalog
    assert out_hook._retry_policy is not None and out_hook._retry_policy.prompt_catalog is None
    bound_budget = next(h for h in app.pipeline.after_tool_hooks if isinstance(h, ToolResultBudgetHook))
    assert bound_budget._catalog.locale == "zh"

    # ModeFallbackProfile 6 文案字段默认 None 并渲染期动态回落
    dyn_profile = ModeFallbackProfile(mode="custom")
    assert dyn_profile.completed_label is None
    fb_builder = StructuredFallbackBuilder(profiles={"custom": dyn_profile}, prompt_catalog=app.prompt_catalog)
    fb_text = fb_builder.build_fallback_text(user_message="测试", mode="custom", outcome_summaries=())
    assert "针对" in fb_text and "后续建议" in fb_text

    # AgentKitProfile 派生工厂
    assert zh_profile.sanitizer()._catalog.locale == "zh"
    assert zh_profile.time_context_hook()._timezone_name == "Asia/Shanghai"
    assert zh_profile.output_retry_policy()._catalog.locale == "zh"
    assert zh_profile.output_surface_guard()._catalog.locale == "zh"
    assert zh_profile.fallback_builder()._catalog.locale == "zh"
    assert zh_profile.context_governance().prompt_catalog.locale == "zh"

    # SubagentRunner child_ctx.working_memory 携带中文目录
    assert app.subagent_runner.prompt_catalog.locale == "zh"


async def test_p2_fixes_finalize_failed_compaction_usage_reasoning_tokens_and_mcp_lru() -> None:
    """验证 4 项 P2 修复：failed 终态对齐、Tier 2 用量回加、reasoningTokens 投影、MCP LRU 跳过持锁项。"""

    # 1. TurnFinalizeHook 覆写 failed 自动对齐 circuit_breaker
    class _FailFin:
        order = 1

        async def finalize_turn(self, _s: Any, _t: Any, _m: Any, _c: Any) -> TurnFinalizeOutcome:
            return TurnFinalizeOutcome(terminal_phase_override="failed")

    app = AgentRuntimeApp(llm=ScriptedLlmRouter([ScriptedReply(content="ok")]))
    app.register_mode(ModeSpec(name="default", system_prompt="sys"))
    app.register_hook(_FailFin())
    frames = await collect_turn_frames(app.run_turn(TurnInput(message="go")))
    done = frames[-1].payload
    assert isinstance(done, DonePayload)
    assert done.finish_reason == "circuit_breaker"
    assert (done.telemetry or {}).get("status") == "error"

    # 2. CompactionOutcome.usage 回加至 state.usage
    gov = ContextGovernance(CompactionConfig(history_compact_trigger_tokens=10, keep_recent_history_messages=2))
    summary_usage = TokenUsage(prompt_tokens=30, completion_tokens=10, total_tokens=40, reasoning_tokens=5)

    async def _fake_compact(**_kw: Any) -> CompactionOutcome:
        return CompactionOutcome(
            compacted=True,
            summary="S" * 10,
            kept_history=[LlmMessage.text("user", "u1"), LlmMessage.text("assistant", "a1")],
            before_tokens=500,
            after_tokens=100,
            usage=summary_usage,
        )

    gov.maybe_compact_history = _fake_compact  # type: ignore[method-assign]
    rec = ContextBudgetReconciler(gov)
    ctx = make_test_context(llm=ScriptedLlmRouter(context_window=200))
    state = TurnState(
        spec=TurnSpec(turn_input=TurnInput(message="m"), mode=ModeSpec(name="default", system_prompt="sys")),
        mode=ModeSpec(name="default", system_prompt="sys"),
        ctx=ctx,
        messages=[LlmMessage.text("user", "U" * 400) for _ in range(4)],
    )
    await rec.reconcile(state)
    assert state.usage.prompt_tokens == 30 and state.usage.completion_tokens == 10 and state.usage.reasoning_tokens == 5

    # 3. SubagentFrameProjector 计入 reasoningTokens
    from tidaltolabs.agent_protocol import build_sse_frame

    proj = SubagentFrameProjector(subagent_id="s1", subagent_title="t", parent_step_id="p1")
    await proj.handle_frame(
        build_sse_frame(
            1,
            "done",
            {
                "finishReason": "stop",
                "usage": {
                    "promptTokens": 10,
                    "completionTokens": 6,
                    "totalTokens": 16,
                    "cachedTokens": 2,
                    "reasoningTokens": 4,
                },
                "telemetry": {},
                "totalMs": 1,
                "totalSteps": 1,
            },
        )
    )
    assert proj.usage["reasoningTokens"] == 4

    # 4. McpToolAdapter LRU 跳过持锁条目
    adapter = McpToolAdapter("m", "http://example.invalid/mcp", config=McpAdapterConfig(max_sessions=2))
    s1 = adapter._scope_state("u1")
    adapter._scope_state("u2")
    await s1["lock"].acquire()
    try:
        adapter._scope_state("u3")
        assert "u1" in adapter._sessions
        assert "u2" not in adapter._sessions
        assert "u3" in adapter._sessions
    finally:
        s1["lock"].release()


async def test_d46_frozen_prefix_guard_append_only_and_disambiguation_router() -> None:
    """验证 D46：frozen_prefix_guard 字节级冻结与拦截、append_only_schema 及 DisambiguationRouterHook。"""
    router = ScriptedLlmRouter(
        [
            ScriptedReply(tool_calls=(ToolCall(id="lk1", name="secret_tool", arguments={}),)),
            ScriptedReply(content="unlocked after search"),
        ]
    )
    app = AgentRuntimeApp(llm=router, loop_config=LoopConfig(disclosure_mode="frozen_prefix_guard"))
    app.register_mode(ModeSpec(name="default", system_prompt="sys"))

    @local_tool(name="base_tool", description="b", parameters_schema={"type": "object"}, pack="core")
    async def base_tool(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="base")

    @local_tool(name="secret_tool", description="s", parameters_schema={"type": "object"}, pack="extra")
    async def secret_tool(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="secret")

    app.register_tool(base_tool)
    app.register_tool(secret_tool)
    app.register_progressive_disclosure(pack_descriptions={"core": "core", "extra": "extra"})

    persisted_tools: list[LlmMessage] = []

    async def _on_ctx(ctx: AgentContext) -> None:
        ctx.active_packs = ["core"]

    async def _persist(msgs: Any, kind: str) -> None:
        if kind == "tool_results":
            persisted_tools.extend(msgs)

    _ = await collect_turn_frames(
        app.run_turn(TurnInput(message="go"), on_context_created=_on_ctx, on_step_persisted=_persist)
    )
    calls = router.chat("chat.main").calls
    assert len(calls) == 2
    assert json.dumps(calls[0]["tools"], sort_keys=True) == json.dumps(calls[1]["tools"], sort_keys=True)
    assert any(m.blocks[0].is_error and "locked" in m.blocks[0].content for m in persisted_tools)

    # append_only_schema：保持已有顺序且仅追加新工具
    rec = ToolVisibilityReconciler(app.registry, disclosure_mode="append_only_schema")
    ctx2 = make_test_context(mode="default")
    ctx2.active_packs = ["extra"]
    st = TurnState(
        spec=TurnSpec(turn_input=TurnInput(message="m"), mode=app.get_mode("default")),
        mode=app.get_mode("default"),
        ctx=ctx2,
    )
    await rec.reconcile(st)
    first_names = [s.name for s in st.tools.visible_specs]
    assert first_names == ["secret_tool"]
    ctx2.active_packs = ["core", "extra"]
    await rec.reconcile(st)
    second_names = [s.name for s in st.tools.visible_specs]
    assert second_names[0] == "secret_tool" and "base_tool" in second_names

    # DisambiguationRouterHook：问题字典命中、HITL 恢复跳过、异常 Fail-Open、evaluator 与 judgment
    disambig = DisambiguationRouterHook(
        {"need_clarify": DecisionQuestion(type="noul", instructions="Is the target ambiguous?")},
        config=DisambiguationConfig(threshold=0.5),
    )
    d_ctx = make_test_context(
        llm=ScriptedLlmRouter(decision_clients=FakeDecisionClient({"need_clarify": 0.9}))
    )
    v_pause = await disambig.route(TurnInput(message="check it"), ModeSpec(name="default", system_prompt="s"), d_ctx)
    assert isinstance(v_pause, RouteHitlPause)
    assert v_pause.request.kind == "disambiguation"
    v_skip = await disambig.route(
        TurnInput(message="check it", hitl_resolution=HitlResolution(request_id="r1")),
        ModeSpec(name="default", system_prompt="s"),
        d_ctx,
    )
    assert isinstance(v_skip, RouteContinue)

    d_err_ctx = make_test_context(
        llm=ScriptedLlmRouter(decision_clients=FakeDecisionClient(script=[RuntimeError("boom")]))
    )
    v_open = await disambig.route(TurnInput(message="check it"), ModeSpec(name="default", system_prompt="s"), d_err_ctx)
    assert isinstance(v_open, RouteContinue)

    d_eval = DisambiguationRouterHook(
        config=DisambiguationConfig(
            evaluator=lambda _t, _m, _c: HitlRequestPayload(
                request_id="ev_1",
                kind="disambiguation",
                prompt="Which one?",
                options=[HitlOption(id="a", label="A")],
            )
        )
    )
    v_ev = await d_eval.route(TurnInput(message="x"), ModeSpec(name="default", system_prompt="s"), d_ctx)
    assert isinstance(v_ev, RouteHitlPause) and v_ev.request.request_id == "ev_1"

    d_judg = DisambiguationRouterHook(
        config=DisambiguationConfig(
            judgment_spec=JudgmentSpec(
                name="j",
                output="text",
                max_attempts=1,
                failure_policy="fail_open",
                max_tokens=128,
            ),
            judgment_input_builder=lambda t, _m, _c: JudgmentInput(
                instruction="check", materials=[("q", t.message)], directive="ok"
            ),
            hitl_request_builder=lambda _t, _m, _c, _v: HitlRequestPayload(
                request_id="jg_1",
                kind="disambiguation",
                prompt="Pick?",
                options=[HitlOption(id="1", label="1")],
            ),
        )
    )
    j_ctx = make_test_context(llm=ScriptedLlmRouter([ScriptedReply(content="ambiguous")]))
    v_jg = await d_judg.route(TurnInput(message="x"), ModeSpec(name="default", system_prompt="s"), j_ctx)
    assert isinstance(v_jg, RouteHitlPause) and v_jg.request.request_id == "jg_1"


def test_semantic_facades_testing_double_and_compat_check_cli(tmp_path: Path) -> None:
    """验证语义门面导出、testing.py 零 pytest 依赖与 compat_check / migrate check CLI。"""
    assert hasattr(loop_mod, "ReconcileLoopKernel") and hasattr(loop_mod, "get_tool_message_result_kind")
    assert hasattr(guards_mod, "IntentGuardHook") and hasattr(guards_mod, "DisambiguationRouterHook")
    assert hasattr(memory_mod, "ContextGovernance") and hasattr(memory_mod, "CompactionConfig")
    assert hasattr(prompts_mod, "LocaleProfile") and hasattr(prompts_mod, "DefaultZhPromptCatalog")
    assert hasattr(prompts_zh_mod, "DefaultZhPromptCatalog") and hasattr(prompts_zh_mod, "LEGACY_MICRO_COMPACT_MARKERS")

    # testing.py 严禁 import pytest
    testing_src = (
        Path(__file__).resolve().parent.parent / "src" / "tidaltolabs" / "agent_core" / "testing.py"
    ).read_text(encoding="utf-8")
    assert "import pytest" not in testing_src

    # ScriptedLlmRouter 断言完整消费
    router = ScriptedLlmRouter([ScriptedReply(content="hi")])
    with pytest.raises(AssertionError):
        router.assert_all_consumed()
    assert router.resolve_context_window("chat.main") == 128_000
    assert "chat.main" in router.list_slots(kind="chat")
    assert router.resolve_capability("chat.main")["tool_calling"] is True
    assert ToolShortCircuitErr("E", "h").error_code == "E"

    # compat_check 与 migrate check CLI 合成样例目录
    sample = tmp_path / "sample_host.py"
    sample.write_text(
        "from tidaltolabs.agent_core.egress_guards import ReplyLanguageExitGateHook\n"
        "from tidaltolabs.agent_core import AgentRuntimeApp, HitlResolution, IntentGuardHook\n"
        'label = "中文宿主"\n'
        "app = AgentRuntimeApp()\n"
        "h = IntentGuardHook(blocked_keywords=['x'])\n"
        'r = HitlResolution(request_id="1", action="cancel", approved=True)\n'
        'if "Paused because a sibling tool requested interactive confirmation" in label:\n'
        "    pass\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "tidaltolabs.agent_core.compat_check", str(tmp_path), "--json", "--strict"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    findings = json.loads(proc.stdout)
    found_rules = {f["rule"] for f in findings}
    assert found_rules == {"AC001", "AC002", "AC003", "AC004"}

    proc_filtered = subprocess.run(
        [sys.executable, "-m", "tidaltolabs.agent_core.migrate", "check", str(tmp_path), "--rules", "AC003", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_filtered.returncode == 0
    assert {f["rule"] for f in json.loads(proc_filtered.stdout)} == {"AC003"}

    # 进程内调用一次覆盖 CLI 分支
    from tidaltolabs.agent_core import compat_check, migrate

    assert compat_check.main([str(tmp_path), "--strict"]) == 1
    assert migrate.main(["check", str(tmp_path), "--rules", "AC003"]) == 0
    assert migrate.main(["--help"]) == 0
    assert migrate.main(["unknown"]) == 2


async def test_redteam_p1_1_settle_loop_early_exit_preserves_trailing_short_circuit() -> None:
    """红队 P1-1：收口循环早退（after_tool pause_hitl）必须先结算后序已判定的短路兄弟。"""
    audits: list[ToolAuditEvent] = []
    router = ScriptedLlmRouter(
        [
            ScriptedReply(
                tool_calls=(
                    ToolCall(id="rt1", name="first_exec", arguments={}),
                    ToolCall(id="rt2", name="second_sc", arguments={}),
                )
            )
        ]
    )
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="default", system_prompt="sys"))

    async def _cap(ev: ToolAuditEvent, _c: AgentContext) -> None:
        audits.append(ev)

    app.registry.add_audit_listener(_cap, key="cap_rt1")

    @local_tool(name="first_exec", description="1", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def first_exec(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="first_done")

    @local_tool(name="second_sc", description="2", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def second_sc(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="never")

    class _ScSecondAndPauseFirst:
        order = 10

        async def before_tool(self, call: ToolCallRequest, _s: Any, _m: Any, _c: Any) -> Any:
            if call.name == "second_sc":
                return ToolShortCircuitOk(observation="TRAILING_CACHED", summary={"brief": "hit"})
            return ToolProceed()

        async def after_tool(self, call: ToolCallRequest, res: ToolResult, _s: Any, _m: Any, _c: Any) -> Any:
            from tidaltolabs.agent_core.hooks import AfterToolOutcome

            if call.name == "first_exec":
                return AfterToolOutcome(
                    observation_text=res.text,
                    pause_hitl=HitlRequestPayload(
                        request_id="req_rt1",
                        kind="approval",
                        prompt="pause?",
                        options=[HitlOption(id="y", label="yes")],
                    ),
                )
            return AfterToolOutcome(observation_text=res.text)

    app.register_tool(first_exec)
    app.register_tool(second_sc)
    app.register_hook(_ScSecondAndPauseFirst())
    persisted: list[LlmMessage] = []

    async def _persist(msgs: Any, kind: str) -> None:
        if kind == "tool_results":
            persisted.extend(msgs)

    frames = await collect_turn_frames(app.run_turn(TurnInput(message="go"), on_step_persisted=_persist))
    step_ends = {f.payload.tool_call_id: f.payload.status for f in frames if f.event == "step_end"}  # type: ignore[union-attr]
    assert step_ends["rt2"] == "cached"
    by_id = {m.blocks[0].call_id: m for m in persisted}
    assert by_id["rt2"].blocks[0].content == "TRAILING_CACHED"
    assert get_tool_message_result_kind(by_id["rt2"]) == "executed"
    sc_audits = [a for a in audits if a.tool_name == "second_sc"]
    assert len(sc_audits) == 1 and sc_audits[0].status == "cached"


async def test_redteam_p1_2_step_resolver_cache_invalidates_on_fp_or_disable_for_step() -> None:
    """红队 P1-2：resolved_fingerprint 变化、disable_for_step=True 或 token 剧变时缓存必须失效重解析。"""
    calls = 0

    def _resolver(_ctx: StepOptionsContext, _m: ModeSpec, _a: AgentContext) -> Any:
        nonlocal calls
        calls += 1
        from tidaltolabs.agent_llm import ChatOptions

        return ChatOptions(enable_thinking=False)

    class _DisableToolsRec:
        name = "disable_tools"
        order = 35
        failure_policy: Literal["fail_open", "fail_closed"] = "fail_open"

        async def reconcile(self, state: TurnState) -> ReconcileResult | None:
            if state.step == 2:
                state.tools.disable_for_step = True
                return ReconcileResult(changed=True, reason="force_disable")
            return None

    router = ScriptedLlmRouter(
        [
            ScriptedReply(tool_calls=(ToolCall(id="d1", name="ping", arguments={}),)),
            ScriptedReply(content="final"),
        ]
    )
    app = AgentRuntimeApp(llm=router, loop_config=LoopConfig(step_options_resolver=_resolver))
    app.register_mode(ModeSpec(name="default", system_prompt="sys"))
    app.register_reconciler(_DisableToolsRec())

    @local_tool(name="ping", description="p", parameters_schema={"type": "object"})
    async def ping(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="pong")

    app.register_tool(ping)
    _ = await collect_turn_frames(app.run_turn(TurnInput(message="go")))
    # Step 1：指纹从 "" 变为哈希（2 次）；Step 2：disable_for_step 由 False -> True（2 次）
    assert calls == 4


def test_redteam_p1_3_p1_4_explicit_lock_and_shared_instance_isolation() -> None:
    """红队 P1-3/P1-4：显式锁定英文绝不向下穿透，共享默认实例跨中英文 App 互不污染。"""
    en_san = guards_mod.TextSanitizer()
    en_guard = OutputSurfaceGuard(sanitizer=en_san)
    en_retry = OutputRetryPolicy()
    locked_en_hook = OutputSanitizerExitGateHook(
        sanitizer=en_san,
        retry_policy=en_retry,
        surface_guard=en_guard,
        prompt_catalog=prompts_mod.DEFAULT_PROMPT_CATALOG,
    )
    # P1-3：锁定英文外层挂载中文 App 后，外层与内部子组件均保持英文
    zh_app = AgentRuntimeApp(llm=ScriptedLlmRouter(), profile=LocaleProfile.zh())
    zh_app.register_hook(locked_en_hook)
    assert locked_en_hook._catalog.locale == "en"
    assert locked_en_hook._sanitizer._catalog.locale == "en"
    assert locked_en_hook._surface_guard is not None and locked_en_hook._surface_guard._catalog.locale == "en"
    assert locked_en_hook._retry_policy is not None and locked_en_hook._retry_policy._catalog.locale == "en"
    assert en_san._catalog.locale == "en"
    assert en_guard._catalog.locale == "en"

    locked_en_fb = StructuredFallbackBuilder(
        surface_guard=OutputSurfaceGuard(),
        prompt_catalog=prompts_mod.DEFAULT_PROMPT_CATALOG,
    )
    locked_en_fb.bind_prompt_catalog(prompts_zh_mod.DefaultZhPromptCatalog())
    assert locked_en_fb._catalog.locale == "en"
    assert locked_en_fb._surface_guard._catalog.locale == "en"

    # P1-4：未锁定的共享默认实例先后传给中文 App 与英文 App 互不污染
    shared_guard = OutputSurfaceGuard()
    shared_fb = StructuredFallbackBuilder()
    zh_app2 = AgentRuntimeApp(
        llm=ScriptedLlmRouter(),
        profile=LocaleProfile.zh(),
        loop_config=LoopConfig(surface_guard=shared_guard, fallback_builder=shared_fb),
    )
    en_app = AgentRuntimeApp(
        llm=ScriptedLlmRouter(),
        profile=LocaleProfile.en(),
        loop_config=LoopConfig(surface_guard=shared_guard, fallback_builder=shared_fb),
    )
    assert shared_guard._catalog.locale == "en"
    assert shared_fb._catalog.locale == "en"
    assert zh_app2.kernel._cfg.surface_guard is not None
    assert zh_app2.kernel._cfg.surface_guard._catalog.locale == "zh"
    assert zh_app2.kernel._cfg.fallback_builder is not None
    assert zh_app2.kernel._cfg.fallback_builder._catalog.locale == "zh"
    assert en_app.kernel._cfg.surface_guard is not None
    assert en_app.kernel._cfg.surface_guard._catalog.locale == "en"


async def test_redteam_p1_5_frozen_prefix_guard_aligns_with_route_initial_packs() -> None:
    """红队 P1-5：active_packs=None 但 route_hints['initial_packs'] 限定包时硬拦截与软引导口径一致。"""
    app = AgentRuntimeApp(llm=ScriptedLlmRouter(), loop_config=LoopConfig(disclosure_mode="frozen_prefix_guard"))
    mode = ModeSpec(name="default", system_prompt="sys")
    app.register_mode(mode)

    @local_tool(name="core_t", description="c", parameters_schema={"type": "object"}, pack="core")
    async def core_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="core")

    @local_tool(name="extra_t", description="e", parameters_schema={"type": "object"}, pack="extra")
    async def extra_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="extra")

    app.register_tool(core_t)
    app.register_tool(extra_t)
    app.register_progressive_disclosure(pack_descriptions={"core": "core", "extra": "extra"})

    ctx = make_test_context(mode="default")
    assert ctx.active_packs is None
    st = TurnState(spec=TurnSpec(turn_input=TurnInput(message="m"), mode=mode), mode=mode, ctx=ctx)
    st.route_hints["initial_packs"] = ["core"]
    await app.kernel._visibility_reconciler.reconcile(st)
    assert ctx.route_initial_packs == ["core"]

    disc_hook = next(
        h for h in app.pipeline.before_tool_hooks if isinstance(h, guards_mod.ProgressiveDisclosureHook)
    )
    verdict_locked = await disc_hook.before_tool(ToolCallRequest("1", "extra_t", {}), extra_t, mode, ctx)
    assert isinstance(verdict_locked, ToolShortCircuitErr) and verdict_locked.error_code == "TOOL_NOT_UNLOCKED"
    verdict_ok = await disc_hook.before_tool(ToolCallRequest("2", "core_t", {}), core_t, mode, ctx)
    assert isinstance(verdict_ok, ToolProceed)


def test_redteam_p1_6_pairing_guard_keeps_cross_tool_same_call_id_orphan_placeholder() -> None:
    """红队 P1-6：同 call_id 异名工具（tool_a 真实 + tool_b 孤儿占位）不得误删 tool_b 孤儿占位。"""
    asst = LlmMessage(
        role="assistant",
        blocks=(LlmContentBlock(type="tool_call", call_id="shared_1", name="tool_a", arguments={}),),
    )
    real_a = LlmMessage(
        role="tool",
        blocks=(LlmContentBlock(type="tool_result", call_id="shared_1", name="tool_a", content="REAL_A"),),
    )
    orphan_b = LlmMessage(
        role="tool",
        blocks=(LlmContentBlock(type="tool_result", call_id="shared_1", name="tool_b", content="PH_B", is_error=True),),
        metadata={"result_kind": "hitl_waiting", "is_placeholder": True},
    )
    repaired = ensure_tool_call_pairing([asst, real_a, orphan_b])
    assert len(repaired) == 3
    assert repaired[1].blocks[0].content == "REAL_A"
    assert repaired[2].role == "user" and "PH_B" in repaired[2].blocks[0].text


async def test_redteam_p2_compat_check_unreadable_and_subagent_propagation_and_reasoning(tmp_path: Path) -> None:
    """红队 P2：非 UTF-8 文件不中断扫描、独立 SubagentRunner 全链传播、兜底 reasoningTokens 与 result_kind 透传。"""
    from tidaltolabs.agent_core import compat_check
    from tidaltolabs.agent_core.subagent import PolymorphicSubtaskDispatcher, SubagentResult, SubagentRunner
    from tidaltolabs.agent_core.subagent.runner import SubagentRunnerConfig
    from tidaltolabs.agent_core.tool_batch import ToolBatchExecutor

    # P2-6：二进制/非 UTF-8 .py 不中断目录扫描
    bad_file = tmp_path / "binary.py"
    bad_file.write_bytes(b"\xff\xfe\x00\x01")
    skip_dir = tmp_path / "dist"
    skip_dir.mkdir()
    (skip_dir / "ignored.py").write_text("from tidaltolabs.agent_core.egress_guards import x\n", encoding="utf-8")
    findings = compat_check.scan_path(tmp_path)
    assert any(f.rule == "READ_ERROR" for f in findings)
    assert not any("ignored.py" in f.path for f in findings)

    # P2-4：独立构造 SubagentRunner 同步传播 prompt_catalog 至 retry_policy / surface_guard / fallback_builder
    app = AgentRuntimeApp(
        llm=ScriptedLlmRouter(),
        prompt_catalog=prompts_zh_mod.DefaultZhPromptCatalog(),
        loop_config=LoopConfig(prompt_catalog=prompts_mod.DEFAULT_PROMPT_CATALOG),
    )
    assert app.kernel._cfg.prompt_catalog is not None and app.kernel._cfg.prompt_catalog.locale == "zh"

    shared_guard = OutputSurfaceGuard()
    shared_fb = StructuredFallbackBuilder()
    runner = SubagentRunner(
        registry=app.registry,
        config=SubagentRunnerConfig(
            loop_config=LoopConfig(surface_guard=shared_guard, fallback_builder=shared_fb),
            prompt_catalog=prompts_zh_mod.DefaultZhPromptCatalog(),
        ),
    )
    assert shared_guard._catalog.locale == "en"
    assert runner._loop_config.output_retry_policy.prompt_catalog is runner.prompt_catalog
    assert runner._loop_config.surface_guard is not None and runner._loop_config.surface_guard._catalog.locale == "zh"
    assert (
        runner._loop_config.fallback_builder is not None
        and runner._loop_config.fallback_builder._catalog.locale == "zh"
    )

    # P2-7：PolymorphicSubtaskDispatcher 兜底用量透传 reasoningTokens
    disp = PolymorphicSubtaskDispatcher(runner)

    async def _reasoning_handler(_t: str, _g: str, _p: Any, _m: ModeSpec, _c: AgentContext) -> SubagentResult:
        return SubagentResult(
            ok=True,
            summary="ok",
            steps=1,
            usage={"promptTokens": 0, "completionTokens": 0, "cachedTokens": 0, "reasoningTokens": 12},
            llm_calls=0,
        )

    disp.register_handler("r", _reasoning_handler)
    parent_ctx = make_test_context()
    await disp.dispatch(
        subagent_type="r",
        title="t",
        goal="g",
        mode=ModeSpec(name="default", system_prompt="s"),
        ctx=parent_ctx,
    )
    assert parent_ctx.usage.reasoning_tokens == 12

    # P2-1：finalize_after_outcome 透传 exec_res.result_kind
    from tidaltolabs.agent_core.hooks import AfterToolOutcome

    be = ToolBatchExecutor(registry=app.registry, pipeline=app.pipeline, compaction=app.compaction)
    _em, msg, _ref = be.finalize_after_outcome(
        tc=ToolCall(id="k1", name="t", arguments={}),
        spec=None,
        step_id="s1",
        t0=0.0,
        exec_res=ToolResult(ok=False, text="aborted", result_kind="aborted"),
        after_outcome=AfterToolOutcome(observation_text="aborted"),
        ctx=parent_ctx,
    )
    assert get_tool_message_result_kind(msg) == "aborted"
    assert is_placeholder_tool_message(msg) is True


async def test_r06_p1_1_subagent_frozen_prefix_guard_executes_selected_db_tool() -> None:
    """R06 P1-1：父 active_packs=['core'] 且 frozen_prefix_guard 下，子代理选中 pack::db 可正常执行 db_query。"""
    router = ScriptedLlmRouter(
        chat_replies=[
            ScriptedReply(tool_calls=(ToolCall(id="sdb1", name="db_query", arguments={}),)),
            ScriptedReply(content="db ok"),
        ],
        decision_clients=FakeDecisionClient({"pack::db": 0.95}),
    )
    app = AgentRuntimeApp(llm=router, loop_config=LoopConfig(disclosure_mode="frozen_prefix_guard"))
    mode = ModeSpec(name="default", system_prompt="sys", allow_subagent=True)
    app.register_mode(mode)

    @local_tool(name="core_ping", description="core", parameters_schema={"type": "object"}, pack="core")
    async def core_ping(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="pong")

    @local_tool(name="db_query", description="query db", parameters_schema={"type": "object"}, pack="db")
    async def db_query(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="DB_ROWS_42")

    app.register_tool(core_ping)
    app.register_tool(db_query)
    app.register_progressive_disclosure(pack_descriptions={"core": "core", "db": "database"})

    parent_ctx = app.create_context(user_id="u1", username="u1")
    parent_ctx.active_packs = ["core"]
    parent_ctx.route_initial_packs = ["core"]

    from tidaltolabs.agent_core import SubagentSpec

    res = await app.subagent_runner.run(
        SubagentSpec(title="db", goal="query", pack_descriptions={"db": "database"}, preserve_tool_prefix=False),
        mode,
        parent_ctx,
    )
    assert res.ok is True
    assert res.routing_mode == "system1_packed"
    assert "db" in res.routed_packs
    # 确认发往子代理 LLM 的消息中未注入错误锁定引导尾注，且工具真实执行成功
    child_calls = router.chat("chat.main").calls
    assert len(child_calls) == 2
    assert not any("Tool disclosure notice" in str(m.blocks) for m in child_calls[0]["messages"])
    assert any(
        b.type == "tool_result" and "DB_ROWS_42" in b.content
        for m in child_calls[1]["messages"]
        for b in m.blocks
    )


async def test_r06_p2_1_p2_2_expand_from_route_initial_and_bilingual_meta_tools() -> None:
    """R06 P2-1/P2-2：route_initial_packs 支持 expand 扩容；frozen 引导与拦截支持中英文与动态元工具名。"""
    # P2-1：active_packs=None + route_initial_packs=["core"] 时 expand_tool_access 正常扩容
    app = AgentRuntimeApp(
        llm=ScriptedLlmRouter(),
        profile=LocaleProfile.zh(),
        loop_config=LoopConfig(disclosure_mode="frozen_prefix_guard"),
    )
    mode = ModeSpec(name="default", system_prompt="sys")
    app.register_mode(mode)

    @local_tool(name="core_t", description="c", parameters_schema={"type": "object"}, pack="core")
    async def core_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="core")

    @local_tool(name="db_t", description="d", parameters_schema={"type": "object"}, pack="db")
    async def db_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="db")

    @local_tool(
        name="custom_finder",
        description="find",
        parameters_schema={"type": "object"},
        pack="core",
        is_meta=True,
    )
    async def custom_finder(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="found")

    app.register_tool(core_t)
    app.register_tool(db_t)
    app.register_tool(custom_finder)
    app.register_progressive_disclosure(
        pack_descriptions={"core": "core", "db": "db"},
        include_search=False,
        include_expand=True,
    )
    disc_hook = next(
        h for h in app.pipeline.after_tool_hooks if isinstance(h, guards_mod.ProgressiveDisclosureHook)
    )
    ctx_zh = app.create_context(user_id="u", username="u")
    ctx_zh.active_packs = None
    ctx_zh.route_initial_packs = ["core"]

    # P2-2：中文提示 + 动态元工具名（custom_finder / expand_tool_access），不含不存在的 search_tools
    st = TurnState(spec=TurnSpec(turn_input=TurnInput(message="m"), mode=mode), mode=mode, ctx=ctx_zh)
    await app.kernel._visibility_reconciler.reconcile(st)
    tail_text = st.ephemeral_tail_messages[-1].blocks[0].text
    assert "工具披露提示" in tail_text
    assert "custom_finder" in tail_text and "expand_tool_access" in tail_text
    assert "search_tools" not in tail_text

    v_locked = await disc_hook.before_tool(ToolCallRequest("1", "db_t", {}), db_t, mode, ctx_zh)
    assert isinstance(v_locked, ToolShortCircuitErr)
    assert "尚未解锁" in v_locked.hint and "custom_finder" in v_locked.hint and "search_tools" not in v_locked.hint

    # 无元工具模式：不引导调用任何不存在的元工具
    app_nometa = AgentRuntimeApp(llm=ScriptedLlmRouter(), loop_config=LoopConfig(disclosure_mode="frozen_prefix_guard"))
    app_nometa.register_mode(mode)
    app_nometa.register_tool(core_t)
    app_nometa.register_tool(db_t)
    ctx_en = app_nometa.create_context(user_id="u", username="u")
    ctx_en.active_packs = ["core"]
    st_en = TurnState(spec=TurnSpec(turn_input=TurnInput(message="m"), mode=mode), mode=mode, ctx=ctx_en)
    await app_nometa.kernel._visibility_reconciler.reconcile(st_en)
    en_tail = st_en.ephemeral_tail_messages[-1].blocks[0].text
    assert "Tool disclosure notice" in en_tail and "search_tools" not in en_tail and "expand_tool_access" not in en_tail

    # 执行 P2-1 expand_tool_access 扩容合并
    expand_spec = app.registry.get("expand_tool_access")
    assert expand_spec is not None
    await disc_hook.after_tool(
        ToolCallRequest("e1", "expand_tool_access", {"packs": ["db"]}),
        ToolResult(ok=True, text="ok"),
        expand_spec,
        mode,
        ctx_zh,
    )
    assert ctx_zh.active_packs == ["core", "db"]


async def test_r06_p2_3_and_p2_7_after_pause_request_id_and_usage_accounting() -> None:
    """R06 P2-3/P2-7：after_tool pause_hitl 写 hitl_request_id，Tier2 与消歧 judgment 计入 llm_calls/usage。"""
    from tidaltolabs.agent_core.context import is_placeholder_tool_message as ctx_is_ph

    assert is_placeholder_tool_message is ctx_is_ph

    # P2-3：after_tool 触发 pause_hitl 时，后续未执行兄弟占位携带 hitl_request_id
    router = ScriptedLlmRouter(
        [
            ScriptedReply(
                tool_calls=(
                    ToolCall(id="pa1", name="t1", arguments={}),
                    ToolCall(id="pa2", name="t2", arguments={}),
                )
            )
        ]
    )
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="default", system_prompt="sys"))

    @local_tool(name="t1", description="1", parameters_schema={"type": "object"}, concurrency_safe=False)
    async def t1(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="one")

    @local_tool(name="t2", description="2", parameters_schema={"type": "object"}, concurrency_safe=False)
    async def t2(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="two")

    class _AfterPauseFirst:
        order = 10

        async def after_tool(self, call: ToolCallRequest, res: ToolResult, _s: Any, _m: Any, _c: Any) -> Any:
            from tidaltolabs.agent_core.hooks import AfterToolOutcome

            if call.name == "t1":
                return AfterToolOutcome(
                    observation_text=res.text,
                    pause_hitl=HitlRequestPayload(
                        request_id="after_req_99",
                        kind="approval",
                        prompt="pause?",
                        options=[HitlOption(id="y", label="yes")],
                    ),
                )
            return AfterToolOutcome(observation_text=res.text)

    app.register_tool(t1)
    app.register_tool(t2)
    app.register_hook(_AfterPauseFirst())
    persisted: list[LlmMessage] = []

    async def _persist(msgs: Any, kind: str) -> None:
        if kind == "tool_results":
            persisted.extend(msgs)

    _ = await collect_turn_frames(app.run_turn(TurnInput(message="go"), on_step_persisted=_persist))
    by_id = {m.blocks[0].call_id: m for m in persisted}
    assert get_tool_message_result_kind(by_id["pa2"]) == "hitl_sibling_skipped"
    assert by_id["pa2"].metadata.get("hitl_request_id") == "after_req_99"

    # P2-7：Tier 2 摘要与 DisambiguationRouterHook judgment_spec 计入 llm_calls 和 usage
    gov = ContextGovernance(CompactionConfig(history_compact_trigger_tokens=10, keep_recent_history_messages=2))

    async def _fake_compact(**_kw: Any) -> CompactionOutcome:
        return CompactionOutcome(
            compacted=True,
            summary="S" * 10,
            kept_history=[LlmMessage.text("user", "u1"), LlmMessage.text("assistant", "a1")],
            before_tokens=500,
            after_tokens=100,
            usage=TokenUsage(prompt_tokens=12, completion_tokens=3, total_tokens=15),
        )

    gov.maybe_compact_history = _fake_compact  # type: ignore[method-assign]
    rec = ContextBudgetReconciler(gov)
    ctx = make_test_context(llm=ScriptedLlmRouter(context_window=200))
    st = TurnState(
        spec=TurnSpec(turn_input=TurnInput(message="m"), mode=ModeSpec(name="default", system_prompt="sys")),
        mode=ModeSpec(name="default", system_prompt="sys"),
        ctx=ctx,
        messages=[LlmMessage.text("user", "U" * 400) for _ in range(4)],
    )
    await rec.reconcile(st)
    assert st.usage.llm_calls == 1 and st.usage.prompt_tokens == 12

    d_judg = DisambiguationRouterHook(
        config=DisambiguationConfig(
            judgment_spec=JudgmentSpec(
                name="j",
                output="text",
                max_attempts=1,
                failure_policy="fail_open",
                max_tokens=64,
            ),
            judgment_input_builder=lambda t, _m, _c: JudgmentInput(
                instruction="check", materials=[("q", t.message)], directive="ok"
            ),
            hitl_request_builder=lambda _t, _m, _c, _v: HitlRequestPayload(
                request_id="jg_u", kind="disambiguation", prompt="Pick?", options=[HitlOption(id="1", label="1")]
            ),
        )
    )
    j_ctx = make_test_context(
        llm=ScriptedLlmRouter(
            [ScriptedReply(content="ambig", usage=TokenUsage(prompt_tokens=9, completion_tokens=4, total_tokens=13))]
        )
    )
    _ = await d_judg.route(TurnInput(message="x"), ModeSpec(name="default", system_prompt="s"), j_ctx)
    assert j_ctx.usage.llm_calls == 1 and j_ctx.usage.prompt_tokens == 9 and j_ctx.usage.completion_tokens == 4
