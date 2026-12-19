"""LT 状态机跃迁矩阵、12 态时序、子代理隔离与输出表面净化测试。"""

from __future__ import annotations

import json
from typing import Any

import httpx
from conftest import make_app, make_context, make_router, make_sse_response, make_sse_text, make_sse_tool_calls
from tidaltolabs.agent_llm import LlmMessage
from tidaltolabs.agent_protocol import (
    DonePayload,
    HitlOption,
    HitlRequestPayload,
    InvalidTransitionError,
    PhaseChangedPayload,
    build_sse_frame,
)

from tidaltolabs.agent_core import (
    AgentContext,
    AgentRuntimeApp,
    CompactionConfig,
    DefaultZhPromptCatalog,
    FailurePolicy,
    LoopConfig,
    ModeSpec,
    RouteHitlPause,
    SubagentRunner,
    SubagentSpec,
    ToolCallRequest,
    ToolResult,
    TurnErrorOutcome,
    TurnInput,
    TurnSpec,
    TurnState,
    local_tool,
)
from tidaltolabs.agent_core.disclosure import ToolResultBudgetHook
from tidaltolabs.agent_core.hooks import DecisionPipeline
from tidaltolabs.agent_core.output_guard import OutputSurfaceGuard
from tidaltolabs.agent_core.reconcilers import ContextBudgetReconciler, ReconcileResult
from tidaltolabs.agent_core.subagent import PolymorphicSubtaskDispatcher, SubagentFrameProjector


def test_turn_state_transition_matrix_enforcement() -> None:
    """校验 TurnState 强类型子状态收敛、共享 usage 与 ALLOWED_TRANSITIONS 约束。"""
    router = make_router(lambda _r: httpx.Response(500))
    mode = ModeSpec(name="default", system_prompt="sys")
    turn = TurnInput(message="hello")
    spec = TurnSpec(turn_input=turn, mode=mode, context_window=4096)
    ctx = make_context(router, active_packs=["core"])
    st = TurnState(spec=spec, mode=mode, ctx=ctx)

    # 所有权收敛：ctx 独占 active_packs/latest_user_text，TurnState 与 ctx 共享 usage 引用
    assert ctx.latest_user_text == "hello"
    assert ctx.active_packs == ["core"]
    assert st.spec.context_window == 4096
    assert st.usage is ctx.usage

    # 非法跳阶段抛出 InvalidTransitionError
    with __import__("pytest").raises(InvalidTransitionError):
        st.transition_to("act_tools", reason="illegal_jump")

    # 合法跃迁经 synthesis 收口至 done，终态禁止再出边
    for next_phase in ("route", "reconcile", "call_llm", "act_tools", "synthesis", "finalize", "done"):
        st.transition_to(next_phase)
    with __import__("pytest").raises(InvalidTransitionError):
        st.transition_to("finalize")


async def test_12_phase_lt_sequence_and_budget_nudge() -> None:
    """验证 ReAct -> 超步 -> synthesis -> finalize -> done 时序及英文默认预算尾注。"""
    call_count = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(req.content.decode("utf-8"))
        if call_count == 1:
            return make_sse_tool_calls([("tc_1", "ping_tool", {})])
        if call_count == 2:
            assert any("Budget notice" in str(m.get("content")) for m in body["messages"])
            return make_sse_tool_calls([("tc_2", "ping_tool", {})])
        # 第 3 次对应 synthesis 无工具收口
        assert body.get("tools") is None
        return make_sse_text("Budget-safe final summary.")

    app = make_app(
        handler,
        compaction_config=CompactionConfig(
            soft_budget_ratio=0.1,
            mid_budget_ratio=0.2,
            hard_budget_ratio=0.95,
            keep_recent_history_messages=2,
            default_context_window=200,
        ),
        loop_config=LoopConfig(budget_nudge_remaining_steps=1),
    )
    app.register_mode(ModeSpec(name="default", system_prompt="sys", default_max_steps=2))

    @local_tool(name="ping_tool", description="ping", parameters_schema={"type": "object"})
    async def ping_tool(_args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="pong " * 40)

    app.register_tool(ping_tool)
    frames = [f async for f in app.run_turn(TurnInput(message="start probe " * 20))]

    phases = [
        f.payload.to_phase
        for f in frames
        if f.event == "phase_changed" and isinstance(f.payload, PhaseChangedPayload)
    ]
    assert phases == [
        "route",
        "reconcile",
        "call_llm",
        "act_tools",
        "reconcile",
        "call_llm",
        "act_tools",
        "synthesis",
        "finalize",
        "done",
    ]
    done = [f.payload for f in frames if f.event == "done"][-1]
    assert isinstance(done, DonePayload)
    assert done.finish_reason == "max_steps"
    assert (done.telemetry or {})["phase"] == "done"
    assert len((done.telemetry or {})["transitions"]) == len(phases)


async def test_fail_closed_reconciler_and_error_hook_isolation() -> None:
    """验证 fail_closed Reconciler 抛错且前序 TurnErrorHook 崩溃时仍隔离并发射 failed/error。"""

    class _BrokenReconciler:
        name = "broken"
        order = 25
        failure_policy: FailurePolicy = "fail_closed"

        async def reconcile(self, _st: TurnState) -> ReconcileResult | None:
            raise RuntimeError("reconciler_fatal")

    class _BadErrHook:
        order = 1

        async def on_turn_error(
            self,
            _exc: Exception,
            _t: TurnInput,
            _m: ModeSpec,
            _c: AgentContext,
        ) -> TurnErrorOutcome | None:
            raise RuntimeError("err_hook_bug")

    class _GoodErrHook:
        order = 2

        async def on_turn_error(
            self,
            exc: Exception,
            _t: TurnInput,
            _m: ModeSpec,
            _c: AgentContext,
        ) -> TurnErrorOutcome | None:
            return TurnErrorOutcome(error_code="RECONCILE_FAILED", message=f"controlled: {exc}", retryable=False)

    app = make_app(lambda _r: httpx.Response(500))
    app.register_reconciler(_BrokenReconciler())
    app.register_hook(_BadErrHook())
    app.register_hook(_GoodErrHook())

    err_frames = [f async for f in app.run_turn(TurnInput(message="hi"))]
    assert any(
        f.event == "phase_changed" and isinstance(f.payload, PhaseChangedPayload) and f.payload.to_phase == "failed"
        for f in err_frames
    )
    assert err_frames[-1].event == "error"


async def test_tier2_rolling_summary_reuse_and_compacted_events() -> None:
    """验证 Reconcile 发射 context_compacted 且二次 Tier 2 复用 compaction.rolling_summary。"""
    from tidaltolabs.agent_core.compaction import ContextGovernance

    summary_prompts: list[str] = []

    def compact_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if not body.get("stream"):
            summary_prompts.append(json.dumps(body.get("messages", []), ensure_ascii=False))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": f"rolling_summary_{len(summary_prompts)}"}}]},
            )
        return make_sse_text("Compacted reply.")

    comp_cfg = CompactionConfig(
        default_context_window=600,
        soft_budget_ratio=0.10,
        mid_budget_ratio=0.15,
        hard_budget_ratio=0.95,
        keep_recent_history_messages=2,
        min_compact_gain_ratio=0.05,
    )
    router = make_router(compact_handler)
    app = AgentRuntimeApp(llm=router, compaction_config=comp_cfg, prompt_catalog=DefaultZhPromptCatalog())
    cmp_mode = ModeSpec(
        name="default",
        system_prompt="sys",
        model_slots={"main": "chat.main", "compactor": "chat.main"},
    )
    app.register_mode(cmp_mode)

    long_history = [
        LlmMessage.text("user" if i % 2 == 0 else "assistant", f"History_{i} " + ("detail " * 80))
        for i in range(6)
    ]
    cmp_frames = [
        f
        async for f in app.run_turn(
            TurnInput(message="summarize", history=long_history),
            context_window=600,
        )
    ]
    compacted_frames = [f for f in cmp_frames if f.event == "context_compacted"]
    assert len(compacted_frames) >= 1
    assert compacted_frames[0].payload.before_tokens > compacted_frames[0].payload.after_tokens  # type: ignore[union-attr]
    done_telemetry = cmp_frames[-1].payload.telemetry or {}  # type: ignore[union-attr]
    assert "tier2_summary" in done_telemetry.get("compactedLayers", [])

    # 直接复测第二次 Tier 2 传入 existing_summary
    gov = ContextGovernance(comp_cfg, prompt_catalog=DefaultZhPromptCatalog())
    rec = ContextBudgetReconciler(gov)
    ctx_t2 = make_context(router, conversation_uid="c_t2", run_id="r_t2")
    st_t2 = TurnState(
        spec=TurnSpec(turn_input=TurnInput(message="go"), mode=cmp_mode, context_window=600),
        mode=cmp_mode,
        ctx=ctx_t2,
        messages=[LlmMessage.text("system", "sys"), *long_history],
    )
    r1 = await rec.reconcile(st_t2)
    assert r1 is not None and st_t2.compaction.rolling_summary is not None
    first_summary = st_t2.compaction.rolling_summary
    st_t2.messages.extend(
        [
            LlmMessage.text("user", "follow-up question " + ("long text " * 80)),
            LlmMessage.text("assistant", "follow-up answer " + ("long text " * 80)),
        ]
    )
    await rec.reconcile(st_t2)
    assert any(first_summary in p for p in summary_prompts)


async def test_route_hitl_pause_finalizes_to_parked_hitl() -> None:
    """验证 RouteHitlPause 经 finalize -> parked_hitl 统一终态出口并输出 hitl_paused。"""
    app = make_app(lambda _r: make_sse_text("unused"))

    class _RoutePauseHook:
        order = 1

        async def route(self, _t: Any, _m: Any, _c: Any) -> Any:
            return RouteHitlPause(
                request=HitlRequestPayload(
                    request_id="route_h1",
                    kind="approval",
                    prompt="Confirm first",
                    options=[HitlOption(id="ok", label="Continue")],
                )
            )

    app.register_hook(_RoutePauseHook())
    rh_frames = [f async for f in app.run_turn(TurnInput(message="hello"))]
    assert [f.payload.to_phase for f in rh_frames if f.event == "phase_changed"] == [  # type: ignore[union-attr]
        "route",
        "finalize",
        "parked_hitl",
    ]
    assert rh_frames[-1].event == "done" and rh_frames[-1].payload.finish_reason == "hitl_paused"  # type: ignore[union-attr]


async def test_subagent_error_projector_and_dispatcher_cancel() -> None:
    """验证 Subagent 消费 error 帧返 ok=False、TurnErrorHook 透传与 Dispatcher 自动读取消回调。"""
    router = make_router(lambda _r: httpx.Response(500, json={"error": {"message": "upstream boom"}}))
    app = AgentRuntimeApp(llm=router)
    runner = SubagentRunner(registry=app.registry)
    mode = ModeSpec(name="default", system_prompt="sys")
    ctx_sub = make_context(router)

    sub_err_res = await runner.run(SubagentSpec(title="probe", goal="g"), mode, ctx_sub)
    assert sub_err_res.ok is False and sub_err_res.cancelled is False

    proj = SubagentFrameProjector(subagent_id="sub_1", subagent_title="t", parent_step_id="p1")
    await proj.handle_frame(build_sse_frame(1, "error", {"errorCode": "ERR", "message": "boom", "retryable": False}))
    assert proj.failed is True and proj.error_code == "ERR"

    sub_pipe = DecisionPipeline()

    class _SubErrHook:
        order = 1

        async def on_turn_error(self, _e: Exception, _t: TurnInput, _m: ModeSpec, _c: AgentContext) -> TurnErrorOutcome:
            return TurnErrorOutcome(error_code="SUB_ERR", message="hook error")

    sub_pipe.register(_SubErrHook())
    runner_hooked = SubagentRunner(registry=app.registry, pipeline=sub_pipe)
    sub_hook_res = await runner_hooked.run(SubagentSpec(title="probe2", goal="g"), mode, ctx_sub)
    assert sub_hook_res.ok is False and "hook error" in sub_hook_res.summary

    disp = PolymorphicSubtaskDispatcher(runner)
    dtool = disp.build_tool({"default": mode})

    async def always_cancel() -> bool:
        return True

    ctx_sub.is_cancelled_fn = always_cancel
    cancel_res = await dtool.handler({"subagent_type": "general", "goal": "cancel test"}, ctx_sub)
    assert cancel_res.ok is False and "cancelled" in cancel_res.text.lower()


async def test_stream_synthesis_respects_mid_stream_cancellation() -> None:
    """验证 stream_synthesis=True 时流中取消探测能及时终止并输出 finish_reason=cancelled。"""
    synth_calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal synth_calls
        synth_calls += 1
        if synth_calls == 1:
            return make_sse_tool_calls([("t1", "noop_t", {})])
        return make_sse_response(
            [
                {"choices": [{"delta": {"content": "part1"}}]},
                {"choices": [{"delta": {"content": "part2"}}, {"delta": {}, "finish_reason": "stop"}]},
            ]
        )

    app = make_app(handler, loop_config=LoopConfig(stream_synthesis=True))
    app.register_mode(ModeSpec(name="default", system_prompt="sys", default_max_steps=1))

    @local_tool(name="noop_t", description="noop", parameters_schema={"type": "object"})
    async def noop_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    app.register_tool(noop_t)
    chk_count = 0

    async def cancel_in_synth() -> bool:
        nonlocal chk_count
        chk_count += 1
        return synth_calls >= 2 and chk_count >= 4

    syn_frames = [f async for f in app.run_turn(TurnInput(message="run"), is_cancelled=cancel_in_synth)]
    assert syn_frames[-1].event == "done" and syn_frames[-1].payload.finish_reason == "cancelled"  # type: ignore[union-attr]


async def test_subagent_depth_limit_and_no_inherited_hash_dedup() -> None:
    """验证 SubtaskDispatcher 深度上限拦截及 Subagent 不继承父代理 seen_tool_result_hashes。"""
    seen_sub_obs: list[str] = []
    sub_turns = 0

    def sub_dup_handler(req: httpx.Request) -> httpx.Response:
        nonlocal sub_turns
        sub_turns += 1
        body = json.loads(req.content.decode("utf-8"))
        for msg in body.get("messages", []):
            if msg.get("role") == "tool":
                seen_sub_obs.append(str(msg.get("content", "")))
        if sub_turns == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "sc1",
                                        "type": "function",
                                        "function": {"name": "dup_probe", "arguments": "{}"},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "sub done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
            },
        )

    app = make_app(sub_dup_handler)
    mode = ModeSpec(name="default", system_prompt="sys")
    big_payload = "VERIFIED_PAYLOAD_" + ("X" * 600)

    @local_tool(name="dup_probe", description="probe", parameters_schema={"type": "object"})
    async def dup_probe(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text=big_payload)

    app.register_tool(dup_probe)
    app.register_hook(ToolResultBudgetHook())
    ctx_parent = app.create_context(user_id=1, username="u", mode="default")

    await app.pipeline.run_after_tool(
        ToolCallRequest("p_call", "dup_probe", {}),
        ToolResult(ok=True, text=big_payload),
        dup_probe,
        mode,
        ctx_parent,
    )
    assert len(ctx_parent.seen_tool_result_hashes) == 1

    runner = SubagentRunner(registry=app.registry, pipeline=app.pipeline)
    sub_res = await runner.run(SubagentSpec(title="no dedup", goal="read full"), mode, ctx_parent)
    assert sub_res.ok and seen_sub_obs and big_payload in seen_sub_obs[0]

    # 深度上限拦截
    disp = PolymorphicSubtaskDispatcher(runner)

    async def _noop_custom(*_a: Any) -> Any:
        return None

    disp.register_handler("custom", _noop_custom)  # type: ignore[arg-type]
    ctx_deep = make_context(app.llm, depth=1)  # type: ignore[arg-type]
    deep_res = await disp.dispatch(subagent_type="custom", title="t", goal="g", mode=mode, ctx=ctx_deep)
    assert not deep_res.ok and "depth" in deep_res.summary.lower()


def test_extra_tool_names_owner_and_output_surface_guard_neutral() -> None:
    """验证 extra_tool_names 单一真源归属 AgentContext 且 OutputSurfaceGuard 零数仓内置词表。"""
    router = make_router(lambda _r: httpx.Response(500))
    ctx = make_context(router, extra_tool_names=["base_t"])
    mode = ModeSpec(name="default", system_prompt="sys")
    st = TurnState(spec=TurnSpec(turn_input=TurnInput(message="x"), mode=mode), mode=mode, ctx=ctx)

    # TurnState 不再拥有双向 proxy 属性，直接读写 ctx.extra_tool_names
    assert not hasattr(st, "extra_tool_names")
    ctx.extra_tool_names.append("rec_t")
    assert set(ctx.extra_tool_names) == {"base_t", "rec_t"}

    default_guard = OutputSurfaceGuard()
    kept = "Analyze dws_sale and org_code subtree size first, then present 120 tons verified."
    assert "dws_sale" in default_guard.clean(kept)

    sg = OutputSurfaceGuard(mode_term_replacements={"m1": {"内部向量库": "知识库", "postgres_db": "数据库"}})
    assert sg.clean("查询了内部向量库和 postgres_db", mode="m1") == "查询了知识库和 数据库"
