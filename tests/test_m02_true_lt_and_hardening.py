"""M02 真 LT 状态机重构、权限收口、并发批 HITL、子代理取消与工具适配器加固测试。"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from tidaltolabs.agent_llm import LlmKitConfig, LlmRouter, ModelSpec, ProviderConfig, SlotBinding
from tidaltolabs.agent_protocol import (
    DonePayload,
    HitlOption,
    HitlRequestPayload,
    InvalidTransitionError,
    PhaseChangedPayload,
)

from tidaltolabs.agent_core import (
    AfterToolOutcome,
    AgentContext,
    AgentRuntimeApp,
    CompactionConfig,
    ExitAccept,
    FailurePolicy,
    HttpApiEndpoint,
    HttpApiToolAdapter,
    LoopConfig,
    McpToolAdapter,
    ModeSpec,
    OutputSurfaceGuard,
    PolymorphicSubtaskDispatcher,
    ReadOnlyPolicy,
    ReconcileResult,
    ReplyLanguageExitGateHook,
    RoleBasedAccessPolicy,
    SubagentRunner,
    SubagentSpec,
    ToolCallRequest,
    ToolPauseHitl,
    ToolProceed,
    ToolResult,
    ToolRiskLevel,
    TurnErrorOutcome,
    TurnInput,
    TurnSpec,
    TurnState,
    create_search_tools_spec,
    local_tool,
)


def _sse(chunks: list[dict[str, Any]]) -> httpx.Response:
    lines = [f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]
    return httpx.Response(200, text="".join(lines), headers={"content-type": "text/event-stream"})


def _router(handler: Any) -> tuple[httpx.AsyncClient, LlmRouter]:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(
        LlmKitConfig(
            providers={"p": ProviderConfig(id="p", base_url="http://mock.local/v1")},
            models={"p/c": ModelSpec(id="p/c", provider="p", model_name="c", kind="chat", api="openai-completions")},
            slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/c")},
        ),
        http_client=client,
    )
    return client, router


def test_turn_state_transition_matrix_enforcement() -> None:
    """校验 TurnState 强类型收编字段及 ALLOWED_TRANSITIONS 非法跃迁/终态出边阻断。"""
    _, router = _router(lambda _r: httpx.Response(500))
    mode = ModeSpec(name="default", system_prompt="sys")
    turn = TurnInput(message="hello")
    spec = TurnSpec(turn_input=turn, mode=mode, context_window=4096)
    ctx = AgentContext(
        user_id="u1",
        username="u1",
        mode="default",
        principal=None,
        conversation_uid="c",
        run_id="r",
        llm=router,
        active_packs=["core"],
    )
    st = TurnState(spec=spec, mode=mode, ctx=ctx)

    assert st.latest_user_text == "hello"
    assert ctx.latest_user_text == "hello"
    assert st.active_packs == ["core"]
    assert st.context_window_override == 4096

    # 非法跳阶段抛出 InvalidTransitionError
    with pytest.raises(InvalidTransitionError):
        st.transition_to("act_tools", reason="illegal_jump")

    # 合法跃迁经 synthesis 收口至 done，终态禁止再出边
    st.transition_to("route")
    st.transition_to("reconcile")
    st.transition_to("call_llm")
    st.transition_to("act_tools")
    st.transition_to("synthesis")
    st.transition_to("finalize")
    st.transition_to("done")
    with pytest.raises(InvalidTransitionError):
        st.transition_to("finalize")


async def test_12_phase_lt_sequence_budget_nudge_tier2_and_fail_closed_error_isolation() -> None:
    """验证 ReAct->超步->synthesis->finalize->done 12态序列、BudgetNudgeReconciler、Tier 2 与 fail_closed 错隔。"""
    call_count = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(req.content.decode("utf-8"))
        if call_count == 1:
            return _sse(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "tc_1", "function": {"name": "ping_tool", "arguments": "{}"}}
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            )
        if call_count == 2:
            assert any("仅剩约 1 步预算" in str(m.get("content")) for m in body["messages"])
            return _sse(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "tc_2", "function": {"name": "ping_tool", "arguments": "{}"}}
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            )
        # 第 3 次对应 synthesis 无工具收口
        assert body.get("tools") is None
        return _sse(
            [
                {"choices": [{"delta": {"content": "已按预算安全收口总结。"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
        )

    client, router = _router(handler)
    app = AgentRuntimeApp(
        llm=router,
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
    frames = [f async for f in app.run_turn(TurnInput(message="开始探测 " * 20))]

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

    # fail_closed Reconciler 抛错 + 前序 TurnErrorHook 自身崩溃隔离，仍发射 failed 态与脱敏 error 帧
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
            return TurnErrorOutcome(error_code="RECONCILE_FAILED", message=f"受控异常: {exc}", retryable=False)

    app_err = AgentRuntimeApp(llm=router)
    app_err.register_mode(ModeSpec(name="default", system_prompt="sys"))
    app_err.register_reconciler(_BrokenReconciler())
    app_err.register_hook(_BadErrHook())
    app_err.register_hook(_GoodErrHook())
    err_frames = [f async for f in app_err.run_turn(TurnInput(message="hi"))]
    assert any(
        f.event == "phase_changed" and isinstance(f.payload, PhaseChangedPayload) and f.payload.to_phase == "failed"
        for f in err_frames
    )
    assert err_frames[-1].event == "error"
    await client.aclose()


async def test_m02_disclosure_rbac_no_shrink_and_concurrent_hitl_pairing() -> None:
    """验证 search/expand 真实 ModeSpec 权限门禁、不误缩容 active_packs、ToolGraph 回注与并发批 HITL 闭合配对。"""
    call_seq = 0
    seen_desc: str = ""

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal call_seq, seen_desc
        call_seq += 1
        body = json.loads(req.content.decode("utf-8"))
        for t in body.get("tools") or []:
            if t["function"]["name"] == "read_b":
                props = t["function"]["parameters"].get("properties") or {}
                if "item_id" in props:
                    seen_desc = str(props["item_id"].get("description") or "")
        return _sse(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "c_r1", "function": {"name": "read_a", "arguments": "{}"}},
                                    {
                                        "index": 1,
                                        "id": "c_r2",
                                        "function": {"name": "read_b", "arguments": '{"item_id":"1"}'},
                                    },
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            ]
        )

    client, router = _router(handler)
    app = AgentRuntimeApp(llm=router)
    rbac = RoleBasedAccessPolicy(allowed_roles=frozenset({"viewer"}))
    mode = ModeSpec(
        name="readonly",
        system_prompt="sys",
        access_policy=rbac,
        risk_policy=ReadOnlyPolicy(),
    )
    app.register_mode(mode)
    assert "readonly" in app.list_modes()
    assert app.list_capabilities() == {}

    @local_tool(
        name="read_a",
        description="读取条目列表",
        parameters_schema={"type": "object"},
        domain="item",
        result_scale="paged",
        pack="reader",
        concurrency_safe=True,
        risk_level=ToolRiskLevel.READ,
    )
    async def read_a(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    @local_tool(
        name="read_b",
        description="查看条目详情",
        parameters_schema={"type": "object", "properties": {"item_id": {"type": "string", "description": "条目ID"}}},
        domain="item",
        pack="reader",
        concurrency_safe=True,
        risk_level=ToolRiskLevel.READ,
    )
    async def read_b(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    @local_tool(
        name="admin_write",
        description="管理员写操作",
        parameters_schema={"type": "object"},
        pack="admin",
        risk_level=ToolRiskLevel.SAFE_WRITE,
    )
    async def admin_write(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    app.register_tool(read_a)
    app.register_tool(read_b)
    app.registry.register(admin_write)
    graph = app.register_progressive_disclosure(pack_descriptions={"reader": "只读工具", "admin": "管理写工具"})
    assert "read_a" in graph.producers_of("item")
    assert len(app.registry.list_all_specs()) >= 4

    # 使用真实 mode_resolver 的 search_tools 与 expand_tool_access 绝不暴露 admin_write 给 viewer
    ctx_viewer = app.create_context(user_id="u_v", username="v", mode="readonly", principal={"roles": ["viewer"]})
    search_spec = app.registry.get("search_tools")
    assert search_spec is not None
    sr = await search_spec.handler({"query": "admin 管理 写"}, ctx_viewer)
    assert not any(it["name"] == "admin_write" for it in sr.data)

    expand_spec = app.registry.get("expand_tool_access")
    assert expand_spec is not None
    er = await expand_spec.handler({"packs": ["admin"]}, ctx_viewer)
    assert er.data["unlockedTools"] == []

    # 无预设 active_packs 时 add_tools 不应把 ctx.metadata["active_packs"] 缩容为 ["core"]
    ctx_search_res = await search_spec.handler({"query": "条目"}, ctx_viewer)
    assert ctx_search_res.ok
    from tidaltolabs.agent_core import ProgressiveDisclosureHook

    disc_hook = ProgressiveDisclosureHook()
    await disc_hook.after_tool(ToolCallRequest("s1", "search_tools"), ctx_search_res, search_spec, mode, ctx_viewer)
    assert ctx_viewer.active_packs is None
    assert "read_a" in ctx_viewer.extra_tool_names

    # 第 2 个并发工具 read_b 返回 ToolPauseHitl，应先关闭 read_a 的 step_end 并补全两者 tool_results
    class _PauseSecondHook:
        order = 10

        async def before_tool(self, call: ToolCallRequest, _s: Any, _m: ModeSpec, _c: AgentContext) -> Any:
            if call.name == "read_b":
                return ToolPauseHitl(
                    request=HitlRequestPayload(
                        request_id="req_b",
                        kind="approval",
                        prompt="确认查看详情？",
                        options=[HitlOption(id="yes", label="是")],
                    )
                )
            return ToolProceed()

    app.register_hook(_PauseSecondHook())
    persisted: list[tuple[str, int]] = []

    async def on_p(msgs: Any, kind: str) -> None:
        persisted.append((kind, len(msgs)))

    frames = [
        f
        async for f in app.run_turn(
            TurnInput(message="查条目", mode="readonly"),
            principal={"roles": ["viewer"]},
            on_step_persisted=on_p,
        )
    ]
    # register_progressive_disclosure 回注内核 ToolGraph 后，read_b 的参数含 read_a 指引
    assert "read_a" in seen_desc
    step_starts = [f for f in frames if f.event == "step_start"]
    step_ends = [f for f in frames if f.event == "step_end"]
    assert len(step_starts) == 2 and len(step_ends) == 2
    assert all(e.payload.status == "blocked" for e in step_ends)  # type: ignore[union-attr]
    assert persisted == [("assistant_tool_calls", 1), ("tool_results", 2)]
    assert frames[-1].event == "done" and frames[-1].payload.finish_reason == "hitl_paused"  # type: ignore[union-attr]
    assert [f.payload.to_phase for f in frames if f.event == "phase_changed"] == [  # type: ignore[union-attr]
        "route",
        "reconcile",
        "call_llm",
        "act_tools",
        "finalize",
        "parked_hitl",
    ]
    await client.aclose()


async def test_tool_batch_executor_batches_parallel_tool_results_persist() -> None:
    """验证并发只读工具批正常完成时，persist(..., 'tool_results') 仅单次调用且包含批内全部 2 条消息。"""
    call_idx = 0

    def _handler(_req: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return _sse(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "p1", "function": {"name": "r1", "arguments": "{}"}},
                                        {"index": 1, "id": "p2", "function": {"name": "r2", "arguments": "{}"}},
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            )
        return _sse([{"choices": [{"delta": {"content": "好了"}, "finish_reason": "stop"}]}])

    client, router = _router(_handler)
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="m", system_prompt="sys", model_slots={"main": "chat.main"}))

    @local_tool(
        name="r1",
        description="r1",
        parameters_schema={"type": "object", "properties": {}},
        concurrency_safe=True,
        risk_level=ToolRiskLevel.READ,
    )
    async def _r1(_args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="val")

    @local_tool(
        name="r2",
        description="r2",
        parameters_schema={"type": "object", "properties": {}},
        concurrency_safe=True,
        risk_level=ToolRiskLevel.READ,
    )
    async def _r2(_args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="val")

    app.registry.register(_r1)
    app.registry.register(_r2)

    persisted: list[tuple[str, int]] = []

    async def _persist(msgs: Any, kind: str) -> None:
        persisted.append((kind, len(msgs)))

    _ = [
        f
        async for f in app.run_turn(
            TurnInput(message="并发查两项", mode="m"),
            on_step_persisted=_persist,
        )
    ]
    assert persisted == [("assistant_tool_calls", 1), ("tool_results", 2), ("final_answer", 1)]
    await client.aclose()


async def test_m02_subagent_cancel_error_stream_synth_mcp_http_and_guards() -> None:
    """验证 Subagent 取消透传/error=ok False、stream_synthesis 取消、MCP 会话隔离锁定、HTTP URL 编码与零数仓词表。"""
    # 1. OutputSurfaceGuard 默认不含数仓业务字段前缀，注入自定义规则可生效
    default_guard = OutputSurfaceGuard()
    kept = (
        "首先分析 dws_sale 和 org_code 子树规模。好的，现在我来给出完整回答：\n\n"
        "第一采油厂昨日完成产量 120 吨并核验完毕。"
    )
    assert "dws_sale" in default_guard.clean(kept)

    # 2. ReplyLanguageExitGateHook 自动兜底读 TurnInput.message
    def rewrite_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "这是一个简洁的中文回复。" * 2}}]})

    c_lang, r_lang = _router(rewrite_handler)
    app_lang = AgentRuntimeApp(llm=r_lang)
    ctx_lang = app_lang.create_context(user_id=1, username="u", turn=TurnInput(message="请用中文总结现状"))
    exit_v = await ReplyLanguageExitGateHook(min_letters=10).check_exit(
        "This is a long English paragraph describing system telemetry metrics and deployment architecture.",
        ModeSpec(name="default", system_prompt="sys"),
        ctx_lang,
    )
    assert isinstance(exit_v, ExitAccept) and "中文回复" in exit_v.final_text
    await c_lang.aclose()

    # 3. SubagentRunner 消费 error 帧返 ok=False + stream_synthesis 中断检查
    def err_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "upstream boom"}})

    c_sub, r_sub = _router(err_handler)
    runner = SubagentRunner(registry=app_lang.registry)
    ctx_sub = AgentContext(
        user_id=1,
        username="u",
        mode="default",
        principal=None,
        conversation_uid="c",
        run_id="r",
        llm=r_sub,
    )
    sub_err_res = await runner.run(
        SubagentSpec(title="探测", goal="g"),
        ModeSpec(name="default", system_prompt="sys"),
        ctx_sub,
    )
    assert sub_err_res.ok is False and sub_err_res.cancelled is False

    # 带 TurnErrorHook 发射 error 帧时 SubagentFrameProjector 同样精确识别失败返回 ok=False
    from tidaltolabs.agent_protocol import build_sse_frame

    from tidaltolabs.agent_core import DecisionPipeline, SubagentFrameProjector

    proj = SubagentFrameProjector(subagent_id="sub_1", subagent_title="t", parent_step_id="p1")
    await proj.handle_frame(build_sse_frame(1, "error", {"errorCode": "ERR", "message": "boom", "retryable": False}))
    assert proj.failed is True and proj.error_code == "ERR"

    sub_pipe = DecisionPipeline()

    class _SubErrHook:
        order = 1

        async def on_turn_error(self, _e: Exception, _t: TurnInput, _m: ModeSpec, _c: AgentContext) -> TurnErrorOutcome:
            return TurnErrorOutcome(error_code="SUB_ERR", message="hook error")

    sub_pipe.register(_SubErrHook())
    runner_hooked = SubagentRunner(registry=app_lang.registry, pipeline=sub_pipe)
    sub_hook_res = await runner_hooked.run(
        SubagentSpec(title="探测2", goal="g"),
        ModeSpec(name="default", system_prompt="sys"),
        ctx_sub,
    )
    assert sub_hook_res.ok is False and "hook error" in sub_hook_res.summary

    # PolymorphicSubtaskDispatcher.build_tool 自动读取 ctx.extras["_is_cancelled"]
    disp = PolymorphicSubtaskDispatcher(runner)
    dtool = disp.build_tool({"default": ModeSpec(name="default", system_prompt="sys")})

    async def always_cancel() -> bool:
        return True

    ctx_sub.is_cancelled_fn = always_cancel
    cancel_res = await dtool.handler({"subagent_type": "general", "goal": "cancel test"}, ctx_sub)
    assert cancel_res.ok is False and "中止" in cancel_res.text

    # stream_synthesis 流中取消检查
    synth_calls = 0

    def synth_cancel_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal synth_calls
        synth_calls += 1
        if synth_calls == 1:
            return _sse(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "t1", "function": {"name": "noop_t", "arguments": "{}"}}
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            )
        return _sse(
            [
                {"choices": [{"delta": {"content": "part1"}}]},
                {"choices": [{"delta": {"content": "part2"}}, {"delta": {}, "finish_reason": "stop"}]},
            ]
        )

    c_syn, r_syn = _router(synth_cancel_handler)
    app_syn = AgentRuntimeApp(llm=r_syn, loop_config=LoopConfig(stream_synthesis=True))
    app_syn.register_mode(ModeSpec(name="default", system_prompt="sys", default_max_steps=1))

    @local_tool(name="noop_t", description="noop", parameters_schema={"type": "object"})
    async def noop_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    app_syn.register_tool(noop_t)
    chk_count = 0

    async def cancel_in_synth() -> bool:
        nonlocal chk_count
        chk_count += 1
        return synth_calls >= 2 and chk_count >= 4

    syn_frames = [f async for f in app_syn.run_turn(TurnInput(message="run"), is_cancelled=cancel_in_synth)]
    assert syn_frames[-1].event == "done" and syn_frames[-1].payload.finish_reason == "cancelled"  # type: ignore[union-attr]
    await c_sub.aclose()
    await c_syn.aclose()

    # 4. McpToolAdapter 并发初始化仅握手一次 & 按 user_id 隔离 session & 404 重建
    init_calls_by_user: dict[str, int] = {"1": 0, "2": 0}
    seen_sids: list[str | None] = []

    def mcp_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        uid = req.headers.get("X-User-Id", "1")
        sid = req.headers.get("Mcp-Session-Id")
        method = body.get("method")
        if method == "initialize":
            init_calls_by_user[uid] = init_calls_by_user.get(uid, 0) + 1
            return httpx.Response(
                200,
                headers={"Mcp-Session-Id": f"sid-{uid}"},
                json={"jsonrpc": "2.0", "id": 0, "result": {}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        seen_sids.append(sid)
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": f"hi-{sid}"}]}},
        )

    mcp_client = httpx.AsyncClient(transport=httpx.MockTransport(mcp_handler))
    mcp = McpToolAdapter(
        name="s",
        url="http://mcp.local/rpc",
        http_client=mcp_client,
        headers_provider=lambda c: {"X-User-Id": str(c.user_id if c else "1")},
    )
    ctx_u1 = AgentContext(
        user_id=1, username="u1", mode="d", principal=None, conversation_uid="c", run_id="r", llm=r_lang
    )
    ctx_u2 = AgentContext(
        user_id=2, username="u2", mode="d", principal=None, conversation_uid="c", run_id="r", llm=r_lang
    )
    await asyncio.gather(
        mcp._rpc("tools/call", {"name": "a"}, ctx_u1),
        mcp._rpc("tools/call", {"name": "b"}, ctx_u1),
        mcp._rpc("tools/call", {"name": "c"}, ctx_u2),
    )
    assert init_calls_by_user == {"1": 1, "2": 1}
    assert set(seen_sids) == {"sid-1", "sid-2"}
    await mcp.aclose()
    await mcp_client.aclose()

    # 5. HttpApiToolAdapter 路径遍历拦截（拒绝 ../ 点段）与普通特殊字符安全编码
    seen_urls: list[str] = []

    def http_handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        return httpx.Response(200, text="ok")

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(http_handler))
    api_ad = HttpApiToolAdapter(
        "api",
        [
            HttpApiEndpoint(
                name="get_item",
                method="GET",
                url="https://api.local/items/{item_id}",
                description="d",
                parameters_schema={},
            )
        ],
        http_client=http_client,
    )
    specs = await api_ad.discover_tools()
    trav_res = await specs[0].handler({"item_id": "../../admin?x=1"}, ctx_u1)
    assert not trav_res.ok and trav_res.error_code == "INVALID_PATH_PARAM" and len(seen_urls) == 0
    ok_res = await specs[0].handler({"item_id": "item?x=1&y=2"}, ctx_u1)
    assert ok_res.ok and "item%3Fx%3D1%26y%3D2" in seen_urls[0]
    await api_ad.aclose()
    await http_client.aclose()


async def test_m02_review_fixes_streaming_hitl_isolation_and_guards() -> None:
    """复审回归：ToolBatchExecutor 流式、早退 step_end、parked_hitl、subagent 隔离与披露 fail-closed。"""
    # 1. ToolBatchExecutor 实时 yield：step_start 必须在慢工具结束前即被消费者收到
    tool_release = asyncio.Event()
    step_events: list[str] = []

    def stream_tool_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if len(body.get("messages", [])) <= 2:
            return _sse(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "c_slow", "function": {"name": "slow_t", "arguments": "{}"}},
                                        {"index": 1, "id": "c_fast", "function": {"name": "fast_t", "arguments": "{}"}},
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            )
        return _sse(
            [{"choices": [{"delta": {"content": "完成收口"}}]}, {"choices": [{"delta": {}, "finish_reason": "stop"}]}]
        )

    c_rt, r_rt = _router(stream_tool_handler)
    app_rt = AgentRuntimeApp(llm=r_rt)
    app_rt.register_mode(ModeSpec(name="default", system_prompt="sys"))

    @local_tool(name="slow_t", description="slow", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def slow_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        await asyncio.wait_for(tool_release.wait(), timeout=2.0)
        return ToolResult(ok=True, text="slow ok")

    @local_tool(name="fast_t", description="fast", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def fast_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="fast ok")

    app_rt.register_tool(slow_t)
    app_rt.register_tool(fast_t)

    gen = app_rt.run_turn(TurnInput(message="跑实时流"))
    saw_step_start_before_release = False
    async for fr in gen:
        step_events.append(fr.event)
        if fr.event == "step_start" and not tool_release.is_set():
            saw_step_start_before_release = True
            tool_release.set()
    assert saw_step_start_before_release is True
    assert step_events.count("step_start") == 2 and step_events.count("step_end") == 2
    await c_rt.aclose()

    # 2. after_tool 早退 (pause_hitl) 对同批剩余条目补发 step_end + fail_closed finalizer 仍可转 failed
    def two_tool_handler(_req: httpx.Request) -> httpx.Response:
        return _sse(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "t_a", "function": {"name": "first_t", "arguments": "{}"}},
                                    {"index": 1, "id": "t_b", "function": {"name": "second_t", "arguments": "{}"}},
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            ]
        )

    c_h, r_h = _router(two_tool_handler)
    app_h = AgentRuntimeApp(llm=r_h)
    app_h.register_mode(ModeSpec(name="default", system_prompt="sys"))

    @local_tool(name="first_t", description="1", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def first_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="one")

    @local_tool(name="second_t", description="2", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def second_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="two")

    app_h.register_tool(first_t)
    app_h.register_tool(second_t)

    from tidaltolabs.agent_core import AfterToolOutcome, OutputSurfaceGuard, is_english_dominant

    class _AfterPauseHook:
        order = 10

        async def after_tool(
            self,
            call: ToolCallRequest,
            res: ToolResult,
            _s: Any,
            _m: ModeSpec,
            _c: AgentContext,
        ) -> AfterToolOutcome:
            if call.name == "first_t":
                return AfterToolOutcome(
                    observation_text=res.text,
                    pause_hitl=HitlRequestPayload(
                        request_id="after_req",
                        kind="approval",
                        prompt="pause?",
                        options=[HitlOption(id="y", label="yes")],
                    ),
                )
            return AfterToolOutcome(observation_text=res.text)

    class _FailClosedFinalizer:
        order = 10
        failure_policy = "fail_closed"

        async def finalize_turn(self, _summary: Any, _turn: Any, _mode: Any, _ctx: Any) -> Any:
            raise RuntimeError("finalizer_boom")

    class _FailErrHook:
        order = 1

        async def on_turn_error(self, exc: Exception, _t: Any, _m: Any, _c: Any) -> TurnErrorOutcome:
            return TurnErrorOutcome(error_code="FIN_ERR", message=str(exc))

    app_h.register_hook(_AfterPauseHook())
    app_h.register_hook(_FailClosedFinalizer())
    app_h.register_hook(_FailErrHook())

    err_frames = [f async for f in app_h.run_turn(TurnInput(message="after_pause"))]
    end_frames = [f for f in err_frames if f.event == "step_end"]
    assert len(end_frames) == 2
    assert any(
        f.event == "phase_changed" and f.payload.to_phase == "failed"  # type: ignore[union-attr]
        for f in err_frames
    )
    assert err_frames[-1].event == "error"
    await c_h.aclose()

    # 3. 渐进披露未知模式 fail-closed + PolymorphicSubtaskDispatcher 深度门禁 & OutputSurfaceGuard 非 ASCII 映射
    c_d, r_d = _router(lambda _r: _sse([{"choices": [{"delta": {"content": "ok"}}]}]))
    app_d = AgentRuntimeApp(llm=r_d)
    app_d.register_mode(ModeSpec(name="m1", system_prompt="sys"))
    ctx_unk = app_d.create_context(user_id=1, username="u", mode="missing_mode")
    s_spec = create_search_tools_spec(app_d.registry)
    unk_res = await s_spec.handler({"query": "x"}, ctx_unk)
    assert not unk_res.ok and unk_res.error_code == "MODE_NOT_RESOLVED"

    # subagent 深度上限与自定义 handler 拦截
    runner_d = SubagentRunner(registry=app_d.registry)
    disp_d = PolymorphicSubtaskDispatcher(runner_d)
    disp_d.register_handler("custom", lambda *_a: asyncio.sleep(0))  # type: ignore[arg-type]
    ctx_deep = AgentContext(
        user_id=1,
        username="u",
        mode="m1",
        principal=None,
        conversation_uid="c",
        run_id="r",
        llm=r_d,
        depth=1,
    )
    deep_res = await disp_d.dispatch(
        subagent_type="custom",
        title="t",
        goal="g",
        mode=ModeSpec(name="m1", system_prompt="sys"),
        ctx=ctx_deep,
    )
    assert not deep_res.ok and "上限" in deep_res.summary

    # 非 ASCII 术语替换与代码围栏语种豁免
    sg = OutputSurfaceGuard(mode_term_replacements={"m1": {"内部向量库": "知识库", "postgres_db": "数据库"}})
    assert sg.clean("查询了内部向量库和 postgres_db", mode="m1") == "查询了知识库和 数据库"
    long_code_reply = (
        "```python\ndef long_english_code_block_function():\n"
        "    return 'hello world many english words'\n```\n已就绪。"
    )
    assert not is_english_dominant("请解释", long_code_reply)

    # McpToolAdapter notifications/initialized 失败回滚 session_id 与 initialized 状态
    mcp_init_fail_client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                headers={"Mcp-Session-Id": "bad-sid"},
                json={"jsonrpc": "2.0", "id": 0, "result": {}},
            )
            if json.loads(req.content.decode())["method"] == "initialize"
            else httpx.Response(500, text="notify failed")
        )
    )
    mcp_bad = McpToolAdapter(name="b", url="http://mcp.local/rpc", http_client=mcp_init_fail_client, max_sessions=2)
    with pytest.raises(Exception, match="notifications/initialized"):
        await mcp_bad._rpc("tools/call", {}, ctx_unk)
    assert mcp_bad._scope_state(mcp_bad._scope_key(ctx_unk))["initialized"] is False
    assert mcp_bad._scope_state(mcp_bad._scope_key(ctx_unk))["session_id"] is None
    await mcp_bad.aclose()
    await mcp_init_fail_client.aclose()
    await c_d.aclose()

    # 4. 第二轮复审回归：并发 search_tools 解锁不覆写、Subagent 不继承哈希折叠、Tier1 不阻塞 Tier2、
    # sync 双向合并、HttpApi query 斜杠放行、after_tool HITL_DISABLED 与缓存 ok=True
    # 4a) search_tools 并发双调用互不丢失 disclosure_delta
    @local_tool(name="alpha_tool", description="alpha metric", parameters_schema={"type": "object"}, pack="alpha")
    async def alpha_tool(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="a")

    @local_tool(name="beta_tool", description="beta metric", parameters_schema={"type": "object"}, pack="beta")
    async def beta_tool(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="b")

    app_conc_c, app_conc_r = _router(lambda _r: _sse([{"choices": [{"delta": {"content": "ok"}}]}]))
    app_conc = AgentRuntimeApp(llm=app_conc_r)
    app_conc.register_mode(ModeSpec(name="m1", system_prompt="sys"))
    app_conc.register_tool(alpha_tool)
    app_conc.register_tool(beta_tool)
    search_spec = create_search_tools_spec(app_conc.registry, mode_resolver=app_conc.get_mode)
    ctx_conc = app_conc.create_context(user_id=1, username="u", mode="m1")
    r1, r2 = await asyncio.gather(
        search_spec.handler({"query": "alpha"}, ctx_conc),
        search_spec.handler({"query": "beta"}, ctx_conc),
    )
    assert isinstance(r1.summary, dict) and "alpha_tool" in r1.summary["disclosure_delta"]["add_tools"]
    assert isinstance(r2.summary, dict) and "beta_tool" in r2.summary["disclosure_delta"]["add_tools"]
    await app_conc_c.aclose()

    # 4b) Subagent 不继承父代理的 _seen_tool_result_hashes
    from tidaltolabs.agent_core import ToolResultBudgetHook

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

    c_sd, r_sd = _router(sub_dup_handler)
    app_sd = AgentRuntimeApp(llm=r_sd)
    app_sd.register_mode(ModeSpec(name="default", system_prompt="sys"))
    big_payload = "VERIFIED_PAYLOAD_" + ("X" * 600)

    @local_tool(name="dup_probe", description="probe", parameters_schema={"type": "object"})
    async def dup_probe(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text=big_payload)

    app_sd.register_tool(dup_probe)
    app_sd.register_hook(ToolResultBudgetHook())
    ctx_parent = app_sd.create_context(user_id=1, username="u", mode="default")
    # 模拟父代理已经见过该 hash
    await app_sd.pipeline.run_after_tool(
        ToolCallRequest("p_call", "dup_probe", {}),
        ToolResult(ok=True, text=big_payload),
        dup_probe,
        ModeSpec(name="default", system_prompt="sys"),
        ctx_parent,
    )
    assert len(ctx_parent.seen_tool_result_hashes) == 1
    sub_runner_sd = SubagentRunner(registry=app_sd.registry, pipeline=app_sd.pipeline)
    sub_res_sd = await sub_runner_sd.run(
        SubagentSpec(title="验证不折叠", goal="读取完整返回值"),
        ModeSpec(name="default", system_prompt="sys"),
        ctx_parent,
    )
    assert sub_res_sd.ok and seen_sub_obs and big_payload in seen_sub_obs[0]

    # 4c) 强类型 TurnState.extra_tool_names 直接以 AgentContext 为唯一真源（无双向同步分裂）
    ctx_sync = AgentContext(
        user_id=1,
        username="u",
        mode="default",
        principal=None,
        conversation_uid="c_sync",
        run_id="r_sync",
        llm=r_sd,
        extra_tool_names=["base_t"],
    )
    st_sync = TurnState(
        spec=TurnSpec(turn_input=TurnInput(message="x"), mode=ModeSpec(name="default", system_prompt="sys")),
        mode=ModeSpec(name="default", system_prompt="sys"),
        ctx=ctx_sync,
    )
    st_sync.extra_tool_names.append("rec_t")
    assert st_sync.extra_tool_names is ctx_sync.extra_tool_names
    assert set(ctx_sync.extra_tool_names) == {"base_t", "rec_t"}

    # Tier 1 折叠极小工具输出未达 5% 降幅（tier1_compaction_helped_last=False），仍触发 Tier 2 摘要
    from tidaltolabs.agent_llm import LlmContentBlock, LlmMessage

    from tidaltolabs.agent_core.compaction import ContextGovernance
    from tidaltolabs.agent_core.kernel import ContextBudgetReconciler

    c_t2, r_t2 = _router(
        lambda _req: httpx.Response(
            200,
            json={"choices": [{"message": {"content": "浓缩核心摘要。"}, "finish_reason": "stop"}]},
        )
    )
    ctx_t2 = AgentContext(
        user_id=1,
        username="u",
        mode="default",
        principal=None,
        conversation_uid="c_t2",
        run_id="r_t2",
        llm=r_t2,
    )
    # 构造 2 轮合法 assistant(tool_call)->tool(tool_result) 供 micro_compact 识别
    msgs_t2: list[LlmMessage] = [
        LlmMessage.text("system", "sys"),
        LlmMessage.text("user", "请查询第一项"),
        LlmMessage(
            role="assistant",
            blocks=(LlmContentBlock(type="tool_call", call_id="c_t1", name="t", arguments={}),),
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="c_t1", name="t", content="X" * 450),),
        ),
        LlmMessage.text("user", "再查第二项"),
        LlmMessage(
            role="assistant",
            blocks=(LlmContentBlock(type="tool_call", call_id="c_t2", name="t", arguments={}),),
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="c_t2", name="t", content="Y" * 50),),
        ),
    ]
    for idx in range(5):
        msgs_t2.append(LlmMessage.text("user", f"长文本问题 {idx}：" + ("长对话历史背景 " * 150)))
        msgs_t2.append(LlmMessage.text("assistant", f"长文本回答 {idx}：" + ("详细推理回复 " * 150)))
    st_t2 = TurnState(
        spec=TurnSpec(
            turn_input=TurnInput(message="继续"),
            mode=ModeSpec(name="default", system_prompt="sys"),
            context_window=2000,
        ),
        mode=ModeSpec(name="default", system_prompt="sys"),
        ctx=ctx_t2,
        messages=msgs_t2,
    )
    budget_rec = ContextBudgetReconciler(
        ContextGovernance(
            CompactionConfig(
                keep_recent_history_messages=2,
                tightened_keep_tool_rounds=1,
                soft_budget_ratio=0.3,
                mid_budget_ratio=0.5,
                hard_budget_ratio=0.95,
                min_compact_gain_ratio=0.05,
            )
        )
    )
    await budget_rec.reconcile(st_t2)
    assert st_t2.tier1_compaction_helped_last is False
    assert any("历史对话工作记忆摘要" in m.plain_text() for m in st_t2.messages)
    await c_t2.aclose()

    # 4d) HttpApiToolAdapter 仅校验 URL 占位符路径参数，query/body 中的 '/' 正常放行
    seen_urls: list[str] = []

    def http_tool_handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        return httpx.Response(200, text="ok")

    http_client_q = httpx.AsyncClient(transport=httpx.MockTransport(http_tool_handler))
    http_adp = HttpApiToolAdapter(
        adapter_id="http_q",
        endpoints=[
            HttpApiEndpoint(
                name="get_item",
                method="GET",
                url="https://api.local/items/{item_id}",
                description="查询条目",
                parameters_schema={"type": "object"},
            )
        ],
        http_client=http_client_q,
    )
    http_specs = await http_adp.discover_tools()
    res_q = await http_specs[0].handler({"item_id": "item_1", "date_range": "2026/12/01"}, ctx_sync)
    assert res_q.ok is True and "2026%2F12%2F01" in seen_urls[0]
    await http_adp.aclose()
    await http_client_q.aclose()

    # 4e) allow_hitl=False 时 after_tool 触发 pause_hitl 不静默跳过，而是返回 HITL_DISABLED 并闭合余批
    seen_after_hitl_msgs: list[str] = []

    def hitl_off_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        for msg in body.get("messages", []):
            if msg.get("role") == "tool":
                seen_after_hitl_msgs.append(str(msg.get("content", "")))
        if len(body.get("messages", [])) <= 2:
            return _sse(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "h1", "function": {"name": "t_one", "arguments": "{}"}},
                                        {"index": 1, "id": "h2", "function": {"name": "t_two", "arguments": "{}"}},
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            )
        return _sse([{"choices": [{"delta": {"content": "已按只读限制收口"}}]}])

    c_ho, r_ho = _router(hitl_off_handler)
    app_ho = AgentRuntimeApp(llm=r_ho)
    app_ho.register_mode(ModeSpec(name="default", system_prompt="sys"))

    @local_tool(name="t_one", description="one", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def t_one(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="one ok")

    @local_tool(name="t_two", description="two", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def t_two(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="two ok")

    class _AfterHitlHook:
        order = 5

        async def after_tool(
            self,
            call: ToolCallRequest,
            _r: ToolResult,
            _s: Any,
            _m: ModeSpec,
            _c: AgentContext,
        ) -> AfterToolOutcome:
            if call.name == "t_one":
                return AfterToolOutcome(
                    observation_text="need hitl",
                    pause_hitl=HitlRequestPayload(
                        request_id="req_dis",
                        kind="approval",
                        prompt="需要确认",
                        options=[HitlOption(id="ok", label="同意")],
                    ),
                )
            return AfterToolOutcome(observation_text="ok")

    app_ho.register_tool(t_one)
    app_ho.register_tool(t_two)
    app_ho.register_hook(_AfterHitlHook())
    ho_spec = TurnSpec(
        turn_input=TurnInput(message="run"),
        mode=ModeSpec(name="default", system_prompt="sys"),
        allow_hitl=False,
    )
    ho_frames = [f async for f in app_ho.kernel.stream_spec(ho_spec, app_ho.create_context(user_id=1, username="u"))]
    assert not any(f.event == "hitl_request" for f in ho_frames)
    assert any("HITL_DISABLED" in m for m in seen_after_hitl_msgs)
    assert len([f for f in ho_frames if f.event == "step_end"]) == 2
    assert ho_frames[-1].event == "done" and ho_frames[-1].payload.finish_reason == "stop"  # type: ignore[union-attr]
    await c_ho.aclose()
    await c_sd.aclose()


async def test_v1_beta2_lt_compaction_events_artifact_guard_route_hitl_and_batch_honesty() -> None:
    """验证 beta.2 LT 四项收口：compacted 事件+摘要、artifact 清理、route HITL 与批诚实 step_end。"""

    from tidaltolabs.agent_llm import LlmMessage

    # 1. ReconcilePhaseHandler 发射 context_compacted、Tier 2 透传 rolling_summary 与 compactedLayers
    summary_prompts: list[str] = []

    def compact_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        msgs = body.get("messages", [])
        if not body.get("stream"):
            summary_prompts.append(json.dumps(msgs, ensure_ascii=False))
            idx = len(summary_prompts)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": f"滚动摘要_{idx}"}}]},
            )
        return _sse(
            [{"choices": [{"delta": {"content": "已收口"}}]}, {"choices": [{"delta": {}, "finish_reason": "stop"}]}]
        )

    c_cmp, r_cmp = _router(compact_handler)
    from tidaltolabs.agent_core import (
        CompactionConfig,
        ContextGovernance,
        OutputSanitizerExitGateHook,
        RouteHitlPause,
    )

    comp_cfg = CompactionConfig(
        default_context_window=600,
        soft_budget_ratio=0.10,
        mid_budget_ratio=0.15,
        hard_budget_ratio=0.95,
        keep_recent_history_messages=2,
        min_compact_gain_ratio=0.05,
    )
    gov = ContextGovernance(comp_cfg)
    app_cmp = AgentRuntimeApp(llm=r_cmp, compaction_config=comp_cfg)
    cmp_mode = ModeSpec(
        name="default",
        system_prompt="sys",
        model_slots={"main": "chat.main", "compactor": "chat.main"},
    )
    app_cmp.register_mode(cmp_mode)

    long_history = [
        LlmMessage.text("user" if i % 2 == 0 else "assistant", f"历史消息_{i} " + ("数据详情 " * 60))
        for i in range(6)
    ]
    cmp_frames = [
        f
        async for f in app_cmp.run_turn(
            TurnInput(message="总结以上历史", history=long_history),
        )
    ]
    compacted_frames = [f for f in cmp_frames if f.event == "context_compacted"]
    assert len(compacted_frames) >= 1
    assert compacted_frames[0].payload.before_tokens > compacted_frames[0].payload.after_tokens  # type: ignore[union-attr]
    done_telemetry = cmp_frames[-1].payload.telemetry or {}  # type: ignore[union-attr]
    assert "tier2_summary" in done_telemetry.get("compactedLayers", [])
    await c_cmp.aclose()

    # 验证 ContextBudgetReconciler 第二次触发 Tier 2 时将 state.rolling_summary 传入 existing_summary
    from tidaltolabs.agent_core import TurnSpec
    from tidaltolabs.agent_core.kernel import ContextBudgetReconciler, TurnState

    c_t2, r_t2 = _router(compact_handler)
    mode_t2 = cmp_mode
    ctx_t2 = AgentContext(
        user_id="u1",
        username="u1",
        mode="default",
        principal=None,
        conversation_uid="c_t2",
        run_id="r_t2",
        llm=r_t2,
    )
    st_t2 = TurnState(
        spec=TurnSpec(turn_input=TurnInput(message="go"), mode=mode_t2, context_window=600),
        mode=mode_t2,
        ctx=ctx_t2,
        messages=[LlmMessage.text("system", "sys"), *long_history],
    )
    rec_t2 = ContextBudgetReconciler(gov)
    r1 = await rec_t2.reconcile(st_t2)
    assert r1 is not None and st_t2.rolling_summary is not None
    first_summary = st_t2.rolling_summary
    st_t2.messages.extend(
        [
            LlmMessage.text("user", "追加问题 " + ("长文 " * 80)),
            LlmMessage.text("assistant", "追加回答 " + ("长文 " * 80)),
        ]
    )
    await rec_t2.reconcile(st_t2)
    assert any(first_summary in p for p in summary_prompts)
    await c_t2.aclose()

    # 2. OutputSanitizerExitGateHook 清除悬空 [[artifact:...]] 并保留已签发 custom_artifact
    ctx_art = app_cmp.create_context(user_id="u1", username="u1")
    ctx_art.emitted_artifact_ids = {"art_real", "canvas:art_real"}
    exit_hook = OutputSanitizerExitGateHook()
    ev = await exit_hook.check_exit(
        "保留 [[artifact:canvas:art_real]] 清理 [[artifact:canvas:art_fake]] 完毕",
        ModeSpec(name="default", system_prompt="sys"),
        ctx_art,
    )
    assert isinstance(ev, ExitAccept)
    assert "[[artifact:canvas:art_real]]" in ev.final_text
    assert "art_fake" not in ev.final_text

    # 2b. 实时 ctx.emit_custom_artifact 与 ctx.emit_event("chart") 自动登记并受出口门禁保护
    def stream_art_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if len(body.get("messages", [])) <= 2:
            return _sse(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "id": "ca1", "function": {"name": "emit_live", "arguments": "{}"}}
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            )
        return _sse(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "content": "见 [[artifact:canvas:live_1]] 与 [[chart:ch_live]]；"
                                "剔除 [[artifact:canvas:ghost_1]]"
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
        )

    c_la, r_la = _router(stream_art_handler)
    app_la = AgentRuntimeApp(llm=r_la)
    app_la.register_mode(ModeSpec(name="default", system_prompt="sys"))

    @local_tool(name="emit_live", description="emit", parameters_schema={"type": "object"})
    async def emit_live(_a: dict[str, Any], ctx_t: AgentContext) -> ToolResult:
        await ctx_t.emit_custom_artifact(artifact_id="live_1", artifact_type="canvas", title="实时", data={"ok": True})
        await ctx_t.emit_event("chart", {"chartId": "ch_live", "chartType": "bar", "title": "柱图", "option": {}})
        return ToolResult(ok=True, text="emitted")

    app_la.register_tool(emit_live)
    app_la.register_hook(OutputSanitizerExitGateHook())
    la_frames = [f async for f in app_la.run_turn(TurnInput(message="实时出图"))]
    la_deltas = [f.payload.delta for f in la_frames if f.event == "content_delta"]  # type: ignore[union-attr]
    assert any(f.event == "content_reset" for f in la_frames)
    la_final_text = la_deltas[-1]
    assert "[[artifact:canvas:live_1]]" in la_final_text
    assert "[[chart:ch_live]]" in la_final_text
    assert "ghost_1" not in la_final_text
    await c_la.aclose()

    # 3. RouteHitlPause 经 finalize -> parked_hitl 统一终态出口
    c_rh, r_rh = _router(lambda _req: _sse([{"choices": [{"delta": {"content": "unused"}}]}]))
    app_rh = AgentRuntimeApp(llm=r_rh)
    app_rh.register_mode(ModeSpec(name="default", system_prompt="sys"))

    class _RoutePauseHook:
        order = 1

        async def route(self, _t: Any, _m: Any, _c: Any) -> Any:
            return RouteHitlPause(
                request=HitlRequestPayload(
                    request_id="route_h1",
                    kind="approval",
                    prompt="路由先确认",
                    options=[HitlOption(id="ok", label="继续")],
                )
            )

    app_rh.register_hook(_RoutePauseHook())
    rh_frames = [f async for f in app_rh.run_turn(TurnInput(message="hello"))]
    assert [f.payload.to_phase for f in rh_frames if f.event == "phase_changed"] == [  # type: ignore[union-attr]
        "route",
        "finalize",
        "parked_hitl",
    ]
    assert rh_frames[-1].event == "done" and rh_frames[-1].payload.finish_reason == "hitl_paused"  # type: ignore[union-attr]
    await c_rh.aclose()

    # 4. 并发只读批第 1 个触发 HITL 暂停时，第 2 个已执行完成的工具发射真实 ok 而非 blocked
    def batch_hitl_handler(_req: httpx.Request) -> httpx.Response:
        return _sse(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "bh1", "function": {"name": "b_one", "arguments": "{}"}},
                                    {"index": 1, "id": "bh2", "function": {"name": "b_two", "arguments": "{}"}},
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            ]
        )

    c_bh, r_bh = _router(batch_hitl_handler)
    app_bh = AgentRuntimeApp(llm=r_bh)
    app_bh.register_mode(ModeSpec(name="default", system_prompt="sys"))

    @local_tool(name="b_one", description="1", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def b_one(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="one done")

    @local_tool(name="b_two", description="2", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def b_two(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="two done")

    class _FirstAfterPause:
        order = 5

        async def after_tool(
            self,
            call: ToolCallRequest,
            _r: ToolResult,
            _s: Any,
            _m: Any,
            _c: Any,
        ) -> AfterToolOutcome:
            if call.name == "b_one":
                return AfterToolOutcome(
                    observation_text="one ok",
                    pause_hitl=HitlRequestPayload(
                        request_id="req_bh",
                        kind="approval",
                        prompt="pause?",
                        options=[HitlOption(id="y", label="yes")],
                    ),
                )
            return AfterToolOutcome(observation_text="two ok")

    app_bh.register_tool(b_one)
    app_bh.register_tool(b_two)
    app_bh.register_hook(_FirstAfterPause())
    bh_frames = [f async for f in app_bh.run_turn(TurnInput(message="run batch"))]
    bh_ends = [f.payload for f in bh_frames if f.event == "step_end"]
    assert len(bh_ends) == 2
    assert all(e.status == "ok" and e.ok is True for e in bh_ends)  # type: ignore[union-attr]
    await c_bh.aclose()


@pytest.mark.asyncio
async def test_parallel_batch_persist_flushes_on_cancel_and_early_exits() -> None:
    """校验并发批在 CancelledError、hitl_denied、pause_hitl、abort_loop 与短路混合下聚合落库且不丢前序结果。"""
    import asyncio as _asyncio
    from collections.abc import Sequence as _Sequence

    from tidaltolabs.agent_llm import LlmMessage

    from tidaltolabs.agent_core import (
        BeforeToolVerdict,
        ToolShortCircuitOk,
    )

    # 1. CancelledError 发生在第二工具 after_tool 时，第一工具结果必须经 shield 落库
    def _two_tools_handler(req: httpx.Request) -> httpx.Response:
        return _sse(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "cc1", "function": {"name": "c_one", "arguments": "{}"}},
                                    {"index": 1, "id": "cc2", "function": {"name": "c_two", "arguments": "{}"}},
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            ]
        )

    c_cc, r_cc = _router(_two_tools_handler)
    app_cc = AgentRuntimeApp(llm=r_cc)
    app_cc.register_mode(ModeSpec(name="default", system_prompt="sys"))

    @local_tool(name="c_one", description="1", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def c_one(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="one")

    @local_tool(name="c_two", description="2", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def c_two(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="two")

    class _CancelOnSecondAfter:
        order = 5

        async def after_tool(
            self,
            call: ToolCallRequest,
            _r: ToolResult,
            _s: Any,
            _m: Any,
            _c: Any,
        ) -> AfterToolOutcome:
            if call.name == "c_two":
                raise _asyncio.CancelledError("stop now")
            return AfterToolOutcome(observation_text="ok1")

    app_cc.register_tool(c_one)
    app_cc.register_tool(c_two)
    app_cc.register_hook(_CancelOnSecondAfter())
    persisted_cc: list[tuple[str, list[str]]] = []

    async def _persist_cc(msgs: _Sequence[LlmMessage], kind: str) -> None:
        persisted_cc.append((kind, [b.call_id for m in msgs for b in m.blocks if b.call_id]))

    with pytest.raises(_asyncio.CancelledError):
        async for _ in app_cc.run_turn(TurnInput(message="cancel test"), on_step_persisted=_persist_cc):
            pass
    tool_flushes_cc = [ids for k, ids in persisted_cc if k == "tool_results"]
    assert tool_flushes_cc == [["cc1"]]
    await c_cc.aclose()

    # 2. 短路 + pause_hitl + hitl_denied + abort_loop 早退均先聚合落库前序结果
    for mode_case in ("pause_hitl", "hitl_denied", "abort_loop"):
        call_n = 0

        def _make_handler() -> Any:
            def _h(req: httpx.Request) -> httpx.Response:
                nonlocal call_n
                call_n += 1
                if call_n == 1:
                    return _sse(
                        [
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": "sc1",
                                                    "function": {"name": "s_short", "arguments": "{}"},
                                                },
                                                {
                                                    "index": 1,
                                                    "id": "sc2",
                                                    "function": {"name": "s_trigger", "arguments": "{}"},
                                                },
                                                {
                                                    "index": 2,
                                                    "id": "sc3",
                                                    "function": {"name": "s_after", "arguments": "{}"},
                                                },
                                            ]
                                        },
                                        "finish_reason": "tool_calls",
                                    }
                                ]
                            }
                        ]
                    )
                return _sse([{"choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]}])

            return _h

        c_m, r_m = _router(_make_handler())
        app_m = AgentRuntimeApp(llm=r_m)
        app_m.register_mode(ModeSpec(name="default", system_prompt="sys"))

        @local_tool(name="s_short", description="s", parameters_schema={"type": "object"}, concurrency_safe=True)
        async def s_short(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
            return ToolResult(ok=True, text="never")

        @local_tool(name="s_trigger", description="t", parameters_schema={"type": "object"}, concurrency_safe=True)
        async def s_trigger(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
            return ToolResult(ok=True, text="triggered")

        @local_tool(name="s_after", description="a", parameters_schema={"type": "object"}, concurrency_safe=True)
        async def s_after(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
            return ToolResult(ok=True, text="after")

        class _ShortAndTrigger:
            order = 5

            def __init__(self, mc: str) -> None:
                self._mc = mc

            async def before_tool(
                self,
                call: ToolCallRequest,
                _s: Any,
                _m: Any,
                _c: Any,
            ) -> BeforeToolVerdict:
                if call.name == "s_short":
                    return ToolShortCircuitOk(observation="cached")
                return ToolProceed()

            async def after_tool(
                self,
                call: ToolCallRequest,
                _r: ToolResult,
                _s: Any,
                _m: Any,
                _c: Any,
            ) -> AfterToolOutcome:
                if call.name == "s_trigger":
                    if self._mc in ("pause_hitl", "hitl_denied"):
                        return AfterToolOutcome(
                            observation_text="need approval",
                            pause_hitl=HitlRequestPayload(
                                request_id=f"req_{self._mc}",
                                kind="approval",
                                prompt="ok?",
                                options=[HitlOption(id="y", label="yes")],
                            ),
                        )
                    return AfterToolOutcome(
                        observation_text="aborted",
                        abort_loop=True,
                        abort_reason="test_abort",
                    )
                return AfterToolOutcome(observation_text="ok")

        app_m.register_tool(s_short)
        app_m.register_tool(s_trigger)
        app_m.register_tool(s_after)
        app_m.register_hook(_ShortAndTrigger(mode_case))
        persisted_m: list[tuple[str, list[str]]] = []

        async def _persist_m(msgs: _Sequence[LlmMessage], kind: str) -> None:
            persisted_m.append((kind, [b.call_id for m in msgs for b in m.blocks if b.call_id]))  # noqa: B023

        allow_hitl = mode_case != "hitl_denied"
        turn_in = TurnInput(message="go")
        mode_m = ModeSpec(name="default", system_prompt="sys")
        ctx_m = app_m.create_context(
            user_id="u",
            username="u",
            mode="default",
            conversation_uid=f"c_{mode_case}",
            turn=turn_in,
        )
        from tidaltolabs.agent_core import TurnSpec as _TurnSpec

        async for _ in app_m.kernel.stream_spec(
            _TurnSpec(turn_input=turn_in, mode=mode_m, allow_hitl=allow_hitl),
            ctx_m,
            on_step_persisted=_persist_m,
        ):
            pass
        tool_batches = [ids for k, ids in persisted_m if k == "tool_results"]
        # 第一批必须一次性聚合包含短路 s_short(sc1) 与触发 s_trigger(sc2)
        assert tool_batches[0] == ["sc1", "sc2"], f"{mode_case}: {tool_batches}"
        await c_m.aclose()
