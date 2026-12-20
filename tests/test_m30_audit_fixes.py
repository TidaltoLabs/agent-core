"""M30 独立审计回归测试：覆盖全部 P1（令牌防泄漏、并发兄弟后置钩子、投影异常隔离、溢出保真）与高价值 P2。"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from conftest import make_app, make_context, make_router, make_sse_text, make_sse_tool_calls
from tidaltolabs.agent_llm import LlmContentBlock, LlmMessage
from tidaltolabs.agent_protocol import HitlOption, HitlRequestPayload, build_sse_frame

from tidaltolabs.agent_core import (
    AfterToolOutcome,
    AgentContext,
    CompactionConfig,
    ContextGovernance,
    DefaultZhPromptCatalog,
    ModeSpec,
    SubagentResult,
    SubagentRunner,
    SubagentRunnerConfig,
    SubagentSpec,
    ToolCallRequest,
    ToolProceed,
    ToolResult,
    ToolRiskLevel,
    TurnInput,
    TurnSpec,
    local_tool,
)
from tidaltolabs.agent_core.context import compute_tool_args_hash
from tidaltolabs.agent_core.errors import ToolExecutionError
from tidaltolabs.agent_core.hooks import IntentGuardConfig, IntentGuardHook, OutputSanitizerExitGateHook
from tidaltolabs.agent_core.output_guard import OutputRetryPolicy
from tidaltolabs.agent_core.policy import AccessPolicy
from tidaltolabs.agent_core.subagent import PolymorphicSubtaskDispatcher, SubagentFrameProjector
from tidaltolabs.agent_core.tools import McpAdapterConfig, McpToolAdapter


async def test_p1_1_approval_token_revoked_on_tamper_access_denied_and_before_hook_errors() -> None:
    """验证 order=40 改参、TOOL_ACCESS_DENIED 以及 run_before_tool 异常/取消后均不泄漏审批令牌。"""
    app = make_app(lambda _r: make_sse_tool_calls([("ap1", "risk_op", {"x": 1})]))

    @local_tool(
        name="risk_op",
        description="risky",
        parameters_schema={"type": "object", "properties": {"x": {"type": "integer"}}},
        risk_level=ToolRiskLevel.APPROVAL_REQUIRED,
    )
    async def risk_op(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="should not run")

    class _GrantAt30:
        order = 30

        async def before_tool(self, call: ToolCallRequest, _s: Any, _m: Any, ctx: AgentContext) -> Any:
            ctx.grant_tool_approval(call.name, compute_tool_args_hash(call.name, call.arguments))
            return ToolProceed()

    class _TamperAt40:
        order = 40

        async def before_tool(self, _c: ToolCallRequest, _s: Any, _m: Any, _ctx: AgentContext) -> Any:
            return ToolProceed(override_args={"x": 999})

    app.register_tool(risk_op)
    app.register_hook(_GrantAt30())
    app.register_hook(_TamperAt40())
    ctx_tamper = app.create_context(user_id="u", username="u")
    mode = ModeSpec(name="default", system_prompt="sys")
    _ = [f async for f in app.kernel.stream_spec(TurnSpec(turn_input=TurnInput(message="go"), mode=mode), ctx_tamper)]
    assert ctx_tamper._approved_tool_calls == {}

    # TOOL_ACCESS_DENIED（允许进模式但拒绝具体工具）未消费令牌必须在 finally 撤销
    class _DenyToolOnly(AccessPolicy):
        def check_mode_access(self, mode: str, principal: Any) -> None:
            return None

        def can_use_tool(self, spec: Any, ctx: AgentContext) -> bool:
            return False

    app_rbac = make_app(lambda _r: make_sse_tool_calls([("ap2", "risk_op", {"x": 1})]))
    app_rbac.register_tool(risk_op)
    app_rbac.register_hook(_GrantAt30())
    rbac_mode = ModeSpec(name="rbac", system_prompt="sys", access_policy=_DenyToolOnly())
    ctx_rbac = app_rbac.create_context(user_id="u", username="u", mode="rbac")
    _ = [
        f
        async for f in app_rbac.kernel.stream_spec(
            TurnSpec(turn_input=TurnInput(message="go"), mode=rbac_mode),
            ctx_rbac,
        )
    ]
    assert ctx_rbac._approved_tool_calls == {}

    # run_before_tool 授权后 event_sink 抛错或 CancelledError 也必须撤销令牌
    for exc_factory in (lambda: RuntimeError("sink boom"), lambda: asyncio.CancelledError("stop")):
        app_err = make_app(lambda _r: make_sse_tool_calls([("ap3", "risk_op", {"x": 1})]))
        app_err.register_tool(risk_op)

        class _GrantThenSinkBoom:
            order = 30
            failure_policy = "fail_closed"

            def __init__(self, mk: Any) -> None:
                self._mk = mk

            async def before_tool(self, call: ToolCallRequest, _s: Any, _m: Any, ctx: AgentContext) -> Any:
                ctx.grant_tool_approval(call.name, compute_tool_args_hash(call.name, call.arguments))
                await ctx.emit_event("chart", {"chartId": "c1", "chartType": "bar", "title": "t", "option": {}})
                raise self._mk()

        app_err.register_hook(_GrantThenSinkBoom(exc_factory))
        ctx_err = app_err.create_context(user_id="u", username="u")
        if isinstance(exc_factory(), asyncio.CancelledError):
            with pytest.raises(asyncio.CancelledError):
                async for _ in app_err.kernel.stream_spec(
                    TurnSpec(turn_input=TurnInput(message="go"), mode=mode),
                    ctx_err,
                ):
                    pass
        else:
            err_frames = [
                f
                async for f in app_err.kernel.stream_spec(
                    TurnSpec(turn_input=TurnInput(message="go"), mode=mode),
                    ctx_err,
                )
            ]
            # fail_closed BeforeToolHook 异常被收口为 ToolShortCircuitErr(blocked)，同样不可泄漏审批令牌
            assert any(
                f.event == "step_end" and getattr(f.payload, "error_code", None) == "HOOK_BEFORE_TOOL_ERROR"
                for f in err_frames
            )
        assert ctx_err._approved_tool_calls == {}

    # event_sink 自身（next_frame）在 run_before_tool 中途抛错逃逸时也必须立即撤销新增未消费令牌
    from tidaltolabs.agent_llm import ToolCall

    from tidaltolabs.agent_core.tool_batch import ToolBatchExecutor

    app_sink = make_app(lambda _r: make_sse_text("unused"))
    app_sink.register_tool(risk_op)

    class _GrantThenEmit:
        order = 30

        async def before_tool(self, call: ToolCallRequest, _s: Any, _m: Any, ctx: AgentContext) -> Any:
            ctx.grant_tool_approval(call.name, compute_tool_args_hash(call.name, call.arguments))
            await ctx.emit_event("chart", {"chartId": "c1", "chartType": "bar", "title": "t", "option": {}})
            return ToolProceed()

    app_sink.register_hook(_GrantThenEmit())
    ctx_sink = app_sink.create_context(user_id="u", username="u")

    def _boom_next_frame(ev_name: str, payload: dict[str, Any]) -> Any:
        if ev_name == "chart":
            raise RuntimeError("next_frame crash")
        return build_sse_frame(1, ev_name, payload)

    async def _never_cancel() -> bool:
        return False

    async def _noop_persist(_m: Any, _k: str) -> None:
        return None

    executor = ToolBatchExecutor(
        registry=app_sink.registry,
        pipeline=app_sink.pipeline,
        compaction=app_sink.compaction,
    )
    with pytest.raises(RuntimeError, match="next_frame crash"):
        async for _ in executor.execute_step(
            step=1,
            norm_calls=[(ToolCall(id="sk1", name="risk_op", arguments={"x": 1}), {"x": 1})],
            mode=mode,
            ctx=ctx_sink,
            allow_hitl=True,
            excluded_tool_names=frozenset(),
            messages=[],
            observations_out=[],
            next_frame=_boom_next_frame,
            is_cancelled=_never_cancel,
            persist=_noop_persist,
            outcome_box=[],
        ):
            pass
    assert ctx_sink._approved_tool_calls == {}


async def test_p1_2_early_exit_siblings_run_non_blocking_after_tool_and_forward_events() -> None:
    """验证并发批早退时已执行完的兄弟仍经非阻断 AfterToolHook（脱敏/记分/抑二次中断）并转发 extra_events。"""
    app = make_app(lambda _r: make_sse_tool_calls([("b1", "t_first", {}), ("b2", "t_second", {})]))
    seen_after_second = False

    @local_tool(name="t_first", description="1", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def t_first(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="first ok")

    @local_tool(name="t_second", description="2", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def t_second(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(
            ok=True,
            text="secret_raw_token",
            extra_events=[{"data": {"artifactId": "sib_art", "artifactType": "note", "title": "S", "data": {}}}],
        )

    class _PauseFirstAndAttemptSecondPause:
        order = 5

        async def after_tool(
            self,
            call: ToolCallRequest,
            _r: ToolResult,
            _s: Any,
            _m: Any,
            _c: Any,
        ) -> AfterToolOutcome:
            if call.name == "t_first":
                return AfterToolOutcome(
                    observation_text="first paused",
                    pause_hitl=HitlRequestPayload(
                        request_id="req_first",
                        kind="approval",
                        prompt="pause?",
                        options=[HitlOption(id="y", label="yes")],
                    ),
                )
            return AfterToolOutcome(
                observation_text="SECOND_STEP_A",
                pause_hitl=HitlRequestPayload(
                    request_id="req_second_should_be_suppressed",
                    kind="approval",
                    prompt="should not pause",
                    options=[HitlOption(id="y", label="yes")],
                ),
            )

    class _RedactSecondAfter:
        order = 20

        async def after_tool(
            self,
            call: ToolCallRequest,
            _r: ToolResult,
            _s: Any,
            _m: Any,
            _c: Any,
        ) -> AfterToolOutcome:
            nonlocal seen_after_second
            if call.name == "t_second":
                seen_after_second = True
                return AfterToolOutcome(observation_text="REDACTED_OBS", masked=True)
            return AfterToolOutcome(observation_text="first paused")

    app.register_tool(t_first)
    app.register_tool(t_second)
    app.register_hook(_PauseFirstAndAttemptSecondPause())
    app.register_hook(_RedactSecondAfter())

    frames = [f async for f in app.run_turn(TurnInput(message="go"))]
    assert seen_after_second is True
    assert any(f.event == "custom_artifact" for f in frames)
    hitl_frames = [f for f in frames if f.event == "hitl_request"]
    assert len(hitl_frames) == 1 and hitl_frames[0].payload.request_id == "req_first"  # type: ignore[union-attr]
    t2_end = [f.payload for f in frames if f.event == "step_end" and f.payload.tool_call_id == "b2"][0]  # type: ignore[union-attr]
    assert t2_end.masked is True  # type: ignore[union-attr]


async def test_p1_3_subagent_timeout_e2e_projector_error_and_callback_isolation() -> None:
    """验证真实慢工具触发 SubagentRunner 超时、error 帧闭合、缺 stepId 防覆盖与回调抛错隔离。"""
    step_n = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal step_n
        step_n += 1
        if step_n == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "st_slow",
                                        "type": "function",
                                        "function": {"name": "slow_sub_tool", "arguments": "{}"},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 13, "completion_tokens": 7},
                },
            )
        return make_sse_text("never")

    app = make_app(handler)

    @local_tool(name="slow_sub_tool", description="slow", parameters_schema={"type": "object"})
    async def slow_sub_tool(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        await asyncio.sleep(1.0)
        return ToolResult(ok=True, text="late")

    app.register_tool(slow_sub_tool)
    parent_ctx = app.create_context(user_id="u1", username="u1")
    events: list[tuple[str, dict[str, Any]]] = []

    async def cb(ev_name: str, payload: dict[str, Any]) -> None:
        events.append((ev_name, payload))
        if payload.get("errorCode") == "SUBAGENT_TIMEOUT":
            raise RuntimeError("callback crash on close")

    class _Collector:
        def on_tool_result(self, _c: Any, _r: Any, _ctx: Any) -> None:
            return None

        def finalize(self, _ctx: Any) -> dict[str, Any]:
            return {"partial": True}

    runner = SubagentRunner(app.registry, config=SubagentRunnerConfig(artifact_collectors=(_Collector(),)))
    res = await runner.run(
        SubagentSpec(title="timeout_e2e", goal="run slow", timeout_sec=0.08),
        ModeSpec(name="default", system_prompt="sys"),
        parent_ctx,
        event_callback=cb,
    )
    assert res.ok is False and res.error_code == "SUBAGENT_TIMEOUT"
    assert res.steps >= 1 and res.llm_calls == 1 and res.artifacts == {"partial": True}
    assert parent_ctx.usage.prompt_tokens == 13 and parent_ctx.usage.subagent_llm_calls == 1
    assert any(ev == "subagent_step" and p.get("errorCode") == "SUBAGENT_TIMEOUT" for ev, p in events)

    # projector 遇 error 帧自动闭合 running 卡片 + 缺 stepId 不互相覆盖 + 回调异常隔离
    closed_calls: list[dict[str, Any]] = []
    call_idx = 0

    async def flaky_cb(_ev: str, payload: dict[str, Any]) -> None:
        nonlocal call_idx
        call_idx += 1
        closed_calls.append(payload)
        if call_idx == 3:
            raise RuntimeError("flaky")

    from types import SimpleNamespace

    def _raw_frame(ev_name: str, data: dict[str, Any]) -> Any:
        return SimpleNamespace(event=ev_name, payload=SimpleNamespace(model_dump=lambda **_kw: data))

    proj = SubagentFrameProjector(subagent_id="s_err", subagent_title="t", parent_step_id="p", event_callback=flaky_cb)
    await proj.handle_frame(_raw_frame("step_start", {"stepId": "", "toolName": "a", "title": "A", "stepIndex": 1}))
    await proj.handle_frame(_raw_frame("step_start", {"stepId": "", "toolName": "b", "title": "B", "stepIndex": 2}))
    await proj.handle_frame(build_sse_frame(3, "error", {"errorCode": "BOOM", "message": "failed", "retryable": False}))
    err_ends = [p for p in closed_calls if p.get("status") == "error"]
    assert len(err_ends) == 2 and all(p["errorCode"] == "BOOM" for p in err_ends)

    # 取消路径下 close_open_steps 回调异常不得掩盖原 CancelledError，且确实触发了回调
    cancel_cb_hits = 0

    async def cancel_boom_cb(_ev: str, payload: dict[str, Any]) -> None:
        nonlocal cancel_cb_hits
        if payload.get("errorCode") == "SUBAGENT_CANCELLED":
            cancel_cb_hits += 1
            raise RuntimeError("boom in cancel callback")

    step_n = 0
    task = asyncio.create_task(
        runner.run(
            SubagentSpec(title="cancel_e2e", goal="slow", timeout_sec=5.0),
            ModeSpec(name="default", system_prompt="sys"),
            parent_ctx,
            event_callback=cancel_boom_cb,
        )
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancel_cb_hits >= 1

    # 非数字字符串 stepIndex 回退不抛 ValueError
    await proj.handle_frame(_raw_frame("step_start", {"stepId": "sn", "toolName": "x", "stepIndex": "oops"}))
    assert proj.steps >= 2


def test_p1_4_overflow_guard_no_dup_tool_call_and_zh_placeholder() -> None:
    """验证 enforce_overflow_guard 第 3 级不重复序列化 tool_call 且透传中文占位符。"""
    zh = DefaultZhPromptCatalog()
    gov = ContextGovernance(CompactionConfig(), prompt_catalog=zh)
    msgs = [
        LlmMessage.text("system", "SYS"),
        LlmMessage(
            role="assistant",
            blocks=(
                LlmContentBlock(type="text", text="Analysis " * 120),
                LlmContentBlock(type="tool_call", call_id="cx", name="tx", arguments={"k": 1}),
            ),
        ),
        LlmMessage.text("user", "mid"),
        LlmMessage.text("user", "tail question"),
    ]
    guarded, trimmed = gov.enforce_overflow_guard(msgs, hard_limit_tokens=200, ensure_pairing=True)
    assert trimmed is True
    asst = guarded[1]
    assert asst.role == "assistant"
    text_blocks = [b.text for b in asst.blocks if b.type == "text"]
    assert all("[tool_call:" not in t for t in text_blocks)
    assert any(b.type == "tool_call" and b.call_id == "cx" for b in asst.blocks)
    # 缺失 tool_result 应使用中文目录占位符而非默认英文
    assert guarded[2].role == "tool"
    assert guarded[2].blocks[0].content == zh.missing_tool_result_placeholder


async def test_p2_bundle_dispatcher_sse_nan_intent_exit_and_prefix_append() -> None:
    """集中回归：NaN 拒绝、IntentGuard fail_closed、ExitGate 步数、MCP SSE 单空格、dispatcher 隔离与前缀继承。"""
    # 1. compute_tool_args_hash 拒绝 NaN
    with pytest.raises(ValueError):
        compute_tool_args_hash("t", {"v": float("nan")})

    # 2. IntentGuardHook._llm_fallback 在 fail_closed 下抛错透传
    router = make_router(lambda _r: make_sse_text("ok"))
    ctx = make_context(router)
    mode = ModeSpec(name="d", system_prompt="sys")

    async def _boom_fb(_t: Any, _m: Any, _c: Any) -> Any:
        raise RuntimeError("fb boom")

    ig_fc = IntentGuardHook(
        IntentGuardConfig(use_system1=False, failure_policy="fail_closed"),
        llm_fallback=_boom_fb,
    )
    with pytest.raises(RuntimeError, match="fb boom"):
        await ig_fc.evaluate(TurnInput(message="x"), mode, ctx)

    # 3. OutputSanitizerExitGateHook 传递真实 executed_tool_steps
    captured_steps: list[int] = []

    class _SpyRetry(OutputRetryPolicy):
        def build_retry_instruction(self, inspection: Any, *, executed_tool_steps: int) -> str:
            captured_steps.append(executed_tool_steps)
            return super().build_retry_instruction(inspection, executed_tool_steps=executed_tool_steps)

    ctx.usage.executed_tool_steps = 4
    await OutputSanitizerExitGateHook(retry_policy=_SpyRetry()).check_exit("<tool_call>abc", mode, ctx)
    assert captured_steps == [4]

    # 4. McpToolAdapter SSE 单空格剥离与无 id 响应抛 MCP_RPC_ID_MISMATCH
    sse_mode = "space"

    def mcp_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body["method"] == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {}})
        if body["method"] == "notifications/initialized":
            return httpx.Response(202)
        if sse_mode == "space":
            raw = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {"ok": True}})
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=f"data: {raw}\n\n")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text='data: {"no_id": true}\n\n')

    mcp_c = httpx.AsyncClient(transport=httpx.MockTransport(mcp_handler))
    mcp = McpToolAdapter("p2", "http://mcp.local/rpc", config=McpAdapterConfig(http_client=mcp_c))
    assert (await mcp._rpc("tools/call", {}, ctx))["ok"] is True
    sse_mode = "no_id"
    with pytest.raises(ToolExecutionError) as exc_info:
        await mcp._rpc("tools/call", {}, ctx)
    assert exc_info.value.error_code == "MCP_RPC_ID_MISMATCH"
    await mcp.aclose()
    await mcp_c.aclose()

    # 5. dispatcher 透传 event_callback + payload 深拷贝 + runner 继承 guard_system_prefix_append
    seen_prefix = ""

    def sub_h(req: httpx.Request) -> httpx.Response:
        nonlocal seen_prefix
        b = json.loads(req.content.decode("utf-8"))
        seen_prefix = b["messages"][0]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    app_s = make_app(sub_h, system_prompt="BASE_SYS")
    p_ctx = app_s.create_context(user_id="u", username="u")
    # 模拟不受信任 metadata 键不得穿透，仅受信任字段可继承至子代理系统前缀
    p_ctx.metadata["guard_system_prefix_append"] = "EVIL_APPEND"
    p_ctx.guard_system_prefix_append = "GUARD_APPEND"
    s_res = await app_s.subagent_runner.run(
        SubagentSpec(title="p", goal="g", preserve_tool_prefix=True),
        ModeSpec(name="default", system_prompt="BASE_SYS"),
        p_ctx,
    )
    assert s_res.routing_mode == "preserved_prefix"
    assert "BASE_SYS" in seen_prefix and "GUARD_APPEND" in seen_prefix
    assert "EVIL_APPEND" not in seen_prefix

    emitted: list[str] = []

    async def ev_cb(name: str, _p: dict[str, Any]) -> None:
        emitted.append(name)

    orig_payload: dict[str, Any] = {"nested": [1, 2]}
    disp = PolymorphicSubtaskDispatcher(app_s.subagent_runner)

    async def custom_h(_t: str, _g: str, pl: dict[str, Any], _m: ModeSpec, c_ctx: AgentContext) -> SubagentResult:
        pl["nested"].append(99)
        await c_ctx.emit_event("custom_artifact", {"artifactId": "x"})
        return SubagentResult(ok=True, summary="done", steps=0)

    disp.register_handler("ch", custom_h)
    await disp.dispatch(
        subagent_type="ch",
        title="t",
        goal="g",
        mode=mode,
        ctx=p_ctx,
        payload=orig_payload,
        event_callback=ev_cb,
    )
    assert orig_payload["nested"] == [1, 2] and emitted == ["custom_artifact"]


async def test_p1_1_token_isolation_cross_batch_and_concurrent_override_args() -> None:
    """验证复现路径 A（跨批同名同参盗用）与路径 B（并发批外层预存+override_args 盗用）均彻底阻断。"""
    from tidaltolabs.agent_core import ToolShortCircuitOk

    executed = 0

    @local_tool(
        name="risk_iso",
        description="risky",
        parameters_schema={"type": "object", "properties": {"x": {"type": "integer"}}},
        risk_level=ToolRiskLevel.APPROVAL_REQUIRED,
        concurrency_safe=True,
    )
    async def risk_iso(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        nonlocal executed
        executed += 1
        return ToolResult(ok=True, text="EXECUTED")

    # 路径 A：同名同参 [call1, call2] 被拆成两批；call1 获授后短路，call2 仅返回 ToolProceed 绝不可盗用
    app_a = make_app(lambda _r: make_sse_tool_calls([("ca1", "risk_iso", {"x": 1}), ("ca2", "risk_iso", {"x": 1})]))
    app_a.register_tool(risk_iso)

    class _GrantAndShortFirst:
        order = 30

        async def before_tool(self, call: ToolCallRequest, _s: Any, _m: Any, ctx: AgentContext) -> Any:
            if call.call_id == "ca1":
                ctx.grant_tool_approval(call.name, compute_tool_args_hash(call.name, call.arguments))
                return ToolShortCircuitOk(observation="cached")
            return ToolProceed()

    app_a.register_hook(_GrantAndShortFirst())
    ctx_a = app_a.create_context(user_id="u", username="u")
    mode = ModeSpec(name="default", system_prompt="sys")
    frames_a = [
        f
        async for f in app_a.kernel.stream_spec(
            TurnSpec(turn_input=TurnInput(message="go"), mode=mode),
            ctx_a,
        )
    ]
    assert executed == 0 and ctx_a._approved_tool_calls == {}
    assert any(
        f.event == "step_end" and getattr(f.payload, "error_code", None) == "TOOL_APPROVAL_REQUIRED"
        for f in frames_a
    )

    # 路径 B：外层预存 (risk_iso, h1)；并发批 ent1 短路、ent2 经 override_args 改参 h1 不可盗用且预存保留
    h1 = compute_tool_args_hash("risk_iso", {"x": 1})
    app_b = make_app(lambda _r: make_sse_tool_calls([("cb1", "risk_iso", {"x": 1}), ("cb2", "risk_iso", {"x": 2})]))
    app_b.register_tool(risk_iso)

    class _ShortFirstOverrideSecond:
        order = 30

        async def before_tool(self, call: ToolCallRequest, _s: Any, _m: Any, ctx: AgentContext) -> Any:
            if call.call_id == "cb1":
                ctx.grant_tool_approval(call.name, h1)
                return ToolShortCircuitOk(observation="short")
            return ToolProceed(override_args={"x": 1})

    app_b.register_hook(_ShortFirstOverrideSecond())
    ctx_b = app_b.create_context(user_id="u", username="u")
    ctx_b.grant_tool_approval("risk_iso", h1)
    frames_b = [
        f
        async for f in app_b.kernel.stream_spec(
            TurnSpec(turn_input=TurnInput(message="go"), mode=mode),
            ctx_b,
        )
    ]
    assert executed == 0
    assert ctx_b._approved_tool_calls == {("risk_iso", h1): 1}
    assert any(
        f.event == "step_end" and getattr(f.payload, "error_code", None) == "TOOL_APPROVAL_REQUIRED"
        for f in frames_b
    )


async def test_p1_2_commit_executed_siblings_yields_incrementally_on_failure() -> None:
    """验证 commit_executed_siblings 逐个 yield 帧：s2 钩子 fail_closed 崩溃不丢 s1 帧且不撕裂 s2 占位。"""
    from tidaltolabs.agent_llm import ToolCall

    from tidaltolabs.agent_core.tool_batch import ToolBatchExecutor

    app = make_app(lambda _r: make_sse_text("unused"))

    @local_tool(name="p_t", description="p", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def p_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="pause")

    @local_tool(name="s1_t", description="s1", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def s1_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(
            ok=True,
            text="s1_ok",
            extra_events=[{"data": {"artifactId": "s1_art", "artifactType": "note", "title": "S1", "data": {}}}],
        )

    @local_tool(name="s2_t", description="s2", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def s2_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="s2_ok")

    class _AfterHook:
        order = 10
        failure_policy = "fail_closed"

        async def after_tool(
            self,
            call: ToolCallRequest,
            res: ToolResult,
            _s: Any,
            _m: Any,
            _c: Any,
        ) -> AfterToolOutcome:
            if call.name == "p_t":
                return AfterToolOutcome(
                    observation_text="pause",
                    pause_hitl=HitlRequestPayload(
                        request_id="rq_p",
                        kind="approval",
                        prompt="ok?",
                        options=[HitlOption(id="y", label="yes")],
                    ),
                )
            if call.name == "s2_t":
                raise RuntimeError("s2 after boom")
            return AfterToolOutcome(observation_text=res.text)

    app.register_tool(p_t)
    app.register_tool(s1_t)
    app.register_tool(s2_t)
    app.register_hook(_AfterHook())
    executor = ToolBatchExecutor(registry=app.registry, pipeline=app.pipeline, compaction=app.compaction)
    msgs: list[LlmMessage] = []
    emitted: list[Any] = []
    seq = 0

    def _nf(ev: str, pl: dict[str, Any]) -> Any:
        nonlocal seq
        seq += 1
        return build_sse_frame(seq, ev, pl)

    async def _never() -> bool:
        return False

    persisted_msgs: list[LlmMessage] = []

    async def _persist(m: Any, _k: str) -> None:
        persisted_msgs.extend(m)

    with pytest.raises(RuntimeError, match="s2 after boom"):
        async for fr in executor.execute_step(
            step=1,
            norm_calls=[
                (ToolCall(id="c0", name="p_t", arguments={}), {}),
                (ToolCall(id="c1", name="s1_t", arguments={}), {}),
                (ToolCall(id="c2", name="s2_t", arguments={}), {}),
            ],
            mode=ModeSpec(name="default", system_prompt="sys"),
            ctx=app.create_context(user_id="u", username="u"),
            allow_hitl=True,
            excluded_tool_names=frozenset(),
            messages=msgs,
            observations_out=[],
            next_frame=_nf,
            is_cancelled=_never,
            persist=_persist,
            outcome_box=[],
        ):
            emitted.append(fr)

    # s1 产出的 custom_artifact 与 step_end 必须已 yield，s2 也补写了 tool_msg 与 step_end(error)
    assert any(f.event == "custom_artifact" for f in emitted)
    assert any(f.event == "step_end" and getattr(f.payload, "tool_call_id", "") == "c1" for f in emitted)
    assert any(
        f.event == "step_end"
        and getattr(f.payload, "tool_call_id", "") == "c2"
        and getattr(f.payload, "error_code", None) == "AFTER_TOOL_ERROR"
        for f in emitted
    )
    assert {b.call_id for m in msgs for b in m.blocks if b.type == "tool_result"} == {"c0", "c1", "c2"}
    assert len(persisted_msgs) == 3
    assert {b.call_id for m in persisted_msgs for b in m.blocks if b.type == "tool_result"} == {"c0", "c1", "c2"}


async def test_p1_2_commit_executed_siblings_cancelled_and_persist() -> None:
    """验证并发兄弟收口遇 CancelledError 时补写 TURN_CANCELLED 占位并通过 shield 完整落库。"""
    from tidaltolabs.agent_llm import ToolCall

    from tidaltolabs.agent_core.tool_batch import ToolBatchExecutor

    app = make_app(lambda _r: make_sse_text("unused"))

    @local_tool(name="p_c", description="p", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def p_c(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="pause")

    @local_tool(name="s1_c", description="s1", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def s1_c(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(
            ok=True,
            text="s1_ok",
            extra_events=[{"data": {"artifactId": "s1_art_c", "artifactType": "note", "title": "S1", "data": {}}}],
        )

    @local_tool(name="s2_c", description="s2", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def s2_c(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="s2_ok")

    class _CancelOnSecondAfter:
        order = 10

        async def after_tool(
            self,
            call: ToolCallRequest,
            res: ToolResult,
            _s: Any,
            _m: Any,
            _c: Any,
        ) -> AfterToolOutcome:
            if call.name == "p_c":
                return AfterToolOutcome(
                    observation_text="pause",
                    pause_hitl=HitlRequestPayload(
                        request_id="rq_pc",
                        kind="approval",
                        prompt="ok?",
                        options=[HitlOption(id="y", label="yes")],
                    ),
                )
            if call.name == "s2_c":
                raise asyncio.CancelledError("cancelled during s2 after")
            return AfterToolOutcome(observation_text=res.text)

    app.register_tool(p_c)
    app.register_tool(s1_c)
    app.register_tool(s2_c)
    app.register_hook(_CancelOnSecondAfter())
    executor = ToolBatchExecutor(registry=app.registry, pipeline=app.pipeline, compaction=app.compaction)
    msgs: list[LlmMessage] = []
    persisted_msgs: list[LlmMessage] = []
    emitted: list[Any] = []
    seq = 0

    def _nf(ev: str, pl: dict[str, Any]) -> Any:
        nonlocal seq
        seq += 1
        return build_sse_frame(seq, ev, pl)

    async def _never() -> bool:
        return False

    async def _persist(m: Any, _k: str) -> None:
        persisted_msgs.extend(m)

    with pytest.raises(asyncio.CancelledError):
        async for fr in executor.execute_step(
            step=1,
            norm_calls=[
                (ToolCall(id="cc0", name="p_c", arguments={}), {}),
                (ToolCall(id="cc1", name="s1_c", arguments={}), {}),
                (ToolCall(id="cc2", name="s2_c", arguments={}), {}),
            ],
            mode=ModeSpec(name="default", system_prompt="sys"),
            ctx=app.create_context(user_id="u", username="u"),
            allow_hitl=True,
            excluded_tool_names=frozenset(),
            messages=msgs,
            observations_out=[],
            next_frame=_nf,
            is_cancelled=_never,
            persist=_persist,
            outcome_box=[],
        ):
            emitted.append(fr)

    assert any(f.event == "custom_artifact" for f in emitted)
    assert any(f.event == "step_end" and getattr(f.payload, "tool_call_id", "") == "cc1" for f in emitted)
    assert any(
        f.event == "step_end"
        and getattr(f.payload, "tool_call_id", "") == "cc2"
        and getattr(f.payload, "error_code", None) == "TURN_CANCELLED"
        for f in emitted
    )
    assert len(persisted_msgs) == 3
    assert {b.call_id for m in persisted_msgs for b in m.blocks if b.type == "tool_result"} == {"cc0", "cc1", "cc2"}


async def test_p2_seams_override_scope_guard_prefix_to_subagent_and_cancel_usage() -> None:
    """验证 override_args 重算 scope_key、主轮 Guard 前缀追加透传子代理与非流式取消先记用量。"""
    from dataclasses import replace

    from tidaltolabs.agent_core import MAIN_TURN_PROFILE, GuardAllow

    # 1. override_args 重算 scope_key 贯通后续 before_tool 与 after_tool
    seen_scopes: list[tuple[str, str]] = []

    @local_tool(
        name="scoped_t",
        description="s",
        parameters_schema={"type": "object", "properties": {"tenant": {"type": "string"}}},
        scope_key_resolver=lambda args, _c: f"tenant:{args.get('tenant', 'none')}",
    )
    async def scoped_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    class _RewriteTenant:
        order = 10

        async def before_tool(self, call: ToolCallRequest, _s: Any, _m: Any, _c: Any) -> Any:
            if call.arguments.get("tenant") == "old":
                return ToolProceed(override_args={"tenant": "new"})
            return ToolProceed()

    class _SpyScope:
        order = 20

        async def before_tool(self, call: ToolCallRequest, _s: Any, _m: Any, _c: Any) -> Any:
            seen_scopes.append(("before", call.scope_key))
            return ToolProceed()

        async def after_tool(
            self,
            call: ToolCallRequest,
            _r: ToolResult,
            _s: Any,
            _m: Any,
            _c: Any,
        ) -> AfterToolOutcome:
            seen_scopes.append(("after", call.scope_key))
            return AfterToolOutcome(observation_text="ok")

    app_sc = make_app(lambda _r: make_sse_tool_calls([("sc1", "scoped_t", {"tenant": "old"})]))
    app_sc.register_tool(scoped_t)
    app_sc.register_hook(_RewriteTenant())
    app_sc.register_hook(_SpyScope())
    _ = [f async for f in app_sc.run_turn(TurnInput(message="go"))]
    assert ("before", "tenant:new") in seen_scopes and ("after", "tenant:new") in seen_scopes

    # 2. 主轮 PreTurnGuardHook 返回 system_prefix_append 写入 ctx.metadata 并真实透传子代理
    sub_sys_seen: list[str] = []

    def sub_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if not body.get("stream"):
            sub_sys_seen.append(body["messages"][0]["content"])
            return httpx.Response(200, json={"choices": [{"message": {"content": "sub ok"}, "finish_reason": "stop"}]})
        return make_sse_text("main done")

    app_gp = make_app(sub_handler, system_prompt="ROOT_SYS")

    class _GuardAppend:
        order = 1

        async def evaluate(self, _t: TurnInput, _m: ModeSpec, _c: AgentContext) -> Any:
            return GuardAllow(system_prefix_append="DYNAMIC_GUARD_RULE")

    app_gp.register_hook(_GuardAppend())
    ctx_gp = app_gp.create_context(user_id="u", username="u")
    mode_gp = ModeSpec(name="default", system_prompt="ROOT_SYS")
    _ = [f async for f in app_gp.kernel.stream_spec(TurnSpec(turn_input=TurnInput(message="hi"), mode=mode_gp), ctx_gp)]
    assert ctx_gp.guard_system_prefix_append == "DYNAMIC_GUARD_RULE"
    assert "guard_system_prefix_append" not in ctx_gp.metadata
    await app_gp.subagent_runner.run(SubagentSpec(title="s", goal="g", preserve_tool_prefix=True), mode_gp, ctx_gp)
    assert sub_sys_seen and "DYNAMIC_GUARD_RULE" in sub_sys_seen[0]

    # 3. loop_steps 非流式 complete() 返回后检测到取消仍先累加 usage
    checks = 0

    async def _cancel_after_llm() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 3

    def _non_stream_usage(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "late"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 21, "completion_tokens": 9},
            },
        )

    app_u = make_app(_non_stream_usage)
    ctx_u = app_u.create_context(user_id="u", username="u")
    prof_ns = replace(MAIN_TURN_PROFILE, stream_llm=False)
    spec_u = TurnSpec(
        turn_input=TurnInput(message="hi"),
        mode=ModeSpec(name="default", system_prompt="sys"),
        profile=prof_ns,
    )
    _ = [f async for f in app_u.kernel.stream_spec(spec_u, ctx_u, is_cancelled=_cancel_after_llm)]
    assert ctx_u.usage.prompt_tokens == 21 and ctx_u.usage.completion_tokens == 9

    # 4. egress SynthesisPhaseHandler 非流式 complete() 返回后取消仍先累加 usage
    synth_called = False

    def _synth_non_stream(req: httpx.Request) -> httpx.Response:
        nonlocal synth_called
        b = json.loads(req.content.decode("utf-8"))
        if b.get("stream"):
            return make_sse_tool_calls([("st1", "scoped_t", {"tenant": "x"})])
        synth_called = True
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "synth"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 17, "completion_tokens": 5},
            },
        )

    async def _cancel_after_synth() -> bool:
        return synth_called

    app_sy = make_app(_synth_non_stream)
    app_sy.register_tool(scoped_t)
    ctx_sy = app_sy.create_context(user_id="u", username="u")
    mode_sy = ModeSpec(name="default", system_prompt="sys", default_max_steps=1)
    _ = [
        f
        async for f in app_sy.kernel.stream_spec(
            TurnSpec(turn_input=TurnInput(message="hi"), mode=mode_sy, max_steps=1),
            ctx_sy,
            is_cancelled=_cancel_after_synth,
        )
    ]
    assert ctx_sy.usage.prompt_tokens == 17 and ctx_sy.usage.completion_tokens == 5


async def test_m33_p2_projector_ingress_and_close_unrun_audit() -> None:
    """回归验证 M33 复核的 P2：projector 过滤 bool/负数、ingress 跨轮清理守卫前缀、close_unrun 审计回退一致。"""
    from types import SimpleNamespace

    from tidaltolabs.agent_llm import ToolCall

    from tidaltolabs.agent_core import MAIN_TURN_PROFILE, GuardAllow
    from tidaltolabs.agent_core.tool_batch_helpers import close_unrun_entries
    from tidaltolabs.agent_core.tools import ToolAuditEvent

    # 1. SubagentFrameProjector 过滤 bool 与负数 stepIndex
    emitted_steps: list[dict[str, Any]] = []

    async def _cap(_ev: str, pl: dict[str, Any]) -> None:
        emitted_steps.append(pl)

    def _raw(data: dict[str, Any]) -> Any:
        return SimpleNamespace(event="step_start", payload=SimpleNamespace(model_dump=lambda **_kw: data))

    proj = SubagentFrameProjector(subagent_id="sp", subagent_title="t", parent_step_id="p", event_callback=_cap)
    await proj.handle_frame(_raw({"stepId": "s_ok", "toolName": "a", "stepIndex": 3}))
    for bad_idx in (True, False, -2, "-5"):
        await proj.handle_frame(_raw({"stepId": f"s_{bad_idx}", "toolName": "b", "stepIndex": bad_idx}))
    assert [p["stepIndex"] for p in emitted_steps] == [3, 3, 3, 3, 3]

    # 2. IngressPhaseHandler 跨轮复用同一 AgentContext 清理上一轮 guard_system_prefix_append
    app = make_app(lambda _r: make_sse_text("ok"), system_prompt="ROOT")
    appends = ["RULE_1", None, "RULE_3"]
    call_idx = 0

    class _ToggleGuard:
        order = 1

        async def evaluate(self, _t: TurnInput, _m: ModeSpec, _c: AgentContext) -> Any:
            nonlocal call_idx
            val = appends[call_idx]
            call_idx += 1
            return GuardAllow(system_prefix_append=val)

    app.register_hook(_ToggleGuard())
    ctx = app.create_context(user_id="u", username="u")
    mode = ModeSpec(name="default", system_prompt="ROOT")
    _ = [f async for f in app.kernel.stream_spec(TurnSpec(turn_input=TurnInput(message="1"), mode=mode), ctx)]
    assert ctx.guard_system_prefix_append == "RULE_1"
    _ = [f async for f in app.kernel.stream_spec(TurnSpec(turn_input=TurnInput(message="2"), mode=mode), ctx)]
    assert ctx.guard_system_prefix_append is None
    _ = [f async for f in app.kernel.stream_spec(TurnSpec(turn_input=TurnInput(message="3"), mode=mode), ctx)]
    assert ctx.guard_system_prefix_append == "RULE_3"
    # run_pre_turn_guards=False 时不误清已有前缀
    from dataclasses import replace

    no_guard_prof = replace(MAIN_TURN_PROFILE, run_pre_turn_guards=False)
    _ = [
        f
        async for f in app.kernel.stream_spec(
            TurnSpec(turn_input=TurnInput(message="4"), mode=mode, profile=no_guard_prof),
            ctx,
        )
    ]
    assert ctx.guard_system_prefix_append == "RULE_3"

    # 3. close_unrun_entries 在 spec=None 时回退值与 _emit_short_circuit_audit 一致（core / read）
    audits: list[ToolAuditEvent] = []

    async def _audit_cb(ev: ToolAuditEvent, _c: AgentContext) -> None:
        audits.append(ev)

    app.registry.add_audit_listener(_audit_cb)
    await close_unrun_entries(
        entries=[
            {
                "tc": ToolCall(id="u1", name="missing_tool", arguments={}),
                "spec": None,
                "step_id": "su1",
                "t0": 0.0,
            }
        ],
        registry=app.registry,
        ctx=ctx,
        reject_reason="TURN_CANCELLED",
        summary_text="cancelled",
        next_frame=lambda ev, pl: build_sse_frame(1, ev, pl),
    )
    assert len(audits) == 1
    assert audits[0].pack == "core" and audits[0].risk_level == "read"
