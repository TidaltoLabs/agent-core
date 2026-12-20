"""v0.8.0 引擎全生命周期扩展抽象、Subagent 对齐与两处缺陷修复单元测试。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any

import httpx
import pytest
from tidaltolabs.agent_llm import (
    ChatOptions,
    LlmKitConfig,
    LlmMessage,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RouterOptions,
    SlotBinding,
)
from tidaltolabs.agent_protocol import (
    DonePayload,
    ErrorPayload,
    HitlOption,
    HitlRequestPayload,
    StepStartPayload,
)

from tidaltolabs.agent_core import (
    AfterToolOutcome,
    AgentContext,
    AgentRuntimeApp,
    CompactionConfig,
    ContextGovernance,
    DecisionPipeline,
    GuardAllow,
    GuardRefuse,
    LoopConfig,
    ModeSpec,
    ReconcileLoopKernel,
    RouteContinue,
    RouteDirectAnswer,
    SubagentRunner,
    SubagentRunnerConfig,
    SubagentSpec,
    ToolCallRequest,
    ToolPauseHitl,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    TurnErrorHook,
    TurnErrorOutcome,
    TurnFinalizeHook,
    TurnFinalizeOutcome,
    TurnInput,
    TurnSummary,
    local_tool,
)
from tidaltolabs.agent_core.hooks import GuardVerdict, RouteVerdict
from tidaltolabs.agent_core.policy import AllowAllAccessPolicy, StandardRiskPolicy
from tidaltolabs.agent_core.state import StepLlmDirective, StepOptionsContext
from tidaltolabs.agent_core.tool_batch import StepPresentation
from tidaltolabs.agent_core.validation import SchemaRepairConfig, SchemaValidateAndRepairHook


def _make_router(handler: Any) -> tuple[LlmRouter, httpx.AsyncClient]:
    cfg = LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="https://api.local/v1")},
        models={
            "p/main": ModelSpec(id="p/main", provider="p", model_name="m-main", kind="chat", api="openai-completions"),
            "p/alt": ModelSpec(id="p/alt", provider="p", model_name="m-alt", kind="chat", api="openai-completions"),
        },
        slots={
            "chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/main"),
            "chat.alt": SlotBinding(slot="chat.alt", kind="chat", primary="p/alt"),
        },
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return LlmRouter(cfg, options=RouterOptions(http_client=client)), client


def _sse_text(content: str, *, usage: dict[str, int] | None = None) -> httpx.Response:
    u = usage or {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
    sse = (
        f"data: {json.dumps({'choices': [{'delta': {'content': content}}]}, ensure_ascii=False)}\n\n"
        f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}], 'usage': u})}\n\n"
        "data: [DONE]\n\n"
    )
    return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})


def _sse_tool_call(call_id: str, name: str, raw_args: str) -> httpx.Response:
    delta_calls = [{"index": 0, "id": call_id, "function": {"name": name, "arguments": raw_args}}]
    usage = {"prompt_tokens": 15, "completion_tokens": 5}
    sse = (
        f"data: {json.dumps({'choices': [{'delta': {'tool_calls': delta_calls}}]}, ensure_ascii=False)}\n\n"
        f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}], 'usage': usage})}\n\n"
        "data: [DONE]\n\n"
    )
    return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})


def _json_chat_response(
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
) -> httpx.Response:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    body = {
        "choices": [{"message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
    }
    return httpx.Response(200, json=body)


async def test_turn_finalize_hook_across_normal_and_early_exits() -> None:
    """验证 TurnFinalizeHook 覆盖正常出口与 GuardRefuse/RouteDirectAnswer/ToolPauseHitl 早退。"""
    router, client = _make_router(lambda _req: _sse_text("原始回复"))
    app = AgentRuntimeApp(
        llm=router,
        loop_config=LoopConfig(
            run_started_extra_builder=lambda _t, _m, _c: {"traceId": "tr_123", "runId": "ignored_override"}
        ),
    )
    app.register_mode(
        ModeSpec(
            name="m",
            system_prompt="sys",
            access_policy=AllowAllAccessPolicy(),
            risk_policy=StandardRiskPolicy(),
        )
    )

    finalize_calls: list[tuple[str, str, int]] = []

    class _FinHook(TurnFinalizeHook):
        order = 10
        failure_policy = "fail_open"

        async def finalize_turn(
            self,
            summary: TurnSummary,
            turn: TurnInput,
            mode: ModeSpec,
            ctx: AgentContext,
        ) -> TurnFinalizeOutcome | None:
            finalize_calls.append((summary.finish_reason, summary.final_text, summary.total_steps))
            await ctx.emit_custom_artifact(artifact_id="fin_art", artifact_type="summary", data={"ok": True})
            override = "终态改写回复" if summary.finish_reason == "stop" and turn.message == "override" else None
            return TurnFinalizeOutcome(
                extra_events=[{"event": "evidence_meta", "data": {"citations": [{"label": "空间A"}]}}],
                final_text_override=override,
                telemetry_patch={"finalized": True},
                extra_done_fields={"auditId": 99},
            )

    app.register_hook(_FinHook())

    persisted: list[tuple[str, str]] = []

    async def _persist(msgs: Sequence[LlmMessage], kind: str) -> None:
        persisted.append((kind, msgs[-1].plain_text()))

    frames = [
        f
        async for f in app.run_turn(
            TurnInput(message="override", mode="m"),
            on_step_persisted=_persist,
        )
    ]
    events = [f.event for f in frames]
    assert frames[0].payload.run_id != "ignored_override"  # type: ignore[union-attr]
    assert frames[0].payload.model_dump().get("traceId") == "tr_123"
    assert "content_reset" in events
    assert "custom_artifact" in events
    assert "evidence_meta" in events
    assert isinstance(frames[-1].payload, DonePayload)
    assert frames[-1].payload.telemetry is not None
    assert frames[-1].payload.telemetry["finalized"] is True
    assert frames[-1].payload.telemetry["phase"] == "done"
    assert frames[-1].payload.audit_id == 99
    assert persisted == [("final_answer", "终态改写回复")]

    class _GuardAndRoute:
        order = 5

        async def evaluate(self, turn: TurnInput, mode: ModeSpec, ctx: AgentContext) -> GuardVerdict:
            await ctx.emit_event(
                "step_start",
                {"stepId": "g_1", "toolName": "guard", "title": "安全检查", "hidden": True},
            )
            if turn.message == "refuse":
                return GuardRefuse(error_code="BLOCKED", message="已拒绝")
            return GuardAllow(enriched_signals={"guard": "ok"})

        async def route(self, turn: TurnInput, mode: ModeSpec, ctx: AgentContext) -> RouteVerdict:
            if turn.message == "direct":
                return RouteDirectAnswer(content="直答结果")
            return RouteContinue()

    app.register_hook(_GuardAndRoute())

    refuse_frames = [f async for f in app.run_turn(TurnInput(message="refuse", mode="m"))]
    assert any(f.event == "step_start" for f in refuse_frames)
    assert refuse_frames[-1].payload.finish_reason == "refused"  # type: ignore[union-attr]

    direct_frames = [f async for f in app.run_turn(TurnInput(message="direct", mode="m"))]
    assert direct_frames[-1].payload.finish_reason == "stop"  # type: ignore[union-attr]

    @local_tool(name="need_hitl", description="审批", parameters_schema={"type": "object"})
    async def _hitl_tool(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    app.register_tool(_hitl_tool)

    class _PauseBefore:
        order = 10

        async def before_tool(self, call: ToolCallRequest, _s: Any, _m: Any, _c: Any) -> ToolPauseHitl:
            return ToolPauseHitl(
                request=HitlRequestPayload(
                    request_id="h1",
                    kind="approval",
                    prompt="请确认",
                    options=[HitlOption(id="yes", label="同意")],
                )
            )

    app.register_hook(_PauseBefore())
    hitl_router, hitl_client = _make_router(lambda _req: _sse_tool_call("c1", "need_hitl", "{}"))
    app.llm = hitl_router
    hitl_frames = [f async for f in app.run_turn(TurnInput(message="hitl", mode="m"))]
    assert hitl_frames[-1].payload.finish_reason == "hitl_paused"  # type: ignore[union-attr]
    assert [x[0] for x in finalize_calls] == ["stop", "refused", "stop", "hitl_paused"]

    await client.aclose()
    await hitl_client.aclose()


async def test_turn_error_hook_and_cancelled_error_passthrough() -> None:
    """验证 TurnErrorHook 将普通异常映射为标准 error 帧，同时绝不拦截 asyncio.CancelledError。"""

    def _boom_handler(_req: httpx.Request) -> httpx.Response:
        raise RuntimeError("boom_backend")

    router, client = _make_router(_boom_handler)
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="m", system_prompt="sys"))

    class _ErrAudit(TurnErrorHook):
        order = 1
        failure_policy = "fail_open"

        def __init__(self) -> None:
            self.seen: list[str] = []

        async def on_turn_error(self, exc: Exception, turn: TurnInput, mode: ModeSpec, ctx: AgentContext) -> None:
            self.seen.append(str(exc))
            return None

    class _ErrMapper(TurnErrorHook):
        order = 2
        failure_policy = "fail_open"

        async def on_turn_error(
            self,
            exc: Exception,
            turn: TurnInput,
            mode: ModeSpec,
            ctx: AgentContext,
        ) -> TurnErrorOutcome:
            return TurnErrorOutcome(
                error_code="ORCH_FAIL",
                message=f"执行异常: {exc}",
                retryable=True,
                extra_events=[{"event": "content_reset", "data": {"reason": "error_cleanup"}}],
            )

    audit_hook = _ErrAudit()
    app.register_hook(audit_hook)
    app.register_hook(_ErrMapper())

    frames = [f async for f in app.run_turn(TurnInput(message="hi", mode="m"))]
    assert len(audit_hook.seen) == 1
    assert frames[-1].event == "error"
    assert isinstance(frames[-1].payload, ErrorPayload)
    assert frames[-1].payload.error_code == "ORCH_FAIL"
    assert frames[-1].payload.retryable is True

    class _CancelGuard:
        order = 1

        async def evaluate(self, _t: Any, _m: Any, _c: Any) -> GuardVerdict:
            raise asyncio.CancelledError()

    app.register_hook(_CancelGuard())
    with pytest.raises(asyncio.CancelledError):
        _ = [f async for f in app.run_turn(TurnInput(message="cancel", mode="m"))]

    await client.aclose()


async def test_step_resolvers_micro_compact_callback_stream_synthesis_and_bugfixes() -> None:
    """验证 StepOptionsResolver/StepPresentationResolver/on_micro_compacted/stream_synthesis 及两处引擎修复。"""
    seen_models: list[str] = []
    seen_temps: list[float] = []
    call_idx = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        body = json.loads(req.content.decode("utf-8"))
        seen_models.append(body["model"])
        seen_temps.append(float(body.get("temperature", -1)))
        if call_idx == 1:
            return _sse_tool_call("tc_bad", "lookup", "{broken_json")
        if call_idx == 2:
            return _sse_tool_call("tc_ok", "lookup", '{"topic": "体检"}')
        if call_idx == 3:
            return _sse_tool_call("tc_3", "lookup", '{"topic": "门禁"}')
        if call_idx == 4:
            return _sse_tool_call("tc_4", "lookup", '{"topic": "收口"}')
        return _sse_text("这是流式收口总结内容")

    router, client = _make_router(_handler)
    comp_cfg = CompactionConfig(micro_compact_trigger_tokens=1, keep_recent_tool_rounds=1)
    compaction = ContextGovernance(comp_cfg)

    micro_events: list[int] = []

    def _opt_resolver(sctx: StepOptionsContext, _mode: ModeSpec, _ctx: AgentContext) -> StepLlmDirective:
        if sctx.is_synthesis:
            return StepLlmDirective(options=ChatOptions(enable_thinking=False, temperature=0.1), slot="chat.alt")
        return StepLlmDirective(options=ChatOptions(enable_thinking=sctx.step == 1, temperature=0.77))

    def _pres_resolver(
        call: ToolCallRequest,
        spec: ToolSpec | None,
        _m: ModeSpec,
        _c: AgentContext,
    ) -> StepPresentation:
        return StepPresentation(
            title=f"动态:{call.arguments.get('topic', '未知')}",
            phase="query",
            category=spec.pack if spec else "core",
            args_summary={"topic": call.arguments.get("topic", "raw")},
            hidden=False,
            is_meta=False,
        )

    def _on_compacted(cnt: int, step: int, _ctx: AgentContext) -> list[LlmMessage]:
        micro_events.append((cnt, step)[0])
        return [LlmMessage.text("user", "[钉住记忆] 保留关键实体")]

    cfg = LoopConfig(
        step_options_resolver=_opt_resolver,
        step_presentation_resolver=_pres_resolver,
        budget_nudge_builder=lambda rem, _s, _m, _c: f"自定义剩余 {rem} 步提示",
        on_micro_compacted=_on_compacted,
        stream_synthesis=True,
    )
    app = AgentRuntimeApp(llm=router, compaction_config=comp_cfg, loop_config=cfg)
    app.kernel = ReconcileLoopKernel(registry=app.registry, pipeline=app.pipeline, compaction=compaction, config=cfg)
    app.register_mode(ModeSpec(name="m", system_prompt="sys", default_max_steps=4))

    @local_tool(
        name="lookup",
        description="查询主题",
        parameters_schema={"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]},
    )
    async def _lookup(args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text=f"主题={args['topic']} " + ("明细记录" * 500))

    app.register_tool(_lookup)

    class _GuidanceAfter:
        order = 20

        async def after_tool(
            self,
            _c: ToolCallRequest,
            res: ToolResult,
            _s: Any,
            _m: Any,
            _ctx: Any,
        ) -> AfterToolOutcome:
            return AfterToolOutcome(observation_text=res.text, guidance_note="[引导] 下一步可直接收口")

    app.register_hook(SchemaValidateAndRepairHook(SchemaRepairConfig(order=5, enable_repair=False)))
    app.register_hook(_GuidanceAfter())

    persisted_msgs: list[tuple[str, list[str]]] = []

    async def _persist(msgs: Sequence[LlmMessage], kind: str) -> None:
        texts = [
            " ".join(b.content or b.text for b in m.blocks)
            for m in msgs
        ]
        persisted_msgs.append((kind, texts))

    frames = [f async for f in app.run_turn(TurnInput(message="查一下", mode="m"), on_step_persisted=_persist)]

    step_ends = [f.payload for f in frames if f.event == "step_end"]
    assert step_ends[0].error_code == "MALFORMED_ARGUMENTS"  # type: ignore[union-attr]

    step_starts = [f.payload for f in frames if f.event == "step_start"]
    assert isinstance(step_starts[1], StepStartPayload)
    assert step_starts[1].title == "动态:体检"
    assert step_starts[1].phase == "query"
    assert step_starts[1].args_summary == {"topic": "体检"}

    tool_res_texts = [texts[0] for kind, texts in persisted_msgs if kind == "tool_results"]
    assert any("[引导] 下一步可直接收口" in txt for txt in tool_res_texts)

    assert len(micro_events) >= 1 and all(c > 0 for c in micro_events)

    assert seen_models == ["m-main", "m-main", "m-main", "m-main", "m-alt"]
    assert seen_temps == [0.77, 0.77, 0.77, 0.77, 0.1]
    assert frames[-1].payload.finish_reason == "max_steps"  # type: ignore[union-attr]
    assert any(
        f.event == "content_delta" and f.payload.delta == "这是流式收口总结内容"  # type: ignore[union-attr]
        for f in frames
    )

    await client.aclose()


async def test_subagent_runner_v08_resolvers_and_events() -> None:
    """验证 SubagentRunner 接入 StepOptionsResolver、StepPresentationResolver 与 subagent_step 扩展字段。"""
    step_calls = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal step_calls
        step_calls += 1
        body = json.loads(req.content.decode("utf-8"))
        assert body["model"] == "m-alt"
        if step_calls == 1:
            tc_payload = {
                "id": "sc_1",
                "type": "function",
                "function": {"name": "ping", "arguments": '{"target": "db"}'},
            }
            return _json_chat_response(tool_calls=[tc_payload])
        return _json_chat_response(content="子任务已核实完成。")

    router, client = _make_router(_handler)
    registry = ToolRegistry()

    @local_tool(name="ping", description="探测", parameters_schema={"type": "object"})
    async def _ping(args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text=f"pong:{args.get('target')}")

    registry.register(_ping)
    runner = SubagentRunner(
        registry,
        config=SubagentRunnerConfig(
            step_options_resolver=lambda _sctx, _m, _c: StepLlmDirective(
                options=ChatOptions(enable_thinking=False),
                slot="chat.alt",
            ),
            step_presentation_resolver=lambda call, _s, _m, _c: StepPresentation(
                title=f"子探:{call.arguments.get('target')}",
                args_summary=dict(call.arguments),
            ),
        ),
    )
    mode = ModeSpec(name="m", system_prompt="sys")
    ctx = AgentContext(
        user_id="1",
        username="u",
        mode="m",
        principal=None,
        conversation_uid="c",
        run_id="r",
        llm=router,
    )

    emitted: list[tuple[str, dict[str, Any]]] = []

    async def _cb(ev: str, payload: dict[str, Any]) -> None:
        emitted.append((ev, payload))

    res = await runner.run(
        SubagentSpec(title="探测专项", goal="检查DB"),
        mode,
        ctx,
        parent_step_id="p_1",
        event_callback=_cb,
    )
    assert res.ok is True
    assert "子任务已核实完成" in res.summary
    sub_steps = [e for e in emitted if e[0] == "subagent_step"]
    phase_evs = [e for e in emitted if e[0] == "phase_changed"]
    assert len(sub_steps) == 2
    assert len(phase_evs) > 0 and all(e[1].get("isSubagent") is True for e in phase_evs)
    assert sub_steps[0][1]["toolName"] == "ping"
    assert sub_steps[0][1]["title"] == "子探:db"
    assert sub_steps[0][1]["argsSummary"] == {"target": "db"}
    assert sub_steps[1][1]["ok"] is True
    assert isinstance(sub_steps[1][1]["latencyMs"], int)

    await client.aclose()


async def test_cancelled_after_empty_retry_skips_synthesis_and_subagent_fixes() -> None:
    """验证取消后即使曾触发空回复重试也不会进入第 5 阶段总结，且 Subagent 复用 _raw 归一化与 guidance_note。"""
    call_cnt = 0
    cancelled_flag = False

    def _cancel_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal call_cnt, cancelled_flag
        call_cnt += 1
        if call_cnt == 1:
            cancelled_flag = True
            return _sse_text("")  # 首次空内容触发 empty_retry_count=1
        raise AssertionError("取消后不应再次请求 LLM")

    router, client = _make_router(_cancel_handler)
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="m", system_prompt="sys"))

    async def _is_cancelled() -> bool:
        return cancelled_flag

    frames = [f async for f in app.run_turn(TurnInput(message="查", mode="m"), is_cancelled=_is_cancelled)]
    assert call_cnt == 1
    assert frames[-1].event == "done"
    assert isinstance(frames[-1].payload, DonePayload)
    assert frames[-1].payload.finish_reason == "cancelled"
    await client.aclose()

    # Subagent: 损坏 JSON 参数保留 _raw 并由 after_tool 透传 guidance_note
    sub_calls = 0
    seen_args: list[dict[str, Any]] = []

    def _sub_handler(req: httpx.Request) -> httpx.Response:
        nonlocal sub_calls
        sub_calls += 1
        body = json.loads(req.content.decode("utf-8"))
        if sub_calls == 1:
            return _json_chat_response(
                tool_calls=[{"id": "s_bad", "type": "function", "function": {"name": "probe", "arguments": "{bad"}}]
            )
        tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
        assert any("[子引导] 请直接总结" in str(m.get("content")) for m in tool_msgs)
        assert any("raw={bad" in str(m.get("content")) for m in tool_msgs)
        return _json_chat_response(content="已记录参数异常")

    sub_router, sub_client = _make_router(_sub_handler)
    reg = ToolRegistry()

    @local_tool(name="probe", description="探针", parameters_schema={"type": "object"})
    async def _probe(args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        seen_args.append(dict(args))
        return ToolResult(ok=True, text=f"raw={args.get('_raw', '')}")

    reg.register(_probe)
    pipeline = DecisionPipeline()

    class _SubGuidance:
        order = 10

        async def after_tool(
            self,
            _c: ToolCallRequest,
            res: ToolResult,
            _s: Any,
            _m: Any,
            _ctx: Any,
        ) -> AfterToolOutcome:
            return AfterToolOutcome(observation_text=res.text, guidance_note="[子引导] 请直接总结")

    pipeline.register(_SubGuidance())
    runner = SubagentRunner(registry=reg, pipeline=pipeline)
    ctx = AgentContext(
        user_id="1",
        username="u",
        mode="m",
        principal=None,
        conversation_uid="c",
        run_id="r",
        llm=sub_router,
    )
    sub_res = await runner.run(SubagentSpec(title="探测", goal="g"), ModeSpec(name="m", system_prompt="s"), ctx)
    assert sub_res.ok is True
    assert sub_res.steps == 2
    assert seen_args == [{"_raw": "{bad"}]
    await sub_client.aclose()
