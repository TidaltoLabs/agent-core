"""ToolBatchExecutor 并发批实时流式 yield、HITL 闭合配对、取消 shield 与聚合落库测试。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import httpx
import pytest
from conftest import make_app, make_sse_text, make_sse_tool_calls
from tidaltolabs.agent_llm import LlmMessage
from tidaltolabs.agent_protocol import HitlOption, HitlRequestPayload

from tidaltolabs.agent_core import (
    MAIN_TURN_PROFILE,
    AfterToolOutcome,
    AgentContext,
    ModeSpec,
    ReadOnlyPolicy,
    RoleBasedAccessPolicy,
    ToolCallRequest,
    ToolPauseHitl,
    ToolProceed,
    ToolResult,
    ToolRiskLevel,
    ToolShortCircuitOk,
    TurnInput,
    TurnSpec,
    local_tool,
)
from tidaltolabs.agent_core.hooks import BeforeToolVerdict


async def test_tool_batch_executor_batches_parallel_tool_results_persist() -> None:
    """验证并发只读工具批正常完成时，persist(..., 'tool_results') 仅单次调用且含全部结果。"""
    call_idx = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return make_sse_tool_calls([("p1", "r1", {}), ("p2", "r2", {})])
        return make_sse_text("Done")

    app = make_app(handler, mode_name="m")

    @local_tool(name="r1", description="r1", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def _r1(_args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="val")

    @local_tool(name="r2", description="r2", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def _r2(_args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="val")

    app.registry.register(_r1)
    app.registry.register(_r2)
    persisted: list[tuple[str, int]] = []

    async def _persist(msgs: Any, kind: str) -> None:
        persisted.append((kind, len(msgs)))

    _ = [f async for f in app.run_turn(TurnInput(message="parallel", mode="m"), on_step_persisted=_persist)]
    assert persisted == [("assistant_tool_calls", 1), ("tool_results", 2), ("final_answer", 1)]


async def test_tool_batch_executor_realtime_yield_before_slow_tool_finishes() -> None:
    """验证 step_start 必须在慢工具完成前即被流式消费者实时收到。"""
    tool_release = asyncio.Event()
    step_events: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if len(body.get("messages", [])) <= 2:
            return make_sse_tool_calls([("c_slow", "slow_t", {}), ("c_fast", "fast_t", {})])
        return make_sse_text("Finished")

    app = make_app(handler)

    @local_tool(name="slow_t", description="slow", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def slow_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        await asyncio.wait_for(tool_release.wait(), timeout=2.0)
        return ToolResult(ok=True, text="slow ok")

    @local_tool(name="fast_t", description="fast", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def fast_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="fast ok")

    app.register_tool(slow_t)
    app.register_tool(fast_t)

    saw_step_start_before_release = False
    async for fr in app.run_turn(TurnInput(message="stream")):
        step_events.append(fr.event)
        if fr.event == "step_start" and not tool_release.is_set():
            saw_step_start_before_release = True
            tool_release.set()
    assert saw_step_start_before_release is True
    assert step_events.count("step_start") == 2 and step_events.count("step_end") == 2


async def test_concurrent_hitl_before_tool_pairing_and_parked_hitl() -> None:
    """验证并发第 2 工具在 before_tool 触发 HITL 暂停时闭合第 1 工具并批量落库至 parked_hitl。"""
    seen_desc = ""

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal seen_desc
        body = json.loads(req.content.decode("utf-8"))
        for t in body.get("tools") or []:
            if t["function"]["name"] == "read_b":
                props = t["function"]["parameters"].get("properties") or {}
                if "item_id" in props:
                    seen_desc = str(props["item_id"].get("description") or "")
        return make_sse_tool_calls([("c_r1", "read_a", {}), ("c_r2", "read_b", {"item_id": "1"})])

    app = make_app(handler)
    mode = ModeSpec(
        name="readonly",
        system_prompt="sys",
        access_policy=RoleBasedAccessPolicy(allowed_roles=frozenset({"viewer"})),
        risk_policy=ReadOnlyPolicy(),
    )
    app.register_mode(mode)

    @local_tool(
        name="read_a",
        description="list items",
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
        description="item detail",
        parameters_schema={"type": "object", "properties": {"item_id": {"type": "string", "description": "item id"}}},
        domain="item",
        pack="reader",
        concurrency_safe=True,
        risk_level=ToolRiskLevel.READ,
    )
    async def read_b(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    class _PauseSecondHook:
        order = 10

        async def before_tool(self, call: ToolCallRequest, _s: Any, _m: ModeSpec, _c: AgentContext) -> Any:
            if call.name == "read_b":
                return ToolPauseHitl(
                    request=HitlRequestPayload(
                        request_id="req_b",
                        kind="approval",
                        prompt="Confirm detail view?",
                        options=[HitlOption(id="yes", label="Yes")],
                    )
                )
            return ToolProceed()

    app.register_tool(read_a)
    app.register_tool(read_b)
    app.register_progressive_disclosure(pack_descriptions={"reader": "reader tools"})
    app.register_hook(_PauseSecondHook())
    persisted: list[tuple[str, int]] = []
    persisted_tool_msgs: list[LlmMessage] = []

    async def on_p(msgs: Any, kind: str) -> None:
        persisted.append((kind, len(msgs)))
        if kind == "tool_results":
            persisted_tool_msgs.extend(msgs)

    frames = [
        f
        async for f in app.run_turn(
            TurnInput(message="query items", mode="readonly"),
            principal={"roles": ["viewer"]},
            on_step_persisted=on_p,
        )
    ]
    assert "read_a" in seen_desc
    step_starts = [f for f in frames if f.event == "step_start"]
    step_ends = [f for f in frames if f.event == "step_end"]
    assert len(step_starts) == 2 and len(step_ends) == 2
    assert all(e.payload.status == "blocked" for e in step_ends)  # type: ignore[union-attr]
    assert persisted == [("assistant_tool_calls", 1), ("tool_results", 1)]
    assert len(persisted_tool_msgs) == 1
    assert persisted_tool_msgs[0].blocks[0].call_id == "c_r1"
    assert persisted_tool_msgs[0].blocks[0].name == "read_a"
    assert frames[-1].event == "done" and frames[-1].payload.finish_reason == "hitl_paused"  # type: ignore[union-attr]
    assert [f.payload.to_phase for f in frames if f.event == "phase_changed"] == [  # type: ignore[union-attr]
        "route",
        "reconcile",
        "call_llm",
        "act_tools",
        "finalize",
        "parked_hitl",
    ]


async def test_single_tool_pause_hitl_does_not_persist_skip_reason() -> None:
    """验证单工具触发 ToolPauseHitl 时不落库伪造的跳过结果，避免污染后续审批恢复写回。"""
    app = make_app(lambda _r: make_sse_tool_calls([("c_only", "danger_op", {"id": "42"})]))

    @local_tool(
        name="danger_op",
        description="danger operation",
        parameters_schema={"type": "object", "properties": {"id": {"type": "string"}}},
        risk_level=ToolRiskLevel.APPROVAL_REQUIRED,
    )
    async def danger_op(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="real_result")

    class _PauseSingleHook:
        order = 10

        async def before_tool(self, call: ToolCallRequest, _s: Any, _m: ModeSpec, _c: AgentContext) -> Any:
            return ToolPauseHitl(
                request=HitlRequestPayload(
                    request_id=f"approval_{call.call_id}",
                    kind="approval",
                    prompt="Confirm danger_op?",
                    options=[HitlOption(id="yes", label="Yes")],
                )
            )

    app.register_tool(danger_op)
    app.register_hook(_PauseSingleHook())

    persisted: list[tuple[str, int]] = []
    persisted_tool_msgs: list[LlmMessage] = []

    async def on_p(msgs: Any, kind: str) -> None:
        persisted.append((kind, len(msgs)))
        if kind == "tool_results":
            persisted_tool_msgs.extend(msgs)

    frames = [
        f
        async for f in app.run_turn(
            TurnInput(message="run danger op"),
            on_step_persisted=on_p,
        )
    ]
    assert persisted == [("assistant_tool_calls", 1)]
    assert persisted_tool_msgs == []
    assert not any(k == "tool_results" for k, _ in persisted)
    assert frames[-1].event == "done" and frames[-1].payload.finish_reason == "hitl_paused"  # type: ignore[union-attr]
    hitl_frames = [f for f in frames if f.event == "hitl_request"]
    assert len(hitl_frames) == 1
    assert hitl_frames[0].payload.request_id == "approval_c_only"  # type: ignore[union-attr]


async def test_after_tool_pause_hitl_and_fail_closed_finalizer() -> None:
    """验证 after_tool pause_hitl 闭合余批且 fail_closed finalizer 异常仍可安全转 failed。"""
    app = make_app(lambda _r: make_sse_tool_calls([("t_a", "first_t", {}), ("t_b", "second_t", {})]))

    @local_tool(name="first_t", description="1", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def first_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="one")

    @local_tool(name="second_t", description="2", parameters_schema={"type": "object"}, concurrency_safe=True)
    async def second_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="two")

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

        async def on_turn_error(self, exc: Exception, _t: Any, _m: Any, _c: Any) -> Any:
            from tidaltolabs.agent_core import TurnErrorOutcome

            return TurnErrorOutcome(error_code="FIN_ERR", message=str(exc))

    app.register_tool(first_t)
    app.register_tool(second_t)
    app.register_hook(_AfterPauseHook())
    app.register_hook(_FailClosedFinalizer())
    app.register_hook(_FailErrHook())

    err_frames = [f async for f in app.run_turn(TurnInput(message="after_pause"))]
    assert len([f for f in err_frames if f.event == "step_end"]) == 2
    assert any(f.event == "phase_changed" and f.payload.to_phase == "failed" for f in err_frames)  # type: ignore[union-attr]
    assert err_frames[-1].event == "error"


async def test_allow_hitl_disabled_after_tool_returns_hitl_disabled() -> None:
    """验证 ExecutionProfile.allow_hitl=False 时 after_tool 暂停转为 HITL_DISABLED 并闭合余批。"""
    seen_after_hitl_msgs: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        for msg in body.get("messages", []):
            if msg.get("role") == "tool":
                seen_after_hitl_msgs.append(str(msg.get("content", "")))
        if len(body.get("messages", [])) <= 2:
            return make_sse_tool_calls([("h1", "t_one", {}), ("h2", "t_two", {})])
        return make_sse_text("Completed without HITL.")

    app = make_app(handler)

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
                        prompt="Need confirm",
                        options=[HitlOption(id="ok", label="Approve")],
                    ),
                )
            return AfterToolOutcome(observation_text="ok")

    app.register_tool(t_one)
    app.register_tool(t_two)
    app.register_hook(_AfterHitlHook())
    ho_spec = TurnSpec(
        turn_input=TurnInput(message="run"),
        mode=ModeSpec(name="default", system_prompt="sys"),
        profile=replace(MAIN_TURN_PROFILE, allow_hitl=False),
    )
    ho_frames = [f async for f in app.kernel.stream_spec(ho_spec, app.create_context(user_id=1, username="u"))]
    assert not any(f.event == "hitl_request" for f in ho_frames)
    assert any("HITL_DISABLED" in m for m in seen_after_hitl_msgs)
    assert len([f for f in ho_frames if f.event == "step_end"]) == 2
    assert ho_frames[-1].event == "done" and ho_frames[-1].payload.finish_reason == "stop"  # type: ignore[union-attr]


async def test_concurrent_batch_first_after_tool_pause_preserves_second_ok() -> None:
    """验证并发批第 1 工具 after_tool 暂停时，第 2 个真实执行完成的兄弟仍报告真实 ok。"""
    app = make_app(lambda _r: make_sse_tool_calls([("bh1", "b_one", {}), ("bh2", "b_two", {})]))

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

    app.register_tool(b_one)
    app.register_tool(b_two)
    app.register_hook(_FirstAfterPause())
    bh_frames = [f async for f in app.run_turn(TurnInput(message="run batch"))]
    bh_ends = [f.payload for f in bh_frames if f.event == "step_end"]
    assert len(bh_ends) == 2
    assert all(e.status == "ok" and e.ok is True for e in bh_ends)  # type: ignore[union-attr]


async def test_parallel_batch_persist_flushes_on_cancel_shield() -> None:
    """校验 CancelledError 发生在第二工具 after_tool 时，第一工具结果经 shield 落库。"""
    app = make_app(lambda _r: make_sse_tool_calls([("cc1", "c_one", {}), ("cc2", "c_two", {})]))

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
                raise asyncio.CancelledError("stop now")
            return AfterToolOutcome(observation_text="ok1")

    app.register_tool(c_one)
    app.register_tool(c_two)
    app.register_hook(_CancelOnSecondAfter())
    persisted_cc: list[tuple[str, list[str]]] = []

    async def _persist_cc(msgs: Sequence[LlmMessage], kind: str) -> None:
        persisted_cc.append((kind, [b.call_id for m in msgs for b in m.blocks if b.call_id]))

    with pytest.raises(asyncio.CancelledError):
        async for _ in app.run_turn(TurnInput(message="cancel test"), on_step_persisted=_persist_cc):
            pass
    assert [ids for k, ids in persisted_cc if k == "tool_results"] == [["cc1"]]


@pytest.mark.parametrize("mode_case", ["pause_hitl", "hitl_denied", "abort_loop"])
async def test_parallel_batch_persist_flushes_on_early_exits(mode_case: str) -> None:
    """校验短路与 pause_hitl/hitl_denied/abort_loop 早退均先聚合落库前序结果。"""
    call_n = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal call_n
        call_n += 1
        if call_n == 1:
            return make_sse_tool_calls([("sc1", "s_short", {}), ("sc2", "s_trigger", {}), ("sc3", "s_after", {})])
        return make_sse_text("done")

    app = make_app(handler)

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

        async def before_tool(self, call: ToolCallRequest, _s: Any, _m: Any, _c: Any) -> BeforeToolVerdict:
            return ToolShortCircuitOk(observation="cached") if call.name == "s_short" else ToolProceed()

        async def after_tool(
            self,
            call: ToolCallRequest,
            _r: ToolResult,
            _s: Any,
            _m: Any,
            _c: Any,
        ) -> AfterToolOutcome:
            if call.name != "s_trigger":
                return AfterToolOutcome(observation_text="ok")
            if mode_case in ("pause_hitl", "hitl_denied"):
                return AfterToolOutcome(
                    observation_text="need approval",
                    pause_hitl=HitlRequestPayload(
                        request_id=f"req_{mode_case}",
                        kind="approval",
                        prompt="ok?",
                        options=[HitlOption(id="y", label="yes")],
                    ),
                )
            return AfterToolOutcome(observation_text="aborted", abort_loop=True, abort_reason="test_abort")

    app.register_tool(s_short)
    app.register_tool(s_trigger)
    app.register_tool(s_after)
    app.register_hook(_ShortAndTrigger())
    persisted: list[tuple[str, list[str]]] = []

    async def _persist(msgs: Sequence[LlmMessage], kind: str) -> None:
        persisted.append((kind, [b.call_id for m in msgs for b in m.blocks if b.call_id]))

    turn_in = TurnInput(message="go")
    mode = ModeSpec(name="default", system_prompt="sys")
    ctx = app.create_context(user_id="u", username="u", mode="default", conversation_uid=f"c_{mode_case}", turn=turn_in)
    profile = replace(MAIN_TURN_PROFILE, allow_hitl=(mode_case != "hitl_denied"))
    async for _ in app.kernel.stream_spec(
        TurnSpec(turn_input=turn_in, mode=mode, profile=profile),
        ctx,
        on_step_persisted=_persist,
    ):
        pass
    tool_batches = [ids for k, ids in persisted if k == "tool_results"]
    # 并发批中 sc3 若已完成执行，_commit_executed_siblings 必须诚实保留其真实结果
    assert tool_batches[0][:2] == ["sc1", "sc2"], f"{mode_case}: {tool_batches}"
    assert "sc3" in tool_batches[0], f"{mode_case}: {tool_batches}"
