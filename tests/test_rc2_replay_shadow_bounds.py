"""v1.3.0-rc.2 回归单测：ShadowWriteInterceptor 条件收紧、离线录播回放、参数边界与提示词槽位。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from tidaltolabs.agent_llm import TokenUsage, ToolCall

from tidaltolabs.agent_core.app import AgentRuntimeApp
from tidaltolabs.agent_core.checkpoint import (
    HarnessBundle,
    ShadowWriteInterceptor,
    SurfaceSpec,
    SurfaceValidator,
    ToolRecordReplayInterceptor,
    ToolReplayEntry,
    ToolReplayFixture,
    resolve_prompt_slot,
)
from tidaltolabs.agent_core.context import ToolCallRequest, ToolResult, TurnInput
from tidaltolabs.agent_core.hooks import (
    ToolProceed,
    ToolShortCircuitErr,
    ToolShortCircuitOk,
)
from tidaltolabs.agent_core.policy import ModeSpec, StandardRiskPolicy, ToolRiskLevel
from tidaltolabs.agent_core.testing import (
    ScriptedLlmRouter,
    ScriptedReply,
    collect_turn_frames,
    make_test_context,
)
from tidaltolabs.agent_core.tools import ToolRegistry, ToolSpec, local_tool


def _make_registry() -> ToolRegistry:
    registry = ToolRegistry()

    async def _noop(args: dict[str, Any], ctx: Any) -> ToolResult:
        _ = (args, ctx)
        return ToolResult(ok=True, text="real")

    for name, risk in (
        ("read_doc", ToolRiskLevel.READ),
        ("query_db", ToolRiskLevel.READ),
        ("write_doc", ToolRiskLevel.SAFE_WRITE),
    ):
        registry.register(
            ToolSpec(
                name=name,
                description=f"tool {name}",
                parameters_schema={"type": "object"},
                handler=_noop,
                risk_level=risk,
            )
        )
    return registry


# ---------------------------------------------------------------------------
# P0-E(1)：ShadowWriteInterceptor 条件收紧（仅收紧、绝不放宽非 READ）
# ---------------------------------------------------------------------------


async def test_shadow_interceptor_deny_tools_and_predicate_only_narrow() -> None:
    registry = _make_registry()
    mode = ModeSpec(name="probe", system_prompt="probe", risk_policy=StandardRiskPolicy())
    ctx = make_test_context(mode="probe")

    def _predicate(call: ToolCallRequest, spec: ToolSpec, context: Any) -> str | None:
        _ = (spec, context)
        sql = str(call.arguments.get("sql", ""))
        if "DELETE" in sql.upper():
            return "mutating_sql"
        if call.arguments.get("boom"):
            raise RuntimeError("predicate exploded")
        if call.arguments.get("bad_type"):
            return 123  # type: ignore[return-value]
        return None

    interceptor = ShadowWriteInterceptor(
        deny_tools=("read_doc", "  ", ""),
        deny_predicate=_predicate,
    )
    assert interceptor.order == 0
    assert interceptor.failure_policy == "fail_closed"

    read_doc = registry.get("read_doc")
    query_db = registry.get("query_db")
    write_doc = registry.get("write_doc")

    # 1. deny_tools 拦截 READ 工具并记录 reason
    v1 = await interceptor.before_tool(
        ToolCallRequest(call_id="c1", name="read_doc", arguments={"id": "1"}),
        read_doc,
        mode,
        ctx,
    )
    assert isinstance(v1, ToolShortCircuitOk)
    assert v1.summary["reason"] == "denied_by_policy:deny_tools"
    assert v1.summary["risk_level"] == "read"
    assert interceptor.records[-1].reason == "denied_by_policy:deny_tools"

    # 2. deny_predicate 放行安全的复合型 READ 查询
    v2 = await interceptor.before_tool(
        ToolCallRequest(call_id="c2", name="query_db", arguments={"sql": "SELECT 1"}),
        query_db,
        mode,
        ctx,
    )
    assert isinstance(v2, ToolProceed)

    # 3. deny_predicate 拦截含写语义的复合型 READ 工具
    v3 = await interceptor.before_tool(
        ToolCallRequest(call_id="c3", name="query_db", arguments={"sql": "DELETE FROM t"}),
        query_db,
        mode,
        ctx,
    )
    assert isinstance(v3, ToolShortCircuitOk)
    assert v3.summary["reason"] == "denied_by_policy:mutating_sql"
    assert interceptor.records[-1].reason == "denied_by_policy:mutating_sql"

    # 4. deny_predicate 抛异常必须 Fail-Closed 拦截
    v4 = await interceptor.before_tool(
        ToolCallRequest(call_id="c4", name="query_db", arguments={"boom": True}),
        query_db,
        mode,
        ctx,
    )
    assert isinstance(v4, ToolShortCircuitOk)
    assert v4.summary["reason"] == "denied_by_policy:predicate_error:RuntimeError"
    assert interceptor.records[-1].reason == "denied_by_policy:predicate_error:RuntimeError"

    # 5. deny_predicate 返回非法非字符串类型也 Fail-Closed 拦截
    v5 = await interceptor.before_tool(
        ToolCallRequest(call_id="c5", name="query_db", arguments={"bad_type": True}),
        query_db,
        mode,
        ctx,
    )
    assert isinstance(v5, ToolShortCircuitOk)
    assert v5.summary["reason"] == "denied_by_policy:invalid_predicate_return:int"

    # 6. 非 READ 工具绝不可被 predicate 返回 None 放宽
    v6 = await interceptor.before_tool(
        ToolCallRequest(call_id="c6", name="write_doc", arguments={"id": "w1"}),
        write_doc,
        mode,
        ctx,
    )
    assert isinstance(v6, ToolShortCircuitOk)
    assert v6.summary["reason"] == "non_read_risk:safe_write"

    # 7. deny_predicate 返回空串或纯空白必须 Fail-Closed 拦截并回落 reason
    for idx, blank_verdict in enumerate(("", "   ")):
        def _blank_pred(
            call: ToolCallRequest,
            spec: ToolSpec,
            context: Any,
            _v: str = blank_verdict,
        ) -> str:
            _ = (call, spec, context)
            return _v

        blank_interceptor = ShadowWriteInterceptor(deny_predicate=_blank_pred)
        v_blank = await blank_interceptor.before_tool(
            ToolCallRequest(call_id=f"cb{idx}", name="query_db", arguments={"sql": "SELECT 1"}),
            query_db,
            mode,
            ctx,
        )
        assert isinstance(v_blank, ToolShortCircuitOk)
        assert v_blank.summary["reason"] == "denied_by_policy:predicate"
        assert blank_interceptor.records[-1].reason == "denied_by_policy:predicate"

    # 非法构造参数拒收
    with pytest.raises(ValueError, match="not a string"):
        ShadowWriteInterceptor(deny_tools="read_doc")
    with pytest.raises(ValueError, match="strings"):
        ShadowWriteInterceptor(deny_tools=[123])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="callable"):
        ShadowWriteInterceptor(deny_predicate="not_callable")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# P0-E(2)：ToolReplayEntry / ToolReplayFixture / ToolRecordReplayInterceptor
# ---------------------------------------------------------------------------


def test_replay_fixture_from_trajectory_json_and_fifo(tmp_path: Path) -> None:
    trajectory: list[dict[str, Any]] = [
        {
            "tool_name": "read_doc",
            "args": {"doc_id": "d1", "request_id": "r1", "meta": {"ts": 1}},
            "observation": "first-version",
            "ok": True,
        },
        {
            "name": "read_doc",
            "arguments": {"doc_id": "d1", "request_id": "r2", "meta": {"ts": 2}},
            "result": {"text": "second-version"},
        },
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_99", "function": {"name": "query_db", "arguments": '{"q":"a"}'}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_99",
            "content": "db-error",
            "is_error": True,
            "metadata": {"error_code": "DB_TIMEOUT"},
        },
    ]

    fixture = ToolReplayFixture.from_trajectory(trajectory, ignore_keys=("request_id", "ts"))
    assert len(fixture.entries) == 3

    # 同参忽略动态键后按 FIFO 返回
    e1 = fixture.lookup("read_doc", {"doc_id": "d1", "request_id": "other", "meta": {"ts": 99}})
    e2 = fixture.lookup("read_doc", {"doc_id": "d1", "meta": {}})
    e3 = fixture.lookup("read_doc", {"doc_id": "d1", "meta": {}})
    assert e1 is not None and e1.result_text == "first-version"
    assert e2 is not None and e2.result_text == '{"text":"second-version"}'
    assert e3 is None

    # OpenAI 风格配对条目
    e_err = fixture.lookup("query_db", {"q": "a"})
    assert e_err is not None and e_err.ok is False and e_err.result_text == "db-error"
    assert e_err.metadata["error_code"] == "DB_TIMEOUT"

    # JSON 序列化往返与从文件加载（fixture dict + trajectory list）
    fixture_file = tmp_path / "fixture.json"
    fixture_file.write_text(json.dumps(fixture.to_dict(), ensure_ascii=False), encoding="utf-8")
    loaded = ToolReplayFixture.from_json_file(fixture_file)
    assert len(loaded.entries) == 3
    assert loaded.lookup("read_doc", {"doc_id": "d1", "meta": {}}) is not None

    traj_file = tmp_path / "traj.json"
    traj_file.write_text(json.dumps(trajectory, ensure_ascii=False), encoding="utf-8")
    loaded_traj = ToolReplayFixture.from_json_file(traj_file, ignore_keys=("request_id", "ts"))
    assert len(loaded_traj.entries) == 3

    # from_entries 与重置消费游标
    entry = ToolReplayEntry(
        tool_name="ping",
        args_digest=ToolReplayFixture.canonical_args_digest("ping", {"x": 1}),
        result_text="pong",
    )
    f_entries = ToolReplayFixture.from_entries([entry])
    assert f_entries.lookup("ping", {"x": 1}) == entry
    assert f_entries.lookup("ping", {"x": 1}) is None
    f_entries.reset()
    assert f_entries.lookup("ping", {"x": 1}) == entry


def test_replay_fixture_extra_ignore_keys_and_custom_matcher() -> None:
    fixture = ToolReplayFixture.from_trajectory(
        [
            {"tool_name": "fetch", "args": {"id": "a", "trace_id": "t1"}, "observation": "obs-a"},
            {"tool_name": "fallback_tool", "args": {"id": "b"}, "observation": "obs-fallback"},
        ]
    )
    # 调用时追加 ignore_keys，基于 raw_args 重算命中
    e1 = fixture.lookup("fetch", {"id": "a", "trace_id": "t2"}, ignore_keys=("trace_id",))
    assert e1 is not None and e1.result_text == "obs-a"

    # 自定义 matcher 兜底
    e2 = fixture.lookup(
        "other_name",
        {"id": "b"},
        matcher=lambda ent, name, args: ent.tool_name == "fallback_tool" and args.get("id") == "b",
    )
    assert e2 is not None and e2.result_text == "obs-fallback"


async def test_replay_interceptor_three_miss_modes_and_zero_real_handler_calls() -> None:
    real_calls: list[str] = []

    @local_tool(
        name="read_metric",
        description="read metric",
        parameters_schema={"type": "object", "properties": {"id": {"type": "string"}}},
        risk_level=ToolRiskLevel.READ,
    )
    async def _read_metric(args: dict[str, Any], ctx: Any) -> ToolResult:
        _ = ctx
        real_calls.append(str(args.get("id")))
        return ToolResult(ok=True, text=f"LIVE:{args.get('id')}")

    # 1. fail_closed 模式：命中回放 + 未命中报错阻断，真实 handler 零调用
    fixture_fc = ToolReplayFixture.from_trajectory(
        [
            {"tool_name": "read_metric", "args": {"id": "hit"}, "observation": "REPLAYED:hit"},
            {
                "tool_name": "read_metric",
                "args": {"id": "replayed_err"},
                "observation": "simulated failure",
                "ok": False,
                "error_code": "SIM_ERR",
            },
        ]
    )
    replay_fc = ToolRecordReplayInterceptor(fixture_fc, on_miss="fail_closed")
    assert replay_fc.order == 1
    assert replay_fc.failure_policy == "fail_closed"

    router_fc = ScriptedLlmRouter(
        chat_replies=[
            ScriptedReply(
                tool_calls=(
                    ToolCall(id="t1", name="read_metric", arguments={"id": "hit"}),
                    ToolCall(id="t2", name="read_metric", arguments={"id": "miss"}),
                    ToolCall(id="t3", name="read_metric", arguments={"id": "replayed_err"}),
                ),
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
            ScriptedReply(
                content="done",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
        ]
    )
    app_fc = AgentRuntimeApp(llm=router_fc)
    app_fc.register_mode(ModeSpec(name="default", system_prompt="replay", risk_policy=StandardRiskPolicy()))
    app_fc.register_tool(_read_metric)
    app_fc.register_hook(replay_fc)

    frames = await collect_turn_frames(app_fc.run_turn(TurnInput(message="go", mode="default")))
    assert frames[-1].event == "done"
    assert real_calls == []
    assert replay_fc.hits == 2
    assert replay_fc.misses == 1
    assert replay_fc.missed_tools == ("read_metric",)
    step_ends = [f.payload.model_dump(by_alias=True) for f in frames if f.event == "step_end"]
    by_call = {ev["toolCallId"]: ev for ev in step_ends}
    assert by_call["t1"]["status"] == "cached"
    assert by_call["t1"]["resultSummary"]["replayed"] is True
    assert by_call["t2"]["status"] == "blocked"
    assert by_call["t2"]["ok"] is False
    assert by_call["t2"]["errorCode"] == "REPLAY_FIXTURE_MISS"
    assert by_call["t3"]["status"] == "blocked"
    assert by_call["t3"]["errorCode"] == "SIM_ERR"

    # 2. shadow_stub 模式：未命中返回确定性影子桩，真实 handler 零调用
    replay_stub = ToolRecordReplayInterceptor(ToolReplayFixture.from_entries(()), on_miss="shadow_stub")
    ctx = make_test_context(mode="default")
    mode = ModeSpec(name="default", system_prompt="replay", risk_policy=StandardRiskPolicy())
    verdict_stub = await replay_stub.before_tool(
        ToolCallRequest(call_id="s1", name="read_metric", arguments={"id": "x"}),
        None,
        mode,
        ctx,
    )
    assert isinstance(verdict_stub, ToolShortCircuitOk)
    assert verdict_stub.summary["miss"] is True
    assert verdict_stub.summary["shadow_stub"] is True
    assert "[REPLAY_FIXTURE_MISS]" in verdict_stub.observation
    assert replay_stub.misses == 1

    # 3. passthrough 模式：显式受控 Holdout 模式返回 ToolProceed 并执行真实 handler
    replay_pass = ToolRecordReplayInterceptor(ToolReplayFixture.from_entries(()), on_miss="passthrough")
    verdict_pass = await replay_pass.before_tool(
        ToolCallRequest(call_id="p1", name="read_metric", arguments={"id": "live"}),
        None,
        mode,
        ctx,
    )
    assert isinstance(verdict_pass, ToolProceed)
    assert replay_pass.misses == 1
    replay_pass.reset_stats()
    assert replay_pass.hits == 0 and replay_pass.misses == 0 and replay_pass.missed_tools == ()

    # 硬锁与非法参数校验
    with pytest.raises(ValueError, match="order=1"):
        ToolRecordReplayInterceptor(fixture_fc, order=0)
    with pytest.raises(ValueError, match="fail_closed"):
        ToolRecordReplayInterceptor(fixture_fc, failure_policy="fail_open")
    with pytest.raises(ValueError, match="on_miss"):
        ToolRecordReplayInterceptor(fixture_fc, on_miss="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ToolReplayFixture"):
        ToolRecordReplayInterceptor({})  # type: ignore[arg-type]


async def test_replay_interceptor_direct_fail_closed_verdict() -> None:
    replay = ToolRecordReplayInterceptor(ToolReplayFixture.from_entries(()), on_miss="fail_closed")
    verdict = await replay.before_tool(
        ToolCallRequest(call_id="d1", name="read_metric", arguments={"a": 1}),
        None,
        ModeSpec(name="default", system_prompt="replay"),
        make_test_context(),
    )
    assert isinstance(verdict, ToolShortCircuitErr)
    assert verdict.error_code == "REPLAY_FIXTURE_MISS"
    assert "[REPLAY_FIXTURE_MISS]" in verdict.hint


# ---------------------------------------------------------------------------
# P1-C：hook_param_bounds 边界校验与 resolve_prompt_slot
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_bounds",
    [
        {"": (0, 1)},
        {"router..threshold": (0, 1)},
        {" router.threshold": (0, 1)},
        {"router.threshold": (True, 1)},
        {"router.threshold": (0, False)},
        {"router.threshold": (math.nan, 1)},
        {"router.threshold": (0, math.inf)},
        {"router.threshold": (2.0, 1.0)},
        {"router.threshold": (1.0,)},
        "bad",
    ],
)
def test_surface_spec_hook_param_bounds_rejects_invalid_definitions(bad_bounds: Any) -> None:
    with pytest.raises(ValueError):
        SurfaceSpec(runtime_key="bounds-rt", hook_param_bounds=bad_bounds)


def test_validator_enforces_hook_param_bounds_and_primitive_json_values() -> None:
    registry = _make_registry()
    spec = SurfaceSpec(
        runtime_key="bounds-rt",
        hook_param_bounds={
            "router.threshold": (0.0, 1.0),
            "budget.max_items": (1, None),
            "nested.deep.ratio": (None, 0.5),
        },
    )
    # 不可变性检查
    with pytest.raises(TypeError):
        spec.hook_param_bounds["x.y"] = (0, 1)  # type: ignore[index]

    # 合法纯 JSON 值（int / float / bool / str）且边界内通过
    ok_bundle = HarnessBundle(
        hook_configs={
            "router": {"threshold": 0.75, "enabled": True, "mode": "strict", "retries": 2},
            "budget": {"max_items": 10},
            "nested": {"deep": {"ratio": 0.5}},
        }
    )
    ok_report = SurfaceValidator.validate(spec, ok_bundle, registry)
    assert ok_report.ok is True

    # 缺失参数路径不报错
    missing_report = SurfaceValidator.validate(spec, HarnessBundle(), registry)
    assert missing_report.ok is True

    # 越界、bool、字符串类型均被拦截
    for bad_cfg, expected_path in (
        ({"router": {"threshold": 1.2}}, "hook_configs.router.threshold"),
        ({"router": {"threshold": -0.1}}, "hook_configs.router.threshold"),
        ({"router": {"threshold": True}}, "hook_configs.router.threshold"),
        ({"router": {"threshold": "0.5"}}, "hook_configs.router.threshold"),
        ({"budget": {"max_items": 0}}, "hook_configs.budget.max_items"),
        ({"nested": {"deep": {"ratio": 0.9}}}, "hook_configs.nested.deep.ratio"),
    ):
        rep = SurfaceValidator.validate(spec, HarnessBundle(hook_configs=bad_cfg), registry)
        assert rep.ok is False
        assert any(
            issue.code == "HOOK_PARAM_OUT_OF_BOUNDS" and issue.path == expected_path
            for issue in rep.issues
        )

    # NaN 在 HarnessBundle 构造期即被拒收
    with pytest.raises(ValueError, match="NaN/Infinity"):
        HarnessBundle(hook_configs={"router": {"threshold": math.nan}})


def test_resolve_prompt_slot() -> None:
    bundle = HarnessBundle(
        system_prompts={
            "planner": "Plan carefully before calling tools.",
            "empty": "",
            "spaces": "   \n  ",
        }
    )
    assert resolve_prompt_slot(bundle, "planner", "fallback") == "Plan carefully before calling tools."
    assert resolve_prompt_slot(bundle, "missing", "fallback") == "fallback"
    assert resolve_prompt_slot(bundle, "empty", "fallback") == "fallback"
    assert resolve_prompt_slot(bundle, "spaces", "fallback") == "fallback"
    assert resolve_prompt_slot(bundle, "", "fallback") == "fallback"
    assert resolve_prompt_slot(bundle, "missing") == ""
