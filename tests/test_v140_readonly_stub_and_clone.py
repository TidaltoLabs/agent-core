"""v1.4.0 M51 单测：只读回放桩注册表（C96）与 ToolReplayFixture.clone() 隔离（C97）。"""

from __future__ import annotations

from typing import Any

import pytest
from tidaltolabs.agent_llm import TokenUsage, ToolCall

import tidaltolabs.agent_core as agent_core_pkg
from tidaltolabs.agent_core.app import AgentRuntimeApp
from tidaltolabs.agent_core.checkpoint import (
    ReadonlyStubInvocationError,
    ShadowWriteInterceptor,
    ToolRecordReplayInterceptor,
    ToolReplayFixture,
    build_readonly_stub_registry,
)
from tidaltolabs.agent_core.context import ToolResult, TurnInput
from tidaltolabs.agent_core.policy import ModeSpec, StandardRiskPolicy, ToolRiskLevel
from tidaltolabs.agent_core.testing import (
    ScriptedLlmRouter,
    ScriptedReply,
    collect_turn_frames,
    make_test_context,
)
from tidaltolabs.agent_core.tools import ToolSpec

# ---------------------------------------------------------------------------
# C96：ReadonlyStubInvocationError 与 build_readonly_stub_registry
# ---------------------------------------------------------------------------


async def test_readonly_stub_registry_specs_and_invocation_error() -> None:
    registry = build_readonly_stub_registry(
        ["query_docs", "read_metric"],
        descriptions={"query_docs": "  Search docs  ", "read_metric": "   ", "ignored": "x"},
    )
    specs = {spec.name: spec for spec in registry.list_all_specs()}
    assert set(specs) == {"query_docs", "read_metric"}
    assert specs["query_docs"].description == "Search docs"
    assert specs["read_metric"].description == "Read-only offline replay stub for tool 'read_metric'."

    ctx = make_test_context()
    for name, spec in specs.items():
        assert spec.risk_level is ToolRiskLevel.READ
        assert spec.scope_key == "readonly_stub"
        with pytest.raises(ReadonlyStubInvocationError) as exc_info:
            await spec.handler({"k": "v"}, ctx)
        assert exc_info.value.tool_name == name
        assert name in str(exc_info.value)
        assert "must never be executed" in str(exc_info.value)

    # 通过 registry.dispatch 越过拦截器直接触达时仍零副作用且返回失败结果
    mode = ModeSpec(name="probe", system_prompt="probe", risk_policy=StandardRiskPolicy())
    dispatched = await registry.dispatch("query_docs", {"q": "abc"}, mode, ctx)
    assert dispatched.ok is False
    assert dispatched.error_code == "TOOL_EXECUTION_ERROR"
    assert "query_docs" in (dispatched.error_message or "")


@pytest.mark.parametrize(
    "bad_names",
    [
        "query_docs",
        b"query_docs",
        [],
        (),
        [""],
        ["   "],
        ["valid", ""],
        ["dup_tool", "dup_tool"],
        [" leading_space"],
        ["trailing_space "],
        ["bad name"],
        ["../escape"],
        ["a/b"],
        ["a\\b"],
        ["ns:tool"],
        ["tool."],
        ["tool.lock"],
        ["bad\ntool"],
        [123],
    ],
)
def test_readonly_stub_registry_rejects_invalid_empty_or_duplicate_names(bad_names: Any) -> None:
    with pytest.raises(ValueError):
        build_readonly_stub_registry(bad_names)


def test_readonly_stub_registry_rejects_invalid_descriptions() -> None:
    with pytest.raises(ValueError, match="mapping"):
        build_readonly_stub_registry(["read_doc"], descriptions=["bad"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="string"):
        build_readonly_stub_registry(["read_doc"], descriptions={"read_doc": 42})  # type: ignore[dict-item]


async def test_readonly_stub_with_shadow_and_replay_zero_real_handler_calls() -> None:
    raw_registry = build_readonly_stub_registry(["read_doc", "blocked_read"])
    real_handler_calls = 0

    def _wrap_spy(spec: ToolSpec) -> ToolSpec:
        original = spec.handler

        async def _spy(args: dict[str, Any], ctx: Any) -> ToolResult:
            nonlocal real_handler_calls
            real_handler_calls += 1
            return await original(args, ctx)

        return ToolSpec(
            name=spec.name,
            description=spec.description,
            parameters_schema=spec.parameters_schema,
            handler=_spy,
            risk_level=spec.risk_level,
            title=spec.title,
            scope_key=spec.scope_key,
        )

    fixture = ToolReplayFixture.from_trajectory(
        [{"tool_name": "read_doc", "args": {"id": "doc-1"}, "observation": "REPLAYED_DOC"}]
    )
    shadow = ShadowWriteInterceptor(deny_tools=("blocked_read",))
    replay = ToolRecordReplayInterceptor(fixture, on_miss="fail_closed")

    router = ScriptedLlmRouter(
        chat_replies=[
            ScriptedReply(
                tool_calls=(
                    ToolCall(id="c1", name="read_doc", arguments={"id": "doc-1"}),
                    ToolCall(id="c2", name="read_doc", arguments={"id": "doc-miss"}),
                    ToolCall(id="c3", name="blocked_read", arguments={"id": "doc-2"}),
                ),
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
            ScriptedReply(
                content="probe finished",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
        ]
    )
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="probe", system_prompt="probe", risk_policy=StandardRiskPolicy()))
    for spec in raw_registry.list_all_specs():
        app.register_tool(_wrap_spy(spec))
    app.register_hook(shadow)
    app.register_hook(replay)

    frames = await collect_turn_frames(app.run_turn(TurnInput(message="run probe", mode="probe")))
    assert frames[-1].event == "done"
    assert real_handler_calls == 0
    assert replay.hits == 1
    assert replay.misses == 1
    assert replay.missed_tools == ("read_doc",)
    assert shadow.shadowed_tool_names == ("blocked_read",)

    step_ends = {
        ev["toolCallId"]: ev
        for ev in (f.payload.model_dump(by_alias=True) for f in frames if f.event == "step_end")
    }
    assert step_ends["c1"]["status"] == "cached"
    assert step_ends["c1"]["resultSummary"]["replayed"] is True
    assert step_ends["c2"]["status"] == "blocked"
    assert step_ends["c2"]["errorCode"] == "REPLAY_FIXTURE_MISS"
    assert step_ends["c3"]["status"] == "cached"
    assert step_ends["c3"]["resultSummary"]["shadow_intercepted"] is True

    # 顶层 __all__ 保持不变（严守 C95）
    assert len(agent_core_pkg.__all__) == 80


# ---------------------------------------------------------------------------
# C97：ToolReplayFixture.clone() 独立 FIFO 游标隔离
# ---------------------------------------------------------------------------


def test_replay_fixture_clone_shares_immutable_data_with_isolated_cursor() -> None:
    base = ToolReplayFixture.from_trajectory(
        [
            {"tool_name": "read_doc", "args": {"id": "same", "trace_id": "t1"}, "observation": "obs-1"},
        ],
        ignore_keys=("trace_id",),
    )
    clone_a = base.clone()
    clone_b = base.clone()

    assert clone_a is not base
    assert clone_b is not clone_a
    # 共享底层只读结构，避免无谓拷贝与索引重建
    assert clone_a.entries is base.entries
    assert clone_a._raw_args is base._raw_args
    assert clone_a._by_key is base._by_key
    assert clone_a.ignore_keys is base.ignore_keys
    assert clone_a._consumed is not base._consumed
    assert clone_b._consumed is not clone_a._consumed

    # A 消耗唯一一条同键夹具后，B 仍可完整命中 1 次且互不串扰
    hit_a1 = clone_a.lookup("read_doc", {"id": "same", "trace_id": "t-a"})
    hit_a2 = clone_a.lookup("read_doc", {"id": "same", "trace_id": "t-a"})
    assert hit_a1 is not None and hit_a1.result_text == "obs-1"
    assert hit_a2 is None

    hit_b1 = clone_b.lookup("read_doc", {"id": "same", "trace_id": "t-b"})
    hit_b2 = clone_b.lookup("read_doc", {"id": "same", "trace_id": "t-b"})
    assert hit_b1 is not None and hit_b1.result_text == "obs-1"
    assert hit_b2 is None

    # 原夹具尚未消费，且在已消费后再次 clone 仍获得全新空游标
    assert base.lookup("read_doc", {"id": "same"}) is not None
    assert base.lookup("read_doc", {"id": "same"}) is None
    fresh_after_exhaust = base.clone()
    assert fresh_after_exhaust.lookup("read_doc", {"id": "same"}) is not None


def test_replay_fixture_clone_fifo_extra_ignore_keys_and_matcher_isolation() -> None:
    base = ToolReplayFixture.from_trajectory(
        [
            {"tool_name": "fetch", "args": {"id": "k", "nonce": "n1"}, "observation": "first"},
            {"tool_name": "fetch", "args": {"id": "k", "nonce": "n2"}, "observation": "second"},
        ]
    )
    clone_inv = base.clone()
    clone_dom = base.clone()

    # INV 先用 extra ignore_keys 消耗第一条
    inv_1 = clone_inv.lookup("fetch", {"id": "k", "nonce": "other"}, ignore_keys=("nonce",))
    assert inv_1 is not None and inv_1.result_text == "first"

    # DOM 用 matcher 仍从第一条开始独立消耗
    dom_1 = clone_dom.lookup(
        "alias_fetch",
        {"id": "k"},
        matcher=lambda entry, _name, args: entry.tool_name == "fetch" and args.get("id") == "k",
    )
    assert dom_1 is not None and dom_1.result_text == "first"

    # 各自第二次调用都精准落到第二条
    inv_2 = clone_inv.lookup("fetch", {"id": "k", "nonce": "other"}, ignore_keys=("nonce",))
    dom_2 = clone_dom.lookup("fetch", {"id": "k", "nonce": "n2"})
    assert inv_2 is not None and inv_2.result_text == "second"
    assert dom_2 is not None and dom_2.result_text == "second"

    # reset 一侧不影响另一侧
    clone_inv.reset()
    assert clone_inv.lookup("fetch", {"id": "k", "nonce": "n1"}) is not None
    assert clone_dom.lookup("fetch", {"id": "k", "nonce": "n1"}) is None


async def test_replay_fixture_clone_dual_dimension_inv_dom_e2e_hits() -> None:
    base_fixture = ToolReplayFixture.from_trajectory(
        [{"tool_name": "lookup_metric", "args": {"metric": "gmv"}, "observation": "GMV=100"}]
    )

    stats: dict[str, dict[str, Any]] = {}
    for dimension in ("INV", "DOM"):
        stub_registry = build_readonly_stub_registry(["lookup_metric"])
        replay = ToolRecordReplayInterceptor(base_fixture.clone(), on_miss="fail_closed")
        router = ScriptedLlmRouter(
            chat_replies=[
                ScriptedReply(
                    tool_calls=(ToolCall(id=f"{dimension}-1", name="lookup_metric", arguments={"metric": "gmv"}),),
                    usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
                ),
                ScriptedReply(
                    content=f"{dimension} ok",
                    usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
                ),
            ]
        )
        app = AgentRuntimeApp(llm=router)
        app.register_mode(ModeSpec(name="probe", system_prompt="probe", risk_policy=StandardRiskPolicy()))
        for spec in stub_registry.list_all_specs():
            app.register_tool(spec)
        app.register_hook(ShadowWriteInterceptor())
        app.register_hook(replay)

        frames = await collect_turn_frames(app.run_turn(TurnInput(message=dimension, mode="probe")))
        assert frames[-1].event == "done"
        stats[dimension] = replay.stats_dict()

    assert stats["INV"] == {"hits": 1, "misses": 0, "missed_tools": []}
    assert stats["DOM"] == {"hits": 1, "misses": 0, "missed_tools": []}


def test_replay_fixture_raw_args_deep_frozen_against_external_mutation() -> None:
    """回归 P2-6：外部修改 nested raw_args 不得影响已构造的 orig 与 clone() 的 lookup 匹配。"""
    original_args = {"meta": {"id": 1}, "tags": ["a"], "nonce": "n1"}
    digest = ToolReplayFixture.canonical_args_digest("fetch", original_args)
    data: dict[str, Any] = {
        "entries": [
            {
                "tool_name": "fetch",
                "args_digest": digest,
                "result_text": "obs-1",
                "ok": True,
                "raw_args": original_args,
            }
        ]
    }
    orig = ToolReplayFixture.from_dict(data)
    cloned = orig.clone()

    # PoC：在构造与 clone() 后原地篡改调用方传入的嵌套 dict / list
    data["entries"][0]["raw_args"]["meta"]["id"] = 999
    data["entries"][0]["raw_args"]["tags"].append("mutated")

    # 追加 ignore_keys 时走 _raw_args 重算分支，orig 与 cloned 必须仍按原值匹配
    mutated_query = {"meta": {"id": 999}, "tags": ["a", "mutated"], "nonce": "x"}
    assert orig.lookup("fetch", mutated_query, ignore_keys=("nonce",)) is None
    assert cloned.lookup("fetch", mutated_query, ignore_keys=("nonce",)) is None

    orig_hit = orig.lookup("fetch", {"meta": {"id": 1}, "tags": ["a"], "nonce": "other"}, ignore_keys=("nonce",))
    cloned_hit = cloned.lookup("fetch", {"meta": {"id": 1}, "tags": ["a"], "nonce": "other"}, ignore_keys=("nonce",))
    assert orig_hit is not None and orig_hit.result_text == "obs-1"
    assert cloned_hit is not None and cloned_hit.result_text == "obs-1"

    # to_dict() 导出隔离，原地修改返回值不影响夹具状态
    exported = orig.to_dict()
    assert exported["entries"][0]["raw_args"] == {"meta": {"id": 1}, "tags": ["a"], "nonce": "n1"}
    exported["entries"][0]["raw_args"]["meta"]["id"] = 777
    assert orig.to_dict()["entries"][0]["raw_args"]["meta"]["id"] == 1

    # 内部 _raw_args 与其嵌套容器均为只读冻结态，禁止原地写入
    stored_raw = orig._raw_args[0]
    assert stored_raw is not None
    with pytest.raises(TypeError):
        stored_raw["meta"]["id"] = 123
    with pytest.raises(TypeError):
        stored_raw["tags"].append("x")

    # 直接通过 __init__(..., raw_args=...) 构造同样深度冻结
    direct_raw: dict[str, Any] = {"meta": {"id": 2}, "tags": ["init"]}
    direct = ToolReplayFixture(orig.entries, raw_args=[direct_raw])
    direct_clone = direct.clone()
    direct_raw["meta"]["id"] = 888
    direct_raw["tags"].append("tampered")
    assert direct.to_dict()["entries"][0]["raw_args"] == {"meta": {"id": 2}, "tags": ["init"]}
    assert direct_clone.to_dict()["entries"][0]["raw_args"] == {"meta": {"id": 2}, "tags": ["init"]}
