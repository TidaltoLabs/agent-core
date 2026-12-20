"""O4 状态机属性测试：12×12=144 全跃迁穷举与 Hypothesis 随机事件序列 6 大全局不变量。"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tidaltolabs.agent_llm import LlmContentBlock, LlmMessage, TokenUsage, ToolCall
from tidaltolabs.agent_protocol import (
    ALLOWED_TRANSITIONS,
    TERMINAL_TURN_PHASES,
    TURN_PHASES,
    DonePayload,
    HitlOption,
    HitlRequestPayload,
    InvalidTransitionError,
    PhaseChangedPayload,
    validate_transition,
)

from tidaltolabs.agent_core import (
    AgentContext,
    AgentRuntimeApp,
    HitlResolution,
    LoopConfig,
    ModeSpec,
    ToolCallRequest,
    ToolPauseHitl,
    ToolProceed,
    ToolResult,
    TurnInput,
    TurnSpec,
    TurnState,
    local_tool,
)
from tidaltolabs.agent_core.compaction import ensure_tool_call_pairing
from tidaltolabs.agent_core.testing import ScriptedLlmRouter, ScriptedReply, collect_turn_frames


def test_exhaustive_12x12_phase_transitions() -> None:
    """穷举校验 TURN_PHASES 的 12×12=144 个跃迁对与 ALLOWED_TRANSITIONS 严格一致。"""
    assert len(TURN_PHASES) == 12
    checked_pairs = 0
    mode = ModeSpec(name="default", system_prompt="sys")
    app = AgentRuntimeApp(llm=ScriptedLlmRouter())
    ctx = app.create_context(user_id="u", username="u")

    for src in TURN_PHASES:
        allowed_dsts = set(ALLOWED_TRANSITIONS.get(src, ()))
        for dst in TURN_PHASES:
            checked_pairs += 1
            state = TurnState(
                spec=TurnSpec(turn_input=TurnInput(message="m"), mode=mode),
                mode=mode,
                ctx=ctx,
                phase=src,
            )
            if dst in allowed_dsts:
                validate_transition(src, dst)
                rec = state.transition_to(dst, reason="exhaustive")
                if src == dst and src not in TERMINAL_TURN_PHASES:
                    assert rec is None
                else:
                    assert rec is not None
                    assert rec.from_phase == src and rec.to_phase == dst
                    assert state.phase == dst
            else:
                if src == dst and src not in TERMINAL_TURN_PHASES:
                    # TurnState.transition_to 对非终态自环做幂等空操作
                    assert state.transition_to(dst, reason="noop") is None
                else:
                    with pytest.raises(InvalidTransitionError):
                        validate_transition(src, dst)
                    with pytest.raises(InvalidTransitionError):
                        state.transition_to(dst, reason="illegal")
        if src in TERMINAL_TURN_PHASES:
            assert allowed_dsts == set()

    assert checked_pairs == 144


_STEP_KINDS = st.sampled_from(["tool_ok", "tool_err", "tool_pause", "text_ok", "empty"])


@settings(max_examples=60, deadline=None)
@given(
    plan=st.lists(_STEP_KINDS, min_size=1, max_size=4),
    cancel_at_step=st.one_of(st.none(), st.integers(min_value=1, max_value=4)),
    has_hitl_resolution=st.booleans(),
    frozen_prefix=st.booleans(),
)
def test_random_event_sequences_preserve_six_global_invariants(
    plan: list[str],
    cancel_at_step: int | None,
    has_hitl_resolution: bool,
    frozen_prefix: bool,
) -> None:
    """随机事件序列下验证 6 大全局不变量：终态唯一、跃迁合法、工具配对、前缀不变、遥测完备、用量非负。"""

    async def _run() -> None:
        replies: list[ScriptedReply] = []
        for idx, kind in enumerate(plan, start=1):
            if kind == "tool_ok":
                replies.append(
                    ScriptedReply(
                        tool_calls=(ToolCall(id=f"c_{idx}", name="echo_ok", arguments={"i": idx}),),
                        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    )
                )
            elif kind == "tool_err":
                replies.append(
                    ScriptedReply(
                        tool_calls=(ToolCall(id=f"c_{idx}", name="echo_err", arguments={"i": idx}),),
                        usage=TokenUsage(prompt_tokens=8, completion_tokens=4, total_tokens=12),
                    )
                )
            elif kind == "tool_pause":
                replies.append(
                    ScriptedReply(
                        tool_calls=(ToolCall(id=f"c_{idx}", name="echo_pause", arguments={"i": idx}),),
                        usage=TokenUsage(prompt_tokens=6, completion_tokens=3, total_tokens=9),
                    )
                )
            elif kind == "empty":
                replies.append(
                    ScriptedReply(
                        content="",
                        usage=TokenUsage(prompt_tokens=5, completion_tokens=0, total_tokens=5),
                    )
                )
            else:
                replies.append(
                    ScriptedReply(
                        content=f"answer_{idx}",
                        usage=TokenUsage(prompt_tokens=7, completion_tokens=6, total_tokens=13),
                    )
                )
        # 预留足够的最终收口回复，避免 max_steps / synthesis / retry 耗尽脚本
        for tail_i in range(6):
            replies.append(
                ScriptedReply(
                    content=f"final_{tail_i}",
                    usage=TokenUsage(prompt_tokens=4, completion_tokens=3, total_tokens=7),
                )
            )

        router = ScriptedLlmRouter(chat_replies=replies)
        loop_cfg = LoopConfig(
            disclosure_mode="frozen_prefix_guard" if frozen_prefix else "dynamic_schema",
            max_empty_retries=1,
            max_exit_nudges=1,
        )
        app = AgentRuntimeApp(llm=router, loop_config=loop_cfg)
        app.register_mode(ModeSpec(name="default", system_prompt="STATIC_SYSTEM_PREFIX", default_max_steps=4))

        @local_tool(name="echo_ok", description="ok", parameters_schema={"type": "object"})
        async def echo_ok(args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
            return ToolResult(ok=True, text=f"ok:{args.get('i')}")

        @local_tool(name="echo_err", description="err", parameters_schema={"type": "object"})
        async def echo_err(args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
            return ToolResult(ok=False, error_code="E_FAIL", error_message=f"err:{args.get('i')}")

        @local_tool(name="echo_pause", description="pause", parameters_schema={"type": "object"})
        async def echo_pause(args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
            return ToolResult(ok=True, text=f"resumed:{args.get('i')}")

        class _PauseHook:
            order = 10

            async def before_tool(
                self, call: ToolCallRequest, _s: Any, _m: ModeSpec, _ctx: AgentContext
            ) -> Any:
                if call.name == "echo_pause":
                    return ToolPauseHitl(
                        request=HitlRequestPayload(
                            request_id=f"req_{call.call_id}",
                            kind="approval",
                            prompt="Confirm?",
                            options=[HitlOption(id="yes", label="Yes")],
                        )
                    )
                return ToolProceed()

        app.register_tool(echo_ok)
        app.register_tool(echo_err)
        app.register_tool(echo_pause)
        app.register_hook(_PauseHook())

        llm_calls_seen = 0
        persisted_msgs: list[LlmMessage] = []

        async def _is_cancelled() -> bool:
            nonlocal llm_calls_seen
            llm_calls_seen = len(router.chat("chat.main").calls)
            return cancel_at_step is not None and llm_calls_seen >= cancel_at_step

        async def _on_persisted(msgs: Any, _kind: str) -> None:
            persisted_msgs.extend(msgs)

        hitl_res = (
            HitlResolution(request_id="req_prev", action="confirm", approved=True)
            if has_hitl_resolution
            else None
        )
        frames = await collect_turn_frames(
            app.run_turn(
                TurnInput(message="go", hitl_resolution=hitl_res),
                is_cancelled=_is_cancelled,
                on_step_persisted=_on_persisted,
            )
        )

        # 不变量 1：done 帧唯一且位于末尾，终态合法
        done_frames = [f for f in frames if f.event == "done"]
        assert len(done_frames) == 1
        assert frames[-1].event == "done"
        done_payload = done_frames[0].payload
        assert isinstance(done_payload, DonePayload)
        telem = done_payload.telemetry or {}
        assert telem.get("phase") in TERMINAL_TURN_PHASES

        # 不变量 2：所有 phase_changed 严格合法且链条连续
        phase_frames = [f.payload for f in frames if f.event == "phase_changed"]
        prev_phase = "ingress"
        for pf in phase_frames:
            assert isinstance(pf, PhaseChangedPayload)
            assert pf.from_phase == prev_phase
            validate_transition(pf.from_phase, pf.to_phase)
            prev_phase = pf.to_phase
        assert prev_phase == telem["phase"]

        # 不变量 3：持久化消息经配对守卫后无缺失 tool_call_id
        repaired = ensure_tool_call_pairing(persisted_msgs)
        open_ids: set[str] = set()
        for msg in repaired:
            if msg.role == "assistant":
                for blk in msg.blocks:
                    if blk.type == "tool_call":
                        open_ids.add(blk.call_id)
            elif msg.role == "tool":
                for blk in msg.blocks:
                    if blk.type == "tool_result":
                        open_ids.discard(blk.call_id)
        assert open_ids == set()

        # 不变量 4：系统前缀与 frozen_prefix_guard 工具列表字节级不变
        chat_calls = router.chat("chat.main").calls
        if chat_calls:
            sys_first = [
                b.text
                for b in chat_calls[0]["messages"][0].blocks
                if isinstance(b, LlmContentBlock) and b.type == "text"
            ]
            for c in chat_calls[1:]:
                sys_cur = [
                    b.text
                    for b in c["messages"][0].blocks
                    if isinstance(b, LlmContentBlock) and b.type == "text"
                ]
                assert sys_cur == sys_first
            if frozen_prefix:
                tool_calls_with_tools = [c["tools"] for c in chat_calls if c["tools"]]
                if len(tool_calls_with_tools) >= 2:
                    base_blob = json.dumps(tool_calls_with_tools[0], sort_keys=True, ensure_ascii=False)
                    for tools_cur in tool_calls_with_tools[1:]:
                        assert json.dumps(tools_cur, sort_keys=True, ensure_ascii=False) == base_blob

        # 不变量 5：done.telemetry 稳定携带 phase 与 transitions
        assert isinstance(telem.get("transitions"), list)
        assert telem["phase"] in TERMINAL_TURN_PHASES

        # 不变量 6：done.usage 全字段非负且 totalTokens 精确等于 prompt+completion
        usage = dict(done_payload.usage)
        for key in ("promptTokens", "completionTokens", "totalTokens", "cachedTokens", "reasoningTokens"):
            assert usage[key] >= 0
        assert usage["totalTokens"] == usage["promptTokens"] + usage["completionTokens"]

    asyncio.run(_run())


async def test_subagent_frozen_prefix_guard_regression() -> None:
    """回归：frozen_prefix_guard 下父上下文限制 active_packs 时，子代理仍可调用其显式选中的工具。"""
    from tidaltolabs.agent_core import SubagentSpec
    from tidaltolabs.agent_core.testing import FakeDecisionClient

    router = ScriptedLlmRouter(
        chat_replies=[
            ScriptedReply(tool_calls=(ToolCall(id="sf1", name="db_read", arguments={}),)),
            ScriptedReply(content="sub_done"),
        ],
        decision_clients=FakeDecisionClient({"pack::db": 0.9}),
    )
    app = AgentRuntimeApp(llm=router, loop_config=LoopConfig(disclosure_mode="frozen_prefix_guard"))
    mode = ModeSpec(name="default", system_prompt="SYS", allow_subagent=True)
    app.register_mode(mode)

    @local_tool(name="core_t", description="c", parameters_schema={"type": "object"}, pack="core")
    async def core_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="core")

    @local_tool(name="db_read", description="d", parameters_schema={"type": "object"}, pack="db")
    async def db_read(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="SUB_DB_OK")

    app.register_tool(core_t)
    app.register_tool(db_read)
    app.register_progressive_disclosure(pack_descriptions={"core": "core", "db": "db"})
    parent_ctx = app.create_context(user_id="u", username="u")
    parent_ctx.active_packs = ["core"]
    res = await app.subagent_runner.run(
        SubagentSpec(title="s", goal="read db", pack_descriptions={"db": "db"}, preserve_tool_prefix=False),
        mode,
        parent_ctx,
    )
    assert res.ok is True and res.summary == "sub_done"
    assert any(
        b.type == "tool_result" and "SUB_DB_OK" in b.content
        for m in router.chat("chat.main").calls[1]["messages"]
        for b in m.blocks
    )
