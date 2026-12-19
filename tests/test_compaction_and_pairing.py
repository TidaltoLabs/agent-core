"""上下文压缩分层、工具配对幂等、4 级溢出保护与悬空产物清理测试。"""

from __future__ import annotations

import json
from typing import Any

import httpx
from conftest import make_app, make_context, make_router, make_sse_text, make_sse_tool_calls
from tidaltolabs.agent_llm import LlmContentBlock, LlmMessage

from tidaltolabs.agent_core import (
    AgentContext,
    CompactionConfig,
    ContextGovernance,
    DefaultZhPromptCatalog,
    ExitAccept,
    ModeSpec,
    ToolResult,
    TurnInput,
    TurnSpec,
    TurnState,
    local_tool,
)
from tidaltolabs.agent_core.compaction import (
    ensure_tool_call_pairing,
    extract_message_text,
    micro_compact_messages,
)
from tidaltolabs.agent_core.hooks import OutputSanitizerExitGateHook
from tidaltolabs.agent_core.reconcilers import ContextBudgetReconciler


async def test_tier1_low_gain_does_not_block_tier2_summary() -> None:
    """验证 Tier 1 折叠收益未达 5%（tier1_helped_last=False）时仍会触发 Tier 2 摘要。"""
    router = make_router(
        lambda _req: httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Distilled summary."}, "finish_reason": "stop"}]},
        )
    )
    ctx = make_context(router, conversation_uid="c_t2", run_id="r_t2")
    msgs: list[LlmMessage] = [
        LlmMessage.text("system", "sys"),
        LlmMessage.text("user", "Query item 1"),
        LlmMessage(
            role="assistant",
            blocks=(LlmContentBlock(type="tool_call", call_id="c_t1", name="t", arguments={}),),
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="c_t1", name="t", content="X" * 450),),
        ),
        LlmMessage.text("user", "Query item 2"),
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
        msgs.append(LlmMessage.text("user", f"Long user {idx}: " + ("background context " * 120)))
        msgs.append(LlmMessage.text("assistant", f"Long assistant {idx}: " + ("detailed reply " * 120)))

    mode = ModeSpec(name="default", system_prompt="sys")
    st = TurnState(
        spec=TurnSpec(turn_input=TurnInput(message="continue"), mode=mode, context_window=2000),
        mode=mode,
        ctx=ctx,
        messages=msgs,
    )
    rec = ContextBudgetReconciler(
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
    await rec.reconcile(st)
    assert st.compaction.tier1_helped_last is False
    assert any("[Conversation Working Memory Summary]" in m.plain_text() for m in st.messages)


def test_micro_compact_keep_zero_and_dual_markers() -> None:
    """验证 keep_recent_tool_rounds=0 不产生 -0 切片错误，且中英文历史微压缩标记均可去重。"""
    msgs = [
        LlmMessage(
            role="assistant",
            blocks=(LlmContentBlock(type="tool_call", call_id="k1", name="t", arguments={}),),
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="k1", name="t", content="Z" * 800),),
        ),
        LlmMessage(
            role="assistant",
            blocks=(LlmContentBlock(type="tool_call", call_id="k2", name="t", arguments={}),),
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="k2", name="t", content="[已微压缩] earlier"),),
        ),
    ]
    compacted, changed = micro_compact_messages(msgs, keep_recent_tool_rounds=0, stub_threshold_chars=100)
    assert changed >= 1
    assert "[micro-compacted" in extract_message_text(compacted[1])
    # 已有中文历史标记不应被二次包裹
    assert extract_message_text(compacted[3]) == "[已微压缩] earlier"


def test_ensure_tool_call_pairing_idempotent_metadata_and_empty_call_id() -> None:
    """验证 ensure_tool_call_pairing 原地复用保幂等、保留 metadata 且合成空 call_id。"""
    meta = {"trace": "abc"}
    raw = [
        LlmMessage(
            role="assistant",
            blocks=(
                LlmContentBlock(type="tool_call", call_id="c1", name="t1", arguments={}),
                LlmContentBlock(type="tool_call", call_id="", name="t2", arguments={}),
            ),
            metadata=meta,
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="orphan", name="tx", content="drop"),),
        ),
    ]
    paired1 = ensure_tool_call_pairing(
        raw,
        missing_placeholder=DefaultZhPromptCatalog().missing_tool_result_placeholder,
    )
    paired2 = ensure_tool_call_pairing(
        paired1,
        missing_placeholder=DefaultZhPromptCatalog().missing_tool_result_placeholder,
    )
    assert paired1[0].metadata == meta
    assert paired1[0].blocks[1].call_id != ""
    assert len(paired1) == len(paired2)
    assert [m.role for m in paired2] == [m.role for m in paired1]
    assert [b.call_id for m in paired2 for b in m.blocks] == [b.call_id for m in paired1 for b in m.blocks]


def test_four_tier_overflow_guard_handles_extreme_thinking_and_tail() -> None:
    """验证极端超长 thinking 与尾消息在 4 级 overflow 保护下严格压回硬上限以内。"""
    from tidaltolabs.agent_core.compaction import estimate_messages_tokens

    msgs = [
        LlmMessage.text("system", "sys"),
        LlmMessage(
            role="assistant",
            blocks=(
                LlmContentBlock(type="thinking", text="T" * 10000),
                LlmContentBlock(type="text", text="A" * 4000),
            ),
        ),
        LlmMessage(
            role="user",
            blocks=(LlmContentBlock(type="text", text="U" * 8000),),
        ),
    ]
    hard_limit = 150
    guarded, clipped = ContextGovernance(CompactionConfig()).enforce_overflow_guard(
        msgs,
        hard_limit_tokens=hard_limit,
    )
    assert clipped is True
    assert estimate_messages_tokens(guarded) <= hard_limit


async def test_tier2_http_500_sets_llm_failed_and_trips_breaker() -> None:
    """验证真实 HTTP 500 触发 CompactionOutcome.llm_failed=True 并锁住 Tier 2 熔断标记。"""
    router = make_router(lambda _r: httpx.Response(500, json={"error": {"message": "boom"}}))
    ctx = make_context(router)
    mode = ModeSpec(name="default", system_prompt="sys", model_slots={"main": "chat.main", "compactor": "chat.main"})
    long_msgs = [
        LlmMessage.text("system", "sys"),
        *[
            LlmMessage.text("user" if i % 2 == 0 else "assistant", f"msg {i} " + ("payload " * 120))
            for i in range(6)
        ],
    ]
    st = TurnState(
        spec=TurnSpec(turn_input=TurnInput(message="go"), mode=mode, context_window=500),
        mode=mode,
        ctx=ctx,
        messages=long_msgs,
    )
    gov = ContextGovernance(
        CompactionConfig(
            default_context_window=500,
            soft_budget_ratio=0.1,
            mid_budget_ratio=0.2,
            hard_budget_ratio=0.95,
            keep_recent_history_messages=2,
        )
    )
    rec = ContextBudgetReconciler(gov)
    await rec.reconcile(st)
    assert st.compaction.tier2_failed is True


async def test_output_sanitizer_cleans_dangling_artifacts_and_preserves_live() -> None:
    """验证 OutputSanitizerExitGateHook 使用 emitted_resources 清理悬空引用并保留实时产物。"""
    def stream_art_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if len(body.get("messages", [])) <= 2:
            return make_sse_tool_calls([("ca1", "emit_live", {})])
        return make_sse_text("See [[artifact:canvas:live_1]] and [[chart:ch_live]]; drop [[artifact:canvas:ghost_1]]")

    app = make_app(stream_art_handler)
    ctx_art = app.create_context(user_id="u1", username="u1")
    ctx_art.emitted_resources.record("artifact", "art_real")
    ctx_art.emitted_resources.record("artifact", "canvas:art_real")
    ev = await OutputSanitizerExitGateHook().check_exit(
        "Keep [[artifact:canvas:art_real]] drop [[artifact:canvas:art_fake]] done",
        ModeSpec(name="default", system_prompt="sys"),
        ctx_art,
    )
    assert isinstance(ev, ExitAccept)
    assert "[[artifact:canvas:art_real]]" in ev.final_text
    assert "art_fake" not in ev.final_text

    @local_tool(name="emit_live", description="emit", parameters_schema={"type": "object"})
    async def emit_live(_a: dict[str, Any], ctx_t: AgentContext) -> ToolResult:
        await ctx_t.emit_custom_artifact(artifact_id="live_1", artifact_type="canvas", title="Live", data={"ok": True})
        await ctx_t.emit_event("chart", {"chartId": "ch_live", "chartType": "bar", "title": "Bar", "option": {}})
        return ToolResult(ok=True, text="emitted")

    app.register_tool(emit_live)
    app.register_hook(OutputSanitizerExitGateHook())
    la_frames = [f async for f in app.run_turn(TurnInput(message="live chart"))]
    la_deltas = [f.payload.delta for f in la_frames if f.event == "content_delta"]  # type: ignore[union-attr]
    assert any(f.event == "content_reset" for f in la_frames)
    la_final_text = la_deltas[-1]
    assert "[[artifact:canvas:live_1]]" in la_final_text
    assert "[[chart:ch_live]]" in la_final_text
    assert "ghost_1" not in la_final_text
