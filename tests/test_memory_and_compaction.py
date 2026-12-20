"""工作记忆缓存、局部/全局熔断与三层上下文压缩单元测试（中英文目录双验）。"""

from __future__ import annotations

import httpx
from tidaltolabs.agent_llm import (
    LlmContentBlock,
    LlmKitConfig,
    LlmMessage,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RouterOptions,
    SlotBinding,
)

from tidaltolabs.agent_core import (
    CompactionConfig,
    ContextGovernance,
    DefaultZhPromptCatalog,
    LoopPolicy,
    LoopWorkingMemory,
)
from tidaltolabs.agent_core.compaction import estimate_messages_tokens, micro_compact_messages


def test_working_memory_cache_dedup_and_breakers() -> None:
    """验证读缓存命中、重复失败签名拦截、局部作用域熔断与全局熔断。"""
    wm = LoopWorkingMemory(policy=LoopPolicy(scope_retry_limit=2, same_reason_limit=2, global_breaker_limit=4))
    d_ok = wm.record_outcome(
        "read_space",
        {"space": " s1 "},
        ok=True,
        cacheable=True,
        observation_text="空间A详情",
    )
    assert not d_ok.abort_loop
    assert wm.check_read_cache("read_space", {"space": "s1"}) == "空间A详情"

    d1 = wm.record_outcome(
        "run_query",
        {"q": "bad1"},
        ok=False,
        error_code="ERR_SYNTAX",
        error_message="语法错",
        scope_key="scope_a",
    )
    assert not d1.scope_tripped
    assert wm.check_failed_signature("run_query", {"q": "bad1"}) == "语法错"

    d2 = wm.record_outcome(
        "run_query",
        {"q": "bad2"},
        ok=False,
        error_code="ERR_SYNTAX",
        error_message="还是语法错",
        scope_key="scope_a",
    )
    assert d2.scope_tripped is True
    assert wm.check_scope_tripped("scope_a") == "ERR_SYNTAX"
    assert wm.check_scope_tripped(" scope_a ") == "ERR_SYNTAX"
    assert "scope_a" in wm.render_pinned_notes()


async def test_three_layer_compaction_and_prefix_preservation() -> None:
    """验证默认英文中性文案与注入 DefaultZhPromptCatalog 后的三层压缩行为。"""
    cfg = CompactionConfig(
        tool_output_max_chars=900,
        micro_compact_trigger_tokens=150,
        history_compact_trigger_tokens=50,
        overflow_hard_limit_tokens=160,
        keep_recent_tool_rounds=1,
        keep_recent_history_messages=2,
    )
    gov_en = ContextGovernance(cfg)
    assert "Output truncated automatically" in gov_en.compact_tool_output("A" * 1200)

    zh = DefaultZhPromptCatalog()
    gov = ContextGovernance(cfg, prompt_catalog=zh)
    msgs = gov.build_initial_messages(
        system_prefix="STATIC_PREFIX",
        history=[LlmMessage.text("user", "历史1"), LlmMessage.text("assistant", "回复1")],
        user_message="新问题",
        context_summary="前情摘要",
        user_suffix_blocks=["【快车道】仅附在尾部"],
    )
    assert msgs[0].plain_text() == "STATIC_PREFIX"
    assert "【快车道】" in msgs[-1].plain_text()
    assert "已自动折叠超长内容" in gov.compact_tool_output("A" * 1200)

    chain = [
        LlmMessage.text("system", "SYS"),
        LlmMessage(role="assistant", blocks=(LlmContentBlock(type="tool_call", call_id="c1", name="t"),)),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="c1", name="t", content="X" * 600),),
        ),
        LlmMessage(role="assistant", blocks=(LlmContentBlock(type="tool_call", call_id="c2", name="t"),)),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="c2", name="t", content="Y" * 100),),
        ),
    ]
    compacted_en, cnt_en = gov_en.maybe_micro_compact(chain)
    assert cnt_en == 1 and "[micro-compacted" in compacted_en[2].blocks[0].content

    compacted, cnt = gov.maybe_micro_compact(chain)
    assert cnt == 1 and "[已微压缩早期结果" in compacted[2].blocks[0].content

    guarded, trimmed = gov.enforce_overflow_guard(chain)
    assert trimmed is True
    assert guarded[2].blocks[0].call_id == "c1"
    assert "早期工具详情已压窄" in guarded[2].blocks[0].content

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "蒸馏摘要内容"}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(
        LlmKitConfig(
            providers={"p": ProviderConfig(id="p", base_url="http://llm.local/v1")},
            models={"p/c": ModelSpec(id="p/c", provider="p", model_name="c", kind="chat", api="openai-completions")},
            slots={"chat.compactor": SlotBinding(slot="chat.compactor", kind="chat", primary="p/c")},
        ),
        options=RouterOptions(http_client=client),
    )
    hist = [
        LlmMessage.text("user", "问题" * 20),
        LlmMessage.text("assistant", "回答" * 20),
        LlmMessage.text("user", "u2"),
        LlmMessage.text("assistant", "a2"),
    ]
    outcome = await gov.maybe_compact_history(
        llm=router,
        compactor_slot="chat.compactor",
        existing_summary="旧摘要",
        history=hist,
    )
    assert outcome.compacted is True and outcome.summary == "蒸馏摘要内容"
    assert outcome.llm_failed is False
    assert len(outcome.kept_history) == 2

    fallback_router = LlmRouter(LlmKitConfig())
    fb_out = await gov.maybe_compact_history(
        llm=fallback_router,
        compactor_slot="chat.compactor",
        existing_summary="旧摘要",
        history=hist,
        force=True,
    )
    assert fb_out.compacted is True and fb_out.llm_failed is True
    assert "早期对话要点兜底归档" in (fb_out.summary or "")
    await client.aclose()


def test_dict_messages_compaction_overflow_and_memory_hooks() -> None:
    """验证强类型 LlmMessage 微压缩、Layer 3 硬熔断及 LoopWorkingMemory 扩展钩子。"""
    zh = DefaultZhPromptCatalog()
    gov = ContextGovernance(
        CompactionConfig(keep_recent_tool_rounds=1, overflow_hard_limit_tokens=120),
        prompt_catalog=zh,
    )
    typed_msgs: list[LlmMessage] = [
        LlmMessage.text("system", "SYS"),
        LlmMessage(
            role="assistant",
            blocks=(LlmContentBlock(type="tool_call", call_id="c1", name="t1", arguments={}),),
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="c1", name="t1", content="X" * 500),),
        ),
        LlmMessage.text("assistant", "长历史回答 " * 200),
        LlmMessage(
            role="assistant",
            blocks=(LlmContentBlock(type="tool_call", call_id="c2", name="t2", arguments={}),),
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="c2", name="t2", content="Y" * 100),),
        ),
    ]
    assert estimate_messages_tokens(typed_msgs) > 120
    compacted, cnt = micro_compact_messages(
        typed_msgs,
        keep_recent_tool_rounds=1,
        stub_threshold_chars=400,
        prompt_catalog=zh,
    )
    assert cnt == 1 and "[已微压缩早期结果" in compacted[2].blocks[0].content

    guarded, trimmed = gov.enforce_overflow_guard(typed_msgs)
    assert trimmed is True
    assert estimate_messages_tokens(guarded) <= 120

    wm = LoopWorkingMemory(
        policy=LoopPolicy(scope_retry_limit=2, same_reason_limit=2, global_breaker_limit=4),
        key_normalizer=lambda name, args: f"{name}::{' '.join(str(args.get('sql', '')).lower().split())}",
    )
    wm.record_outcome("ws_run_sql", {"sql": "SELECT  1"}, ok=True, cacheable=True, observation_text="rows=1")
    assert wm.check_read_cache("ws_run_sql", {"sql": "select 1"}) == "rows=1"
    wm.record_outcome("ws_run_sql", {"sql": "bad"}, ok=False, error_code="ERR", error_message="bad", scope_key="s1")
    assert wm.check_failed_signature("ws_run_sql", {"sql": "BAD"}) == "bad"
    wm.clear_failed_signature("ws_run_sql", {"sql": "BAD"})
    assert wm.check_failed_signature("ws_run_sql", {"sql": "BAD"}) is None
    wm.reset_scope("s1")
    assert wm.scope_consecutive_failures.get("s1") is None
