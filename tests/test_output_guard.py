"""输出守卫、伪摘要可控重试、CoT 前言剥离与中性兜底构建单元测试（中英文双验）。"""

from __future__ import annotations

import json
import re

import httpx
from tidaltolabs.agent_llm import (
    LlmKitConfig,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RouterOptions,
    SlotBinding,
)

from tidaltolabs.agent_core import (
    AgentRuntimeApp,
    DefaultZhPromptCatalog,
    ExitForceContinue,
    LoopConfig,
    ModeSpec,
    SubagentRunner,
    SubagentRunnerConfig,
    SubagentSpec,
    ToolRegistry,
    TurnInput,
)
from tidaltolabs.agent_core.hooks import OutputSanitizerExitGateHook, contains_word_boundary_hint
from tidaltolabs.agent_core.output_guard import (
    ModeFallbackProfile,
    OutputRetryPolicy,
    OutputSurfaceGuard,
    StructuredFallbackBuilder,
)
from tidaltolabs.agent_core.policy import StandardRiskPolicy


def _sse_response(chunks: list[dict[str, object]]) -> httpx.Response:
    lines = [f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks]
    lines.append("data: [DONE]\n\n")
    return httpx.Response(200, text="".join(lines), headers={"content-type": "text/event-stream"})


def test_output_retry_policy_and_exports() -> None:
    """校验默认英文中性与注入中文目录时的空输出/伪摘要/未闭合标签检测及开关控制。"""
    assert callable(contains_word_boundary_hint)

    en_policy = OutputRetryPolicy(enabled=True, max_retries=2)
    assert en_policy.inspect_draft("[internal execution summary]").is_malformed_draft is True
    assert "without invoking any tools" in en_policy.build_retry_instruction(
        en_policy.inspect_draft("[internal reasoning]"),
        executed_tool_steps=0,
    )

    zh = DefaultZhPromptCatalog()
    policy = OutputRetryPolicy(enabled=True, max_retries=2, prompt_catalog=zh)
    empty_insp = policy.inspect_draft("   ")
    assert empty_insp.is_empty is True and empty_insp.reason == "empty_output"

    tag_insp = policy.inspect_draft('先看下 <tool_call>{"name":"x"}')
    assert tag_insp.is_malformed_draft is True and tag_insp.reason == "unclosed_tool_tag"

    draft_insp = policy.inspect_draft("[本轮执行摘要 — 内部推理记录，非最终输出]\n1. 查询中")
    assert draft_insp.is_malformed_draft is True and draft_insp.reason == "internal_draft_marker"

    ok_insp = policy.inspect_draft("第一采油厂昨日产量 120 吨。")
    assert not ok_insp.is_empty and not ok_insp.is_malformed_draft

    assert policy.should_retry(draft_insp, retry_count=0, has_remaining_step_budget=True) is True
    assert policy.should_retry(draft_insp, retry_count=2, has_remaining_step_budget=True) is False
    assert policy.should_retry(draft_insp, retry_count=0, has_remaining_step_budget=False) is False

    disabled = OutputRetryPolicy(enabled=False, max_retries=5, prompt_catalog=zh)
    assert disabled.should_retry(draft_insp, retry_count=0, has_remaining_step_budget=True) is False

    msg_zero_steps = policy.build_retry_instruction(draft_insp, executed_tool_steps=0)
    assert "tool_calls 为空" in msg_zero_steps
    msg_with_steps = policy.build_retry_instruction(draft_insp, executed_tool_steps=2)
    assert "内部推理草稿" in msg_with_steps
    msg_empty = policy.build_retry_instruction(empty_insp, executed_tool_steps=1)
    assert "未输出任何工具调用" in msg_empty


def test_output_surface_guard_and_fallback_builder() -> None:
    """校验 CoT 前言剥离、正则反向引用安全词表替换、悬空占位符与中性兜底构建。"""
    zh = DefaultZhPromptCatalog()
    guard = OutputSurfaceGuard(
        strip_cot_preamble=True,
        mode_term_replacements={"data": {"ws_run_sql": r"受控数据查询\1", "secret_col": "业务指标"}},
        mode_term_patterns={"data": re.compile(r"\b(?:ws_run_sql|ws_unknown)\b", re.IGNORECASE)},
        mode_term_default_replacement={"data": "内置查询服务"},
        prompt_catalog=zh,
    )
    noisy = (
        "从结果中我可以确认需要先看 org_code 和 ws_run_sql 结果。好的，现在我来给出完整回答：\n\n"
        "[本轮执行摘要 — 非最终输出]\n"
        "经 ws_run_sql 与 ws_unknown 核查，第一采油厂在册人数 1,280 人，"
        "详情如下并见 [[chart:ch_1]] 与 [[chart:ch_99]]。"
    )
    cleaned = guard.clean(noisy, mode="data")
    assert "org_code" not in cleaned
    assert "本轮执行摘要" not in cleaned
    assert r"受控数据查询\1" in cleaned
    assert "内置查询服务" in cleaned

    # 无 mode_term_patterns 时替换含 \1 / \g 不得触发 re.sub 崩溃
    literal_guard = OutputSurfaceGuard(
        mode_term_replacements={"safe": {"raw_tok": r"path\1\g<0>"}},
    )
    assert r"path\1\g<0>" in literal_guard.clean("check raw_tok now", mode="safe")

    no_strip = OutputSurfaceGuard(strip_cot_preamble=False, prompt_catalog=zh)
    assert "从结果中我可以确认" in no_strip.clean(noisy, mode="ops")

    stripped_ph = guard.strip_dangling_placeholders(cleaned, ["ch_1"])
    assert "[[chart:ch_1]]" in stripped_ph
    assert "ch_99" not in stripped_ph

    custom_ph = guard.strip_dangling_placeholders(
        "图 [[fig:a]] 和 [[fig:b]]",
        ["a"],
        placeholder_pattern=re.compile(r"\[\[fig:([a-z]+)\]\]"),
    )
    assert "[[fig:a]]" in custom_ph and "[[fig:b]]" not in custom_ph

    builder = StructuredFallbackBuilder(
        profiles={
            "custom": ModeFallbackProfile(
                mode="custom",
                completed_label="已核查",
                reason_section_title="受阻说明",
                next_step_suggestion="请缩小范围后重试。",
                forbid_raw_identifiers=True,
            ),
        },
        surface_guard=guard,
        prompt_catalog=zh,
    )
    synth_prompt = builder.build_synthesis_prompt(
        user_message="统计各分厂人数",
        mode="custom",
        stop_reason="circuit_breaker",
        resolved_entities=["第一采油厂"],
        outcome_summaries=["组织概览（5 条）"],
        failure_reasons=["部分指标超出授权"],
        has_table=True,
        chart_ids=["ch_1"],
        extra_hard_rules=["附带单位"],
    )
    assert "严禁出现任何内部标识符" in synth_prompt
    assert "[[chart:ch_1]]" in synth_prompt
    assert "附带单位" in synth_prompt

    fb_text = builder.build_fallback_text(
        user_message="对比分布" * 10,
        mode="custom",
        outcome_summaries=["统计（5 条）"],
        failure_reasons=["缺少字段口径"],
        chart_ids=["ch_1"],
    )
    assert "[[chart:ch_1]]" in fb_text
    assert "受阻说明" in fb_text

    # 默认英文中性兜底不含 BI/数仓专有词汇
    en_builder = StructuredFallbackBuilder()
    en_fb = en_builder.build_fallback_text(user_message="inspect job", mode="default", checked_scopes=["cluster"])
    assert "Next steps" in en_fb and "cluster" in en_fb


async def test_engine_malformed_draft_retry_and_step5_exception_fallback() -> None:
    """验证伪摘要可控重试，且重试耗尽/Step5 异常时自动触发中性兜底。"""
    zh = DefaultZhPromptCatalog()
    call_seq = 0

    def retry_then_ok_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal call_seq
        call_seq += 1
        if call_seq == 1:
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "delta": {"content": "[本轮执行摘要 — 内部推理记录]\n准备查数"},
                                "finish_reason": "stop",
                            }
                        ]
                    }
                ]
            )
        return _sse_response(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "content": (
                                    "从结果中我可以确认需要先看 org_code 和 ws_run_sql。"
                                    "好的，现在我来给出完整回答：\n\n"
                                    "正式结论：共 3 家单位正常在册，"
                                    "各单位当前年度核对与台账整理工作均已全面完成。"
                                )
                            },
                            "finish_reason": "stop",
                        }
                    ]
                }
            ]
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(retry_then_ok_handler)) as client:
        router = LlmRouter(
            LlmKitConfig(
                providers={"p": ProviderConfig(id="p", base_url="http://llm.local/v1")},
                models={
                    "p/m": ModelSpec(
                        id="p/m", provider="p", model_name="m", kind="chat", api="openai-completions"
                    )
                },
                slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
            ),
            options=RouterOptions(http_client=client),
        )
        app = AgentRuntimeApp(
            llm=router,
            loop_config=LoopConfig(
                output_retry_policy=OutputRetryPolicy(enabled=True, max_retries=2, prompt_catalog=zh),
                surface_guard=OutputSurfaceGuard(strip_cot_preamble=True, prompt_catalog=zh),
            ),
            prompt_catalog=zh,
        )
        app.register_mode(ModeSpec(name="default", system_prompt="sys", default_max_steps=4))
        frames = [
            f
            async for f in app.kernel.stream_turn(
                TurnInput(message="查各单位在册人数"),
                app.get_mode("default"),
                app.create_context(user_id=1, username="u"),
            )
        ]
        assert call_seq == 2
        assert any(
            f.event == "content_reset" and getattr(f.payload, "reason", "") == "internal_draft_intercept"
            for f in frames
        )
        assert any(
            f.event == "content_reset" and getattr(f.payload, "reason", "") == "exit_gate_rewrite"
            for f in frames
        )
        rendered: list[str] = []
        for f in frames:
            if f.event == "content_reset":
                rendered.clear()
            elif f.event == "content_delta":
                rendered.append(str(getattr(f.payload, "delta", "")))
        final_rendered = "".join(rendered)
        assert "内部推理记录" not in final_rendered
        assert "org_code" not in final_rendered
        assert "正式结论：共 3 家单位正常在册" in final_rendered

    def fail_step5_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if not body.get("stream"):
            return httpx.Response(502, json={"error": "upstream down"})
        return _sse_response(
            [{"choices": [{"delta": {"content": "【本轮执行摘要】未完成"}, "finish_reason": "stop"}]}]
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_step5_handler)) as client2:
        router2 = LlmRouter(
            LlmKitConfig(
                providers={"p": ProviderConfig(id="p", base_url="http://llm.local/v1")},
                models={
                    "p/m": ModelSpec(
                        id="p/m", provider="p", model_name="m", kind="chat", api="openai-completions"
                    )
                },
                slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
            ),
            options=RouterOptions(http_client=client2),
        )
        app2 = AgentRuntimeApp(
            llm=router2,
            loop_config=LoopConfig(
                output_retry_policy=OutputRetryPolicy(enabled=True, max_retries=0, prompt_catalog=zh),
                fallback_builder=StructuredFallbackBuilder(prompt_catalog=zh),
            ),
            prompt_catalog=zh,
        )
        app2.register_mode(ModeSpec(name="default", system_prompt="sys", default_max_steps=4))
        frames2 = [
            f
            async for f in app2.kernel.stream_turn(
                TurnInput(message="统计产量"),
                app2.get_mode("default"),
                app2.create_context(user_id=1, username="u"),
            )
        ]
        assert any(
            f.event == "content_reset" and getattr(f.payload, "reason", "") == "internal_draft_intercept"
            for f in frames2
        )
        rendered2: list[str] = []
        for f in frames2:
            if f.event == "content_reset":
                rendered2.clear()
            elif f.event == "content_delta":
                rendered2.append(str(getattr(f.payload, "delta", "")))
        final_rendered2 = "".join(rendered2)
        assert "【本轮执行摘要】" not in final_rendered2
        assert "后续建议" in final_rendered2
        assert frames2[-1].event == "done"


async def test_exit_gate_hook_and_subagent_output_guard() -> None:
    """验证 OutputSanitizerExitGateHook 拦截伪摘要，以及 SubagentRunner 对伪摘要重试保护。"""
    zh = DefaultZhPromptCatalog()
    hook = OutputSanitizerExitGateHook(
        retry_policy=OutputRetryPolicy(prompt_catalog=zh),
        surface_guard=OutputSurfaceGuard(prompt_catalog=zh),
    )
    mode = ModeSpec(name="data", system_prompt="sys", risk_policy=StandardRiskPolicy())

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _req: httpx.Response(500))
    ) as dummy_client:
        dummy_router = LlmRouter(
            LlmKitConfig(
                providers={"p": ProviderConfig(id="p", base_url="http://llm.local/v1")},
                models={
                    "p/m": ModelSpec(
                        id="p/m", provider="p", model_name="m", kind="chat", api="openai-completions"
                    )
                },
                slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
            ),
            options=RouterOptions(http_client=dummy_client),
        )
        ctx = AgentRuntimeApp(llm=dummy_router).create_context(user_id=1, username="u", mode="data")
        verdict = await hook.check_exit("[本轮执行摘要] draft", mode, ctx)
        assert isinstance(verdict, ExitForceContinue)

    sub_turns = 0

    def sub_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal sub_turns
        sub_turns += 1
        if sub_turns == 1:
            return httpx.Response(
                200, json={"choices": [{"finish_reason": "stop", "message": {"content": "内部推理记录：先看表"}}]}
            )
        return httpx.Response(
            200, json={"choices": [{"finish_reason": "stop", "message": {"content": "核查完成率 96.2%。"}}]}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(sub_handler)) as sub_client:
        sub_router = LlmRouter(
            LlmKitConfig(
                providers={"p": ProviderConfig(id="p", base_url="http://llm.local/v1")},
                models={
                    "p/m": ModelSpec(
                        id="p/m", provider="p", model_name="m", kind="chat", api="openai-completions"
                    )
                },
                slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
            ),
            options=RouterOptions(http_client=sub_client),
        )
        app = AgentRuntimeApp(llm=sub_router, prompt_catalog=zh)
        runner = SubagentRunner(ToolRegistry(), config=SubagentRunnerConfig(prompt_catalog=zh))
        res = await runner.run(
            SubagentSpec(title="体检核查", goal="核查完成率", max_steps=3),
            mode,
            app.create_context(user_id=1, username="u", mode="data"),
        )
        assert res.ok is True
        assert sub_turns == 2
        assert res.summary == "核查完成率 96.2%。"
