"""M07 (1.0.0b4) agent-core LT 内核 KV 缓存守护、终态观测、护栏与多轮 HITL 回归测试。"""

from __future__ import annotations

import json
from typing import Any

import httpx
from tidaltolabs.agent_llm import (
    LlmContentBlock,
    LlmKitConfig,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RouterOptions,
    SlotBinding,
)

from tidaltolabs.agent_core import (
    AgentContext,
    AgentRuntimeApp,
    CompactionConfig,
    DefaultZhPromptCatalog,
    ExitAccept,
    GuardAllow,
    GuardRefuse,
    HitlResolution,
    LoopConfig,
    ModeSpec,
    SubagentRunner,
    SubagentRunnerConfig,
    SubagentSpec,
    ToolResult,
    TurnFinalizeOutcome,
    TurnInput,
    TurnSummary,
    local_tool,
)
from tidaltolabs.agent_core.hooks import ExitVerdict, GuardVerdict


def _sse_response(chunks: list[dict[str, Any]]) -> httpx.Response:
    lines = [f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]
    return httpx.Response(200, text="".join(lines), headers={"content-type": "text/event-stream"})


def _build_router(handler: Any) -> LlmRouter:
    return LlmRouter(
        LlmKitConfig(
            providers={"p": ProviderConfig(id="p", base_url="http://mock.local/v1")},
            models={
                "p/main": ModelSpec(
                    id="p/main",
                    provider="p",
                    model_name="main",
                    kind="chat",
                    api="openai-completions",
                    context_window=128_000,
                ),
                "p/cmp": ModelSpec(
                    id="p/cmp",
                    provider="p",
                    model_name="cmp",
                    kind="chat",
                    api="openai-completions",
                ),
            },
            slots={
                "chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/main"),
                "chat.compactor": SlotBinding(slot="chat.compactor", kind="chat", primary="p/cmp"),
            },
        ),
        options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))),
    )


async def test_compaction_tier1_tier2_toggles_and_tier2_error_latch() -> None:
    """验证 80K KV 缓存零误剪、Tier 1/2 显式开关、Tier 1 回调及 Tier 2 异常单轮熔断。"""
    # 1. P0-1 真测：默认 enable_tier1_pruning=True + micro_compact_trigger_tokens=80_000 + window=128_000
    #    4 轮工具调用使消息 token 达 ~55K（ratio≈0.43 > 0.35 但 < 80K），必须零裁剪、历史消息 0 字节改动
    kv_step = 0
    seen_tool_lengths_step5: list[int] = []

    def kv_handler(req: httpx.Request) -> httpx.Response:
        nonlocal kv_step
        body = json.loads(req.content.decode("utf-8"))
        kv_step += 1
        if kv_step <= 4:
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": f"kv_c_{kv_step}",
                                            "function": {"name": "kv_big_tool", "arguments": "{}"},
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                ]
            )
        seen_tool_lengths_step5.extend(
            len(str(m.get("content") or "")) for m in body["messages"] if m.get("role") == "tool"
        )
        return _sse_response(
            [
                {"choices": [{"delta": {"content": "KV 缓存保持完好"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
        )

    @local_tool(name="kv_big_tool", description="大输出工具", parameters_schema={"type": "object"})
    async def kv_big_tool(_args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        # 每轮 10K 汉字（按 ~1.5 tok/字估算，4 轮约 ~60K tokens，严格落在 44.8K(0.35)~80K KV 保护带内）
        return ToolResult(ok=True, text="测" * 10_000)

    router_kv = _build_router(kv_handler)
    app_kv = AgentRuntimeApp(
        llm=router_kv,
        compaction_config=CompactionConfig(
            enable_tier1_pruning=True,
            enable_tier2_summary=False,
            micro_compact_trigger_tokens=80_000,
            default_context_window=128_000,
            soft_budget_ratio=0.35,
            overflow_hard_limit_tokens=111_400,
        ),
    )
    app_kv.register_mode(ModeSpec(name="default", system_prompt="sys"))
    app_kv.register_tool(kv_big_tool)
    frames_kv = [f async for f in app_kv.run_turn(TurnInput(message="查全量数据"), user_id="u1")]
    assert frames_kv[-1].event == "done"
    assert not any(f.event == "context_compacted" for f in frames_kv)
    # 全部 4 条历史 tool 结果均原封不动，0 字节被替换为存根
    assert len(seen_tool_lengths_step5) == 4
    assert all(n >= 10_000 for n in seen_tool_lengths_step5)

    # 2. P0-2 真测：Tier 1 触发 on_micro_compacted；compactor 返回 HTTP 500 触发真 llm_failed 单轮熔断
    call_idx = 0
    compactor_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal call_idx, compactor_calls
        body = json.loads(req.content.decode("utf-8"))
        if body.get("model") == "cmp":
            compactor_calls += 1
            return httpx.Response(500, json={"error": "compactor unavailable"})
        call_idx += 1
        if call_idx <= 3:
            return _sse_response(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": f"call_{call_idx}",
                                            "function": {"name": "big_tool", "arguments": "{}"},
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                ]
            )
        return _sse_response(
            [
                {"choices": [{"delta": {"content": "完成"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
        )

    @local_tool(name="big_tool", description="大输出工具", parameters_schema={"type": "object"})
    async def big_tool(_args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="A" * 4000)

    micro_events: list[int] = []

    def _on_micro(
        pruned_count: int,
        _step: int,
        _ctx: AgentContext,
    ) -> None:
        micro_events.append(pruned_count)
        return None

    router2 = _build_router(handler)
    app2 = AgentRuntimeApp(
        llm=router2,
        compaction_config=CompactionConfig(
            enable_tier1_pruning=True,
            enable_tier2_summary=True,
            micro_compact_trigger_tokens=50,
            history_compact_trigger_tokens=50,
            soft_budget_ratio=0.001,
            mid_budget_ratio=0.002,
            keep_recent_tool_rounds=1,
            keep_recent_history_messages=2,
            overflow_hard_limit_tokens=100_000,
        ),
        loop_config=LoopConfig(on_micro_compacted=_on_micro),
    )
    app2.register_mode(ModeSpec(name="default", system_prompt="sys"))
    app2.register_tool(big_tool)
    frames2 = [f async for f in app2.run_turn(TurnInput(message="查数据"), user_id="u1")]
    assert frames2[-1].event == "done"
    assert len(micro_events) >= 1
    # 3. 验证私有模型 _resolve_window 既保留显式小窗（16K/32K）又不误缩默认 128K 模型
    from tidaltolabs.agent_core.kernel import ContextBudgetReconciler, TurnSpec, TurnState

    priv_router = LlmRouter(
        LlmKitConfig(
            providers={"p": ProviderConfig(id="p", base_url="http://mock.local/v1")},
            models={
                "p/priv16": ModelSpec(
                    id="p/priv16", provider="p", model_name="private-16k", kind="chat",
                    api="openai-completions", context_window=16_000,
                ),
                "p/priv32": ModelSpec(
                    id="p/priv32", provider="p", model_name="private-32k", kind="chat",
                    api="openai-completions", context_window=32_000,
                ),
                "p/privdef": ModelSpec(
                    id="p/privdef", provider="p", model_name="private-default", kind="chat",
                    api="openai-completions", context_window=128_000,
                ),
            },
            slots={
                "s16": SlotBinding(slot="s16", kind="chat", primary="p/priv16"),
                "s32": SlotBinding(slot="s32", kind="chat", primary="p/priv32"),
                "sdef": SlotBinding(slot="sdef", kind="chat", primary="p/privdef"),
            },
        ),
        options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))),
    )
    priv_app = AgentRuntimeApp(llm=priv_router)
    priv_mode = ModeSpec(name="default", system_prompt="sys")
    priv_app.register_mode(priv_mode)
    reconciler = ContextBudgetReconciler(priv_app.compaction)
    for slot_name, expected_win in (("s16", 16_000), ("s32", 32_000), ("sdef", 128_000)):
        st = TurnState(
            ctx=priv_app.create_context(user_id="u1", username="u1", mode="default"),
            mode=priv_mode,
            spec=TurnSpec(turn_input=TurnInput(message="hi"), mode=priv_mode, default_slot=slot_name),
            active_llm_slot=slot_name,
        )
        assert reconciler._resolve_window(st) == expected_win
    with priv_router.override_slot("sdef", "p/priv32"):
        st_ov = TurnState(
            ctx=priv_app.create_context(user_id="u1", username="u1", mode="default"),
            mode=priv_mode,
            spec=TurnSpec(turn_input=TurnInput(message="hi"), mode=priv_mode, default_slot="sdef"),
            active_llm_slot="sdef",
        )
        assert reconciler._resolve_window(st_ov) == 32_000

    # 即使第 2、3 轮工具返回继续追加新消息，真 HTTP 500 触发 llm_failed 熔断后全轮严格只尝试 1 次
    assert compactor_calls == 1


async def test_turn_finalize_summary_phase_exit_gate_sink_and_guard_signals() -> None:
    """验证 TurnFinalizeHook 收到目标终态 phase/transitions、ExitGate 事件沉降与 GuardRefuse 信号透传。"""
    recorded_summaries: list[TurnSummary] = []

    class _SignalHook:
        name = "sig"
        order = 10

        async def evaluate(
            self, _turn: TurnInput, _mode: ModeSpec, _ctx: AgentContext
        ) -> GuardVerdict:
            return GuardAllow(enriched_signals={"trace_tag": "from_first_guard"})

    class _RefuseHook:
        name = "refuse"
        order = 20

        async def evaluate(
            self, turn: TurnInput, _mode: ModeSpec, _ctx: AgentContext
        ) -> GuardVerdict:
            if "禁止" in turn.message:
                return GuardRefuse(
                    "BLOCKED",
                    "触发拦截",
                    enriched_signals={"guardSource": "safety"},
                )
            return GuardAllow()

    class _ExitSinkHook:
        name = "exit_sink"
        order = 10

        async def check_exit(
            self, draft_text: str, _mode: ModeSpec, ctx: AgentContext
        ) -> ExitVerdict:
            if ctx.event_sink is not None:
                await ctx.event_sink("evidence_meta", {"metadata": {"exitChecked": True}})
            return ExitAccept(final_text=draft_text)

    class _FinalizeRecorder:
        name = "fin"
        order = 10

        async def finalize_turn(
            self,
            summary: TurnSummary,
            _turn: TurnInput,
            _mode: ModeSpec,
            _ctx: AgentContext,
        ) -> TurnFinalizeOutcome:
            recorded_summaries.append(summary)
            return TurnFinalizeOutcome(telemetry_patch={"finalObservedPhase": summary.phase})

    def handler(_req: httpx.Request) -> httpx.Response:
        return _sse_response(
            [
                {"choices": [{"delta": {"content": "正常答复"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
        )

    router = _build_router(handler)
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="default", system_prompt="sys"))
    app.register_hook(_SignalHook())
    app.register_hook(_RefuseHook())
    app.register_hook(_ExitSinkHook())
    app.register_hook(_FinalizeRecorder())

    # 1. 正常执行：ExitGate 沉降事件可达流，FinalizeHook 观察到 terminal phase="done" 与 transitions
    frames_ok = [f async for f in app.run_turn(TurnInput(message="正常提问"), user_id="u1")]
    assert any(f.event == "evidence_meta" for f in frames_ok)
    assert recorded_summaries[-1].phase == "done"
    assert len(recorded_summaries[-1].transitions) >= 2
    done_telem = frames_ok[-1].payload.telemetry  # type: ignore[union-attr]
    assert isinstance(done_telem, dict)
    assert done_telem["finalObservedPhase"] == "done"
    assert done_telem["trace_tag"] == "from_first_guard"

    # 2. 拒答路径：保留前序 hook 的 enriched_signals 且合入 GuardRefuse 自身的 enriched_signals
    frames_refuse = [f async for f in app.run_turn(TurnInput(message="禁止内容"), user_id="u1")]
    refuse_telem = frames_refuse[-1].payload.telemetry  # type: ignore[union-attr]
    assert isinstance(refuse_telem, dict)
    assert refuse_telem["trace_tag"] == "from_first_guard"
    assert refuse_telem["guardSource"] == "safety"


async def test_subagent_cancel_inheritance_emit_phase_flag_and_hitl_revise_directive() -> None:
    """验证 SubagentRunner 继承取消信号与抑制 phase_changed，以及 HITL revise/cancel 自定义输入引导。"""
    seen_prompts: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_prompts.append(str(body["messages"][-1]["content"]))
        if body.get("stream"):
            return _sse_response(
                [
                    {"choices": [{"delta": {"content": "收到修订"}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                ]
            )
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "子代理完成"}}]},
        )

    router = _build_router(handler)
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="default", system_prompt="sys"))

    # 1. HITL revise + custom_input 引导进入模型提示词
    frames_rev = [
        f
        async for f in app.run_turn(
            TurnInput(
                message="调整条件",
                hitl_resolution=HitlResolution(
                    request_id="req_exp_1",
                    selected_option_id="revise",
                    approved=True,
                    action="revise",
                    custom_input="只保留近7天且排除测试门店",
                    payload={"limit": 500},
                ),
            ),
            user_id="u1",
        )
    ]
    assert frames_rev[-1].event == "done"
    assert "action=revise" in seen_prompts[-1]
    assert "只保留近7天且排除测试门店" in seen_prompts[-1]

    # 2. SubagentRunner 抑制 phase_changed 并自动兜底继承 parent_ctx.extras["_is_cancelled"]
    emitted: list[tuple[str, dict[str, Any]]] = []
    parent_ctx = app.create_context(user_id="u1", username="alice", mode="default")
    mode = app.get_mode("default")

    async def _cb(ev: str, data: dict[str, Any]) -> None:
        emitted.append((ev, data))

    runner_no_phase = SubagentRunner(
        app.registry,
        config=SubagentRunnerConfig(
            emit_phase_changed=False,
            prompt_catalog=DefaultZhPromptCatalog(),
        ),
    )
    res_ok = await runner_no_phase.run(
        SubagentSpec(title="测试子代理", goal="总结", system_prompt="sys"),
        mode,
        parent_ctx,
        parent_step_id="step_p1",
        event_callback=_cb,
    )
    assert res_ok.ok is True
    assert not any(ev == "phase_changed" for ev, _ in emitted)

    async def _always_cancelled() -> bool:
        return True

    parent_ctx.is_cancelled_fn = _always_cancelled
    res_cancel = await runner_no_phase.run(
        SubagentSpec(title="取消子代理", goal="总结", system_prompt="sys"),
        mode,
        parent_ctx,
        parent_step_id="step_p2",
        event_callback=_cb,
    )
    assert res_cancel.cancelled is True
    # P1-2: action="cancel" 强制 approved=False
    cancel_res = HitlResolution(request_id="req_cancel_1", action="cancel", approved=True)
    assert cancel_res.approved is False
    # P1-1: SubagentFrameProjector 透传 warn 状态不降级为 error
    from tidaltolabs.agent_protocol import build_sse_frame

    from tidaltolabs.agent_core.subagent import SubagentFrameProjector

    proj_events: list[tuple[str, dict[str, Any]]] = []

    async def _proj_cb(ev: str, data: dict[str, Any]) -> None:
        proj_events.append((ev, data))

    proj = SubagentFrameProjector(
        subagent_id="sa_w",
        subagent_title="子代理",
        parent_step_id="p_w",
        event_callback=_proj_cb,
    )
    await proj.handle_frame(build_sse_frame(1, "step_end", {"stepId": "st1", "status": "warn", "latencyMs": 10}))
    assert proj_events[-1][1]["status"] == "warn"
    assert isinstance(LlmContentBlock(type="text", text="ok"), LlmContentBlock)
