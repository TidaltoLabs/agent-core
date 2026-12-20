"""agent-core v1.0.0-beta.1 单元测试：水平触发内核、5 大 Reconciler、同构 Subagent、工具图谱、披露闭环与 Hooks。"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from tidaltolabs.agent_llm import (
    LlmKitConfig,
    LlmMessage,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RouterOptions,
    SlotBinding,
)
from tidaltolabs.agent_protocol import DonePayload, TransitionRecord

from tidaltolabs.agent_core import (
    AgentContext,
    AgentRuntimeApp,
    CompactionConfig,
    DecisionPipeline,
    DefaultZhPromptCatalog,
    FailurePolicy,
    GuardAllow,
    GuardRefuse,
    LoopConfig,
    ModeSpec,
    ToolCallRequest,
    ToolProceed,
    ToolResult,
    ToolRiskLevel,
    ToolShortCircuitErr,
    TurnInput,
    TurnSpec,
    TurnState,
    local_tool,
)
from tidaltolabs.agent_core.compaction import (
    BudgetAccount,
    apply_active_window_pruning,
    compaction_helped,
    decide_budget_tier,
)
from tidaltolabs.agent_core.disclosure import create_expand_tools_spec, create_search_tools_spec
from tidaltolabs.agent_core.hooks import TimeContextSuffixHook
from tidaltolabs.agent_core.policy import StandardRiskPolicy
from tidaltolabs.agent_core.reconcilers import RECONCILER_ORDER_CUSTOM_DEFAULT
from tidaltolabs.agent_core.state import ReconcileResult
from tidaltolabs.agent_core.tool_graph import annotate_tool_parameters, build_tool_graph, rank_tools
from tidaltolabs.agent_core.validation import SchemaRepairConfig, SchemaValidateAndRepairHook


def _make_sse_response(chunks: list[dict[str, Any]]) -> httpx.Response:
    lines = [f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]
    return httpx.Response(200, text="".join(lines), headers={"content-type": "text/event-stream"})


def _make_router(handler: Any) -> tuple[httpx.AsyncClient, LlmRouter]:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(
        LlmKitConfig(
            providers={"p": ProviderConfig(id="p", base_url="http://mock.local/v1")},
            models={"p/c": ModelSpec(id="p/c", provider="p", model_name="c", kind="chat", api="openai-completions")},
            slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/c")},
        ),
        options=RouterOptions(http_client=client),
    )
    return client, router


def test_tool_graph_and_budget_account() -> None:
    """验证 ToolGraph 确定性推导/参数提示/检索排序，以及 BudgetAccount 4 档预算与信息增益防空转。"""
    @local_tool(
        name="query_projects",
        description="分页查询全部项目列表",
        parameters_schema={"type": "object", "properties": {"keyword": {"type": "string"}}},
        domain="project",
        pack="project",
        result_scale="paged",
        risk_level=ToolRiskLevel.READ,
    )
    async def query_projects(_args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True)

    @local_tool(
        name="update_project",
        description="更新指定项目名称或负责人",
        parameters_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string", "description": "项目唯一标识"},
            },
            "required": ["project_id"],
        },
        domain="project",
        pack="project",
        risk_level=ToolRiskLevel.APPROVAL_REQUIRED,
    )
    async def update_project(_args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True)

    @local_tool(
        name="workday_check",
        description="判断日期是否为工作日",
        parameters_schema={"type": "object", "properties": {"date": {"type": "string"}}},
        domain="project",
        pack="project",
        result_scale="bounded",
        not_a_producer=True,
    )
    async def workday_check(_args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True)

    graph = build_tool_graph([query_projects, update_project, workday_check])
    assert graph.producers_of("project") == ("query_projects",)
    assert "update_project" in graph.neighbors("query_projects")["writes"]

    annotated = annotate_tool_parameters(update_project, graph)
    assert "query_projects" in annotated["properties"]["project_id"]["description"]
    # 原 schema 未被原地污染
    assert "query_projects" not in update_project.parameters_schema["properties"]["project_id"]["description"]

    ranked = rank_tools("更新项目", [workday_check, update_project, query_projects], graph, limit=3)
    assert ranked[0].name == "update_project"
    # 图邻域加权让 id 产出方 query_projects 紧跟其后
    assert "query_projects" in [s.name for s in ranked]

    # BudgetAccount 含 tools_tokens 常量偏移 + 4 档决定 + compaction_helped 防空转
    acc = BudgetAccount(messages_tokens=15_000, tools_tokens=5_000, window=40_000)
    assert acc.total == 20_000 and acc.ratio == 0.5
    assert BudgetAccount(messages_tokens=10, tools_tokens=0, window=0).ratio == 1.0
    assert decide_budget_tier(0.20) == 0
    assert decide_budget_tier(0.40) == 1
    assert decide_budget_tier(0.55) == 2
    assert decide_budget_tier(0.90) == 3
    assert compaction_helped(1000, 900) is True
    assert compaction_helped(1000, 980) is False

    # apply_active_window_pruning 收紧历史工具结果
    from tidaltolabs.agent_llm import LlmContentBlock

    msgs = [
        LlmMessage.text("system", "sys"),
        LlmMessage(role="assistant", blocks=(LlmContentBlock(type="tool_call", call_id="c1", name="t"),)),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="c1", name="t", content="A" * 500),),
        ),
        LlmMessage(role="assistant", blocks=(LlmContentBlock(type="tool_call", call_id="c2", name="t"),)),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="c2", name="t", content="B" * 500),),
        ),
        LlmMessage(role="assistant", blocks=(LlmContentBlock(type="tool_call", call_id="c3", name="t"),)),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="c3", name="t", content="C" * 500),),
        ),
    ]
    pruned, cnt = apply_active_window_pruning(
        msgs,
        keep_recent_tool_rounds=2,
        stub_threshold_chars=400,
        prompt_catalog=DefaultZhPromptCatalog(),
    )
    assert cnt == 1 and "已微压缩" in pruned[2].blocks[0].content
    pruned_en, cnt_en = apply_active_window_pruning(msgs, keep_recent_tool_rounds=2, stub_threshold_chars=400)
    assert cnt_en == 1 and "[micro-compacted" in pruned_en[2].blocks[0].content


async def test_progressive_disclosure_meta_tools_and_result_budget() -> None:
    """验证 ToolResultBudgetHook SHA-256 去重与 ProgressiveDisclosureHook + search/expand 元工具闭环。"""
    call_idx = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        body = json.loads(req.content.decode("utf-8"))
        tool_names = [t["function"]["name"] for t in (body.get("tools") or [])]
        if call_idx == 1:
            assert "query_secret_kpi" not in tool_names
            assert "search_tools" in tool_names
            return _make_sse_response(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_s",
                                            "function": {"name": "search_tools", "arguments": '{"query": "kpi"}'},
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            )
        if call_idx == 2:
            # search_tools 触发 ProgressiveDisclosureHook 自动解锁 query_secret_kpi 并刷新 tools
            assert "query_secret_kpi" in tool_names
            return _make_sse_response(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_k1",
                                            "function": {"name": "query_secret_kpi", "arguments": "{}"},
                                        },
                                        {
                                            "index": 1,
                                            "id": "call_k2",
                                            "function": {"name": "query_secret_kpi", "arguments": '{"round": 2}'},
                                        },
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            )
        return _make_sse_response(
            [
                {"choices": [{"delta": {"content": "已通过渐进式披露完成 KPI 查询。"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
        )

    client, router = _make_router(handler)
    app = AgentRuntimeApp(llm=router)
    mode = ModeSpec(name="default", system_prompt="sys")
    app.register_mode(mode)

    big_payload = "KPI_LINE\n" + ("数据行" * 260)

    @local_tool(
        name="query_secret_kpi",
        description="查询机密 KPI 指标",
        parameters_schema={"type": "object"},
        pack="kpi",
    )
    async def query_secret_kpi(_args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text=big_payload)

    app.register_tool(query_secret_kpi)
    app.register_progressive_disclosure(pack_descriptions={"kpi": "KPI 指标域"})

    ctx = app.create_context(user_id="u1", username="u1", mode="default", turn=TurnInput(message="查KPI"))
    ctx.active_packs = ["core"]

    transitions: list[TransitionRecord] = []

    class _Listener:
        async def on_transition(self, record: TransitionRecord, _state: TurnState) -> None:
            transitions.append(record)

    app.add_transition_listener(_Listener())

    frames = [f async for f in app.kernel.stream_turn(TurnInput(message="查KPI"), mode, ctx)]
    done_frame = [f for f in frames if f.event == "done"][-1]
    assert isinstance(done_frame.payload, DonePayload)
    telem = done_frame.payload.telemetry or {}
    assert telem["phase"] == "done"
    assert [t["toPhase"] for t in telem["transitions"]][-2:] == ["finalize", "done"]
    assert any(r.to_phase == "act_tools" for r in transitions)
    # 验证第二条重复大文本返回触发了 SHA-256 去重折叠
    assert len(ctx.seen_tool_result_hashes) == 1

    # 额外验证 expand_tool_access 与 search_tools 单独调用（显式绑定 mode_resolver；未绑定则 fail-closed）
    expand_spec = create_expand_tools_spec(
        app.registry,
        pack_descriptions={"kpi": "KPI"},
        mode_resolver=app.get_mode,
    )
    exp_res = await expand_spec.handler({"packs": ["kpi"]}, ctx)
    assert exp_res.ok and "query_secret_kpi" in exp_res.data["unlockedTools"]
    bad_exp = await expand_spec.handler({"packs": ["unknown"]}, ctx)
    assert not bad_exp.ok and bad_exp.error_code == "INVALID_TOOL_PACK"

    search_spec = create_search_tools_spec(app.registry, mode_resolver=app.get_mode)
    sr_res = await search_spec.handler({"query": "KPI"}, ctx)
    assert sr_res.ok and sr_res.data[0]["name"] == "query_secret_kpi"
    await app.aclose()
    await client.aclose()


async def test_time_context_hook_failure_policy_and_reconciler_tier3() -> None:
    """验证 TimeContextSuffixHook、DecisionPipeline failure_policy 及 Tier-3 降级。"""
    fixed_dt = datetime(2026, 12, 16, 9, 30, tzinfo=ZoneInfo("Asia/Shanghai"))  # 周三
    hook_zh = TimeContextSuffixHook(now_fn=lambda: fixed_dt, locale="zh")
    blk_zh = hook_zh.build_block()
    assert "今天：2026-12-16（周三）" in blk_zh
    assert "周一=2026-12-14" in blk_zh and "周日=2026-12-20" in blk_zh

    hook_en = TimeContextSuffixHook(now_fn=lambda: fixed_dt, locale="en")
    assert "Today: 2026-12-16 (Wed)" in hook_en.build_block()

    # 未显式指定 locale/prompt_catalog：独立构造默认英文中性
    hook_standalone = TimeContextSuffixHook(now_fn=lambda: fixed_dt)
    assert "Today: 2026-12-16 (Wed)" in hook_standalone.build_block()

    # 挂载到中文 prompt_catalog 控制平面后，挂载副本自动继承中文且原共享实例不被原地篡改
    zh_app = AgentRuntimeApp(prompt_catalog=DefaultZhPromptCatalog())
    hook_auto = TimeContextSuffixHook(now_fn=lambda: fixed_dt)
    zh_app.register_hook(hook_auto)
    bound_auto = zh_app.pipeline.turn_routers[-1]
    assert isinstance(bound_auto, TimeContextSuffixHook)
    assert "今天：2026-12-16（周三）" in bound_auto.build_block()
    assert "Today: 2026-12-16 (Wed)" in hook_auto.build_block()

    # 显式传 locale="en" 不被中文 app 覆盖
    hook_keep_en = TimeContextSuffixHook(now_fn=lambda: fixed_dt, locale="en")
    zh_app.register_hook(hook_keep_en)
    assert "Today: 2026-12-16 (Wed)" in hook_keep_en.build_block()

    # 显式传 prompt_catalog 不被中文 app 覆盖
    from tidaltolabs.agent_core import DefaultEnPromptCatalog

    hook_keep_cat = TimeContextSuffixHook(now_fn=lambda: fixed_dt, prompt_catalog=DefaultEnPromptCatalog())
    zh_app.register_hook(hook_keep_cat)
    assert "Today: 2026-12-16 (Wed)" in hook_keep_cat.build_block()

    # DecisionPipeline failure_policy 隔离测试
    pipeline = DecisionPipeline()

    class _OpenGuard:
        order = 10
        failure_policy = "fail_open"

        async def evaluate(self, _t: Any, _m: Any, _c: Any) -> Any:
            raise RuntimeError("boom open")

    class _ClosedGuard:
        order = 20
        failure_policy = "fail_closed"

        async def evaluate(self, _t: Any, _m: Any, _c: Any) -> Any:
            raise RuntimeError("boom closed")

    class _OpenBeforeTool:
        order = 10
        failure_policy = "fail_open"

        async def before_tool(self, _c: Any, _s: Any, _m: Any, _x: Any) -> Any:
            raise RuntimeError("open before")

    class _ClosedBeforeTool:
        order = 20
        failure_policy = "fail_closed"

        async def before_tool(self, _c: Any, _s: Any, _m: Any, _x: Any) -> Any:
            raise RuntimeError("closed before")

    client, router = _make_router(lambda _r: httpx.Response(500))
    ctx = AgentContext(user_id=1, username="u", mode="m", principal=None, conversation_uid="c", run_id="r", llm=router)
    mode = ModeSpec(name="m", system_prompt="sys")

    pipeline.register(_OpenGuard())
    v_open = await pipeline.run_pre_turn_guards(TurnInput(message="hi"), mode, ctx)
    assert isinstance(v_open, GuardAllow)

    pipeline.register(_ClosedGuard())
    v_closed = await pipeline.run_pre_turn_guards(TurnInput(message="hi"), mode, ctx)
    assert isinstance(v_closed, GuardRefuse) and v_closed.error_code == "HOOK_GUARD_ERROR"

    pipeline.register(_OpenBeforeTool())
    b_open = await pipeline.run_before_tool(ToolCallRequest("1", "t"), None, mode, ctx)
    assert isinstance(b_open, ToolProceed)

    pipeline.register(_ClosedBeforeTool())
    b_closed = await pipeline.run_before_tool(ToolCallRequest("1", "t"), None, mode, ctx)
    assert isinstance(b_closed, ToolShortCircuitErr) and b_closed.error_code == "HOOK_BEFORE_TOOL_ERROR"

    # ReconcileLoopKernel：Tier-3 预算触顶诚实降级（自动 stripped tools=[]）与自定义 StateReconciler
    seen_tools_len: list[int] = []

    def handler_tier3(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_tools_len.append(len(body.get("tools") or []))
        return _make_sse_response(
            [
                {"choices": [{"delta": {"content": "降级无工具直接作答。"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
        )

    c3, r3 = _make_router(handler_tier3)
    app3 = AgentRuntimeApp(
        llm=r3,
        compaction_config=CompactionConfig(
            soft_budget_ratio=0.3,
            mid_budget_ratio=0.5,
            hard_budget_ratio=0.8,
            default_context_window=100,
        ),
        loop_config=LoopConfig(enable_thinking=False),
    )
    app3.register_mode(ModeSpec(name="default", system_prompt="sys"))

    @local_tool(name="heavy_tool", description="这是一个工具" * 20, parameters_schema={"type": "object"})
    async def heavy_tool(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True)

    app3.register_tool(heavy_tool)
    reconciler_called = False

    class _CustomReconciler:
        name = "custom_check"
        order = 60
        failure_policy: FailurePolicy = "fail_open"

        async def reconcile(self, state: TurnState) -> ReconcileResult | None:
            nonlocal reconciler_called
            reconciler_called = True
            assert state.compaction.budget_tier == 3
            return ReconcileResult(changed=True, reason="custom_checked")

    app3.register_reconciler(_CustomReconciler())
    ctx3 = app3.create_context(user_id=1, username="u", mode="default")
    frames3 = [
        f
        async for f in app3.kernel.stream_spec(
            TurnSpec(turn_input=TurnInput(message="极长输入" * 50), mode=app3.get_mode("default"), context_window=100),
            ctx3,
        )
    ]
    assert reconciler_called is True
    assert seen_tools_len == [0]  # 档位 3 诚实剥离 tools=[]
    assert [f.event for f in frames3][-1] == "done"
    await app3.aclose()
    await c3.aclose()
    await client.aclose()


async def test_validation_and_egress_with_post_validator() -> None:
    """补充验证异步 post_repair_validator 与 SchemaValidateAndRepairHook / ProgressiveDisclosureHook 直接调用。"""
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        args = '{"x": -1}' if calls == 1 else '{"x": 10}'
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {"name": "submit_corrected_arguments", "arguments": args},
                                }
                            ],
                        },
                    }
                ]
            },
        )

    client, router = _make_router(handler)

    async def _post_val(_c: Any, cand: dict[str, Any], _s: Any, _x: Any) -> str | None:
        return "x 必须 > 0" if int(cand.get("x", 0)) <= 0 else None

    hook = SchemaValidateAndRepairHook(SchemaRepairConfig(max_attempts=2), post_repair_validator=_post_val)
    spec = await create_simple_tool()
    ctx = AgentContext(user_id=1, username="u", mode="m", principal=None, conversation_uid="c", run_id="r", llm=router)
    mode = ModeSpec(name="m", system_prompt="sys", risk_policy=StandardRiskPolicy())
    verdict = await hook.before_tool(ToolCallRequest("1", "t", {}), spec, mode, ctx)
    assert isinstance(verdict, ToolProceed) and verdict.override_args == {"x": 10}
    await client.aclose()


async def create_simple_tool() -> Any:
    @local_tool(
        name="t",
        description="t",
        parameters_schema={"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
        risk_level=ToolRiskLevel.READ,
    )
    async def _t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True)

    return _t


async def test_m13_requeue_ephemeral_tail_dispatch_store_and_security_hardening() -> None:
    """验证 M13：requeue 二趟收敛、ephemeral 尾注零残留、DispatchPayloadStore 与安全脱敏。"""
    from tidaltolabs.agent_core import (
        InMemoryDispatchPayloadStore,
        SubagentRunner,
        SubagentSpec,
        ToolAuditEvent,
    )
    from tidaltolabs.agent_core.tool_batch import ToolBatchExecutor

    seen_prompts_per_call: list[list[str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_prompts_per_call.append([str(m.get("content") or "") for m in body.get("messages", [])])
        if len(seen_prompts_per_call) == 1:
            return _make_sse_response(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "tc_1",
                                            "type": "function",
                                            "function": {"name": "read_only_a", "arguments": "{}"},
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                ]
            )
        return _make_sse_response(
            [
                {"choices": [{"delta": {"content": "已收口总结。"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
        )

    client, router = _make_router(handler)
    app = AgentRuntimeApp(
        llm=router,
        loop_config=LoopConfig(
            enable_thinking=False,
            budget_nudge_remaining_steps=1,
            budget_nudge_steps=(1,),
        ),
    )
    mode = ModeSpec(
        name="strict",
        system_prompt="sys",
        default_max_steps=2,
        allow_subagent=False,
        context_window_budget=64_000,
    )
    app.register_mode(mode)

    @local_tool(name="read_only_a", description="只读A", parameters_schema={"type": "object"}, pack="extra")
    async def _ra(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="data_a")

    app.register_tool(_ra)

    # 1. StateReconciler requeue 二趟收敛：order=35 解锁 pack="extra" 后触发二趟，使 order=20 立刻刷新工具
    reconcile_passes = 0

    class _UnlockReconciler:
        name = "dynamic_unlock"
        order = RECONCILER_ORDER_CUSTOM_DEFAULT
        failure_policy: FailurePolicy = "fail_open"

        async def reconcile(self, state: TurnState) -> ReconcileResult | None:
            nonlocal reconcile_passes
            reconcile_passes += 1
            if state.ctx.active_packs != ["core", "extra"]:
                state.ctx.active_packs = ["core", "extra"]
                return ReconcileResult(changed=True, reason="unlock_extra", requeue=True)
            return None

    app.register_reconciler(_UnlockReconciler())
    ctx = app.create_context(user_id=1, username="u1", mode="strict", turn=TurnInput(message="查数据"))
    ctx.active_packs = ["core"]

    frames = [
        f
        async for f in app.kernel.stream_spec(
            TurnSpec(turn_input=TurnInput(message="查数据"), mode=mode, max_steps=2),
            ctx,
        )
    ]
    assert frames[-1].event == "done"
    assert reconcile_passes >= 2
    assert ctx.usage.executed_tool_steps == 1
    assert "extra" in (ctx.active_packs or [])
    # 第 2 步注入了英文中性 ephemeral 预算尾注，且未落入持久历史
    assert any("Budget notice" in s for s in seen_prompts_per_call[1])

    # 2. allow_subagent=False 硬拦截
    sub_runner = SubagentRunner(registry=app.registry, kernel=app.kernel)
    denied = await sub_runner.run(SubagentSpec(title="s", goal="g"), mode, ctx)
    assert denied.ok is False and denied.error_code == "SUBAGENT_FORBIDDEN" and "disabled" in denied.summary

    # 3. InMemoryDispatchPayloadStore TTL 与 pop 一次性消费
    store = InMemoryDispatchPayloadStore(max_entries=2, default_ttl_seconds=1)
    await store.stash("t1", {"secret": "s1"}, ttl_seconds=60)
    await store.stash("t2", {"secret": "s2"}, ttl_seconds=60)
    await store.stash("t3", {"secret": "s3"}, ttl_seconds=60)
    assert await store.pop("t1") is None
    assert await store.pop("t2") == {"secret": "s2"}
    assert await store.pop("t2") is None

    # 4. ToolBatchExecutor 短路审计经 TextSanitizer 脱敏
    recorded_audits: list[ToolAuditEvent] = []

    async def _cap_audit(ev: ToolAuditEvent, _ctx: AgentContext) -> None:
        recorded_audits.append(ev)

    app.registry.add_audit_listener(_cap_audit, key="cap_short_circuit")
    batch = ToolBatchExecutor(registry=app.registry, pipeline=app.pipeline, compaction=app.compaction)
    from tidaltolabs.agent_llm import ToolCall

    await batch._emit_short_circuit_audit(
        tc=ToolCall(id="c1", name="secret_tool", arguments={}),
        norm_args={"api_key": "sk-secret-value-123456"},
        spec=None,
        step_id="s1",
        t0=0.0,
        ctx=ctx,
        status="blocked",
        ok=False,
    )
    assert recorded_audits and "sk-secret-value" not in str(recorded_audits[-1].args_summary)
    await client.aclose()
