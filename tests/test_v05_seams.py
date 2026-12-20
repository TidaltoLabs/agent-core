"""agent-core 0.5.0 并发分组限流、后置消歧/自愈重试接缝、custom_artifact 与全路径结构化审计测试。"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from tidaltolabs.agent_llm import LlmKitConfig, LlmRouter, ModelSpec, ProviderConfig, RouterOptions, SlotBinding
from tidaltolabs.agent_protocol import HitlOption, HitlRequestPayload

from tidaltolabs.agent_core import (
    AfterToolOutcome,
    AgentContext,
    AgentRuntimeApp,
    LoopConfig,
    ModeSpec,
    RoleBasedAccessPolicy,
    ToolAuditEvent,
    ToolCallRequest,
    ToolPolicyError,
    ToolRegistry,
    ToolResult,
    ToolRiskLevel,
    TurnInput,
    local_tool,
)
from tidaltolabs.agent_core.policy import StandardRiskPolicy


async def test_concurrency_group_limits_serialize_db_tools_and_parallelize_others() -> None:
    """验证 concurrency_limits={"db_session": 1} 在同批并发工具内精准串行共享连接组、并发其他工具。"""
    db_active = 0
    db_max_concurrent = 0
    all_active = 0
    all_max_concurrent = 0

    @local_tool(name="db_q1", description="查表1", parameters_schema={}, concurrency_group="db_session")
    async def db_q1(args: dict[str, object], ctx: AgentContext) -> ToolResult:
        nonlocal db_active, db_max_concurrent, all_active, all_max_concurrent
        db_active += 1
        all_active += 1
        db_max_concurrent = max(db_max_concurrent, db_active)
        all_max_concurrent = max(all_max_concurrent, all_active)
        await asyncio.sleep(0.03)
        all_active -= 1
        db_active -= 1
        return ToolResult(ok=True, text="db1")

    @local_tool(name="db_q2", description="查表2", parameters_schema={}, concurrency_group="db_session")
    async def db_q2(args: dict[str, object], ctx: AgentContext) -> ToolResult:
        nonlocal db_active, db_max_concurrent, all_active, all_max_concurrent
        db_active += 1
        all_active += 1
        db_max_concurrent = max(db_max_concurrent, db_active)
        all_max_concurrent = max(all_max_concurrent, all_active)
        await asyncio.sleep(0.03)
        all_active -= 1
        db_active -= 1
        return ToolResult(ok=True, text="db2")

    @local_tool(name="mcp_lookup", description="外部MCP查询", parameters_schema={}, concurrency_group="mcp")
    async def mcp_lookup(args: dict[str, object], ctx: AgentContext) -> ToolResult:
        nonlocal all_active, all_max_concurrent
        all_active += 1
        all_max_concurrent = max(all_max_concurrent, all_active)
        await ctx.emit_custom_artifact(
            artifact_id="cv_1",
            artifact_type="canvas",
            title="结构草图",
            data={"nodes": 3},
        )
        await asyncio.sleep(0.03)
        all_active -= 1
        return ToolResult(ok=True, text="mcp_ok")

    turn_idx = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal turn_idx
        turn_idx += 1
        if turn_idx == 1:
            chunks: list[dict[str, object]] = [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "c1", "function": {"name": "db_q1", "arguments": "{}"}},
                                    {"index": 1, "id": "c2", "function": {"name": "db_q2", "arguments": "{}"}},
                                    {"index": 2, "id": "c3", "function": {"name": "mcp_lookup", "arguments": "{}"}},
                                ]
                            }
                        }
                    ]
                }
            ]
        else:
            chunks = [{"choices": [{"delta": {"content": "三路完成"}}]}]
        body = "\n".join(f"data: {json.dumps(c, ensure_ascii=False)}\n" for c in chunks) + "\ndata: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(
        LlmKitConfig(
            providers={"p": ProviderConfig(id="p", base_url="http://llm.local/v1")},
            models={"p/m": ModelSpec(id="p/m", provider="p", model_name="m", kind="chat", api="openai-completions")},
            slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
        ),
        options=RouterOptions(http_client=client),
    )
    app = AgentRuntimeApp(
        llm=router,
        loop_config=LoopConfig(concurrency_limits={"db_session": 1, "mcp": 4}, max_parallel_tools=8),
    )
    app.register_mode(ModeSpec(name="default", system_prompt="sys", risk_policy=StandardRiskPolicy()))
    app.register_tool(db_q1)
    app.register_tool(db_q2)
    app.register_tool(mcp_lookup)

    frames = [f async for f in app.run_turn(TurnInput(message="同时查库和MCP"))]
    assert db_max_concurrent == 1  # 同属 db_session 的两把工具严格排队，避免共用 AsyncSession 冲突
    assert all_max_concurrent == 2  # db_session 与 mcp 仍同批并发执行
    assert any(f.event == "custom_artifact" and f.payload.artifact_id == "cv_1" for f in frames)  # type: ignore[union-attr]
    await client.aclose()


async def test_after_tool_retry_warn_masked_and_post_hitl_pause() -> None:
    """验证 AfterToolOutcome 的 step_retries、warn 状态、masked 与工具后触发 disambiguation_required。"""

    @local_tool(name="resolve_org", description="解析组织", parameters_schema={})
    async def resolve_org(args: dict[str, object], ctx: AgentContext) -> ToolResult:
        return ToolResult(
            ok=True,
            text="候选两个单位",
            summary={"brief": "匹配到 2 个候选单位"},
            data={"candidates": ["一厂", "二厂"]},
        )

    class DisambigHook:
        order = 20

        async def after_tool(
            self,
            call: ToolCallRequest,
            result: ToolResult,
            spec: object,
            mode: ModeSpec,
            ctx: AgentContext,
        ) -> AfterToolOutcome:
            return AfterToolOutcome(
                observation_text=result.text,
                step_retries=[
                    {
                        "attempt": 1,
                        "maxAttempts": 2,
                        "reasonCode": "FUZZY_MATCH",
                        "reasonText": "模糊重匹配成功",
                        "fixHint": "按别名索引",
                    }
                ],
                step_status_override="warn",
                result_summary={"candidateCount": 2},
                masked=True,
                pause_hitl=HitlRequestPayload(
                    request_id="req_disambig_1",
                    kind="disambiguation",
                    prompt="请选择具体采油厂",
                    entity_type="org",
                    options=[HitlOption(id="org_1", label="一厂"), HitlOption(id="org_2", label="二厂")],
                ),
                pause_finish_reason="disambiguation_required",
            )

    def handler(req: httpx.Request) -> httpx.Response:
        tc_delta = {"index": 0, "id": "c1", "function": {"name": "resolve_org", "arguments": "{}"}}
        chunk = {"choices": [{"delta": {"tool_calls": [tc_delta]}}]}
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"data: {json.dumps(chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n",
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(
        LlmKitConfig(
            providers={"p": ProviderConfig(id="p", base_url="http://llm.local/v1")},
            models={"p/m": ModelSpec(id="p/m", provider="p", model_name="m", kind="chat", api="openai-completions")},
            slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
        ),
        options=RouterOptions(http_client=client),
    )
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="default", system_prompt="sys", risk_policy=StandardRiskPolicy()))
    app.register_tool(resolve_org)
    app.register_hook(DisambigHook())

    frames = [f async for f in app.run_turn(TurnInput(message="查采油厂数据"))]
    events = [f.event for f in frames]
    assert [ev for ev in events if ev != "phase_changed"] == [
        "run_started",
        "step_start",
        "step_retry",
        "step_end",
        "hitl_request",
        "done",
    ]
    assert [f.payload.to_phase for f in frames if f.event == "phase_changed"] == [  # type: ignore[union-attr]
        "route",
        "reconcile",
        "call_llm",
        "act_tools",
        "finalize",
        "parked_hitl",
    ]
    step_end = [f.payload for f in frames if f.event == "step_end"][0]
    assert step_end.status == "warn"  # type: ignore[union-attr]
    assert step_end.masked is True  # type: ignore[union-attr]
    assert step_end.result_summary == {"candidateCount": 2}  # type: ignore[union-attr]
    assert frames[-1].payload.finish_reason == "disambiguation_required"  # type: ignore[union-attr]
    await client.aclose()


async def test_tool_registry_full_path_structured_audit_listeners() -> None:
    """验证 ToolRegistry 在未找到/跨模式越权/角色拒绝/正常执行全路径触发脱敏 ToolAuditEvent。"""
    recorded: list[ToolAuditEvent] = []

    async def listener(ev: ToolAuditEvent, ctx: AgentContext) -> None:
        recorded.append(ev)

    reg = ToolRegistry()
    reg.add_audit_listener(listener)

    @local_tool(
        name="ops_tool",
        description="运维专用",
        parameters_schema={},
        modes={"ops"},
        risk_level=ToolRiskLevel.APPROVAL_REQUIRED,
        allowed_roles={"ops_admin"},
        pack="ops",
    )
    async def ops_tool(args: dict[str, object], ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True, summary={"masked": True})

    reg.register(ops_tool)

    data_mode = ModeSpec(name="data", system_prompt="data", risk_policy=StandardRiskPolicy())
    ops_mode = ModeSpec(
        name="ops",
        system_prompt="ops",
        risk_policy=StandardRiskPolicy(),
        access_policy=RoleBasedAccessPolicy(allowed_roles=frozenset({"ops_admin"})),
    )

    dummy_llm = LlmRouter(
        LlmKitConfig(
            providers={"p": ProviderConfig(id="p", base_url="http://llm.local/v1")},
            models={"p/m": ModelSpec(id="p/m", provider="p", model_name="m", kind="chat", api="openai-completions")},
            slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
        )
    )
    ctx_guest = AgentContext(
        user_id=10,
        username="guest",
        mode="ops",
        principal={"roles": ["viewer"]},
        conversation_uid="c1",
        run_id="r1",
        llm=dummy_llm,
        current_step_id="step_1",
        parent_step_id="parent_0",
        subagent_id="sub_a",
    )

    # 1. TOOL_NOT_FOUND
    r1 = await reg.dispatch("ghost_tool", {"apiKey": "sk-1234567890abcdef"}, data_mode, ctx_guest)
    assert not r1.ok and r1.error_code == "TOOL_NOT_FOUND"
    assert recorded[-1].status == "blocked"
    assert recorded[-1].reject_reason == "TOOL_NOT_FOUND"
    assert recorded[-1].args_summary["apiKey"] == "***"

    # 2. CROSS_MODE_TOOL_FORBIDDEN（先写审计再抛异常）
    with pytest.raises(ToolPolicyError):
        await reg.dispatch("ops_tool", {}, data_mode, ctx_guest)
    assert recorded[-1].status == "blocked"
    assert recorded[-1].reject_reason == "CROSS_MODE_TOOL_FORBIDDEN"

    # 3. TOOL_ACCESS_DENIED
    r3 = await reg.dispatch("ops_tool", {}, ops_mode, ctx_guest)
    assert not r3.ok and r3.error_code == "TOOL_ACCESS_DENIED"
    assert recorded[-1].reject_reason == "TOOL_ACCESS_DENIED"
    assert recorded[-1].parent_step_id == "parent_0"
    assert recorded[-1].subagent_id == "sub_a"

    # 4. 移除监听器后不再接收
    reg.remove_audit_listener(listener)
    prev_len = len(recorded)
    await reg.dispatch("ghost_tool", {}, data_mode, ctx_guest)
    assert len(recorded) == prev_len
