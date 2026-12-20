"""SubagentRunner（深度=1、ToolPack 瘦身）与 Capability 插件装配单元测试。"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from tidaltolabs.agent_llm import (
    LlmKitConfig,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RouterOptions,
    SlotBinding,
)
from tidaltolabs.agent_llm.adapters.systemone import register_systemone_adapter

from tidaltolabs.agent_core import (
    AgentRuntimeApp,
    ArtifactResult,
    DefaultZhPromptCatalog,
    ModeSpec,
    SubagentSpec,
    ToolResult,
    local_tool,
)


async def test_subagent_depth_lock_and_system1_pack_routing() -> None:
    """验证 Subagent 物理剔除委派工具、通过 System 1 精简 ToolPack 及父子事件透传。"""
    seen_tools_in_chat: list[list[str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "sys1.local" and req.url.path == "/v1/systemone":
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "pack::metrics": {"noul": 0.91, "confidence": 0.91},
                        "pack::logs": {"noul": 0.05, "confidence": 0.95},
                    }
                },
            )
        body = json.loads(req.content.decode("utf-8"))
        seen_tools_in_chat.append([t["function"]["name"] for t in body.get("tools") or []])
        if len(seen_tools_in_chat) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [{"id": "sc1", "function": {"name": "query_metrics", "arguments": "{}"}}],
                            },
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "指标均值 88%"}}]},
        )

    @local_tool(name="query_metrics", description="查指标", parameters_schema={"type": "object"}, pack="metrics")
    async def query_metrics(args: dict[str, object], ctx: object) -> ToolResult:
        return ToolResult(ok=True, text="88%")

    @local_tool(name="search_logs", description="查日志", parameters_schema={"type": "object"}, pack="logs")
    async def search_logs(args: dict[str, object], ctx: object) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    @local_tool(name="delegate_subtask", description="委派", parameters_schema={"type": "object"}, pack="core")
    async def delegate_subtask(args: dict[str, object], ctx: object) -> ToolResult:
        return ToolResult(ok=True)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(
        LlmKitConfig(
            providers={
                "p": ProviderConfig(id="p", base_url="http://llm.local/v1"),
                "d": ProviderConfig(id="d", base_url="http://sys1.local"),
            },
            models={
                "p/chat": ModelSpec(id="p/chat", provider="p", model_name="c", kind="chat", api="openai-completions"),
                "d/sys1": ModelSpec(
                    id="d/sys1",
                    provider="d",
                    model_name="systemone",
                    kind="decision",
                    api="systemone",
                ),
            },
            slots={
                "chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/chat"),
                "chat.subagent": SlotBinding(slot="chat.subagent", kind="chat", primary="p/chat"),
                "decision.router": SlotBinding(
                    slot="decision.router",
                    kind="decision",
                    primary="d/sys1",
                    fail_open=True,
                ),
            },
        ),
        options=RouterOptions(http_client=client),
    )
    register_systemone_adapter(router)

    app = AgentRuntimeApp(llm=router, prompt_catalog=DefaultZhPromptCatalog())
    mode = ModeSpec(name="default", system_prompt="sys")
    app.register_mode(mode)
    app.register_tool(query_metrics)
    app.register_tool(search_logs)
    app.register_tool(delegate_subtask)

    emitted: list[tuple[str, dict[str, object]]] = []

    async def on_sub_ev(ev_name: str, payload: dict[str, object]) -> None:
        emitted.append((ev_name, payload))

    ctx = app.create_context(user_id=1, username="u1", mode="default")
    res = await app.subagent_runner.run(
        SubagentSpec(
            title="指标专项调研",
            goal="统计可用率指标",
            pack_descriptions={"metrics": "业务指标查询", "logs": "系统日志检索"},
        ),
        mode,
        ctx,
        parent_step_id="pstep_1",
        event_callback=on_sub_ev,
    )
    assert res.ok and res.routing_mode == "system1_packed"
    assert res.routed_packs == ("metrics",)
    assert seen_tools_in_chat[0] == ["query_metrics"]  # search_logs 与 delegate_subtask 均被裁剪/隔离
    sub_steps = [e for e in emitted if e[0] == "subagent_step"]
    phase_evs = [e for e in emitted if e[0] == "phase_changed"]
    assert len(sub_steps) == 2 and all(e[1].get("isSubagent") is True for e in phase_evs) and len(phase_evs) > 0
    assert res.summary == "指标均值 88%"

    # 深度已=1时拒绝再次派生
    ctx.depth = 1
    blocked = await app.subagent_runner.run(SubagentSpec(title="nested", goal="g"), mode, ctx)
    assert blocked.ok is False
    await client.aclose()


async def test_capability_install_idempotent() -> None:
    """验证 Capability 幂等装配工具、执行器与 Hook。"""
    class DemoExecutor:
        task_kind = "demo_job"

        async def run(self, task_uid: str, payload: dict[str, object], ctx: object, progress: object) -> ArtifactResult:
            return ArtifactResult(filename="a.txt", mime_type="text/plain", content=b"ok")

    class DemoCapability:
        name = "demo_cap"
        version = "0.1.0"

        def install(self, app: AgentRuntimeApp) -> None:
            app.register_executor(DemoExecutor())

    app = AgentRuntimeApp(llm=LlmRouter(LlmKitConfig()))
    app.register_capability(DemoCapability())
    app.register_capability(DemoCapability())
    assert app.get_executor("demo_job") is not None
    await app.aclose()


def _make_seamless_router_config() -> LlmKitConfig:
    return LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="http://mock.local/v1")},
        models={"p/c": ModelSpec(id="p/c", provider="p", model_name="c", kind="chat", api="openai-completions")},
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/c")},
    )


def _make_seamless_mock_handler(seen_last_user_texts: list[str]) -> object:
    chat_step = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal chat_step
        body = json.loads(req.content.decode("utf-8"))
        # 仅在流式主循环请求（stream=True）中计数
        if body.get("stream"):
            chat_step += 1
            seen_last_user_texts.append(str(body["messages"][-1]["content"]))
            if chat_step == 1:
                chunks = [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_sub",
                                            "function": {
                                                "name": "delegate_subtask",
                                                "arguments": '{"title":"并行调研","goal":"查指标并出图"}',
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            elif chat_step == 2:
                chunks = [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_chart",
                                            "function": {"name": "emit_chart_once", "arguments": "{}"},
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            elif chat_step in {3, 4, 5}:
                chunks = [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_danger",
                                            "function": {"name": "danger_write", "arguments": "{}"},
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    }
                ]
            else:
                chunks = [
                    {"choices": [{"delta": {"content": "审批后已完成全部动作。"}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                ]
            lines = [f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]
            return httpx.Response(200, text="".join(lines), headers={"content-type": "text/event-stream"})

        # Subagent 非流式请求
        if len([m for m in body["messages"] if m["role"] == "tool"]) == 0:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [{"id": "s1", "function": {"name": "sub_metric", "arguments": "{}"}}],
                            },
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "子代理结论"}}]})

    return handler


def test_seamless_overflow_guard_preserves_call_id() -> None:
    """回归验证 S-02：enforce_overflow_guard 保留 tool_result 的 call_id 与 name。"""
    from tidaltolabs.agent_llm import LlmContentBlock, LlmMessage

    import tidaltolabs.agent_core as pkg
    from tidaltolabs.agent_core import CompactionConfig, ContextGovernance

    assert pkg.__version__ == "1.1.0rc3"

    # 验证 enforce_overflow_guard 保留 tool_result 的 call_id 与 name (S-02)
    gov = ContextGovernance(CompactionConfig(overflow_hard_limit_tokens=100))
    msgs = [
        LlmMessage.text("system", "sys"),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="call_keep_1", name="q", content="X" * 200),),
        ),
        LlmMessage.text("user", "next"),
        LlmMessage.text("assistant", "ok"),
    ]
    trimmed_msgs, trimmed_flag = gov.enforce_overflow_guard(msgs)
    assert trimmed_flag is True
    tool_blk = trimmed_msgs[1].blocks[0]
    assert tool_blk.type == "tool_result" and tool_blk.call_id == "call_keep_1" and tool_blk.name == "q"


async def test_seamless_extra_events_hitl_and_realtime_subagent() -> None:
    """回归验证 S-01/S-03/S-04 修复：extra_events 去重、HITL 参数哈希核销、实时 subagent_step 流与协作取消。"""
    from tidaltolabs.agent_core import (
        HitlResolution,
        RiskApprovalBeforeToolHook,
        ToolRiskLevel,
        TurnInput,
        WorkingMemoryToolHook,
    )
    from tidaltolabs.agent_core.context import compute_tool_args_hash
    from tidaltolabs.agent_core.policy import StandardRiskPolicy

    seen_last_user_texts: list[str] = []
    handler = _make_seamless_mock_handler(seen_last_user_texts)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]
    router = LlmRouter(_make_seamless_router_config(), options=RouterOptions(http_client=client))
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="default", system_prompt="sys", risk_policy=StandardRiskPolicy()))
    app.register_hook(RiskApprovalBeforeToolHook())
    app.register_hook(WorkingMemoryToolHook())

    @local_tool(name="sub_metric", description="子代理工具", parameters_schema={"type": "object"})
    async def sub_metric(args: dict[str, object], ctx: object) -> ToolResult:
        _ = (args, ctx)
        return ToolResult(ok=True, text="指标=99")

    @local_tool(name="emit_chart_once", description="发一张图表", parameters_schema={"type": "object"})
    async def emit_chart_once(args: dict[str, object], ctx: object) -> ToolResult:
        _ = (args, ctx)
        return ToolResult(
            ok=True,
            text="图表已生成",
            extra_events=[
                {
                    "event": "chart",
                    "data": {"chartId": "c1", "chartType": "bar", "title": "图表", "option": {}},
                }
            ],
        )

    @local_tool(
        name="danger_write",
        description="高风险操作",
        parameters_schema={"type": "object"},
        risk_level=ToolRiskLevel.APPROVAL_REQUIRED,
    )
    async def danger_write(args: dict[str, object], ctx: object) -> ToolResult:
        _ = (args, ctx)
        return ToolResult(ok=True, text="已落库写入")

    app.register_tool(sub_metric)
    app.register_tool(emit_chart_once)
    app.register_tool(danger_write)
    app.register_subagent_tool()

    frames1 = [f async for f in app.run_turn(TurnInput(message="执行全流程"), user_id="u1")]
    ev_names = [f.event for f in frames1]
    assert ev_names.count("chart") == 1  # S-01: 严格只发 1 次，不可翻倍
    assert "subagent_step" in ev_names   # S-04: 主流内实时出现 subagent_step
    assert "hitl_request" in ev_names

    # 负向：仅传 approval_ 前缀 request_id 不得再绕过审批（S-03 已升级为 P0-3 参数哈希强绑定）
    wildcard_frames = [
        f
        async for f in app.run_turn(
            TurnInput(
                message="尝试通配符绕过",
                hitl_resolution=HitlResolution(
                    request_id="approval_call_danger",
                    selected_option_id="approve",
                    approved=True,
                ),
            ),
            user_id="u1",
        )
    ]
    assert any(f.event == "hitl_request" for f in wildcard_frames)
    assert wildcard_frames[-1].payload.finish_reason == "hitl_paused"  # type: ignore[union-attr]

    # 正向：精确传 toolName + argumentsHash 应放行执行
    frames2 = [
        f
        async for f in app.run_turn(
            TurnInput(
                message="批准继续",
                hitl_resolution=HitlResolution(
                    request_id="approval_call_danger",
                    selected_option_id="approve",
                    approved=True,
                    payload={
                        "toolName": "danger_write",
                        "argumentsHash": compute_tool_args_hash("danger_write", {}),
                    },
                ),
            ),
            user_id="u1",
        )
    ]
    assert any(f.event == "step_end" and getattr(f.payload, "status", "") == "ok" for f in frames2)
    assert "HITL Confirmation Receipt" in seen_last_user_texts[-2]

    # 验证 Subagent 协作取消与空结果优雅返回
    cancelled_ctx = app.create_context(user_id=1, username="u1", mode="default")

    async def _always_cancel() -> bool:
        return True

    cancelled_res = await app.subagent_runner.run(
        SubagentSpec(title="取消测试", goal="g"),
        app.get_mode("default"),
        cancelled_ctx,
        is_cancelled=_always_cancel,
    )
    assert cancelled_res.ok is False and cancelled_res.cancelled is True
    await app.aclose()


async def test_polymorphic_subtask_dispatcher_unique_step_ids() -> None:
    """验证 PolymorphicSubtaskDispatcher 自定义处理器与多工具同轮 step_id 唯一性（含 _tc_idx）。"""
    from tidaltolabs.agent_core import SubagentResult
    from tidaltolabs.agent_core.subagent import PolymorphicSubtaskDispatcher

    @local_tool(name="sub_metric", description="子代理工具", parameters_schema={"type": "object"})
    async def sub_metric(args: dict[str, object], ctx: object) -> ToolResult:
        _ = (args, ctx)
        return ToolResult(ok=True, text="指标=99")

    sub_step_ids: list[str] = []
    step_req_count = 0

    def poly_handler(req: httpx.Request) -> httpx.Response:
        nonlocal step_req_count
        step_req_count += 1
        if step_req_count == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {"id": "p1", "function": {"name": "sub_metric", "arguments": "{}"}},
                                    {"id": "p2", "function": {"name": "sub_metric", "arguments": "{}"}},
                                ],
                            },
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "完成汇总"}}]})

    poly_client = httpx.AsyncClient(transport=httpx.MockTransport(poly_handler))
    poly_app = AgentRuntimeApp(
        llm=LlmRouter(_make_seamless_router_config(), options=RouterOptions(http_client=poly_client))
    )
    poly_app.register_mode(ModeSpec(name="default", system_prompt="sys"))
    poly_app.register_tool(sub_metric)

    dispatcher = PolymorphicSubtaskDispatcher(poly_app.subagent_runner)
    dispatcher.register_spec("metrics", SubagentSpec(title="指标子代理", goal="g"))

    async def _custom_handler(
        title: str,
        goal: str,
        payload: dict[str, object],
        mode: ModeSpec,
        ctx: object,
    ) -> SubagentResult:
        _ = (mode, ctx)
        return SubagentResult(ok=True, summary=f"custom:{title}:{goal}:{payload.get('k', '')}", steps=1)

    dispatcher.register_handler("fast_sql", _custom_handler)
    poly_tool = dispatcher.build_tool({"default": poly_app.get_mode("default")})
    poly_app.register_tool(poly_tool)

    p_ctx = poly_app.create_context(user_id=1, username="u1", mode="default")

    async def _cap_ev(ev: str, pl: dict[str, object]) -> None:
        if ev == "subagent_step" and pl.get("status") == "running":
            sub_step_ids.append(str(pl["stepId"]))

    r_custom = await poly_tool.handler(
        {"subagent_type": "fast_sql", "title": "快查", "goal": "算总数", "payload": {"k": "v"}},
        p_ctx,
    )
    assert r_custom.ok and "custom:快查:算总数:v" in r_custom.text

    p_ctx.event_sink = _cap_ev
    r_spec = await poly_tool.handler({"subagent_type": "metrics", "title": "指标", "goal": "查两个"}, p_ctx)
    assert r_spec.ok and r_spec.text == "完成汇总"
    assert len(sub_step_ids) == 2 and len(set(sub_step_ids)) == 2
    assert sub_step_ids[0].endswith("_s1_1") and sub_step_ids[1].endswith("_s1_2")

    await poly_app.aclose()


async def test_subagent_projector_isomorphic_four_fields() -> None:
    """验证 SubagentFrameProjector 实时透传 stepIndex/phase/category/resultSummary 且通过协议强校验。"""
    from tidaltolabs.agent_protocol import (
        SseEventFrame,
        StepEndPayload,
        StepStartPayload,
        SubagentStepPayload,
    )

    from tidaltolabs.agent_core.subagent import SubagentFrameProjector

    emitted: list[tuple[str, dict[str, object]]] = []

    async def _capture(ev: str, payload: dict[str, object]) -> None:
        emitted.append((ev, payload))

    proj = SubagentFrameProjector(
        subagent_id="sub_iso",
        subagent_title="同构分析",
        parent_step_id="step_main_1",
        event_callback=_capture,
    )

    await proj.handle_frame(
        SseEventFrame(
            event="step_start",
            seq=1,
            payload=StepStartPayload(
                seq=1,
                step_id="inner_1",
                tool_name="ws_run_sql",
                title="查询明细",
                step_index=2,
                phase="execute_query",
                category="data_query",
                args_summary={"limit": 50},
            ),
        )
    )
    await proj.handle_frame(
        SseEventFrame(
            event="step_end",
            seq=2,
            payload=StepEndPayload(
                seq=2,
                step_id="inner_1",
                status="ok",
                latency_ms=18,
                summary="命中 50 行",
                ok=True,
                result_summary={"rowCount": 50, "truncated": False},
            ),
        )
    )

    assert len(emitted) == 2
    ev1, p1 = emitted[0]
    ev2, p2 = emitted[1]
    assert ev1 == "subagent_step" and ev2 == "subagent_step"

    parsed_start = SubagentStepPayload.model_validate({"seq": 10, **p1})
    parsed_end = SubagentStepPayload.model_validate({"seq": 11, **p2})
    assert parsed_start.step_index == 2
    assert parsed_start.phase == "execute_query"
    assert parsed_start.category == "data_query"
    assert parsed_start.args_summary == {"limit": 50}
    assert parsed_end.step_index == 2
    assert parsed_end.phase == "execute_query"
    assert parsed_end.category == "data_query"
    assert parsed_end.result_summary == {"rowCount": 50, "truncated": False}


async def test_app_run_turn_per_turn_llm_budget_prefix_override_and_context_hook() -> None:
    """验证 AgentRuntimeApp.run_turn 支持 per-turn llm、TurnSpec 预算、on_context_created 与 system_prefix_override。"""
    from tidaltolabs.agent_core import TurnInput

    seen_prompts_main: list[str] = []
    seen_prompts_override: list[str] = []

    def _make_router(bucket: list[str]) -> tuple[LlmRouter, httpx.AsyncClient]:
        def _handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            sys_msgs = [m.get("content") for m in body.get("messages", []) if m.get("role") == "system"]
            bucket.append(str(sys_msgs[0] if sys_msgs else ""))
            sse = (
                'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

        cfg = LlmKitConfig(
            providers={"p": ProviderConfig(id="p", base_url="https://api.local/v1")},
            models={"p/m": ModelSpec(id="p/m", provider="p", model_name="m", kind="chat", api="openai-completions")},
            slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
        )
        hc = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        return LlmRouter(cfg, options=RouterOptions(http_client=hc)), hc

    default_llm, default_hc = _make_router(seen_prompts_main)
    override_llm, override_hc = _make_router(seen_prompts_override)
    app = AgentRuntimeApp(llm=default_llm)
    app.register_mode(ModeSpec(name="default", system_prompt="DEFAULT_SYS"))

    captured_ctxs: list[object] = []

    def _on_ctx(c: object) -> None:
        captured_ctxs.append(c)

    # 1. 外部 TurnInput.metadata 注入的保留键严禁劫持系统前缀
    frames_untrusted = [
        f
        async for f in app.run_turn(
            TurnInput(
                message="你好",
                mode="default",
                metadata={"system_prefix_override": "EVIL_META_OVERRIDE"},
            ),
            llm=override_llm,
            context_window=64000,
            micro_compact_trigger_tokens=16000,
            overflow_hard_limit_tokens=50000,
            on_context_created=_on_ctx,
        )
    ]
    assert any(f.event == "done" for f in frames_untrusted)
    assert len(captured_ctxs) == 1
    assert seen_prompts_main == []
    assert seen_prompts_override == ["DEFAULT_SYS"]

    # 2. 通过受信任字段 ctx.system_prefix_override 覆写生效
    def _on_ctx_trusted(c: object) -> None:
        c.system_prefix_override = "TRUSTED_PREFIX_OVERRIDE"  # type: ignore[attr-defined]

    frames_trusted = [
        f
        async for f in app.run_turn(
            TurnInput(
                message="你好",
                mode="default",
                metadata={"system_prefix_override": "EVIL_META_OVERRIDE"},
            ),
            llm=override_llm,
            on_context_created=_on_ctx_trusted,
        )
    ]
    assert any(f.event == "done" for f in frames_trusted)
    assert seen_prompts_override[-1] == "TRUSTED_PREFIX_OVERRIDE"

    # 3. system_prompt_override 显式入参优先级高于受信任字段 ctx.system_prefix_override
    frames_explicit = [
        f
        async for f in app.run_turn(
            TurnInput(
                message="你好",
                mode="default",
                metadata={"system_prefix_override": "EVIL_META_OVERRIDE"},
            ),
            llm=override_llm,
            system_prompt_override="EXPLICIT_PREFIX",
            on_context_created=_on_ctx_trusted,
        )
    ]
    assert any(f.event == "done" for f in frames_explicit)
    assert seen_prompts_override[-1] == "EXPLICIT_PREFIX"

    await override_hc.aclose()
    await app.aclose()
    await default_hc.aclose()


async def test_app_without_default_llm_guard_prefix_append_and_async_context_hook() -> None:
    """验证 AgentRuntimeApp(llm=None)、GuardAllow.system_prefix_append 拼接与异步 on_context_created。"""
    from tidaltolabs.agent_core import GuardAllow, TurnInput
    from tidaltolabs.agent_core.errors import CoreError

    seen_sys: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        sys_msgs = [m.get("content") for m in body.get("messages", []) if m.get("role") == "system"]
        seen_sys.append(str(sys_msgs[0] if sys_msgs else ""))
        sse = (
            'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    cfg = LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="https://api.local/v1")},
        models={"p/m": ModelSpec(id="p/m", provider="p", model_name="m", kind="chat", api="openai-completions")},
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
    )
    hc = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    per_turn_router = LlmRouter(cfg, options=RouterOptions(http_client=hc))

    app_no_llm = AgentRuntimeApp()
    app_no_llm.register_mode(ModeSpec(name="default", system_prompt="DEFAULT_SYS"))

    with pytest.raises(CoreError) as exc_info:
        app_no_llm.create_context(user_id="u1", username="alice", mode="default")
    assert exc_info.value.error_code == "LLM_NOT_CONFIGURED"

    class _AppendGuardA:
        order = 1

        async def evaluate(self, _turn: object, _mode: object, ctx: object) -> GuardAllow:
            ctx.system_prefix_override = "GUARD_TRUSTED_BASE"  # type: ignore[attr-defined]
            return GuardAllow(system_prefix_append="[群聊背景] A")

    class _AppendGuardB:
        order = 2

        async def evaluate(self, _turn: object, _mode: object, _ctx: object) -> GuardAllow:
            return GuardAllow(system_prefix_append="[附加约束] B")

    app_no_llm.register_hook(_AppendGuardA())
    app_no_llm.register_hook(_AppendGuardB())

    async_hook_called: list[str] = []

    async def _async_on_ctx(ctx: object) -> None:
        await asyncio.sleep(0)
        async_hook_called.append(str(getattr(ctx, "run_id", "")))

    frames = [
        f
        async for f in app_no_llm.run_turn(
            TurnInput(
                message="你好",
                mode="default",
                metadata={"system_prefix_override": "PREPARED_BASE"},
            ),
            llm=per_turn_router,
            on_context_created=_async_on_ctx,
        )
    ]
    assert any(f.event == "done" for f in frames)
    assert len(async_hook_called) == 1
    assert seen_sys[-1] == "GUARD_TRUSTED_BASE\n\n[群聊背景] A\n\n[附加约束] B"

    await app_no_llm.aclose()
    await per_turn_router.aclose()


async def test_subagent_runner_accepts_loop_config_and_preserves_fields() -> None:
    """验证 SubagentRunner 支持透传 loop_config 且不被旧参数默认值覆写。"""
    from tidaltolabs.agent_core import (
        ContextGovernance,
        DecisionPipeline,
        LoopConfig,
        SubagentRunner,
        SubagentRunnerConfig,
        ToolRegistry,
    )
    from tidaltolabs.agent_core.output_guard import OutputRetryPolicy, OutputSurfaceGuard

    custom_retry = OutputRetryPolicy(max_retries=3)
    custom_guard = OutputSurfaceGuard()
    custom_cfg = LoopConfig(
        output_retry_policy=custom_retry,
        surface_guard=custom_guard,
        max_parallel_tools=7,
        max_empty_retries=4,
    )
    runner = SubagentRunner(
        ToolRegistry(),
        compaction=ContextGovernance(),
        pipeline=DecisionPipeline(),
        config=SubagentRunnerConfig(loop_config=custom_cfg),
    )
    assert runner._loop_config.max_parallel_tools == 7
    assert runner._loop_config.max_empty_retries == 4
    assert runner._loop_config.output_retry_policy is custom_retry
    assert runner._loop_config.surface_guard is custom_guard
    assert runner._kernel._cfg is custom_cfg

    # 显式传入 SubagentRunnerConfig 字段时应精准覆盖对应字段，其余字段仍保留 loop_config 值
    override_retry = OutputRetryPolicy(max_retries=5)
    runner_override = SubagentRunner(
        ToolRegistry(),
        compaction=ContextGovernance(),
        pipeline=DecisionPipeline(),
        config=SubagentRunnerConfig(loop_config=custom_cfg, retry_policy=override_retry),
    )
    assert runner_override._loop_config.max_parallel_tools == 7
    assert runner_override._loop_config.output_retry_policy is override_retry
    assert runner_override._loop_config.surface_guard is custom_guard
    assert runner_override._kernel._cfg.max_parallel_tools == 7
    assert runner_override._kernel._cfg.output_retry_policy is override_retry
