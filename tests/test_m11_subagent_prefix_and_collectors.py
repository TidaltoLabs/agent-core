"""M11 (1.0.0b5) agent-core Subagent 静态前缀复用、防递归守卫、产物收集器与 Pipeline 克隆单元测试。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from typing import Any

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
    AgentContext,
    AgentRuntimeApp,
    DecisionPipeline,
    FailurePolicy,
    ModeSpec,
    SubagentArtifactCollector,
    SubagentSpec,
    ToolCallRequest,
    ToolResult,
    local_tool,
)


def _build_router(handler: Any) -> LlmRouter:
    return LlmRouter(
        LlmKitConfig(
            providers={"p": ProviderConfig(id="p", base_url="http://llm.local/v1")},
            models={
                "p/chat": ModelSpec(
                    id="p/chat", provider="p", model_name="c", kind="chat", api="openai-completions"
                )
            },
            slots={
                "chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/chat"),
                "chat.subagent": SlotBinding(slot="chat.subagent", kind="chat", primary="p/chat"),
            },
        ),
        options=RouterOptions(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))),
    )


class _ListCollector:
    """测试用并发隔离产物收集器：按 ctx.subagent_id 记录工具调用名与文本。"""

    def __init__(self, key: str = "records") -> None:
        self._key = key

    def on_tool_result(
        self,
        call: ToolCallRequest,
        result: ToolResult,
        ctx: AgentContext,
    ) -> None:
        bucket = ctx.extras.setdefault(f"_col_{self._key}_{ctx.subagent_id}", [])
        bucket.append((call.name, result.text))

    def finalize(self, ctx: AgentContext) -> Mapping[str, Any]:
        return {self._key: list(ctx.extras.get(f"_col_{self._key}_{ctx.subagent_id}", []))}


def test_decision_pipeline_clone_isolation() -> None:
    """验证 DecisionPipeline.clone() 生成独立列表，子代理追加 Hook 不污染父链。"""

    class _DummyHook:
        order = 10

        async def before_tool(self, *args: Any, **kwargs: Any) -> Any:
            _ = args, kwargs
            return None

    base = DecisionPipeline()
    h1 = _DummyHook()
    base.register(h1)
    cloned = base.clone()
    h2 = _DummyHook()
    cloned.register(h2)

    assert len(base.before_tool_hooks) == 1
    assert len(cloned.before_tool_hooks) == 2
    assert h2 not in base.before_tool_hooks


async def test_subagent_static_prefix_and_recursion_guard_preserve_tools() -> None:
    """验证 static_system_prefix 与 preserve_tool_prefix 字节复用前缀，且递归委派被硬阻断后可自纠偏。"""
    captured_requests: list[dict[str, Any]] = []
    delegate_executed = False
    read_executed = False

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        captured_requests.append(body)
        step = len(captured_requests)
        if step == 1:
            # 模拟子代理误尝试调用被保留在工具前缀中的 delegate_subtask
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {"id": "tc_rec", "function": {"name": "delegate_subtask", "arguments": "{}"}}
                                ],
                            },
                        }
                    ]
                },
            )
        if step == 2:
            # 收到 SUBAGENT_RECURSION_FORBIDDEN 后自纠偏调用只读工具
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {"id": "tc_ok", "function": {"name": "query_detail", "arguments": "{}"}}
                                ],
                            },
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "已完成明细取证"}}]},
        )

    @local_tool(name="query_detail", description="查明细", parameters_schema={"type": "object"}, pack="core")
    async def query_detail(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
        nonlocal read_executed
        _ = args, ctx
        read_executed = True
        return ToolResult(ok=True, text="rows=42")

    @local_tool(name="delegate_subtask", description="委派子任务", parameters_schema={"type": "object"}, pack="core")
    async def delegate_subtask(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
        nonlocal delegate_executed
        _ = args, ctx
        delegate_executed = True
        return ToolResult(ok=True, text="should_not_run")

    app = AgentRuntimeApp(llm=_build_router(handler))
    mode = ModeSpec(name="data", system_prompt="MAIN_STATIC_SYSTEM_PROMPT_V1")
    app.register_mode(mode)
    app.register_tool(query_detail)
    app.register_tool(delegate_subtask)

    collector = _ListCollector("captured")
    assert isinstance(collector, SubagentArtifactCollector)

    ctx = app.create_context(user_id=1, username="tester", mode="data")
    res = await app.subagent_runner.run(
        SubagentSpec(
            title="体重明细取证",
            goal="查询 2026 年体重明细",
            system_prompt="仅输出客观明细结论",
            static_system_prefix="MAIN_STATIC_SYSTEM_PROMPT_V1",
            user_context_blocks=("当前日期：2026-12-14", "候选空间：org.weight_drilldown"),
            preserve_tool_prefix=True,
            delegate_tool_names=frozenset({"delegate_subtask"}),
            artifact_collectors=(collector,),
        ),
        mode,
        ctx,
    )

    assert res.ok is True
    assert res.routing_mode == "preserved_prefix"
    assert delegate_executed is False
    assert read_executed is True
    assert res.artifacts["captured"] == [("query_detail", "rows=42")]

    # 验证 system[0] 与主循环 100% 字节一致，动态指令与上下文均下沉至 user 消息尾部
    first_req = captured_requests[0]
    assert first_req["messages"][0]["role"] == "system"
    assert first_req["messages"][0]["content"] == "MAIN_STATIC_SYSTEM_PROMPT_V1"
    user_msg = first_req["messages"][1]["content"]
    assert "[Subtask Instructions]" in user_msg
    assert "仅输出客观明细结论" in user_msg
    assert "当前日期：2026-12-14" in user_msg
    assert "候选空间：org.weight_drilldown" in user_msg

    # 验证工具列表完整保留（含 delegate_subtask），保护 KV 前缀
    tool_names = [t["function"]["name"] for t in first_req["tools"]]
    assert "delegate_subtask" in tool_names
    assert "query_detail" in tool_names

    # 验证第二次 LLM 请求中包含了递归阻断提示，且原 pipeline 未被污染
    second_msgs = captured_requests[1]["messages"]
    tool_obs = [m["content"] for m in second_msgs if m.get("role") == "tool"]
    assert any(
        "SUBAGENT_RECURSION_FORBIDDEN" in txt or "may not recursively call delegation tool" in txt
        for txt in tool_obs
    )
    assert len(app.subagent_runner._pipeline.before_tool_hooks) == 0


async def test_concurrent_subagents_artifact_collectors_isolated() -> None:
    """验证并发执行多个 Subagent 时产物收集器完全隔离，不串话。"""

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        user_txt = str(body["messages"][1]["content"])
        has_tool_msg = any(m.get("role") == "tool" for m in body["messages"])
        tag = "A" if "任务A" in user_txt else "B"
        if not has_tool_msg:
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
                                        "id": f"tc_{tag}",
                                        "function": {
                                            "name": "echo_tag",
                                            "arguments": json.dumps({"tag": tag}),
                                        },
                                    }
                                ],
                            },
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": f"完成{tag}"}}]},
        )

    @local_tool(
        name="echo_tag",
        description="回显标签",
        parameters_schema={"type": "object", "properties": {"tag": {"type": "string"}}},
        pack="core",
    )
    async def echo_tag(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
        _ = ctx
        await asyncio.sleep(0.01)
        return ToolResult(ok=True, text=f"val_{args.get('tag')}")

    app = AgentRuntimeApp(llm=_build_router(handler))
    mode = ModeSpec(name="data", system_prompt="STATIC_SYS")
    app.register_mode(mode)
    app.register_tool(echo_tag)

    shared_collector = _ListCollector("items")
    ctx = app.create_context(user_id=2, username="u2", mode="data")

    res_a, res_b = await asyncio.gather(
        app.subagent_runner.run(
            SubagentSpec(
                title="任务A",
                goal="查询A",
                static_system_prefix="STATIC_SYS",
                preserve_tool_prefix=True,
                artifact_collectors=(shared_collector,),
            ),
            mode,
            ctx,
        ),
        app.subagent_runner.run(
            SubagentSpec(
                title="任务B",
                goal="查询B",
                static_system_prefix="STATIC_SYS",
                preserve_tool_prefix=True,
                artifact_collectors=(shared_collector,),
            ),
            mode,
            ctx,
        ),
    )

    assert res_a.ok and res_b.ok
    assert res_a.artifacts["items"] == [("echo_tag", "val_A")]
    assert res_b.artifacts["items"] == [("echo_tag", "val_B")]


async def test_polymorphic_dispatcher_forwards_m11_prefix_fields() -> None:
    """验证 PolymorphicSubtaskDispatcher 完整透传 static_system_prefix / preserve_tool_prefix / artifact_collectors。"""
    from tidaltolabs.agent_core.subagent import PolymorphicSubtaskDispatcher

    seen_sys: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_sys.append(str(body["messages"][0]["content"]))
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]},
        )

    app = AgentRuntimeApp(llm=_build_router(handler))
    mode = ModeSpec(name="data", system_prompt="SHARED_PREFIX")
    app.register_mode(mode)

    dispatcher = PolymorphicSubtaskDispatcher(app.subagent_runner)
    dispatcher.register_spec(
        "drilldown",
        SubagentSpec(
            title="默认下钻",
            goal="",
            static_system_prefix="SHARED_PREFIX",
            user_context_blocks=("日期锚点：2026-12-14",),
            preserve_tool_prefix=True,
        ),
    )

    ctx = app.create_context(user_id=3, username="u3", mode="data")
    res = await dispatcher.dispatch(
        subagent_type="drilldown",
        title="体重下钻",
        goal="查询明细",
        mode=mode,
        ctx=ctx,
    )
    assert res.ok is True
    assert res.routing_mode == "preserved_prefix"
    assert seen_sys == ["SHARED_PREFIX"]


async def test_subagent_with_pipeline_preserves_tool_graph_listeners_reconcilers_and_active_packs() -> None:
    """回归验证 P0-1/P1-6/P2-1：子代理重建内核保留 ToolGraph、监听器、自定义协调器、active_packs 且隔离坏收集器。"""
    from tidaltolabs.agent_protocol import TransitionRecord

    from tidaltolabs.agent_core import TurnState
    from tidaltolabs.agent_core.state import ReconcileResult
    from tidaltolabs.agent_core.subagent import PolymorphicSubtaskDispatcher
    from tidaltolabs.agent_core.tool_graph import build_tool_graph

    seen_tools_payload: list[list[dict[str, Any]]] = []
    seen_transitions: list[str] = []
    custom_reconciler_hits = 0

    class _CountingReconciler:
        name = "counting"
        order = 95
        failure_policy: FailurePolicy = "fail_open"

        async def reconcile(self, state: TurnState) -> ReconcileResult | None:
            nonlocal custom_reconciler_hits
            _ = state
            custom_reconciler_hits += 1
            return None

    class _Listener:
        async def on_transition(self, record: TransitionRecord, state: TurnState) -> None:
            _ = state
            seen_transitions.append(record.to_phase)

    class _BrokenCollector:
        def on_tool_result(self, call: ToolCallRequest, result: ToolResult, ctx: AgentContext) -> None:
            _ = call, result, ctx
            raise RuntimeError("boom_on_tool_result")

        def finalize(self, ctx: AgentContext) -> Mapping[str, Any]:
            _ = ctx
            raise RuntimeError("boom_on_finalize")

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_tools_payload.append(body.get("tools") or [])
        if len(seen_tools_payload) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {"id": "tc_1", "function": {"name": "read_a", "arguments": "{}"}}
                                ],
                            },
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "done"}}]},
        )

    @local_tool(
        name="read_a",
        description="读A",
        parameters_schema={"type": "object", "properties": {"space_code": {"type": "string"}}},
        pack="core",
    )
    async def read_a(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
        _ = args, ctx
        return ToolResult(ok=True, text="ok_a")

    @local_tool(name="hidden_b", description="隐藏B", parameters_schema={"type": "object"}, pack="hidden")
    async def hidden_b(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
        _ = args, ctx
        return ToolResult(ok=True, text="ok_b")

    app = AgentRuntimeApp(llm=_build_router(handler))
    mode = ModeSpec(name="data", system_prompt="SYS")
    app.register_mode(mode)
    app.register_tool(read_a)
    app.register_tool(hidden_b)

    # 注入 ToolGraph、自定义 Reconciler 与 TransitionListener
    graph = build_tool_graph(app.registry.list_all_specs())
    app.kernel.set_tool_graph(graph)
    app.kernel.register_reconciler(_CountingReconciler())
    app.kernel.add_transition_listener(_Listener())

    good_collector = _ListCollector("good")
    dispatcher = PolymorphicSubtaskDispatcher(app.subagent_runner)
    dispatcher.register_spec(
        "probe",
        SubagentSpec(
            title="探针",
            goal="",
            static_system_prefix="SYS",
            preserve_tool_prefix=True,
            artifact_collectors=(_BrokenCollector(), good_collector),
        ),
    )
    dispatch_tool = dispatcher.build_tool({"data": mode})

    ctx = app.create_context(user_id=4, username="u4", mode="data")
    # 模拟主循环启用了渐进披露 active_packs=["core"]
    ctx.active_packs = ["core"]

    tool_res = await dispatch_tool.handler(
        {"subagent_type": "probe", "title": "探针任务", "goal": "查A"},
        ctx,
    )
    assert tool_res.ok is True
    # 1. 验证坏收集器被隔离，好收集器产物完整透传至 ToolResult.data["artifacts"]
    assert tool_res.data["artifacts"]["good"] == [("read_a", "ok_a")]
    # 2. 验证 preserve_tool_prefix 尊重 active_packs（仅暴露 core，不暴露 hidden_b）且保留 ToolGraph 注解
    tool_names = [t["function"]["name"] for t in seen_tools_payload[0]]
    assert tool_names == ["read_a"]
    # 3. 验证外部内核的自定义 Reconciler 与 TransitionListener 均被保留
    assert custom_reconciler_hits >= 1
    assert "finalize" in seen_transitions

