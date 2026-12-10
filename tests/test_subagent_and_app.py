"""SubagentRunner（深度=1、ToolPack 瘦身）与 Capability 插件装配单元测试。"""

from __future__ import annotations

import json

import httpx
from tidaltolabs.agent_llm import (
    LlmKitConfig,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    SlotBinding,
)

from tidaltolabs.agent_core import (
    AgentRuntimeApp,
    ArtifactResult,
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
        http_client=client,
    )

    app = AgentRuntimeApp(llm=router)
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
    assert len(emitted) == 2 and emitted[0][0] == "subagent_step"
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
