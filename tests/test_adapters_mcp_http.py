"""MCP/HTTP 工具适配器安全性、多行 SSE、渐进披露 RBAC 与并发检索测试。"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from conftest import make_app, make_context, make_router, make_sse_text

from tidaltolabs.agent_core import (
    AgentContext,
    ModeSpec,
    ReadOnlyPolicy,
    RoleBasedAccessPolicy,
    ToolCallRequest,
    ToolResult,
    ToolRiskLevel,
    local_tool,
)
from tidaltolabs.agent_core.disclosure import ProgressiveDisclosureHook, create_search_tools_spec
from tidaltolabs.agent_core.tools import HttpApiEndpoint, HttpApiToolAdapter, McpAdapterConfig, McpToolAdapter


async def test_mcp_concurrent_single_handshake_and_session_isolation() -> None:
    """验证 McpToolAdapter 并发初始化仅握手一次且按 user_id 隔离 session，RPC id 严格回显。"""
    init_calls_by_user: dict[str, int] = {"1": 0, "2": 0}
    seen_sids: list[str | None] = []

    def mcp_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        uid = req.headers.get("X-User-Id", "1")
        sid = req.headers.get("Mcp-Session-Id")
        method = body.get("method")
        if method == "initialize":
            init_calls_by_user[uid] = init_calls_by_user.get(uid, 0) + 1
            return httpx.Response(
                200,
                headers={"Mcp-Session-Id": f"sid-{uid}"},
                json={"jsonrpc": "2.0", "id": body.get("id"), "result": {}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        seen_sids.append(sid)
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": body.get("id"),
                "result": {"content": [{"type": "text", "text": f"hi-{sid}"}]},
            },
        )

    router = make_router(lambda _r: make_sse_text("ok"))
    mcp_client = httpx.AsyncClient(transport=httpx.MockTransport(mcp_handler))
    mcp = McpToolAdapter(
        "s",
        "http://mcp.local/rpc",
        config=McpAdapterConfig(
            http_client=mcp_client,
            headers_provider=lambda c: {"X-User-Id": str(c.user_id if c else "1")},
        ),
    )
    ctx_u1 = make_context(router, user_id=1, username="u1", mode="d")
    ctx_u2 = make_context(router, user_id=2, username="u2", mode="d")
    await asyncio.gather(
        mcp._rpc("tools/call", {"name": "a"}, ctx_u1),
        mcp._rpc("tools/call", {"name": "b"}, ctx_u1),
        mcp._rpc("tools/call", {"name": "c"}, ctx_u2),
    )
    assert init_calls_by_user == {"1": 1, "2": 1}
    assert set(seen_sids) == {"sid-1", "sid-2"}
    await mcp.aclose()
    await mcp_client.aclose()


async def test_mcp_notifications_initialized_failure_rolls_back_state() -> None:
    """验证 notifications/initialized 失败时回滚 session_id 与 initialized 状态。"""

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body["method"] == "initialize":
            return httpx.Response(
                200,
                headers={"Mcp-Session-Id": "bad-sid"},
                json={"jsonrpc": "2.0", "id": body.get("id"), "result": {}},
            )
        return httpx.Response(500, text="notify failed")

    router = make_router(lambda _r: make_sse_text("ok"))
    ctx = make_context(router, user_id=1, username="u", mode="missing_mode")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    mcp = McpToolAdapter("b", "http://mcp.local/rpc", config=McpAdapterConfig(http_client=client, max_sessions=2))
    with pytest.raises(Exception, match="notifications/initialized"):
        await mcp._rpc("tools/call", {}, ctx)
    state = mcp._scope_state(mcp._scope_key(ctx))
    assert state["initialized"] is False
    assert state["session_id"] is None
    await mcp.aclose()
    await client.aclose()


async def test_mcp_multiline_sse_aggregation_and_strict_id_mismatch() -> None:
    """验证 MCP 多行 data: SSE 聚合解析及 RPC 响应 id 不匹配时的拒绝保护。"""
    mode = "multiline"

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body["method"] == "initialize":
            return httpx.Response(
                200,
                headers={"Mcp-Session-Id": "sid-sse"},
                json={"jsonrpc": "2.0", "id": body.get("id"), "result": {}},
            )
        if body["method"] == "notifications/initialized":
            return httpx.Response(202)
        if mode == "multiline":
            payload_obj = {
                "jsonrpc": "2.0",
                "id": body.get("id"),
                "result": {"content": [{"type": "text", "text": "ok"}]},
            }
            pretty_lines = json.dumps(payload_obj, indent=2).splitlines()
            sse_body = "event: message\n" + "\n".join(f"data: {line}" for line in pretty_lines) + "\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_body)
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": 999999, "result": {"content": [{"type": "text", "text": "wrong"}]}},
        )

    router = make_router(lambda _r: make_sse_text("ok"))
    ctx = make_context(router, user_id=7, username="u7", mode="d")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    mcp = McpToolAdapter("sse_m", "http://mcp.local/rpc", config=McpAdapterConfig(http_client=client))
    res = await mcp._rpc("tools/call", {"name": "x"}, ctx)
    assert res["content"][0]["text"] == "ok"

    mode = "mismatch"
    with pytest.raises(Exception, match="id|mismatch|response"):
        await mcp._rpc("tools/call", {"name": "x"}, ctx)
    await mcp.aclose()
    await client.aclose()


async def test_http_api_path_traversal_blocked_and_query_slash_encoded() -> None:
    """验证 HttpApiToolAdapter 拦截路径遍历 ../ 并安全编码特殊字符与 query 斜杠。"""
    seen_urls: list[str] = []

    def http_handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        return httpx.Response(200, text="ok")

    router = make_router(lambda _r: make_sse_text("ok"))
    ctx = make_context(router, user_id=1, username="u1", mode="d")
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(http_handler))
    api_ad = HttpApiToolAdapter(
        "api",
        [
            HttpApiEndpoint(
                name="get_item",
                method="GET",
                url="https://api.local/items/{item_id}",
                description="d",
                parameters_schema={"type": "object"},
            )
        ],
        http_client=http_client,
    )
    specs = await api_ad.discover_tools()
    trav_res = await specs[0].handler({"item_id": "../../admin?x=1"}, ctx)
    assert not trav_res.ok and trav_res.error_code == "INVALID_PATH_PARAM" and not seen_urls

    ok_res = await specs[0].handler({"item_id": "item?x=1&y=2", "date_range": "2026/12/01"}, ctx)
    assert ok_res.ok
    assert "item%3Fx%3D1%26y%3D2" in seen_urls[0]
    assert "2026%2F12%2F01" in seen_urls[0]
    await api_ad.aclose()
    await http_client.aclose()


async def test_disclosure_rbac_no_shrink_unknown_mode_and_concurrent_search() -> None:
    """验证渐进披露 RBAC 权限过滤、不误缩容 active_packs、未知模式 fail-closed 与并发检索。"""
    app = make_app(lambda _r: make_sse_text("ok"))
    mode = ModeSpec(
        name="readonly",
        system_prompt="sys",
        access_policy=RoleBasedAccessPolicy(allowed_roles=frozenset({"viewer"})),
        risk_policy=ReadOnlyPolicy(),
    )
    app.register_mode(mode)

    @local_tool(
        name="read_a",
        description="list items",
        parameters_schema={"type": "object"},
        domain="item",
        result_scale="paged",
        produces_entities=("item",),
        pack="reader",
    )
    async def read_a(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    @local_tool(
        name="admin_write",
        description="admin write",
        parameters_schema={"type": "object"},
        pack="admin",
        risk_level=ToolRiskLevel.SAFE_WRITE,
    )
    async def admin_write(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    @local_tool(name="alpha_tool", description="alpha metric", parameters_schema={"type": "object"}, pack="alpha")
    async def alpha_tool(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="a")

    @local_tool(name="beta_tool", description="beta metric", parameters_schema={"type": "object"}, pack="beta")
    async def beta_tool(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="b")

    app.register_tool(read_a)
    app.registry.register(admin_write)
    app.register_tool(alpha_tool)
    app.register_tool(beta_tool)
    graph = app.register_progressive_disclosure(pack_descriptions={"reader": "reader", "admin": "admin"})
    assert "read_a" in graph.producers_of("item")

    ctx_viewer = app.create_context(user_id="u_v", username="v", mode="readonly", principal={"roles": ["viewer"]})
    search_spec = app.registry.get("search_tools")
    expand_spec = app.registry.get("expand_tool_access")
    assert search_spec is not None and expand_spec is not None

    sr = await search_spec.handler({"query": "admin write"}, ctx_viewer)
    assert not any(it["name"] == "admin_write" for it in sr.data)
    er = await expand_spec.handler({"packs": ["admin"]}, ctx_viewer)
    assert er.data["unlockedTools"] == []

    res_items = await search_spec.handler({"query": "items"}, ctx_viewer)
    await ProgressiveDisclosureHook().after_tool(
        ToolCallRequest("s1", "search_tools"),
        res_items,
        search_spec,
        mode,
        ctx_viewer,
    )
    assert ctx_viewer.active_packs is None
    assert "read_a" in ctx_viewer.extra_tool_names

    # 未知模式 fail-closed
    ctx_unk = app.create_context(user_id=1, username="u", mode="missing_mode")
    unk_res = await create_search_tools_spec(app.registry).handler({"query": "x"}, ctx_unk)
    assert not unk_res.ok and unk_res.error_code == "MODE_NOT_RESOLVED"

    # 并发双检索不丢失 disclosure_delta（独立 app 实例避免前面 pack 干扰）
    app_conc = make_app(lambda _r: make_sse_text("ok"))
    app_conc.register_tool(alpha_tool)
    app_conc.register_tool(beta_tool)
    conc_search = create_search_tools_spec(app_conc.registry, mode_resolver=app_conc.get_mode)
    ctx_conc = app_conc.create_context(user_id=1, username="u", mode="default")
    r1, r2 = await asyncio.gather(
        conc_search.handler({"query": "alpha"}, ctx_conc),
        conc_search.handler({"query": "beta"}, ctx_conc),
    )
    assert isinstance(r1.summary, dict) and "alpha_tool" in r1.summary["disclosure_delta"]["add_tools"]
    assert isinstance(r2.summary, dict) and "beta_tool" in r2.summary["disclosure_delta"]["add_tools"]
