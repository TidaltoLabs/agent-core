"""策略矩阵、脱敏与 Local/MCP/HTTP 三类工具适配器单元测试。"""

from __future__ import annotations

import json

import httpx
import pytest
from tidaltolabs.agent_llm import LlmKitConfig, LlmRouter

from tidaltolabs.agent_core import (
    AgentContext,
    ModeAccessError,
    ModeSpec,
    ReadOnlyPolicy,
    RoleBasedAccessPolicy,
    TextSanitizer,
    ToolPolicyError,
    ToolRegistry,
    ToolResult,
    ToolRiskLevel,
    ToolSpec,
    local_tool,
)
from tidaltolabs.agent_core.policy import StandardRiskPolicy
from tidaltolabs.agent_core.tools import (
    HttpApiEndpoint,
    HttpApiToolAdapter,
    LocalToolAdapter,
    McpAdapterConfig,
    McpToolAdapter,
)


def _dummy_ctx(principal: object = None, mode: str = "default") -> AgentContext:
    return AgentContext(
        user_id=1,
        username="u1",
        mode=mode,
        principal=principal,
        conversation_uid="c1",
        run_id="r1",
        llm=LlmRouter(LlmKitConfig()),
    )


def test_sanitizer_and_policies() -> None:
    """验证脱敏规则、ReadOnlyPolicy 阻断写操作及 RoleBasedAccessPolicy 角色隔离。"""
    san = TextSanitizer()
    masked = san.sanitize_payload({
        "msg": "Bearer eyJhbGciOi.abc.def and sk-1234567890abcd and postgres://user:pass123@host/db",
        "kv": "password=mysecret",
    })
    assert "eyJhbGciOi" not in masked["msg"]
    assert "sk-1234567890abcd" not in masked["msg"]
    assert "pass123" not in masked["msg"]
    assert "mysecret" not in masked["kv"]

    ro = ReadOnlyPolicy()
    bad_level = ToolSpec(
        name="safe_op",
        description="d",
        parameters_schema={},
        handler=_noop_tool,
        risk_level=ToolRiskLevel.SAFE_WRITE,
    )
    with pytest.raises(ToolPolicyError):
        ro.validate_registration(bad_level)

    bad_name = ToolSpec(
        name="delete_user",
        description="d",
        parameters_schema={},
        handler=_noop_tool,
        risk_level=ToolRiskLevel.READ,
    )
    with pytest.raises(ToolPolicyError):
        ro.validate_registration(bad_name)

    rbac = RoleBasedAccessPolicy(allowed_roles=frozenset({"OPS"}))
    with pytest.raises(ModeAccessError):
        rbac.check_mode_access("ops", {"role_codes": ["VIEWER"]})
    rbac.check_mode_access("ops", {"role_codes": ["OPS"]})
    rbac.check_mode_access("ops", {"role_codes": ["SUPER_ADMIN"]})


async def test_local_mcp_and_http_adapters_and_registry() -> None:
    """验证 LocalToolAdapter、McpToolAdapter（Streamable HTTP）与 HttpApiToolAdapter 发现和调用。"""
    @local_tool(name="ping", description="探测", parameters_schema={"type": "object"})
    async def ping(args: dict[str, object], ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="pong")

    local = LocalToolAdapter("local", [ping])
    assert len(await local.discover_tools()) == 1

    def mcp_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        method = body["method"]
        if method == "tools/list":
            return httpx.Response(
                200,
                headers={"Mcp-Session-Id": "sess_1"},
                json={
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "result": {
                        "tools": [
                            {
                                "name": "lookup_crm",
                                "description": "查CRM客户",
                                "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}},
                            }
                        ]
                    },
                },
            )
        if method == "tools/call":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "result": {"content": [{"type": "text", "text": "客户A"}]},
                },
            )
        return httpx.Response(404)

    mcp_client = httpx.AsyncClient(transport=httpx.MockTransport(mcp_handler))
    mcp = McpToolAdapter(
        "crm",
        "https://crm.local/mcp",
        config=McpAdapterConfig(
            tool_prefix="crm_",
            headers_provider=lambda _ctx: {"X-Tenant": "t1"},
            http_client=mcp_client,
        ),
    )
    mcp_tools = await mcp.discover_tools(_dummy_ctx())
    assert len(mcp_tools) == 1 and mcp_tools[0].name == "crm_lookup_crm"

    def http_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=f"echo:{req.url.params.get('q', '')}")

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(http_handler))
    http_adapter = HttpApiToolAdapter(
        "rest",
        [
            HttpApiEndpoint(
                name="search_rest",
                method="GET",
                url="https://api.local/search",
                description="REST检索",
                parameters_schema={"type": "object"},
                risk_level=ToolRiskLevel.READ,
            )
        ],
        http_client=http_client,
    )
    rest_tools = await http_adapter.discover_tools()

    from tidaltolabs.agent_core import ToolAuditEvent

    reg = ToolRegistry()
    audits: list[str] = []

    async def on_audit(ev: ToolAuditEvent, _ctx: AgentContext) -> None:
        audits.append(f"{ev.tool_name}:{ev.ok}")

    reg.add_audit_listener(on_audit, key="test_audit")
    for t in (await local.discover_tools()) + mcp_tools + rest_tools:
        reg.register(t, risk_policy=StandardRiskPolicy())

    mode = ModeSpec(name="default", system_prompt="sys")
    ctx = _dummy_ctx()
    res1 = await reg.dispatch("crm_lookup_crm", {"id": "1"}, mode, ctx)
    assert res1.ok and res1.text == "客户A"
    res2 = await reg.dispatch("search_rest", {"q": "ok"}, mode, ctx)
    assert res2.ok and res2.text == "echo:ok"
    assert audits == ["crm_lookup_crm:True", "search_rest:True"]

    await mcp_client.aclose()
    await http_client.aclose()


async def _noop_tool(args: dict[str, object], ctx: AgentContext) -> ToolResult:
    return ToolResult(ok=True)


def test_enterprise_sanitizer_keys_webhooks_pem_and_limits() -> None:
    """验证 PEM 私钥、Webhook、JSON 密钥、敏感键整值脱敏（及 ref_token/计数键豁免）与深度/条数限幅。"""
    san = TextSanitizer()
    raw = (
        "-----BEGIN RSA PRIVATE KEY-----\nABC\n-----END RSA PRIVATE KEY-----\n"
        "https://hooks.feishu.cn/open-apis/bot/v2/hook/secret123 "
        '{"api_key":"top-secret"} Basic dXNlcjpwYXNz '
        "x-api-key=abc_xyz"
    )
    cleaned = san.sanitize_text(raw)
    assert "[REDACTED_PRIVATE_KEY]" in cleaned
    assert "[REDACTED_WEBHOOK]" in cleaned
    assert '"api_key":"***"' in cleaned
    assert "dXNlcjpwYXNz" not in cleaned
    assert "abc_xyz" not in cleaned

    payload = san.sanitize_payload(
        {
            "d3_api_key": "raw-val",
            "ref_token": "per:emp:001",
            "prompt_tokens": 120,
            "items": list(range(10)),
            "deep": {"a": {"b": {"c": "hidden"}}},
        },
        max_depth=3,
        max_items=5,
    )
    assert payload["d3_api_key"] == "***"
    assert payload["ref_token"] == "per:emp:001"
    assert payload["prompt_tokens"] == 120
    assert len(payload["items"]) == 6  # 5 items + truncation notice
    assert payload["deep"]["a"]["b"] == "[...]"

    dict_trunc = san.sanitize_payload({f"k{i}": i for i in range(6)}, max_items=3)
    assert "_truncated" in dict_trunc


async def test_v03_mid_write_stage_filter_and_tool_suggestions() -> None:
    """验证 ReadOnlyPolicy 中缀写拦截、list_tools_by_stage 与未知工具近似纠错。"""
    ro = ReadOnlyPolicy()
    grant_audit = ToolSpec(
        name="ops_client_grant_governance_audit",
        description="审计授权",
        parameters_schema={},
        handler=_noop_tool,
        risk_level=ToolRiskLevel.READ,
    )
    ro.validate_registration(grant_audit)  # 合法名词前缀授权审计工具允许通过

    mid_write = ToolSpec(
        name="ops_safe_drop_table",
        description="危险中缀",
        parameters_schema={},
        handler=_noop_tool,
        risk_level=ToolRiskLevel.READ,
    )
    with pytest.raises(ToolPolicyError):
        ro.validate_registration(mid_write)

    @local_tool(name="ws_search_assets", description="检索资产", parameters_schema={"type": "object"}, stage="discover")
    async def ws_search(args: dict[str, object], ctx: object) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    @local_tool(name="ws_run_sql", description="执行SQL", parameters_schema={"type": "object"}, stage="execute")
    async def ws_sql(args: dict[str, object], ctx: object) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    reg = ToolRegistry()
    reg.register(ws_search)
    reg.register(ws_sql)
    mode = ModeSpec(name="default", system_prompt="sys")
    ctx = _dummy_ctx()

    assert [s.name for s in reg.list_tools_by_stage(mode, ctx, "discover")] == ["ws_search_assets"]
    assert reg.list_tools_by_stage(mode, ctx, "") == []

    missing = await reg.dispatch("ws_serch_asset", {}, mode, ctx)
    assert not missing.ok and missing.error_code == "TOOL_NOT_FOUND"
    assert "ws_search_assets" in missing.summary["suggested_tools"]


async def test_v04_concurrency_safe_and_mcp_stateful_rehandshake() -> None:
    """验证 is_concurrency_safe 默认/显式开关与有状态 MCP 握手及 404/410 会话过期自动重握手重放。"""

    @local_tool(name="ro_auto", description="只读", parameters_schema={})
    async def ro_auto(args: dict[str, object], ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True)

    @local_tool(name="ro_serial", description="禁并发读", parameters_schema={}, concurrency_safe=False)
    async def ro_serial(args: dict[str, object], ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True)

    @local_tool(
        name="safe_write_concurrent",
        description="显式幂等并发写",
        parameters_schema={},
        risk_level=ToolRiskLevel.SAFE_WRITE,
        concurrency_safe=True,
    )
    async def safe_write_concurrent(args: dict[str, object], ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True)

    assert ro_auto.is_concurrency_safe is True
    assert ro_serial.is_concurrency_safe is False
    assert safe_write_concurrent.is_concurrency_safe is True

    calls: list[tuple[str, str | None]] = []
    call_phase = {"expired_once": False}

    def stateful_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        method = body["method"]
        sid = req.headers.get("Mcp-Session-Id")
        calls.append((method, sid))
        if method == "initialize":
            next_sid = "sess_v2" if call_phase["expired_once"] else "sess_v1"
            return httpx.Response(
                200,
                headers={"Mcp-Session-Id": next_sid},
                json={"jsonrpc": "2.0", "id": body.get("id"), "result": {"protocolVersion": "2025-03-26"}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "result": {"tools": [{"name": "ping", "description": "p", "inputSchema": {"type": "object"}}]},
                },
            )
        if method == "tools/call":
            if sid == "sess_v1" and not call_phase["expired_once"]:
                call_phase["expired_once"] = True
                return httpx.Response(410, text="session expired")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=(
                    f'data: {{"jsonrpc":"2.0","id":{body.get("id")},'
                    '"result":{"content":[{"type":"text","text":"pong-v2"}]}}\r\n\r\n'
                ),
            )
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(stateful_handler))
    mcp = McpToolAdapter("stateful", "https://mcp.local/rpc", config=McpAdapterConfig(http_client=client))
    ctx = _dummy_ctx()
    specs = await mcp.discover_tools(ctx)
    assert len(specs) == 1
    res = await specs[0].handler({}, ctx)
    assert res.ok and res.text == "pong-v2"
    assert ("initialize", None) in calls
    assert ("notifications/initialized", "sess_v1") in calls
    assert ("tools/call", "sess_v2") in calls
    await mcp.aclose()
    await client.aclose()
