"""外部工具适配器：Streamable HTTP MCP 客户端与声明式 REST API 适配器。"""

from __future__ import annotations

import asyncio
import importlib.metadata
import inspect
import itertools
import json
import string
import urllib.parse
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx

from tidaltolabs.agent_core.context import AgentContext, ToolResult
from tidaltolabs.agent_core.errors import ToolExecutionError
from tidaltolabs.agent_core.policy import ToolRiskLevel
from tidaltolabs.agent_core.tools.spec import ToolSpec


def _resolve_package_version() -> str:
    try:
        return importlib.metadata.version("tidaltolabs-agent-core")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"


def _parse_mcp_sse_response(text: str, expected_id: int | str | None) -> dict[str, Any]:
    """按空行分块聚合 SSE 事件的多行 data 字段，并严格匹配 JSON-RPC 响应 id。"""
    normalized = text.replace("\r\n", "\n")
    blocks = normalized.split("\n\n")
    parsed_objects: list[dict[str, Any]] = []
    for block in blocks:
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("data:"):
                raw_data = line[5:]
                if raw_data.startswith(" "):
                    raw_data = raw_data[1:]
                data_lines.append(raw_data)
        if not data_lines:
            continue
        raw = "\n".join(data_lines).strip()
        if not raw or raw == "[DONE]":
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            parsed_objects.append(obj)

    if expected_id is not None:
        for obj in parsed_objects:
            if obj.get("id") == expected_id:
                return obj
        if parsed_objects:
            raise ToolExecutionError(
                f"MCP SSE response id mismatch: expected {expected_id!r}",
                error_code="MCP_RPC_ID_MISMATCH",
            )
        return {}
    return parsed_objects[-1] if parsed_objects else {}


@dataclass(frozen=True, kw_only=True)
class McpAdapterConfig:
    """McpToolAdapter 声明式连接与会话配置参数。"""

    modes: Iterable[str] = ()
    pack: str = "mcp"
    tool_prefix: str = ""
    risk_level: ToolRiskLevel = ToolRiskLevel.READ
    headers_provider: (
        Callable[[AgentContext | None], Awaitable[Mapping[str, str]] | Mapping[str, str]] | None
    ) = None
    timeout_sec: float = 30.0
    http_client: httpx.AsyncClient | None = None
    isolate_session_per_user: bool = True
    max_sessions: int = 512


class McpToolAdapter:
    """通用 Streamable HTTP MCP 客户端适配器（支持唯一 RPC ID、多行 SSE 聚合与按用户会话隔离）。"""

    def __init__(
        self,
        name: str,
        url: str,
        *,
        config: McpAdapterConfig | None = None,
    ) -> None:
        cfg = config or McpAdapterConfig()
        self._name = name
        self._url = url
        self._modes = frozenset(cfg.modes)
        self._pack = cfg.pack
        self._tool_prefix = cfg.tool_prefix
        self._risk_level = cfg.risk_level
        self._headers_provider = cfg.headers_provider
        self._timeout_sec = cfg.timeout_sec
        self._external_client = cfg.http_client
        self._owned_client: httpx.AsyncClient | None = None
        self._isolate_session_per_user = cfg.isolate_session_per_user
        self._max_sessions = max(1, int(cfg.max_sessions))
        self._sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._id_counter = itertools.count(1)

    def _next_rpc_id(self) -> int:
        return next(self._id_counter)

    def _scope_key(self, ctx: AgentContext | None) -> str:
        if ctx is not None and self._isolate_session_per_user:
            return f"user:{ctx.user_id}"
        return "_shared"

    def _scope_state(self, scope_key: str) -> dict[str, Any]:
        st = self._sessions.get(scope_key)
        if st is None:
            while len(self._sessions) >= self._max_sessions:
                # LRU 淘汰跳过正在初始化或持锁的会话条目，避免并发初始化竞态
                evict_key: str | None = None
                for k, entry in self._sessions.items():
                    lock = entry.get("lock")
                    if lock is None or not lock.locked():
                        evict_key = k
                        break
                if evict_key is None:
                    break
                self._sessions.pop(evict_key, None)
            st = {"session_id": None, "initialized": False, "lock": asyncio.Lock()}
            self._sessions[scope_key] = st
        else:
            self._sessions.move_to_end(scope_key)
        return st

    @property
    def adapter_id(self) -> str:
        return f"mcp:{self._name}"

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.AsyncClient(timeout=self._timeout_sec)
        return self._owned_client

    async def _build_headers(self, ctx: AgentContext | None, scope_key: str) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        session_id = self._scope_state(scope_key)["session_id"]
        if session_id:
            headers["Mcp-Session-Id"] = str(session_id)
        if self._headers_provider is not None:
            extra = self._headers_provider(ctx)
            if inspect.isawaitable(extra):
                extra = await extra
            headers.update({str(k): str(v) for k, v in extra.items()})
        return headers

    async def _post_jsonrpc(
        self,
        payload: dict[str, Any],
        ctx: AgentContext | None,
        scope_key: str,
    ) -> tuple[httpx.Response, dict[str, Any]]:
        client = self._get_client()
        scope = self._scope_state(scope_key)
        headers = await self._build_headers(ctx, scope_key)
        resp = await client.post(self._url, headers=headers, json=payload, timeout=self._timeout_sec)
        sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
        if sid:
            scope["session_id"] = sid
        if resp.status_code < 200 or resp.status_code >= 300:
            return resp, {}
        if not resp.text.strip():
            return resp, {}
        ctype = (resp.headers.get("content-type") or "").lower()
        expected_id = payload.get("id")
        if "text/event-stream" in ctype:
            data_obj = _parse_mcp_sse_response(resp.text, expected_id)
        else:
            raw_json = resp.json()
            if isinstance(raw_json, dict):
                if expected_id is not None and "id" in raw_json and raw_json.get("id") != expected_id:
                    raise ToolExecutionError(
                        f"MCP response id mismatch: expected {expected_id!r}, got {raw_json.get('id')!r}",
                        error_code="MCP_RPC_ID_MISMATCH",
                    )
                data_obj = raw_json
            else:
                data_obj = {}
        return resp, data_obj

    async def _ensure_initialized(self, ctx: AgentContext | None, scope_key: str) -> None:
        scope = self._scope_state(scope_key)
        if scope["initialized"]:
            return
        async with scope["lock"]:
            if scope["initialized"]:
                return
            init_payload = {
                "jsonrpc": "2.0",
                "id": self._next_rpc_id(),
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "tidaltolabs-agent-core", "version": _resolve_package_version()},
                },
            }
            resp, data_obj = await self._post_jsonrpc(init_payload, ctx, scope_key)
            if resp.status_code in (404, 405, 501) and scope["session_id"] is None:
                scope["initialized"] = True
                return
            if resp.status_code < 200 or resp.status_code >= 300:
                raise ToolExecutionError(
                    f"MCP {self._name} initialize returned HTTP {resp.status_code}",
                    error_code="MCP_HTTP_ERROR",
                )
            err = data_obj.get("error")
            if isinstance(err, Mapping):
                if err.get("code") == -32601 and scope["session_id"] is None:
                    scope["initialized"] = True
                    return
                raise ToolExecutionError(
                    f"MCP initialize error: {err.get('message', 'unknown')}",
                    error_code="MCP_RPC_ERROR",
                )
            client = self._get_client()
            headers = await self._build_headers(ctx, scope_key)
            try:
                notify_resp = await client.post(
                    self._url,
                    headers=headers,
                    json={"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                    timeout=self._timeout_sec,
                )
                if notify_resp.status_code >= 400:
                    raise ToolExecutionError(
                        f"MCP {self._name} notifications/initialized returned HTTP {notify_resp.status_code}",
                        error_code="MCP_HTTP_ERROR",
                    )
            except ToolExecutionError:
                scope["session_id"] = None
                scope["initialized"] = False
                raise
            except Exception as exc:
                scope["session_id"] = None
                scope["initialized"] = False
                raise ToolExecutionError(
                    f"MCP {self._name} failed to send notifications/initialized: {exc}",
                    error_code="MCP_INIT_NOTIFY_ERROR",
                ) from exc
            scope["initialized"] = True

    async def _rpc(self, method: str, params: dict[str, Any], ctx: AgentContext | None) -> dict[str, Any]:
        scope_key = self._scope_key(ctx)
        scope = self._scope_state(scope_key)
        await self._ensure_initialized(ctx, scope_key)
        req_id = self._next_rpc_id()
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        used_session = scope["session_id"]
        resp, data_obj = await self._post_jsonrpc(payload, ctx, scope_key)
        if resp.status_code in (404, 410) and used_session is not None:
            async with scope["lock"]:
                if scope["session_id"] == used_session:
                    scope["session_id"] = None
                    scope["initialized"] = False
            await self._ensure_initialized(ctx, scope_key)
            retry_id = self._next_rpc_id()
            payload = {"jsonrpc": "2.0", "id": retry_id, "method": method, "params": params}
            resp, data_obj = await self._post_jsonrpc(payload, ctx, scope_key)
        if resp.status_code < 200 or resp.status_code >= 300:
            raise ToolExecutionError(
                f"MCP {self._name} returned HTTP {resp.status_code}",
                error_code="MCP_HTTP_ERROR",
            )
        if isinstance(data_obj.get("error"), Mapping):
            err = data_obj["error"]
            raise ToolExecutionError(
                f"MCP error: {err.get('message', 'unknown')}",
                error_code="MCP_RPC_ERROR",
            )
        result = data_obj.get("result")
        return dict(result) if isinstance(result, Mapping) else {}

    async def discover_tools(self, ctx: AgentContext | None = None) -> list[ToolSpec]:
        res = await self._rpc("tools/list", {}, ctx)
        specs: list[ToolSpec] = []
        for item in res.get("tools") or ():
            if not isinstance(item, Mapping):
                continue
            remote_name = str(item.get("name") or "")
            if not remote_name:
                continue
            local_name = f"{self._tool_prefix}{remote_name}"
            desc = str(item.get("description") or remote_name)
            schema = item.get("inputSchema") or {"type": "object", "properties": {}}

            async def _invoke(
                args: dict[str, Any],
                call_ctx: AgentContext,
                _rname: str = remote_name,
            ) -> ToolResult:
                call_res = await self._rpc("tools/call", {"name": _rname, "arguments": args}, call_ctx)
                is_err = bool(call_res.get("isError", False))
                contents = call_res.get("content") or ()
                texts = [
                    str(c.get("text") or "")
                    for c in contents
                    if isinstance(c, Mapping) and c.get("type") == "text"
                ]
                joined = "\n".join(t for t in texts if t) or json.dumps(call_res, ensure_ascii=False)
                return ToolResult(
                    ok=not is_err,
                    data=call_res,
                    text=joined,
                    error_code="MCP_TOOL_ERROR" if is_err else None,
                    error_message=joined if is_err else None,
                )

            specs.append(
                ToolSpec(
                    name=local_name,
                    description=desc,
                    parameters_schema=dict(schema),
                    handler=_invoke,
                    modes=self._modes,
                    risk_level=self._risk_level,
                    pack=self._pack,
                    title=remote_name,
                )
            )
        return specs

    async def aclose(self) -> None:
        if self._owned_client is not None and not self._owned_client.is_closed:
            await self._owned_client.aclose()


@dataclass(frozen=True)
class HttpApiEndpoint:
    """单条声明式 REST API 工具映射配置。"""

    name: str
    method: str
    url: str
    description: str
    parameters_schema: dict[str, Any]
    modes: frozenset[str] = field(default_factory=frozenset)
    risk_level: ToolRiskLevel = ToolRiskLevel.READ
    pack: str = "http"
    headers: dict[str, str] = field(default_factory=dict)


class HttpApiToolAdapter:
    """将 REST API 端点映射为标准 ToolSpec 的适配器。"""

    def __init__(
        self,
        adapter_id: str,
        endpoints: Iterable[HttpApiEndpoint],
        *,
        timeout_sec: float = 20.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._adapter_id = adapter_id
        self._endpoints = list(endpoints)
        self._timeout_sec = timeout_sec
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None

    @property
    def adapter_id(self) -> str:
        return self._adapter_id

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.AsyncClient(timeout=self._timeout_sec)
        return self._owned_client

    async def discover_tools(self, ctx: AgentContext | None = None) -> list[ToolSpec]:
        specs: list[ToolSpec] = []
        for ep in self._endpoints:
            async def _call(args: dict[str, Any], call_ctx: AgentContext, _ep: HttpApiEndpoint = ep) -> ToolResult:
                client = self._get_client()
                method = _ep.method.upper()
                if "{" in _ep.url:
                    path_fields = {
                        fname for _, fname, _, _ in string.Formatter().parse(_ep.url) if fname is not None
                    }
                    missing_fields = sorted(k for k in path_fields if k not in args)
                    if missing_fields:
                        return ToolResult(
                            ok=False,
                            error_code="INVALID_PATH_PARAM",
                            error_message=f"Missing required path parameters: {', '.join(missing_fields)}",
                        )
                    path_params: dict[str, str] = {}
                    for k in path_fields:
                        raw_v = str(args[k])
                        decoded_v = urllib.parse.unquote(raw_v)
                        if (
                            raw_v.strip() in {".", ".."}
                            or decoded_v.strip() in {".", ".."}
                            or "/" in raw_v
                            or "\\" in raw_v
                            or "/" in decoded_v
                            or "\\" in decoded_v
                        ):
                            return ToolResult(
                                ok=False,
                                error_code="INVALID_PATH_PARAM",
                                error_message=f"Path parameter '{k}' contains illegal traversal characters.",
                            )
                        path_params[k] = urllib.parse.quote(raw_v, safe="")
                    url = _ep.url.format(**path_params)
                    remaining_args = {k: v for k, v in args.items() if k not in path_fields}
                else:
                    url = _ep.url
                    remaining_args = dict(args)
                kwargs: dict[str, Any] = {"headers": _ep.headers, "timeout": self._timeout_sec}
                if method in ("GET", "DELETE"):
                    kwargs["params"] = remaining_args
                else:
                    kwargs["json"] = remaining_args
                resp = await client.request(method, url, **kwargs)
                ok = 200 <= resp.status_code < 300
                return ToolResult(
                    ok=ok,
                    data=resp.text,
                    text=resp.text,
                    error_code=None if ok else f"HTTP_{resp.status_code}",
                    error_message=None if ok else resp.text[:300],
                )

            specs.append(
                ToolSpec(
                    name=ep.name,
                    description=ep.description,
                    parameters_schema=ep.parameters_schema,
                    handler=_call,
                    modes=ep.modes,
                    risk_level=ep.risk_level,
                    pack=ep.pack,
                )
            )
        return specs

    async def aclose(self) -> None:
        if self._owned_client is not None and not self._owned_client.is_closed:
            await self._owned_client.aclose()
