"""工具注册表与本地/MCP/HTTP 三类标准化工具适配器。"""

from __future__ import annotations

import asyncio
import difflib
import importlib.metadata
import inspect
import json
import string
import time
import urllib.parse
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import httpx

from tidaltolabs.agent_core.context import AgentContext, ToolResult
from tidaltolabs.agent_core.errors import ToolExecutionError, ToolPolicyError
from tidaltolabs.agent_core.policy import ModeSpec, ToolRiskLevel, ToolRiskPolicy
from tidaltolabs.agent_core.sanitizer import TextSanitizer

ToolHandler = Callable[[dict[str, Any], AgentContext], Awaitable[ToolResult]]


def _resolve_package_version() -> str:
    try:
        return importlib.metadata.version("tidaltolabs-agent-core")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"


@dataclass(frozen=True)
class ToolAuditEvent:
    """工具调用或拦截后发出的标准结构化审计事件载体。"""

    tool_name: str
    pack: str = "core"
    risk_level: str = "read"
    status: Literal["ok", "warn", "error", "cached", "blocked"] = "ok"
    ok: bool = True
    masked: bool = False
    guard_passed: bool | None = None
    retry_count: int = 0
    latency_ms: int = 0
    error_code: str | None = None
    reject_reason: str | None = None
    args_summary: dict[str, Any] = field(default_factory=dict)
    result_summary: dict[str, Any] = field(default_factory=dict)
    step_id: str = ""
    parent_step_id: str | None = None
    subagent_id: str | None = None
    phase: str = ""


ToolAuditListener = Callable[[ToolAuditEvent, AgentContext], Awaitable[None]]


@dataclass(frozen=True)
class DisclosureDelta:
    """工具执行后触发的渐进式工具包/工具暴露增量。"""

    add_packs: tuple[str, ...] = ()
    add_tools: tuple[str, ...] = ()


class ToolDisclosureEffect(Protocol):
    """工具渐进式披露效果契约（由 `ProgressiveDisclosureHook` 在工具执行后统一调度）。"""

    def apply(self, arguments: Mapping[str, Any], ctx: AgentContext) -> DisclosureDelta: ...


@dataclass(frozen=True)
class ToolSpec:
    """工具注册契约（同时服务于模型 Schema 露出与控制平面调度）。"""

    name: str
    description: str
    parameters_schema: dict[str, Any]
    handler: ToolHandler
    modes: frozenset[str] = field(default_factory=frozenset)
    risk_level: ToolRiskLevel = ToolRiskLevel.READ
    pack: str = "core"
    stage: str = ""
    cacheable: bool = False
    allowed_roles: frozenset[str] | None = None
    title: str = ""
    display_title: str = ""
    hidden_in_ui: bool = False
    is_meta: bool = False
    concurrency_safe: bool | None = None
    concurrency_group: str | None = None
    domain: str = ""
    result_scale: Literal["single", "paged", "bounded", "none"] = "none"
    produces_entities: tuple[str, ...] = ()
    not_a_producer: bool = False
    effect: ToolDisclosureEffect | None = None

    @property
    def effective_display_title(self) -> str:
        """返回面向终端用户的短目的标题（优先级：display_title > title > name）。"""
        return self.display_title or self.title or self.name

    @property
    def is_hidden_in_ui(self) -> bool:
        """判断是否应在终端/IM 过程卡片中隐藏该工具步骤。"""
        return bool(self.hidden_in_ui or self.is_meta)

    @property
    def is_concurrency_safe(self) -> bool:
        """判断是否可与其他只读/幂等工具并发执行（未显式声明时仅对 READ 级别启用并发）。"""
        if self.concurrency_safe is not None:
            return self.concurrency_safe
        return self.risk_level == ToolRiskLevel.READ


class ToolAdapter(Protocol):
    """外部或本地工具来源适配器协议。"""

    @property
    def adapter_id(self) -> str: ...

    async def discover_tools(self, ctx: AgentContext | None = None) -> list[ToolSpec]: ...

    async def aclose(self) -> None: ...


def local_tool(
    *,
    name: str,
    description: str,
    parameters_schema: dict[str, Any],
    modes: Iterable[str] = (),
    risk_level: ToolRiskLevel = ToolRiskLevel.READ,
    pack: str = "core",
    stage: str = "",
    cacheable: bool = False,
    allowed_roles: Iterable[str] | None = None,
    title: str = "",
    display_title: str = "",
    hidden_in_ui: bool = False,
    is_meta: bool = False,
    concurrency_safe: bool | None = None,
    concurrency_group: str | None = None,
    domain: str = "",
    result_scale: Literal["single", "paged", "bounded", "none"] = "none",
    produces_entities: Iterable[str] = (),
    not_a_producer: bool = False,
    effect: ToolDisclosureEffect | None = None,
) -> Callable[[ToolHandler], ToolSpec]:
    """将异步处理函数声明式包装为 ToolSpec 的装饰器。"""

    def _decorator(fn: ToolHandler) -> ToolSpec:
        return ToolSpec(
            name=name,
            description=description,
            parameters_schema=parameters_schema,
            handler=fn,
            modes=frozenset(modes),
            risk_level=risk_level,
            pack=pack,
            stage=stage,
            cacheable=cacheable,
            allowed_roles=frozenset(allowed_roles) if allowed_roles is not None else None,
            title=title or name,
            display_title=display_title,
            hidden_in_ui=hidden_in_ui,
            is_meta=is_meta,
            concurrency_safe=concurrency_safe,
            concurrency_group=concurrency_group,
            domain=domain,
            result_scale=result_scale,
            produces_entities=tuple(produces_entities),
            not_a_producer=not_a_producer,
            effect=effect,
        )

    return _decorator


class LocalToolAdapter:
    """本地 Python ToolSpec 集合适配器。"""

    def __init__(self, adapter_id: str, tools: Iterable[ToolSpec] = ()) -> None:
        self._adapter_id = adapter_id
        self._tools = list(tools)

    @property
    def adapter_id(self) -> str:
        return self._adapter_id

    def add(self, spec: ToolSpec) -> None:
        self._tools.append(spec)

    async def discover_tools(self, ctx: AgentContext | None = None) -> list[ToolSpec]:
        return list(self._tools)

    async def aclose(self) -> None:
        return None


class McpToolAdapter:
    """通用 Streamable HTTP MCP 客户端适配器（支持 tools/list 自动发现与 tools/call 代理）。"""

    def __init__(
        self,
        *,
        name: str,
        url: str,
        modes: Iterable[str] = (),
        pack: str = "mcp",
        tool_prefix: str = "",
        risk_level: ToolRiskLevel = ToolRiskLevel.READ,
        headers_provider: (
            Callable[[AgentContext | None], Awaitable[Mapping[str, str]] | Mapping[str, str]] | None
        ) = None,
        timeout_sec: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
        isolate_session_per_user: bool = True,
        max_sessions: int = 512,
    ) -> None:
        self._name = name
        self._url = url
        self._modes = frozenset(modes)
        self._pack = pack
        self._tool_prefix = tool_prefix
        self._risk_level = risk_level
        self._headers_provider = headers_provider
        self._timeout_sec = timeout_sec
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None
        self._isolate_session_per_user = isolate_session_per_user
        self._max_sessions = max(1, int(max_sessions))
        self._sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def _scope_key(self, ctx: AgentContext | None) -> str:
        if ctx is not None and self._isolate_session_per_user:
            return f"user:{ctx.user_id}"
        return "_shared"

    def _scope_state(self, scope_key: str) -> dict[str, Any]:
        st = self._sessions.get(scope_key)
        if st is None:
            while len(self._sessions) >= self._max_sessions:
                self._sessions.popitem(last=False)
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
        data_obj: dict[str, Any] = {}
        if "text/event-stream" in ctype:
            for line in resp.text.replace("\r\n", "\n").split("\n"):
                if line.startswith("data:"):
                    raw = line[5:].strip()
                    if raw and raw != "[DONE]":
                        data_obj = json.loads(raw)
        else:
            data_obj = resp.json()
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
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "tidaltolabs-agent-core", "version": _resolve_package_version()},
                },
            }
            resp, data_obj = await self._post_jsonrpc(init_payload, ctx, scope_key)
            if resp.status_code in (404, 405, 501) and scope["session_id"] is None:
                # 兼容无状态且未实现 initialize 握手的轻量 JSON-RPC MCP 服务端
                scope["initialized"] = True
                return
            if resp.status_code < 200 or resp.status_code >= 300:
                raise ToolExecutionError(
                    f"MCP {self._name} initialize 返回 HTTP {resp.status_code}",
                    error_code="MCP_HTTP_ERROR",
                )
            err = data_obj.get("error")
            if isinstance(err, Mapping):
                if err.get("code") == -32601 and scope["session_id"] is None:
                    scope["initialized"] = True
                    return
                raise ToolExecutionError(
                    f"MCP initialize 错误: {err.get('message', 'unknown')}",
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
                        f"MCP {self._name} notifications/initialized 返回 HTTP {notify_resp.status_code}",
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
                    f"MCP {self._name} 发送 notifications/initialized 失败: {exc}",
                    error_code="MCP_INIT_NOTIFY_ERROR",
                ) from exc
            scope["initialized"] = True

    async def _rpc(self, method: str, params: dict[str, Any], ctx: AgentContext | None) -> dict[str, Any]:
        scope_key = self._scope_key(ctx)
        scope = self._scope_state(scope_key)
        await self._ensure_initialized(ctx, scope_key)
        payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        used_session = scope["session_id"]
        resp, data_obj = await self._post_jsonrpc(payload, ctx, scope_key)
        if resp.status_code in (404, 410) and used_session is not None:
            # 会话过期在互斥锁下核对当前失效 session 后安全清理并重建（避免并发覆盖新会话）
            async with scope["lock"]:
                if scope["session_id"] == used_session:
                    scope["session_id"] = None
                    scope["initialized"] = False
            await self._ensure_initialized(ctx, scope_key)
            resp, data_obj = await self._post_jsonrpc(payload, ctx, scope_key)
        if resp.status_code < 200 or resp.status_code >= 300:
            raise ToolExecutionError(f"MCP {self._name} 返回 HTTP {resp.status_code}", error_code="MCP_HTTP_ERROR")
        if isinstance(data_obj.get("error"), Mapping):
            err = data_obj["error"]
            raise ToolExecutionError(
                f"MCP 错误: {err.get('message', 'unknown')}",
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
                            error_message=f"缺少必填路径参数: {', '.join(missing_fields)}",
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
                                error_message=f"路径参数 `{k}` 包含非法遍历片段，已拒绝请求。",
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


class ToolRegistry:
    """支持模式隔离、风险策略门禁、pack 筛选与全路径结构化审计回调的统一工具注册表。"""

    def __init__(self, *, sanitizer: TextSanitizer | None = None) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._audit_listeners: list[tuple[str | None, ToolAuditListener]] = []
        self._sanitizer = sanitizer or TextSanitizer()

    @property
    def sanitizer(self) -> TextSanitizer:
        """只读返回注册表关联的文本与载荷脱敏器。"""
        return self._sanitizer

    def add_audit_listener(
        self,
        listener: ToolAuditListener,
        *,
        key: str | None = None,
    ) -> None:
        """注册结构化 `ToolAuditEvent` 异步审计监听器；传入 `key` 时支持幂等覆写。"""
        if key is not None:
            for idx, (existing_key, _) in enumerate(self._audit_listeners):
                if existing_key == key:
                    self._audit_listeners[idx] = (key, listener)
                    return
            self._audit_listeners.append((key, listener))
            return
        if all(existing_listener is not listener for _, existing_listener in self._audit_listeners):
            self._audit_listeners.append((None, listener))

    def remove_audit_listener(
        self,
        listener: ToolAuditListener | None = None,
        *,
        key: str | None = None,
    ) -> None:
        """按监听器引用或具名 `key` 移除已注册的结构化审计监听器。"""
        if key is not None:
            self._audit_listeners = [(k, fn) for k, fn in self._audit_listeners if k != key]
            return
        if listener is not None:
            self._audit_listeners = [(k, fn) for k, fn in self._audit_listeners if fn is not listener]

    def register(self, spec: ToolSpec, *, risk_policy: ToolRiskPolicy | None = None) -> None:
        """注册工具并执行可选风险策略静态校验。"""
        if risk_policy is not None:
            risk_policy.validate_registration(spec)
        self._tools[spec.name] = spec

    def validate_against_mode(self, spec: ToolSpec, mode: ModeSpec) -> None:
        """校验工具是否符合目标模式的 RiskPolicy。"""
        mode.risk_policy.validate_registration(spec)

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_all_specs(self) -> list[ToolSpec]:
        """返回已注册全部工具定义列表的只读快照。"""
        return list(self._tools.values())

    def list_tools(
        self,
        mode: ModeSpec,
        ctx: AgentContext,
        *,
        packs: Iterable[str] | None = None,
        exclude_names: Iterable[str] = (),
    ) -> list[ToolSpec]:
        """按模式归属、准入策略、风险策略与 ToolPack 返回可见工具清单。"""
        pack_set = set(packs) if packs is not None else None
        excluded = set(exclude_names)
        out: list[ToolSpec] = []
        for spec in self._tools.values():
            if spec.name in excluded:
                continue
            if spec.modes and mode.name not in spec.modes:
                continue
            if pack_set is not None and spec.pack not in pack_set:
                continue
            if not mode.access_policy.can_use_tool(spec, ctx):
                continue
            if mode.risk_policy.check_execution(spec, {}, ctx) == "deny":
                continue
            out.append(spec)
        return out

    def list_tools_by_stage(
        self,
        mode: ModeSpec,
        ctx: AgentContext,
        stage: str,
        *,
        exclude_names: Iterable[str] = (),
    ) -> list[ToolSpec]:
        """按阶段标识筛选当前模式与角色可见工具清单。"""
        target = str(stage or "").strip()
        if not target:
            return []
        return [
            spec
            for spec in self.list_tools(mode, ctx, exclude_names=exclude_names)
            if spec.stage == target
        ]

    @staticmethod
    def suggest_tool_names(
        unknown_name: str,
        allowed_names: Iterable[str],
        *,
        limit: int = 3,
    ) -> list[str]:
        """针对未知工具名生成近似候选建议（编辑距离优先，下划线词元重合度兜底）。"""
        candidates = list(allowed_names)
        if not candidates or not unknown_name:
            return []
        suggested = difflib.get_close_matches(unknown_name, candidates, n=limit, cutoff=0.35)
        if not suggested:
            req_tokens = {tok for tok in unknown_name.lower().split("_") if tok}
            if req_tokens:
                scored = sorted(
                    (
                        (len(req_tokens & {t for t in cand.lower().split("_") if t}), cand)
                        for cand in candidates
                    ),
                    key=lambda item: item[0],
                    reverse=True,
                )
                suggested = [cand for score, cand in scored if score > 0][:limit]
        return suggested

    @staticmethod
    def to_openai_tools(specs: Iterable[ToolSpec]) -> list[dict[str, Any]]:
        """将 ToolSpec 列表转换为 OpenAI/Chat 兼容 tool schema。"""
        return [
            {
                "type": "function",
                "function": {
                    "name": s.name,
                    "description": s.description,
                    "parameters": s.parameters_schema,
                },
            }
            for s in specs
        ]

    async def dispatch(
        self,
        name: str,
        args: dict[str, Any],
        mode: ModeSpec,
        ctx: AgentContext,
        *,
        excluded_names: Iterable[str] = (),
    ) -> ToolResult:
        """执行前二次校验（模式、准入、风险策略），调用工具处理器并全路径触发结构化审计回调。"""
        started = time.monotonic()
        spec = self._tools.get(name)
        if spec is None or name in set(excluded_names):
            allowed_names = [
                s.name for s in self.list_tools(mode, ctx, exclude_names=excluded_names)
            ]
            suggested = self.suggest_tool_names(name, allowed_names)
            suggest_part = f"最接近候选工具：{', '.join(suggested)}。" if suggested else ""
            avail_part = f"当前模式合法工具：{', '.join(allowed_names)}" if allowed_names else ""
            err_msg = f"未知工具：{name}。{suggest_part}{avail_part}".strip()
            res = ToolResult(
                ok=False,
                error_code="TOOL_NOT_FOUND",
                error_message=err_msg,
                summary={
                    "unknown_tool": name,
                    "suggested_tools": suggested,
                    "available_tools": allowed_names,
                },
            )
            await self._emit_audit(
                name,
                args,
                ctx,
                res,
                started,
                spec=spec,
                status_override="blocked",
                reject_reason="TOOL_NOT_FOUND",
            )
            return res

        if spec.modes and mode.name not in spec.modes:
            err_res = ToolResult(
                ok=False,
                error_code="CROSS_MODE_TOOL_FORBIDDEN",
                error_message=f"工具 {name} 禁止在模式 {mode.name!r} 下调用",
            )
            await self._emit_audit(
                name,
                args,
                ctx,
                err_res,
                started,
                spec=spec,
                status_override="blocked",
                reject_reason="CROSS_MODE_TOOL_FORBIDDEN",
            )
            raise ToolPolicyError(
                f"工具 {name} 禁止在模式 {mode.name!r} 下调用",
                error_code="CROSS_MODE_TOOL_FORBIDDEN",
            )

        if not mode.access_policy.can_use_tool(spec, ctx):
            res = ToolResult(ok=False, error_code="TOOL_ACCESS_DENIED", error_message=f"无权调用工具: {name}")
            await self._emit_audit(
                name,
                args,
                ctx,
                res,
                started,
                spec=spec,
                status_override="blocked",
                reject_reason="TOOL_ACCESS_DENIED",
            )
            return res

        verdict = mode.risk_policy.check_execution(spec, args, ctx)
        if verdict == "deny":
            res = ToolResult(ok=False, error_code="TOOL_RISK_DENIED", error_message=f"风险策略禁止执行工具: {name}")
            await self._emit_audit(
                name,
                args,
                ctx,
                res,
                started,
                spec=spec,
                status_override="blocked",
                reject_reason="TOOL_RISK_DENIED",
            )
            return res

        try:
            res = await spec.handler(args, ctx)
        except Exception as exc:
            res = ToolResult(
                ok=False,
                error_code="TOOL_EXECUTION_ERROR",
                error_message=f"工具执行失败: {exc}",
            )
        await self._emit_audit(name, args, ctx, res, started, spec=spec)
        return res

    async def emit_audit_event(self, event: ToolAuditEvent, ctx: AgentContext) -> None:
        """向全部结构化审计监听器广播标准 `ToolAuditEvent`。"""
        for _, listener in list(self._audit_listeners):
            await listener(event, ctx)

    async def _emit_audit(
        self,
        name: str,
        args: dict[str, Any],
        ctx: AgentContext,
        res: ToolResult,
        started: float,
        *,
        spec: ToolSpec | None = None,
        status_override: Literal["ok", "warn", "error", "cached", "blocked"] | None = None,
        reject_reason: str | None = None,
    ) -> None:
        latency_ms = int((time.monotonic() - started) * 1000)
        if not self._audit_listeners:
            return
        clean_args = self._sanitizer.sanitize_payload(args or {}, max_depth=4, max_items=40, max_str_len=500)
        clean_summary = self._sanitizer.sanitize_payload(res.summary or {}, max_depth=4, max_items=40, max_str_len=500)
        resolved_status: Literal["ok", "warn", "error", "cached", "blocked"] = status_override or (
            "ok" if res.ok else "error"
        )
        ev = ToolAuditEvent(
            tool_name=name,
            pack=spec.pack if spec is not None else "core",
            risk_level=spec.risk_level.value if spec is not None else "read",
            status=resolved_status,
            ok=res.ok,
            masked=bool(res.summary.get("masked", False)) if isinstance(res.summary, Mapping) else False,
            guard_passed=res.summary.get("guard_passed") if isinstance(res.summary, Mapping) else None,
            retry_count=int(res.summary.get("retry_count", 0) or 0) if isinstance(res.summary, Mapping) else 0,
            latency_ms=latency_ms,
            error_code=res.error_code,
            reject_reason=reject_reason,
            args_summary=clean_args if isinstance(clean_args, dict) else {},
            result_summary=clean_summary if isinstance(clean_summary, dict) else {},
            step_id=ctx.current_step_id,
            parent_step_id=ctx.parent_step_id,
            subagent_id=ctx.subagent_id,
            phase=ctx.phase or (spec.stage if spec is not None else ""),
        )
        await self.emit_audit_event(ev, ctx)
