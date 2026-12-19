"""工具规格定义、审计事件载体、渐进披露效果协议与本地适配器。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from tidaltolabs.agent_core.context import AgentContext, ToolResult, freeze_json_value
from tidaltolabs.agent_core.policy import ToolRiskLevel

ToolHandler = Callable[[dict[str, Any], AgentContext], Awaitable[ToolResult]]
ScopeKeyResolver = Callable[[dict[str, Any], AgentContext], str]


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


@dataclass(frozen=True, kw_only=True)
class ToolSpec:
    """工具注册契约（同时服务于模型 Schema 露出、熔断作用域与控制平面调度）。"""

    name: str
    description: str
    parameters_schema: Mapping[str, Any]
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
    scope_key: str = "default"
    scope_key_resolver: ScopeKeyResolver | None = None
    timeout_sec: float | None = None

    def __post_init__(self) -> None:
        # 递归冻结 parameters_schema，防止运行时或下游跨租户原地篡改
        object.__setattr__(self, "parameters_schema", freeze_json_value(self.parameters_schema))

    def resolve_scope_key(self, args: dict[str, Any], ctx: AgentContext) -> str:
        """统一解析并归一化该次工具调用的局部熔断作用域键。"""
        raw = self.scope_key_resolver(args, ctx) if self.scope_key_resolver is not None else self.scope_key
        return (str(raw or "").strip()) or "default"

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
    scope_key: str = "default",
    scope_key_resolver: ScopeKeyResolver | None = None,
    timeout_sec: float | None = None,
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
            scope_key=scope_key,
            scope_key_resolver=scope_key_resolver,
            timeout_sec=timeout_sec,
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
