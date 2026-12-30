"""离线回放专用只读工具桩注册表构建器（C96 Fail-Closed 双重熔断）。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from tidaltolabs.agent_core.checkpoint.spec import _validate_safe_identifier
from tidaltolabs.agent_core.context import AgentContext, ToolResult
from tidaltolabs.agent_core.policy import ToolRiskLevel
from tidaltolabs.agent_core.tools import ToolHandler, ToolRegistry, ToolSpec


class ReadonlyStubInvocationError(RuntimeError):
    """只读回放桩被真实执行时抛出的硬熔断异常（严禁触发真实工具逻辑或外部 I/O）。"""

    def __init__(self, tool_name: str, message: str | None = None) -> None:
        self.tool_name: str = tool_name
        super().__init__(
            message
            or (
                f"Read-only replay stub tool {tool_name!r} must never be executed directly; "
                "ensure ShadowWriteInterceptor and ToolRecordReplayInterceptor short-circuit all calls."
            )
        )


def _make_readonly_stub_handler(tool_name: str) -> ToolHandler:
    """为单个工具名构造纯内存、零 I/O 的阻断式异步桩处理器。"""

    async def _stub_handler(args: dict[str, object], ctx: AgentContext) -> ToolResult:
        _ = (args, ctx)
        raise ReadonlyStubInvocationError(tool_name)

    return _stub_handler


def _validate_stub_tool_names(tool_names: Iterable[str]) -> list[str]:
    """校验只读桩工具名列表非空、无重复且均满足安全标识符规范。"""
    if isinstance(tool_names, (str, bytes)):
        raise ValueError("tool_names must be an iterable of tool names, not a string")
    validated: list[str] = []
    seen: set[str] = set()
    for raw_name in tool_names:
        name = _validate_safe_identifier(raw_name, field_name="tool_name")
        if name in seen:
            raise ValueError(f"Duplicate tool name in readonly stub registry: {name!r}")
        seen.add(name)
        validated.append(name)
    if not validated:
        raise ValueError("tool_names must contain at least one tool name")
    return validated


def build_readonly_stub_registry(
    tool_names: Iterable[str],
    *,
    descriptions: Mapping[str, str] | None = None,
) -> ToolRegistry:
    """构造仅含只读阻断桩的 `ToolRegistry`（全部工具固定为 `ToolRiskLevel.READ`）。

    所有注册的异步 `handler` 内部严禁执行任何外部 I/O，一经触达立即抛出
    `ReadonlyStubInvocationError(tool_name)`；配合 `order=0 ShadowWriteInterceptor`
    与 `order=1 ToolRecordReplayInterceptor(on_miss="fail_closed")` 实现双重熔断。
    """
    if descriptions is not None and not isinstance(descriptions, Mapping):
        raise ValueError("descriptions must be a mapping of tool name to description or None")

    names = _validate_stub_tool_names(tool_names)
    registry = ToolRegistry()
    for name in names:
        raw_desc = descriptions.get(name) if descriptions is not None else None
        if raw_desc is None:
            desc = f"Read-only offline replay stub for tool '{name}'."
        else:
            if not isinstance(raw_desc, str):
                raise ValueError(
                    f"descriptions[{name!r}] must be a string, got {type(raw_desc).__name__}"
                )
            desc = raw_desc.strip() or f"Read-only offline replay stub for tool '{name}'."
        registry.register(
            ToolSpec(
                name=name,
                description=desc,
                parameters_schema={"type": "object", "additionalProperties": True},
                handler=_make_readonly_stub_handler(name),
                risk_level=ToolRiskLevel.READ,
                title=name,
                scope_key="readonly_stub",
            )
        )
    return registry


__all__ = [
    "ReadonlyStubInvocationError",
    "build_readonly_stub_registry",
]
