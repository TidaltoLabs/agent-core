"""模式规格、准入策略与四级工具风险策略定义。"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, Protocol

from tidaltolabs.agent_core.context import freeze_json_value
from tidaltolabs.agent_core.errors import ModeAccessError, ToolPolicyError

if TYPE_CHECKING:
    from tidaltolabs.agent_core.context import AgentContext
    from tidaltolabs.agent_core.tools import ToolSpec


class ToolRiskLevel(str, Enum):
    """四级工具风险声明。"""

    READ = "read"
    SAFE_WRITE = "safe_write"
    APPROVAL_REQUIRED = "approval_required"
    FORBIDDEN = "forbidden"


RiskVerdict = Literal["allow", "require_approval", "deny"]

_DEFAULT_WRITE_VERB_RE = re.compile(
    r"^(?:[a-z]+_)?(create|update|delete|remove|drop|alter|insert|upsert|trigger|start|stop|restart|modify|write|edit|grant|revoke)(?:_|$)",
    re.IGNORECASE,
)
_DEFAULT_MID_WRITE_VERB_RE = re.compile(
    r"(?:^|_)(delete|drop|alter|insert|upsert|trigger|restart|modify|write|edit|revoke)(?:_|$)",
    re.IGNORECASE,
)


class ToolRiskPolicy(Protocol):
    """工具注册与执行期风险策略接口。"""

    def validate_registration(self, spec: ToolSpec) -> None: ...

    def check_execution(self, spec: ToolSpec, args: dict[str, Any], ctx: AgentContext) -> RiskVerdict: ...


class StandardRiskPolicy:
    """标准四级风险策略：READ/SAFE_WRITE 直接放行，APPROVAL_REQUIRED 需人工确认，FORBIDDEN 拒绝。"""

    def validate_registration(self, spec: ToolSpec) -> None:
        if spec.risk_level == ToolRiskLevel.FORBIDDEN:
            raise ToolPolicyError(f"Registering FORBIDDEN tool is not allowed: {spec.name}")

    def check_execution(self, spec: ToolSpec, args: dict[str, Any], ctx: AgentContext) -> RiskVerdict:
        if spec.risk_level == ToolRiskLevel.FORBIDDEN:
            return "deny"
        if spec.risk_level == ToolRiskLevel.APPROVAL_REQUIRED:
            return "require_approval"
        return "allow"


class ReadOnlyPolicy:
    """严格只读策略：物理拦截非 READ 级别工具及含写入动词（前缀与中缀）命名的工具。"""

    def __init__(
        self,
        forbidden_name_pattern: re.Pattern[str] = _DEFAULT_WRITE_VERB_RE,
        forbidden_mid_pattern: re.Pattern[str] | None = _DEFAULT_MID_WRITE_VERB_RE,
    ) -> None:
        self._pattern = forbidden_name_pattern
        self._mid_pattern = forbidden_mid_pattern

    def _is_forbidden_name(self, name: str) -> bool:
        if self._pattern.search(name):
            return True
        if self._mid_pattern is not None and self._mid_pattern.search(name):
            return True
        return False

    def validate_registration(self, spec: ToolSpec) -> None:
        if spec.risk_level != ToolRiskLevel.READ:
            raise ToolPolicyError(
                f"Read-only mode forbids registering non-READ tool: {spec.name} ({spec.risk_level.value})"
            )
        if self._is_forbidden_name(spec.name):
            raise ToolPolicyError(f"Read-only mode forbids registering tool with write verb: {spec.name}")

    def check_execution(self, spec: ToolSpec, args: dict[str, Any], ctx: AgentContext) -> RiskVerdict:
        if spec.risk_level != ToolRiskLevel.READ or self._is_forbidden_name(spec.name):
            return "deny"
        return "allow"


class AccessPolicy(Protocol):
    """模式与工具角色准入策略接口。"""

    def check_mode_access(self, mode: str, principal: Any) -> None: ...

    def can_use_tool(self, spec: ToolSpec, ctx: AgentContext) -> bool: ...


class AllowAllAccessPolicy:
    """默认全放行准入策略（适用于单租户或开放助手模式）。"""

    def check_mode_access(self, mode: str, principal: Any) -> None:
        return None

    def can_use_tool(self, spec: ToolSpec, ctx: AgentContext) -> bool:
        return True


class RoleBasedAccessPolicy:
    """基于角色集合的模式与工具隔离策略（支持 duck-typed principal.role_codes）。"""

    def __init__(
        self,
        *,
        allowed_roles: frozenset[str] | None = None,
        super_roles: frozenset[str] = frozenset({"SUPER_ADMIN", "ADMIN"}),
    ) -> None:
        self._allowed_roles = allowed_roles
        self._super_roles = super_roles

    @staticmethod
    def _extract_roles(principal: Any) -> set[str]:
        if principal is None:
            return set()
        if isinstance(principal, dict):
            raw = principal.get("role_codes") or principal.get("roles") or ()
            return {str(r) for r in raw}
        raw = getattr(principal, "role_codes", None) or getattr(principal, "roles", None) or ()
        return {str(r) for r in raw}

    def check_mode_access(self, mode: str, principal: Any) -> None:
        if self._allowed_roles is None:
            return None
        roles = self._extract_roles(principal)
        if roles & self._super_roles:
            return None
        if not (roles & self._allowed_roles):
            raise ModeAccessError(f"Principal is not authorized to access mode {mode!r}")

    def can_use_tool(self, spec: ToolSpec, ctx: AgentContext) -> bool:
        if spec.allowed_roles is None:
            return True
        roles = self._extract_roles(ctx.principal)
        if roles & self._super_roles:
            return True
        return bool(roles & spec.allowed_roles)


@dataclass(frozen=True, kw_only=True)
class ModeSpec:
    """模式定义规格：绑定不可变系统前缀、策略、只读模型槽位与循环预算。"""

    name: str
    system_prompt: str | Callable[[AgentContext], str]
    description: str = ""
    access_policy: AccessPolicy = field(default_factory=AllowAllAccessPolicy)
    risk_policy: ToolRiskPolicy = field(default_factory=StandardRiskPolicy)
    model_slots: Mapping[str, str] = field(
        default_factory=lambda: freeze_json_value(
            {
                "main": "chat.main",
                "subagent": "chat.subagent",
                "compactor": "chat.compactor",
                "guard_decision": "decision.guard",
                "router_decision": "decision.router",
            }
        )
    )
    default_max_steps: int = 16
    context_window_budget: int | None = None
    max_single_tool_result_chars: int | None = None
    allow_subagent: bool = True

    def __post_init__(self) -> None:
        # 使用兼容 stdlib/jsonschema 的 FrozenDict 防御性冻结，杜绝跨租户运行期原地污染
        object.__setattr__(self, "model_slots", freeze_json_value(dict(self.model_slots)))

    def resolve_system_prompt(self, ctx: AgentContext) -> str:
        """获取静态系统前缀提示词。"""
        if callable(self.system_prompt):
            return self.system_prompt(ctx)
        return self.system_prompt
