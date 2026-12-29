"""纯声明式 Checkpoint 覆盖应用与策略单调收紧包装器（C86）。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import Any

from tidaltolabs.agent_core.checkpoint.bundle import (
    ALLOWED_SAFETY_BUDGET_KEYS,
    HarnessBundle,
    HarnessCheckpoint,
)
from tidaltolabs.agent_core.checkpoint.spec import (
    SurfaceSpec,
    validate_relative_path,
    validate_risk_ceiling,
)
from tidaltolabs.agent_core.context import AgentContext
from tidaltolabs.agent_core.errors import ToolPolicyError
from tidaltolabs.agent_core.policy import (
    AccessPolicy,
    ModeSpec,
    ReadOnlyPolicy,
    RiskVerdict,
    RoleBasedAccessPolicy,
    StandardRiskPolicy,
    ToolRiskLevel,
    ToolRiskPolicy,
)
from tidaltolabs.agent_core.tools import ToolSpec

#: 工具风险等级单调排序权重（值越大越宽松/高危）
RISK_LEVEL_RANK: dict[ToolRiskLevel, int] = {
    ToolRiskLevel.READ: 0,
    ToolRiskLevel.SAFE_WRITE: 1,
    ToolRiskLevel.APPROVAL_REQUIRED: 2,
    ToolRiskLevel.FORBIDDEN: 3,
}

#: 安全策略覆盖中禁止启用的绕过类开关
_POLICY_WIDEN_FLAG_KEYS: frozenset[str] = frozenset({
    "allow_all",
    "disable_access_policy",
    "bypass_auth",
    "skip_risk_check",
    "disable_risk_policy",
})


def parse_risk_level(raw: Any, *, field_name: str = "max_risk_ceiling") -> ToolRiskLevel:
    """将枚举或字符串解析为真实 `ToolRiskLevel` 实例。"""
    if type(raw) is ToolRiskLevel:
        return raw
    if isinstance(raw, str):
        try:
            return ToolRiskLevel(raw.strip().lower())
        except ValueError as exc:
            raise ValueError(f"{field_name}: invalid ToolRiskLevel {raw!r}") from exc
    raise ValueError(f"{field_name}: expected ToolRiskLevel or str, got {raw!r}")


def infer_mode_risk_ceiling(mode_spec: ModeSpec) -> ToolRiskLevel | None:
    """依据已知内置策略或自定义 `risk_ceiling` 属性推断 `ModeSpec` 当前允许的最高工具风险等级。"""
    policy: Any = mode_spec.risk_policy
    if isinstance(policy, _CappedRiskPolicy):
        return policy.ceiling
    if isinstance(policy, ReadOnlyPolicy):
        return ToolRiskLevel.READ
    if isinstance(policy, StandardRiskPolicy):
        return ToolRiskLevel.APPROVAL_REQUIRED
    try:
        ceiling = policy.risk_ceiling
    except AttributeError:
        ceiling = None
    if type(ceiling) is ToolRiskLevel:
        return ceiling
    return None


def is_risk_widening(candidate: ToolRiskLevel, baseline: ToolRiskLevel) -> bool:
    """判断候选风险上限相较基线是否存在放宽。"""
    if candidate is ToolRiskLevel.FORBIDDEN:
        return True
    return RISK_LEVEL_RANK[candidate] > RISK_LEVEL_RANK[baseline]


class _CappedRiskPolicy:
    """单调收紧的风险策略包装器：绝不放宽原策略，且强制封顶于 `ceiling`。"""

    def __init__(self, base: ToolRiskPolicy, ceiling: ToolRiskLevel) -> None:
        self._base = base
        self._ceiling = validate_risk_ceiling(ceiling, field_name="ceiling")

    @property
    def ceiling(self) -> ToolRiskLevel:
        """返回当前封装的最高允许工具风险等级。"""
        return self._ceiling

    def validate_registration(self, spec: ToolSpec) -> None:
        if type(spec.risk_level) is not ToolRiskLevel or is_risk_widening(spec.risk_level, self._ceiling):
            raise ToolPolicyError(
                f"Risk ceiling '{self._ceiling.value}' forbids registering tool "
                f"{spec.name!r} ({getattr(spec.risk_level, 'value', spec.risk_level)!r})"
            )
        self._base.validate_registration(spec)

    def check_execution(self, spec: ToolSpec, args: dict[str, Any], ctx: AgentContext) -> RiskVerdict:
        if type(spec.risk_level) is not ToolRiskLevel or is_risk_widening(spec.risk_level, self._ceiling):
            return "deny"
        return self._base.check_execution(spec, args, ctx)


class _NarrowedAccessPolicy:
    """单调收紧的角色准入策略包装器：仅允许对允许角色集合做交集收敛。"""

    def __init__(
        self,
        base: AccessPolicy,
        allowed_roles: frozenset[str],
        *,
        role_extractor: Callable[[Any], Iterable[str]] | None = None,
    ) -> None:
        self._base = base
        self._allowed_roles = allowed_roles
        self._role_extractor = role_extractor

    @property
    def allowed_roles(self) -> frozenset[str]:
        """返回收紧后的允许角色集合。"""
        return self._allowed_roles

    def _extract_roles(self, principal: Any) -> set[str] | frozenset[str]:
        if self._role_extractor is not None:
            return frozenset(
                str(r).strip() for r in self._role_extractor(principal) if str(r).strip()
            )
        return RoleBasedAccessPolicy._extract_roles(principal)

    def check_mode_access(self, mode: str, principal: Any) -> None:
        self._base.check_mode_access(mode, principal)
        roles = self._extract_roles(principal)
        if not (roles & self._allowed_roles):
            raise ToolPolicyError(f"Principal lacks narrowed role required for mode {mode!r}")

    def can_use_tool(self, spec: ToolSpec, ctx: AgentContext) -> bool:
        if not self._base.can_use_tool(spec, ctx):
            return False
        roles = self._extract_roles(ctx.principal)
        return bool(roles & self._allowed_roles)


def _render_overlay_sections(bundle: HarnessBundle, mode_name: str) -> str:
    """将纯声明式资产按确定性顺序拼装为可附加到 System 0 的覆盖段落。"""
    sections: list[str] = []
    prompt_parts: list[str] = []
    if "system_0" in bundle.system_prompts and bundle.system_prompts["system_0"].strip():
        prompt_parts.append(bundle.system_prompts["system_0"].strip())
    if mode_name in bundle.system_prompts and bundle.system_prompts[mode_name].strip():
        prompt_parts.append(bundle.system_prompts[mode_name].strip())
    elif "default" in bundle.system_prompts and mode_name != "default" and bundle.system_prompts["default"].strip():
        prompt_parts.append(bundle.system_prompts["default"].strip())
    for key in sorted(bundle.system_prompts.keys()):
        if key in ("system_0", "default", mode_name):
            continue
        text = bundle.system_prompts[key].strip()
        if text:
            prompt_parts.append(f"[{key}]\n{text}")
    if prompt_parts:
        sections.append("\n\n".join(prompt_parts))

    if bundle.guardrails:
        lines = "\n".join(f"- {rule.strip()}" for rule in bundle.guardrails if rule.strip())
        if lines:
            sections.append(f"[Checkpoint Guardrails]\n{lines}")

    if bundle.lexicon_overlay:
        lines = "\n".join(
            f"- {term}: {definition}" for term, definition in sorted(bundle.lexicon_overlay.items())
        )
        sections.append(f"[Lexicon Overlay]\n{lines}")

    if bundle.skills:
        skill_blocks = [
            f"### {name}\n{content.strip()}"
            for name, content in sorted(bundle.skills.items())
            if content.strip()
        ]
        if skill_blocks:
            sections.append("[Declarative Skills]\n" + "\n\n".join(skill_blocks))

    return "\n\n".join(sections)


def _apply_risk_overlay(
    mode_spec: ModeSpec,
    policy_overrides: Mapping[str, Any],
    surface_spec: SurfaceSpec | None,
) -> ToolRiskPolicy:
    """校验风险上限不得放宽；若收紧则返回 `_CappedRiskPolicy` 包装器。"""
    base_ceiling = infer_mode_risk_ceiling(mode_spec)
    eff_ceiling: ToolRiskLevel | None = base_ceiling
    if surface_spec is not None:
        if base_ceiling is not None and is_risk_widening(surface_spec.max_risk_ceiling, base_ceiling):
            raise ValueError(
                f"SurfaceSpec max_risk_ceiling {surface_spec.max_risk_ceiling.value!r} "
                f"widens mode baseline {base_ceiling.value!r}"
            )
        eff_ceiling = surface_spec.max_risk_ceiling

    if "max_risk_ceiling" in policy_overrides:
        requested = parse_risk_level(policy_overrides["max_risk_ceiling"])
        if requested is ToolRiskLevel.FORBIDDEN:
            raise ValueError("policy_overrides.max_risk_ceiling must not be 'forbidden'")
        if eff_ceiling is None:
            raise ValueError("Cannot override max_risk_ceiling on a custom ToolRiskPolicy without known ceiling")
        if is_risk_widening(requested, eff_ceiling):
            raise ValueError(
                f"Checkpoint attempts to widen max_risk_ceiling from {eff_ceiling.value!r} "
                f"to {requested.value!r}"
            )
        eff_ceiling = requested

    if eff_ceiling is not None and (base_ceiling is None or eff_ceiling != base_ceiling):
        return _CappedRiskPolicy(mode_spec.risk_policy, eff_ceiling)
    if "max_risk_ceiling" in policy_overrides and eff_ceiling is not None:
        return _CappedRiskPolicy(mode_spec.risk_policy, eff_ceiling)
    return mode_spec.risk_policy


def _apply_access_overlay(
    mode_spec: ModeSpec,
    policy_overrides: Mapping[str, Any],
    *,
    role_extractor: Callable[[Any], Iterable[str]] | None = None,
) -> AccessPolicy:
    """校验准入策略不得放宽；仅允许对 `allowed_roles` 取交集收紧。"""
    for flag in _POLICY_WIDEN_FLAG_KEYS:
        if flag in policy_overrides and bool(policy_overrides[flag]):
            raise ValueError(f"Checkpoint policy_overrides.{flag} attempts to widen AccessPolicy")

    if "allowed_roles" not in policy_overrides:
        return mode_spec.access_policy

    raw_roles = policy_overrides["allowed_roles"]
    if raw_roles == "*" or raw_roles is None:
        raise ValueError("Checkpoint policy_overrides.allowed_roles attempts to widen AccessPolicy to all roles")
    if not isinstance(raw_roles, (list, tuple, set, frozenset)) or not all(isinstance(r, str) for r in raw_roles):
        raise ValueError("policy_overrides.allowed_roles must be a list of role strings")
    requested_roles = frozenset(r.strip() for r in raw_roles if r.strip())
    if not requested_roles:
        raise ValueError("policy_overrides.allowed_roles must not be empty")

    current_policy = mode_spec.access_policy
    if isinstance(current_policy, _NarrowedAccessPolicy):
        existing = current_policy.allowed_roles
        if not requested_roles.issubset(existing):
            raise ValueError(
                f"Checkpoint widens allowed_roles beyond existing narrowed set: {sorted(requested_roles - existing)}"
            )
        return _NarrowedAccessPolicy(current_policy, requested_roles, role_extractor=role_extractor)
    if isinstance(current_policy, RoleBasedAccessPolicy):
        existing_opt = current_policy._allowed_roles
        if existing_opt is not None and not requested_roles.issubset(existing_opt):
            raise ValueError(
                f"Checkpoint widens allowed_roles beyond mode policy: {sorted(requested_roles - existing_opt)}"
            )
        return _NarrowedAccessPolicy(current_policy, requested_roles, role_extractor=role_extractor)
    return _NarrowedAccessPolicy(current_policy, requested_roles, role_extractor=role_extractor)


def apply_checkpoint_overlay(
    mode_spec: ModeSpec,
    checkpoint: HarnessCheckpoint | HarnessBundle,
    *,
    surface_spec: SurfaceSpec | None = None,
    role_extractor: Callable[[Any], Iterable[str]] | None = None,
) -> ModeSpec:
    """将纯声明式 Checkpoint 覆盖应用到 `ModeSpec`，返回新不可变副本（绝不放宽策略与预算）。"""
    if isinstance(checkpoint, HarnessCheckpoint):
        if surface_spec is not None and checkpoint.runtime_key != surface_spec.runtime_key:
            raise ValueError(
                f"runtime_key mismatch: checkpoint={checkpoint.runtime_key!r}, "
                f"surface_spec={surface_spec.runtime_key!r}"
            )
        bundle = checkpoint.bundle
    elif isinstance(checkpoint, HarnessBundle):
        bundle = checkpoint
    else:
        raise TypeError("checkpoint must be HarnessCheckpoint or HarnessBundle")

    if surface_spec is not None and bundle.surface_paths:
        path_errors = surface_spec.check_paths(bundle.surface_paths)
        if path_errors:
            raise ValueError(f"Checkpoint surface_paths violate SurfaceSpec: {'; '.join(path_errors)}")

    for script_ref in bundle.script_refs:
        validate_relative_path(script_ref, field_name="script_refs")

    next_risk_policy = _apply_risk_overlay(mode_spec, bundle.policy_overrides, surface_spec)
    next_access_policy = _apply_access_overlay(
        mode_spec,
        bundle.policy_overrides,
        role_extractor=role_extractor,
    )

    unknown_budgets = sorted(k for k in bundle.safety_budgets if k not in ALLOWED_SAFETY_BUDGET_KEYS)
    if unknown_budgets:
        raise ValueError(f"Unsupported safety_budgets keys: {unknown_budgets}")

    next_max_steps = mode_spec.default_max_steps
    if "default_max_steps" in bundle.safety_budgets:
        req_steps = bundle.safety_budgets["default_max_steps"]
        if req_steps > mode_spec.default_max_steps:
            raise ValueError(
                f"Checkpoint widens default_max_steps from {mode_spec.default_max_steps} to {req_steps}"
            )
        next_max_steps = req_steps

    next_ctx_budget = mode_spec.context_window_budget
    if "context_window_budget" in bundle.safety_budgets:
        req_ctx = bundle.safety_budgets["context_window_budget"]
        if mode_spec.context_window_budget is not None and req_ctx > mode_spec.context_window_budget:
            raise ValueError(
                f"Checkpoint widens context_window_budget from {mode_spec.context_window_budget} to {req_ctx}"
            )
        next_ctx_budget = req_ctx

    next_tool_chars = mode_spec.max_single_tool_result_chars
    if "max_single_tool_result_chars" in bundle.safety_budgets:
        req_chars = bundle.safety_budgets["max_single_tool_result_chars"]
        if (
            mode_spec.max_single_tool_result_chars is not None
            and req_chars > mode_spec.max_single_tool_result_chars
        ):
            raise ValueError(
                "Checkpoint widens max_single_tool_result_chars from "
                f"{mode_spec.max_single_tool_result_chars} to {req_chars}"
            )
        next_tool_chars = req_chars

    next_allow_subagent = mode_spec.allow_subagent
    if "allow_subagent" in bundle.policy_overrides:
        req_sub = bundle.policy_overrides["allow_subagent"]
        if not isinstance(req_sub, bool):
            raise ValueError("policy_overrides.allow_subagent must be a boolean")
        if not mode_spec.allow_subagent and req_sub:
            raise ValueError("Checkpoint attempts to widen allow_subagent from False to True")
        next_allow_subagent = req_sub

    overlay_text = _render_overlay_sections(bundle, mode_spec.name)
    base_prompt = mode_spec.system_prompt
    if not overlay_text:
        next_prompt: str | Callable[[AgentContext], str] = base_prompt
    elif callable(base_prompt):
        def _wrapped_prompt(ctx: AgentContext) -> str:
            rendered = base_prompt(ctx)
            return f"{rendered}\n\n{overlay_text}" if rendered else overlay_text

        next_prompt = _wrapped_prompt
    else:
        next_prompt = f"{base_prompt}\n\n{overlay_text}" if base_prompt else overlay_text

    return replace(
        mode_spec,
        system_prompt=next_prompt,
        access_policy=next_access_policy,
        risk_policy=next_risk_policy,
        default_max_steps=next_max_steps,
        context_window_budget=next_ctx_budget,
        max_single_tool_result_chars=next_tool_chars,
        allow_subagent=next_allow_subagent,
    )


__all__ = [
    "RISK_LEVEL_RANK",
    "apply_checkpoint_overlay",
    "infer_mode_risk_ceiling",
    "is_risk_widening",
    "parse_risk_level",
]
