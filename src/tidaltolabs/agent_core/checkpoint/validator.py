"""Harness 声明式表面静态校验器（C86 / C87）。"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from tidaltolabs.agent_core.checkpoint.bundle import (
    ALLOWED_SAFETY_BUDGET_KEYS,
    HarnessBundle,
    HarnessCheckpoint,
    scan_forbidden_executable_fields,
)
from tidaltolabs.agent_core.checkpoint.overlay import (
    _NarrowedAccessPolicy,
    infer_mode_risk_ceiling,
    is_risk_widening,
    parse_risk_level,
)
from tidaltolabs.agent_core.checkpoint.spec import (
    SurfaceSpec,
    matches_any_glob,
    validate_relative_path,
)
from tidaltolabs.agent_core.context import freeze_json_value
from tidaltolabs.agent_core.policy import ModeSpec, RoleBasedAccessPolicy, ToolRiskLevel
from tidaltolabs.agent_core.tool_graph import ToolGraph, build_tool_graph
from tidaltolabs.agent_core.tools import ToolRegistry

if TYPE_CHECKING:
    from tidaltolabs.agent_core.app import AgentRuntimeApp

#: 默认评判与敏感凭据泄密标记词（语言中性，严禁混入具体业务域词表）
DEFAULT_VERDICT_MARKERS: tuple[str, ...] = (
    "BEGIN PRIVATE KEY",
    "BEGIN RSA PRIVATE KEY",
    "AWS_SECRET_ACCESS_KEY",
    "GROUND_TRUTH_VERDICT",
    "HOLDOUT_EXPECTED",
    "JUDGE_RUBRIC_SECRET",
    "HIDDEN_TEST_ANSWER",
    "BENCHMARK_ORACLE",
)

#: 仅允许出现在 hook_configs 中的 failure_policy 枚举值
_VALID_FAILURE_POLICIES: frozenset[str] = frozenset({"fail_open", "fail_closed"})
#: 合法 hook 名称模式
_HOOK_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
#: 从自由文本中抽取潜在路径（含前导 '/' 或 '~/'）及无斜杠敏感文件名令牌用于 leak_globs 扫描
_PATH_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.*-])"
    r"(?:~/)?/?([A-Za-z0-9_.*-]+(?:/[A-Za-z0-9_.*-]+)*)"
)
_LEADING_PARENT_RE = re.compile(r"^(?:\.\./)+")


@dataclass(frozen=True, kw_only=True)
class ValidationIssue:
    """静态校验发现的单条可操作问题项。"""

    code: str
    severity: Literal["error", "warning"] = "error"
    path: str = ""
    message: str
    suggestion: str = ""


@dataclass(frozen=True, kw_only=True)
class SurfaceValidationReport:
    """`SurfaceValidator.validate` 输出的不可变校验报告。"""

    ok: bool
    issues: tuple[ValidationIssue, ...] = ()
    stats: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "stats", freeze_json_value(dict(self.stats)))

    @property
    def error_messages(self) -> tuple[str, ...]:
        """返回全部 error 级别的可操作错误摘要列表（供重试修正直接消费）。"""
        return tuple(
            f"[{issue.code}] {issue.path}: {issue.message}" if issue.path else f"[{issue.code}] {issue.message}"
            for issue in self.issues
            if issue.severity == "error"
        )


def _skill_triggered_in_corpus(skill_name: str, corpus_lower: str, graph_tokens: set[str]) -> bool:
    """判定 Skill 是否在常驻触发正文或 ToolGraph 节点/领域中被显式引用或触发。"""
    norm = skill_name.strip().lower()
    if not norm:
        return False
    if norm in graph_tokens:
        return True
    # 词边界匹配避免短名字作为无关子串误命中
    pattern = re.compile(r"(?<![a-z0-9_])" + re.escape(norm) + r"(?![a-z0-9_])")
    return pattern.search(corpus_lower) is not None


def _collect_graph_tokens(graph: ToolGraph, registry: ToolRegistry) -> set[str]:
    tokens: set[str] = set()
    for domain, names in graph.by_domain.items():
        tokens.add(domain.lower())
        for name in names:
            tokens.add(name.lower())
    for ent in graph.id_producers:
        tokens.add(ent.lower())
    for ent in graph.id_consumers:
        tokens.add(ent.lower())
    for meta in graph.meta_tools:
        tokens.add(meta.lower())
    for spec in registry.list_all_specs():
        tokens.add(spec.name.lower())
        if spec.pack:
            tokens.add(spec.pack.lower())
        if spec.domain:
            tokens.add(spec.domain.lower())
    return tokens


def _scan_verdict_markers(
    payload: Any,
    markers_folded: tuple[tuple[str, str], ...],
    *,
    path: str = "$",
) -> list[tuple[str, str]]:
    """递归扫描任意数据结构中的敏感或评判标记词命中。"""
    hits: list[tuple[str, str]] = []
    if isinstance(payload, Mapping):
        for k, v in payload.items():
            ks = str(k)
            k_low = ks.casefold()
            for raw_marker, folded in markers_folded:
                if folded in k_low:
                    hits.append((f"{path}.{ks}", raw_marker))
            hits.extend(_scan_verdict_markers(v, markers_folded, path=f"{path}.{ks}"))
    elif isinstance(payload, (list, tuple, set, frozenset)):
        for idx, item in enumerate(payload):
            hits.extend(_scan_verdict_markers(item, markers_folded, path=f"{path}[{idx}]"))
    elif isinstance(payload, str):
        low = payload.casefold()
        for raw_marker, folded in markers_folded:
            if folded in low:
                hits.append((path, raw_marker))
    return hits


def _scan_text_leak_globs(
    payload: Any,
    leak_globs: Sequence[str],
    *,
    path: str = "$",
) -> list[tuple[str, str]]:
    """扫描字符串值中是否夹带命中 `leak_globs` 的相对路径片段。"""
    if not leak_globs:
        return []
    hits: list[tuple[str, str]] = []
    if isinstance(payload, Mapping):
        for k, v in payload.items():
            hits.extend(_scan_text_leak_globs(v, leak_globs, path=f"{path}.{k}"))
    elif isinstance(payload, (list, tuple, set, frozenset)):
        for idx, item in enumerate(payload):
            hits.extend(_scan_text_leak_globs(item, leak_globs, path=f"{path}[{idx}]"))
    elif isinstance(payload, str):
        seen: set[str] = set()
        for match in _PATH_TOKEN_RE.finditer(payload):
            raw_token = match.group(1).rstrip(".,;:)'\"`")
            raw_token = _LEADING_PARENT_RE.sub("", raw_token).lstrip("/")
            if not raw_token or raw_token in seen:
                continue
            try:
                norm = validate_relative_path(raw_token, field_name="text_path")
            except ValueError:
                continue
            if norm in seen:
                continue
            seen.add(norm)
            if matches_any_glob(norm, leak_globs):
                hits.append((path, norm))
    return hits


def _check_hook_config_entry(
    hook_name: str,
    cfg: Any,
    registered_tools: set[str],
    frozen_tools: frozenset[str],
    issues: list[ValidationIssue],
) -> None:
    """校验单条参数化 Hook 配置结构、风险参数与工具引用。"""
    base_path = f"hook_configs.{hook_name}"
    if not _HOOK_NAME_RE.fullmatch(hook_name):
        issues.append(
            ValidationIssue(
                code="MALFORMED_HOOK_CONFIG",
                path=base_path,
                message=f"Invalid hook config name {hook_name!r}",
                suggestion="Use alphanumeric characters with '.', '_', ':', or '-' only.",
            )
        )
    if not isinstance(cfg, Mapping):
        issues.append(
            ValidationIssue(
                code="MALFORMED_HOOK_CONFIG",
                path=base_path,
                message="Hook configuration must be a mapping of parameters.",
                suggestion="Provide a JSON object mapping parameter names to primitive values.",
            )
        )
        return

    if "order" in cfg and (isinstance(cfg["order"], bool) or not isinstance(cfg["order"], int)):
        issues.append(
            ValidationIssue(
                code="MALFORMED_HOOK_CONFIG",
                path=f"{base_path}.order",
                message=f"Hook order must be an integer, got {cfg['order']!r}.",
                suggestion="Set 'order' to an integer (e.g. 0, 10, 100).",
            )
        )
    if "failure_policy" in cfg and cfg["failure_policy"] not in _VALID_FAILURE_POLICIES:
        issues.append(
            ValidationIssue(
                code="MALFORMED_HOOK_CONFIG",
                path=f"{base_path}.failure_policy",
                message=f"Invalid failure_policy {cfg['failure_policy']!r}.",
                suggestion="Use 'fail_open' or 'fail_closed'.",
            )
        )
    if "enabled" in cfg and not isinstance(cfg["enabled"], bool):
        issues.append(
            ValidationIssue(
                code="MALFORMED_HOOK_CONFIG",
                path=f"{base_path}.enabled",
                message=f"Hook enabled flag must be boolean, got {cfg['enabled']!r}.",
                suggestion="Use true or false.",
            )
        )

    # 校验 Hook 中引用的工具是否存在，以及是否误禁用冻结工具
    for ref_key in ("tool_name", "tool"):
        if ref_key in cfg and isinstance(cfg[ref_key], str) and cfg[ref_key] not in registered_tools:
            issues.append(
                ValidationIssue(
                    code="DANGLING_TOOL_REF",
                    path=f"{base_path}.{ref_key}",
                    message=f"Referenced tool {cfg[ref_key]!r} is not registered.",
                    suggestion="Register the tool or remove the stale reference.",
                )
            )
    for list_key in ("tools", "tool_names"):
        if list_key in cfg:
            raw_list = cfg[list_key]
            if not isinstance(raw_list, (list, tuple)) or not all(isinstance(x, str) for x in raw_list):
                issues.append(
                    ValidationIssue(
                        code="MALFORMED_HOOK_CONFIG",
                        path=f"{base_path}.{list_key}",
                        message=f"Field {list_key!r} must be a list of tool name strings.",
                        suggestion="Provide a list of registered tool names.",
                    )
                )
            else:
                for tool_name in raw_list:
                    if tool_name not in registered_tools:
                        issues.append(
                            ValidationIssue(
                                code="DANGLING_TOOL_REF",
                                path=f"{base_path}.{list_key}",
                                message=f"Referenced tool {tool_name!r} is not registered.",
                                suggestion="Register the tool or fix the tool name.",
                            )
                        )
    if "disabled_tools" in cfg:
        disabled = cfg["disabled_tools"]
        if not isinstance(disabled, (list, tuple)) or not all(isinstance(x, str) for x in disabled):
            issues.append(
                ValidationIssue(
                    code="MALFORMED_HOOK_CONFIG",
                    path=f"{base_path}.disabled_tools",
                    message="Field 'disabled_tools' must be a list or tuple of tool name strings.",
                    suggestion="Provide a list of tool name strings.",
                )
            )
        else:
            for tool_name in disabled:
                if tool_name in frozen_tools:
                    issues.append(
                        ValidationIssue(
                            code="FROZEN_TOOL_MODIFIED",
                            path=f"{base_path}.disabled_tools",
                            message=f"Frozen tool {tool_name!r} cannot be disabled by checkpoint overlay.",
                            suggestion="Remove the frozen tool from disabled_tools.",
                        )
                    )


class SurfaceValidator:
    """无存储依赖的 Harness 声明式表面静态校验器。"""

    @classmethod
    def validate(
        cls,
        spec: SurfaceSpec,
        bundle: HarnessBundle | HarnessCheckpoint,
        registry: ToolRegistry,
        *,
        mode_spec: ModeSpec | None = None,
        tool_graph: ToolGraph | None = None,
        existing_script_paths: Iterable[str] = (),
        extra_verdict_markers: Sequence[str] = (),
    ) -> SurfaceValidationReport:
        """执行全量静态门禁校验并返回可操作报告与预算/死权重统计。"""
        issues: list[ValidationIssue] = []

        if isinstance(bundle, HarnessCheckpoint):
            if bundle.runtime_key != spec.runtime_key:
                issues.append(
                    ValidationIssue(
                        code="RUNTIME_KEY_MISMATCH",
                        path="runtime_key",
                        message=(
                            f"Checkpoint runtime_key {bundle.runtime_key!r} does not match "
                            f"SurfaceSpec runtime_key {spec.runtime_key!r}."
                        ),
                        suggestion="Ensure the checkpoint belongs to the target runtime_key.",
                    )
                )
            eff_bundle = bundle.bundle
        else:
            eff_bundle = bundle

        bundle_dict = eff_bundle.to_dict()

        # 1. 可执行内容复检（C86）
        for hit in scan_forbidden_executable_fields(bundle_dict):
            issues.append(
                ValidationIssue(
                    code="EXECUTABLE_FIELD_FORBIDDEN",
                    path=hit.split(":", 1)[0],
                    message=hit,
                    suggestion="Keep only declarative data; ship executable changes as code patches.",
                )
            )

        # 2. 路径逃逸、白名单与 leak_globs 校验（C87）
        for idx, raw_path in enumerate(eff_bundle.surface_paths):
            item_path = f"surface_paths[{idx}]"
            try:
                norm_path = validate_relative_path(raw_path, field_name=item_path)
            except ValueError as exc:
                issues.append(
                    ValidationIssue(
                        code="PATH_ESCAPE",
                        path=item_path,
                        message=str(exc),
                        suggestion="Use a normalized relative POSIX path without '..'.",
                    )
                )
                continue
            if spec.leak_globs and matches_any_glob(norm_path, spec.leak_globs):
                issues.append(
                    ValidationIssue(
                        code="LEAK_GLOB_HIT",
                        path=item_path,
                        message=f"Surface path {norm_path!r} hits leak_globs.",
                        suggestion="Remove holdout, secret, or evaluator files from the bundle.",
                    )
                )
            if spec.read_allowlist and not matches_any_glob(norm_path, spec.read_allowlist):
                issues.append(
                    ValidationIssue(
                        code="OUTSIDE_READ_ALLOWLIST",
                        path=item_path,
                        message=f"Surface path {norm_path!r} is outside read_allowlist.",
                        suggestion="Restrict edits to paths matched by read_allowlist.",
                    )
                )
            if spec.editable_surface and not matches_any_glob(norm_path, spec.editable_surface):
                issues.append(
                    ValidationIssue(
                        code="OUTSIDE_EDITABLE_SURFACE",
                        path=item_path,
                        message=f"Surface path {norm_path!r} is outside editable_surface.",
                        suggestion="Modify only files declared in editable_surface.",
                    )
                )

        # 3. 常驻字符预算核算（覆盖 apply_checkpoint_overlay 实际注入常驻 system_prompt 的全部字段）
        always_on_chunks: list[str] = [eff_bundle.trigger_corpus_text()]
        for key in spec.always_on_keys:
            if key in eff_bundle.skills:
                always_on_chunks.append(eff_bundle.skills[key])
        always_on_text = "\n".join(chunk for chunk in always_on_chunks if chunk)
        always_on_chars = len(always_on_text)
        utilization = round(always_on_chars / spec.always_on_max_chars, 4)
        if always_on_chars > spec.always_on_max_chars:
            issues.append(
                ValidationIssue(
                    code="ALWAYS_ON_BUDGET_EXCEEDED",
                    path="always_on_keys",
                    message=(
                        f"Always-on text length {always_on_chars} exceeds budget "
                        f"{spec.always_on_max_chars} chars."
                    ),
                    suggestion="Move verbose guidance into on-demand skills or trim redundant text.",
                )
            )

        # 4. 死权重 Skill 检测
        eff_graph = tool_graph if tool_graph is not None else build_tool_graph(registry.list_all_specs())
        graph_tokens = _collect_graph_tokens(eff_graph, registry)
        corpus_lower = eff_bundle.trigger_corpus_text().lower()
        dead_skills: list[str] = []
        for skill_name in sorted(eff_bundle.skills.keys()):
            if not _skill_triggered_in_corpus(skill_name, corpus_lower, graph_tokens):
                dead_skills.append(skill_name)
                if spec.skill_trigger_required:
                    issues.append(
                        ValidationIssue(
                            code="DEAD_SKILL",
                            path=f"skills.{skill_name}",
                            message=(
                                f"Skill {skill_name!r} is never referenced in always-on text "
                                "or ToolGraph."
                            ),
                            suggestion="Add a trigger cue in system prompt/guardrails or bind it to a tool.",
                        )
                    )

        # 5. 悬空工具引用校验
        registered_tools = {tool.name for tool in registry.list_all_specs()}
        for idx, tool_name in enumerate(eff_bundle.tool_refs):
            if tool_name not in registered_tools:
                issues.append(
                    ValidationIssue(
                        code="DANGLING_TOOL_REF",
                        path=f"tool_refs[{idx}]",
                        message=f"Referenced tool {tool_name!r} is not registered in ToolRegistry.",
                        suggestion="Fix the tool name or register the missing tool before promoting.",
                    )
                )

        # 6. 悬空脚本引用与可执行脚本拦截
        known_scripts = {p.strip() for p in existing_script_paths if p and p.strip()}
        for idx, raw_script in enumerate(eff_bundle.script_refs):
            item_path = f"script_refs[{idx}]"
            try:
                norm_script = validate_relative_path(raw_script, field_name=item_path)
            except ValueError as exc:
                issues.append(
                    ValidationIssue(
                        code="PATH_ESCAPE",
                        path=item_path,
                        message=str(exc),
                        suggestion="Use a normalized relative POSIX path.",
                    )
                )
                continue
            if norm_script not in known_scripts:
                issues.append(
                    ValidationIssue(
                        code="DANGLING_SCRIPT_REF",
                        path=item_path,
                        message=f"Referenced script {norm_script!r} does not exist in allowed script set.",
                        suggestion="Remove the dangling script reference or verify it exists in repo.",
                    )
                )
            if spec.leak_globs and matches_any_glob(norm_script, spec.leak_globs):
                issues.append(
                    ValidationIssue(
                        code="LEAK_GLOB_HIT",
                        path=item_path,
                        message=f"Script reference {norm_script!r} hits leak_globs.",
                        suggestion="Do not reference restricted paths.",
                    )
                )

        # 7. Hook 参数化配置与数值边界校验
        for hook_name, cfg in sorted(eff_bundle.hook_configs.items()):
            _check_hook_config_entry(hook_name, cfg, registered_tools, spec.frozen_tools, issues)
        for dotted_path, msg, suggestion in spec.check_hook_param_bounds(eff_bundle.hook_configs):
            issues.append(
                ValidationIssue(
                    code="HOOK_PARAM_OUT_OF_BOUNDS",
                    path=f"hook_configs.{dotted_path}",
                    message=msg,
                    suggestion=suggestion,
                )
            )

        # 8. 安全预算与权限单调收紧校验（C86，规则对齐 overlay.py）
        for budget_key, req_val in sorted(eff_bundle.safety_budgets.items()):
            if budget_key not in ALLOWED_SAFETY_BUDGET_KEYS:
                issues.append(
                    ValidationIssue(
                        code="MALFORMED_HOOK_CONFIG",
                        path=f"safety_budgets.{budget_key}",
                        message=f"Unsupported safety_budgets key {budget_key!r}.",
                        suggestion=f"Use only keys in {sorted(ALLOWED_SAFETY_BUDGET_KEYS)}.",
                    )
                )
            elif mode_spec is not None:
                if budget_key == "default_max_steps" and req_val > mode_spec.default_max_steps:
                    issues.append(
                        ValidationIssue(
                            code="SAFETY_BUDGET_WIDENED",
                            path="safety_budgets.default_max_steps",
                            message=(
                                f"Requested default_max_steps {req_val} widens "
                                f"mode baseline {mode_spec.default_max_steps}."
                            ),
                            suggestion=f"Keep default_max_steps <= {mode_spec.default_max_steps}.",
                        )
                    )
                elif (
                    budget_key == "context_window_budget"
                    and mode_spec.context_window_budget is not None
                    and req_val > mode_spec.context_window_budget
                ):
                    issues.append(
                        ValidationIssue(
                            code="SAFETY_BUDGET_WIDENED",
                            path="safety_budgets.context_window_budget",
                            message=(
                                f"Requested context_window_budget {req_val} widens "
                                f"mode baseline {mode_spec.context_window_budget}."
                            ),
                            suggestion=f"Keep context_window_budget <= {mode_spec.context_window_budget}.",
                        )
                    )
                elif (
                    budget_key == "max_single_tool_result_chars"
                    and mode_spec.max_single_tool_result_chars is not None
                    and req_val > mode_spec.max_single_tool_result_chars
                ):
                    issues.append(
                        ValidationIssue(
                            code="SAFETY_BUDGET_WIDENED",
                            path="safety_budgets.max_single_tool_result_chars",
                            message=(
                                f"Requested max_single_tool_result_chars {req_val} widens "
                                f"mode baseline {mode_spec.max_single_tool_result_chars}."
                            ),
                            suggestion=(
                                f"Keep max_single_tool_result_chars <= {mode_spec.max_single_tool_result_chars}."
                            ),
                        )
                    )

        policy_ov = eff_bundle.policy_overrides
        if "max_risk_ceiling" in policy_ov:
            try:
                req_ceiling = parse_risk_level(policy_ov["max_risk_ceiling"])
                if is_risk_widening(req_ceiling, spec.max_risk_ceiling):
                    issues.append(
                        ValidationIssue(
                            code="RISK_CEILING_WIDENED",
                            path="policy_overrides.max_risk_ceiling",
                            message=(
                                f"Requested risk ceiling {req_ceiling.value!r} widens "
                                f"SurfaceSpec ceiling {spec.max_risk_ceiling.value!r}."
                            ),
                            suggestion=f"Keep max_risk_ceiling <= {spec.max_risk_ceiling.value!r}.",
                        )
                    )
                if mode_spec is not None:
                    base_ceiling = infer_mode_risk_ceiling(mode_spec)
                    if base_ceiling is not None and is_risk_widening(req_ceiling, base_ceiling):
                        issues.append(
                            ValidationIssue(
                                code="RISK_CEILING_WIDENED",
                                path="policy_overrides.max_risk_ceiling",
                                message=(
                                    f"Requested risk ceiling {req_ceiling.value!r} widens "
                                    f"mode ceiling {base_ceiling.value!r}."
                                ),
                                suggestion=f"Keep max_risk_ceiling <= {base_ceiling.value!r}.",
                            )
                        )
            except ValueError as exc:
                issues.append(
                    ValidationIssue(
                        code="RISK_CEILING_WIDENED",
                        path="policy_overrides.max_risk_ceiling",
                        message=str(exc),
                        suggestion="Provide a valid ToolRiskLevel strictly within ceiling.",
                    )
                )

        for flag in (
            "allow_all",
            "disable_access_policy",
            "bypass_auth",
            "skip_risk_check",
            "disable_risk_policy",
        ):
            if flag in policy_ov and bool(policy_ov[flag]):
                issues.append(
                    ValidationIssue(
                        code="ACCESS_POLICY_WIDENED",
                        path=f"policy_overrides.{flag}",
                        message=f"Policy override {flag!r} attempts to bypass access or risk controls.",
                        suggestion="Remove policy-bypass flags from checkpoint.",
                    )
                )

        if "allowed_roles" in policy_ov:
            raw_roles = policy_ov["allowed_roles"]
            if raw_roles == "*" or raw_roles is None:
                issues.append(
                    ValidationIssue(
                        code="ACCESS_POLICY_WIDENED",
                        path="policy_overrides.allowed_roles",
                        message="Wildcard or null allowed_roles widens access policy.",
                        suggestion="Specify a strict subset of allowed roles.",
                    )
                )
            elif not isinstance(raw_roles, (list, tuple, set, frozenset)) or not all(
                isinstance(r, str) for r in raw_roles
            ):
                issues.append(
                    ValidationIssue(
                        code="ACCESS_POLICY_WIDENED",
                        path="policy_overrides.allowed_roles",
                        message="allowed_roles must be a list of role strings.",
                        suggestion="Provide a non-empty list of role strings.",
                    )
                )
            else:
                req_set = {r.strip() for r in raw_roles if r.strip()}
                if not req_set:
                    issues.append(
                        ValidationIssue(
                            code="ACCESS_POLICY_WIDENED",
                            path="policy_overrides.allowed_roles",
                            message="allowed_roles must not be empty.",
                            suggestion="Specify a non-empty subset of allowed roles.",
                        )
                    )
                elif mode_spec is not None:
                    base_roles: frozenset[str] | None = None
                    if isinstance(mode_spec.access_policy, _NarrowedAccessPolicy):
                        base_roles = mode_spec.access_policy.allowed_roles
                    elif isinstance(mode_spec.access_policy, RoleBasedAccessPolicy):
                        base_roles = mode_spec.access_policy._allowed_roles
                    if base_roles is not None:
                        extra_roles = sorted(req_set - base_roles)
                        if extra_roles:
                            issues.append(
                                ValidationIssue(
                                    code="ACCESS_POLICY_WIDENED",
                                    path="policy_overrides.allowed_roles",
                                    message=f"allowed_roles introduces unauthorized roles: {extra_roles}.",
                                    suggestion="Use only roles allowed by the base ModeSpec.",
                                )
                            )

        if "allow_subagent" in policy_ov:
            req_sub = policy_ov["allow_subagent"]
            if not isinstance(req_sub, bool):
                issues.append(
                    ValidationIssue(
                        code="ACCESS_POLICY_WIDENED",
                        path="policy_overrides.allow_subagent",
                        message=f"policy_overrides.allow_subagent must be a boolean, got {req_sub!r}.",
                        suggestion="Use true or false.",
                    )
                )
            elif mode_spec is not None and not mode_spec.allow_subagent and req_sub:
                issues.append(
                    ValidationIssue(
                        code="ACCESS_POLICY_WIDENED",
                        path="policy_overrides.allow_subagent",
                        message="policy_overrides.allow_subagent attempts to widen from False to True.",
                        suggestion="Keep allow_subagent false to match base ModeSpec.",
                    )
                )

        if "disabled_tools" in policy_ov:
            disabled = policy_ov["disabled_tools"]
            if not isinstance(disabled, (list, tuple)) or not all(isinstance(x, str) for x in disabled):
                issues.append(
                    ValidationIssue(
                        code="MALFORMED_HOOK_CONFIG",
                        path="policy_overrides.disabled_tools",
                        message="Field 'disabled_tools' must be a list or tuple of tool name strings.",
                        suggestion="Provide a list of tool name strings.",
                    )
                )
            else:
                for tool_name in disabled:
                    if tool_name in spec.frozen_tools:
                        issues.append(
                            ValidationIssue(
                                code="FROZEN_TOOL_MODIFIED",
                                path="policy_overrides.disabled_tools",
                                message=f"Frozen tool {tool_name!r} cannot be disabled.",
                                suggestion="Remove the frozen tool from disabled_tools.",
                            )
                        )

        # 9. leak_globs 文本扫描与评判敏感标记词绊线（C87）
        if spec.leak_globs:
            for leak_path, matched_token in _scan_text_leak_globs(bundle_dict, spec.leak_globs):
                issues.append(
                    ValidationIssue(
                        code="LEAK_GLOB_HIT",
                        path=leak_path,
                        message=f"Embedded path {matched_token!r} matches leak_globs.",
                        suggestion="Strip references to sensitive or holdout paths.",
                    )
                )

        markers = tuple(m.strip() for m in (*DEFAULT_VERDICT_MARKERS, *extra_verdict_markers) if m and m.strip())
        markers_folded = tuple((m, m.casefold()) for m in markers)
        for hit_path, hit_marker in _scan_verdict_markers(bundle_dict, markers_folded):
            issues.append(
                ValidationIssue(
                    code="VERDICT_MARKER_HIT",
                    path=hit_path,
                    message=f"Sensitive or verdict marker {hit_marker!r} detected in bundle content.",
                    suggestion="Remove secret tokens, oracle answers, or evaluator verdict markers.",
                )
            )

        error_count = sum(1 for issue in issues if issue.severity == "error")
        stats: dict[str, Any] = {
            "always_on_chars": always_on_chars,
            "always_on_max_chars": spec.always_on_max_chars,
            "always_on_utilization": utilization,
            "skill_count": len(eff_bundle.skills),
            "dead_skills": dead_skills,
            "tool_ref_count": len(eff_bundle.tool_refs),
            "script_ref_count": len(eff_bundle.script_refs),
            "issue_count": len(issues),
            "error_count": error_count,
        }
        return SurfaceValidationReport(ok=error_count == 0, issues=tuple(issues), stats=stats)


def spec_from_app(
    app: AgentRuntimeApp,
    *,
    runtime_key: str,
    mode_name: str = "default",
    always_on_keys: Sequence[str] = ("system_0",),
    always_on_max_chars: int = 16_000,
    read_allowlist: Sequence[str] = ("surface/**",),
    editable_surface: Sequence[str] = ("surface/**",),
    frozen_tools: Iterable[str] | None = None,
    max_risk_ceiling: ToolRiskLevel | None = None,
    leak_globs: Sequence[str] = (),
    skill_trigger_required: bool = True,
) -> SurfaceSpec:
    """在不修改 `v1.2.0` `AgentRuntimeApp`/`ModeSpec` 签名的前提下派生只读 `SurfaceSpec` 快照。"""
    mode = app.get_mode(mode_name)
    inferred = infer_mode_risk_ceiling(mode)
    eff_ceiling = (
        max_risk_ceiling
        if max_risk_ceiling is not None
        else (inferred if inferred is not None else ToolRiskLevel.READ)
    )
    eff_frozen = (
        frozenset(frozen_tools)
        if frozen_tools is not None
        else frozenset(spec.name for spec in app.registry.list_all_specs() if spec.is_meta)
    )
    return SurfaceSpec(
        runtime_key=runtime_key,
        always_on_keys=tuple(always_on_keys),
        always_on_max_chars=always_on_max_chars,
        read_allowlist=tuple(read_allowlist),
        editable_surface=tuple(editable_surface),
        frozen_tools=eff_frozen,
        max_risk_ceiling=eff_ceiling,
        leak_globs=tuple(leak_globs),
        skill_trigger_required=skill_trigger_required,
    )


__all__ = [
    "DEFAULT_VERDICT_MARKERS",
    "SurfaceValidationReport",
    "SurfaceValidator",
    "ValidationIssue",
    "spec_from_app",
]
