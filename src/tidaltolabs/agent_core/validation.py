"""工具入参 Schema 校验与窄范围无历史侧路修复 Hook（BeforeToolHook）。"""

from __future__ import annotations

import importlib
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from tidaltolabs.agent_llm import (
    JudgmentInput,
    JudgmentSpec,
    Verdict,
    is_malformed_tool_args,
    run_judgment,
)

from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest, thaw_json_value
from tidaltolabs.agent_core.hooks import (
    BeforeToolVerdict,
    FailurePolicy,
    ToolProceed,
    ToolShortCircuitErr,
)
from tidaltolabs.agent_core.policy import ModeSpec, ToolRiskLevel
from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog
from tidaltolabs.agent_core.tools import ToolSpec

_jsonschema: Any = None
try:
    _jsonschema = importlib.import_module("jsonschema")
except ImportError:  # pragma: no cover - 无可选依赖时自动走纯标准库校验器
    _jsonschema = None

logger = logging.getLogger(__name__)

_REPAIR_TOOL_NAME = "submit_corrected_arguments"

SchemaResolverFn = Callable[[ToolSpec, AgentContext], Mapping[str, Any]]
ShouldRepairFn = Callable[[ToolCallRequest, ToolSpec, ModeSpec, AgentContext], bool]
PostRepairValidatorFn = Callable[
    [ToolCallRequest, dict[str, Any], ToolSpec, AgentContext],
    Awaitable[BeforeToolVerdict | str | None] | BeforeToolVerdict | str | None,
]


def _match_json_type(val: Any, expected_type: str) -> bool:
    if expected_type == "object":
        return isinstance(val, Mapping)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "null":
        return val is None
    return True


def _builtin_validate(
    schema: Mapping[str, Any],
    value: Any,
    path: str = "",
    *,
    catalog: PromptCatalog = DEFAULT_PROMPT_CATALOG,
) -> list[str]:
    """纯标准库轻量 JSON Schema 校验器（未安装 jsonschema 时的确定性降级路径）。"""
    errors: list[str] = []
    loc = path or catalog.validation_top_level_loc

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _match_json_type(value, expected_type):
            errors.append(catalog.validation_type_mismatch(loc, value, expected_type))
            return errors
    elif isinstance(expected_type, list):
        if not any(_match_json_type(value, str(t)) for t in expected_type):
            errors.append(catalog.validation_type_mismatch(loc, value, expected_type))
            return errors

    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and value not in enum_vals:
        errors.append(catalog.validation_enum_mismatch(loc, value, enum_vals))

    if isinstance(value, Mapping):
        raw_props = schema.get("properties")
        props: Mapping[str, Any] = raw_props if isinstance(raw_props, Mapping) else {}
        raw_req = schema.get("required")
        req: list[Any] = raw_req if isinstance(raw_req, list) else []
        for req_key in req:
            if req_key not in value:
                errors.append(catalog.validation_missing_required(loc, req_key))

        if schema.get("additionalProperties") is False:
            extra_keys = sorted(str(k) for k in value if k not in props)
            for ek in extra_keys:
                ek_path = f"{path}.{ek}" if path else ek
                errors.append(catalog.validation_extra_property(ek_path))

        for k, sub_val in value.items():
            sub_schema = props.get(k)
            if isinstance(sub_schema, Mapping):
                sub_path = f"{path}.{k}" if path else str(k)
                errors.extend(_builtin_validate(sub_schema, sub_val, sub_path, catalog=catalog))

    elif isinstance(value, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, Mapping):
            for idx, item in enumerate(value):
                item_path = f"{path}.{idx}" if path else str(idx)
                errors.extend(_builtin_validate(items_schema, item, item_path, catalog=catalog))

    return errors


def validate_tool_arguments(
    schema: Mapping[str, Any],
    arguments: Mapping[str, Any] | None,
    *,
    use_jsonschema: bool = True,
    prompt_catalog: PromptCatalog | None = None,
) -> list[str]:
    """按 JSON Schema 校验工具入参，返回带路径错误列表；空列表表示校验通过。"""
    cat = prompt_catalog or DEFAULT_PROMPT_CATALOG
    args = dict(arguments or {})
    if is_malformed_tool_args(args):
        raw_val = args.get("_raw")
        return [cat.validation_malformed_json(raw_val)]

    if use_jsonschema and _jsonschema is not None:
        validator = _jsonschema.Draft202012Validator(dict(schema))
        errs = sorted(validator.iter_errors(args), key=lambda e: [str(p) for p in e.absolute_path])
        formatted: list[str] = []
        for err in errs:
            loc = ".".join(str(p) for p in err.absolute_path) or cat.validation_top_level_loc
            formatted.append(cat.validation_field_error(loc, err.message))
        return formatted

    return _builtin_validate(schema, args, catalog=cat)


@dataclass(frozen=True, kw_only=True)
class SchemaRepairConfig:
    """SchemaValidateAndRepairHook 声明式配置参数。"""

    order: int = 10
    failure_policy: FailurePolicy = "fail_open"
    max_attempts: int = 3
    repair_slot: str = "chat.main"
    enable_repair: bool = True
    tolerate_name_drift: bool = True
    max_tokens: int = 2048
    use_jsonschema: bool = True
    prompt_catalog: PromptCatalog | None = None


class SchemaValidateAndRepairHook:
    """可插拔 BeforeToolHook（默认 order=10，早于 WorkingMemory 和 RiskApproval）：入参校验 + 窄范围修复。"""

    def __init__(
        self,
        config: SchemaRepairConfig | None = None,
        *,
        should_repair: ShouldRepairFn | None = None,
        schema_resolver: SchemaResolverFn | None = None,
        post_repair_validator: PostRepairValidatorFn | None = None,
    ) -> None:
        cfg = config or SchemaRepairConfig()
        self.order = cfg.order
        self.failure_policy: FailurePolicy = cfg.failure_policy
        self._explicit_catalog: PromptCatalog | None = cfg.prompt_catalog
        self._catalog: PromptCatalog = cfg.prompt_catalog or DEFAULT_PROMPT_CATALOG
        self._max_attempts = max(1, int(cfg.max_attempts))
        self._repair_slot = cfg.repair_slot
        self._enable_repair = cfg.enable_repair
        self._tolerate_name_drift = cfg.tolerate_name_drift
        self._should_repair = should_repair
        self._schema_resolver = schema_resolver
        self._post_repair_validator = post_repair_validator
        self._max_tokens = max(128, int(cfg.max_tokens))
        self._use_jsonschema = cfg.use_jsonschema

    def bind_prompt_catalog(self, catalog: PromptCatalog) -> None:
        """在未显式指定 prompt_catalog 时自动绑定控制平面提示词目录。"""
        if self._explicit_catalog is None:
            self._catalog = catalog

    def _allow_repair(
        self,
        call: ToolCallRequest,
        spec: ToolSpec,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> bool:
        if not self._enable_repair:
            return False
        if self._should_repair is not None:
            return bool(self._should_repair(call, spec, mode, ctx))
        return spec.risk_level == ToolRiskLevel.READ

    async def _repair_arguments(
        self,
        *,
        call: ToolCallRequest,
        spec: ToolSpec,
        schema: Mapping[str, Any],
        errors: list[str],
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> BeforeToolVerdict | None:
        cat = self._catalog
        slot = mode.model_slots.get("repair", self._repair_slot)
        try:
            ctx.llm.resolve_capability(slot, is_slot=True)
        except Exception:
            return None

        tools_schema = [
            {
                "type": "function",
                "function": {
                    "name": _REPAIR_TOOL_NAME,
                    "description": cat.validation_repair_tool_desc(spec.name),
                    "parameters": dict(schema),
                },
            }
        ]
        cur_args: dict[str, Any] = dict(call.arguments)
        cur_errors: list[str] = list(errors)
        single_step_spec = JudgmentSpec(
            name=f"repair_args:{spec.name}",
            output="tool",
            output_tool=tools_schema,
            tool_choice={"type": "function", "function": {"name": _REPAIR_TOOL_NAME}},
            max_attempts=1,
            failure_policy="fail_open",
            max_tokens=self._max_tokens,
            tolerate_name_drift=self._tolerate_name_drift,
            enable_thinking=False,
            temperature=0.0,
        )

        if self._post_repair_validator is None:
            last_schema_err: list[str] = list(cur_errors)

            def _validate_sync(candidate: dict[str, Any]) -> Verdict:
                nonlocal cur_args, last_schema_err
                errs = validate_tool_arguments(
                    schema,
                    candidate,
                    use_jsonschema=self._use_jsonschema,
                    prompt_catalog=cat,
                )
                if errs:
                    cur_args = dict(candidate)
                    last_schema_err = errs
                    return Verdict(ok=False, feedback="; ".join(errs))
                return Verdict(ok=True)

            multi_spec = JudgmentSpec(
                name=f"repair_args:{spec.name}",
                output="tool",
                output_tool=tools_schema,
                tool_choice={"type": "function", "function": {"name": _REPAIR_TOOL_NAME}},
                max_attempts=self._max_attempts,
                failure_policy="fail_open",
                validate=_validate_sync,
                max_tokens=self._max_tokens,
                tolerate_name_drift=self._tolerate_name_drift,
                enable_thinking=False,
                temperature=0.0,
            )
            j_res = await run_judgment(
                multi_spec,
                lambda _att, _rej: JudgmentInput(
                    instruction=cat.validation_repair_instruction,
                    materials=[
                        (cat.validation_mat_tool, f"{spec.name}\n{spec.description}"),
                        (cat.validation_mat_schema, json.dumps(dict(schema), ensure_ascii=False)),
                        (cat.validation_mat_args, json.dumps(cur_args, ensure_ascii=False)),
                        (cat.validation_mat_errors, "; ".join(last_schema_err)),
                    ],
                    directive=cat.validation_repair_directive(_REPAIR_TOOL_NAME),
                ),
                router=ctx.llm,
                slot=slot,
            )
            if j_res.outcome == "ok" and isinstance(j_res.value, dict):
                return ToolProceed(override_args=dict(j_res.value))
            return None

        def _build_step_input(
            sa: dict[str, Any],
            se: list[str],
        ) -> Callable[[int, Any], JudgmentInput]:
            def _make(_att: int, _rej: Any) -> JudgmentInput:
                return JudgmentInput(
                    instruction=cat.validation_repair_instruction,
                    materials=[
                        (cat.validation_mat_tool, f"{spec.name}\n{spec.description}"),
                        (cat.validation_mat_schema, json.dumps(dict(schema), ensure_ascii=False)),
                        (cat.validation_mat_prev_args, json.dumps(sa, ensure_ascii=False)),
                        (cat.validation_mat_errors, "; ".join(se)),
                    ],
                    directive=cat.validation_repair_directive(_REPAIR_TOOL_NAME),
                )

            return _make

        for _attempt in range(1, self._max_attempts + 1):
            j_res = await run_judgment(
                single_step_spec,
                _build_step_input(dict(cur_args), list(cur_errors)),
                router=ctx.llm,
                slot=slot,
            )
            if j_res.outcome != "ok" or not isinstance(j_res.value, dict):
                if j_res.error == "exception":
                    logger.warning(
                        "[agent-core] Tool argument repair failed: tool=%s err=%s",
                        spec.name,
                        j_res.exception,
                    )
                continue

            candidate = dict(j_res.value)
            cand_errors = validate_tool_arguments(
                schema,
                candidate,
                use_jsonschema=self._use_jsonschema,
                prompt_catalog=cat,
            )
            if cand_errors:
                cur_args = candidate
                cur_errors = cand_errors
                continue

            post_verdict = self._post_repair_validator(call, candidate, spec, ctx)
            if inspect.isawaitable(post_verdict):
                post_verdict = await post_verdict
            if isinstance(post_verdict, ToolProceed):
                return post_verdict if post_verdict.override_args is not None else ToolProceed(override_args=candidate)
            if isinstance(post_verdict, BeforeToolVerdict):
                return post_verdict
            if post_verdict:
                cur_args = candidate
                cur_errors = [post_verdict]
                continue

            return ToolProceed(override_args=candidate)
        return None

    async def before_tool(
        self,
        call: ToolCallRequest,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> BeforeToolVerdict:
        if spec is None or not spec.parameters_schema:
            return ToolProceed()

        cat = self._catalog
        args = dict(call.arguments or {})
        raw_schema = self._schema_resolver(spec, ctx) if self._schema_resolver is not None else spec.parameters_schema
        schema = thaw_json_value(raw_schema)

        if is_malformed_tool_args(args):
            errs = validate_tool_arguments(
                schema,
                args,
                use_jsonschema=self._use_jsonschema,
                prompt_catalog=cat,
            )
            return ToolShortCircuitErr(
                error_code="MALFORMED_ARGUMENTS",
                hint=cat.validation_malformed_hint(call.name, errs),
            )

        errors = validate_tool_arguments(
            schema,
            args,
            use_jsonschema=self._use_jsonschema,
            prompt_catalog=cat,
        )
        if not errors:
            return ToolProceed()

        if not self._allow_repair(call, spec, mode, ctx):
            return ToolShortCircuitErr(
                error_code="INVALID_ARGUMENTS",
                hint=cat.validation_invalid_hint(call.name, errors),
            )

        repaired_verdict = await self._repair_arguments(
            call=call,
            spec=spec,
            schema=schema,
            errors=errors,
            mode=mode,
            ctx=ctx,
        )
        if repaired_verdict is None:
            return ToolShortCircuitErr(
                error_code="INVALID_ARGUMENTS",
                hint=cat.validation_invalid_hint(call.name, errors),
            )
        return repaired_verdict


__all__ = [
    "PostRepairValidatorFn",
    "SchemaRepairConfig",
    "SchemaResolverFn",
    "SchemaValidateAndRepairHook",
    "ShouldRepairFn",
    "validate_tool_arguments",
]
