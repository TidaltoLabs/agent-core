"""工具入参 Schema 校验与窄范围无历史侧路修复 Hook（BeforeToolHook）。"""

from __future__ import annotations

import importlib
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from tidaltolabs.agent_llm import ChatOptions, LlmMessage, ToolCall, is_malformed_tool_args

from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest
from tidaltolabs.agent_core.hooks import (
    BeforeToolVerdict,
    ToolProceed,
    ToolShortCircuitErr,
)
from tidaltolabs.agent_core.policy import ModeSpec, ToolRiskLevel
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
    Awaitable[str | None] | str | None,
]


def _malformed_arguments_message(raw: Any) -> str:
    return (
        f"参数不是完整合法的 JSON 对象（疑似被截断或引号未转义），收到的原文：{raw!r}。"
        "请重新发起调用并将参数写成完整合法的 JSON 对象。"
    )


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


def _builtin_validate(schema: Mapping[str, Any], value: Any, path: str = "") -> list[str]:
    """纯标准库轻量 JSON Schema 校验器（未安装 jsonschema 时的确定性降级路径）。"""
    errors: list[str] = []
    loc = path or "(顶层参数)"

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _match_json_type(value, expected_type):
            errors.append(f"字段 {loc}：值 {value!r} 不符合类型 {expected_type}")
            return errors
    elif isinstance(expected_type, list):
        if not any(_match_json_type(value, str(t)) for t in expected_type):
            errors.append(f"字段 {loc}：值 {value!r} 不符合允许类型 {expected_type}")
            return errors

    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and value not in enum_vals:
        errors.append(f"字段 {loc}：{value!r} 不在允许枚举 {enum_vals} 中")

    if isinstance(value, Mapping):
        raw_props = schema.get("properties")
        props: Mapping[str, Any] = raw_props if isinstance(raw_props, Mapping) else {}
        raw_req = schema.get("required")
        req: list[Any] = raw_req if isinstance(raw_req, list) else []
        for req_key in req:
            if req_key not in value:
                errors.append(f"字段 {loc}：缺少必填属性 {req_key!r}")

        if schema.get("additionalProperties") is False:
            extra_keys = sorted(str(k) for k in value if k not in props)
            for ek in extra_keys:
                ek_path = f"{path}.{ek}" if path else ek
                errors.append(f"字段 {ek_path}：存在 schema 未声明的多余属性")

        for k, sub_val in value.items():
            sub_schema = props.get(k)
            if isinstance(sub_schema, Mapping):
                sub_path = f"{path}.{k}" if path else str(k)
                errors.extend(_builtin_validate(sub_schema, sub_val, sub_path))

    elif isinstance(value, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, Mapping):
            for idx, item in enumerate(value):
                item_path = f"{path}.{idx}" if path else str(idx)
                errors.extend(_builtin_validate(items_schema, item, item_path))

    return errors


def validate_tool_arguments(
    schema: Mapping[str, Any],
    arguments: Mapping[str, Any] | None,
    *,
    use_jsonschema: bool = True,
) -> list[str]:
    """按 JSON Schema 校验工具入参，返回人类可读的带路径错误列表；空列表表示校验通过。"""
    args = dict(arguments or {})
    if is_malformed_tool_args(args):
        raw_val = args.get("_raw") if "_raw" in args else args.get("__malformed_arguments__")
        return [_malformed_arguments_message(raw_val)]

    if use_jsonschema and _jsonschema is not None:
        validator = _jsonschema.Draft202012Validator(dict(schema))
        errs = sorted(validator.iter_errors(args), key=lambda e: [str(p) for p in e.absolute_path])
        formatted: list[str] = []
        for err in errs:
            loc = ".".join(str(p) for p in err.absolute_path) or "(顶层参数)"
            formatted.append(f"字段 {loc}：{err.message}")
        return formatted

    return _builtin_validate(schema, args)


def pick_repaired_tool_call(
    tool_calls: Sequence[ToolCall],
    expected_name: str,
    *,
    tolerate_name_drift: bool = True,
    schema: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """从修复调用返回的 tool_calls 中提取参数；开启名字漂移容错时兼容「参数名当函数名」。"""
    if not tool_calls:
        return None
    for tc in tool_calls:
        if tc.name == expected_name and isinstance(tc.arguments, dict) and not is_malformed_tool_args(tc.arguments):
            return dict(tc.arguments)

    if tolerate_name_drift and len(tool_calls) == 1:
        only = tool_calls[0]
        if only.name and isinstance(only.arguments, dict) and not is_malformed_tool_args(only.arguments):
            return dict(only.arguments)
    return None


class SchemaValidateAndRepairHook:
    """可插拔 BeforeToolHook：JSON Schema 入参校验 + 窄范围无历史侧路修复。

    设计原则：
    - 校验通过直接放行；原始 JSON 本身畸形则不侧路猜参，直接打回主模型重传；
    - 校验失败且允许修复时，用工具自身 schema 发起最多 `max_attempts` 次窄范围调用，
      不污染主对话历史、不消耗主 Loop 步数；
    - 高风险写工具默认不自动侧路改参（可通过 `should_repair` 策略自定义）。
    """

    def __init__(
        self,
        *,
        order: int = 15,
        max_attempts: int = 3,
        repair_slot: str = "chat.main",
        enable_repair: bool = True,
        tolerate_name_drift: bool = True,
        should_repair: ShouldRepairFn | None = None,
        schema_resolver: SchemaResolverFn | None = None,
        post_repair_validator: PostRepairValidatorFn | None = None,
        max_tokens: int = 2048,
        use_jsonschema: bool = True,
    ) -> None:
        self.order = order
        self._max_attempts = max(1, int(max_attempts))
        self._repair_slot = repair_slot
        self._enable_repair = enable_repair
        self._tolerate_name_drift = tolerate_name_drift
        self._should_repair = should_repair
        self._schema_resolver = schema_resolver
        self._post_repair_validator = post_repair_validator
        self._max_tokens = max(128, int(max_tokens))
        self._use_jsonschema = use_jsonschema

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
    ) -> dict[str, Any] | None:
        slot = mode.model_slots.get("repair", self._repair_slot)
        try:
            chat_client = ctx.llm.chat(slot)
        except Exception:
            return None

        tools_schema = [
            {
                "type": "function",
                "function": {
                    "name": _REPAIR_TOOL_NAME,
                    "description": f"提交修正后的 {spec.name} 调用参数。",
                    "parameters": dict(schema),
                },
            }
        ]
        cur_args: dict[str, Any] = dict(call.arguments)
        cur_errors: list[str] = list(errors)

        for attempt in range(1, self._max_attempts + 1):
            prompt = (
                "你是一个工具调用参数修复助手。系统检测到下面这次工具调用的参数未通过 schema 校验，"
                "请严格依据报错与参数 schema 修正后提交，不要照抄错误参数。\n\n"
                f"- 工具名：{spec.name}\n"
                f"- 工具说明：{spec.description}\n"
                f"- 参数 schema：{json.dumps(dict(schema), ensure_ascii=False)}\n"
                f"- 上一次提交的参数：{json.dumps(cur_args, ensure_ascii=False)}\n"
                f"- 校验报错：{'；'.join(cur_errors)}\n\n"
                f"请修正参数后调用 {_REPAIR_TOOL_NAME} 提交。"
            )
            try:
                resp = await chat_client.complete(
                    [
                        LlmMessage.text("system", "你是严谨的 JSON 参数修复器，只通过工具调用返回修正参数。"),
                        LlmMessage.text("user", prompt),
                    ],
                    tools=tools_schema,
                    options=ChatOptions(
                        enable_thinking=False,
                        temperature=0.0,
                        max_tokens=self._max_tokens,
                        tool_choice={"type": "function", "function": {"name": _REPAIR_TOOL_NAME}},
                    ),
                )
            except Exception as exc:
                logger.warning(
                    "[agent-core] 第 %d/%d 次工具参数侧路修复调用异常：tool=%s err=%s",
                    attempt,
                    self._max_attempts,
                    spec.name,
                    exc,
                )
                continue

            candidate = pick_repaired_tool_call(
                resp.tool_calls,
                _REPAIR_TOOL_NAME,
                tolerate_name_drift=self._tolerate_name_drift,
                schema=schema,
            )
            if candidate is None:
                continue

            cand_errors = validate_tool_arguments(schema, candidate, use_jsonschema=self._use_jsonschema)
            if cand_errors:
                cur_args = candidate
                cur_errors = cand_errors
                continue

            if self._post_repair_validator is not None:
                post_err = self._post_repair_validator(call, candidate, spec, ctx)
                if inspect.isawaitable(post_err):
                    post_err = await post_err
                if post_err:
                    cur_args = candidate
                    cur_errors = [post_err]
                    continue

            return candidate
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

        args = dict(call.arguments or {})
        schema = self._schema_resolver(spec, ctx) if self._schema_resolver is not None else spec.parameters_schema

        if is_malformed_tool_args(args):
            errs = validate_tool_arguments(schema, args, use_jsonschema=self._use_jsonschema)
            return ToolShortCircuitErr(
                error_code="MALFORMED_ARGUMENTS",
                hint=f"调用工具 {call.name} 的参数不是合法 JSON：" + "；".join(errs),
            )

        errors = validate_tool_arguments(schema, args, use_jsonschema=self._use_jsonschema)
        if not errors:
            return ToolProceed()

        if not self._allow_repair(call, spec, mode, ctx):
            return ToolShortCircuitErr(
                error_code="INVALID_ARGUMENTS",
                hint=f"调用工具 {call.name} 的参数不正确：" + "；".join(errors),
            )

        repaired = await self._repair_arguments(
            call=call,
            spec=spec,
            schema=schema,
            errors=errors,
            mode=mode,
            ctx=ctx,
        )
        if repaired is None:
            return ToolShortCircuitErr(
                error_code="INVALID_ARGUMENTS",
                hint=f"调用工具 {call.name} 的参数不正确：" + "；".join(errors),
            )
        return ToolProceed(override_args=repaired)
