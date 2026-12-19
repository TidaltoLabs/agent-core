"""统一工具注册表：支持版本跟踪、Fail-Closed 审批校验、超时保护与隔离审计广播。"""

from __future__ import annotations

import asyncio
import difflib
import logging
import time
from collections.abc import Iterable, Mapping
from typing import Any, Literal

from tidaltolabs.agent_core.context import (
    AgentContext,
    ToolResult,
    compute_tool_args_hash,
    thaw_json_value,
)
from tidaltolabs.agent_core.errors import ToolPolicyError
from tidaltolabs.agent_core.policy import ModeSpec, ToolRiskPolicy
from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog
from tidaltolabs.agent_core.sanitizer import TextSanitizer
from tidaltolabs.agent_core.tools.spec import ToolAuditEvent, ToolAuditListener, ToolSpec

logger = logging.getLogger(__name__)


class ToolRegistry:
    """支持模式隔离、风险策略门禁、pack 筛选、超时控制与全路径结构化审计的统一工具注册表。"""

    def __init__(
        self,
        *,
        sanitizer: TextSanitizer | None = None,
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._audit_listeners: list[tuple[str | None, ToolAuditListener]] = []
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG
        self._sanitizer = sanitizer or TextSanitizer(prompt_catalog=self._catalog)
        self._version: int = 0

    @property
    def version(self) -> int:
        """只读返回单调递增的注册表版本号（供 ToolVisibilityReconciler 指纹检测）。"""
        return self._version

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
        """注册工具并执行可选风险策略静态校验，同时递增注册表版本号。"""
        if risk_policy is not None:
            risk_policy.validate_registration(spec)
        self._tools[spec.name] = spec
        self._version += 1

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
                    "parameters": thaw_json_value(s.parameters_schema),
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
        timeout_sec: float | None = None,
        consumed_approvals: list[tuple[str, str]] | None = None,
    ) -> ToolResult:
        """执行前二次校验（模式、准入、风险策略与审批令牌），带超时保护并全路径审计。"""
        started = time.monotonic()
        spec = self._tools.get(name)
        if spec is None or name in set(excluded_names):
            allowed_names = [
                s.name for s in self.list_tools(mode, ctx, exclude_names=excluded_names)
            ]
            suggested = self.suggest_tool_names(name, allowed_names)
            err_msg = self._catalog.tool_not_found_message(name, suggested, allowed_names)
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
                error_message=f"Tool '{name}' is forbidden in mode {mode.name!r}",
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
                f"Tool '{name}' is forbidden in mode {mode.name!r}",
                error_code="CROSS_MODE_TOOL_FORBIDDEN",
            )

        if not mode.access_policy.can_use_tool(spec, ctx):
            res = ToolResult(
                ok=False,
                error_code="TOOL_ACCESS_DENIED",
                error_message=f"Access denied for tool: {name}",
            )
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
            res = ToolResult(
                ok=False,
                error_code="TOOL_RISK_DENIED",
                error_message=f"Risk policy denied execution of tool: {name}",
            )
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

        if verdict == "require_approval":
            args_hash = compute_tool_args_hash(spec.name, args)
            if not ctx.consume_tool_approval(spec.name, args_hash):
                res = ToolResult(
                    ok=False,
                    error_code="TOOL_APPROVAL_REQUIRED",
                    error_message=f"Tool '{spec.name}' requires valid HITL approval bound to arguments.",
                )
                await self._emit_audit(
                    name,
                    args,
                    ctx,
                    res,
                    started,
                    spec=spec,
                    status_override="blocked",
                    reject_reason="TOOL_APPROVAL_REQUIRED",
                )
                return res
            if consumed_approvals is not None:
                consumed_approvals.append((spec.name, args_hash))

        eff_timeout = spec.timeout_sec if spec.timeout_sec is not None else timeout_sec
        try:
            coro = spec.handler(args, ctx)
            if eff_timeout is not None and eff_timeout > 0:
                res = await asyncio.wait_for(coro, timeout=float(eff_timeout))
            else:
                res = await coro
        except asyncio.TimeoutError:
            res = ToolResult(
                ok=False,
                error_code="TOOL_TIMEOUT",
                error_message=f"Tool '{name}' timed out after {eff_timeout}s.",
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            res = ToolResult(
                ok=False,
                error_code="TOOL_EXECUTION_ERROR",
                error_message=f"Tool execution failed: {exc}",
            )
        await self._emit_audit(name, args, ctx, res, started, spec=spec)
        return res

    async def emit_audit_event(self, event: ToolAuditEvent, ctx: AgentContext) -> None:
        """向全部结构化审计监听器广播标准 `ToolAuditEvent`（单监听器异常隔离）。"""
        for _, listener in list(self._audit_listeners):
            try:
                await listener(event, ctx)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "[agent-core] Tool audit listener %s failed (isolated): %s",
                    getattr(listener, "__name__", type(listener).__name__),
                    exc,
                    exc_info=True,
                )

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
