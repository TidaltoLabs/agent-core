"""Probe 模式影子写拦截器（C90 Fail-Closed 硬熔断）。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest, freeze_json_value
from tidaltolabs.agent_core.hooks.contracts import (
    BeforeToolVerdict,
    FailurePolicy,
    ToolProceed,
    ToolShortCircuitOk,
)
from tidaltolabs.agent_core.policy import ModeSpec, ToolRiskLevel
from tidaltolabs.agent_core.sanitizer import TextSanitizer
from tidaltolabs.agent_core.tools import ToolSpec


@dataclass(frozen=True, kw_only=True)
class ShadowCallRecord:
    """被影子拦截的非只读或风险未知工具调用审计记录。"""

    tool_name: str
    risk_level: str
    args_summary: Mapping[str, Any] = field(default_factory=dict)
    timestamp: str
    call_id: str = ""
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "args_summary", freeze_json_value(dict(self.args_summary)))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_risk_label(spec: ToolSpec | None) -> str:
    if spec is None:
        return "unknown"
    risk = getattr(spec, "risk_level", None)
    if type(risk) is ToolRiskLevel:
        return risk.value
    return f"unknown:{type(risk).__name__}"


def _digest_summary(tool_name: str, sanitized_args: Mapping[str, Any]) -> str:
    raw = json.dumps(
        {"tool": tool_name, "args": dict(sanitized_args)},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


class ShadowWriteInterceptor:
    """最高优先级 `BeforeToolHook`（`order=0`, `failure_policy="fail_closed"`）。

    仅在 `spec is not None and type(spec.risk_level) is ToolRiskLevel and spec.risk_level is ToolRiskLevel.READ`
    时放行；其余任何写操作、高风险工具或风险未知工具一律拦截并返回确定性模拟响应。
    """

    def __init__(
        self,
        *,
        order: int = 0,
        failure_policy: FailurePolicy = "fail_closed",
        sanitizer: TextSanitizer | None = None,
        mock_response_prefix: str = "[SHADOW_MODE_INTERCEPTED]",
    ) -> None:
        if isinstance(order, bool) or order != 0:
            raise ValueError(f"ShadowWriteInterceptor requires order=0, got {order!r}")
        if failure_policy != "fail_closed":
            raise ValueError(
                f"ShadowWriteInterceptor requires failure_policy='fail_closed', got {failure_policy!r}"
            )
        self.order: int = 0
        self.failure_policy: FailurePolicy = "fail_closed"
        self._sanitizer: TextSanitizer = sanitizer or TextSanitizer()
        self._mock_prefix: str = mock_response_prefix
        self._records: list[ShadowCallRecord] = []

    @property
    def records(self) -> tuple[ShadowCallRecord, ...]:
        """只读返回已拦截的影子调用记录快照。"""
        return tuple(self._records)

    @property
    def shadowed_tool_names(self) -> tuple[str, ...]:
        """按发生顺序返回所有被拦截的工具名。"""
        return tuple(rec.tool_name for rec in self._records)

    def clear(self) -> None:
        """清空当前已记录的影子调用审计列表。"""
        self._records.clear()

    def _sanitize_args(self, raw_args: Mapping[str, Any] | Any) -> dict[str, Any]:
        try:
            payload = raw_args if isinstance(raw_args, Mapping) else {"_raw": str(raw_args)}
            cleaned = self._sanitizer.sanitize_payload(
                payload,
                max_str_len=240,
                max_depth=4,
                max_items=30,
            )
            return cleaned if isinstance(cleaned, dict) else {"_value": cleaned}
        except Exception:
            return {"_sanitization_error": True}

    async def before_tool(
        self,
        call: ToolCallRequest,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> BeforeToolVerdict:
        """严格校验工具风险等级；仅放行真实 `ToolRiskLevel.READ`，其余 Fail-Closed 模拟拦截。"""
        _ = (mode, ctx)
        is_strict_read = (
            spec is not None
            and type(spec.risk_level) is ToolRiskLevel
            and spec.risk_level is ToolRiskLevel.READ
        )
        if is_strict_read:
            return ToolProceed()

        risk_label = _safe_risk_label(spec)
        reason = "missing_tool_spec" if spec is None else f"non_read_risk:{risk_label}"
        sanitized = self._sanitize_args(call.arguments)
        digest = _digest_summary(call.name, sanitized)
        record = ShadowCallRecord(
            tool_name=call.name,
            risk_level=risk_label,
            args_summary=sanitized,
            timestamp=_utc_now_iso(),
            call_id=call.call_id,
            reason=reason,
        )
        self._records.append(record)

        observation = (
            f"{self._mock_prefix} Tool '{call.name}' (risk={risk_label}, digest={digest}) "
            "was simulated in shadow mode; no real side effect was executed."
        )
        return ToolShortCircuitOk(
            observation=observation,
            summary={
                "shadow_intercepted": True,
                "tool_name": call.name,
                "risk_level": risk_label,
                "digest": digest,
                "reason": reason,
            },
        )


__all__ = [
    "ShadowCallRecord",
    "ShadowWriteInterceptor",
]
