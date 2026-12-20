"""单轮工作记忆、重复读缓存、失败签名去重与熔断控制器。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog

if TYPE_CHECKING:
    from tidaltolabs.agent_core.compaction import (
        MIN_COMPACT_GAIN_RATIO,
        TIGHTENED_KEEP_TOOL_ROUNDS,
        BudgetAccount,
        BudgetTier,
        CompactionConfig,
        CompactionOutcome,
        ContextGovernance,
        apply_active_window_pruning,
        compaction_helped,
        decide_budget_tier,
        ensure_tool_call_pairing,
        estimate_messages_tokens,
        estimate_text_tokens,
        estimate_tools_tokens,
        extract_message_text,
        micro_compact_messages,
    )


@dataclass(frozen=True)
class LoopPolicy:
    """Loop 纠偏与熔断策略配置。"""

    scope_retry_limit: int = 3
    global_breaker_limit: int = 5
    max_tripped_scopes: int = 2
    same_reason_limit: int = 2


@dataclass(frozen=True)
class CircuitBreakerDecision:
    """单次工具调用后的策略判定结果。"""

    scope_key: str
    scope_attempt: int
    scope_limit: int
    global_consecutive_failures: int
    global_limit: int
    emit_retry_guidance: bool
    scope_tripped: bool
    abort_loop: bool
    abort_reason: str | None
    guidance_note: str


def canonical_args_key(tool_name: str, args: dict[str, Any]) -> str:
    """生成只读幂等工具的规范化缓存键。"""
    norm: dict[str, Any] = {}
    for k in sorted(args.keys()):
        v = args[k]
        if isinstance(v, str):
            v = " ".join(v.strip().split())
        norm[k] = v
    return f"{tool_name}::{json.dumps(norm, sort_keys=True, ensure_ascii=False)}"


def call_signature(tool_name: str, args: dict[str, Any]) -> str:
    """生成工具名与参数的稳定哈希签名，用于拦截重复失败原样重试。"""
    raw = canonical_args_key(tool_name, args).lower()
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{tool_name}::{digest}"


@dataclass
class LoopWorkingMemory:
    """单轮 Loop 内确定性工作记忆、读缓存复用与局部/全局熔断器。"""

    policy: LoopPolicy = field(default_factory=LoopPolicy)
    read_cache: dict[str, str] = field(default_factory=dict)
    failed_signatures: dict[str, str] = field(default_factory=dict)
    scope_consecutive_failures: dict[str, int] = field(default_factory=dict)
    scope_last_reason: dict[str, str] = field(default_factory=dict)
    scope_same_reason_streak: dict[str, int] = field(default_factory=dict)
    tripped_scopes: dict[str, str] = field(default_factory=dict)
    global_consecutive_failures: int = 0
    pinned_notes: list[str] = field(default_factory=list)
    abort_reason: str | None = None
    key_normalizer: Callable[[str, dict[str, Any]], str] | None = None
    prompt_catalog: PromptCatalog | None = None

    @property
    def _catalog(self) -> PromptCatalog:
        return self.prompt_catalog or DEFAULT_PROMPT_CATALOG

    def _make_read_key(self, tool_name: str, args: dict[str, Any]) -> str:
        if self.key_normalizer is not None:
            return self.key_normalizer(tool_name, args)
        return canonical_args_key(tool_name, args)

    def _make_signature(self, tool_name: str, args: dict[str, Any]) -> str:
        if self.key_normalizer is not None:
            raw = self.key_normalizer(tool_name, args).lower()
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
            return f"{tool_name}::{digest}"
        return call_signature(tool_name, args)

    def pin_note(self, note: str) -> None:
        """钉住关键工作记忆（去重保留），防止微压缩后遗忘。"""
        clean = (note or "").strip()
        if clean and clean not in self.pinned_notes:
            self.pinned_notes.append(clean)

    def render_pinned_notes(self, *, max_items: int = 12) -> str:
        """渲染 Append-Only 用户后缀可用的钉住记忆区块。"""
        if not self.pinned_notes:
            return ""
        items = self.pinned_notes[-max_items:]
        return f"{self._catalog.pinned_notes_header}\n" + "\n".join(f"- {n}" for n in items)

    def check_read_cache(self, tool_name: str, args: dict[str, Any]) -> str | None:
        """命中同参幂等读缓存时返回缓存内容。"""
        return self.read_cache.get(self._make_read_key(tool_name, args))

    def check_failed_signature(self, tool_name: str, args: dict[str, Any]) -> str | None:
        """命中完全相同参数的失败调用签名时返回上次报错摘要。"""
        return self.failed_signatures.get(self._make_signature(tool_name, args))

    def clear_failed_signature(self, tool_name: str, args: dict[str, Any]) -> None:
        """清除指定调用的失败签名记录（用于上下文策略变更后允许重新尝试）。"""
        self.failed_signatures.pop(self._make_signature(tool_name, args), None)

    def reset_scope(self, scope_key: str) -> None:
        """重置指定作用域的连续失败与熔断状态。"""
        scope = (scope_key or "default").strip() or "default"
        self.scope_consecutive_failures.pop(scope, None)
        self.scope_last_reason.pop(scope, None)
        self.scope_same_reason_streak.pop(scope, None)
        self.tripped_scopes.pop(scope, None)

    def check_scope_tripped(self, scope_key: str) -> str | None:
        """若当前作用域已被局部熔断，返回熔断原因（与 record_outcome 归一化口径对齐）。"""
        return self.tripped_scopes.get((scope_key or "default").strip() or "default")

    def record_outcome(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        ok: bool,
        cacheable: bool = False,
        observation_text: str = "",
        error_code: str | None = None,
        error_message: str | None = None,
        scope_key: str = "default",
    ) -> CircuitBreakerDecision:
        """记录单次工具结果并评估是否触发局部或全局熔断。"""
        scope = (scope_key or "default").strip() or "default"
        if ok:
            if cacheable and observation_text:
                self.read_cache[self._make_read_key(tool_name, args)] = observation_text
            self.global_consecutive_failures = 0
            self.scope_consecutive_failures[scope] = 0
            self.scope_same_reason_streak[scope] = 0
            self.scope_last_reason.pop(scope, None)
            return CircuitBreakerDecision(
                scope_key=scope,
                scope_attempt=0,
                scope_limit=self.policy.scope_retry_limit,
                global_consecutive_failures=0,
                global_limit=self.policy.global_breaker_limit,
                emit_retry_guidance=False,
                scope_tripped=False,
                abort_loop=False,
                abort_reason=None,
                guidance_note="",
            )

        err_reason = str(error_code or "TOOL_ERROR")
        self.failed_signatures[self._make_signature(tool_name, args)] = str(error_message or err_reason)[:400]

        self.global_consecutive_failures += 1
        attempt = self.scope_consecutive_failures.get(scope, 0) + 1
        self.scope_consecutive_failures[scope] = attempt

        if self.scope_last_reason.get(scope) == err_reason:
            same_streak = self.scope_same_reason_streak.get(scope, 0) + 1
        else:
            same_streak = 1
        self.scope_last_reason[scope] = err_reason
        self.scope_same_reason_streak[scope] = same_streak

        scope_tripped = False
        abort_loop = False
        abort_reason: str | None = None
        guidance = ""

        if attempt >= self.policy.scope_retry_limit or same_streak >= self.policy.same_reason_limit:
            scope_tripped = True
            self.tripped_scopes[scope] = err_reason
            guidance = self._catalog.scope_tripped_guidance(scope, err_reason)
            self.pin_note(guidance)

        if (
            self.global_consecutive_failures >= self.policy.global_breaker_limit
            or len(self.tripped_scopes) >= self.policy.max_tripped_scopes
        ):
            abort_loop = True
            abort_reason = (
                "GLOBAL_CONSECUTIVE_FAILURES"
                if self.global_consecutive_failures >= self.policy.global_breaker_limit
                else "MAX_TRIPPED_SCOPES_EXCEEDED"
            )
            self.abort_reason = abort_reason

        return CircuitBreakerDecision(
            scope_key=scope,
            scope_attempt=attempt,
            scope_limit=self.policy.scope_retry_limit,
            global_consecutive_failures=self.global_consecutive_failures,
            global_limit=self.policy.global_breaker_limit,
            emit_retry_guidance=not abort_loop,
            scope_tripped=scope_tripped,
            abort_loop=abort_loop,
            abort_reason=abort_reason,
            guidance_note=guidance,
        )


_COMPACTION_EXPORTS = frozenset({
    "MIN_COMPACT_GAIN_RATIO",
    "TIGHTENED_KEEP_TOOL_ROUNDS",
    "BudgetAccount",
    "BudgetTier",
    "CompactionConfig",
    "CompactionOutcome",
    "ContextGovernance",
    "apply_active_window_pruning",
    "compaction_helped",
    "decide_budget_tier",
    "ensure_tool_call_pairing",
    "estimate_messages_tokens",
    "estimate_text_tokens",
    "estimate_tools_tokens",
    "extract_message_text",
    "micro_compact_messages",
})


def __getattr__(name: str) -> Any:
    """按需延迟重导出 compaction 压缩符号，避免与 context -> memory 形成循环导入。"""
    if name in _COMPACTION_EXPORTS:
        from tidaltolabs.agent_core import compaction

        return getattr(compaction, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MIN_COMPACT_GAIN_RATIO",
    "TIGHTENED_KEEP_TOOL_ROUNDS",
    "BudgetAccount",
    "BudgetTier",
    "CircuitBreakerDecision",
    "CompactionConfig",
    "CompactionOutcome",
    "ContextGovernance",
    "LoopPolicy",
    "LoopWorkingMemory",
    "apply_active_window_pruning",
    "call_signature",
    "canonical_args_key",
    "compaction_helped",
    "decide_budget_tier",
    "ensure_tool_call_pairing",
    "estimate_messages_tokens",
    "estimate_text_tokens",
    "estimate_tools_tokens",
    "extract_message_text",
    "micro_compact_messages",
]
