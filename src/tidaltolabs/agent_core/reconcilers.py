"""内置 6 大水平触发状态协调器（StateReconciler）与标准执行顺序槽位常量。"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
from typing import Any

from tidaltolabs.agent_llm import LlmMessage

from tidaltolabs.agent_core.compaction import (
    BudgetAccount,
    ContextGovernance,
    apply_active_window_pruning,
    compaction_helped,
    decide_budget_tier,
    ensure_tool_call_pairing,
    estimate_messages_tokens,
    estimate_tools_tokens,
)
from tidaltolabs.agent_core.context import resolve_effective_packs, thaw_json_value
from tidaltolabs.agent_core.hooks import FailurePolicy
from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog
from tidaltolabs.agent_core.state import (
    DisclosureMode,
    LoopConfig,
    MicroCompactedCallback,
    ReconcileResult,
    TurnState,
)
from tidaltolabs.agent_core.tool_graph import ToolGraph, annotate_tool_parameters
from tidaltolabs.agent_core.tools import ToolRegistry, ToolSpec

logger = logging.getLogger(__name__)

#: 内置 StateReconciler 标准执行顺序槽位常量（自定义扩展默认锚定在 25，确保预算/思考/配对守卫拥有最终把关权）
RECONCILER_ORDER_EXTERNAL_MESSAGES = 10
RECONCILER_ORDER_BUDGET_NUDGE = 15
RECONCILER_ORDER_TOOL_VISIBILITY = 20
RECONCILER_ORDER_CUSTOM_DEFAULT = 25
RECONCILER_ORDER_CONTEXT_BUDGET = 30
RECONCILER_ORDER_THINKING_POLICY = 40
RECONCILER_ORDER_PROTOCOL_PAIRING = 50


class ExternalMessageReconciler:
    """内置协调器（order=10）：排空并注入步间到达的外部插话/补偿消息。"""

    name: str = "external_messages"
    order: int = RECONCILER_ORDER_EXTERNAL_MESSAGES
    failure_policy: FailurePolicy = "fail_open"

    async def reconcile(self, state: TurnState) -> ReconcileResult | None:
        if not state.pending_external_messages:
            return None
        injected = list(state.pending_external_messages)
        state.pending_external_messages.clear()
        state.messages.extend(injected)
        return ReconcileResult(changed=True, reason="external_messages_injected")


class BudgetNudgeReconciler:
    """内置协调器（order=15）：以投影尾注形式注入当步剩余步数收敛提示，用完即消零历史残留。"""

    name: str = "budget_nudge"
    order: int = RECONCILER_ORDER_BUDGET_NUDGE
    failure_policy: FailurePolicy = "fail_open"

    def __init__(self, config: LoopConfig, *, prompt_catalog: PromptCatalog | None = None) -> None:
        self._cfg = config
        self._catalog: PromptCatalog = prompt_catalog or config.prompt_catalog or DEFAULT_PROMPT_CATALOG

    async def reconcile(self, state: TurnState) -> ReconcileResult | None:
        if not state.spec.profile.budget_nudge_enabled or state.step <= 1:
            return None
        max_steps = max(1, state.spec.max_steps if state.spec.max_steps is not None else state.mode.default_max_steps)
        thresholds: set[int] = set(self._cfg.budget_nudge_steps)
        if self._cfg.budget_nudge_remaining_steps > 0:
            thresholds.add(self._cfg.budget_nudge_remaining_steps)
        remaining = max_steps - state.step + 1
        if remaining not in thresholds:
            return None
        if state.step in state.compaction.budget_nudged_steps:
            return None
        state.compaction.budget_nudged_steps.add(state.step)

        if self._cfg.budget_nudge_builder is not None:
            custom_nudge = self._cfg.budget_nudge_builder(remaining, state.step, max_steps, state.ctx)
            if not custom_nudge:
                return None
            msg = LlmMessage.text("user", custom_nudge)
        else:
            notes = state.ctx.working_memory.render_pinned_notes()
            nudge = self._catalog.budget_nudge(remaining)
            if notes:
                nudge = f"{nudge}\n\n{notes}"
            msg = LlmMessage.text("user", nudge)
        state.ephemeral_tail_messages.append(msg)
        return ReconcileResult(changed=True, reason="budget_nudge_injected")


class ToolVisibilityReconciler:
    """内置协调器（order=20）：基于注册表/图谱版本号及 Schema 哈希刷新可见工具集。"""

    name: str = "tool_visibility"
    order: int = RECONCILER_ORDER_TOOL_VISIBILITY
    failure_policy: FailurePolicy = "fail_closed"

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        tool_graph: ToolGraph | None = None,
        prompt_catalog: PromptCatalog | None = None,
        disclosure_mode: DisclosureMode = "dynamic_schema",
    ) -> None:
        self._registry = registry
        self._tool_graph = tool_graph
        self._graph_version: int = 0
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG
        self._disclosure_mode: DisclosureMode = disclosure_mode

    def set_disclosure_mode(self, disclosure_mode: DisclosureMode) -> None:
        """动态更新工具披露模式（dynamic_schema / append_only_schema / frozen_prefix_guard）。"""
        self._disclosure_mode = disclosure_mode

    def set_tool_graph(self, tool_graph: ToolGraph | None) -> None:
        """动态更新控制平面工具关联图谱并递增图谱版本号。"""
        self._tool_graph = tool_graph
        self._graph_version += 1

    def _read_packs_and_extra(self, state: TurnState) -> tuple[list[str] | None, tuple[str, ...]]:
        if state.ctx.active_packs is None and "initial_packs" in state.route_hints:
            raw_packs = state.route_hints.get("initial_packs")
            state.ctx.route_initial_packs = list(raw_packs) if raw_packs is not None else None
        return resolve_effective_packs(state.ctx, state.route_hints)

    @staticmethod
    def _hash_locked_tools(locked_tools: Any) -> str | None:
        if locked_tools is None:
            return None
        items = [
            {
                "name": s.name,
                "description": s.description,
                "parameters": thaw_json_value(s.parameters_schema),
            }
            for s in locked_tools
        ]
        raw = json.dumps(items, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _compute_fingerprint(self, state: TurnState) -> str:
        packs, extra_names = self._read_packs_and_extra(state)
        annotate_flag = bool(self._tool_graph is not None and state.spec.annotate_tool_graph)
        payload = {
            "mode": state.mode.name,
            "packs": list(packs) if packs is not None else None,
            "extra": list(extra_names),
            "excluded": sorted(state.spec.excluded_tool_names),
            "locked_hash": self._hash_locked_tools(state.spec.locked_tools),
            "registry_version": self._registry.version,
            "graph_version": self._graph_version if annotate_flag else 0,
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _resolve_visible_specs(self, state: TurnState) -> list[ToolSpec]:
        spec = state.spec
        ctx = state.ctx
        mode = state.mode
        excluded = set(spec.excluded_tool_names)

        if spec.locked_tools is not None:
            return [s for s in spec.locked_tools if s.name not in excluded]

        packs, extra_names = self._read_packs_and_extra(state)

        if packs is None and not extra_names:
            return self._registry.list_tools(mode, ctx, exclude_names=excluded)

        selected: list[ToolSpec] = []
        seen: set[str] = set()
        if packs is not None:
            for item in self._registry.list_tools(mode, ctx, packs=packs, exclude_names=excluded):
                if item.name not in seen:
                    selected.append(item)
                    seen.add(item.name)
        if extra_names:
            extra_set = set(extra_names)
            for item in self._registry.list_tools(mode, ctx, exclude_names=excluded):
                if item.name in extra_set and item.name not in seen:
                    selected.append(item)
                    seen.add(item.name)
        return selected

    def _build_openai_tools(self, state: TurnState, specs: list[ToolSpec]) -> list[dict[str, Any]]:
        if self._tool_graph is not None and state.spec.annotate_tool_graph:
            return [
                {
                    "type": "function",
                    "function": {
                        "name": s.name,
                        "description": s.description,
                        "parameters": annotate_tool_parameters(
                            s,
                            self._tool_graph,
                            prompt_catalog=self._catalog,
                        ),
                    },
                }
                for s in specs
            ]
        return self._registry.to_openai_tools(specs)

    def _resolve_frozen_all_specs(self, state: TurnState) -> list[ToolSpec]:
        spec = state.spec
        excluded = set(spec.excluded_tool_names)
        if spec.locked_tools is not None:
            specs = [s for s in spec.locked_tools if s.name not in excluded]
        else:
            specs = self._registry.list_tools(state.mode, state.ctx, exclude_names=excluded)
        return sorted(specs, key=lambda s: s.name)

    def _append_frozen_guidance_tail(self, state: TurnState) -> None:
        # 子代理显式锁定 locked_tools 时，工具白名单已完全确定，不注入动态解锁引导尾注
        if state.spec.locked_tools is not None:
            return
        packs, extra_names = self._read_packs_and_extra(state)
        if packs is None and not extra_names:
            return
        unlocked_specs = self._resolve_visible_specs(state)
        unlocked_names = sorted(s.name for s in unlocked_specs)
        summary = ", ".join(unlocked_names) if unlocked_names else "(none)"
        meta_tools = sorted(s.name for s in state.tools.visible_specs if s.is_meta)
        state.ephemeral_tail_messages.append(
            LlmMessage.text(
                "user",
                self._catalog.frozen_disclosure_notice(summary, meta_tools),
            )
        )

    async def reconcile(self, state: TurnState) -> ReconcileResult | None:
        fp = self._compute_fingerprint(state)
        state.tools.desired_fingerprint = fp
        if self._disclosure_mode == "frozen_prefix_guard":
            # 整轮冻结工具 Schema 顺序与内容（字节级不变），仅经尾注软引导提示已解锁集合
            if not state.tools.frozen_initialized:
                frozen_specs = self._resolve_frozen_all_specs(state)
                state.tools.visible_specs = frozen_specs
                state.tools.openai_tools = self._build_openai_tools(state, frozen_specs)
                state.tools.resolved_fingerprint = fp
                state.tools.dirty = False
                state.tools.frozen_initialized = True
                self._append_frozen_guidance_tail(state)
                return ReconcileResult(changed=True, reason="tools_schema_frozen")
            self._append_frozen_guidance_tail(state)
            state.tools.dirty = False
            return None

        if not state.tools.dirty and fp == state.tools.resolved_fingerprint:
            return None
        specs = self._resolve_visible_specs(state)
        if self._disclosure_mode == "append_only_schema":
            # 保留已有顺序不重排，仅将新解锁工具按稳定键追加到末尾
            if state.tools.visible_specs:
                existing_names = {s.name for s in state.tools.visible_specs}
                new_items = sorted((s for s in specs if s.name not in existing_names), key=lambda s: s.name)
                if not new_items:
                    state.tools.resolved_fingerprint = fp
                    state.tools.dirty = False
                    return None
                specs = [*state.tools.visible_specs, *new_items]
            else:
                specs = sorted(specs, key=lambda s: s.name)
        state.tools.visible_specs = specs
        state.tools.openai_tools = self._build_openai_tools(state, specs)
        state.tools.resolved_fingerprint = fp
        state.tools.dirty = False
        return ReconcileResult(changed=True, reason="tools_schema_refreshed")


class ContextBudgetReconciler:
    """内置协调器（order=30）：钳位水印微压缩、4 档预算评估、真 Tier 2 故障熔断锁与硬保底。"""

    name: str = "context_budget"
    order: int = RECONCILER_ORDER_CONTEXT_BUDGET
    failure_policy: FailurePolicy = "fail_open"

    def __init__(
        self,
        compaction: ContextGovernance,
        *,
        on_micro_compacted: MicroCompactedCallback | None = None,
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        self._compaction = compaction
        self._on_micro_compacted = on_micro_compacted
        self._catalog: PromptCatalog = prompt_catalog or compaction.prompt_catalog or DEFAULT_PROMPT_CATALOG

    def _resolve_window(self, state: TurnState) -> int:
        if state.compaction.context_window_override is not None:
            win = int(state.compaction.context_window_override)
        elif state.spec.context_window is not None:
            win = int(state.spec.context_window)
        else:
            cfg_default = self._compaction.config.default_context_window
            slot = state.active_llm_slot or state.spec.default_slot or state.mode.model_slots.get("main", "chat.main")
            try:
                win = int(state.ctx.llm.resolve_context_window(slot, is_slot=True, default=cfg_default))
            except Exception:
                win = cfg_default
        if state.mode.context_window_budget is not None and state.mode.context_window_budget > 0:
            win = min(win, int(state.mode.context_window_budget))
        return win

    def compute_hard_limit(self, state: TurnState, *, tools_tokens: int) -> int:
        """结合显式覆写或当前窗口与 tools_schema 偏移计算硬截断阈值。"""
        if state.spec.overflow_hard_limit_tokens is not None:
            return int(state.spec.overflow_hard_limit_tokens)
        cfg = self._compaction.config
        window = self._resolve_window(state)
        return min(cfg.overflow_hard_limit_tokens, max(512, int(window * cfg.hard_budget_ratio) - tools_tokens))

    async def reconcile(self, state: TurnState) -> ReconcileResult | None:
        comp = state.compaction
        cat = self._catalog
        state.tools.disable_for_step = False
        triggered_layers: list[str] = []
        changed = False
        before_tokens = estimate_messages_tokens(state.messages)

        if len(state.messages) > comp.last_compacted_msg_count:
            comp.tier1_helped_last = True
            if not comp.tier2_failed:
                comp.tier2_helped_last = True

        cfg = self._compaction.config
        window = self._resolve_window(state)
        raw_micro_override = state.spec.micro_compact_trigger_tokens
        base_micro_trigger = max(
            64,
            int(raw_micro_override if raw_micro_override is not None else cfg.micro_compact_trigger_tokens),
        )
        eff_micro_trigger = (
            base_micro_trigger
            if window > base_micro_trigger
            else min(base_micro_trigger, max(64, int(window * cfg.mid_budget_ratio)))
        )

        # 1. 先按钳位后阈值执行高水位微压缩，保障小窗口（如 32K）及时触发低成本 Tier 1
        micro_notified = False
        state.messages, compacted_cnt = self._compaction.maybe_micro_compact(
            state.messages,
            trigger_tokens=eff_micro_trigger,
        )
        if compacted_cnt > 0:
            changed = True
            triggered_layers.append("micro")
            comp.last_compacted_msg_count = len(state.messages)
            if self._on_micro_compacted is not None:
                notes = self._on_micro_compacted(compacted_cnt, state.step, state.ctx)
                if inspect.isawaitable(notes):
                    notes = await notes
                micro_notified = True
                if notes:
                    state.messages.extend(notes)
                    comp.last_compacted_msg_count = len(state.messages)

        # 2. 计入 tools_schema 与瞬态尾注偏移核算真实上下文占用
        tools_tokens = estimate_tools_tokens(state.tools.openai_tools)
        tail_tokens = estimate_messages_tokens(state.ephemeral_tail_messages)
        msg_tokens = estimate_messages_tokens(state.messages) + tail_tokens
        account = BudgetAccount(messages_tokens=msg_tokens, tools_tokens=tools_tokens, window=window)
        tier = decide_budget_tier(
            account.ratio,
            soft=cfg.soft_budget_ratio,
            mid=cfg.mid_budget_ratio,
            hard=cfg.hard_budget_ratio,
        )
        comp.budget_tier = tier
        tier1_allowed_by_watermark = msg_tokens >= eff_micro_trigger or tier >= 3

        if cfg.enable_tier1_pruning and tier >= 1 and tier1_allowed_by_watermark and comp.tier1_helped_last:
            keep_rounds = cfg.tightened_keep_tool_rounds if tier == 1 else max(1, cfg.tightened_keep_tool_rounds - 1)
            before_pruned_tokens = estimate_messages_tokens(state.messages)
            pruned, p_cnt = apply_active_window_pruning(
                state.messages,
                keep_recent_tool_rounds=keep_rounds,
                prompt_catalog=cat,
            )
            if p_cnt > 0:
                after_pruned_tokens = estimate_messages_tokens(pruned)
                comp.tier1_helped_last = compaction_helped(
                    before_pruned_tokens,
                    after_pruned_tokens,
                    min_gain_ratio=cfg.min_compact_gain_ratio,
                )
                state.messages = pruned
                comp.last_compacted_msg_count = len(state.messages)
                changed = True
                triggered_layers.append("tier1_prune")
                if self._on_micro_compacted is not None and not micro_notified:
                    notes = self._on_micro_compacted(p_cnt, state.step, state.ctx)
                    if inspect.isawaitable(notes):
                        notes = await notes
                    micro_notified = True
                    if notes:
                        state.messages.extend(notes)
                        comp.last_compacted_msg_count = len(state.messages)
                msg_tokens = (
                    estimate_messages_tokens(state.messages)
                    + estimate_messages_tokens(state.ephemeral_tail_messages)
                )
                tier = decide_budget_tier(
                    BudgetAccount(
                        messages_tokens=msg_tokens,
                        tools_tokens=tools_tokens,
                        window=window,
                    ).ratio,
                    soft=cfg.soft_budget_ratio,
                    mid=cfg.mid_budget_ratio,
                    hard=cfg.hard_budget_ratio,
                )
                comp.budget_tier = tier

        # Tier 2 钳位触发阈值，避免无视 history_compact_trigger_tokens 提前抢跑
        base_history_trigger = max(64, int(cfg.history_compact_trigger_tokens))
        eff_history_trigger = (
            base_history_trigger
            if window > base_history_trigger
            else min(base_history_trigger, max(64, int(window * cfg.mid_budget_ratio)))
        )
        tier2_allowed_by_watermark = msg_tokens >= eff_history_trigger or tier >= 3

        keep_recent = max(2, cfg.keep_recent_history_messages)
        non_sys = [m for m in state.messages if m.role != "system"]
        sys_prefix = [m for m in state.messages if m.role == "system"]
        if (
            cfg.enable_tier2_summary
            and tier >= 2
            and tier1_allowed_by_watermark
            and tier2_allowed_by_watermark
            and not comp.tier2_failed
            and comp.tier2_helped_last
            and len(non_sys) > keep_recent
        ):
            before_t2 = estimate_messages_tokens(state.messages)
            compactor_slot = (
                state.mode.model_slots.get("compactor")
                or state.active_llm_slot
                or state.spec.default_slot
                or "chat.main"
            )
            try:
                outcome = await self._compaction.maybe_compact_history(
                    llm=state.ctx.llm,
                    compactor_slot=compactor_slot,
                    existing_summary=comp.rolling_summary,
                    history=non_sys,
                    force=True,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "[agent-core] Tier 2 rolling summary failed; circuit-broken for turn: %s",
                    exc,
                    exc_info=True,
                )
                comp.tier2_failed = True
                comp.tier2_helped_last = False
                comp.last_compacted_msg_count = len(state.messages)
                outcome = None

            if outcome is not None and outcome.usage is not None:
                state.usage.add_usage(outcome.usage, increment_llm_calls=True)

            if outcome is not None and outcome.llm_failed:
                logger.warning(
                    "[agent-core] Tier 2 rolling summary LLM returned failure; circuit-broken for turn"
                )
                comp.tier2_failed = True
                comp.tier2_helped_last = False
                comp.last_compacted_msg_count = len(state.messages)

            if outcome is not None and outcome.compacted and outcome.summary:
                summarized = [
                    *sys_prefix,
                    LlmMessage.text("user", f"{cat.summary_section_header}\n{outcome.summary}"),
                    LlmMessage.text("assistant", cat.summary_ack_reply),
                    *outcome.kept_history,
                ]
                after_t2 = estimate_messages_tokens(summarized)
                if compaction_helped(before_t2, after_t2, min_gain_ratio=cfg.min_compact_gain_ratio):
                    state.messages = summarized
                    comp.rolling_summary = outcome.summary
                    comp.last_compacted_msg_count = len(state.messages)
                    changed = True
                    triggered_layers.append("tier2_summary")
                else:
                    comp.tier2_helped_last = False
                    comp.last_compacted_msg_count = len(state.messages)

        # 3. 硬熔断与档位 3 诚实无工具降级
        eff_hard_limit = self.compute_hard_limit(state, tools_tokens=tools_tokens)
        tail_tokens_now = estimate_messages_tokens(state.ephemeral_tail_messages)
        msg_hard_limit = max(256, eff_hard_limit - tail_tokens_now)
        state.messages, trimmed = self._compaction.enforce_overflow_guard(
            state.messages,
            hard_limit_tokens=msg_hard_limit,
            ensure_pairing=False,
        )
        if trimmed:
            comp.last_compacted_msg_count = len(state.messages)
            changed = True
            triggered_layers.append("overflow_guard")

        if tier >= 3 and window > 0:
            after_account = BudgetAccount(
                messages_tokens=estimate_messages_tokens(state.messages) + tail_tokens_now,
                tools_tokens=tools_tokens,
                window=window,
            )
            if after_account.ratio >= cfg.hard_budget_ratio:
                state.tools.disable_for_step = True
                changed = True

        for layer in triggered_layers:
            if layer not in comp.compacted_layers:
                comp.compacted_layers.append(layer)

        events: tuple[tuple[str, dict[str, Any]], ...] = ()
        after_tokens = estimate_messages_tokens(state.messages)
        if triggered_layers and after_tokens < before_tokens:
            events = (
                (
                    "context_compacted",
                    {
                        "beforeTokens": before_tokens,
                        "afterTokens": after_tokens,
                        "keptMessages": len(state.messages),
                    },
                ),
            )

        return (
            ReconcileResult(
                changed=True,
                reason=f"budget_tier_{tier}",
                events=events,
            )
            if changed
            else None
        )


class ProtocolPairingReconciler:
    """内置协调器（order=50）：强保证唯一头部 system 及每条 tool_call ↔ tool 结果配对。"""

    name: str = "protocol_pairing"
    order: int = RECONCILER_ORDER_PROTOCOL_PAIRING
    failure_policy: FailurePolicy = "fail_closed"

    def __init__(self, *, prompt_catalog: PromptCatalog | None = None) -> None:
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG

    async def reconcile(self, state: TurnState) -> ReconcileResult | None:
        if not state.messages:
            return None
        repaired = ensure_tool_call_pairing(
            state.messages,
            missing_placeholder=self._catalog.missing_tool_result_placeholder,
            merge_system_messages=True,
        )
        if len(repaired) != len(state.messages) or any(
            a is not b for a, b in zip(repaired, state.messages, strict=True)
        ):
            state.messages = repaired
            return ReconcileResult(changed=True, reason="protocol_pairing_repaired")
        return None


class ThinkingPolicyReconciler:
    """内置协调器（order=40）：依据步数及窗口水位统一计算当步是否开启 Thinking。"""

    name: str = "thinking_policy"
    order: int = RECONCILER_ORDER_THINKING_POLICY
    failure_policy: FailurePolicy = "fail_open"

    def __init__(self, config: LoopConfig) -> None:
        self._cfg = config

    async def reconcile(self, state: TurnState) -> ReconcileResult | None:
        base_enable = (
            state.spec.enable_thinking
            if state.spec.enable_thinking is not None
            else self._cfg.enable_thinking
        )
        eff = base_enable
        if self._cfg.thinking_policy is not None:
            est_tokens = estimate_messages_tokens(state.messages) + estimate_messages_tokens(
                state.ephemeral_tail_messages
            )
            eff = self._cfg.thinking_policy.should_enable_thinking(
                base_enable=base_enable,
                step=max(1, state.step),
                estimated_tokens=est_tokens,
            )
        prev = state.effective_enable_thinking
        state.effective_enable_thinking = eff
        if prev != eff:
            return ReconcileResult(changed=True, reason="thinking_policy_updated")
        return None


__all__ = [
    "RECONCILER_ORDER_BUDGET_NUDGE",
    "RECONCILER_ORDER_CONTEXT_BUDGET",
    "RECONCILER_ORDER_CUSTOM_DEFAULT",
    "RECONCILER_ORDER_EXTERNAL_MESSAGES",
    "RECONCILER_ORDER_PROTOCOL_PAIRING",
    "RECONCILER_ORDER_THINKING_POLICY",
    "RECONCILER_ORDER_TOOL_VISIBILITY",
    "BudgetNudgeReconciler",
    "ContextBudgetReconciler",
    "ExternalMessageReconciler",
    "ProtocolPairingReconciler",
    "ThinkingPolicyReconciler",
    "ToolVisibilityReconciler",
]
