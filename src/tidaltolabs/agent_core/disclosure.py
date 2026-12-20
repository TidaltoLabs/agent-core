"""渐进式工具披露闭环：单步结果预算裁剪去重 Hook、披露增量 Hook 与 meta 元工具工厂。"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest, ToolResult, resolve_effective_packs
from tidaltolabs.agent_core.hooks import (
    AfterToolOutcome,
    BeforeToolVerdict,
    FailurePolicy,
    ToolProceed,
    ToolShortCircuitErr,
)
from tidaltolabs.agent_core.policy import ModeSpec, ToolRiskLevel
from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog
from tidaltolabs.agent_core.state import DisclosureMode
from tidaltolabs.agent_core.tool_graph import ToolGraph, build_tool_graph, extract_consumed_entities, rank_tools
from tidaltolabs.agent_core.tools import DisclosureDelta, ToolRegistry, ToolSpec, local_tool

logger = logging.getLogger(__name__)


def _truncate_text_boundary(
    text: str,
    max_chars: int,
    *,
    catalog: PromptCatalog = DEFAULT_PROMPT_CATALOG,
) -> str:
    limit = max(800, int(max_chars))
    if len(text) <= limit:
        return text
    head_len = limit - 120
    omitted = len(text) - head_len
    return f"{text[:head_len]}{catalog.tool_result_truncated(limit, omitted)}"


class ToolResultBudgetHook:
    """AfterToolHook（默认 order=20，位于 WorkingMemory(10) 之后以保障原文先入缓存）。"""

    def __init__(
        self,
        *,
        order: int = 20,
        max_chars: int = 32_000,
        dedup_min_chars: int = 512,
        failure_policy: FailurePolicy = "fail_open",
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        self.order = order
        self.failure_policy: FailurePolicy = failure_policy
        self._explicit_catalog: PromptCatalog | None = prompt_catalog
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG
        self._max_chars = max(800, int(max_chars))
        self._dedup_min_chars = max(128, int(dedup_min_chars))

    def bind_prompt_catalog(self, catalog: PromptCatalog) -> None:
        """在未显式指定 prompt_catalog 时自动绑定控制平面提示词目录。"""
        if self._explicit_catalog is None:
            self._catalog = catalog

    async def after_tool(
        self,
        call: ToolCallRequest,
        result: ToolResult,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> AfterToolOutcome:
        cat = self._catalog
        raw_text = result.text if result.text else (result.error_message or "")
        limit = max(800, int(mode.max_single_tool_result_chars or self._max_chars))
        trimmed = _truncate_text_boundary(raw_text, limit, catalog=cat)

        seen: set[str] = ctx.seen_tool_result_hashes
        deduplicated = False
        if result.ok and len(trimmed) >= self._dedup_min_chars:
            digest = hashlib.sha256(trimmed.encode("utf-8", errors="replace")).hexdigest()
            if digest in seen:
                first_line = next((ln.strip() for ln in trimmed.splitlines() if ln.strip()), "")[:80]
                trimmed = cat.tool_result_dedup_folded(call.name, len(trimmed), first_line)
                deduplicated = True
            else:
                seen.add(digest)

        return AfterToolOutcome(
            observation_text=trimmed,
            result_summary={"pack": spec.pack if spec else None, "deduplicated": deduplicated},
            max_observation_chars=limit,
        )


class ProgressiveDisclosureHook:
    """AfterToolHook（默认 order=30）及 frozen_prefix_guard 未解锁工具拦截 BeforeToolHook（order=15）。"""

    def __init__(
        self,
        *,
        order: int = 30,
        before_tool_order: int = 15,
        allowed_packs: Iterable[str] | None = None,
        registry: ToolRegistry | None = None,
        failure_policy: FailurePolicy = "fail_open",
        disclosure_mode: DisclosureMode = "dynamic_schema",
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        self.order = order
        self.before_tool_order = before_tool_order
        self.after_tool_order = order
        self.failure_policy: FailurePolicy = failure_policy
        self._allowed_packs = frozenset(allowed_packs) if allowed_packs is not None else None
        self._registry = registry
        self._disclosure_mode: DisclosureMode = disclosure_mode
        self._explicit_catalog: PromptCatalog | None = prompt_catalog
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG

    def bind_prompt_catalog(self, catalog: PromptCatalog) -> None:
        """在未显式指定 prompt_catalog 时自动绑定控制平面提示词目录。"""
        if self._explicit_catalog is None:
            self._catalog = catalog

    def _resolve_meta_tools(self, mode: ModeSpec, ctx: AgentContext) -> list[str]:
        if self._registry is None:
            return []
        return sorted(s.name for s in self._registry.list_tools(mode, ctx) if s.is_meta)

    async def before_tool(
        self,
        call: ToolCallRequest,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> BeforeToolVerdict:
        """在 frozen_prefix_guard 模式下硬拦截尚未解锁的工具调用，避免重排工具 Schema 前缀。"""
        if self._disclosure_mode != "frozen_prefix_guard" or spec is None or spec.is_meta:
            return ToolProceed()
        packs, extra_names = resolve_effective_packs(ctx)
        if packs is None and not extra_names:
            return ToolProceed()
        unlocked_packs = set(packs or ())
        unlocked_extras = set(extra_names)
        if spec.pack in unlocked_packs or spec.name in unlocked_extras:
            return ToolProceed()
        # 优先使用显式或已绑定目录；若仍为默认英文则回落至 ctx.working_memory 携带的目录
        wm_cat = getattr(ctx.working_memory, "prompt_catalog", None)
        cat = (
            wm_cat
            if (self._explicit_catalog is None and self._catalog is DEFAULT_PROMPT_CATALOG and wm_cat is not None)
            else self._catalog
        )
        return ToolShortCircuitErr(
            "TOOL_NOT_UNLOCKED",
            cat.tool_not_unlocked_hint(call.name, self._resolve_meta_tools(mode, ctx)),
        )

    async def after_tool(
        self,
        call: ToolCallRequest,
        result: ToolResult,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> AfterToolOutcome:
        obs = result.text if result.text else (result.error_message or "")
        if not result.ok:
            return AfterToolOutcome(observation_text=obs)

        delta: DisclosureDelta | None = None
        if spec is not None and spec.effect is not None:
            try:
                delta = spec.effect.apply(dict(call.arguments or {}), ctx)
            except Exception:
                logger.warning(
                    "[agent-core] Tool %s effect computation failed; ignored as empty delta",
                    call.name,
                    exc_info=True,
                )
                delta = None

        raw_summary_delta = result.summary.get("disclosure_delta") if isinstance(result.summary, Mapping) else None
        if isinstance(raw_summary_delta, Mapping):
            s_packs = tuple(str(p) for p in raw_summary_delta.get("add_packs") or () if p)
            s_tools = tuple(str(t) for t in raw_summary_delta.get("add_tools") or () if t)
            if delta is None:
                delta = DisclosureDelta(add_packs=s_packs, add_tools=s_tools)
            else:
                delta = DisclosureDelta(
                    add_packs=tuple(dict.fromkeys([*delta.add_packs, *s_packs])),
                    add_tools=tuple(dict.fromkeys([*delta.add_tools, *s_tools])),
                )

        if delta is None:
            return AfterToolOutcome(observation_text=obs)

        # P2-1：active_packs 为 None 但 route_initial_packs 非空时，将其作为预设包基线再执行扩容合并
        raw_packs = ctx.active_packs if ctx.active_packs is not None else ctx.route_initial_packs
        has_preset_packs = raw_packs is not None
        cur_packs: list[str] = list(raw_packs or ()) if has_preset_packs else []
        pack_set = set(cur_packs)
        added_packs: list[str] = []
        if has_preset_packs:
            for p in delta.add_packs:
                if not p:
                    continue
                if self._allowed_packs is not None and p not in self._allowed_packs:
                    continue
                if p not in pack_set:
                    pack_set.add(p)
                    cur_packs.append(p)
                    added_packs.append(p)

        cur_extra: list[str] = list(ctx.extra_tool_names or ())
        extra_set = set(cur_extra)
        added_tools: list[str] = []
        for t_name in delta.add_tools:
            if not t_name or t_name in extra_set:
                continue
            if self._allowed_packs is not None and self._registry is not None:
                tool_spec = self._registry.get(t_name)
                if tool_spec is None or tool_spec.pack not in self._allowed_packs:
                    continue
            extra_set.add(t_name)
            cur_extra.append(t_name)
            added_tools.append(t_name)

        if not added_packs and not added_tools:
            return AfterToolOutcome(observation_text=obs)

        if has_preset_packs:
            ctx.active_packs = cur_packs
        if added_tools:
            ctx.extra_tool_names = cur_extra
        should_refresh = self._disclosure_mode != "frozen_prefix_guard"
        return AfterToolOutcome(
            observation_text=obs,
            result_summary={
                "refreshTools": should_refresh,
                "addedPacks": added_packs,
                "addedTools": added_tools,
            },
            refresh_tools=should_refresh,
        )


@dataclass
class _ExpandPacksEffect:
    """将 `expand_tool_access` 申请的合法 pack 名转为 `DisclosureDelta.add_packs`。"""

    allowed_packs: frozenset[str]

    def apply(self, arguments: Mapping[str, Any], ctx: AgentContext) -> DisclosureDelta:
        raw = arguments.get("packs")
        if isinstance(raw, str):
            req_packs = [raw.strip()]
        elif isinstance(raw, Sequence):
            req_packs = [str(p).strip() for p in raw if str(p).strip()]
        else:
            req_packs = []
        valid = tuple(p for p in req_packs if p in self.allowed_packs)
        return DisclosureDelta(add_packs=valid)


def _resolve_effective_mode(
    ctx: AgentContext,
    mode_resolver: Callable[[str], ModeSpec] | None,
) -> ModeSpec | None:
    """解析当前上下文的真实 ModeSpec（优先 mode_resolver，其次内核注入，缺失则返回 None 拒绝兜底放行）。"""
    if mode_resolver is not None:
        try:
            resolved = mode_resolver(ctx.mode)
            if isinstance(resolved, ModeSpec):
                return resolved
        except Exception:
            return None
    active = ctx.active_mode
    if isinstance(active, ModeSpec) and active.name == ctx.mode:
        return active
    return None


def create_search_tools_spec(
    registry: ToolRegistry,
    *,
    graph_provider: Callable[[], ToolGraph] | None = None,
    mode_resolver: Callable[[str], ModeSpec] | None = None,
    allowed_packs: Sequence[str] | None = None,
    name: str = "search_tools",
    pack: str = "core",
    auto_unlock: bool = True,
    max_results: int = 8,
    modes: Iterable[str] = (),
    prompt_catalog: PromptCatalog | None = None,
) -> ToolSpec:
    """构建开箱即用的 `search_tools` 元工具（按关键词与 ToolGraph 检索并修复 producers 推导）。"""
    cat = prompt_catalog or DEFAULT_PROMPT_CATALOG
    eff_limit = max(1, int(max_results))
    eff_allowed = list(allowed_packs) if allowed_packs is not None else None

    @local_tool(
        name=name,
        description=cat.search_tools_description,
        parameters_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": cat.search_tools_query_desc},
                "limit": {"type": "integer", "description": cat.search_tools_limit_desc(eff_limit)},
            },
            "required": ["query"],
        },
        modes=modes,
        risk_level=ToolRiskLevel.READ,
        pack=pack,
        stage=cat.search_tools_stage,
        title=cat.search_tools_title,
        display_title=cat.search_tools_title,
        hidden_in_ui=True,
        is_meta=True,
        effect=None,
    )
    async def _search_tools(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
        query = str(args.get("query") or "").strip()
        req_limit = int(args.get("limit") or eff_limit)
        cap = max(1, min(req_limit, 20))
        mode_spec = _resolve_effective_mode(ctx, mode_resolver)
        if mode_spec is None:
            return ToolResult(
                ok=False,
                error_code="MODE_NOT_RESOLVED",
                error_message=cat.mode_not_resolved_message(ctx.mode),
            )
        all_specs = registry.list_tools(mode_spec, ctx, packs=eff_allowed)
        graph = graph_provider() if graph_provider is not None else build_tool_graph(all_specs)
        ranked = rank_tools(query, all_specs, graph, limit=cap)
        names = [s.name for s in ranked]
        payload = [
            {
                "name": s.name,
                "pack": s.pack,
                "title": s.effective_display_title,
                "description": s.description[:160],
                "producers": {
                    ent: list(prods)
                    for ent in extract_consumed_entities(s)
                    if (prods := graph.producers_of(ent))
                },
            }
            for s in ranked
        ]
        summary_text = json.dumps({"matched": payload, "autoUnlocked": auto_unlock}, ensure_ascii=False)
        summary_payload: dict[str, Any] = {"matched_count": len(names)}
        if auto_unlock and names:
            summary_payload["disclosure_delta"] = {"add_tools": names}
        return ToolResult(ok=True, data=payload, text=summary_text, summary=summary_payload)

    return _search_tools


def create_expand_tools_spec(
    registry: ToolRegistry,
    *,
    pack_descriptions: Mapping[str, str],
    allowed_packs: Sequence[str] | None = None,
    mode_resolver: Callable[[str], ModeSpec] | None = None,
    name: str = "expand_tool_access",
    pack: str = "core",
    modes: Iterable[str] = (),
    prompt_catalog: PromptCatalog | None = None,
) -> ToolSpec:
    """构建开箱即用的 `expand_tool_access` 元工具（按 Pack 名称批量解锁下一步可用工具组）。"""
    cat = prompt_catalog or DEFAULT_PROMPT_CATALOG
    valid_packs = frozenset(allowed_packs if allowed_packs is not None else pack_descriptions.keys())
    packs_help = "\n".join(f"- {k}: {v}" for k, v in pack_descriptions.items() if k in valid_packs)
    effect = _ExpandPacksEffect(allowed_packs=valid_packs)

    @local_tool(
        name=name,
        description=cat.expand_tools_description(packs_help),
        parameters_schema={
            "type": "object",
            "properties": {
                "packs": {
                    "type": "array",
                    "items": {"type": "string", "enum": sorted(valid_packs)} if valid_packs else {"type": "string"},
                    "description": cat.expand_tools_packs_desc,
                }
            },
            "required": ["packs"],
        },
        modes=modes,
        risk_level=ToolRiskLevel.READ,
        pack=pack,
        stage=cat.expand_tools_stage,
        title=cat.expand_tools_title,
        display_title=cat.expand_tools_title,
        hidden_in_ui=True,
        is_meta=True,
        effect=effect,
    )
    async def _expand_tool_access(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
        raw = args.get("packs") or []
        req_list = [raw.strip()] if isinstance(raw, str) else [str(x).strip() for x in raw if str(x).strip()]
        accepted = [p for p in req_list if p in valid_packs]
        rejected = [p for p in req_list if p not in valid_packs]
        mode_spec = _resolve_effective_mode(ctx, mode_resolver)
        if mode_spec is None:
            return ToolResult(
                ok=False,
                error_code="MODE_NOT_RESOLVED",
                error_message=cat.mode_not_resolved_message(ctx.mode),
            )
        unlocked_names = [
            s.name for s in registry.list_tools(mode_spec, ctx, packs=accepted) if not s.is_meta
        ]
        if not accepted and req_list:
            return ToolResult(
                ok=False,
                error_code="INVALID_TOOL_PACK",
                error_message=cat.invalid_tool_pack_message(rejected, sorted(valid_packs)),
            )
        text = json.dumps(
            {"acceptedPacks": accepted, "rejectedPacks": rejected, "unlockedTools": unlocked_names},
            ensure_ascii=False,
        )
        return ToolResult(ok=True, data={"acceptedPacks": accepted, "unlockedTools": unlocked_names}, text=text)

    return _expand_tool_access
