"""渐进式工具披露闭环：单步结果预算裁剪去重 Hook、披露增量 Hook 与 meta 元工具工厂。"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest, ToolResult
from tidaltolabs.agent_core.hooks import AfterToolOutcome
from tidaltolabs.agent_core.policy import ModeSpec, ToolRiskLevel
from tidaltolabs.agent_core.tool_graph import ToolGraph, build_tool_graph, rank_tools
from tidaltolabs.agent_core.tools import DisclosureDelta, ToolRegistry, ToolSpec, local_tool

logger = logging.getLogger(__name__)


def _truncate_text_boundary(text: str, max_chars: int) -> str:
    limit = max(800, int(max_chars))
    if len(text) <= limit:
        return text
    head_len = limit - 120
    omitted = len(text) - head_len
    return f"{text[:head_len]}\n\n... [单条工具结果超出 {limit} 字符已裁剪，省略 {omitted} 字符，请缩小查询范围]"


class ToolResultBudgetHook:
    """AfterToolHook：同轮大文本内容 SHA-256 去重折叠与单条工具返回字符上限裁剪。"""

    def __init__(
        self,
        *,
        order: int = 10,
        max_chars: int = 32_000,
        dedup_min_chars: int = 512,
        failure_policy: Literal["fail_open", "fail_closed"] = "fail_open",
    ) -> None:
        self.order = order
        self.failure_policy = failure_policy
        self._max_chars = max(800, int(max_chars))
        self._dedup_min_chars = max(128, int(dedup_min_chars))

    async def after_tool(
        self,
        call: ToolCallRequest,
        result: ToolResult,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> AfterToolOutcome:
        raw_text = result.text if result.text else (result.error_message or "")
        limit = int(ctx.metadata.get("max_single_tool_result_chars") or self._max_chars)
        trimmed = _truncate_text_boundary(raw_text, limit)

        seen: set[str] = ctx.metadata.setdefault("_seen_tool_result_hashes", set())
        deduplicated = False
        if result.ok and len(trimmed) >= self._dedup_min_chars:
            digest = hashlib.sha256(trimmed.encode("utf-8", errors="replace")).hexdigest()
            if digest in seen:
                first_line = next((ln.strip() for ln in trimmed.splitlines() if ln.strip()), "")[:80]
                trimmed = (
                    f"[本轮去重折叠 · 工具 `{call.name}` 返回了与前序步骤完全一致的 {len(trimmed)} 字符内容"
                    f"（摘要：{first_line}），请直接复用前文已有数据]"
                )
                deduplicated = True
            else:
                seen.add(digest)

        return AfterToolOutcome(
            observation_text=trimmed,
            result_summary={"pack": spec.pack if spec else None, "deduplicated": deduplicated},
            max_observation_chars=limit,
        )


class ProgressiveDisclosureHook:
    """AfterToolHook：消费 `ToolSpec.effect` 或 `result.summary.disclosure_delta`，扩容并刷新工具集。"""

    def __init__(
        self,
        *,
        order: int = 30,
        allowed_packs: Iterable[str] | None = None,
        registry: ToolRegistry | None = None,
        failure_policy: Literal["fail_open", "fail_closed"] = "fail_open",
    ) -> None:
        self.order = order
        self.failure_policy = failure_policy
        self._allowed_packs = frozenset(allowed_packs) if allowed_packs is not None else None
        self._registry = registry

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
                logger.warning("[agent-core] 工具 %s effect 计算失败，已按空增量忽略", call.name, exc_info=True)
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

        raw_packs = ctx.metadata.get("active_packs")
        has_preset_packs = raw_packs is not None
        cur_packs: list[str] = list(raw_packs or ()) if has_preset_packs else []
        pack_set = set(cur_packs)
        added_packs: list[str] = []
        for p in delta.add_packs:
            if not p:
                continue
            if self._allowed_packs is not None and p not in self._allowed_packs:
                continue
            if p not in pack_set:
                pack_set.add(p)
                cur_packs.append(p)
                added_packs.append(p)

        cur_extra: list[str] = list(ctx.metadata.get("extra_tool_names") or ())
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
            ctx.metadata["active_packs"] = cur_packs
        ctx.metadata["extra_tool_names"] = cur_extra
        return AfterToolOutcome(
            observation_text=obs,
            result_summary={
                "refresh_tools": True,
                "added_packs": added_packs,
                "added_tools": added_tools,
            },
            refresh_tools=True,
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
    active = ctx.extras.get("_active_mode_spec")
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
) -> ToolSpec:
    """构建开箱即用的 `search_tools` 元工具（按关键词+ToolGraph 检索并将解锁增量安全写入本次 ToolResult）。"""
    eff_limit = max(1, int(max_results))
    eff_allowed = list(allowed_packs) if allowed_packs is not None else None

    @local_tool(
        name=name,
        description="按关键词或业务目标检索当前未加载的可用工具（支持自动按需暴露匹配工具以供下一步直接调用）。",
        parameters_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "需要寻找的工具能力关键词或动作描述"},
                "limit": {"type": "integer", "description": f"最多返回候选数量，默认 {eff_limit}"},
            },
            "required": ["query"],
        },
        modes=modes,
        risk_level=ToolRiskLevel.READ,
        pack=pack,
        stage="工具发现",
        title="检索可用工具",
        display_title="检索可用工具",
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
                error_message=f"未能解析当前运行模式 {ctx.mode!r}，出于最小权限原则拒绝检索未授权工具",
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
                    k: list(v)
                    for k, v in (
                        (ent, graph.producers_of(ent))
                        for ent in (s.produces_entities or ())
                    )
                    if v
                },
            }
            for s in ranked
        ]
        summary_text = json.dumps({"matched": payload, "autoUnlocked": auto_unlock}, ensure_ascii=False)
        summary_payload: dict[str, Any] = {"matched_count": len(names)}
        if auto_unlock and names:
            # 写入单次 ToolResult.summary，由 ProgressiveDisclosureHook 按步消费，避免并发共享 ctx.extras 覆写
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
) -> ToolSpec:
    """构建开箱即用的 `expand_tool_access` 元工具（按 Pack 名称批量解锁下一步可用工具组）。"""
    valid_packs = frozenset(allowed_packs if allowed_packs is not None else pack_descriptions.keys())
    packs_help = "\n".join(f"- {k}: {v}" for k, v in pack_descriptions.items() if k in valid_packs)
    effect = _ExpandPacksEffect(allowed_packs=valid_packs)

    @local_tool(
        name=name,
        description=(
            "按功能包（pack）名称扩展当前可用的工具集合，用于开启后续步骤需要的工具。\n"
            f"可选功能包：\n{packs_help}"
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "packs": {
                    "type": "array",
                    "items": {"type": "string", "enum": sorted(valid_packs)} if valid_packs else {"type": "string"},
                    "description": "要解锁的功能包名称列表",
                }
            },
            "required": ["packs"],
        },
        modes=modes,
        risk_level=ToolRiskLevel.READ,
        pack=pack,
        stage="工具扩容",
        title="扩展工具访问范围",
        display_title="扩展工具访问范围",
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
                error_message=f"未能解析当前运行模式 {ctx.mode!r}，出于最小权限原则拒绝扩展工具包",
            )
        unlocked_names = [
            s.name for s in registry.list_tools(mode_spec, ctx, packs=accepted) if not s.is_meta
        ]
        if not accepted and req_list:
            return ToolResult(
                ok=False,
                error_code="INVALID_TOOL_PACK",
                error_message=f"未知功能包 {rejected}，可用功能包：{sorted(valid_packs)}",
            )
        text = json.dumps(
            {"acceptedPacks": accepted, "rejectedPacks": rejected, "unlockedTools": unlocked_names},
            ensure_ascii=False,
        )
        return ToolResult(ok=True, data={"acceptedPacks": accepted, "unlockedTools": unlocked_names}, text=text)

    return _expand_tool_access
