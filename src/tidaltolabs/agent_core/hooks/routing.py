"""内置路由与时间注入 Hook：声明式 N-Pack System 1 路由与 KV 友好型后缀时间日历。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

from tidaltolabs.agent_llm import DecisionQuestion

from tidaltolabs.agent_core.context import AgentContext, HitlResolution, TurnInput
from tidaltolabs.agent_core.hooks.contracts import FailurePolicy, RouteContinue, RouteVerdict
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog
from tidaltolabs.agent_core.prompts_zh import DefaultZhPromptCatalog

PackRouterHitlResolver = Callable[[HitlResolution, AgentContext], Sequence[str] | None]
PackRouterStateBuilder = Callable[[TurnInput, ModeSpec, AgentContext], Mapping[str, Any]]
PackRouterCallback = Callable[[AgentContext, list[str], dict[str, float], bool], None]


@dataclass(frozen=True, kw_only=True)
class PackRouterConfig:
    """DeclarativePackRouterHook 声明式配置参数。"""

    core_packs: Sequence[str] = ("core",)
    all_packs: Sequence[str] | None = None
    threshold: float = 0.25
    slot: str = "decision.router"
    order: int = 20
    hitl_pack_resolver: PackRouterHitlResolver | None = None
    state_builder: PackRouterStateBuilder | None = None
    on_routed: PackRouterCallback | None = None
    failure_policy: FailurePolicy = "fail_open"


class DeclarativePackRouterHook:
    """声明式 System 1 N-Pack 语义路由 Hook（Fail-Open，HITL 续跑自动跳过）。"""

    def __init__(
        self,
        pack_questions: Mapping[str, DecisionQuestion],
        *,
        config: PackRouterConfig | None = None,
    ) -> None:
        cfg = config or PackRouterConfig()
        self.order = cfg.order
        self.failure_policy: FailurePolicy = cfg.failure_policy
        self._pack_questions = dict(pack_questions)
        self._core_packs = tuple(cfg.core_packs)
        if cfg.all_packs is not None:
            self._all_packs = self._dedup_packs(cfg.all_packs)
        else:
            self._all_packs = self._dedup_packs([*self._core_packs, *self._pack_questions.keys()])
        self._allowed_set = set(self._all_packs)
        self._threshold = float(cfg.threshold)
        self._slot = cfg.slot
        self._hitl_pack_resolver = cfg.hitl_pack_resolver
        self._state_builder = cfg.state_builder
        self._on_routed = cfg.on_routed

    @staticmethod
    def _dedup_packs(packs: Sequence[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for p in packs:
            if p and p not in seen:
                seen.add(p)
                out.append(p)
        return out

    def _ordered_unique_packs(self, packs: Sequence[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for p in [*self._core_packs, *packs]:
            if p in self._allowed_set and p not in seen:
                seen.add(p)
                out.append(p)
        return out

    async def route(self, turn: TurnInput, mode: ModeSpec, ctx: AgentContext) -> RouteVerdict:
        """基于声明式问题字典执行 System 1 打分排序；异常或未就绪时 100% Fail-Open 开放全量 Pack。"""
        preset = ctx.active_packs
        if preset:
            active_packs = self._ordered_unique_packs(list(preset))
            ctx.active_packs = active_packs
            return RouteContinue(candidate_hints={"initial_packs": active_packs})

        if turn.hitl_resolution is not None:
            resolved = self._hitl_pack_resolver(turn.hitl_resolution, ctx) if self._hitl_pack_resolver else None
            active_packs = self._ordered_unique_packs(list(resolved) if resolved else self._all_packs)
            ctx.active_packs = active_packs
            return RouteContinue(candidate_hints={"initial_packs": active_packs})

        latest_text = str(ctx.latest_user_text or turn.message or "").strip()
        if not latest_text or not self._pack_questions:
            active_packs = list(self._all_packs)
            ctx.active_packs = active_packs
            return RouteContinue(candidate_hints={"initial_packs": active_packs})

        state: Mapping[str, Any] = (
            self._state_builder(turn, mode, ctx)
            if self._state_builder is not None
            else {"user_query": latest_text, "mode": mode.name}
        )
        scores: dict[str, float] = {}
        fallback_used = False
        try:
            dec = ctx.llm.decision(self._slot)
            if not dec.is_ready:
                fallback_used = True
                active_packs = list(self._all_packs)
            else:
                res = await dec.decide(state, self._pack_questions)
                if not res.ok:
                    fallback_used = True
                    active_packs = list(self._all_packs)
                else:
                    scored: list[tuple[float, str]] = []
                    for pack_name in self._pack_questions:
                        ans = res.get(pack_name)
                        val = float(ans.noul) if (ans is not None and ans.noul is not None) else 0.0
                        scores[pack_name] = round(val, 4)
                        if val >= self._threshold:
                            scored.append((val, pack_name))
                    scored.sort(key=lambda item: item[0], reverse=True)
                    active_packs = self._ordered_unique_packs([name for _, name in scored])
        except Exception:
            fallback_used = True
            active_packs = list(self._all_packs)

        ctx.active_packs = active_packs
        ctx.pack_router_scores = scores
        ctx.pack_router_fallback = fallback_used
        if self._on_routed is not None:
            self._on_routed(ctx, active_packs, scores, fallback_used)
        return RouteContinue(candidate_hints={"initial_packs": active_packs})


class TimeContextSuffixHook:
    """KV 友好型后缀时间日历钩子：向当轮 user 尾部注入当前周精确日期-星期映射（默认英文中性）。"""

    def __init__(
        self,
        *,
        order: int = 90,
        timezone_name: str = "UTC",
        locale: Literal["en", "zh"] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        failure_policy: FailurePolicy = "fail_open",
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        self.order = order
        self.failure_policy: FailurePolicy = failure_policy
        self._timezone_name = timezone_name
        self._explicit_locale: Literal["en", "zh"] | None = locale
        self._explicit_catalog: PromptCatalog | None = prompt_catalog
        self._now_fn = now_fn
        if prompt_catalog is not None:
            self._catalog: PromptCatalog = prompt_catalog
        elif locale == "zh":
            self._catalog = DefaultZhPromptCatalog()
        else:
            self._catalog = DEFAULT_PROMPT_CATALOG

    def bind_prompt_catalog(self, catalog: PromptCatalog) -> None:
        """在未显式指定语种或提示词目录时，自动绑定控制平面的 PromptCatalog。"""
        if self._explicit_catalog is None and self._explicit_locale is None:
            self._catalog = catalog

    def build_block(self) -> str:
        """构造精确到天的日期与本周日历对照文本。"""
        if self._now_fn is not None:
            now = self._now_fn()
        else:
            now = datetime.now(ZoneInfo(self._timezone_name))

        today = now.date()
        yesterday = today - timedelta(days=1)
        tomorrow = today + timedelta(days=1)
        monday = today - timedelta(days=today.weekday())
        weekdays = self._catalog.weekdays
        week_items = [(weekdays[i], (monday + timedelta(days=i)).isoformat()) for i in range(7)]
        return self._catalog.time_context_block(
            timezone_name=self._timezone_name,
            today=today.isoformat(),
            today_weekday=weekdays[today.weekday()],
            yesterday=yesterday.isoformat(),
            yesterday_weekday=weekdays[yesterday.weekday()],
            tomorrow=tomorrow.isoformat(),
            tomorrow_weekday=weekdays[tomorrow.weekday()],
            week_items=week_items,
        )

    async def route(self, turn: TurnInput, mode: ModeSpec, ctx: AgentContext) -> RouteVerdict:
        return RouteContinue(user_directives=[self.build_block()])


__all__ = [
    "DeclarativePackRouterHook",
    "PackRouterCallback",
    "PackRouterConfig",
    "PackRouterHitlResolver",
    "PackRouterStateBuilder",
    "TimeContextSuffixHook",
]
