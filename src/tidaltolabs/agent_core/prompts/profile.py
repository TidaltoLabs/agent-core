"""语种与全链路默认配置档案：LocaleProfile、AgentKitProfile 与自动绑定协议。"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, runtime_checkable

from tidaltolabs.agent_core.prompts._en import DEFAULT_PROMPT_CATALOG, PromptCatalog
from tidaltolabs.agent_core.prompts._zh import DefaultZhPromptCatalog

_BindableT = TypeVar("_BindableT")

if TYPE_CHECKING:
    from tidaltolabs.agent_core.compaction import CompactionConfig, ContextGovernance
    from tidaltolabs.agent_core.hooks.contracts import FailurePolicy
    from tidaltolabs.agent_core.hooks.routing import TimeContextSuffixHook
    from tidaltolabs.agent_core.memory import LoopWorkingMemory
    from tidaltolabs.agent_core.output_guard import (
        OutputRetryPolicy,
        OutputSurfaceGuard,
        StructuredFallbackBuilder,
    )
    from tidaltolabs.agent_core.sanitizer import TextSanitizer
    from tidaltolabs.agent_core.state import LoopConfig
    from tidaltolabs.agent_core.subagent import SubagentRunnerConfig


@runtime_checkable
class SupportsPromptCatalogBinding(Protocol):
    """支持在挂载至 `AgentRuntimeApp` 时自动绑定提示词目录的 Hook 或守卫协议。"""

    def bind_prompt_catalog(self, catalog: PromptCatalog) -> None: ...


def clone_and_bind_prompt_catalog(obj: _BindableT, catalog: PromptCatalog) -> _BindableT:
    """浅拷贝后绑定提示词目录，避免原地修改跨 App 共享实例造成跨租户语种污染。

    若对象已显式锁定 `_explicit_catalog`（非 None）或未实现 `bind_prompt_catalog`，直接原样返回；
    若自定义对象不支持浅拷贝（抛 TypeError），退回原对象调用以保持向后兼容。
    """
    if not isinstance(obj, SupportsPromptCatalogBinding):
        return obj
    if getattr(obj, "_explicit_catalog", None) is not None:
        return obj
    try:
        cloned = copy.copy(obj)
    except Exception:
        obj.bind_prompt_catalog(catalog)
        return obj
    cloned.bind_prompt_catalog(catalog)
    return cloned


@dataclass(frozen=True, kw_only=True)
class LocaleProfile:
    """单点语种与时区档案，统一驱动提示词目录、日期日历与默认文案。"""

    locale: str = "en"
    timezone_name: str = "UTC"
    prompt_catalog: PromptCatalog = DEFAULT_PROMPT_CATALOG

    @classmethod
    def en(
        cls,
        *,
        timezone_name: str = "UTC",
        prompt_catalog: PromptCatalog | None = None,
    ) -> LocaleProfile:
        """构建英文中性默认语种档案。"""
        return cls(
            locale="en",
            timezone_name=timezone_name,
            prompt_catalog=prompt_catalog or DEFAULT_PROMPT_CATALOG,
        )

    @classmethod
    def zh(
        cls,
        *,
        timezone_name: str = "Asia/Shanghai",
        prompt_catalog: PromptCatalog | None = None,
    ) -> LocaleProfile:
        """构建开箱即用的简体中文语种档案。"""
        return cls(
            locale="zh",
            timezone_name=timezone_name,
            prompt_catalog=prompt_catalog or DefaultZhPromptCatalog(),
        )


def _default_compaction_config() -> CompactionConfig:
    from tidaltolabs.agent_core.compaction import CompactionConfig

    return CompactionConfig()


@dataclass(frozen=True, kw_only=True)
class AgentKitProfile:
    """统一控制平面装配档案：单点配置语种、压缩策略、循环参数并派生全链组件。"""

    locale_profile: LocaleProfile = field(default_factory=LocaleProfile.en)
    compaction_config: CompactionConfig = field(default_factory=_default_compaction_config)
    loop_config: LoopConfig | None = None

    @property
    def prompt_catalog(self) -> PromptCatalog:
        """只读返回当前档案绑定的提示词目录。"""
        return self.locale_profile.prompt_catalog

    @property
    def locale(self) -> str:
        """只读返回语种标识。"""
        return self.locale_profile.locale

    @property
    def timezone_name(self) -> str:
        """只读返回默认时区名称。"""
        return self.locale_profile.timezone_name

    def sanitizer(self, **kwargs: Any) -> TextSanitizer:
        """派生已绑定当前语种目录的 TextSanitizer。"""
        from tidaltolabs.agent_core.sanitizer import TextSanitizer

        kwargs.setdefault("prompt_catalog", self.prompt_catalog)
        return TextSanitizer(**kwargs)

    def time_context_hook(
        self,
        *,
        order: int = 90,
        now_fn: Callable[[], datetime] | None = None,
        failure_policy: FailurePolicy = "fail_open",
    ) -> TimeContextSuffixHook:
        """派生已绑定当前时区与语种目录的 TimeContextSuffixHook。"""
        from tidaltolabs.agent_core.hooks.routing import TimeContextSuffixHook

        return TimeContextSuffixHook(
            order=order,
            timezone_name=self.timezone_name,
            now_fn=now_fn,
            failure_policy=failure_policy,
            prompt_catalog=self.prompt_catalog,
        )

    def output_retry_policy(
        self,
        *,
        enabled: bool = True,
        max_retries: int = 2,
        draft_markers: tuple[str, ...] | None = None,
        tool_tag_markers: tuple[str, ...] | None = None,
    ) -> OutputRetryPolicy:
        """派生已绑定当前语种目录的 OutputRetryPolicy。"""
        from tidaltolabs.agent_core.output_guard import OutputRetryPolicy

        return OutputRetryPolicy(
            enabled=enabled,
            max_retries=max_retries,
            draft_markers=draft_markers,
            tool_tag_markers=tool_tag_markers,
            prompt_catalog=self.prompt_catalog,
        )

    def output_surface_guard(self, **kwargs: Any) -> OutputSurfaceGuard:
        """派生已绑定当前语种目录的 OutputSurfaceGuard。"""
        from tidaltolabs.agent_core.output_guard import OutputSurfaceGuard

        kwargs.setdefault("prompt_catalog", self.prompt_catalog)
        return OutputSurfaceGuard(**kwargs)

    def fallback_builder(self, **kwargs: Any) -> StructuredFallbackBuilder:
        """派生已绑定当前语种目录的 StructuredFallbackBuilder。"""
        from tidaltolabs.agent_core.output_guard import StructuredFallbackBuilder

        kwargs.setdefault("prompt_catalog", self.prompt_catalog)
        if kwargs.get("surface_guard") is None:
            kwargs["surface_guard"] = self.output_surface_guard(prompt_catalog=kwargs["prompt_catalog"])
        return StructuredFallbackBuilder(**kwargs)

    def context_governance(self, *, sanitizer: TextSanitizer | None = None) -> ContextGovernance:
        """派生已绑定当前压缩配置与语种目录的 ContextGovernance。"""
        from tidaltolabs.agent_core.compaction import ContextGovernance

        return ContextGovernance(
            self.compaction_config,
            sanitizer=sanitizer,
            prompt_catalog=self.prompt_catalog,
        )

    def working_memory(self, **kwargs: Any) -> LoopWorkingMemory:
        """派生已绑定当前语种目录的 LoopWorkingMemory。"""
        from tidaltolabs.agent_core.memory import LoopWorkingMemory

        kwargs.setdefault("prompt_catalog", self.prompt_catalog)
        return LoopWorkingMemory(**kwargs)

    def subagent_runner_config(self, **kwargs: Any) -> SubagentRunnerConfig:
        """派生已绑定当前语种目录的 SubagentRunnerConfig。"""
        from tidaltolabs.agent_core.subagent import SubagentRunnerConfig

        kwargs.setdefault("prompt_catalog", self.prompt_catalog)
        return SubagentRunnerConfig(**kwargs)

    def micro_compact_messages(self, messages: Any, **kwargs: Any) -> Any:
        """按当前语种目录执行 Layer 1b 微压缩（显式传入 prompt_catalog 时优先使用显式参数）。"""
        from tidaltolabs.agent_core.compaction import micro_compact_messages as _micro_compact_messages

        kwargs.setdefault("prompt_catalog", self.prompt_catalog)
        return _micro_compact_messages(messages, **kwargs)

    def resolved_loop_config(self) -> LoopConfig:
        """生成已将当前语种目录传播至子策略的 LoopConfig 副本。"""
        from tidaltolabs.agent_core.state import LoopConfig

        base = self.loop_config or LoopConfig()
        eff_retry = (
            replace(base.output_retry_policy, prompt_catalog=self.prompt_catalog)
            if base.output_retry_policy.prompt_catalog is None
            else base.output_retry_policy
        )
        eff_guard = base.surface_guard
        if eff_guard is not None:
            eff_guard = clone_and_bind_prompt_catalog(eff_guard, self.prompt_catalog)
        eff_fb = base.fallback_builder
        if eff_fb is not None:
            eff_fb = clone_and_bind_prompt_catalog(eff_fb, self.prompt_catalog)
        return replace(
            base,
            prompt_catalog=self.prompt_catalog,
            output_retry_policy=eff_retry,
            surface_guard=eff_guard,
            fallback_builder=eff_fb,
        )


__all__ = [
    "AgentKitProfile",
    "LocaleProfile",
    "SupportsPromptCatalogBinding",
    "clone_and_bind_prompt_catalog",
]
