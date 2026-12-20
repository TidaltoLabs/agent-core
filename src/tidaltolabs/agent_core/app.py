"""Capability 插件装配接口、异步执行点契约与 AgentRuntimeApp 控制平面门面。"""

from __future__ import annotations

import asyncio
import copy
import inspect
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, TypeVar, cast

from tidaltolabs.agent_protocol import SseEventFrame

from tidaltolabs.agent_core.compaction import CompactionConfig, ContextGovernance
from tidaltolabs.agent_core.context import AgentContext, ToolResult, TurnInput, strip_reserved_metadata
from tidaltolabs.agent_core.disclosure import (
    ProgressiveDisclosureHook,
    ToolResultBudgetHook,
    create_expand_tools_spec,
    create_search_tools_spec,
)
from tidaltolabs.agent_core.errors import CoreError
from tidaltolabs.agent_core.hooks import DecisionPipeline, TimeContextSuffixHook
from tidaltolabs.agent_core.kernel import ReconcileLoopKernel
from tidaltolabs.agent_core.memory import LoopWorkingMemory
from tidaltolabs.agent_core.policy import ModeSpec, ToolRiskLevel
from tidaltolabs.agent_core.prompts import (
    DEFAULT_PROMPT_CATALOG,
    AgentKitProfile,
    LocaleProfile,
    PromptCatalog,
    SupportsPromptCatalogBinding,
    clone_and_bind_prompt_catalog,
)
from tidaltolabs.agent_core.state import (
    BeforeStepCallback,
    DisclosureMode,
    LoopConfig,
    OnStepPersistedCallback,
    StateReconciler,
    TransitionListener,
    TurnSpec,
)
from tidaltolabs.agent_core.subagent import SubagentRunner, SubagentRunnerConfig, SubagentSpec
from tidaltolabs.agent_core.tool_graph import ToolGraph, build_tool_graph
from tidaltolabs.agent_core.tools import ToolAdapter, ToolRegistry, ToolSpec, local_tool

_HookT = TypeVar("_HookT")


@dataclass(frozen=True)
class ArtifactResult:
    """异步执行点生成的产出描述（支持内存 bytes 或磁盘临时文件零内存落盘二选一）。"""

    filename: str
    mime_type: str
    content: bytes | None = None
    summary_payload: dict[str, Any] = field(default_factory=dict)
    file_path: Path | None = None
    delete_source_after_save: bool = False

    def __post_init__(self) -> None:
        if self.file_path is not None and not isinstance(self.file_path, Path):
            object.__setattr__(self, "file_path", Path(self.file_path))
        has_content = self.content is not None  # b"" 为合法空字节产物，严禁 falsy 判空
        has_file = self.file_path is not None
        if not has_content and not has_file:
            raise ValueError("ArtifactResult requires either content or file_path")
        if has_content and has_file:
            raise ValueError("ArtifactResult content and file_path are mutually exclusive")
        if self.delete_source_after_save and not has_file:
            raise ValueError("delete_source_after_save=True is only allowed when file_path is provided")

    @property
    def is_file_backed(self) -> bool:
        """标识当前产出是否由磁盘临时文件零内存承载。"""
        return self.file_path is not None


class AsyncExecutionHandler(Protocol):
    """异步后台任务执行点协议（Report / Export / Digest 等插件实现）。"""

    @property
    def task_kind(self) -> str: ...

    async def run(
        self,
        task_uid: str,
        payload: dict[str, Any],
        ctx: AgentContext,
        progress: Callable[[str, int, str], Awaitable[None]],
    ) -> ArtifactResult: ...


class Capability(Protocol):
    """标准能力积木协议：一次 install 向控制平面注入工具、Hook、模式及执行器。"""

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    def install(self, app: AgentRuntimeApp) -> None: ...


class DispatchPayloadStore(Protocol):
    """异步任务敏感载荷服务端暂存接口（支持进程内 TTL 存储或分布式 Redis 存储，绝不经 SSE 外泄）。"""

    async def stash(
        self,
        task_uid: str,
        payload: dict[str, Any],
        *,
        ttl_seconds: int | None = None,
    ) -> None: ...

    async def pop(self, task_uid: str) -> dict[str, Any] | None: ...


class InMemoryDispatchPayloadStore:
    """进程内带 TTL 与容量上限的异步任务敏感载荷暂存器（asyncio.Lock 并发安全）。"""

    def __init__(self, *, max_entries: int = 512, default_ttl_seconds: int = 300) -> None:
        self._max_entries = max(1, int(max_entries))
        self._default_ttl_seconds = max(1, int(default_ttl_seconds))
        self._lock = asyncio.Lock()
        self._entries: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    def _purge_expired_locked(self, now: float) -> None:
        expired = [k for k, (exp, _) in self._entries.items() if exp <= now]
        for k in expired:
            self._entries.pop(k, None)

    async def stash(
        self,
        task_uid: str,
        payload: dict[str, Any],
        *,
        ttl_seconds: int | None = None,
    ) -> None:
        if not task_uid:
            return
        ttl = max(1, int(ttl_seconds if ttl_seconds is not None else self._default_ttl_seconds))
        expires_at = time.monotonic() + ttl
        async with self._lock:
            now = time.monotonic()
            self._purge_expired_locked(now)
            self._entries[task_uid] = (expires_at, dict(payload))
            self._entries.move_to_end(task_uid)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    async def pop(self, task_uid: str) -> dict[str, Any] | None:
        if not task_uid:
            return None
        async with self._lock:
            now = time.monotonic()
            self._purge_expired_locked(now)
            item = self._entries.pop(task_uid, None)
            if item is None:
                return None
            return item[1]


class AgentRuntimeApp:
    """控制平面统一装配入口，连接扩展点、决策点、提示词目录与水平触发内核。"""

    def __init__(
        self,
        *,
        llm: Any | None = None,
        compaction_config: CompactionConfig | None = None,
        loop_config: LoopConfig | None = None,
        dispatch_payload_store: DispatchPayloadStore | None = None,
        prompt_catalog: PromptCatalog | None = None,
        profile: AgentKitProfile | LocaleProfile | None = None,
    ) -> None:
        self._profile = profile
        profile_catalog = profile.prompt_catalog if profile is not None else None
        self._timezone_name: str | None = profile.timezone_name if profile is not None else None
        base_compaction_cfg = (
            compaction_config
            if compaction_config is not None
            else (profile.compaction_config if isinstance(profile, AgentKitProfile) else None)
        )
        base_loop_cfg = (
            loop_config
            if loop_config is not None
            else (profile.loop_config if isinstance(profile, AgentKitProfile) else None)
        )
        # 优先级：显式 prompt_catalog > profile.prompt_catalog > loop_config.prompt_catalog > DEFAULT_PROMPT_CATALOG
        self._catalog: PromptCatalog = (
            prompt_catalog
            or profile_catalog
            or (base_loop_cfg.prompt_catalog if base_loop_cfg is not None else None)
            or DEFAULT_PROMPT_CATALOG
        )
        if base_loop_cfg is not None:
            retry_pol = base_loop_cfg.output_retry_policy
            eff_retry = (
                replace(retry_pol, prompt_catalog=self._catalog)
                if retry_pol.prompt_catalog is None
                else retry_pol
            )
            eff_guard = base_loop_cfg.surface_guard
            if eff_guard is not None:
                eff_guard = clone_and_bind_prompt_catalog(eff_guard, self._catalog)
            eff_fb = base_loop_cfg.fallback_builder
            if eff_fb is not None:
                eff_fb = clone_and_bind_prompt_catalog(eff_fb, self._catalog)
            eff_loop_cfg = replace(
                base_loop_cfg,
                prompt_catalog=self._catalog,
                output_retry_policy=eff_retry,
                surface_guard=eff_guard,
                fallback_builder=eff_fb,
            )
        else:
            eff_loop_cfg = LoopConfig(
                prompt_catalog=self._catalog,
                output_retry_policy=AgentKitProfile(
                    locale_profile=LocaleProfile(
                        locale=self._catalog.locale,
                        timezone_name=self._timezone_name or "UTC",
                        prompt_catalog=self._catalog,
                    )
                ).output_retry_policy(),
            )
        self.llm: Any | None = llm
        self.registry = ToolRegistry(prompt_catalog=self._catalog)
        self.pipeline = DecisionPipeline(prompt_catalog=self._catalog)
        self.compaction = ContextGovernance(base_compaction_cfg, prompt_catalog=self._catalog)
        self.kernel = ReconcileLoopKernel(
            registry=self.registry,
            pipeline=self.pipeline,
            compaction=self.compaction,
            config=eff_loop_cfg,
            prompt_catalog=self._catalog,
        )
        self.subagent_runner = SubagentRunner(
            registry=self.registry,
            compaction=self.compaction,
            pipeline=self.pipeline,
            kernel=self.kernel,
            config=SubagentRunnerConfig(
                loop_config=eff_loop_cfg,
                prompt_catalog=self._catalog,
            ),
        )
        self._modes: dict[str, ModeSpec] = {}
        self._adapters: list[ToolAdapter] = []
        self._executors: dict[str, AsyncExecutionHandler] = {}
        self._capabilities: dict[str, Capability] = {}
        self._auto_refresh_tool_graph: bool = False
        self._defer_tool_graph_refresh: bool = False
        self.dispatch_payload_store: DispatchPayloadStore = (
            dispatch_payload_store or InMemoryDispatchPayloadStore()
        )

    @property
    def prompt_catalog(self) -> PromptCatalog:
        """只读返回当前控制平面提示词目录。"""
        return self._catalog

    def _refresh_tool_graph(self) -> ToolGraph:
        graph = build_tool_graph(self.registry.list_all_specs())
        self.kernel.set_tool_graph(graph)
        return graph

    def register_mode(self, mode: ModeSpec) -> None:
        """注册或更新模式规格（原子校验所有适用该模式的既有工具，失败则不写入）。"""
        for spec in self.registry.list_all_specs():
            if not spec.modes or mode.name in spec.modes:
                self.registry.validate_against_mode(spec, mode)
        self._modes[mode.name] = mode

    def get_mode(self, name: str) -> ModeSpec:
        if name not in self._modes:
            raise CoreError("MODE_NOT_FOUND", f"Unregistered mode: {name!r}", status_code=404)
        return self._modes[name]

    def list_modes(self) -> dict[str, ModeSpec]:
        """返回已注册模式规格的只读浅拷贝快照。"""
        return dict(self._modes)

    def list_capabilities(self) -> dict[str, Capability]:
        """返回已装配能力插件的只读浅拷贝快照。"""
        return dict(self._capabilities)

    def register_tool(self, spec: ToolSpec) -> None:
        """注册单个工具并校验关联模式的风险策略；若启用图谱自动刷新则重建图谱。"""
        if spec.modes:
            for mname in spec.modes:
                if mname in self._modes:
                    self.registry.validate_against_mode(spec, self._modes[mname])
        else:
            for m in self._modes.values():
                self.registry.validate_against_mode(spec, m)
        self.registry.register(spec)
        if self._auto_refresh_tool_graph and not self._defer_tool_graph_refresh:
            self._refresh_tool_graph()

    def mount_adapter(self, adapter: ToolAdapter) -> None:
        """挂载外部/本地工具适配器（需调用 sync_adapters() 拉取工具清单）。"""
        self._adapters.append(adapter)

    async def sync_adapters(self, ctx: AgentContext | None = None) -> int:
        """从全部已挂载适配器发现工具并注册到 ToolRegistry，批量完成后按需单次刷新图谱。"""
        count = 0
        prev_defer = self._defer_tool_graph_refresh
        self._defer_tool_graph_refresh = True
        try:
            for adapter in self._adapters:
                discovered = await adapter.discover_tools(ctx)
                for spec in discovered:
                    self.register_tool(spec)
                    count += 1
        finally:
            self._defer_tool_graph_refresh = prev_defer
        if self._auto_refresh_tool_graph and count > 0:
            self._refresh_tool_graph()
        return count

    def register_hook(self, hook: _HookT) -> _HookT:
        """挂载 System 0 决策点 Hook 并返回实际挂载实例；通过浅拷贝副本绑定语种与时区，避免污染跨 App 共享实例。"""
        eff_hook: Any = hook
        if isinstance(eff_hook, SupportsPromptCatalogBinding):
            eff_hook = clone_and_bind_prompt_catalog(eff_hook, self._catalog)
        if isinstance(eff_hook, TimeContextSuffixHook) and self._timezone_name is not None:
            if eff_hook is hook and getattr(eff_hook, "_explicit_timezone", None) is None:
                eff_hook = copy.copy(eff_hook)
            eff_hook.bind_timezone(self._timezone_name)
        self.pipeline.register(eff_hook)
        return cast(_HookT, eff_hook)

    def register_reconciler(self, reconciler: StateReconciler) -> None:
        """向控制平面内核挂载自定义水平触发协调器 `StateReconciler`。"""
        self.kernel.register_reconciler(reconciler)

    def add_transition_listener(self, listener: TransitionListener) -> None:
        """向控制平面内核添加状态跃迁观测监听器。"""
        self.kernel.add_transition_listener(listener)

    def register_progressive_disclosure(
        self,
        *,
        pack_descriptions: Mapping[str, str] | None = None,
        allowed_packs: Sequence[str] | None = None,
        include_search: bool = True,
        include_expand: bool = True,
        include_result_budget: bool = True,
        max_result_chars: int = 32_000,
        modes: Iterable[str] = (),
        disclosure_mode: DisclosureMode | None = None,
    ) -> ToolGraph:
        """一行装配渐进式工具披露闭环并开启后续工具注册自动刷新 ToolGraph。"""
        self._auto_refresh_tool_graph = True
        eff_disclosure_mode: DisclosureMode = (
            disclosure_mode if disclosure_mode is not None else self.kernel._cfg.disclosure_mode
        )
        if disclosure_mode is not None:
            self.kernel._cfg = replace(self.kernel._cfg, disclosure_mode=disclosure_mode)
            self.kernel._visibility_reconciler.set_disclosure_mode(disclosure_mode)
        if include_result_budget:
            self.register_hook(
                ToolResultBudgetHook(max_chars=max_result_chars, prompt_catalog=self._catalog)
            )
        eff_packs = (
            list(allowed_packs)
            if allowed_packs is not None
            else (list(pack_descriptions.keys()) if pack_descriptions else None)
        )
        self.register_hook(
            ProgressiveDisclosureHook(
                allowed_packs=eff_packs,
                registry=self.registry,
                disclosure_mode=eff_disclosure_mode,
            )
        )
        prev_defer = self._defer_tool_graph_refresh
        self._defer_tool_graph_refresh = True
        try:
            if include_search:
                self.register_tool(
                    create_search_tools_spec(
                        self.registry,
                        graph_provider=lambda: build_tool_graph(self.registry.list_all_specs()),
                        mode_resolver=self.get_mode,
                        allowed_packs=eff_packs,
                        modes=modes,
                        prompt_catalog=self._catalog,
                    )
                )
            if include_expand and pack_descriptions:
                self.register_tool(
                    create_expand_tools_spec(
                        self.registry,
                        pack_descriptions=pack_descriptions,
                        allowed_packs=eff_packs,
                        mode_resolver=self.get_mode,
                        modes=modes,
                        prompt_catalog=self._catalog,
                    )
                )
        finally:
            self._defer_tool_graph_refresh = prev_defer
        return self._refresh_tool_graph()

    def register_executor(self, handler: AsyncExecutionHandler) -> None:
        """注册异步长任务执行点处理器。"""
        self._executors[handler.task_kind] = handler

    def get_executor(self, task_kind: str) -> AsyncExecutionHandler | None:
        return self._executors.get(task_kind)

    def register_capability(self, cap: Capability) -> None:
        """装配积木能力插件（幂等按 name 登记）。"""
        if cap.name in self._capabilities:
            return
        cap.install(self)
        self._capabilities[cap.name] = cap

    def register_subagent_tool(
        self,
        *,
        name: str = "delegate_subtask",
        pack_descriptions: Mapping[str, str] | None = None,
        core_packs: Iterable[str] = ("core",),
        max_steps: int = 8,
        modes: Iterable[str] = (),
    ) -> ToolSpec:
        """一行装配受控深度=1 Subagent 委派工具，自动接入当前流实时 subagent_step 透传。"""
        cat = self._catalog
        packs_map = dict(pack_descriptions or {})
        core_set = frozenset(core_packs)
        runner = self.subagent_runner
        app_ref = self

        @local_tool(
            name=name,
            description=cat.subagent_tool_description,
            parameters_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": cat.subagent_tool_title_desc},
                    "goal": {"type": "string", "description": cat.subagent_tool_goal_desc},
                },
                "required": ["goal"],
            },
            modes=modes,
            risk_level=ToolRiskLevel.READ,
            pack="core",
            stage=cat.subagent_tool_stage,
            title=cat.subagent_tool_title,
        )
        async def _subagent_tool(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
            title = str(args.get("title") or cat.subagent_default_task_title)
            goal = str(args.get("goal") or "")
            mode_spec = app_ref.get_mode(ctx.mode)
            if not mode_spec.allow_subagent:
                return ToolResult(
                    ok=False,
                    error_code="SUBAGENT_FORBIDDEN",
                    error_message=cat.subagent_forbidden_mode(mode_spec.name),
                )
            spec = SubagentSpec(
                title=title,
                goal=goal,
                max_steps=max_steps,
                pack_descriptions=packs_map,
                core_packs=core_set,
                delegate_tool_names=frozenset({name}),
            )
            res = await runner.run(
                spec,
                mode_spec,
                ctx,
                parent_step_id=ctx.current_step_id,
                event_callback=ctx.emit_event,
                is_cancelled=ctx.is_cancelled,
            )
            return ToolResult(
                ok=res.ok,
                text=res.summary,
                error_code=None if res.ok else (res.error_code or "SUBAGENT_FAILED"),
                error_message=None if res.ok else (res.summary or cat.subagent_error_fallback),
                data={
                    "steps": res.steps,
                    "routedPacks": list(res.routed_packs),
                    "routingMode": res.routing_mode,
                    "usage": dict(res.usage),
                    "llmCalls": res.llm_calls,
                    "artifacts": dict(res.artifacts),
                },
            )

        self.register_tool(_subagent_tool)
        return _subagent_tool

    def create_context(
        self,
        *,
        user_id: str | int,
        username: str,
        mode: str = "default",
        principal: Any = None,
        conversation_uid: str = "",
        run_id: str = "",
        turn: TurnInput | None = None,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
        llm: Any | None = None,
    ) -> AgentContext:
        """构造单轮运行时强类型 AgentContext（支持按轮次覆写 `llm`）。"""
        eff_llm = llm if llm is not None else self.llm
        if eff_llm is None:
            raise CoreError(
                "LLM_NOT_CONFIGURED",
                "AgentRuntimeApp has no default llm configured and no per-turn llm was provided.",
                status_code=500,
            )
        metadata = strip_reserved_metadata(turn.metadata) if turn else {}
        return AgentContext(
            user_id=user_id,
            username=username,
            mode=mode,
            principal=principal,
            conversation_uid=conversation_uid or f"conv_{uuid.uuid4().hex[:10]}",
            run_id=run_id or f"run_{uuid.uuid4().hex[:10]}",
            llm=eff_llm,
            working_memory=LoopWorkingMemory(prompt_catalog=self._catalog),
            hitl_resolution=turn.hitl_resolution if turn else None,
            metadata=metadata,
            latest_user_text=turn.message if turn else "",
            active_mode=self._modes.get(mode),
            dispatch_payload_store=self.dispatch_payload_store,
            is_cancelled_fn=is_cancelled,
        )

    async def run_turn(
        self,
        turn: TurnInput,
        *,
        user_id: str | int = "anonymous",
        username: str = "anonymous",
        principal: Any = None,
        conversation_uid: str = "",
        run_id: str = "",
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
        before_step: BeforeStepCallback | None = None,
        on_step_persisted: OnStepPersistedCallback | None = None,
        llm: Any | None = None,
        system_prompt_override: str | None = None,
        context_window: int | None = None,
        micro_compact_trigger_tokens: int | None = None,
        overflow_hard_limit_tokens: int | None = None,
        on_context_created: Callable[[AgentContext], Awaitable[None] | None] | None = None,
    ) -> AsyncIterator[SseEventFrame]:
        """运行单轮对话并流式返回强类型 SSE v1 事件帧（支持按轮次注入 `llm` 与动态上下文预算）。"""
        mode = self.get_mode(turn.mode)
        ctx = self.create_context(
            user_id=user_id,
            username=username,
            mode=mode.name,
            principal=principal,
            conversation_uid=conversation_uid,
            run_id=run_id,
            turn=turn,
            is_cancelled=is_cancelled,
            llm=llm,
        )
        if on_context_created is not None:
            ctx_res = on_context_created(ctx)
            if inspect.isawaitable(ctx_res):
                await ctx_res
        spec = TurnSpec(
            turn_input=turn,
            mode=mode,
            system_prompt_override=system_prompt_override,
            context_window=context_window,
            micro_compact_trigger_tokens=micro_compact_trigger_tokens,
            overflow_hard_limit_tokens=overflow_hard_limit_tokens,
        )
        async for frame in self.kernel.stream_spec(
            spec,
            ctx,
            is_cancelled=is_cancelled,
            before_step=before_step,
            on_step_persisted=on_step_persisted,
        ):
            yield frame

    async def aclose(self) -> None:
        """释放全部工具适配器与默认模型路由连接池（若已配置）。"""
        for adapter in self._adapters:
            await adapter.aclose()
        if self.llm is not None:
            close_fn = getattr(self.llm, "aclose", None)
            if callable(close_fn):
                res = close_fn()
                if inspect.isawaitable(res):
                    await res
