"""深度=1 受控 Subagent 同构执行器（usage 回加、超时闭合卡片、KV 前缀继承与深拷贝隔离）。"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable

from tidaltolabs.agent_llm import DecisionQuestion

from tidaltolabs.agent_core.compaction import ContextGovernance
from tidaltolabs.agent_core.context import (
    RESERVED_METADATA_KEYS,
    AgentContext,
    ToolCallRequest,
    ToolResult,
    TurnInput,
    TurnUsageState,
)
from tidaltolabs.agent_core.hooks import (
    AfterToolOutcome,
    BeforeToolVerdict,
    DecisionPipeline,
    FailurePolicy,
    ToolProceed,
    ToolShortCircuitErr,
)
from tidaltolabs.agent_core.kernel import ReconcileLoopKernel
from tidaltolabs.agent_core.memory import LoopWorkingMemory
from tidaltolabs.agent_core.output_guard import OutputRetryPolicy, OutputSurfaceGuard
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog, clone_and_bind_prompt_catalog
from tidaltolabs.agent_core.state import (
    SUBAGENT_PROFILE,
    LoopConfig,
    StepOptionsResolver,
    TurnSpec,
)
from tidaltolabs.agent_core.subagent.projector import SubagentEventCallback, SubagentFrameProjector
from tidaltolabs.agent_core.tool_batch import StepPresentationResolver
from tidaltolabs.agent_core.tools import ToolRegistry, ToolSpec

logger = logging.getLogger(__name__)


def _safe_deepcopy(val: Any, _seen: dict[int, Any] | None = None) -> Any:
    """递归安全深拷贝可变容器；遇到锁/连接池等不可拷贝对象时安全回退原引用。"""
    if val is None or isinstance(val, (bool, int, float, str, bytes)):
        return val
    memo = _seen if _seen is not None else {}
    obj_id = id(val)
    if obj_id in memo:
        return memo[obj_id]
    if isinstance(val, dict):
        copied_dict: dict[Any, Any] = {}
        memo[obj_id] = copied_dict
        for k, v in val.items():
            copied_dict[_safe_deepcopy(k, memo)] = _safe_deepcopy(v, memo)
        return copied_dict
    if isinstance(val, list):
        copied_list: list[Any] = []
        memo[obj_id] = copied_list
        copied_list.extend(_safe_deepcopy(item, memo) for item in val)
        return copied_list
    if isinstance(val, set):
        copied_set: set[Any] = set()
        memo[obj_id] = copied_set
        copied_set.update(_safe_deepcopy(item, memo) for item in val)
        return copied_set
    if isinstance(val, tuple):
        return tuple(_safe_deepcopy(item, memo) for item in val)
    try:
        return copy.deepcopy(val, memo)
    except Exception:
        return val


def clone_isolated_dict(raw: Mapping[str, Any], *, drop_keys: frozenset[str] = frozenset()) -> dict[str, Any]:
    """递归深拷贝映射（安全跳过不可拷贝句柄，按 casefold 剥离保留键），防止子代理反向污染父级嵌套状态。"""
    memo: dict[int, Any] = {}
    folded_drop = frozenset(k.casefold() for k in drop_keys)
    return {
        k: _safe_deepcopy(v, memo)
        for k, v in raw.items()
        if not (isinstance(k, str) and k.casefold() in folded_drop)
    }


@runtime_checkable
class SubagentArtifactCollector(Protocol):
    """子代理工具产物收集器扩展点：以并发隔离方式监听子代理工具结果并汇总结构化产物。"""

    def on_tool_result(
        self,
        call: ToolCallRequest,
        result: ToolResult,
        ctx: AgentContext,
    ) -> None | Awaitable[None]:
        """每次子代理工具执行完毕后回调。"""
        ...

    def finalize(self, ctx: AgentContext) -> Mapping[str, Any]:
        """子代理收口时返回需合入 `SubagentResult.artifacts` 的结构化产物映射。"""
        ...


class _SubagentRecursionGuardHook:
    """当开启 `preserve_tool_prefix=True` 时，在工具执行前硬阻断委派递归调用而不破坏工具 Schema 前缀。"""

    order: int = 1
    failure_policy: FailurePolicy = "fail_closed"

    def __init__(
        self,
        forbidden_tool_names: frozenset[str],
        *,
        prompt_catalog: PromptCatalog = DEFAULT_PROMPT_CATALOG,
    ) -> None:
        self._forbidden = frozenset(forbidden_tool_names)
        self._catalog = prompt_catalog

    async def before_tool(
        self,
        call: ToolCallRequest,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> BeforeToolVerdict:
        _ = spec, mode, ctx
        if call.name in self._forbidden:
            return ToolShortCircuitErr(
                error_code="SUBAGENT_RECURSION_FORBIDDEN",
                hint=self._catalog.subagent_recursion_forbidden_hint(call.name),
            )
        return ToolProceed()


class _SubagentArtifactCollectorHook:
    """将一组 `SubagentArtifactCollector` 桥接至内核标准 `AfterToolHook` 责任链。"""

    order: int = 90
    failure_policy: FailurePolicy = "fail_open"

    def __init__(self, collectors: Sequence[SubagentArtifactCollector]) -> None:
        self._collectors = tuple(collectors)

    async def after_tool(
        self,
        call: ToolCallRequest,
        result: ToolResult,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> AfterToolOutcome:
        _ = spec, mode
        for collector in self._collectors:
            try:
                maybe = collector.on_tool_result(call, result, ctx)
                if inspect.isawaitable(maybe):
                    await maybe
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "[agent-core] SubagentArtifactCollector %s failed (isolated)",
                    type(collector).__name__,
                    exc_info=True,
                )
        return AfterToolOutcome(observation_text=result.text)


@dataclass(frozen=True, kw_only=True)
class SubagentSpec:
    """子代理任务定义（system_prompt 默认 None，运行时由 PromptCatalog 填充）。"""

    title: str
    goal: str
    system_prompt: str | None = None
    max_steps: int = 8
    pack_descriptions: Mapping[str, str] = field(default_factory=dict)
    core_packs: frozenset[str] = field(default_factory=lambda: frozenset({"core"}))
    delegate_tool_names: frozenset[str] = field(default_factory=lambda: frozenset({"delegate_subtask"}))
    enable_thinking: bool = False
    timeout_sec: float = 60.0
    enable_decision_quality_guard: bool = True
    static_system_prefix: str | None = None
    user_context_blocks: tuple[str, ...] = ()
    preserve_tool_prefix: bool = False
    artifact_collectors: tuple[SubagentArtifactCollector, ...] = ()


@dataclass(frozen=True)
class SubagentResult:
    """子代理执行收口结果（含实时累计 llm_calls）。"""

    ok: bool
    summary: str
    steps: int
    routed_packs: tuple[str, ...] = ()
    routing_mode: str = "full_default"
    latency_ms: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    llm_calls: int = 0
    cancelled: bool = False
    error_code: str | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class SubagentRunnerConfig:
    """SubagentRunner 声明式运行配置参数。"""

    retry_policy: OutputRetryPolicy | None = None
    surface_guard: OutputSurfaceGuard | None = None
    step_options_resolver: StepOptionsResolver | None = None
    step_presentation_resolver: StepPresentationResolver | None = None
    loop_config: LoopConfig | None = None
    emit_phase_changed: bool = True
    artifact_collectors: Sequence[SubagentArtifactCollector] = ()
    prompt_catalog: PromptCatalog | None = None


class SubagentRunner:
    """深度硬锁定为 1 的同构隔离 Subagent 执行器，复用 `ReconcileLoopKernel` 驱动每步执行。"""

    max_depth: int = 1

    def __init__(
        self,
        registry: ToolRegistry,
        compaction: ContextGovernance | None = None,
        pipeline: DecisionPipeline | None = None,
        kernel: ReconcileLoopKernel | None = None,
        *,
        config: SubagentRunnerConfig | None = None,
    ) -> None:
        cfg = config or SubagentRunnerConfig()
        self._registry = registry
        self._catalog: PromptCatalog = (
            cfg.prompt_catalog
            or (cfg.loop_config.prompt_catalog if cfg.loop_config is not None else None)
            or (compaction.prompt_catalog if compaction is not None else None)
            or DEFAULT_PROMPT_CATALOG
        )
        self._compaction = compaction or ContextGovernance(prompt_catalog=self._catalog)
        self._pipeline = pipeline or DecisionPipeline(prompt_catalog=self._catalog)
        self._emit_phase_changed = cfg.emit_phase_changed
        self._artifact_collectors = tuple(cfg.artifact_collectors)
        if cfg.loop_config is not None:
            overrides: dict[str, Any] = {}
            should_propagate_catalog = self._catalog is not DEFAULT_PROMPT_CATALOG
            eff_retry_pol = cfg.retry_policy if cfg.retry_policy is not None else cfg.loop_config.output_retry_policy
            if should_propagate_catalog and eff_retry_pol.prompt_catalog is None:
                eff_retry_pol = replace(eff_retry_pol, prompt_catalog=self._catalog)
            if eff_retry_pol is not cfg.loop_config.output_retry_policy:
                overrides["output_retry_policy"] = eff_retry_pol
            eff_guard_base = cfg.surface_guard if cfg.surface_guard is not None else cfg.loop_config.surface_guard
            if eff_guard_base is not None:
                eff_guard_bound = (
                    clone_and_bind_prompt_catalog(eff_guard_base, self._catalog)
                    if should_propagate_catalog
                    else eff_guard_base
                )
                if eff_guard_bound is not cfg.loop_config.surface_guard:
                    overrides["surface_guard"] = eff_guard_bound
            eff_fb_base = cfg.loop_config.fallback_builder
            if eff_fb_base is not None and should_propagate_catalog:
                eff_fb_bound = clone_and_bind_prompt_catalog(eff_fb_base, self._catalog)
                if eff_fb_bound is not cfg.loop_config.fallback_builder:
                    overrides["fallback_builder"] = eff_fb_bound
            if cfg.step_options_resolver is not None:
                overrides["step_options_resolver"] = cfg.step_options_resolver
            if cfg.step_presentation_resolver is not None:
                overrides["step_presentation_resolver"] = cfg.step_presentation_resolver
            if should_propagate_catalog and cfg.loop_config.prompt_catalog is not self._catalog:
                overrides["prompt_catalog"] = self._catalog
            self._loop_config = replace(cfg.loop_config, **overrides) if overrides else cfg.loop_config
            self._retry_policy = self._loop_config.output_retry_policy
            self._surface_guard = self._loop_config.surface_guard
        else:
            raw_retry = cfg.retry_policy or OutputRetryPolicy(max_retries=1, prompt_catalog=self._catalog)
            self._retry_policy = (
                replace(raw_retry, prompt_catalog=self._catalog)
                if raw_retry.prompt_catalog is None
                else raw_retry
            )
            raw_guard = cfg.surface_guard or OutputSurfaceGuard(prompt_catalog=self._catalog)
            self._surface_guard = clone_and_bind_prompt_catalog(raw_guard, self._catalog)
            self._loop_config = LoopConfig(
                output_retry_policy=self._retry_policy,
                surface_guard=self._surface_guard,
                step_options_resolver=cfg.step_options_resolver,
                step_presentation_resolver=cfg.step_presentation_resolver,
                prompt_catalog=self._catalog,
            )
        self._kernel = kernel or ReconcileLoopKernel(
            registry=self._registry,
            pipeline=self._pipeline,
            compaction=self._compaction,
            config=self._loop_config,
            prompt_catalog=self._catalog,
        )

    @property
    def prompt_catalog(self) -> PromptCatalog:
        """只读返回当前提示词目录。"""
        return self._catalog

    async def _select_tools(
        self,
        spec: SubagentSpec,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> tuple[list[ToolSpec], tuple[str, ...], str]:
        full_specs = self._registry.list_tools(
            mode,
            ctx,
            exclude_names=spec.delegate_tool_names,
        )
        if not spec.pack_descriptions:
            return full_specs, (), "full_default"

        slot = mode.model_slots.get("router_decision", "decision.router")
        dec = ctx.llm.decision(slot)
        if not dec.is_ready:
            return full_specs, (), "full_default"

        questions = {
            f"pack::{k}": DecisionQuestion(
                type="noul",
                instructions=self._catalog.subagent_pack_routing_question(k, desc),
            )
            for k, desc in spec.pack_descriptions.items()
        }
        res = await dec.decide({"title": spec.title, "goal": spec.goal}, questions)
        if not res.ok:
            return full_specs, (), "fallback_all"

        if spec.enable_decision_quality_guard and any(
            not ans.diagnostics.healthy for ans in res.answers.values()
        ):
            return full_specs, (), "fallback_all"

        picked = tuple(
            k.removeprefix("pack::")
            for k, ans in res.answers.items()
            if ans.diagnostics.healthy and (ans.noul or 0.0) >= 0.25
        )
        if not picked:
            return full_specs, (), "fallback_all"

        target_packs = set(spec.core_packs) | set(picked)
        routed = self._registry.list_tools(
            mode,
            ctx,
            packs=target_packs,
            exclude_names=spec.delegate_tool_names,
        )
        if not routed:
            return full_specs, (), "fallback_all"
        return routed, picked, "system1_packed"

    async def run(
        self,
        spec: SubagentSpec,
        mode: ModeSpec,
        parent_ctx: AgentContext,
        *,
        parent_step_id: str = "",
        event_callback: SubagentEventCallback | None = None,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
    ) -> SubagentResult:
        started = time.monotonic()
        if not mode.allow_subagent:
            return SubagentResult(
                ok=False,
                summary=self._catalog.subagent_forbidden_mode(mode.name),
                steps=0,
                error_code="SUBAGENT_FORBIDDEN",
            )
        if parent_ctx.depth >= self.max_depth:
            return SubagentResult(
                ok=False,
                summary=self._catalog.subagent_max_depth_reached(self.max_depth),
                steps=0,
                error_code="SUBAGENT_MAX_DEPTH",
            )

        eff_is_cancelled = is_cancelled if is_cancelled is not None else parent_ctx.is_cancelled_fn
        return await self._run_inner(
            spec,
            mode,
            parent_ctx,
            started=started,
            parent_step_id=parent_step_id,
            event_callback=event_callback,
            is_cancelled=eff_is_cancelled,
        )

    async def _run_inner(
        self,
        spec: SubagentSpec,
        mode: ModeSpec,
        parent_ctx: AgentContext,
        *,
        started: float,
        parent_step_id: str,
        event_callback: SubagentEventCallback | None,
        is_cancelled: Callable[[], Awaitable[bool]] | None,
    ) -> SubagentResult:
        cat = self._catalog
        subagent_id = f"sub_{uuid.uuid4().hex[:8]}"
        child_ctx = AgentContext(
            user_id=parent_ctx.user_id,
            username=parent_ctx.username,
            mode=parent_ctx.mode,
            principal=parent_ctx.principal,
            conversation_uid=parent_ctx.conversation_uid,
            run_id=parent_ctx.run_id,
            llm=parent_ctx.llm,
            working_memory=LoopWorkingMemory(prompt_catalog=self._catalog),
            depth=parent_ctx.depth + 1,
            metadata=clone_isolated_dict(parent_ctx.metadata, drop_keys=RESERVED_METADATA_KEYS),
            extras=clone_isolated_dict(parent_ctx.extras),
            turn_id=f"{parent_ctx.turn_id}:{subagent_id}" if parent_ctx.turn_id else subagent_id,
            latest_user_text=parent_ctx.latest_user_text,
            active_mode=mode,
            # P1-1：preserve_tool_prefix=False 时工具集由 _select_tools 锁定至 locked_tools，
            # 不继承父上下文包限制，避免共享 ProgressiveDisclosureHook 误拦截子代理已选工具
            active_packs=(
                list(parent_ctx.active_packs)
                if (spec.preserve_tool_prefix and parent_ctx.active_packs is not None)
                else None
            ),
            route_initial_packs=(
                list(parent_ctx.route_initial_packs)
                if (spec.preserve_tool_prefix and parent_ctx.route_initial_packs is not None)
                else None
            ),
            extra_tool_names=list(parent_ctx.extra_tool_names) if spec.preserve_tool_prefix else [],
            usage=TurnUsageState(),
            dispatch_payload_store=parent_ctx.dispatch_payload_store,
            is_cancelled_fn=is_cancelled,
            parent_step_id=parent_step_id or parent_ctx.current_step_id or None,
            subagent_id=subagent_id,
            phase="subagent",
        )

        if spec.preserve_tool_prefix:
            # 继承父前缀时不锁定 tools，跳过冗余的系统 1 路由筛选以降低额外延迟
            visible_specs: list[ToolSpec] = []
            picked_packs: tuple[str, ...] = ()
            routing_mode = "preserved_prefix"
        else:
            visible_specs, picked_packs, routing_mode = await self._select_tools(spec, mode, child_ctx)
        sub_slot = mode.model_slots.get("subagent", "chat.subagent")
        main_slot = mode.model_slots.get("main", "chat.main")
        chat_slots = child_ctx.llm.list_slots(kind="chat")
        if sub_slot not in chat_slots and main_slot in chat_slots:
            sub_slot = main_slot

        # preserve_tool_prefix=True 且未显式提供 static_system_prefix 时自动继承父系统前缀保护 KV 缓存
        base_sub_prompt = (
            spec.system_prompt
            if spec.system_prompt is not None
            else cat.subagent_default_system_prompt
        )
        user_suffix_blocks: list[str] = []
        if spec.static_system_prefix is not None and spec.static_system_prefix.strip():
            effective_system_prompt = spec.static_system_prefix
            if base_sub_prompt.strip():
                user_suffix_blocks.append(f"{cat.subagent_constraints_header}\n{base_sub_prompt.strip()}")
        elif spec.preserve_tool_prefix:
            # 仅信任父上下文显式受信任字段，严禁信任来自 metadata 的保留键防止系统前缀劫持
            raw_parent_override = parent_ctx.system_prefix_override
            if isinstance(raw_parent_override, str) and raw_parent_override.strip():
                effective_system_prompt = raw_parent_override
            else:
                effective_system_prompt = mode.resolve_system_prompt(parent_ctx)
            guard_append = parent_ctx.guard_system_prefix_append
            if isinstance(guard_append, str) and guard_append.strip():
                effective_system_prompt = f"{effective_system_prompt}\n\n{guard_append.strip()}"
            if base_sub_prompt.strip():
                user_suffix_blocks.append(f"{cat.subagent_constraints_header}\n{base_sub_prompt.strip()}")
        else:
            effective_system_prompt = base_sub_prompt

        for blk in spec.user_context_blocks:
            if str(blk or "").strip():
                user_suffix_blocks.append(str(blk).strip())

        effective_excluded = frozenset() if spec.preserve_tool_prefix else spec.delegate_tool_names
        # preserve_tool_prefix=True 时不锁死 locked_tools，允许渐进披露动态扩容
        locked_tools = None if spec.preserve_tool_prefix else visible_specs
        turn_spec = TurnSpec(
            turn_input=TurnInput(
                message=cat.subagent_turn_message(spec.title, spec.goal),
                mode=mode.name,
            ),
            mode=mode,
            profile=SUBAGENT_PROFILE,
            system_prompt_override=effective_system_prompt,
            max_steps=max(1, spec.max_steps),
            default_slot=sub_slot,
            enable_thinking=spec.enable_thinking,
            locked_tools=locked_tools,
            excluded_tool_names=effective_excluded,
            synthesis_prompt_override=cat.subagent_synthesis_prompt,
            initial_user_suffix_blocks=tuple(user_suffix_blocks),
        )

        run_collectors = (*self._artifact_collectors, *spec.artifact_collectors)
        needs_per_run_hooks = bool(
            (spec.preserve_tool_prefix and spec.delegate_tool_names) or run_collectors
        )
        base_kernel = self._kernel
        run_kernel = base_kernel
        if needs_per_run_hooks:
            per_run_pipeline = base_kernel.pipeline.clone()
            if spec.preserve_tool_prefix and spec.delegate_tool_names:
                per_run_pipeline.register(
                    _SubagentRecursionGuardHook(spec.delegate_tool_names, prompt_catalog=cat)
                )
            if run_collectors:
                per_run_pipeline.register(_SubagentArtifactCollectorHook(run_collectors))
            run_kernel = base_kernel.with_pipeline(per_run_pipeline)

        def _collect_artifacts() -> dict[str, Any]:
            merged: dict[str, Any] = {}
            for collector in run_collectors:
                try:
                    data = collector.finalize(child_ctx)
                except Exception:
                    logger.warning(
                        "[agent-core] SubagentArtifactCollector %s finalize failed (isolated)",
                        type(collector).__name__,
                        exc_info=True,
                    )
                    continue
                if isinstance(data, Mapping):
                    merged.update(data)
            return merged

        projector = SubagentFrameProjector(
            subagent_id=subagent_id,
            subagent_title=spec.title,
            parent_step_id=parent_step_id or parent_ctx.current_step_id or "subagent",
            event_callback=event_callback,
            emit_phase_changed=self._emit_phase_changed,
            prompt_catalog=cat,
        )

        async def _consume_stream() -> None:
            async with contextlib.aclosing(
                run_kernel.stream_spec(turn_spec, child_ctx, is_cancelled=is_cancelled)
            ) as stream:
                async for frame in stream:
                    await projector.handle_frame(frame)

        async def _safe_close_open_steps(*, summary: str, error_code: str) -> None:
            try:
                await projector.close_open_steps(
                    status="error",
                    summary=summary,
                    error_code=error_code,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "[agent-core] Closing open subagent steps failed for %s (isolated)",
                    subagent_id,
                    exc_info=True,
                )

        timeout_val = max(0.05, float(spec.timeout_sec))
        try:
            try:
                await asyncio.wait_for(_consume_stream(), timeout=timeout_val)
            except asyncio.TimeoutError:
                await _safe_close_open_steps(
                    summary=cat.subagent_timeout_summary,
                    error_code="SUBAGENT_TIMEOUT",
                )
                return SubagentResult(
                    ok=False,
                    summary=cat.subagent_timeout_summary,
                    steps=projector.steps,
                    routed_packs=picked_packs,
                    routing_mode=routing_mode,
                    latency_ms=int((time.monotonic() - started) * 1000),
                    usage=child_ctx.usage.to_dict(),
                    llm_calls=child_ctx.usage.llm_calls,
                    error_code="SUBAGENT_TIMEOUT",
                    artifacts=_collect_artifacts(),
                )
            except asyncio.CancelledError:
                await _safe_close_open_steps(
                    summary=cat.subagent_cancelled_summary,
                    error_code="SUBAGENT_CANCELLED",
                )
                raise
            except Exception as exc:
                await _safe_close_open_steps(
                    summary=str(exc),
                    error_code="SUBAGENT_EXCEPTION",
                )
                return SubagentResult(
                    ok=False,
                    summary=cat.subagent_failed_summary(spec.title, str(exc)),
                    steps=projector.steps,
                    routed_packs=picked_packs,
                    routing_mode=routing_mode,
                    latency_ms=int((time.monotonic() - started) * 1000),
                    usage=child_ctx.usage.to_dict(),
                    llm_calls=child_ctx.usage.llm_calls,
                    error_code="SUBAGENT_EXCEPTION",
                    artifacts=_collect_artifacts(),
                )

            collected_artifacts = _collect_artifacts()
            latency_ms = int((time.monotonic() - started) * 1000)
            if projector.finish_reason == "cancelled":
                return SubagentResult(
                    ok=False,
                    summary=cat.subagent_cancelled_summary,
                    steps=projector.steps,
                    routed_packs=picked_packs,
                    routing_mode=routing_mode,
                    latency_ms=latency_ms,
                    usage=child_ctx.usage.to_dict(),
                    llm_calls=child_ctx.usage.llm_calls,
                    cancelled=True,
                    error_code="SUBAGENT_CANCELLED",
                    artifacts=collected_artifacts,
                )

            if projector.failed:
                err_msg = projector.error_message or cat.subagent_error_fallback
                return SubagentResult(
                    ok=False,
                    summary=cat.subagent_failed_summary(spec.title, err_msg),
                    steps=projector.steps,
                    routed_packs=picked_packs,
                    routing_mode=routing_mode,
                    latency_ms=latency_ms,
                    usage=child_ctx.usage.to_dict(),
                    llm_calls=child_ctx.usage.llm_calls,
                    error_code=projector.error_code or "SUBAGENT_ERROR",
                    artifacts=collected_artifacts,
                )

            final_text = projector.final_text
            if not final_text:
                if projector.observations:
                    final_text = cat.subagent_observations_summary(
                        spec.title,
                        projector.steps,
                        "\n".join(projector.observations[-5:]),
                    )
                else:
                    final_text = cat.subagent_empty_result_summary(spec.title)

            return SubagentResult(
                ok=True,
                summary=final_text,
                steps=projector.steps,
                routed_packs=picked_packs,
                routing_mode=routing_mode,
                latency_ms=latency_ms,
                usage=child_ctx.usage.to_dict(),
                llm_calls=child_ctx.usage.llm_calls,
                artifacts=collected_artifacts,
            )
        finally:
            # 无论正常完成、超时、失败还是取消，均将子代理实际消耗权威回加父账本
            parent_ctx.usage.merge_child_usage(child_ctx.usage)
