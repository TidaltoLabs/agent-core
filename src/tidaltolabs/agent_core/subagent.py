"""深度=1 受控 Subagent 同构执行器（复用 ReconcileLoopKernel + SubagentFrameProjector 实时事件投影）。"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable

from tidaltolabs.agent_llm import DecisionQuestion
from tidaltolabs.agent_protocol import SseEventFrame

from tidaltolabs.agent_core.compaction import ContextGovernance
from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest, ToolResult, TurnInput
from tidaltolabs.agent_core.hooks import (
    AfterToolOutcome,
    BeforeToolVerdict,
    DecisionPipeline,
    FailurePolicy,
    ToolProceed,
    ToolShortCircuitErr,
)
from tidaltolabs.agent_core.kernel import (
    LoopConfig,
    ReconcileLoopKernel,
    StepOptionsResolver,
    StepPresentationResolver,
    TurnSpec,
)
from tidaltolabs.agent_core.output_guard import OutputRetryPolicy, OutputSurfaceGuard
from tidaltolabs.agent_core.policy import ModeSpec, ToolRiskLevel
from tidaltolabs.agent_core.tools import ToolRegistry, ToolSpec, local_tool

SubagentEventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]
logger = logging.getLogger(__name__)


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

    def __init__(self, forbidden_tool_names: frozenset[str]) -> None:
        self._forbidden = frozenset(forbidden_tool_names)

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
                hint=f"子代理禁止嵌套调用委派工具「{call.name}」，请直接使用已有只读工具完成当前子目标。",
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
                    "[agent-core] SubagentArtifactCollector %s 执行异常已隔离",
                    type(collector).__name__,
                    exc_info=True,
                )
        return AfterToolOutcome(observation_text=result.text)


@dataclass(frozen=True)
class SubagentSpec:
    """子代理任务定义。"""

    title: str
    goal: str
    system_prompt: str = (
        "你是受主助手委派执行单一明确子目标的专项子代理。请直接调用可用工具取证，"
        "完成后仅返回紧凑、精确、客观的中文结论。"
    )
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
    """子代理执行收口结果。"""

    ok: bool
    summary: str
    steps: int
    routed_packs: tuple[str, ...] = ()
    routing_mode: str = "full_default"
    latency_ms: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    cancelled: bool = False
    error_code: str | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)


class SubagentFrameProjector:
    """将同构 `ReconcileLoopKernel` 产出的标准 SSE 帧实时投影为父流的 `subagent_step` 事件。"""

    def __init__(
        self,
        *,
        subagent_id: str,
        subagent_title: str,
        parent_step_id: str,
        event_callback: SubagentEventCallback | None = None,
        emit_phase_changed: bool = True,
    ) -> None:
        self._subagent_id = subagent_id
        self._subagent_title = subagent_title
        self._parent_step_id = parent_step_id or "subagent"
        self._event_callback = event_callback
        self._emit_phase_changed = emit_phase_changed
        self._step_counters: dict[int, int] = defaultdict(int)
        self._step_id_map: dict[str, str] = {}
        self._step_tool_name: dict[str, str] = {}
        self._step_title: dict[str, str] = {}
        self._step_index: dict[str, int] = {}
        self._step_phase: dict[str, str] = {}
        self._step_category: dict[str, str] = {}
        self._content_parts: list[str] = []
        self.steps: int = 0
        self.finish_reason: str = "stop"
        self.usage: dict[str, int] = {
            "promptTokens": 0,
            "completionTokens": 0,
            "totalTokens": 0,
            "cachedTokens": 0,
        }
        self.observations: list[str] = []
        self.failed: bool = False
        self.error_code: str | None = None
        self.error_message: str | None = None

    async def handle_frame(self, frame: SseEventFrame) -> None:
        """消费单帧 SSE 事件并按需投影至父代理事件通道。"""
        ev = frame.event
        data = frame.payload.model_dump(by_alias=True, exclude_none=True)

        if ev == "content_delta":
            delta = str(data.get("delta") or "")
            if delta:
                self._content_parts.append(delta)
            return

        if ev == "content_reset":
            self._content_parts.clear()
            return

        if ev == "step_start":
            raw_id = str(data.get("stepId") or "")
            raw_step_idx = data.get("stepIndex")
            if isinstance(raw_step_idx, int) and not isinstance(raw_step_idx, bool) and raw_step_idx >= 0:
                step_idx = raw_step_idx
            else:
                step_idx = int(raw_step_idx or 1)
            self._step_counters[max(1, step_idx)] += 1
            ordinal = self._step_counters[max(1, step_idx)]
            proj_id = f"{self._subagent_id}_s{max(1, step_idx)}_{ordinal}"
            self._step_id_map[raw_id] = proj_id
            tool_name = str(data.get("toolName") or "")
            title = str(data.get("title") or f"执行 {tool_name}")
            self._step_tool_name[raw_id] = tool_name
            self._step_title[raw_id] = title
            self._step_index[raw_id] = step_idx
            phase_val = str(data.get("phase") or "")
            if phase_val:
                self._step_phase[raw_id] = phase_val
            cat_val = str(data.get("category") or "")
            if cat_val:
                self._step_category[raw_id] = cat_val

            if self._event_callback is not None:
                start_ev: dict[str, Any] = {
                    "parentStepId": self._parent_step_id,
                    "subagentId": self._subagent_id,
                    "subagentTitle": self._subagent_title,
                    "stepId": proj_id,
                    "status": "running",
                    "title": title,
                    "toolName": tool_name,
                    "stepIndex": step_idx,
                }
                if phase_val:
                    start_ev["phase"] = phase_val
                if cat_val:
                    start_ev["category"] = cat_val
                if data.get("argsSummary") is not None:
                    start_ev["argsSummary"] = data["argsSummary"]
                await self._event_callback("subagent_step", start_ev)
            return

        if ev == "step_end":
            raw_id = str(data.get("stepId") or "")
            proj_id = self._step_id_map.get(raw_id, raw_id)
            tool_name = self._step_tool_name.get(raw_id, "")
            status = str(data.get("status") or ("ok" if data.get("ok") else "error"))
            norm_status = status if status in {"running", "ok", "error", "cached", "blocked", "warn"} else "error"
            if self._event_callback is not None:
                end_ev: dict[str, Any] = {
                    "parentStepId": self._parent_step_id,
                    "subagentId": self._subagent_id,
                    "subagentTitle": self._subagent_title,
                    "stepId": proj_id,
                    "status": norm_status,
                    "title": self._step_title.get(raw_id) or f"完成 {tool_name}",
                    "summary": str(data.get("summary") or "")[:120],
                    "toolName": tool_name,
                    "latencyMs": int(data.get("latencyMs") or 0),
                    "ok": bool(data.get("ok", norm_status == "ok")),
                }
                if raw_id in self._step_index:
                    end_ev["stepIndex"] = self._step_index[raw_id]
                if raw_id in self._step_phase:
                    end_ev["phase"] = self._step_phase[raw_id]
                if raw_id in self._step_category:
                    end_ev["category"] = self._step_category[raw_id]
                if isinstance(data.get("resultSummary"), dict):
                    end_ev["resultSummary"] = dict(data["resultSummary"])
                if data.get("errorCode"):
                    end_ev["errorCode"] = data["errorCode"]
                await self._event_callback("subagent_step", end_ev)
            return

        if ev in {"chart", "custom_artifact", "evidence_table", "evidence_meta"} and self._event_callback is not None:
            proj_ev = dict(data)
            proj_ev.pop("seq", None)
            await self._event_callback(ev, proj_ev)
            return

        if ev == "phase_changed":
            if self._emit_phase_changed and self._event_callback is not None:
                proj_phase = dict(data)
                proj_phase.pop("seq", None)
                proj_phase["isSubagent"] = True
                proj_phase["subagentId"] = self._subagent_id
                await self._event_callback("phase_changed", proj_phase)
            return

        if ev == "error":
            self.failed = True
            self.finish_reason = "error"
            self.error_code = str(data.get("errorCode") or "SUBAGENT_ERROR")
            self.error_message = str(data.get("message") or "子代理执行失败")
            return

        if ev == "done":
            self.finish_reason = str(data.get("finishReason") or "stop")
            self.steps = int(data.get("totalSteps") or self.steps)
            raw_usage = data.get("usage") or {}
            self.usage = {
                "promptTokens": int(raw_usage.get("promptTokens") or 0),
                "completionTokens": int(raw_usage.get("completionTokens") or 0),
                "totalTokens": int(raw_usage.get("totalTokens") or 0),
                "cachedTokens": int(raw_usage.get("cachedTokens") or 0),
            }
            telem = data.get("telemetry") or {}
            obs = telem.get("subagentObservations")
            if isinstance(obs, list):
                self.observations = [str(x) for x in obs]

    @property
    def final_text(self) -> str:
        return "".join(self._content_parts).strip()


class SubagentRunner:
    """深度硬锁定为 1 的同构隔离 Subagent 执行器，复用 `ReconcileLoopKernel` 驱动每步执行。"""

    max_depth: int = 1

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        compaction: ContextGovernance | None = None,
        pipeline: DecisionPipeline | None = None,
        retry_policy: OutputRetryPolicy | None = None,
        surface_guard: OutputSurfaceGuard | None = None,
        step_options_resolver: StepOptionsResolver | None = None,
        step_presentation_resolver: StepPresentationResolver | None = None,
        loop_config: LoopConfig | None = None,
        kernel: ReconcileLoopKernel | None = None,
        emit_phase_changed: bool = True,
        artifact_collectors: Sequence[SubagentArtifactCollector] = (),
    ) -> None:
        self._registry = registry
        self._compaction = compaction or ContextGovernance()
        self._pipeline = pipeline or DecisionPipeline()
        self._emit_phase_changed = emit_phase_changed
        self._artifact_collectors = tuple(artifact_collectors)
        if loop_config is not None:
            # 以调用方传入的 loop_config 为基底，仅在旧独立参数显式非 None 时按需覆写
            overrides: dict[str, Any] = {}
            if retry_policy is not None:
                overrides["output_retry_policy"] = retry_policy
            if surface_guard is not None:
                overrides["surface_guard"] = surface_guard
            if step_options_resolver is not None:
                overrides["step_options_resolver"] = step_options_resolver
            if step_presentation_resolver is not None:
                overrides["step_presentation_resolver"] = step_presentation_resolver
            self._loop_config = replace(loop_config, **overrides) if overrides else loop_config
            self._retry_policy = self._loop_config.output_retry_policy
            self._surface_guard = self._loop_config.surface_guard
        else:
            self._retry_policy = retry_policy or OutputRetryPolicy(max_retries=1)
            self._surface_guard = surface_guard or OutputSurfaceGuard()
            self._loop_config = LoopConfig(
                output_retry_policy=self._retry_policy,
                surface_guard=self._surface_guard,
                step_options_resolver=step_options_resolver,
                step_presentation_resolver=step_presentation_resolver,
            )
        self._kernel = kernel or ReconcileLoopKernel(
            registry=self._registry,
            pipeline=self._pipeline,
            compaction=self._compaction,
            config=self._loop_config,
        )

    async def _select_tools(
        self,
        spec: SubagentSpec,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> tuple[list[ToolSpec], tuple[str, ...], str]:
        if spec.preserve_tool_prefix:
            # 开启 KV 前缀保护：对齐主循环当前可见工具集合（含渐进披露 active_packs/extra_tool_names），
            # 委派防递归改由 BeforeToolHook 拦截，确保 tools 前缀与主循环字节一致
            raw_packs = ctx.active_packs
            raw_extra = ctx.extra_tool_names
            active_packs = (
                set(raw_packs)
                if isinstance(raw_packs, (list, set, tuple, frozenset)) and raw_packs
                else None
            )
            extra_names = (
                {str(n) for n in raw_extra if str(n)}
                if isinstance(raw_extra, (list, set, tuple, frozenset)) and raw_extra
                else set()
            )
            if active_packs is None and not extra_names:
                preserved = self._registry.list_tools(mode, ctx)
            else:
                preserved = []
                seen_names: set[str] = set()
                if active_packs is not None:
                    for item in self._registry.list_tools(mode, ctx, packs=active_packs):
                        if item.name not in seen_names:
                            preserved.append(item)
                            seen_names.add(item.name)
                if extra_names:
                    for item in self._registry.list_tools(mode, ctx):
                        if item.name in extra_names and item.name not in seen_names:
                            preserved.append(item)
                            seen_names.add(item.name)
            return preserved, (), "preserved_prefix"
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
            f"pack::{k}": DecisionQuestion(type="noul", instructions=f"完成以下子目标是否需要工具包 `{k}`（{desc}）？")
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
                summary=f"当前模式 {mode.name!r} 禁止委派子代理（allow_subagent=False）。",
                steps=0,
            )
        if parent_ctx.depth >= self.max_depth:
            return SubagentResult(
                ok=False,
                summary="子代理嵌套深度已达上限（max_depth=1），禁止继续向下委派。",
                steps=0,
            )

        # 兜底继承父轮取消探针，避免直接调用 SubagentRunner.run() 未显式传参时子代理失控
        eff_is_cancelled = is_cancelled if is_cancelled is not None else parent_ctx.is_cancelled_fn
        try:
            return await asyncio.wait_for(
                self._run_inner(
                    spec,
                    mode,
                    parent_ctx,
                    started=started,
                    parent_step_id=parent_step_id,
                    event_callback=event_callback,
                    is_cancelled=eff_is_cancelled,
                ),
                timeout=max(1.0, float(spec.timeout_sec)),
            )
        except asyncio.TimeoutError:
            return SubagentResult(
                ok=False,
                summary="子任务执行超时，请缩小查询范围或拆分子问题后重试。",
                steps=0,
                latency_ms=int((time.monotonic() - started) * 1000),
            )

    @staticmethod
    def _clone_isolated_dict(raw: Mapping[str, Any], *, drop_keys: frozenset[str] = frozenset()) -> dict[str, Any]:
        """浅拷贝映射并对其内可变 list/set/dict 容器独立克隆，防止子代理反向污染父级状态。"""
        cloned: dict[str, Any] = {}
        for k, v in raw.items():
            if k in drop_keys:
                continue
            if isinstance(v, list):
                cloned[k] = list(v)
            elif isinstance(v, set):
                cloned[k] = set(v)
            elif isinstance(v, dict):
                cloned[k] = dict(v)
            else:
                cloned[k] = v
        return cloned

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
        subagent_id = f"sub_{uuid.uuid4().hex[:8]}"
        child_ctx = AgentContext(
            user_id=parent_ctx.user_id,
            username=parent_ctx.username,
            mode=parent_ctx.mode,
            principal=parent_ctx.principal,
            conversation_uid=parent_ctx.conversation_uid,
            run_id=parent_ctx.run_id,
            llm=parent_ctx.llm,
            depth=parent_ctx.depth + 1,
            metadata=self._clone_isolated_dict(parent_ctx.metadata),
            extras=self._clone_isolated_dict(parent_ctx.extras),
            turn_id=f"{parent_ctx.turn_id}:{subagent_id}" if parent_ctx.turn_id else subagent_id,
            latest_user_text=parent_ctx.latest_user_text,
            active_mode=mode,
            active_packs=list(parent_ctx.active_packs) if parent_ctx.active_packs is not None else None,
            extra_tool_names=list(parent_ctx.extra_tool_names),
            dispatch_payload_store=parent_ctx.dispatch_payload_store,
            is_cancelled_fn=is_cancelled,
            parent_step_id=parent_step_id or parent_ctx.current_step_id or None,
            subagent_id=subagent_id,
            phase="subagent",
        )

        visible_specs, picked_packs, routing_mode = await self._select_tools(spec, mode, child_ctx)
        sub_slot = mode.model_slots.get("subagent", "chat.subagent")
        main_slot = mode.model_slots.get("main", "chat.main")
        chat_slots = child_ctx.llm.list_slots(kind="chat")
        if sub_slot not in chat_slots and main_slot in chat_slots:
            sub_slot = main_slot

        # 构造静态系统前缀与下沉至 user 尾部的动态指令块，保护 vLLM 前缀 KV 缓存复用
        user_suffix_blocks: list[str] = []
        if spec.static_system_prefix is not None and spec.static_system_prefix.strip():
            effective_system_prompt = spec.static_system_prefix
            if str(spec.system_prompt or "").strip():
                user_suffix_blocks.append(f"【子任务执行约束】\n{spec.system_prompt.strip()}")
        else:
            effective_system_prompt = spec.system_prompt
        for blk in spec.user_context_blocks:
            if str(blk or "").strip():
                user_suffix_blocks.append(str(blk).strip())

        effective_excluded = frozenset() if spec.preserve_tool_prefix else spec.delegate_tool_names
        turn_spec = TurnSpec(
            turn_input=TurnInput(
                message=f"子任务标题：{spec.title}\n子任务目标：{spec.goal}",
                mode=mode.name,
            ),
            mode=mode,
            system_prompt_override=effective_system_prompt,
            max_steps=max(1, spec.max_steps),
            default_slot=sub_slot,
            enable_thinking=spec.enable_thinking,
            locked_tools=visible_specs,
            excluded_tool_names=effective_excluded,
            is_subagent=True,
            stream_llm=False,
            allow_hitl=False,
            run_pre_turn_guards=False,
            run_turn_routers=False,
            run_pre_exit_gates=False,
            run_turn_finalizers=False,
            emit_run_started=True,
            budget_nudge_enabled=False,
            synthesis_prompt_override="子任务步数已达上限，请直接总结已取得的结果。",
            initial_user_suffix_blocks=tuple(user_suffix_blocks),
        )

        # 按单次子任务隔离构造 Hook 责任链（完整继承外部内核配置、ToolGraph、监听器与自定义协调器）
        run_collectors = (*self._artifact_collectors, *spec.artifact_collectors)
        needs_per_run_hooks = bool(
            (spec.preserve_tool_prefix and spec.delegate_tool_names) or run_collectors
        )
        base_kernel = self._kernel
        run_kernel = base_kernel
        if needs_per_run_hooks:
            per_run_pipeline = base_kernel.pipeline.clone()
            if spec.preserve_tool_prefix and spec.delegate_tool_names:
                per_run_pipeline.register(_SubagentRecursionGuardHook(spec.delegate_tool_names))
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
                        "[agent-core] SubagentArtifactCollector %s finalize 异常已隔离",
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
        )
        try:
            async for frame in run_kernel.stream_spec(turn_spec, child_ctx, is_cancelled=is_cancelled):
                await projector.handle_frame(frame)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return SubagentResult(
                ok=False,
                summary=f"子任务「{spec.title}」执行异常：{exc}",
                steps=projector.steps,
                routed_packs=picked_packs,
                routing_mode=routing_mode,
                latency_ms=int((time.monotonic() - started) * 1000),
                usage=projector.usage,
                error_code="SUBAGENT_EXCEPTION",
                artifacts=_collect_artifacts(),
            )

        collected_artifacts = _collect_artifacts()
        latency_ms = int((time.monotonic() - started) * 1000)
        if projector.finish_reason == "cancelled":
            return SubagentResult(
                ok=False,
                summary="子任务已按用户请求中止。",
                steps=projector.steps,
                routed_packs=picked_packs,
                routing_mode=routing_mode,
                latency_ms=latency_ms,
                usage=projector.usage,
                cancelled=True,
                error_code="SUBAGENT_CANCELLED",
                artifacts=collected_artifacts,
            )

        if projector.failed:
            err_msg = projector.error_message or "子任务执行失败"
            return SubagentResult(
                ok=False,
                summary=f"子任务「{spec.title}」执行异常：{err_msg}",
                steps=projector.steps,
                routed_packs=picked_packs,
                routing_mode=routing_mode,
                latency_ms=latency_ms,
                usage=projector.usage,
                error_code=projector.error_code or "SUBAGENT_ERROR",
                artifacts=collected_artifacts,
            )

        final_text = projector.final_text
        if not final_text:
            if projector.observations:
                final_text = (
                    f"子任务「{spec.title}」已完成 {projector.steps} 步取证，关键观测如下：\n"
                    + "\n".join(projector.observations[-5:])
                )
            else:
                final_text = f"子任务「{spec.title}」本轮暂未获取到有效结果，请缩小范围后重试。"

        return SubagentResult(
            ok=True,
            summary=final_text,
            steps=projector.steps,
            routed_packs=picked_packs,
            routing_mode=routing_mode,
            latency_ms=latency_ms,
            usage=projector.usage,
            artifacts=collected_artifacts,
        )


SubtaskCustomHandler = Callable[[str, str, dict[str, Any], ModeSpec, AgentContext], Awaitable[SubagentResult]]


class PolymorphicSubtaskDispatcher:
    """多态子任务调度器：按 `subagent_type` 路由到专用 `SubagentSpec` 模板或自定义异步处理函数。"""

    def __init__(self, runner: SubagentRunner) -> None:
        self._runner = runner
        self._specs: dict[str, SubagentSpec] = {}
        self._handlers: dict[str, SubtaskCustomHandler] = {}
        self._delegate_tool_names: set[str] = {"delegate_subtask", "dispatch_subtask"}

    def register_spec(self, subagent_type: str, spec: SubagentSpec) -> None:
        """注册指定类型的预设子代理模板。"""
        self._specs[subagent_type] = spec

    def register_handler(self, subagent_type: str, handler: SubtaskCustomHandler) -> None:
        """注册指定类型的自定义子任务执行器（可绕开通用 ReAct 子代理循环）。"""
        self._handlers[subagent_type] = handler

    async def dispatch(
        self,
        *,
        subagent_type: str,
        title: str,
        goal: str,
        mode: ModeSpec,
        ctx: AgentContext,
        payload: dict[str, Any] | None = None,
        parent_step_id: str = "",
        event_callback: SubagentEventCallback | None = None,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
    ) -> SubagentResult:
        if not mode.allow_subagent:
            return SubagentResult(
                ok=False,
                summary=f"当前模式 `{mode.name}` 禁用子代理调用。",
                steps=0,
                error_code="SUBAGENT_DISABLED",
            )
        if ctx.depth >= self._runner.max_depth:
            return SubagentResult(
                ok=False,
                summary=f"子代理嵌套深度已达上限（max_depth={self._runner.max_depth}），禁止继续向下委派。",
                steps=0,
                error_code="SUBAGENT_MAX_DEPTH",
            )
        if subagent_type in self._handlers:
            return await self._handlers[subagent_type](title, goal, dict(payload or {}), mode, ctx)
        tpl = self._specs.get(subagent_type)
        merged_delegates = frozenset(self._delegate_tool_names)
        spec = (
            SubagentSpec(
                title=title or tpl.title,
                goal=goal,
                system_prompt=tpl.system_prompt,
                max_steps=tpl.max_steps,
                pack_descriptions=tpl.pack_descriptions,
                core_packs=tpl.core_packs,
                delegate_tool_names=tpl.delegate_tool_names | merged_delegates,
                enable_thinking=tpl.enable_thinking,
                timeout_sec=tpl.timeout_sec,
                enable_decision_quality_guard=tpl.enable_decision_quality_guard,
                static_system_prefix=tpl.static_system_prefix,
                user_context_blocks=tpl.user_context_blocks,
                preserve_tool_prefix=tpl.preserve_tool_prefix,
                artifact_collectors=tpl.artifact_collectors,
            )
            if tpl is not None
            else SubagentSpec(
                title=title or subagent_type,
                goal=goal,
                delegate_tool_names=merged_delegates,
            )
        )
        return await self._runner.run(
            spec,
            mode,
            ctx,
            parent_step_id=parent_step_id,
            event_callback=event_callback,
            is_cancelled=is_cancelled if is_cancelled is not None else ctx.is_cancelled_fn,
        )

    def build_tool(
        self,
        modes: dict[str, ModeSpec],
        *,
        name: str = "dispatch_subtask",
        pack: str = "core",
    ) -> ToolSpec:
        """生成面向大模型暴露的多态子任务委派工具。"""
        dispatcher = self
        self._delegate_tool_names.add(name)

        @local_tool(
            name=name,
            description="按 subagent_type 将复杂专项子任务路由至对应子代理或专职执行器处理。",
            parameters_schema={
                "type": "object",
                "properties": {
                    "subagent_type": {"type": "string", "description": "子任务类型标识"},
                    "title": {"type": "string", "description": "子任务简短标题"},
                    "goal": {"type": "string", "description": "需要子任务完成的明确目标"},
                    "payload": {"type": "object", "description": "可选附加结构化参数"},
                },
                "required": ["subagent_type", "goal"],
            },
            risk_level=ToolRiskLevel.READ,
            pack=pack,
            stage="子代理调度",
            title="多态子任务调度",
        )
        async def _dispatch_tool(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
            st = str(args.get("subagent_type") or "general")
            title = str(args.get("title") or st)
            goal = str(args.get("goal") or "")
            raw_pl = args.get("payload")
            pl = dict(raw_pl) if isinstance(raw_pl, dict) else {}
            mode_spec = modes.get(ctx.mode)
            if mode_spec is None:
                return ToolResult(
                    ok=False,
                    error_code="UNKNOWN_MODE",
                    error_message=f"未知运行模式: {ctx.mode!r}",
                )
            res = await dispatcher.dispatch(
                subagent_type=st,
                title=title,
                goal=goal,
                mode=mode_spec,
                ctx=ctx,
                payload=pl,
                parent_step_id=ctx.current_step_id,
                event_callback=ctx.emit_event,
                is_cancelled=ctx.is_cancelled_fn,
            )
            return ToolResult(
                ok=res.ok,
                text=res.summary,
                error_code=None if res.ok else (res.error_code or "SUBAGENT_FAILED"),
                error_message=None if res.ok else (res.summary or "子代理执行失败"),
                data={
                    "subagentType": st,
                    "steps": res.steps,
                    "routedPacks": list(res.routed_packs),
                    "routingMode": res.routing_mode,
                    "usage": dict(res.usage),
                    "artifacts": dict(res.artifacts),
                },
            )

        return _dispatch_tool
