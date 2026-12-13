"""深度=1 受控 Subagent 并行分治执行器（支持 System 1 工具包瘦身与实时事件透传）。"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from tidaltolabs.agent_llm import ChatOptions, DecisionQuestion, LlmContentBlock, LlmMessage

from tidaltolabs.agent_core.compaction import ContextGovernance, estimate_messages_tokens
from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest, ToolResult
from tidaltolabs.agent_core.engine import (
    StepLlmDirective,
    StepOptionsContext,
    StepOptionsResolver,
    StepPresentationResolver,
    compose_tool_observation,
    normalize_tool_args,
)
from tidaltolabs.agent_core.hooks import (
    DecisionPipeline,
    ToolPauseHitl,
    ToolShortCircuitErr,
    ToolShortCircuitOk,
)
from tidaltolabs.agent_core.output_guard import OutputRetryPolicy, OutputSurfaceGuard
from tidaltolabs.agent_core.policy import ModeSpec, ToolRiskLevel
from tidaltolabs.agent_core.tools import ToolRegistry, ToolSpec, local_tool

SubagentEventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]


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


class SubagentRunner:
    """深度硬锁定为 1 的隔离 Subagent 执行引擎。"""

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
    ) -> None:
        self._registry = registry
        self._compaction = compaction or ContextGovernance()
        self._pipeline = pipeline
        self._retry_policy = retry_policy or OutputRetryPolicy(max_retries=1)
        self._surface_guard = surface_guard or OutputSurfaceGuard()
        self._step_options_resolver = step_options_resolver
        self._step_presentation_resolver = step_presentation_resolver

    async def _resolve_step_llm(
        self,
        *,
        step: int,
        is_synthesis: bool,
        messages: list[LlmMessage],
        usage_totals: dict[str, int],
        executed_tool_calls: int,
        base_enable_thinking: bool,
        mode: ModeSpec,
        ctx: AgentContext,
        default_slot: str,
    ) -> tuple[Any, ChatOptions]:
        if self._step_options_resolver is not None:
            step_ctx = StepOptionsContext(
                step=step,
                is_synthesis=is_synthesis,
                estimated_tokens=estimate_messages_tokens(messages),
                total_prompt_tokens=usage_totals["prompt_tokens"],
                total_completion_tokens=usage_totals["completion_tokens"],
                total_cached_tokens=usage_totals["cached_tokens"],
                executed_tool_steps=executed_tool_calls,
                base_enable_thinking=base_enable_thinking,
            )
            resolved = self._step_options_resolver(step_ctx, mode, ctx)
            if inspect.isawaitable(resolved):
                resolved = await resolved
            if isinstance(resolved, StepLlmDirective):
                return ctx.llm.chat(resolved.slot or default_slot), resolved.options
            return ctx.llm.chat(default_slot), resolved
        return ctx.llm.chat(default_slot), ChatOptions(enable_thinking=base_enable_thinking)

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
        if parent_ctx.depth >= self.max_depth:
            return SubagentResult(
                ok=False,
                summary="子代理嵌套深度已达上限（max_depth=1），禁止继续向下委派。",
                steps=0,
            )

        try:
            return await asyncio.wait_for(
                self._run_inner(
                    spec,
                    mode,
                    parent_ctx,
                    started=started,
                    parent_step_id=parent_step_id,
                    event_callback=event_callback,
                    is_cancelled=is_cancelled,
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
            metadata=dict(parent_ctx.metadata),
            extras=parent_ctx.extras,
            parent_step_id=parent_step_id or parent_ctx.current_step_id or None,
            subagent_id=subagent_id,
            phase="subagent",
        )

        visible_specs, picked_packs, routing_mode = await self._select_tools(spec, mode, child_ctx)
        tools_schema = self._registry.to_openai_tools(visible_specs)
        sub_slot = mode.model_slots.get("subagent", "chat.subagent")
        main_slot = mode.model_slots.get("main", "chat.main")
        if sub_slot not in child_ctx.llm.config.slots and main_slot in child_ctx.llm.config.slots:
            sub_slot = main_slot

        messages: list[LlmMessage] = [
            LlmMessage.text("system", spec.system_prompt),
            LlmMessage.text("user", f"子任务标题：{spec.title}\n子任务目标：{spec.goal}"),
        ]

        usage_totals: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
        }

        def _acc_usage(resp_obj: Any) -> None:
            u = getattr(resp_obj, "usage", None)
            if u is None:
                return
            p = int(getattr(u, "prompt_tokens", 0) or 0)
            c = int(getattr(u, "completion_tokens", 0) or 0)
            ca = int(getattr(u, "cached_tokens", 0) or 0)
            usage_totals["prompt_tokens"] += p
            usage_totals["completion_tokens"] += c
            usage_totals["total_tokens"] += p + c
            usage_totals["cached_tokens"] += ca

        steps = 0
        executed_tool_calls = 0
        malformed_retries = 0
        step_observations: list[str] = []
        final_text = ""
        for step_idx in range(1, max(1, spec.max_steps) + 1):
            if is_cancelled is not None and await is_cancelled():
                return SubagentResult(
                    ok=False,
                    summary="子任务已按用户请求中止。",
                    steps=steps,
                    routed_packs=picked_packs,
                    routing_mode=routing_mode,
                    latency_ms=int((time.monotonic() - started) * 1000),
                    usage=usage_totals,
                    cancelled=True,
                )

            steps = step_idx
            messages, _ = self._compaction.maybe_micro_compact(messages)
            messages, _ = self._compaction.enforce_overflow_guard(messages, ensure_pairing=True)

            step_chat, step_opts = await self._resolve_step_llm(
                step=step_idx,
                is_synthesis=False,
                messages=messages,
                usage_totals=usage_totals,
                executed_tool_calls=executed_tool_calls,
                base_enable_thinking=spec.enable_thinking,
                mode=mode,
                ctx=child_ctx,
                default_slot=sub_slot,
            )
            resp = await step_chat.complete(
                messages,
                tools=tools_schema,
                options=step_opts,
            )
            _acc_usage(resp)

            if not resp.tool_calls:
                cand_text = resp.content.strip()
                inspection = self._retry_policy.inspect_draft(cand_text)
                if inspection.is_malformed_draft:
                    if self._retry_policy.should_retry(
                        inspection,
                        retry_count=malformed_retries,
                        has_remaining_step_budget=(step_idx < max(1, spec.max_steps)),
                    ):
                        malformed_retries += 1
                        messages.append(
                            LlmMessage.text(
                                "user",
                                self._retry_policy.build_retry_instruction(
                                    inspection,
                                    executed_tool_steps=executed_tool_calls,
                                ),
                            )
                        )
                        continue
                    final_text = ""
                else:
                    final_text = cand_text
                break

            executed_tool_calls += len(resp.tool_calls)

            tc_blocks = tuple(
                LlmContentBlock(type="tool_call", call_id=tc.id, name=tc.name, arguments=tc.arguments)
                for tc in resp.tool_calls
            )
            messages.append(LlmMessage(role="assistant", blocks=tc_blocks))

            for tc_idx, tc in enumerate(resp.tool_calls, start=1):
                if is_cancelled is not None and await is_cancelled():
                    return SubagentResult(
                        ok=False,
                        summary="子任务已按用户请求中止。",
                        steps=steps,
                        routed_packs=picked_packs,
                        routing_mode=routing_mode,
                        latency_ms=int((time.monotonic() - started) * 1000),
                        usage=usage_totals,
                        cancelled=True,
                    )

                step_id = f"{subagent_id}_s{step_idx}_{tc_idx}"
                tool_spec = self._registry.get(tc.name)
                norm_args = normalize_tool_args(tc.arguments)
                call_req = ToolCallRequest(call_id=tc.id, name=tc.name, arguments=norm_args)
                pres = (
                    self._step_presentation_resolver(call_req, tool_spec, mode, child_ctx)
                    if self._step_presentation_resolver is not None
                    else None
                )
                step_title = pres.title if pres and pres.title else f"执行 {tc.name}"
                t_tool_start = time.monotonic()
                if event_callback is not None:
                    start_ev: dict[str, Any] = {
                        "parentStepId": parent_step_id or "subagent",
                        "subagentId": subagent_id,
                        "subagentTitle": spec.title,
                        "stepId": step_id,
                        "status": "running",
                        "title": step_title,
                        "toolName": tc.name,
                    }
                    if pres is not None and pres.args_summary is not None:
                        start_ev["argsSummary"] = pres.args_summary
                    await event_callback("subagent_step", start_ev)
                eff_args = norm_args
                res: ToolResult | None = None
                obs = ""
                if self._pipeline is not None:
                    before_v = await self._pipeline.run_before_tool(call_req, tool_spec, mode, child_ctx)
                    if isinstance(before_v, ToolPauseHitl):
                        res = ToolResult(
                            ok=False,
                            error_code="SUBAGENT_HITL_BLOCKED",
                            error_message="子代理内部禁止触发交互阻断审批",
                        )
                    elif isinstance(before_v, ToolShortCircuitOk):
                        res = ToolResult(ok=True, text=before_v.observation)
                    elif isinstance(before_v, ToolShortCircuitErr):
                        res = ToolResult(ok=False, error_code=before_v.error_code, error_message=before_v.hint)
                    elif before_v.override_args is not None:
                        eff_args = before_v.override_args

                if res is None:
                    res = await self._registry.dispatch(
                        tc.name,
                        eff_args,
                        mode,
                        child_ctx,
                        excluded_names=spec.delegate_tool_names,
                    )
                if self._pipeline is not None:
                    after_v = await self._pipeline.run_after_tool(
                        ToolCallRequest(call_id=tc.id, name=tc.name, arguments=eff_args, scope_key=res.scope_key),
                        res,
                        tool_spec,
                        mode,
                        child_ctx,
                    )
                    base_obs = (
                        after_v.observation_text if res.ok else (res.error_message or after_v.observation_text)
                    )
                    raw_obs = compose_tool_observation(base_obs, after_v.guidance_note)
                else:
                    raw_obs = res.text if res.ok else (res.error_message or f"error:{res.error_code}")
                obs = self._compaction.compact_tool_output(raw_obs or f"error:{res.error_code}")
                step_observations.append(f"- {tc.name}: {obs.replace(chr(10), ' ')[:200]}")
                if event_callback is not None:
                    end_ev: dict[str, Any] = {
                        "parentStepId": parent_step_id or "subagent",
                        "subagentId": subagent_id,
                        "subagentTitle": spec.title,
                        "stepId": step_id,
                        "status": "ok" if res.ok else "error",
                        "title": pres.title if pres and pres.title else f"完成 {tc.name}",
                        "summary": obs[:120],
                        "toolName": tc.name,
                        "latencyMs": int((time.monotonic() - t_tool_start) * 1000),
                        "ok": res.ok,
                    }
                    if not res.ok and res.error_code:
                        end_ev["errorCode"] = res.error_code
                    if pres is not None and pres.args_summary is not None:
                        end_ev["argsSummary"] = pres.args_summary
                    await event_callback("subagent_step", end_ev)
                messages.append(
                    LlmMessage(
                        role="tool",
                        blocks=(
                            LlmContentBlock(
                                type="tool_result",
                                call_id=tc.id,
                                name=tc.name,
                                content=obs,
                                is_error=not res.ok,
                            ),
                        ),
                    )
                )
        else:
            try:
                synth_chat, synth_opts = await self._resolve_step_llm(
                    step=steps,
                    is_synthesis=True,
                    messages=messages,
                    usage_totals=usage_totals,
                    executed_tool_calls=executed_tool_calls,
                    base_enable_thinking=False,
                    mode=mode,
                    ctx=child_ctx,
                    default_slot=sub_slot,
                )
                fallback = await synth_chat.complete(
                    messages + [LlmMessage.text("user", "子任务步数已达上限，请直接总结已取得的结果。")],
                    tools=(),
                    options=synth_opts,
                )
                _acc_usage(fallback)
                final_text = fallback.content.strip()
            except Exception:
                final_text = ""

        if self._retry_policy.inspect_draft(final_text).is_malformed_draft:
            final_text = ""
        elif final_text:
            final_text = self._surface_guard.clean(final_text, mode=mode.name)

        if not final_text:
            if step_observations:
                final_text = (
                    f"子任务「{spec.title}」已完成 {steps} 步取证，关键观测如下：\n"
                    + "\n".join(step_observations[-5:])
                )
            else:
                final_text = f"子任务「{spec.title}」本轮暂未获取到有效结果，请缩小范围后重试。"

        return SubagentResult(
            ok=True,
            summary=final_text or json.dumps({"note": "子任务未返回文本结论"}, ensure_ascii=False),
            steps=steps,
            routed_packs=picked_packs,
            routing_mode=routing_mode,
            latency_ms=int((time.monotonic() - started) * 1000),
            usage=usage_totals,
        )


SubtaskCustomHandler = Callable[[str, str, dict[str, Any], ModeSpec, AgentContext], Awaitable[SubagentResult]]


class PolymorphicSubtaskDispatcher:
    """多态子任务调度器：按 `subagent_type` 路由到专用 `SubagentSpec` 模板或自定义异步处理函数。"""

    def __init__(self, runner: SubagentRunner) -> None:
        self._runner = runner
        self._specs: dict[str, SubagentSpec] = {}
        self._handlers: dict[str, SubtaskCustomHandler] = {}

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
    ) -> SubagentResult:
        if subagent_type in self._handlers:
            return await self._handlers[subagent_type](title, goal, dict(payload or {}), mode, ctx)
        tpl = self._specs.get(subagent_type)
        spec = (
            SubagentSpec(
                title=title or tpl.title,
                goal=goal,
                system_prompt=tpl.system_prompt,
                max_steps=tpl.max_steps,
                pack_descriptions=tpl.pack_descriptions,
                core_packs=tpl.core_packs,
                delegate_tool_names=tpl.delegate_tool_names,
                enable_thinking=tpl.enable_thinking,
                timeout_sec=tpl.timeout_sec,
                enable_decision_quality_guard=tpl.enable_decision_quality_guard,
            )
            if tpl is not None
            else SubagentSpec(title=title or subagent_type, goal=goal)
        )
        return await self._runner.run(
            spec,
            mode,
            ctx,
            parent_step_id=parent_step_id,
            event_callback=event_callback,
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
            mode_spec = modes[ctx.mode]
            res = await dispatcher.dispatch(
                subagent_type=st,
                title=title,
                goal=goal,
                mode=mode_spec,
                ctx=ctx,
                payload=pl,
                parent_step_id=ctx.current_step_id,
                event_callback=ctx.emit_event,
            )
            return ToolResult(
                ok=res.ok,
                text=res.summary,
                data={
                    "subagentType": st,
                    "steps": res.steps,
                    "routedPacks": list(res.routed_packs),
                    "routingMode": res.routing_mode,
                    "usage": dict(res.usage),
                },
            )

        return _dispatch_tool
