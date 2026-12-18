"""表驱动水平触发阶段处理器（PhaseHandler）：将 ReconcileLoopKernel 状态跃迁与业务执行完全解耦。"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from tidaltolabs.agent_llm import LlmContentBlock, LlmMessage, TokenUsage
from tidaltolabs.agent_protocol import (
    AsyncTaskCreatedPayload,
    ChartArtifactPayload,
    CustomArtifactPayload,
    SseEventFrame,
    TurnPhase,
    build_sse_frame,
    validate_transition,
)

from tidaltolabs.agent_core.compaction import estimate_messages_tokens
from tidaltolabs.agent_core.context import HitlResolution
from tidaltolabs.agent_core.hooks import (
    ExitAccept,
    ExitForceContinue,
    GuardAllow,
    GuardRefuse,
    GuardSuggestMode,
    RouteContinue,
    RouteDirectAnswer,
    RouteDispatchAsync,
    RouteHitlPause,
    TurnSummary,
)
from tidaltolabs.agent_core.output_guard import OutputSurfaceGuard, StructuredFallbackBuilder
from tidaltolabs.agent_core.tool_batch import (
    ToolBatchExecutor,
    ToolBatchOutcome,
    make_queue_sink,
    normalize_tool_args,
)

if TYPE_CHECKING:
    from tidaltolabs.agent_core.kernel import (
        BeforeStepCallback,
        OnStepPersistedCallback,
        ReconcileLoopKernel,
        TurnState,
    )


@dataclass
class TurnRunContext:
    """单轮状态机在各 `PhaseHandler` 间共享的运行时调度上下文。"""

    kernel: ReconcileLoopKernel
    state: TurnState
    turn_started: float
    main_slot: str
    max_steps: int
    batch_executor: ToolBatchExecutor
    is_cancelled_fn: Callable[[], Awaitable[bool]] | None = None
    before_step_fn: BeforeStepCallback | None = None
    on_step_persisted_fn: OnStepPersistedCallback | None = None
    seq: int = 0
    enriched_signals: dict[str, Any] = field(default_factory=dict)
    user_directives: list[str] = field(default_factory=list)
    guard_system_prefix_append: str | None = None
    persist_final_answer: bool = True
    empty_retry_count: int = 0
    exit_nudge_count: int = 0
    malformed_retry_count: int = 0
    cached_step_llm: tuple[int, int, bool, Any, Any, str] | None = None

    def next_frame(self, event_name: str, payload: dict[str, Any]) -> SseEventFrame:
        """分配单调递增 seq、构造强类型 SSE 帧并统一登记已签发图表与交付物标识。"""
        self.seq += 1
        frame = build_sse_frame(self.seq, event_name, payload)
        if isinstance(frame.payload, ChartArtifactPayload) and frame.payload.chart_id:
            self.state.ctx.emitted_chart_ids.add(frame.payload.chart_id)
        elif isinstance(frame.payload, CustomArtifactPayload) and frame.payload.artifact_id:
            self.state.ctx.emitted_artifact_ids.add(frame.payload.artifact_id)
            if frame.payload.artifact_type:
                self.state.ctx.emitted_artifact_ids.add(f"{frame.payload.artifact_type}:{frame.payload.artifact_id}")
        elif isinstance(frame.payload, AsyncTaskCreatedPayload) and frame.payload.task_uid:
            self.state.ctx.emitted_task_uids.add(frame.payload.task_uid)
        return frame

    async def is_cancelled(self) -> bool:
        """检查当前轮次是否已被外部取消。"""
        if self.is_cancelled_fn is not None:
            return bool(await self.is_cancelled_fn())
        return await self.state.ctx.is_cancelled()

    async def persist(self, msgs: Sequence[LlmMessage], kind: str) -> None:
        """触发宿主步级消息持久化回调。"""
        if self.on_step_persisted_fn is not None and msgs:
            await self.on_step_persisted_fn(msgs, kind)

    async def transition(
        self,
        next_phase: TurnPhase,
        *,
        reason: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> SseEventFrame | None:
        """校验合法跃迁、通知监听器，并实时生成第 19 类 `phase_changed` SSE 帧。"""
        rec = await self.kernel._transition(self.state, next_phase, reason=reason, metadata=metadata)
        if rec is None:
            return None
        payload: dict[str, Any] = {
            "fromPhase": rec.from_phase,
            "toPhase": rec.to_phase,
            "step": rec.step,
            "reason": rec.reason,
            "isSubagent": self.state.spec.is_subagent,
        }
        if self.state.ctx.subagent_id:
            payload["subagentId"] = self.state.ctx.subagent_id
        if rec.timestamp_ms is not None:
            payload["timestampMs"] = rec.timestamp_ms
        if rec.metadata:
            payload["metadata"] = dict(rec.metadata)
        return self.next_frame("phase_changed", payload)

    def usage_dict(self) -> dict[str, int]:
        """汇总本轮累计 Token 用量字典。"""
        return {
            "promptTokens": self.state.total_prompt_tokens,
            "completionTokens": self.state.total_completion_tokens,
            "totalTokens": self.state.total_prompt_tokens + self.state.total_completion_tokens,
            "cachedTokens": self.state.total_cached_tokens,
        }

    async def iter_with_sink(
        self,
        coro: Awaitable[Any],
        result_box: list[Any],
    ) -> AsyncIterator[SseEventFrame]:
        """在协程执行期间挂载队列 sink 实时吐出自定义事件帧。"""
        ctx = self.state.ctx
        stage_q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
        prev_sink = ctx.event_sink
        ctx.event_sink = make_queue_sink(stage_q)

        async def _runner() -> Any:
            try:
                return await coro
            finally:
                await stage_q.put(None)

        task = asyncio.create_task(_runner())
        try:
            while True:
                item = await stage_q.get()
                if item is None:
                    break
                yield self.next_frame(item[0], item[1])
            result_box.append(await task)
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task
            ctx.event_sink = prev_sink

    async def emit_finalizers_and_done(
        self,
        *,
        finish_reason: str,
        final_text: str,
        usage: dict[str, int],
        total_steps: int,
        telemetry: Mapping[str, Any] | None,
        reason_detail: str | None = None,
        persist_final_answer: bool = True,
        terminal_phase: TurnPhase = "done",
    ) -> AsyncIterator[SseEventFrame]:
        """执行 `TurnFinalizeHook`、持久化终稿、跃迁至最终终态并发射 `phase_changed` 与 `done`。"""
        spec = self.state.spec
        mode = self.state.mode
        ctx = self.state.ctx
        eff_final_text = final_text
        eff_telemetry = dict(telemetry or {})
        extra_done: dict[str, Any] = {}
        tripped_scopes = sorted(ctx.working_memory.tripped_scopes)
        if tripped_scopes:
            eff_telemetry.setdefault("breakerTrippedScopes", tripped_scopes)
        if self.state.active_llm_slot:
            eff_telemetry.setdefault("modelSlot", self.state.active_llm_slot)
        if self.state.active_provider_id:
            eff_telemetry.setdefault("providerId", self.state.active_provider_id)
        eff_telemetry.setdefault("llmCalls", self.state.llm_calls)

        if spec.run_turn_finalizers and self.kernel._pipeline.turn_finalizers:
            preview_transitions = [t.model_dump(by_alias=True, mode="json") for t in self.state.transitions]
            if self.state.phase != terminal_phase:
                preview_transitions.append(
                    {
                        "fromPhase": self.state.phase,
                        "toPhase": terminal_phase,
                        "step": self.state.step,
                        "reason": "turn_cancelled" if terminal_phase == "cancelled" else finish_reason,
                        "timestampMs": int(time.time() * 1000),
                    }
                )
            fin_telemetry = dict(eff_telemetry)
            fin_telemetry["phase"] = terminal_phase
            fin_telemetry["transitions"] = preview_transitions
            if self.state.compacted_layers:
                fin_telemetry.setdefault("compactedLayers", list(self.state.compacted_layers))
            summary = TurnSummary(
                final_text=final_text,
                finish_reason=finish_reason,
                usage=dict(usage),
                total_steps=total_steps,
                total_ms=int((time.monotonic() - self.turn_started) * 1000),
                executed_tool_steps=self.state.executed_tool_steps,
                telemetry=fin_telemetry,
                reason_detail=reason_detail,
                phase=terminal_phase,
                transitions=tuple(preview_transitions),
                compacted_layers=tuple(self.state.compacted_layers),
            )
            fin_box: list[Any] = []
            async for ev_frame in self.iter_with_sink(
                self.kernel._pipeline.run_turn_finalizers(summary, spec.turn_input, mode, ctx),
                fin_box,
            ):
                yield ev_frame
            fin_out = fin_box[0]
            if fin_out.terminal_phase_override is not None:
                validate_transition(self.state.phase, fin_out.terminal_phase_override)
                terminal_phase = fin_out.terminal_phase_override
            if fin_out.final_text_override is not None and fin_out.final_text_override != final_text:
                eff_final_text = fin_out.final_text_override
                if fin_out.emit_override_delta:
                    if final_text:
                        yield self.next_frame("content_reset", {"reason": "turn_finalize_override"})
                    if eff_final_text:
                        yield self.next_frame("content_delta", {"delta": eff_final_text})
            for extra_ev in fin_out.extra_events:
                ev_type = str(extra_ev.get("event") or "custom_artifact")
                ev_payload = dict(extra_ev.get("data") or extra_ev)
                if ev_type == "async_task_created":
                    raw_uid = str(ev_payload.get("taskUid") or "").strip()
                    if raw_uid and raw_uid in ctx.emitted_task_uids:
                        continue
                yield self.next_frame(ev_type, ev_payload)
            if fin_out.telemetry_patch:
                eff_telemetry.update(fin_out.telemetry_patch)
            if fin_out.extra_done_fields:
                extra_done.update(fin_out.extra_done_fields)

        if persist_final_answer and eff_final_text:
            await self.persist([LlmMessage.text("assistant", eff_final_text)], "final_answer")

        if self.state.phase != terminal_phase:
            transition_reason = (
                "turn_cancelled"
                if terminal_phase == "cancelled"
                else ("hitl_paused" if terminal_phase == "parked_hitl" and finish_reason == "stop" else finish_reason)
            )
            p_frame = await self.transition(
                terminal_phase,
                reason=transition_reason,
            )
            if p_frame is not None:
                yield p_frame

        eff_telemetry["phase"] = self.state.phase
        eff_telemetry["transitions"] = [
            t.model_dump(by_alias=True, mode="json") for t in self.state.transitions
        ]
        if self.state.compacted_layers:
            eff_telemetry.setdefault("compactedLayers", list(self.state.compacted_layers))

        done_payload: dict[str, Any] = {
            **extra_done,
            "finishReason": finish_reason,
            "usage": usage,
            "telemetry": eff_telemetry,
            "totalMs": int((time.monotonic() - self.turn_started) * 1000),
            "totalSteps": total_steps,
        }
        if reason_detail:
            done_payload["reasonDetail"] = reason_detail
        yield self.next_frame("done", done_payload)


class PhaseHandler(Protocol):
    """真 LT 状态机单阶段处理器契约。"""

    phase: TurnPhase

    def handle(self, run: TurnRunContext) -> AsyncIterator[SseEventFrame]: ...


class IngressPhaseHandler:
    """入站准入阶段（`ingress`）：模式权限检查、`run_started` 发射与 `PreTurnGuardHook` 评估。"""

    phase: TurnPhase = "ingress"

    async def handle(self, run: TurnRunContext) -> AsyncIterator[SseEventFrame]:
        state = run.state
        spec = state.spec
        mode = state.mode
        ctx = state.ctx
        turn = spec.turn_input

        if not spec.is_subagent:
            mode.access_policy.check_mode_access(mode.name, ctx.principal)

        if spec.emit_run_started:
            started_payload: dict[str, Any] = {
                "runId": ctx.run_id,
                "conversationUid": ctx.conversation_uid,
                "mode": mode.name,
            }
            if not spec.is_subagent and run.kernel._cfg.run_started_extra_builder is not None:
                extra_started = run.kernel._cfg.run_started_extra_builder(turn, mode, ctx)
                if inspect.isawaitable(extra_started):
                    extra_started = await extra_started
                if extra_started:
                    merged_started = dict(extra_started)
                    merged_started.update(started_payload)
                    started_payload = merged_started
            yield run.next_frame("run_started", started_payload)

        if spec.run_pre_turn_guards:
            guard_box: list[Any] = []
            async for ev_frame in run.iter_with_sink(
                run.kernel._pipeline.run_pre_turn_guards(turn, mode, ctx),
                guard_box,
            ):
                yield ev_frame
            guard_verdict = guard_box[0]
            if isinstance(guard_verdict, GuardRefuse):
                yield run.next_frame("content_delta", {"delta": guard_verdict.message})
                state.terminal_reason = "refused"
                state.draft_text = guard_verdict.message
                run.persist_final_answer = False
                run.enriched_signals.update(guard_verdict.enriched_signals)
                run.enriched_signals["guardVerdict"] = "refuse"
                run.enriched_signals["errorCode"] = guard_verdict.error_code
                f = await run.transition("finalize", reason="guard_refused")
                if f is not None:
                    yield f
                return
            if isinstance(guard_verdict, GuardSuggestMode):
                yield run.next_frame("content_delta", {"delta": guard_verdict.message})
                state.terminal_reason = "refused"
                state.draft_text = guard_verdict.message
                run.persist_final_answer = False
                run.enriched_signals.update(guard_verdict.enriched_signals)
                run.enriched_signals["guardVerdict"] = "suggest_mode"
                run.enriched_signals["suggestedMode"] = guard_verdict.target_mode
                f = await run.transition("finalize", reason="guard_suggest_mode")
                if f is not None:
                    yield f
                return
            assert isinstance(guard_verdict, GuardAllow)
            run.enriched_signals.update(guard_verdict.enriched_signals)
            run.enriched_signals.setdefault("guardVerdict", "allow")
            if isinstance(guard_verdict.system_prefix_append, str) and guard_verdict.system_prefix_append.strip():
                run.guard_system_prefix_append = guard_verdict.system_prefix_append.strip()

        f = await run.transition("route", reason="turn_routing")
        if f is not None:
            yield f


class RoutePhaseHandler:
    """路由阶段（`route`）：执行 `TurnRouterHook`（直答/HITL/异步派发/进主循环）并初始化前置不变序列。"""

    phase: TurnPhase = "route"

    async def handle(self, run: TurnRunContext) -> AsyncIterator[SseEventFrame]:
        state = run.state
        spec = state.spec
        mode = state.mode
        ctx = state.ctx
        turn = spec.turn_input

        if spec.run_turn_routers:
            route_box: list[Any] = []
            async for ev_frame in run.iter_with_sink(
                run.kernel._pipeline.run_turn_routers(turn, mode, ctx),
                route_box,
            ):
                yield ev_frame
            route_verdict = route_box[0]

            if isinstance(route_verdict, RouteDirectAnswer):
                for art in route_verdict.artifacts:
                    ev_name = str(art.get("event") or "chart")
                    ev_data = dict(art.get("data") or art)
                    yield run.next_frame(ev_name, ev_data)
                yield run.next_frame("content_delta", {"delta": route_verdict.content})
                state.terminal_reason = "stop"
                state.draft_text = route_verdict.content
                run.persist_final_answer = True
                run.enriched_signals["fastLaneRoute"] = "direct_answer"
                f = await run.transition("finalize", reason="route_direct_answer")
                if f is not None:
                    yield f
                return

            if isinstance(route_verdict, RouteHitlPause):
                if not spec.allow_hitl:
                    refuse_msg = "当前运行模式禁用交互确认，请明确指示后重试。"
                    yield run.next_frame("content_delta", {"delta": refuse_msg})
                    state.terminal_reason = "refused"
                    state.draft_text = refuse_msg
                    run.persist_final_answer = False
                    run.enriched_signals["guardVerdict"] = "refuse"
                    run.enriched_signals["errorCode"] = "HITL_DISABLED"
                    f = await run.transition("finalize", reason="hitl_disabled_refused")
                    if f is not None:
                        yield f
                    return
                state.pending_hitl = route_verdict.request
                state.terminal_reason = "hitl_paused"
                state.draft_text = ""
                run.persist_final_answer = False
                yield run.next_frame(
                    "hitl_request",
                    route_verdict.request.model_dump(by_alias=True, exclude_none=True),
                )
                f = await run.transition("finalize", reason="hitl_paused")
                if f is not None:
                    yield f
                return

            if isinstance(route_verdict, RouteDispatchAsync):
                task_uid = str(route_verdict.payload.get("taskUid") or f"tsk_{uuid.uuid4().hex[:10]}")
                public_summary = (
                    dict(route_verdict.summary_payload)
                    if route_verdict.summary_payload is not None
                    else dict(route_verdict.payload)
                )
                # 将完整执行载荷（可含受保护内部字段）暂存于标准化 DispatchPayloadStore，绝不经 SSE 明文外泄
                if ctx.dispatch_payload_store is not None:
                    await ctx.dispatch_payload_store.stash(task_uid, dict(route_verdict.payload))

                yield run.next_frame(
                    "async_task_created",
                    {
                        "taskUid": task_uid,
                        "taskType": route_verdict.task_kind,
                        "title": str(
                            public_summary.get("title")
                            or route_verdict.payload.get("title")
                            or route_verdict.task_kind
                        ),
                        "status": "queued",
                        "summaryPayload": public_summary,
                    },
                )
                yield run.next_frame("content_delta", {"delta": route_verdict.immediate_reply})
                state.terminal_reason = "stop"
                state.draft_text = route_verdict.immediate_reply
                run.persist_final_answer = True
                run.enriched_signals["fastLaneRoute"] = f"dispatch_async:{route_verdict.task_kind}"
                f = await run.transition("finalize", reason="route_dispatch_async")
                if f is not None:
                    yield f
                return

            if isinstance(route_verdict, RouteContinue):
                if route_verdict.candidate_hints:
                    state.route_hints = dict(route_verdict.candidate_hints)
                    if "initial_packs" in state.route_hints and state.active_packs is None:
                        state.active_packs = list(state.route_hints["initial_packs"])
                if route_verdict.user_directives:
                    run.user_directives = list(route_verdict.user_directives)

        # 系统提示词优先级：TurnSpec 显式覆盖 > ctx.metadata["system_prefix_override"] > ModeSpec 默认解析；
        # 最后依次拼接 PreTurnGuardHook 通过 GuardAllow.system_prefix_append 追加的上下文片段
        raw_meta_prefix = ctx.metadata.get("system_prefix_override")
        meta_prefix_override = (
            raw_meta_prefix if isinstance(raw_meta_prefix, str) and raw_meta_prefix.strip() else None
        )
        system_prefix = (
            spec.system_prompt_override
            if spec.system_prompt_override is not None
            else (meta_prefix_override if meta_prefix_override is not None else mode.resolve_system_prompt(ctx))
        )
        if run.guard_system_prefix_append:
            system_prefix = (
                f"{system_prefix}\n\n{run.guard_system_prefix_append}"
                if system_prefix
                else run.guard_system_prefix_append
            )
        suffix_blocks = [
            *(b for b in spec.initial_user_suffix_blocks if str(b or "").strip()),
            *run.user_directives,
        ]
        if turn.hitl_resolution is not None:
            h_res: HitlResolution = turn.hitl_resolution
            parts = [
                f"[系统 HITL 交互确认回执] request_id={h_res.request_id}",
                f"action={h_res.action}",
                f"approved={h_res.approved}",
            ]
            if h_res.selected_option_id:
                parts.append(f"selected_option_id={h_res.selected_option_id}")
            if h_res.selected_option_ids:
                parts.append(
                    f"selected_option_ids={json.dumps(list(h_res.selected_option_ids), ensure_ascii=False)}"
                )
            if h_res.custom_input:
                parts.append(f"custom_input={h_res.custom_input}")
            if h_res.payload:
                parts.append(f"payload={json.dumps(h_res.payload, ensure_ascii=False)}")
            if h_res.action == "revise":
                parts.append("指示=用户请求按上述修订意见/自定义输入调整方案后再次确认，请勿直接按旧方案提交执行。")
            elif h_res.action == "cancel":
                parts.append("指示=用户已取消本次操作，请简洁确认取消且不要继续执行后续动作。")
            suffix_blocks.append(", ".join(parts))
        state.messages = run.kernel._compaction.build_initial_messages(
            system_prefix=system_prefix,
            history=turn.history,
            user_message=turn.message,
            context_summary=turn.context_summary,
            user_suffix_blocks=suffix_blocks,
        )

        f = await run.transition("reconcile", reason="step_1_reconcile")
        if f is not None:
            yield f


class ReconcilePhaseHandler:
    """水平触发状态调谐阶段（`reconcile`）：步预算检查、取消检测、外部插话与 6 大 Reconciler 收敛。"""

    phase: TurnPhase = "reconcile"

    async def handle(self, run: TurnRunContext) -> AsyncIterator[SseEventFrame]:
        state = run.state
        if await run.is_cancelled():
            state.terminal_reason = "cancelled"
            state.draft_text = ""
            run.persist_final_answer = False
            f = await run.transition("finalize", reason="cancelled")
            if f is not None:
                yield f
            return

        if state.step >= run.max_steps:
            state.terminal_reason = "max_steps"
            f = await run.transition("synthesis", reason="max_steps")
            if f is not None:
                yield f
            return

        state.step += 1
        step = state.step

        if run.before_step_fn is not None:
            injected = list(await run.before_step_fn(step, state.ctx))
            if injected:
                state.pending_external_messages.extend(injected)

        # 预解析当前步实际槽位供 ContextBudgetReconciler 准确评估模型窗口上限，并缓存解析结果避免无变化时二次重复调用
        pre_est = estimate_messages_tokens(state.messages) + estimate_messages_tokens(state.ephemeral_tail_messages)
        pre_think = state.effective_enable_thinking
        c_llm, opts_llm, resolved_slot = await run.kernel._resolve_step_llm(
            state=state,
            is_synthesis=False,
            default_slot=run.main_slot,
        )
        state.active_llm_slot = resolved_slot
        run.cached_step_llm = (step, pre_est, pre_think, c_llm, opts_llm, resolved_slot)

        reconcile_results = await run.kernel._reconcile_all(state)
        for res in reconcile_results:
            for ev_type, ev_payload in res.events:
                yield run.next_frame(ev_type, ev_payload)

        f = await run.transition("call_llm", reason=f"step_{step}_llm")
        if f is not None:
            yield f


class CallLlmPhaseHandler:
    """大模型推理阶段（`call_llm`）：执行单步流式/非流式推理并区分工具调用与正文收口。"""

    phase: TurnPhase = "call_llm"

    async def handle(self, run: TurnRunContext) -> AsyncIterator[SseEventFrame]:
        state = run.state
        spec = state.spec
        step = state.step

        step_text_parts: list[str] = []
        step_think_parts: list[str] = []
        step_tool_calls: tuple[Any, ...] = ()
        step_usage = TokenUsage()
        cancelled_mid_stream = False
        think_started_at: float | None = None
        think_done_emitted = False

        post_est = estimate_messages_tokens(state.messages) + estimate_messages_tokens(state.ephemeral_tail_messages)
        post_think = state.effective_enable_thinking
        cached_llm = run.cached_step_llm
        run.cached_step_llm = None
        if cached_llm is not None and cached_llm[:3] == (step, post_est, post_think):
            _, _, _, chat_client, step_options, eff_slot = cached_llm
        else:
            chat_client, step_options, eff_slot = await run.kernel._resolve_step_llm(
                state=state,
                is_synthesis=False,
                default_slot=run.main_slot,
            )
        state.active_llm_slot = eff_slot
        provider_attr = getattr(getattr(chat_client, "model", None), "provider", None)
        if isinstance(provider_attr, str) and provider_attr:
            state.active_provider_id = provider_attr
        effective_tools = [] if state.disable_tools_for_step else state.cached_openai_tools
        llm_messages = (
            [*state.messages, *state.ephemeral_tail_messages]
            if state.ephemeral_tail_messages
            else state.messages
        )

        state.llm_calls += 1
        try:
            if spec.stream_llm:
                async for chunk in chat_client.stream(
                    llm_messages,
                    tools=effective_tools,
                    options=step_options,
                ):
                    if await run.is_cancelled():
                        cancelled_mid_stream = True
                        break
                    if chunk.kind == "thinking_delta" and chunk.delta:
                        if think_started_at is None:
                            think_started_at = time.monotonic()
                        step_think_parts.append(chunk.delta)
                        yield run.next_frame("thinking_delta", {"delta": chunk.delta})
                    elif chunk.kind == "content_delta" and chunk.delta:
                        if step_think_parts and not think_done_emitted:
                            elapsed_ms = int((time.monotonic() - (think_started_at or time.monotonic())) * 1000)
                            yield run.next_frame("thinking_delta", {"delta": "", "done": True, "elapsedMs": elapsed_ms})
                            think_done_emitted = True
                        step_text_parts.append(chunk.delta)
                        yield run.next_frame("content_delta", {"delta": chunk.delta})
                    elif chunk.kind == "done":
                        step_tool_calls = chunk.tool_calls
                        if chunk.usage is not None:
                            step_usage = chunk.usage
            else:
                comp_resp = await chat_client.complete(
                    llm_messages,
                    tools=effective_tools,
                    options=step_options,
                )
                if await run.is_cancelled():
                    cancelled_mid_stream = True
                else:
                    if comp_resp.thinking:
                        step_think_parts.append(comp_resp.thinking)
                    if comp_resp.content:
                        step_text_parts.append(comp_resp.content)
                        yield run.next_frame("content_delta", {"delta": comp_resp.content})
                    step_tool_calls = comp_resp.tool_calls
                    step_usage = comp_resp.usage
        finally:
            # 消费完成后立即清空瞬态尾注，避免带入下一步 pre_est 或后续轮次
            state.ephemeral_tail_messages.clear()

        state.total_prompt_tokens += step_usage.prompt_tokens
        state.total_completion_tokens += step_usage.completion_tokens
        state.total_cached_tokens += step_usage.cached_tokens

        if cancelled_mid_stream:
            state.terminal_reason = "cancelled"
            state.draft_text = ""
            run.persist_final_answer = False
            f = await run.transition("finalize", reason="cancelled_mid_stream")
            if f is not None:
                yield f
            return

        if spec.stream_llm and step_think_parts and not think_done_emitted:
            elapsed_ms = int((time.monotonic() - (think_started_at or time.monotonic())) * 1000)
            yield run.next_frame("thinking_delta", {"delta": "", "done": True, "elapsedMs": elapsed_ms})

        state.draft_text = "".join(step_text_parts)
        state.draft_thinking = "".join(step_think_parts)
        state.pending_tool_calls = tuple(step_tool_calls)

        if state.pending_tool_calls:
            f = await run.transition("act_tools", reason=f"step_{step}_act_tools")
            if f is not None:
                yield f
            return

        f = await run.transition("exit_gate", reason=f"step_{step}_exit_check")
        if f is not None:
            yield f


class ActToolsPhaseHandler:
    """工具编排阶段（`act_tools`）：持久化工具调用请求并交由 `ToolBatchExecutor` 统一调度。"""

    phase: TurnPhase = "act_tools"

    async def handle(self, run: TurnRunContext) -> AsyncIterator[SseEventFrame]:
        state = run.state
        spec = state.spec
        ctx = state.ctx
        step_tool_calls = state.pending_tool_calls
        step_text = state.draft_text
        step_think = state.draft_thinking

        state.executed_tool_steps += len(step_tool_calls)
        ctx.executed_tool_steps = state.executed_tool_steps

        if run.kernel._cfg.reset_monologue_before_tool_calls and step_text:
            yield run.next_frame("content_reset", {"reason": "tool_call_monologue"})

        norm_calls = [(_tc, normalize_tool_args(_tc.arguments)) for _tc in step_tool_calls]
        asst_blocks: list[LlmContentBlock] = []
        if step_think:
            asst_blocks.append(LlmContentBlock(type="thinking", thinking=step_think))
        if step_text:
            asst_blocks.append(LlmContentBlock(type="text", text=step_text))
        for tc, norm_args in norm_calls:
            asst_blocks.append(LlmContentBlock(type="tool_call", call_id=tc.id, name=tc.name, arguments=norm_args))
        assistant_tool_msg = LlmMessage(role="assistant", blocks=tuple(asst_blocks))
        state.messages.append(assistant_tool_msg)
        await run.persist([assistant_tool_msg], "assistant_tool_calls")

        state.pending_tool_calls = ()
        state.draft_text = ""
        state.draft_thinking = ""

        outcome_box: list[ToolBatchOutcome] = []
        async for frame in run.batch_executor.execute_step(
            step=state.step,
            norm_calls=norm_calls,
            mode=state.mode,
            ctx=ctx,
            allow_hitl=spec.allow_hitl,
            excluded_tool_names=spec.excluded_tool_names,
            messages=state.messages,
            observations_out=state.last_step_observations,
            next_frame=run.next_frame,
            is_cancelled=run.is_cancelled,
            persist=run.persist,
            outcome_box=outcome_box,
        ):
            yield frame

        outcome = outcome_box[0]
        if outcome.needs_refresh:
            state.tools_dirty = True

        if outcome.hitl_paused:
            state.pending_hitl = outcome.hitl_request
            state.terminal_reason = outcome.hitl_finish_reason
            state.draft_text = ""
            run.persist_final_answer = False
            f = await run.transition("finalize", reason=outcome.hitl_finish_reason)
            if f is not None:
                yield f
            return

        if outcome.cancelled or await run.is_cancelled():
            state.terminal_reason = "cancelled"
            state.draft_text = ""
            run.persist_final_answer = False
            f = await run.transition("finalize", reason="cancelled_in_tools")
            if f is not None:
                yield f
            return

        if outcome.aborted:
            if outcome.abort_reason:
                state.terminal_reason = "circuit_breaker"
                state.reason_detail = outcome.abort_reason
            else:
                state.terminal_reason = "max_steps"
            f = await run.transition("synthesis", reason=state.terminal_reason)
            if f is not None:
                yield f
            return

        if state.step >= run.max_steps:
            state.terminal_reason = "max_steps"
            f = await run.transition("synthesis", reason="max_steps")
            if f is not None:
                yield f
            return

        f = await run.transition("reconcile", reason=f"step_{state.step + 1}_reconcile")
        if f is not None:
            yield f


class ExitGatePhaseHandler:
    """出口门禁阶段（`exit_gate`）：草稿校验重试、`PreExitGateHook` 拦截与表面净化。"""

    phase: TurnPhase = "exit_gate"

    async def handle(self, run: TurnRunContext) -> AsyncIterator[SseEventFrame]:
        state = run.state
        spec = state.spec
        mode = state.mode
        ctx = state.ctx
        step = state.step
        step_text = state.draft_text
        cfg = run.kernel._cfg
        retry_policy = cfg.output_retry_policy

        inspection = retry_policy.inspect_draft(step_text)
        if inspection.is_malformed_draft and step_text:
            yield run.next_frame("content_reset", {"reason": "internal_draft_intercept"})

        can_retry = False
        if inspection.is_empty:
            eff_empty_cap = min(max(0, int(cfg.max_empty_retries)), max(0, int(retry_policy.max_retries)))
            can_retry = retry_policy.enabled and (step < run.max_steps) and run.empty_retry_count < eff_empty_cap
            if can_retry:
                run.empty_retry_count += 1
                state.retry_budget["empty"] = run.empty_retry_count
        elif inspection.is_malformed_draft:
            can_retry = retry_policy.should_retry(
                inspection,
                retry_count=run.malformed_retry_count,
                has_remaining_step_budget=(step < run.max_steps),
            )
            if can_retry:
                run.malformed_retry_count += 1
                state.retry_budget["malformed"] = run.malformed_retry_count

        if can_retry:
            state.messages.append(
                LlmMessage.text(
                    "user",
                    retry_policy.build_retry_instruction(
                        inspection,
                        executed_tool_steps=state.executed_tool_steps,
                    ),
                )
            )
            state.draft_text = ""
            f = await run.transition("reconcile", reason="draft_retry")
            if f is not None:
                yield f
            return

        if inspection.is_malformed_draft:
            state.draft_text = ""
            f = await run.transition("synthesis", reason="malformed_draft_exhausted")
            if f is not None:
                yield f
            return

        if spec.run_pre_exit_gates:
            gate_box: list[Any] = []
            async for ev_frame in run.iter_with_sink(
                run.kernel._pipeline.run_pre_exit_gates(step_text, mode, ctx),
                gate_box,
            ):
                yield ev_frame
            gate_verdict = gate_box[0]
            if (
                isinstance(gate_verdict, ExitForceContinue)
                and run.exit_nudge_count < cfg.max_exit_nudges
                and step < run.max_steps
            ):
                run.exit_nudge_count += 1
                state.retry_budget["exit_nudge"] = run.exit_nudge_count
                if step_text:
                    yield run.next_frame("content_reset", {"reason": "exit_nudge_retry"})
                state.messages.append(LlmMessage.text("assistant", step_text))
                state.messages.append(LlmMessage.text("user", gate_verdict.nudge_message))
                state.draft_text = ""
                f = await run.transition("reconcile", reason="exit_nudge_retry")
                if f is not None:
                    yield f
                return
            final_answer_text = gate_verdict.final_text if isinstance(gate_verdict, ExitAccept) else step_text
        else:
            final_answer_text = step_text

        if cfg.surface_guard is not None:
            cleaned_text = cfg.surface_guard.clean(final_answer_text, mode=mode.name)
        else:
            cleaned_text = final_answer_text

        if cleaned_text != step_text:
            if step_text:
                yield run.next_frame("content_reset", {"reason": "exit_gate_rewrite"})
            if cleaned_text:
                yield run.next_frame("content_delta", {"delta": cleaned_text})

        state.draft_text = cleaned_text
        if not cleaned_text.strip() and not spec.is_subagent:
            if cleaned_text:
                yield run.next_frame("content_reset", {"reason": "empty_reply_reset"})
            state.draft_text = ""
            f = await run.transition("synthesis", reason="empty_reply_synthesis")
            if f is not None:
                yield f
            return

        state.terminal_reason = state.terminal_reason or "stop"
        run.persist_final_answer = bool(cleaned_text.strip())
        f = await run.transition("finalize", reason="exit_gate_passed")
        if f is not None:
            yield f


class SynthesisPhaseHandler:
    """无工具收口阶段（`synthesis`）：熔断、超步或草稿耗尽后的安全总结与兜底构建。"""

    phase: TurnPhase = "synthesis"

    async def handle(self, run: TurnRunContext) -> AsyncIterator[SseEventFrame]:
        state = run.state
        spec = state.spec
        mode = state.mode
        ctx = state.ctx
        cfg = run.kernel._cfg
        if await run.is_cancelled():
            state.terminal_reason = "cancelled"
            state.draft_text = ""
            run.persist_final_answer = False
            f = await run.transition("finalize", reason="cancelled_in_synthesis")
            if f is not None:
                yield f
            return

        retry_policy = cfg.output_retry_policy
        surface_guard = cfg.surface_guard or OutputSurfaceGuard()
        fallback_builder = cfg.fallback_builder or StructuredFallbackBuilder(surface_guard=surface_guard)

        notes = ctx.working_memory.render_pinned_notes()
        tripped = list(ctx.working_memory.tripped_scopes.keys())
        failure_reasons = [f"{k}：{v}" for k, v in ctx.working_memory.tripped_scopes.items()]
        chart_ids = list(ctx.emitted_chart_ids)
        stop_reason = (
            state.terminal_reason
            if state.terminal_reason in ("max_steps", "circuit_breaker")
            else "empty_reply"
        )
        summary_prompt = spec.synthesis_prompt_override or fallback_builder.build_synthesis_prompt(
            user_message=spec.turn_input.message,
            mode=mode.name,
            stop_reason=stop_reason,
            checked_scopes=tripped,
            failure_reasons=failure_reasons,
            chart_ids=chart_ids,
            extra_hard_rules=[notes] if notes else (),
        )
        synth_raw = ""
        streamed_deltas = False
        cancelled_in_synth = False
        try:
            synth_client, synth_opts, synth_slot = await run.kernel._resolve_step_llm(
                state=state,
                is_synthesis=True,
                default_slot=run.main_slot,
            )
            state.active_llm_slot = synth_slot
            synth_provider_attr = getattr(getattr(synth_client, "model", None), "provider", None)
            if isinstance(synth_provider_attr, str) and synth_provider_attr:
                state.active_provider_id = synth_provider_attr
            synth_hard_limit = run.kernel._budget_reconciler.compute_hard_limit(state, tools_tokens=0)
            synth_messages, _ = run.kernel._compaction.enforce_overflow_guard(
                state.messages + [LlmMessage.text("user", summary_prompt)],
                hard_limit_tokens=synth_hard_limit,
                ensure_pairing=True,
            )

            state.llm_calls += 1
            if cfg.stream_synthesis and spec.stream_llm:
                synth_parts: list[str] = []
                synth_usage = TokenUsage()
                async for chunk in synth_client.stream(
                    synth_messages,
                    tools=(),
                    options=synth_opts,
                ):
                    if await run.is_cancelled():
                        cancelled_in_synth = True
                        break
                    if chunk.kind == "content_delta" and chunk.delta:
                        synth_parts.append(chunk.delta)
                        streamed_deltas = True
                        yield run.next_frame("content_delta", {"delta": chunk.delta})
                    elif chunk.kind == "done" and chunk.usage is not None:
                        synth_usage = chunk.usage
                state.total_prompt_tokens += synth_usage.prompt_tokens
                state.total_completion_tokens += synth_usage.completion_tokens
                state.total_cached_tokens += synth_usage.cached_tokens
                synth_raw = "".join(synth_parts)
            else:
                resp = await synth_client.complete(
                    synth_messages,
                    tools=(),
                    options=synth_opts,
                )
                if await run.is_cancelled():
                    cancelled_in_synth = True
                else:
                    state.total_prompt_tokens += resp.usage.prompt_tokens
                    state.total_completion_tokens += resp.usage.completion_tokens
                    state.total_cached_tokens += resp.usage.cached_tokens
                    synth_raw = resp.content
        except asyncio.CancelledError:
            raise
        except Exception:
            synth_raw = ""

        if cancelled_in_synth:
            if streamed_deltas:
                yield run.next_frame("content_reset", {"reason": "cancelled_in_synthesis"})
            state.terminal_reason = "cancelled"
            state.draft_text = ""
            run.persist_final_answer = False
            f = await run.transition("finalize", reason="cancelled_in_synthesis")
            if f is not None:
                yield f
            return

        synth_inspect = retry_policy.inspect_draft(synth_raw)
        if synth_inspect.is_empty or synth_inspect.is_malformed_draft:
            final_text = (
                ""
                if spec.is_subagent
                else fallback_builder.build_fallback_text(
                    user_message=spec.turn_input.message,
                    mode=mode.name,
                    checked_scopes=tripped,
                    failure_reasons=failure_reasons,
                    chart_ids=chart_ids,
                )
            )
            if streamed_deltas:
                yield run.next_frame("content_reset", {"reason": "invalid_synthesis_draft"})
            if final_text:
                yield run.next_frame("content_delta", {"delta": final_text})
        else:
            if spec.run_pre_exit_gates:
                synth_gate_box: list[Any] = []
                async for ev_frame in run.iter_with_sink(
                    run.kernel._pipeline.run_pre_exit_gates(synth_raw, mode, ctx),
                    synth_gate_box,
                ):
                    yield ev_frame
                gate_out = synth_gate_box[0]
                cand_text = gate_out.final_text if isinstance(gate_out, ExitAccept) else synth_raw
            else:
                cand_text = synth_raw
            final_text = surface_guard.clean(cand_text, mode=mode.name)
            cand_inspect = retry_policy.inspect_draft(final_text)
            if cand_inspect.is_empty or cand_inspect.is_malformed_draft:
                final_text = (
                    ""
                    if spec.is_subagent
                    else fallback_builder.build_fallback_text(
                        user_message=spec.turn_input.message,
                        mode=mode.name,
                        checked_scopes=tripped,
                        failure_reasons=failure_reasons,
                        chart_ids=chart_ids,
                    )
                )
                if streamed_deltas:
                    yield run.next_frame("content_reset", {"reason": "invalid_synthesis_draft"})
                if final_text:
                    yield run.next_frame("content_delta", {"delta": final_text})
            elif not streamed_deltas:
                if final_text:
                    yield run.next_frame("content_delta", {"delta": final_text})
            elif final_text != synth_raw:
                yield run.next_frame("content_reset", {"reason": "exit_gate_rewrite"})
                if final_text:
                    yield run.next_frame("content_delta", {"delta": final_text})

        state.draft_text = final_text
        run.persist_final_answer = bool(final_text)
        f = await run.transition("finalize", reason="synthesis_completed")
        if f is not None:
            yield f


class FinalizePhaseHandler:
    """终态收口阶段（`finalize`）：汇聚子代理观察、运行终态 Hook、落库并发射终端 `done`。"""

    phase: TurnPhase = "finalize"

    async def handle(self, run: TurnRunContext) -> AsyncIterator[SseEventFrame]:
        state = run.state
        spec = state.spec
        final_answer_text = state.draft_text

        if spec.is_subagent and state.last_step_observations and not final_answer_text:
            run.enriched_signals["subagentObservations"] = list(state.last_step_observations)

        finish_reason = state.terminal_reason or "stop"
        if finish_reason == "cancelled":
            terminal_phase: TurnPhase = "cancelled"
        elif finish_reason in {"hitl_paused", "disambiguation_required"}:
            terminal_phase = "parked_hitl"
        else:
            terminal_phase = "done"

        async for ev_frame in run.emit_finalizers_and_done(
            finish_reason=finish_reason,
            final_text=final_answer_text,
            usage=run.usage_dict(),
            total_steps=state.step,
            telemetry=run.enriched_signals,
            reason_detail=state.reason_detail,
            persist_final_answer=run.persist_final_answer and bool(final_answer_text),
            terminal_phase=terminal_phase,
        ):
            yield ev_frame
