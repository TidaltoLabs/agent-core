"""阶段处理器共享调度上下文（TurnRunContext）与 PhaseHandler 协议。"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from tidaltolabs.agent_llm import LlmMessage
from tidaltolabs.agent_protocol import SseEventFrame, TurnPhase, build_sse_frame, validate_transition

from tidaltolabs.agent_core.event_stream import iter_coro_with_event_sink
from tidaltolabs.agent_core.hooks import TurnSummary
from tidaltolabs.agent_core.tool_batch import ToolBatchExecutor

if TYPE_CHECKING:
    from tidaltolabs.agent_core.kernel import ReconcileLoopKernel
    from tidaltolabs.agent_core.state import BeforeStepCallback, OnStepPersistedCallback, TurnState


@dataclass
class TurnRunContext:
    """单轮状态机在各 `PhaseHandler` 间共享的运行时调度上下文（无重复重试计数器）。"""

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
    #: 缓存键：(step, est_tokens, enable_thinking, budget_tier, resolved_fingerprint, disable_for_step, active_slot)
    cached_step_llm: tuple[int, int, bool, int, str, bool, str, Any, Any, str] | None = None

    def next_frame(self, event_name: str, payload: dict[str, Any]) -> SseEventFrame:
        """分配单调递增 seq、构造强类型 SSE 帧并由开放式追踪器自动登记资源 ID。"""
        self.seq += 1
        frame = build_sse_frame(self.seq, event_name, payload)
        self.state.ctx.emitted_resources.observe_frame(frame)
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
            "isSubagent": self.state.spec.profile.is_subagent,
        }
        if self.state.ctx.subagent_id:
            payload["subagentId"] = self.state.ctx.subagent_id
        if rec.timestamp_ms is not None:
            payload["timestampMs"] = rec.timestamp_ms
        if rec.metadata:
            payload["metadata"] = dict(rec.metadata)
        return self.next_frame("phase_changed", payload)

    def usage_dict(self) -> dict[str, int]:
        """汇总本轮累计 Token 用量字典（共享实例含子代理回加）。"""
        return self.state.usage.to_dict()

    async def iter_with_sink(
        self,
        coro: Awaitable[Any],
        result_box: list[Any],
    ) -> AsyncIterator[SseEventFrame]:
        """在协程执行期间挂载队列 sink 实时吐出自定义事件帧。"""
        async for frame in iter_coro_with_event_sink(coro, self.state.ctx, self.next_frame, result_box):
            yield frame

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
        """执行 `TurnFinalizeHook`、持久化终稿、对齐终态与 finishReason 并发射 `done`。"""
        spec = self.state.spec
        mode = self.state.mode
        ctx = self.state.ctx
        eff_final_text = final_text
        eff_finish_reason = finish_reason
        eff_telemetry = dict(telemetry or {})
        extra_done: dict[str, Any] = {}
        tripped_scopes = sorted(ctx.working_memory.tripped_scopes)
        if tripped_scopes:
            eff_telemetry.setdefault("breakerTrippedScopes", tripped_scopes)
        if self.state.active_llm_slot:
            eff_telemetry.setdefault("modelSlot", self.state.active_llm_slot)
        if self.state.active_provider_id:
            eff_telemetry.setdefault("providerId", self.state.active_provider_id)
        eff_telemetry.setdefault("llmCalls", self.state.usage.llm_calls)

        compacted_layers = self.state.compaction.compacted_layers
        if spec.profile.run_turn_finalizers and self.kernel._pipeline.turn_finalizers:
            preview_transitions = [t.model_dump(by_alias=True, mode="json") for t in self.state.transitions]
            if self.state.phase != terminal_phase:
                preview_transitions.append(
                    {
                        "fromPhase": self.state.phase,
                        "toPhase": terminal_phase,
                        "step": self.state.step,
                        "reason": "turn_cancelled" if terminal_phase == "cancelled" else eff_finish_reason,
                        "timestampMs": int(time.time() * 1000),
                    }
                )
            fin_telemetry = dict(eff_telemetry)
            fin_telemetry["phase"] = terminal_phase
            fin_telemetry["transitions"] = preview_transitions
            if compacted_layers:
                fin_telemetry.setdefault("compactedLayers", list(compacted_layers))
            summary = TurnSummary(
                final_text=final_text,
                finish_reason=eff_finish_reason,
                usage=dict(usage),
                total_steps=total_steps,
                total_ms=int((time.monotonic() - self.turn_started) * 1000),
                executed_tool_steps=self.state.usage.executed_tool_steps,
                telemetry=fin_telemetry,
                reason_detail=reason_detail,
                phase=terminal_phase,
                transitions=tuple(preview_transitions),
                compacted_layers=tuple(compacted_layers),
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
                # 同步对齐 finishReason，消除 terminal_phase 与 done.finishReason 语义分裂
                if fin_out.finish_reason_override is not None:
                    eff_finish_reason = fin_out.finish_reason_override
                elif terminal_phase == "parked_hitl" and eff_finish_reason not in {
                    "hitl_paused",
                    "disambiguation_required",
                }:
                    eff_finish_reason = "hitl_paused"
                elif terminal_phase == "cancelled":
                    eff_finish_reason = "cancelled"
                elif terminal_phase == "failed" and eff_finish_reason != "circuit_breaker":
                    # FinishReason 枚举无 error 项，failed 终态默认对齐为 circuit_breaker 并自动标 status="error"
                    eff_finish_reason = "circuit_breaker"
            elif fin_out.finish_reason_override is not None:
                eff_finish_reason = fin_out.finish_reason_override

            if fin_out.final_text_override is not None and fin_out.final_text_override != final_text:
                eff_final_text = fin_out.final_text_override
                if fin_out.emit_override_delta:
                    if final_text:
                        yield self.next_frame("content_reset", {"reason": "turn_finalize_override"})
                    if eff_final_text:
                        yield self.next_frame("content_delta", {"delta": eff_final_text})
            for extra_ev in fin_out.extra_events:
                ev_type = str(extra_ev.get("event") or "custom_artifact")
                raw_data = extra_ev["data"] if "data" in extra_ev and extra_ev["data"] is not None else extra_ev
                ev_payload = dict(raw_data)
                if ev_type == "async_task_created":
                    raw_uid = str(ev_payload.get("taskUid") or "").strip()
                    if raw_uid and ctx.emitted_resources.contains("async_task", raw_uid):
                        continue
                yield self.next_frame(ev_type, ev_payload)
            if fin_out.telemetry_patch:
                eff_telemetry.update(fin_out.telemetry_patch)
            if fin_out.extra_done_fields:
                extra_done.update(fin_out.extra_done_fields)

        if persist_final_answer and eff_final_text:
            await self.persist([LlmMessage.text("assistant", eff_final_text)], "final_answer")

        if self.state.phase != terminal_phase:
            if terminal_phase == "cancelled":
                transition_reason = "turn_cancelled"
            elif terminal_phase == "parked_hitl" and eff_finish_reason == "stop":
                transition_reason = "hitl_paused"
            else:
                transition_reason = eff_finish_reason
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
        if compacted_layers:
            eff_telemetry.setdefault("compactedLayers", list(compacted_layers))
        if eff_finish_reason == "circuit_breaker":
            eff_telemetry.setdefault("status", "error")

        done_payload: dict[str, Any] = {
            **extra_done,
            "finishReason": eff_finish_reason,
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
