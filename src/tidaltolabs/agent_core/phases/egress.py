"""出口与终态三阶段处理器：ExitGate、Synthesis 与 Finalize。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

from tidaltolabs.agent_llm import LlmContentBlock, LlmMessage, TokenUsage
from tidaltolabs.agent_protocol import SseEventFrame, TurnPhase

from tidaltolabs.agent_core.hooks import ExitAccept, ExitForceContinue
from tidaltolabs.agent_core.output_guard import OutputSurfaceGuard, StructuredFallbackBuilder
from tidaltolabs.agent_core.phases.runtime import TurnRunContext

logger = logging.getLogger(__name__)


def _append_retry_nudge(messages: list[LlmMessage], draft_text: str, instruction: str) -> None:
    """安全追加重试催办：杜绝产生连续 [user, user] 或空的 assistant("") 消息。"""
    if draft_text.strip():
        messages.append(LlmMessage.text("assistant", draft_text))
        messages.append(LlmMessage.text("user", instruction))
        return
    if messages and messages[-1].role == "user":
        prev = messages[-1]
        merged_blocks = (*prev.blocks, LlmContentBlock(type="text", text=f"\n\n{instruction}"))
        messages[-1] = LlmMessage(role="user", blocks=merged_blocks, metadata=dict(prev.metadata))
        return
    messages.append(LlmMessage.text("user", instruction))


class ExitGatePhaseHandler:
    """出口门禁阶段（`exit_gate`）：草稿校验重试、`PreExitGateHook` 拦截与表面净化。"""

    phase: TurnPhase = "exit_gate"

    async def handle(self, run: TurnRunContext) -> AsyncIterator[SseEventFrame]:
        state = run.state
        profile = state.spec.profile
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
            can_retry = retry_policy.enabled and (step < run.max_steps) and state.retries.empty_retries < eff_empty_cap
            if can_retry:
                state.retries.record_empty()
        elif inspection.is_malformed_draft:
            can_retry = retry_policy.should_retry(
                inspection,
                retry_count=state.retries.malformed_retries,
                has_remaining_step_budget=(step < run.max_steps),
            )
            if can_retry:
                state.retries.record_malformed()

        if can_retry:
            instruction = retry_policy.build_retry_instruction(
                inspection,
                executed_tool_steps=state.usage.executed_tool_steps,
            )
            _append_retry_nudge(state.messages, step_text, instruction)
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

        if profile.run_pre_exit_gates:
            gate_box: list[Any] = []
            async for ev_frame in run.iter_with_sink(
                run.kernel._pipeline.run_pre_exit_gates(step_text, mode, ctx),
                gate_box,
            ):
                yield ev_frame
            gate_verdict = gate_box[0]
            if (
                isinstance(gate_verdict, ExitForceContinue)
                and state.retries.exit_nudges < cfg.max_exit_nudges
                and step < run.max_steps
            ):
                state.retries.record_exit_nudge()
                if step_text:
                    yield run.next_frame("content_reset", {"reason": "exit_nudge_retry"})
                _append_retry_nudge(state.messages, step_text, gate_verdict.nudge_message)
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
        if not cleaned_text.strip() and profile.synthesize_on_empty_reply:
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
        profile = spec.profile
        mode = state.mode
        ctx = state.ctx
        cfg = run.kernel._cfg
        cat = run.kernel._catalog
        if await run.is_cancelled():
            state.terminal_reason = "cancelled"
            state.draft_text = ""
            run.persist_final_answer = False
            f = await run.transition("finalize", reason="cancelled_in_synthesis")
            if f is not None:
                yield f
            return

        retry_policy = cfg.output_retry_policy
        surface_guard = cfg.surface_guard or OutputSurfaceGuard(prompt_catalog=cat)
        fallback_builder = cfg.fallback_builder or StructuredFallbackBuilder(
            surface_guard=surface_guard,
            prompt_catalog=cat,
        )

        notes = ctx.working_memory.render_pinned_notes()
        tripped = list(ctx.working_memory.tripped_scopes.keys())
        failure_reasons = [f"{k}: {v}" for k, v in ctx.working_memory.tripped_scopes.items()]
        chart_ids = list(ctx.emitted_resources.ids_for("chart"))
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

            state.usage.add_usage(None, increment_llm_calls=True)
            if cfg.stream_synthesis and profile.stream_llm:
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
                state.usage.add_usage(synth_usage)
                synth_raw = "".join(synth_parts)
            else:
                resp = await synth_client.complete(
                    synth_messages,
                    tools=(),
                    options=synth_opts,
                )
                # 无论随后是否检测到取消，模型调用已发生并消耗 Token，必须先记账
                state.usage.add_usage(resp.usage)
                if await run.is_cancelled():
                    cancelled_in_synth = True
                else:
                    synth_raw = resp.content
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("[agent-core] Synthesis LLM call failed, falling back: %s", exc, exc_info=True)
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
                fallback_builder.build_fallback_text(
                    user_message=spec.turn_input.message,
                    mode=mode.name,
                    checked_scopes=tripped,
                    failure_reasons=failure_reasons,
                    chart_ids=chart_ids,
                )
                if profile.use_structured_fallback
                else ""
            )
            if streamed_deltas:
                yield run.next_frame("content_reset", {"reason": "invalid_synthesis_draft"})
            if final_text:
                yield run.next_frame("content_delta", {"delta": final_text})
        else:
            if profile.run_pre_exit_gates:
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
                    fallback_builder.build_fallback_text(
                        user_message=spec.turn_input.message,
                        mode=mode.name,
                        checked_scopes=tripped,
                        failure_reasons=failure_reasons,
                        chart_ids=chart_ids,
                    )
                    if profile.use_structured_fallback
                    else ""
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
        profile = state.spec.profile
        final_answer_text = state.draft_text

        if profile.emit_observations_on_empty_reply and state.last_step_observations and not final_answer_text:
            run.enriched_signals["subagentObservations"] = list(state.last_step_observations)

        finish_reason = state.terminal_reason or "stop"
        if finish_reason == "cancelled":
            terminal_phase: TurnPhase = "cancelled"
        elif finish_reason in {"hitl_paused", "disambiguation_required"}:
            terminal_phase = "parked_hitl"
        elif finish_reason == "circuit_breaker":
            terminal_phase = "failed"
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
