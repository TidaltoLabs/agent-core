"""主循环三阶段处理器：Reconcile、CallLlm 与 ActTools。"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

from tidaltolabs.agent_llm import LlmContentBlock, LlmMessage, TokenUsage
from tidaltolabs.agent_protocol import SseEventFrame, TurnPhase

from tidaltolabs.agent_core.compaction import estimate_messages_tokens
from tidaltolabs.agent_core.phases.runtime import TurnRunContext
from tidaltolabs.agent_core.tool_batch import ToolBatchOutcome, normalize_tool_args


class ReconcilePhaseHandler:
    """水平触发状态调谐阶段（`reconcile`）：步预算检查、取消检测与 6 大 Reconciler 收敛。"""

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

        # 无 step_options_resolver 时直接设 active_llm_slot 跳过无用预解析
        if run.kernel._cfg.step_options_resolver is None:
            state.active_llm_slot = run.main_slot
            run.cached_step_llm = None
        else:
            pre_est = estimate_messages_tokens(state.messages) + estimate_messages_tokens(state.ephemeral_tail_messages)
            pre_think = state.effective_enable_thinking
            pre_tier = int(state.compaction.budget_tier)
            pre_fp = state.tools.resolved_fingerprint
            c_llm, opts_llm, resolved_slot = await run.kernel._resolve_step_llm(
                state=state,
                is_synthesis=False,
                default_slot=run.main_slot,
            )
            state.active_llm_slot = resolved_slot
            run.cached_step_llm = (step, pre_est, pre_think, pre_tier, pre_fp, c_llm, opts_llm, resolved_slot)

        reconcile_results = await run.kernel._reconcile_all(state)

        # 任一协调器发生变更或关键缓存维度变化时立即作废预解析缓存
        if run.cached_step_llm is not None:
            post_est = estimate_messages_tokens(state.messages) + estimate_messages_tokens(
                state.ephemeral_tail_messages
            )
            post_think = state.effective_enable_thinking
            post_tier = int(state.compaction.budget_tier)
            post_fp = state.tools.resolved_fingerprint
            any_changed = any(res.changed for res in reconcile_results)
            if any_changed or run.cached_step_llm[:5] != (step, post_est, post_think, post_tier, post_fp):
                run.cached_step_llm = None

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
        profile = state.spec.profile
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
        post_tier = int(state.compaction.budget_tier)
        post_fp = state.tools.resolved_fingerprint
        cached_llm = run.cached_step_llm
        run.cached_step_llm = None
        if cached_llm is not None and cached_llm[:5] == (step, post_est, post_think, post_tier, post_fp):
            _, _, _, _, _, chat_client, step_options, eff_slot = cached_llm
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
        effective_tools = [] if state.tools.disable_for_step else state.tools.openai_tools
        llm_messages = (
            [*state.messages, *state.ephemeral_tail_messages]
            if state.ephemeral_tail_messages
            else state.messages
        )

        state.usage.add_usage(None, increment_llm_calls=True)
        try:
            if profile.stream_llm:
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
                            yield run.next_frame(
                                "thinking_delta",
                                {"delta": "", "done": True, "elapsedMs": elapsed_ms},
                            )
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
                # 无论随后是否检测到取消，模型调用已发生并消耗 Token，必须先记录用量
                step_usage = comp_resp.usage
                if await run.is_cancelled():
                    cancelled_mid_stream = True
                else:
                    if comp_resp.thinking:
                        step_think_parts.append(comp_resp.thinking)
                    if comp_resp.content:
                        step_text_parts.append(comp_resp.content)
                        yield run.next_frame("content_delta", {"delta": comp_resp.content})
                    step_tool_calls = comp_resp.tool_calls
        finally:
            state.ephemeral_tail_messages.clear()

        state.usage.add_usage(step_usage)

        if cancelled_mid_stream:
            state.terminal_reason = "cancelled"
            state.draft_text = ""
            run.persist_final_answer = False
            f = await run.transition("finalize", reason="cancelled_mid_stream")
            if f is not None:
                yield f
            return

        if profile.stream_llm and step_think_parts and not think_done_emitted:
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
        profile = spec.profile
        ctx = state.ctx
        step_tool_calls = state.pending_tool_calls
        step_text = state.draft_text
        step_think = state.draft_thinking

        state.usage.executed_tool_steps += len(step_tool_calls)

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
            allow_hitl=profile.allow_hitl,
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
            state.tools.dirty = True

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
