"""主循环三阶段处理器：Reconcile、CallLlm 与 ActTools。"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

from tidaltolabs.agent_llm import LlmContentBlock, LlmError, LlmMessage, TokenUsage
from tidaltolabs.agent_protocol import SseEventFrame, TurnPhase

from tidaltolabs.agent_core.compaction import (
    estimate_messages_tokens,
    micro_compact_messages,
)
from tidaltolabs.agent_core.phases.runtime import TurnRunContext
from tidaltolabs.agent_core.tool_batch import ToolBatchOutcome, normalize_tool_args
from tidaltolabs.agent_core.tool_batch_types import deduplicate_tool_calls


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
        state.ctx.step = state.step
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
            pre_disabled = state.tools.disable_for_step
            c_llm, opts_llm, resolved_slot = await run.kernel._resolve_step_llm(
                state=state,
                is_synthesis=False,
                default_slot=run.main_slot,
            )
            state.active_llm_slot = resolved_slot
            run.cached_step_llm = (
                step,
                pre_est,
                pre_think,
                pre_tier,
                pre_fp,
                pre_disabled,
                resolved_slot,
                c_llm,
                opts_llm,
                resolved_slot,
            )

        reconcile_results = await run.kernel._reconcile_all(state)

        # P1-2：恢复 resolved_fingerprint 比较（仅在已有非空指纹变化时失效，避免 Step 1 首次建指纹固定双调）
        if run.cached_step_llm is not None:
            post_est = estimate_messages_tokens(state.messages) + estimate_messages_tokens(
                state.ephemeral_tail_messages
            )
            post_think = state.effective_enable_thinking
            post_tier = int(state.compaction.budget_tier)
            post_fp = state.tools.resolved_fingerprint
            post_disabled = state.tools.disable_for_step
            post_slot = state.active_llm_slot or run.main_slot
            pre_est = run.cached_step_llm[1]
            pre_think, pre_tier, pre_fp, pre_disabled, pre_slot = run.cached_step_llm[2:7]
            fp_changed = bool(pre_fp) and pre_fp != post_fp
            compacted = any(ev_type == "context_compacted" for res in reconcile_results for ev_type, _ in res.events)
            external_injected = any(res.reason == "external_messages_injected" for res in reconcile_results)
            est_shifted = abs(post_est - pre_est) > max(256, pre_est // 5)
            if (
                compacted
                or external_injected
                or est_shifted
                or fp_changed
                or (pre_think, pre_tier, pre_disabled, pre_slot) != (post_think, post_tier, post_disabled, post_slot)
            ):
                run.cached_step_llm = None
            elif not pre_fp and post_fp:
                # Step 1 首次建指纹未触发失效时回填指纹，确保 CallLlmPhaseHandler 仍能检测后续变动
                c_step, c_est, c_think, c_tier, _, c_disabled, c_slot, c_llm, c_opts, c_eff_slot = run.cached_step_llm
                run.cached_step_llm = (
                    c_step,
                    c_est,
                    c_think,
                    c_tier,
                    post_fp,
                    c_disabled,
                    c_slot,
                    c_llm,
                    c_opts,
                    c_eff_slot,
                )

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
        post_disabled = state.tools.disable_for_step
        post_slot = state.active_llm_slot or run.main_slot
        cached_llm = run.cached_step_llm
        run.cached_step_llm = None
        if (
            cached_llm is not None
            and cached_llm[0] == step
            and cached_llm[2:7] == (post_think, post_tier, post_fp, post_disabled, post_slot)
            and abs(post_est - cached_llm[1]) <= max(256, cached_llm[1] // 5)
        ):
            _, _, _, _, _, _, _, chat_client, step_options, eff_slot = cached_llm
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
        client_model = getattr(chat_client, "model", None)
        default_source_model = str(getattr(client_model, "model_name", "") or getattr(client_model, "id", "") or "")
        default_source_api = str(getattr(client_model, "api", "") or "")
        effective_tools = [] if state.tools.disable_for_step else state.tools.openai_tools

        step_thinking_signature: str | None = None
        step_thinking_blocks: tuple[LlmContentBlock, ...] = ()
        step_thought_signatures: dict[str, str] = {}
        step_source_model = default_source_model
        step_source_api = default_source_api

        # 支持 CONTEXT_LENGTH_EXCEEDED 单次强制压缩自愈，严格最多重试 1 次防死循环
        for attempt in range(2):
            step_text_parts = []
            step_think_parts = []
            step_tool_calls = ()
            step_usage = TokenUsage()
            step_thinking_signature = None
            step_thinking_blocks = ()
            step_thought_signatures = {}
            step_source_model = default_source_model
            step_source_api = default_source_api
            cancelled_mid_stream = False
            think_started_at = None
            think_done_emitted = False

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
                            think_ev: dict[str, Any] = {"delta": chunk.delta}
                            chunk_sig = getattr(chunk, "thinking_signature", None)
                            if isinstance(chunk_sig, str) and chunk_sig:
                                step_thinking_signature = chunk_sig
                                think_ev["signature"] = chunk_sig
                            yield run.next_frame("thinking_delta", think_ev)
                        elif chunk.kind == "content_delta" and chunk.delta:
                            if step_think_parts and not think_done_emitted:
                                elapsed_ms = int((time.monotonic() - (think_started_at or time.monotonic())) * 1000)
                                done_think_ev: dict[str, Any] = {"delta": "", "done": True, "elapsedMs": elapsed_ms}
                                if step_thinking_signature:
                                    done_think_ev["signature"] = step_thinking_signature
                                yield run.next_frame("thinking_delta", done_think_ev)
                                think_done_emitted = True
                            step_text_parts.append(chunk.delta)
                            yield run.next_frame("content_delta", {"delta": chunk.delta})
                        elif chunk.kind == "done":
                            step_tool_calls = chunk.tool_calls
                            if chunk.usage is not None:
                                step_usage = chunk.usage
                            c_sig = getattr(chunk, "thinking_signature", None)
                            if isinstance(c_sig, str) and c_sig:
                                step_thinking_signature = c_sig
                            c_blks = getattr(chunk, "thinking_blocks", None)
                            if c_blks:
                                step_thinking_blocks = tuple(c_blks)
                            c_tsigs = getattr(chunk, "thought_signatures", None)
                            if isinstance(c_tsigs, dict) and c_tsigs:
                                step_thought_signatures = dict(c_tsigs)
                            c_model = getattr(chunk, "model", None)
                            if isinstance(c_model, str) and c_model:
                                step_source_model = c_model
                            c_api = getattr(chunk, "api", None)
                            if isinstance(c_api, str) and c_api:
                                step_source_api = c_api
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
                        if comp_resp.thinking_signature:
                            step_thinking_signature = comp_resp.thinking_signature
                        if comp_resp.thinking_blocks:
                            step_thinking_blocks = tuple(comp_resp.thinking_blocks)
                        if comp_resp.thought_signatures:
                            step_thought_signatures = dict(comp_resp.thought_signatures)
                        if comp_resp.model:
                            step_source_model = comp_resp.model
                        if comp_resp.api:
                            step_source_api = comp_resp.api
                break
            except LlmError as exc:
                if (
                    exc.error_code != "CONTEXT_LENGTH_EXCEEDED"
                    or attempt > 0
                    or state.compaction.context_overflow_retried
                ):
                    state.ephemeral_tail_messages.clear()
                    raise
                state.compaction.context_overflow_retried = True
                if step_text_parts:
                    yield run.next_frame("content_reset", {"reason": "context_overflow_retry"})
                before_toks = estimate_messages_tokens(state.messages) + estimate_messages_tokens(
                    state.ephemeral_tail_messages
                )
                # 清理瞬态尾注消息，防止超窗由尾部注入引起导致二次 CONTEXT_LENGTH_EXCEEDED
                state.ephemeral_tail_messages.clear()
                compacted_msgs, _ = micro_compact_messages(
                    state.messages,
                    keep_recent_tool_rounds=0,
                    prompt_catalog=run.kernel._catalog,
                )
                sys_head = [m for m in compacted_msgs if m.role == "system"]
                non_sys = [m for m in compacted_msgs if m.role != "system"]
                if len(non_sys) > 2 and not state.compaction.tier2_failed:
                    compactor_slot = (
                        state.mode.model_slots.get("compactor")
                        or state.active_llm_slot
                        or state.spec.default_slot
                        or "chat.main"
                    )
                    try:
                        outcome = await run.kernel._compaction.maybe_compact_history(
                            llm=state.ctx.llm,
                            compactor_slot=compactor_slot,
                            existing_summary=state.compaction.rolling_summary,
                            history=non_sys,
                            force=True,
                        )
                        if outcome.usage is not None:
                            state.usage.add_usage(outcome.usage, increment_llm_calls=True)
                        if outcome.compacted and outcome.summary:
                            cat = run.kernel._catalog
                            compacted_msgs = [
                                *sys_head,
                                LlmMessage.text("user", f"{cat.summary_section_header}\n{outcome.summary}"),
                                LlmMessage.text("assistant", cat.summary_ack_reply),
                                *outcome.kept_history,
                            ]
                            state.compaction.rolling_summary = outcome.summary
                    except Exception:
                        state.compaction.tier2_failed = True
                target_limit = max(256, int(before_toks * 0.7))
                compacted_msgs, _ = run.kernel._compaction.enforce_overflow_guard(
                    compacted_msgs,
                    hard_limit_tokens=target_limit,
                    ensure_pairing=True,
                )
                state.messages = compacted_msgs
                state.compaction.last_compacted_msg_count = len(state.messages)
                after_toks = estimate_messages_tokens(state.messages)
                if "overflow_retry" not in state.compaction.compacted_layers:
                    state.compaction.compacted_layers.append("overflow_retry")
                yield run.next_frame(
                    "context_compacted",
                    {
                        "beforeTokens": before_toks,
                        "afterTokens": after_toks,
                        "keptMessages": len(state.messages),
                    },
                )
                continue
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
            done_think_ev = {"delta": "", "done": True, "elapsedMs": elapsed_ms}
            if step_thinking_signature:
                done_think_ev["signature"] = step_thinking_signature
            yield run.next_frame("thinking_delta", done_think_ev)

        state.draft_text = "".join(step_text_parts)
        state.draft_thinking = "".join(step_think_parts)
        state.draft_thinking_blocks = step_thinking_blocks
        state.draft_thinking_signature = step_thinking_signature
        state.draft_thought_signatures = step_thought_signatures
        state.draft_source_model = step_source_model
        state.draft_source_api = step_source_api
        state.pending_tool_calls = tuple(step_tool_calls)

        if state.pending_tool_calls:
            f = await run.transition("act_tools", reason=f"step_{step}_act_tools")
            if f is not None:
                yield f
            return

        # 走 exit_gate 分支时统一重置当步思考文本、签名与来源元数据，避免残留至后续重试步
        state.draft_thinking = ""
        state.draft_thinking_blocks = ()
        state.draft_thinking_signature = None
        state.draft_thought_signatures = {}
        state.draft_source_model = ""
        state.draft_source_api = ""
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
        step_think_blocks = state.draft_thinking_blocks
        step_think_sig = state.draft_thinking_signature
        step_thought_sigs = dict(state.draft_thought_signatures)
        step_source_model = state.draft_source_model
        step_source_api = state.draft_source_api

        state.usage.executed_tool_steps += len(step_tool_calls)

        if run.kernel._cfg.reset_monologue_before_tool_calls and step_text:
            yield run.next_frame("content_reset", {"reason": "tool_call_monologue"})

        # 对空或重复 tool_call_id 做确定性重映射，杜绝并发/配对吞掉真实工具结果
        deduped_calls = deduplicate_tool_calls(step_tool_calls, step=state.step)
        norm_calls = [(tc, normalize_tool_args(tc.arguments)) for tc, _orig_id in deduped_calls]
        asst_blocks: list[LlmContentBlock] = []
        if step_think_blocks:
            asst_blocks.extend(step_think_blocks)
        elif step_think:
            asst_blocks.append(
                LlmContentBlock(type="thinking", thinking=step_think, signature=step_think_sig)
            )
        if step_text:
            asst_blocks.append(LlmContentBlock(type="text", text=step_text))
        for (tc, orig_id), (_tc2, norm_args) in zip(deduped_calls, norm_calls, strict=True):
            tc_sig = getattr(tc, "signature", None) or step_thought_sigs.get(orig_id) or step_thought_sigs.get(tc.id)
            asst_blocks.append(
                LlmContentBlock(
                    type="tool_call",
                    call_id=tc.id,
                    name=tc.name,
                    arguments=norm_args,
                    signature=tc_sig,
                )
            )
        asst_meta: dict[str, Any] = {}
        if step_thought_sigs:
            remapped_sigs: dict[str, str] = dict(step_thought_sigs)
            for tc, orig_id in deduped_calls:
                if tc.id != orig_id and orig_id in step_thought_sigs:
                    remapped_sigs[tc.id] = step_thought_sigs[orig_id]
            asst_meta["thought_signatures"] = remapped_sigs
        if step_source_model:
            asst_meta["source_model"] = step_source_model
        if step_source_api:
            asst_meta["source_api"] = step_source_api
        assistant_tool_msg = LlmMessage(role="assistant", blocks=tuple(asst_blocks), metadata=asst_meta)
        state.messages.append(assistant_tool_msg)
        await run.persist([assistant_tool_msg], "assistant_tool_calls")

        state.pending_tool_calls = ()
        state.draft_text = ""
        state.draft_thinking = ""
        state.draft_thinking_blocks = ()
        state.draft_thinking_signature = None
        state.draft_thought_signatures = {}
        state.draft_source_model = ""
        state.draft_source_api = ""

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
