"""System 2 ReAct 主循环执行引擎（严格 KV 前缀保鲜 + 五大 Hook 集成 + SSE v1 事件流）。"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from tidaltolabs.agent_llm import ChatOptions, LlmContentBlock, LlmMessage, TokenUsage, ToolCall
from tidaltolabs.agent_protocol import SseEventFrame, format_sse_frame, parse_sse_frame

from tidaltolabs.agent_core.compaction import ContextGovernance
from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest, TurnInput
from tidaltolabs.agent_core.hooks import (
    DecisionPipeline,
    ExitForceContinue,
    GuardAllow,
    GuardRefuse,
    GuardSuggestMode,
    RouteDirectAnswer,
    RouteDispatchAsync,
    RouteHitlPause,
    ToolPauseHitl,
    ToolShortCircuitErr,
    ToolShortCircuitOk,
)
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.tools import ToolRegistry


@dataclass(frozen=True)
class LoopConfig:
    """主循环执行配置。"""

    budget_nudge_remaining_steps: int = 2
    max_exit_nudges: int = 1
    enable_thinking: bool = True


class AgentLoopEngine:
    """System 2 ReAct 编排主循环，协同 System 0 Hooks 与 ToolRegistry 产出标准 SSE v1 帧。"""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        pipeline: DecisionPipeline,
        compaction: ContextGovernance | None = None,
        config: LoopConfig | None = None,
    ) -> None:
        self._registry = registry
        self._pipeline = pipeline
        self._compaction = compaction or ContextGovernance()
        self._cfg = config or LoopConfig()

    @staticmethod
    def _make_frame(seq: int, event_name: str, payload: dict[str, Any]) -> SseEventFrame:
        data = dict(payload)
        data["seq"] = seq
        raw = format_sse_frame(event_name, data)
        return parse_sse_frame(raw)

    async def stream_turn(
        self,
        turn: TurnInput,
        mode: ModeSpec,
        ctx: AgentContext,
        *,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[SseEventFrame]:
        """执行单轮对话控制流并持续产出强类型 SSE v1 事件帧。"""
        seq = 0

        def next_frame(event_name: str, payload: dict[str, Any]) -> SseEventFrame:
            nonlocal seq
            seq += 1
            return self._make_frame(seq, event_name, payload)

        async def _cancelled() -> bool:
            return bool(is_cancelled is not None and await is_cancelled())

        # 模式准入检查
        mode.access_policy.check_mode_access(mode.name, ctx.principal)

        yield next_frame(
            "run_started",
            {
                "runId": ctx.run_id,
                "conversationUid": ctx.conversation_uid,
                "mode": mode.name,
            },
        )

        # 1. System 0 PreTurnGuardHook
        guard_verdict = await self._pipeline.run_pre_turn_guards(turn, mode, ctx)
        if isinstance(guard_verdict, GuardRefuse):
            yield next_frame("content_delta", {"delta": guard_verdict.message})
            yield next_frame(
                "done",
                {"finishReason": "refused", "usage": {}, "telemetry": {"errorCode": guard_verdict.error_code}},
            )
            return
        if isinstance(guard_verdict, GuardSuggestMode):
            yield next_frame("content_delta", {"delta": guard_verdict.message})
            yield next_frame(
                "done",
                {"finishReason": "refused", "usage": {}, "telemetry": {"suggestedMode": guard_verdict.target_mode}},
            )
            return
        assert isinstance(guard_verdict, GuardAllow)

        # 2. System 0 TurnRouterHook
        route_verdict = await self._pipeline.run_turn_routers(turn, mode, ctx)
        if isinstance(route_verdict, RouteDirectAnswer):
            for art in route_verdict.artifacts:
                ev_name = str(art.get("event") or "chart")
                ev_data = dict(art.get("data") or art)
                yield next_frame(ev_name, ev_data)
            yield next_frame("content_delta", {"delta": route_verdict.content})
            yield next_frame("done", {"finishReason": "stop", "usage": {}, "telemetry": guard_verdict.enriched_signals})
            return

        if isinstance(route_verdict, RouteHitlPause):
            yield next_frame("hitl_request", route_verdict.request.model_dump(by_alias=True, exclude_none=True))
            yield next_frame("done", {"finishReason": "hitl_paused", "usage": {}})
            return

        if isinstance(route_verdict, RouteDispatchAsync):
            yield next_frame(
                "async_task_created",
                {
                    "taskUid": str(route_verdict.payload.get("taskUid") or f"tsk_{uuid.uuid4().hex[:10]}"),
                    "taskType": route_verdict.task_kind,
                    "title": str(route_verdict.payload.get("title") or route_verdict.task_kind),
                    "status": "queued",
                    "summaryPayload": route_verdict.payload,
                },
            )
            yield next_frame("content_delta", {"delta": route_verdict.immediate_reply})
            yield next_frame("done", {"finishReason": "stop", "usage": {}, "telemetry": guard_verdict.enriched_signals})
            return

        # 3. 构造前缀不可变上下文（messages[0] 与静态 tools 全轮锁定不变）
        system_prefix = mode.resolve_system_prompt(ctx)
        visible_tools = self._registry.list_tools(mode, ctx)
        openai_tools = self._registry.to_openai_tools(visible_tools)
        suffix_blocks = list(route_verdict.user_directives)
        if turn.hitl_resolution is not None:
            h_res = turn.hitl_resolution
            suffix_blocks.append(
                f"[系统 HITL 交互确认回执] request_id={h_res.request_id}, "
                f"selected_option_id={h_res.selected_option_id}, "
                f"approved={h_res.approved}, "
                f"payload={json.dumps(h_res.payload, ensure_ascii=False)}"
            )
        messages = self._compaction.build_initial_messages(
            system_prefix=system_prefix,
            history=turn.history,
            user_message=turn.message,
            context_summary=turn.context_summary,
            user_suffix_blocks=suffix_blocks,
        )

        chat_client = ctx.llm.chat(mode.model_slots.get("main", "chat.main"))
        total_prompt = 0
        total_completion = 0
        total_cached = 0
        max_steps = max(1, mode.default_max_steps)
        exit_nudge_count = 0
        finish_reason = "stop"
        final_answer_text = ""

        def _usage_dict() -> dict[str, int]:
            return {
                "promptTokens": total_prompt,
                "completionTokens": total_completion,
                "totalTokens": total_prompt + total_completion,
                "cachedTokens": total_cached,
            }

        # 4. System 2 ReAct 循环
        step = 0
        while step < max_steps:
            if await _cancelled():
                finish_reason = "cancelled"
                break

            step += 1
            messages, _ = self._compaction.maybe_micro_compact(messages)
            messages, _ = self._compaction.enforce_overflow_guard(messages)

            remaining = max_steps - step + 1
            if remaining == self._cfg.budget_nudge_remaining_steps and step > 1:
                notes = ctx.working_memory.render_pinned_notes()
                nudge = f"[系统预算提示] 仅剩约 {remaining} 步预算，请尽快收敛结论。"
                if notes:
                    nudge = f"{nudge}\n\n{notes}"
                messages.append(LlmMessage.text("user", nudge))

            step_text_parts: list[str] = []
            step_think_parts: list[str] = []
            step_tool_calls: tuple[ToolCall, ...] = ()
            step_usage = TokenUsage()
            cancelled_mid_stream = False

            async for chunk in chat_client.stream(
                messages,
                tools=openai_tools,
                options=ChatOptions(enable_thinking=self._cfg.enable_thinking),
            ):
                if await _cancelled():
                    cancelled_mid_stream = True
                    break
                if chunk.kind == "thinking_delta" and chunk.delta:
                    step_think_parts.append(chunk.delta)
                    yield next_frame("thinking_delta", {"delta": chunk.delta})
                elif chunk.kind == "content_delta" and chunk.delta:
                    step_text_parts.append(chunk.delta)
                    yield next_frame("content_delta", {"delta": chunk.delta})
                elif chunk.kind == "done":
                    step_tool_calls = chunk.tool_calls
                    if chunk.usage is not None:
                        step_usage = chunk.usage

            total_prompt += step_usage.prompt_tokens
            total_completion += step_usage.completion_tokens
            total_cached += step_usage.cached_tokens

            if cancelled_mid_stream:
                finish_reason = "cancelled"
                break

            step_text = "".join(step_text_parts)
            step_think = "".join(step_think_parts)

            if not step_tool_calls:
                gate_verdict = await self._pipeline.run_pre_exit_gates(step_text, mode, ctx)
                if isinstance(gate_verdict, ExitForceContinue) and exit_nudge_count < self._cfg.max_exit_nudges:
                    exit_nudge_count += 1
                    if step_text:
                        yield next_frame("content_reset", {"reason": "exit_nudge_retry"})
                    messages.append(LlmMessage.text("assistant", step_text))
                    messages.append(LlmMessage.text("user", gate_verdict.nudge_message))
                    continue
                final_answer_text = gate_verdict.final_text if hasattr(gate_verdict, "final_text") else step_text
                if step_text and final_answer_text != step_text:
                    yield next_frame("content_reset", {"reason": "exit_gate_rewrite"})
                    if final_answer_text:
                        yield next_frame("content_delta", {"delta": final_answer_text})
                break

            # 记录 assistant 工具调用消息
            asst_blocks: list[LlmContentBlock] = []
            if step_think:
                asst_blocks.append(LlmContentBlock(type="thinking", thinking=step_think))
            if step_text:
                asst_blocks.append(LlmContentBlock(type="text", text=step_text))
            for tc in step_tool_calls:
                asst_blocks.append(
                    LlmContentBlock(type="tool_call", call_id=tc.id, name=tc.name, arguments=tc.arguments)
                )
            messages.append(LlmMessage(role="assistant", blocks=tuple(asst_blocks)))

            abort_triggered = False
            for tc in step_tool_calls:
                if await _cancelled():
                    abort_triggered = True
                    finish_reason = "cancelled"
                    break
                step_id = f"step_{step}_{tc.id or uuid.uuid4().hex[:6]}"
                spec = self._registry.get(tc.name)
                yield next_frame(
                    "step_start",
                    {
                        "stepId": step_id,
                        "toolName": tc.name,
                        "title": (spec.title or spec.name) if spec else tc.name,
                        "stage": spec.stage if spec else "",
                    },
                )

                call_req = ToolCallRequest(call_id=tc.id, name=tc.name, arguments=tc.arguments)
                t0 = time.monotonic()
                before_verdict = await self._pipeline.run_before_tool(call_req, spec, mode, ctx)

                if isinstance(before_verdict, ToolPauseHitl):
                    yield next_frame(
                        "step_end",
                        {
                            "stepId": step_id,
                            "status": "blocked",
                            "latencyMs": int((time.monotonic() - t0) * 1000),
                            "summary": "等待用户交互确认",
                        },
                    )
                    yield next_frame(
                        "hitl_request",
                        before_verdict.request.model_dump(by_alias=True, exclude_none=True),
                    )
                    yield next_frame(
                        "done",
                        {
                            "finishReason": "hitl_paused",
                            "usage": {
                                "promptTokens": total_prompt,
                                "completionTokens": total_completion,
                                "totalTokens": total_prompt + total_completion,
                                "cachedTokens": total_cached,
                            },
                        },
                    )
                    return

                if isinstance(before_verdict, ToolShortCircuitOk):
                    obs_text = before_verdict.observation
                    yield next_frame(
                        "step_end",
                        {
                            "stepId": step_id,
                            "status": "cached",
                            "latencyMs": int((time.monotonic() - t0) * 1000),
                            "summary": "命中本轮工作记忆缓存",
                        },
                    )
                    blocks = (
                        LlmContentBlock(type="tool_result", call_id=tc.id, name=tc.name, content=obs_text),
                    )
                    messages.append(LlmMessage(role="tool", blocks=blocks))
                    continue

                if isinstance(before_verdict, ToolShortCircuitErr):
                    obs_text = before_verdict.hint
                    yield next_frame(
                        "step_end",
                        {
                            "stepId": step_id,
                            "status": "blocked",
                            "latencyMs": int((time.monotonic() - t0) * 1000),
                            "errorCode": before_verdict.error_code,
                        },
                    )
                    messages.append(
                        LlmMessage(
                            role="tool",
                            blocks=(
                                LlmContentBlock(
                                    type="tool_result",
                                    call_id=tc.id,
                                    name=tc.name,
                                    content=obs_text,
                                    is_error=True,
                                ),
                            ),
                        )
                    )
                    continue

                eff_args = before_verdict.override_args if before_verdict.override_args is not None else tc.arguments
                event_queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

                async def _sink(
                    ev_name: str,
                    ev_payload: dict[str, Any],
                    _q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = event_queue,
                ) -> None:
                    await _q.put((ev_name, ev_payload))

                prev_step_id = ctx.current_step_id
                prev_sink = ctx.event_sink
                ctx.current_step_id = step_id
                ctx.event_sink = _sink

                async def _run_dispatch(
                    _name: str = tc.name,
                    _args: dict[str, Any] = eff_args,
                    _q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = event_queue,
                ) -> Any:
                    try:
                        return await self._registry.dispatch(_name, _args, mode, ctx)
                    finally:
                        await _q.put(None)

                dispatch_task = asyncio.create_task(_run_dispatch())
                try:
                    while True:
                        item = await event_queue.get()
                        if item is None:
                            break
                        ev_name, ev_data = item
                        yield next_frame(ev_name, ev_data)
                    exec_res = await dispatch_task
                finally:
                    ctx.current_step_id = prev_step_id
                    ctx.event_sink = prev_sink

                after_outcome = await self._pipeline.run_after_tool(
                    ToolCallRequest(call_id=tc.id, name=tc.name, arguments=eff_args, scope_key=exec_res.scope_key),
                    exec_res,
                    spec,
                    mode,
                    ctx,
                )

                for extra_ev in after_outcome.extra_events:
                    ev_type = str(extra_ev.get("event") or "chart")
                    ev_payload = dict(extra_ev.get("data") or extra_ev)
                    if ev_type == "chart" and ev_payload.get("chartId"):
                        ctx.extras.setdefault("emitted_chart_ids", set()).add(str(ev_payload["chartId"]))
                    yield next_frame(ev_type, ev_payload)

                yield next_frame(
                    "step_end",
                    {
                        "stepId": step_id,
                        "status": "ok" if exec_res.ok else "error",
                        "latencyMs": int((time.monotonic() - t0) * 1000),
                        "errorCode": None if exec_res.ok else exec_res.error_code,
                    },
                )

                compact_obs = self._compaction.compact_tool_output(after_outcome.observation_text)
                messages.append(
                    LlmMessage(
                        role="tool",
                        blocks=(
                            LlmContentBlock(
                                type="tool_result",
                                call_id=tc.id,
                                name=tc.name,
                                content=compact_obs,
                                is_error=not exec_res.ok,
                            ),
                        ),
                    )
                )
                if after_outcome.abort_loop:
                    abort_triggered = True
                    finish_reason = "max_steps"
                    break

            if abort_triggered:
                break
        else:
            finish_reason = "max_steps"

        # 5. 达到最大步数或熔断中止但未形成总结时，触发无工具安全收口
        if not final_answer_text and finish_reason == "max_steps":
            notes = ctx.working_memory.render_pinned_notes()
            summary_prompt = "推理步骤已达上限，请严格基于已取得的客观结果直接给出完整、清晰的最终总结。"
            if notes:
                summary_prompt = f"{summary_prompt}\n\n{notes}"
            resp = await chat_client.complete(
                messages + [LlmMessage.text("user", summary_prompt)],
                tools=(),
                options=ChatOptions(enable_thinking=False),
            )
            total_prompt += resp.usage.prompt_tokens
            total_completion += resp.usage.completion_tokens
            total_cached += resp.usage.cached_tokens
            gate_out = await self._pipeline.run_pre_exit_gates(resp.content, mode, ctx)
            final_text = gate_out.final_text if hasattr(gate_out, "final_text") else resp.content
            if final_text:
                yield next_frame("content_delta", {"delta": final_text})

        yield next_frame(
            "done",
            {
                "finishReason": finish_reason,
                "usage": _usage_dict(),
                "telemetry": guard_verdict.enriched_signals,
            },
        )
