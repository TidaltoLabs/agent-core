"""System 2 ReAct 主循环执行引擎（严格 KV 前缀保鲜 + 五大 Hook 集成 + 并发分组限流 + SSE v1 事件流）。"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from tidaltolabs.agent_llm import ChatOptions, LlmContentBlock, LlmMessage, TokenUsage, ToolCall
from tidaltolabs.agent_protocol import SseEventFrame, build_sse_frame

from tidaltolabs.agent_core.compaction import ContextGovernance, estimate_messages_tokens
from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest, ToolResult, TurnInput
from tidaltolabs.agent_core.hooks import (
    AfterToolOutcome,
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
from tidaltolabs.agent_core.output_guard import (
    OutputRetryPolicy,
    OutputSurfaceGuard,
    StructuredFallbackBuilder,
)
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.tools import ToolAuditEvent, ToolRegistry, ToolSpec


def _make_queue_sink(
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None],
) -> Callable[[str, dict[str, Any]], Awaitable[None]]:
    """构造绑定独立异步队列的事件推送回调。"""

    async def _sink(ev_name: str, ev_payload: dict[str, Any]) -> None:
        await queue.put((ev_name, ev_payload))

    return _sink


#: 步前外部消息注入回调（入参：当前 step_index 与 ctx，返回待追加到消息序列的 LlmMessage 列表）
BeforeStepCallback = Callable[[int, AgentContext], Awaitable[Sequence[LlmMessage]]]
#: 步级消息持久化回调（入参：刚产出的消息序列与节点类型如 assistant_tool_calls/tool_results/final_answer）
OnStepPersistedCallback = Callable[[Sequence[LlmMessage], str], Awaitable[None]]


@dataclass(frozen=True)
class ThinkingDowngradePolicy:
    """推理过程渐进降级策略（按步数阈值或上下文占比动态关闭 Thinking）。"""

    downgrade_after_step: int | None = None
    downgrade_on_context_ratio: float | None = None
    max_context_tokens: int = 32000

    def should_enable_thinking(self, *, base_enable: bool, step: int, estimated_tokens: int) -> bool:
        if not base_enable:
            return False
        if self.downgrade_after_step is not None and step > self.downgrade_after_step:
            return False
        if (
            self.downgrade_on_context_ratio is not None
            and self.max_context_tokens > 0
            and (estimated_tokens / self.max_context_tokens) >= self.downgrade_on_context_ratio
        ):
            return False
        return True


def _normalize_tool_args(raw_args: Any) -> dict[str, Any]:
    """将畸形或字符串形式的工具参数统一归一化为 dict。"""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {}
    return {}


@dataclass(frozen=True)
class LoopConfig:
    """主循环执行配置（支持按并发分组限流、思考降级、输出守卫与独白控制）。"""

    budget_nudge_remaining_steps: int = 2
    budget_nudge_steps: tuple[int, ...] = ()
    max_exit_nudges: int = 1
    max_empty_retries: int = 1
    enable_thinking: bool = True
    thinking_policy: ThinkingDowngradePolicy | None = None
    reset_monologue_before_tool_calls: bool = False
    concurrency_limits: Mapping[str, int] = field(default_factory=dict)
    max_parallel_tools: int = 8
    output_retry_policy: OutputRetryPolicy = field(default_factory=OutputRetryPolicy)
    surface_guard: OutputSurfaceGuard | None = None
    fallback_builder: StructuredFallbackBuilder | None = None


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
        return build_sse_frame(seq, event_name, payload)

    def _resolve_visible_tools(
        self,
        mode: ModeSpec,
        ctx: AgentContext,
        *,
        route_hints: Mapping[str, Any] | None = None,
    ) -> list[ToolSpec]:
        """按 active_packs / initial_packs 与 extra_tool_names 解析当前可见工具；未限定时全量可见。"""
        packs = ctx.metadata.get("active_packs")
        if packs is None and route_hints is not None:
            packs = route_hints.get("initial_packs")
        extra_names = tuple(ctx.metadata.get("extra_tool_names") or ())

        if packs is None and not extra_names:
            return self._registry.list_tools(mode, ctx)

        selected: list[ToolSpec] = []
        seen: set[str] = set()
        if packs is not None:
            for spec in self._registry.list_tools(mode, ctx, packs=packs):
                if spec.name not in seen:
                    selected.append(spec)
                    seen.add(spec.name)
        if extra_names:
            extra_set = set(extra_names)
            for spec in self._registry.list_tools(mode, ctx):
                if spec.name in extra_set and spec.name not in seen:
                    selected.append(spec)
                    seen.add(spec.name)
        return selected

    @staticmethod
    def _should_refresh_tools(
        ctx: AgentContext,
        outcome: AfterToolOutcome,
        exec_res: ToolResult | None = None,
    ) -> bool:
        flag = bool(outcome.refresh_tools)
        if ctx.metadata.pop("_refresh_tools", False):
            flag = True
        if outcome.result_summary and outcome.result_summary.get("refresh_tools"):
            flag = True
        if exec_res is not None and isinstance(exec_res.summary, Mapping) and exec_res.summary.get("refresh_tools"):
            flag = True
        return flag

    async def _emit_short_circuit_audit(
        self,
        *,
        tc: ToolCall,
        norm_args: dict[str, Any],
        spec: ToolSpec | None,
        step_id: str,
        t0: float,
        ctx: AgentContext,
        status: str,
        ok: bool,
        error_code: str | None = None,
        reject_reason: str | None = None,
    ) -> None:
        """为前置 Hook 短路（缓存命中 / 拦截 / HITL 暂停）补发标准化工具审计事件。"""
        audit_ctx = replace(ctx, current_step_id=step_id)
        await self._registry.emit_audit_event(
            ToolAuditEvent(
                tool_name=tc.name,
                pack=spec.pack if spec is not None else "core",
                risk_level=spec.risk_level.value if spec is not None else "read",
                status=status,  # type: ignore[arg-type]
                ok=ok,
                latency_ms=int((time.monotonic() - t0) * 1000),
                error_code=error_code,
                reject_reason=reject_reason,
                args_summary=dict(norm_args),
                step_id=step_id,
                parent_step_id=ctx.parent_step_id,
                subagent_id=ctx.subagent_id,
                phase=ctx.phase or (spec.stage if spec is not None else ""),
            ),
            audit_ctx,
        )

    async def _resolve_short_circuit_verdict(
        self,
        *,
        verdict: ToolShortCircuitOk | ToolShortCircuitErr,
        tc: ToolCall,
        norm_args: dict[str, Any],
        spec: ToolSpec | None,
        step_id: str,
        t0: float,
        ctx: AgentContext,
    ) -> tuple[dict[str, Any], LlmMessage]:
        """统一处理前置 Hook 短路裁决（缓存命中/参数拦截）：补发审计、构造 step_end 与 tool_result 消息。"""
        latency_ms = int((time.monotonic() - t0) * 1000)
        if isinstance(verdict, ToolShortCircuitOk):
            await self._emit_short_circuit_audit(
                tc=tc,
                norm_args=norm_args,
                spec=spec,
                step_id=step_id,
                t0=t0,
                ctx=ctx,
                status="cached",
                ok=True,
            )
            step_end_payload: dict[str, Any] = {
                "stepId": step_id,
                "status": "cached",
                "latencyMs": latency_ms,
                "summary": "命中本轮工作记忆缓存",
            }
            tool_msg = LlmMessage(
                role="tool",
                blocks=(
                    LlmContentBlock(
                        type="tool_result",
                        call_id=tc.id,
                        name=tc.name,
                        content=verdict.observation,
                    ),
                ),
            )
            return step_end_payload, tool_msg

        await self._emit_short_circuit_audit(
            tc=tc,
            norm_args=norm_args,
            spec=spec,
            step_id=step_id,
            t0=t0,
            ctx=ctx,
            status="blocked",
            ok=False,
            error_code=verdict.error_code,
            reject_reason=verdict.error_code,
        )
        step_end_payload = {
            "stepId": step_id,
            "status": "blocked",
            "latencyMs": latency_ms,
            "errorCode": verdict.error_code,
        }
        tool_msg = LlmMessage(
            role="tool",
            blocks=(
                LlmContentBlock(
                    type="tool_result",
                    call_id=tc.id,
                    name=tc.name,
                    content=verdict.hint,
                    is_error=True,
                ),
            ),
        )
        return step_end_payload, tool_msg

    def _finalize_after_outcome(
        self,
        *,
        tc: ToolCall,
        spec: ToolSpec | None,
        step_id: str,
        t0: float,
        exec_res: ToolResult,
        after_outcome: AfterToolOutcome,
        ctx: AgentContext,
    ) -> tuple[list[tuple[str, dict[str, Any]]], LlmMessage, AfterToolOutcome]:
        """统一收敛工具后检产物、自愈重试、step_end 状态及上下文压缩消息（消除串/并发重复逻辑）。"""
        emitted: list[tuple[str, dict[str, Any]]] = []
        for extra_ev in after_outcome.extra_events:
            ev_type = str(extra_ev.get("event") or "chart")
            ev_payload = dict(extra_ev.get("data") or extra_ev)
            if ev_type == "chart" and ev_payload.get("chartId"):
                ctx.extras.setdefault("emitted_chart_ids", set()).add(str(ev_payload["chartId"]))
            emitted.append((ev_type, ev_payload))

        for retry_ev in after_outcome.step_retries:
            emitted.append(
                (
                    "step_retry",
                    {
                        "stepId": step_id,
                        **dict(retry_ev),
                    },
                )
            )

        end_status = after_outcome.step_status_override or ("ok" if exec_res.ok else "error")
        step_end_payload: dict[str, Any] = {
            "stepId": step_id,
            "status": end_status,
            "latencyMs": int((time.monotonic() - t0) * 1000),
            "ok": exec_res.ok,
            "toolCallId": tc.id,
            "masked": after_outcome.masked,
            "errorCode": None if exec_res.ok else exec_res.error_code,
        }
        if after_outcome.result_summary is not None:
            step_end_payload["resultSummary"] = after_outcome.result_summary
        if isinstance(exec_res.summary, Mapping) and exec_res.summary.get("brief"):
            step_end_payload["summary"] = str(exec_res.summary["brief"])
        emitted.append(("step_end", step_end_payload))

        compact_obs = self._compaction.compact_tool_output(
            after_outcome.observation_text,
            max_chars=after_outcome.max_observation_chars,
        )
        tool_msg = LlmMessage(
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
        return emitted, tool_msg, after_outcome

    async def stream_turn(
        self,
        turn: TurnInput,
        mode: ModeSpec,
        ctx: AgentContext,
        *,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
        before_step: BeforeStepCallback | None = None,
        on_step_persisted: OnStepPersistedCallback | None = None,
    ) -> AsyncIterator[SseEventFrame]:
        """执行单轮对话控制流并持续产出强类型 SSE v1 事件帧。"""
        turn_started = time.monotonic()
        seq = 0

        def next_frame(event_name: str, payload: dict[str, Any]) -> SseEventFrame:
            nonlocal seq
            seq += 1
            return self._make_frame(seq, event_name, payload)

        async def _cancelled() -> bool:
            return bool(is_cancelled is not None and await is_cancelled())

        async def _persist(msgs: Sequence[LlmMessage], kind: str) -> None:
            if on_step_persisted is not None and msgs:
                await on_step_persisted(msgs, kind)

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
                {
                    "finishReason": "refused",
                    "usage": {},
                    "telemetry": {"errorCode": guard_verdict.error_code},
                    "totalMs": int((time.monotonic() - turn_started) * 1000),
                    "totalSteps": 0,
                },
            )
            return
        if isinstance(guard_verdict, GuardSuggestMode):
            yield next_frame("content_delta", {"delta": guard_verdict.message})
            yield next_frame(
                "done",
                {
                    "finishReason": "refused",
                    "usage": {},
                    "telemetry": {"suggestedMode": guard_verdict.target_mode},
                    "totalMs": int((time.monotonic() - turn_started) * 1000),
                    "totalSteps": 0,
                },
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
            await _persist([LlmMessage.text("assistant", route_verdict.content)], "final_answer")
            yield next_frame(
                "done",
                {
                    "finishReason": "stop",
                    "usage": {},
                    "telemetry": guard_verdict.enriched_signals,
                    "totalMs": int((time.monotonic() - turn_started) * 1000),
                    "totalSteps": 0,
                },
            )
            return

        if isinstance(route_verdict, RouteHitlPause):
            yield next_frame("hitl_request", route_verdict.request.model_dump(by_alias=True, exclude_none=True))
            yield next_frame(
                "done",
                {
                    "finishReason": "hitl_paused",
                    "usage": {},
                    "telemetry": guard_verdict.enriched_signals,
                    "totalMs": int((time.monotonic() - turn_started) * 1000),
                    "totalSteps": 0,
                },
            )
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
            await _persist([LlmMessage.text("assistant", route_verdict.immediate_reply)], "final_answer")
            yield next_frame(
                "done",
                {
                    "finishReason": "stop",
                    "usage": {},
                    "telemetry": guard_verdict.enriched_signals,
                    "totalMs": int((time.monotonic() - turn_started) * 1000),
                    "totalSteps": 0,
                },
            )
            return

        # 3. 构造前缀不可变上下文（未触发渐进刷新时 openai_tools 整轮锁定保持 KV 前缀命中）
        system_prefix = mode.resolve_system_prompt(ctx)
        route_hints = route_verdict.candidate_hints if hasattr(route_verdict, "candidate_hints") else None
        if route_hints and "initial_packs" in route_hints and "active_packs" not in ctx.metadata:
            ctx.metadata["active_packs"] = list(route_hints["initial_packs"])
        visible_tools = self._resolve_visible_tools(mode, ctx, route_hints=route_hints)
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
        empty_retry_count = 0
        malformed_retry_count = 0
        executed_tool_steps = 0
        malformed_draft_exhausted = False
        finish_reason = "stop"
        abort_reason_detail: str | None = None
        final_answer_text = ""
        nudge_thresholds = set(self._cfg.budget_nudge_steps)
        if self._cfg.budget_nudge_remaining_steps > 0:
            nudge_thresholds.add(self._cfg.budget_nudge_remaining_steps)

        parallel_sem = asyncio.Semaphore(max(1, int(self._cfg.max_parallel_tools)))
        group_sems: dict[str, asyncio.Semaphore] = {
            str(grp): asyncio.Semaphore(max(1, int(lim)))
            for grp, lim in self._cfg.concurrency_limits.items()
        }

        def _usage_dict() -> dict[str, int]:
            return {
                "promptTokens": total_prompt,
                "completionTokens": total_completion,
                "totalTokens": total_prompt + total_completion,
                "cachedTokens": total_cached,
            }

        def _step_start_payload(
            step_idx: int,
            step_id: str,
            tc_obj: ToolCall,
            spec_obj: ToolSpec | None,
        ) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "stepId": step_id,
                "toolName": tc_obj.name,
                "title": spec_obj.effective_display_title if spec_obj else tc_obj.name,
                "stage": spec_obj.stage if spec_obj else "",
                "stepIndex": step_idx,
                "toolCallId": tc_obj.id,
            }
            if spec_obj is not None:
                if spec_obj.pack:
                    payload["category"] = spec_obj.pack
                if spec_obj.is_hidden_in_ui:
                    payload["hidden"] = True
                if spec_obj.is_meta:
                    payload["isMeta"] = True
            return payload

        # 4. System 2 ReAct 循环
        step = 0
        while step < max_steps:
            if await _cancelled():
                finish_reason = "cancelled"
                break

            step += 1
            messages, _ = self._compaction.maybe_micro_compact(
                messages,
                trigger_tokens=ctx.metadata.get("_micro_compact_trigger_tokens"),
            )
            messages, _ = self._compaction.enforce_overflow_guard(
                messages,
                hard_limit_tokens=ctx.metadata.get("_overflow_hard_limit_tokens"),
                ensure_pairing=True,
            )

            if before_step is not None:
                injected = list(await before_step(step, ctx))
                if injected:
                    messages.extend(injected)

            remaining = max_steps - step + 1
            if remaining in nudge_thresholds and step > 1:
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
            think_started_at: float | None = None
            think_done_emitted = False

            eff_enable_thinking = self._cfg.enable_thinking
            if self._cfg.thinking_policy is not None:
                eff_enable_thinking = self._cfg.thinking_policy.should_enable_thinking(
                    base_enable=self._cfg.enable_thinking,
                    step=step,
                    estimated_tokens=estimate_messages_tokens(messages),
                )

            async for chunk in chat_client.stream(
                messages,
                tools=openai_tools,
                options=ChatOptions(enable_thinking=eff_enable_thinking),
            ):
                if await _cancelled():
                    cancelled_mid_stream = True
                    break
                if chunk.kind == "thinking_delta" and chunk.delta:
                    if think_started_at is None:
                        think_started_at = time.monotonic()
                    step_think_parts.append(chunk.delta)
                    yield next_frame("thinking_delta", {"delta": chunk.delta})
                elif chunk.kind == "content_delta" and chunk.delta:
                    if step_think_parts and not think_done_emitted:
                        elapsed_ms = int((time.monotonic() - (think_started_at or time.monotonic())) * 1000)
                        yield next_frame("thinking_delta", {"delta": "", "done": True, "elapsedMs": elapsed_ms})
                        think_done_emitted = True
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

            if step_think_parts and not think_done_emitted:
                elapsed_ms = int((time.monotonic() - (think_started_at or time.monotonic())) * 1000)
                yield next_frame("thinking_delta", {"delta": "", "done": True, "elapsedMs": elapsed_ms})

            step_text = "".join(step_text_parts)
            step_think = "".join(step_think_parts)

            if not step_tool_calls:
                retry_policy = self._cfg.output_retry_policy
                inspection = retry_policy.inspect_draft(step_text)
                if inspection.is_malformed_draft and step_text:
                    yield next_frame("content_reset", {"reason": "internal_draft_intercept"})

                can_retry = False
                if inspection.is_empty:
                    eff_empty_cap = min(max(0, int(self._cfg.max_empty_retries)), max(0, int(retry_policy.max_retries)))
                    can_retry = retry_policy.enabled and (step < max_steps) and empty_retry_count < eff_empty_cap
                    if can_retry:
                        empty_retry_count += 1
                elif inspection.is_malformed_draft:
                    can_retry = retry_policy.should_retry(
                        inspection,
                        retry_count=malformed_retry_count,
                        has_remaining_step_budget=(step < max_steps),
                    )
                    if can_retry:
                        malformed_retry_count += 1

                if can_retry:
                    messages.append(
                        LlmMessage.text(
                            "user",
                            retry_policy.build_retry_instruction(
                                inspection,
                                executed_tool_steps=executed_tool_steps,
                            ),
                        )
                    )
                    continue

                if inspection.is_malformed_draft:
                    malformed_draft_exhausted = True
                    final_answer_text = ""
                    break

                gate_verdict = await self._pipeline.run_pre_exit_gates(step_text, mode, ctx)
                if isinstance(gate_verdict, ExitForceContinue) and exit_nudge_count < self._cfg.max_exit_nudges:
                    exit_nudge_count += 1
                    if step_text:
                        yield next_frame("content_reset", {"reason": "exit_nudge_retry"})
                    messages.append(LlmMessage.text("assistant", step_text))
                    messages.append(LlmMessage.text("user", gate_verdict.nudge_message))
                    continue
                final_answer_text = gate_verdict.final_text if hasattr(gate_verdict, "final_text") else step_text
                if self._cfg.surface_guard is not None:
                    final_answer_text = self._cfg.surface_guard.clean(final_answer_text, mode=mode.name)
                if step_text and final_answer_text != step_text:
                    yield next_frame("content_reset", {"reason": "exit_gate_rewrite"})
                    if final_answer_text:
                        yield next_frame("content_delta", {"delta": final_answer_text})
                if final_answer_text:
                    await _persist([LlmMessage.text("assistant", final_answer_text)], "final_answer")
                break

            executed_tool_steps += len(step_tool_calls)
            ctx.extras["_executed_tool_steps"] = executed_tool_steps

            if self._cfg.reset_monologue_before_tool_calls and step_text:
                yield next_frame("content_reset", {"reason": "tool_call_monologue"})

            norm_calls: list[tuple[ToolCall, dict[str, Any]]] = [
                (tc, _normalize_tool_args(tc.arguments)) for tc in step_tool_calls
            ]
            asst_blocks: list[LlmContentBlock] = []
            if step_think:
                asst_blocks.append(LlmContentBlock(type="thinking", thinking=step_think))
            if step_text:
                asst_blocks.append(LlmContentBlock(type="text", text=step_text))
            for tc, norm_args in norm_calls:
                asst_blocks.append(
                    LlmContentBlock(type="tool_call", call_id=tc.id, name=tc.name, arguments=norm_args)
                )
            assistant_tool_msg = LlmMessage(role="assistant", blocks=tuple(asst_blocks))
            messages.append(assistant_tool_msg)
            # 必须在 run_before_tool（可能触发 ToolPauseHitl）之前落库 assistant(tool_calls)
            await _persist([assistant_tool_msg], "assistant_tool_calls")

            # 将连续且无重复签名的 concurrency_safe 工具聚合成并发批次；写工具/重复签名保持严格串行
            batches: list[tuple[bool, list[tuple[ToolCall, dict[str, Any], ToolSpec | None]]]] = []
            cur_sigs: set[tuple[str, str]] = set()
            for tc, norm_args in norm_calls:
                spec = self._registry.get(tc.name)
                safe = bool(spec is not None and spec.is_concurrency_safe)
                sig = (tc.name, json.dumps(norm_args, ensure_ascii=False, sort_keys=True, default=str))
                if safe and batches and batches[-1][0] and sig not in cur_sigs:
                    batches[-1][1].append((tc, norm_args, spec))
                    cur_sigs.add(sig)
                elif safe:
                    batches.append((True, [(tc, norm_args, spec)]))
                    cur_sigs = {sig}
                else:
                    batches.append((False, [(tc, norm_args, spec)]))
                    cur_sigs = set()

            abort_triggered = False
            needs_refresh = False
            handled_call_ids: set[str] = set()

            async def _fill_unhandled_tool_calls(
                reason_text: str,
                _norm_calls: Sequence[tuple[ToolCall, dict[str, Any]]] = norm_calls,
                _handled: set[str] = handled_call_ids,
                _messages: list[LlmMessage] = messages,
            ) -> None:
                missing_msgs = [
                    LlmMessage(
                        role="tool",
                        blocks=(
                            LlmContentBlock(
                                type="tool_result",
                                call_id=tc_item.id,
                                name=tc_item.name,
                                content=reason_text,
                                is_error=True,
                            ),
                        ),
                    )
                    for tc_item, _na in _norm_calls
                    if tc_item.id and tc_item.id not in _handled
                ]
                if missing_msgs:
                    for tc_item, _na in _norm_calls:
                        if tc_item.id:
                            _handled.add(tc_item.id)
                    _messages.extend(missing_msgs)
                    await _persist(missing_msgs, "tool_results")

            for is_concurrent_batch, items in batches:
                if await _cancelled():
                    abort_triggered = True
                    finish_reason = "cancelled"
                    await _fill_unhandled_tool_calls("（本轮对话已被用户取消，此工具调用未执行。）")
                    break

                if not is_concurrent_batch or len(items) < 2:
                    tc, norm_args, spec = items[0]
                    step_id = f"step_{step}_{tc.id or uuid.uuid4().hex[:6]}"
                    yield next_frame("step_start", _step_start_payload(step, step_id, tc, spec))

                    call_req = ToolCallRequest(call_id=tc.id, name=tc.name, arguments=norm_args)
                    t0 = time.monotonic()
                    before_verdict = await self._pipeline.run_before_tool(call_req, spec, mode, ctx)

                    if isinstance(before_verdict, ToolPauseHitl):
                        await self._emit_short_circuit_audit(
                            tc=tc,
                            norm_args=norm_args,
                            spec=spec,
                            step_id=step_id,
                            t0=t0,
                            ctx=ctx,
                            status="blocked",
                            ok=False,
                            reject_reason="HITL_APPROVAL_REQUIRED",
                        )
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
                                "usage": _usage_dict(),
                                "telemetry": guard_verdict.enriched_signals,
                                "totalMs": int((time.monotonic() - turn_started) * 1000),
                                "totalSteps": step,
                            },
                        )
                        return

                    if isinstance(before_verdict, (ToolShortCircuitOk, ToolShortCircuitErr)):
                        step_end_payload, tool_msg = await self._resolve_short_circuit_verdict(
                            verdict=before_verdict,
                            tc=tc,
                            norm_args=norm_args,
                            spec=spec,
                            step_id=step_id,
                            t0=t0,
                            ctx=ctx,
                        )
                        yield next_frame("step_end", step_end_payload)
                        messages.append(tool_msg)
                        if tc.id:
                            handled_call_ids.add(tc.id)
                        await _persist([tool_msg], "tool_results")
                        continue

                    eff_args = before_verdict.override_args if before_verdict.override_args is not None else norm_args
                    event_queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

                    prev_step_id = ctx.current_step_id
                    prev_sink = ctx.event_sink
                    ctx.current_step_id = step_id
                    ctx.event_sink = _make_queue_sink(event_queue)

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
                            yield next_frame(item[0], item[1])
                        exec_res = await dispatch_task
                    finally:
                        if not dispatch_task.done():
                            dispatch_task.cancel()
                            with contextlib.suppress(BaseException):
                                await dispatch_task
                        ctx.current_step_id = prev_step_id
                        ctx.event_sink = prev_sink

                    after_outcome = await self._pipeline.run_after_tool(
                        ToolCallRequest(call_id=tc.id, name=tc.name, arguments=eff_args, scope_key=exec_res.scope_key),
                        exec_res,
                        spec,
                        mode,
                        ctx,
                    )
                    emitted, tool_msg, out_ref = self._finalize_after_outcome(
                        tc=tc,
                        spec=spec,
                        step_id=step_id,
                        t0=t0,
                        exec_res=exec_res,
                        after_outcome=after_outcome,
                        ctx=ctx,
                    )
                    for ev_type, ev_payload in emitted:
                        yield next_frame(ev_type, ev_payload)
                    messages.append(tool_msg)
                    if tc.id:
                        handled_call_ids.add(tc.id)
                    await _persist([tool_msg], "tool_results")
                    if self._should_refresh_tools(ctx, out_ref, exec_res):
                        needs_refresh = True

                    if out_ref.pause_hitl is not None:
                        yield next_frame(
                            "hitl_request",
                            out_ref.pause_hitl.model_dump(by_alias=True, exclude_none=True),
                        )
                        yield next_frame(
                            "done",
                            {
                                "finishReason": out_ref.pause_finish_reason,
                                "usage": _usage_dict(),
                                "telemetry": guard_verdict.enriched_signals,
                                "totalMs": int((time.monotonic() - turn_started) * 1000),
                                "totalSteps": step,
                            },
                        )
                        return

                    if out_ref.abort_loop:
                        abort_triggered = True
                        if out_ref.abort_reason:
                            finish_reason = "circuit_breaker"
                            abort_reason_detail = out_ref.abort_reason
                        else:
                            finish_reason = "max_steps"
                        await _fill_unhandled_tool_calls("（本轮达到执行上限或熔断，后续工具调用已中止。）")
                        break
                    continue

                # >=2 并发只读工具安全批次：串行前检 -> concurrency_group 信号量限流并发 dispatch -> 按原序后检与发帧
                batch_entries: list[dict[str, Any]] = []
                for tc, norm_args, spec in items:
                    step_id = f"step_{step}_{tc.id or uuid.uuid4().hex[:6]}"
                    yield next_frame("step_start", _step_start_payload(step, step_id, tc, spec))
                    t0 = time.monotonic()
                    call_req = ToolCallRequest(call_id=tc.id, name=tc.name, arguments=norm_args)
                    before_verdict = await self._pipeline.run_before_tool(call_req, spec, mode, ctx)
                    if isinstance(before_verdict, ToolPauseHitl):
                        await self._emit_short_circuit_audit(
                            tc=tc,
                            norm_args=norm_args,
                            spec=spec,
                            step_id=step_id,
                            t0=t0,
                            ctx=ctx,
                            status="blocked",
                            ok=False,
                            reject_reason="HITL_APPROVAL_REQUIRED",
                        )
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
                                "usage": _usage_dict(),
                                "telemetry": guard_verdict.enriched_signals,
                                "totalMs": int((time.monotonic() - turn_started) * 1000),
                                "totalSteps": step,
                            },
                        )
                        return
                    batch_entries.append(
                        {
                            "tc": tc,
                            "norm_args": norm_args,
                            "spec": spec,
                            "step_id": step_id,
                            "t0": t0,
                            "verdict": before_verdict,
                        }
                    )

                shared_queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
                runnable_indices: list[int] = [
                    idx
                    for idx, ent in enumerate(batch_entries)
                    if not isinstance(ent["verdict"], (ToolShortCircuitOk, ToolShortCircuitErr))
                ]
                pending_completions = len(runnable_indices)
                concurrent_results: dict[int, ToolResult] = {}

                async def _exec_one(
                    idx: int,
                    ent: dict[str, Any],
                    _q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = shared_queue,
                    _out: dict[int, ToolResult] = concurrent_results,
                ) -> None:
                    tc_obj = ent["tc"]
                    spec_obj: ToolSpec | None = ent["spec"]
                    bv = ent["verdict"]
                    eff = bv.override_args if bv.override_args is not None else ent["norm_args"]
                    grp_sem = (
                        group_sems.get(spec_obj.concurrency_group)
                        if spec_obj and spec_obj.concurrency_group
                        else None
                    )
                    iso_ctx = replace(ctx, current_step_id=ent["step_id"], event_sink=_make_queue_sink(_q))
                    try:
                        async with parallel_sem:
                            async with (grp_sem if grp_sem is not None else contextlib.nullcontext()):
                                res = await self._registry.dispatch(tc_obj.name, eff, mode, iso_ctx)
                                _out[idx] = res
                    finally:
                        await _q.put(None)

                tasks = [asyncio.create_task(_exec_one(idx, batch_entries[idx])) for idx in runnable_indices]
                try:
                    while pending_completions > 0:
                        item = await shared_queue.get()
                        if item is None:
                            pending_completions -= 1
                            continue
                        yield next_frame(item[0], item[1])
                    if tasks:
                        await asyncio.gather(*tasks)
                finally:
                    pending_tasks = [t for t in tasks if not t.done()]
                    for t in pending_tasks:
                        t.cancel()
                    if pending_tasks:
                        with contextlib.suppress(BaseException):
                            await asyncio.gather(*pending_tasks, return_exceptions=True)

                for idx, ent in enumerate(batch_entries):
                    tc = ent["tc"]
                    norm_args = ent["norm_args"]
                    spec = ent["spec"]
                    step_id = ent["step_id"]
                    t0 = ent["t0"]
                    bv = ent["verdict"]

                    if isinstance(bv, (ToolShortCircuitOk, ToolShortCircuitErr)):
                        step_end_payload, tool_msg = await self._resolve_short_circuit_verdict(
                            verdict=bv,
                            tc=tc,
                            norm_args=norm_args,
                            spec=spec,
                            step_id=step_id,
                            t0=t0,
                            ctx=ctx,
                        )
                        yield next_frame("step_end", step_end_payload)
                        messages.append(tool_msg)
                        if tc.id:
                            handled_call_ids.add(tc.id)
                        await _persist([tool_msg], "tool_results")
                        continue

                    eff_args = bv.override_args if bv.override_args is not None else norm_args
                    exec_res = concurrent_results[idx]
                    after_outcome = await self._pipeline.run_after_tool(
                        ToolCallRequest(call_id=tc.id, name=tc.name, arguments=eff_args, scope_key=exec_res.scope_key),
                        exec_res,
                        spec,
                        mode,
                        ctx,
                    )
                    emitted, tool_msg, out_ref = self._finalize_after_outcome(
                        tc=tc,
                        spec=spec,
                        step_id=step_id,
                        t0=t0,
                        exec_res=exec_res,
                        after_outcome=after_outcome,
                        ctx=ctx,
                    )
                    for ev_type, ev_payload in emitted:
                        yield next_frame(ev_type, ev_payload)
                    messages.append(tool_msg)
                    if tc.id:
                        handled_call_ids.add(tc.id)
                    await _persist([tool_msg], "tool_results")
                    if self._should_refresh_tools(ctx, out_ref, exec_res):
                        needs_refresh = True

                    if out_ref.pause_hitl is not None:
                        yield next_frame(
                            "hitl_request",
                            out_ref.pause_hitl.model_dump(by_alias=True, exclude_none=True),
                        )
                        yield next_frame(
                            "done",
                            {
                                "finishReason": out_ref.pause_finish_reason,
                                "usage": _usage_dict(),
                                "telemetry": guard_verdict.enriched_signals,
                                "totalMs": int((time.monotonic() - turn_started) * 1000),
                                "totalSteps": step,
                            },
                        )
                        return

                    if out_ref.abort_loop:
                        abort_triggered = True
                        if out_ref.abort_reason:
                            finish_reason = "circuit_breaker"
                            abort_reason_detail = out_ref.abort_reason
                        else:
                            finish_reason = "max_steps"
                        await _fill_unhandled_tool_calls("（本轮达到执行上限或熔断，后续工具调用已中止。）")
                        break

                if abort_triggered:
                    break

            if abort_triggered:
                break

            if needs_refresh:
                visible_tools = self._resolve_visible_tools(mode, ctx, route_hints=route_hints)
                openai_tools = self._registry.to_openai_tools(visible_tools)
        else:
            finish_reason = "max_steps"

        # 5. 达到最大步数、熔断中止或内部草稿纠偏耗尽仍未形成总结时，触发无工具安全收口与结构化兜底
        if not final_answer_text and (
            finish_reason in ("max_steps", "circuit_breaker")
            or malformed_draft_exhausted
            or empty_retry_count > 0
        ):
            retry_policy = self._cfg.output_retry_policy
            surface_guard = self._cfg.surface_guard or OutputSurfaceGuard()
            fallback_builder = self._cfg.fallback_builder or StructuredFallbackBuilder(surface_guard=surface_guard)
            notes = ctx.working_memory.render_pinned_notes()
            tripped = list(ctx.working_memory.tripped_scopes.keys())
            failure_reasons = [f"{k}：{v}" for k, v in ctx.working_memory.tripped_scopes.items()]
            chart_ids = list(ctx.extras.get("emitted_chart_ids") or ())
            summary_prompt = fallback_builder.build_synthesis_prompt(
                user_message=turn.message,
                mode=mode.name,
                stop_reason=(finish_reason if finish_reason in ("max_steps", "circuit_breaker") else "empty_reply"),
                checked_scopes=tripped,
                failure_reasons=failure_reasons,
                chart_ids=chart_ids,
                extra_hard_rules=[notes] if notes else (),
            )
            synth_raw = ""
            try:
                resp = await chat_client.complete(
                    messages + [LlmMessage.text("user", summary_prompt)],
                    tools=(),
                    options=ChatOptions(enable_thinking=False),
                )
                total_prompt += resp.usage.prompt_tokens
                total_completion += resp.usage.completion_tokens
                total_cached += resp.usage.cached_tokens
                synth_raw = resp.content
            except Exception:
                synth_raw = ""

            synth_inspect = retry_policy.inspect_draft(synth_raw)
            if synth_inspect.is_empty or synth_inspect.is_malformed_draft:
                final_text = fallback_builder.build_fallback_text(
                    user_message=turn.message,
                    mode=mode.name,
                    checked_scopes=tripped,
                    failure_reasons=failure_reasons,
                    chart_ids=chart_ids,
                )
            else:
                gate_out = await self._pipeline.run_pre_exit_gates(synth_raw, mode, ctx)
                cand_text = gate_out.final_text if hasattr(gate_out, "final_text") else synth_raw
                final_text = surface_guard.clean(cand_text, mode=mode.name)
                cand_inspect = retry_policy.inspect_draft(final_text)
                if cand_inspect.is_empty or cand_inspect.is_malformed_draft:
                    final_text = fallback_builder.build_fallback_text(
                        user_message=turn.message,
                        mode=mode.name,
                        checked_scopes=tripped,
                        failure_reasons=failure_reasons,
                        chart_ids=chart_ids,
                    )
            if final_text:
                yield next_frame("content_delta", {"delta": final_text})
                await _persist([LlmMessage.text("assistant", final_text)], "final_answer")

        done_payload: dict[str, Any] = {
            "finishReason": finish_reason,
            "usage": _usage_dict(),
            "telemetry": guard_verdict.enriched_signals,
            "totalMs": int((time.monotonic() - turn_started) * 1000),
            "totalSteps": step,
        }
        if abort_reason_detail:
            done_payload["reasonDetail"] = abort_reason_detail
        yield next_frame("done", done_payload)
