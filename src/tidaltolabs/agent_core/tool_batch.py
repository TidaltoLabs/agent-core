"""统一工具批执行器（ToolBatchExecutor）：并发限流、令牌物理隔离、逐个兄弟收口与取消探测。"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal

from tidaltolabs.agent_llm import LlmMessage, ToolCall
from tidaltolabs.agent_protocol import SseEventFrame

from tidaltolabs.agent_core.compaction import ContextGovernance
from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest, ToolResult, ToolResultKind
from tidaltolabs.agent_core.event_stream import iter_coro_with_event_sink, make_queue_sink
from tidaltolabs.agent_core.hooks import (
    AfterToolOutcome,
    DecisionPipeline,
    ToolPauseHitl,
    ToolShortCircuitErr,
    ToolShortCircuitOk,
)
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog
from tidaltolabs.agent_core.tool_batch_helpers import (
    close_unrun_entries,
    commit_executed_siblings,
    drain_new_approvals,
    format_step_start_payload,
    group_batches,
    resolve_effective_scope,
)
from tidaltolabs.agent_core.tool_batch_types import (
    StepPresentation,
    StepPresentationResolver,
    ToolBatchOutcome,
    build_iso_context,
    compose_tool_observation,
    normalize_tool_args,
)
from tidaltolabs.agent_core.tool_batch_types import (
    make_tool_msg as _make_tool_msg,
)
from tidaltolabs.agent_core.tool_batch_types import (
    merge_iso_context as _merge_iso_context,
)
from tidaltolabs.agent_core.tool_batch_types import (
    record_observation as _record_obs,
)
from tidaltolabs.agent_core.tools import ToolAuditEvent, ToolPolicyError, ToolRegistry, ToolSpec

__all__ = [
    "StepPresentation",
    "StepPresentationResolver",
    "ToolBatchExecutor",
    "ToolBatchOutcome",
    "compose_tool_observation",
    "normalize_tool_args",
]


class ToolBatchExecutor:
    """统一执行单工具及并发只读工具批的调度器。"""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        pipeline: DecisionPipeline,
        compaction: ContextGovernance,
        max_parallel_tools: int = 8,
        concurrency_limits: Mapping[str, int] | None = None,
        step_presentation_resolver: StepPresentationResolver | None = None,
        default_tool_timeout_sec: float | None = 60.0,
        prompt_catalog: PromptCatalog | None = None,
        emit_hitl_waiting_placeholder: bool = False,
    ) -> None:
        self._registry = registry
        self._pipeline = pipeline
        self._compaction = compaction
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG
        self._default_tool_timeout_sec = default_tool_timeout_sec
        self._emit_hitl_waiting_placeholder = emit_hitl_waiting_placeholder
        self._parallel_sem = asyncio.Semaphore(max(1, int(max_parallel_tools)))
        self._group_sems: dict[str, asyncio.Semaphore] = {
            str(grp): asyncio.Semaphore(max(1, int(lim)))
            for grp, lim in (concurrency_limits or {}).items()
        }
        self._step_presentation_resolver = step_presentation_resolver

    @staticmethod
    def should_refresh_tools(
        ctx: AgentContext,
        outcome: AfterToolOutcome,
        exec_res: ToolResult | None = None,
    ) -> bool:
        """判断是否需要刷新下一步可见工具集合。"""
        _ = ctx
        if outcome.refresh_tools:
            return True
        for mapping in (outcome.result_summary, exec_res.summary if exec_res is not None else None):
            if isinstance(mapping, Mapping) and (mapping.get("refresh_tools") or mapping.get("refreshTools")):
                return True
        return False

    def build_step_start_payload(
        self,
        *,
        step_idx: int,
        step_id: str,
        tc_obj: ToolCall,
        spec_obj: ToolSpec | None,
        norm_args_obj: dict[str, Any],
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> dict[str, Any]:
        """生成标准化 `step_start` 事件负载。"""
        return format_step_start_payload(
            resolver=self._step_presentation_resolver,
            step_idx=step_idx,
            step_id=step_id,
            tc_obj=tc_obj,
            spec_obj=spec_obj,
            norm_args_obj=norm_args_obj,
            mode=mode,
            ctx=ctx,
        )

    async def _emit_short_circuit_audit(
        self,
        *,
        tc: ToolCall,
        norm_args: dict[str, Any],
        spec: ToolSpec | None,
        step_id: str,
        t0: float,
        ctx: AgentContext,
        status: Literal["ok", "warn", "error", "cached", "blocked"],
        ok: bool,
        error_code: str | None = None,
        reject_reason: str | None = None,
        result_summary: Mapping[str, Any] | None = None,
    ) -> None:
        audit_ctx = replace(ctx, current_step_id=step_id)
        clean_args = self._registry.sanitizer.sanitize_payload(
            norm_args or {}, max_depth=4, max_items=40, max_str_len=500
        )
        clean_result = (
            self._registry.sanitizer.sanitize_payload(
                dict(result_summary), max_depth=4, max_items=40, max_str_len=500
            )
            if result_summary
            else {}
        )
        await self._registry.emit_audit_event(
            ToolAuditEvent(
                tool_name=tc.name,
                pack=spec.pack if spec is not None else "core",
                risk_level=spec.risk_level.value if spec is not None else "read",
                status=status,
                ok=ok,
                latency_ms=int((time.monotonic() - t0) * 1000),
                error_code=error_code,
                reject_reason=reject_reason,
                args_summary=clean_args if isinstance(clean_args, dict) else {},
                result_summary=clean_result if isinstance(clean_result, dict) else {},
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
        latency_ms = int((time.monotonic() - t0) * 1000)
        if isinstance(verdict, ToolShortCircuitOk):
            await self._emit_short_circuit_audit(
                tc=tc, norm_args=norm_args, spec=spec, step_id=step_id, t0=t0, ctx=ctx,
                status="cached", ok=True, result_summary=verdict.summary or None,
            )
            brief = verdict.summary.get("brief") if verdict.summary else None
            payload: dict[str, Any] = {
                "stepId": step_id, "status": "cached", "ok": True, "toolCallId": tc.id,
                "latencyMs": latency_ms,
                "summary": str(brief) if brief else self._catalog.step_cached_default_summary,
            }
            if verdict.summary:
                payload["resultSummary"] = dict(verdict.summary)
            return payload, _make_tool_msg(tc, verdict.observation)

        await self._emit_short_circuit_audit(
            tc=tc, norm_args=norm_args, spec=spec, step_id=step_id, t0=t0, ctx=ctx,
            status="blocked", ok=False, error_code=verdict.error_code, reject_reason=verdict.error_code,
        )
        return (
            {
                "stepId": step_id, "status": "blocked", "ok": False, "toolCallId": tc.id,
                "latencyMs": latency_ms, "errorCode": verdict.error_code,
            },
            _make_tool_msg(tc, verdict.hint, is_error=True),
        )

    def finalize_after_outcome(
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
        """统一收敛工具后检产物、自愈重试、step_end 状态及上下文压缩消息。"""
        _ = spec, ctx
        emitted: list[tuple[str, dict[str, Any]]] = [
            (
                str(ev.get("event") or "custom_artifact"),
                dict(ev["data"] if "data" in ev and ev["data"] is not None else ev),
            )
            for ev in after_outcome.extra_events
        ]
        emitted.extend(("step_retry", {"stepId": step_id, **dict(r)}) for r in after_outcome.step_retries)
        end_status = after_outcome.step_status_override or ("ok" if exec_res.ok else "error")
        step_end_payload: dict[str, Any] = {
            "stepId": step_id, "status": end_status,
            "latencyMs": int((time.monotonic() - t0) * 1000),
            "ok": exec_res.ok, "toolCallId": tc.id, "masked": after_outcome.masked,
            "errorCode": None if exec_res.ok else exec_res.error_code,
        }
        if after_outcome.result_summary is not None:
            step_end_payload["resultSummary"] = after_outcome.result_summary
        if isinstance(exec_res.summary, Mapping) and exec_res.summary.get("brief"):
            step_end_payload["summary"] = str(exec_res.summary["brief"])
        emitted.append(("step_end", step_end_payload))

        # 先对正文按预算裁剪，再在末尾追加 guidance_note，严防熔断引导备注被截断
        compact_body = self._compaction.compact_tool_output(
            after_outcome.observation_text,
            max_chars=after_outcome.max_observation_chars,
        )
        final_obs = compose_tool_observation(compact_body, after_outcome.guidance_note)
        return (
            emitted,
            _make_tool_msg(tc, final_obs, is_error=not exec_res.ok, result_kind=exec_res.result_kind),
            after_outcome,
        )

    async def execute_step(
        self,
        *,
        step: int,
        norm_calls: Sequence[tuple[ToolCall, dict[str, Any]]],
        mode: ModeSpec,
        ctx: AgentContext,
        allow_hitl: bool,
        excluded_tool_names: frozenset[str],
        messages: list[LlmMessage],
        observations_out: list[str],
        next_frame: Callable[[str, dict[str, Any]], SseEventFrame],
        is_cancelled: Callable[[], Awaitable[bool]],
        persist: Callable[[Sequence[LlmMessage], str], Awaitable[None]],
        outcome_box: list[ToolBatchOutcome],
    ) -> AsyncIterator[SseEventFrame]:
        """统一执行整步全部工具批次，实时产出 SSE 帧并将最终结论写入 `outcome_box`。

        注意：批执行器对 `ctx._approved_tool_calls` 执行条目级物理隔离，兄弟条目与外层预存令牌均不共享；
        若调用方需要绕过 Hook 直接使用预先存入 `ctx` 的审批令牌，必须直调 `ToolRegistry.dispatch`。
        """
        cat = self._catalog
        outcome = ToolBatchOutcome()
        handled_call_ids: set[str] = set()

        async def _fill_unhandled(
            reason_text: str,
            *,
            exclude_call_ids: Collection[str] = (),
            result_kind: ToolResultKind = "executed",
            hitl_request_id: str | None = None,
        ) -> None:
            # 排除等待 HITL 审批的 call_id，且仅将本次实际补齐的 call_id 标为已处理，避免覆盖后续恢复写回的真实结果
            excluded = set(exclude_call_ids)
            missing_ids: list[str] = []
            missing: list[LlmMessage] = []
            for tc_item, _na in norm_calls:
                if tc_item.id and tc_item.id not in handled_call_ids and tc_item.id not in excluded:
                    missing_ids.append(tc_item.id)
                    missing.append(
                        _make_tool_msg(
                            tc_item,
                            reason_text,
                            is_error=True,
                            result_kind=result_kind,
                            hitl_request_id=hitl_request_id,
                        )
                    )
            if missing:
                handled_call_ids.update(missing_ids)
                messages.extend(missing)
                await persist(missing, "tool_results")

        async def _settle_short_circuits(
            entries: Sequence[dict[str, Any]],
            pending_msgs: list[LlmMessage],
            remaining_out: list[dict[str, Any]],
        ) -> AsyncIterator[SseEventFrame]:
            # P1-3：早退前先结算前序已决定 ToolShortCircuitOk/Err 的条目，严禁被后续阻塞/取消覆写为占位
            for ent_sc in entries:
                bv_sc = ent_sc.get("verdict")
                if isinstance(bv_sc, (ToolShortCircuitOk, ToolShortCircuitErr)):
                    tc_sc = ent_sc["tc"]
                    end_pl, tool_msg = await self._resolve_short_circuit_verdict(
                        verdict=bv_sc,
                        tc=tc_sc,
                        norm_args=ent_sc["norm_args"],
                        spec=ent_sc["spec"],
                        step_id=ent_sc["step_id"],
                        t0=ent_sc["t0"],
                        ctx=ctx,
                    )
                    yield next_frame("step_end", end_pl)
                    messages.append(tool_msg)
                    pending_msgs.append(tool_msg)
                    if tc_sc.id:
                        handled_call_ids.add(tc_sc.id)
                    _record_obs(tc_sc, tool_msg, observations_out)
                else:
                    remaining_out.append(ent_sc)

        async def _early_exit_siblings(
            tail_entries: Sequence[Mapping[str, Any]],
            pending_msgs: list[LlmMessage],
            reject_reason: str,
            summary_text: str,
            fill_reason: str,
            *,
            fill_result_kind: ToolResultKind = "executed",
            hitl_request_id: str | None = None,
        ) -> AsyncIterator[SseEventFrame]:
            # P1-1：统一先结算 tail_entries 内全部已判定 ToolShortCircuitOk/Err 的兄弟，再收口已执行与未执行条目
            non_sc_tail: list[Mapping[str, Any]] = []
            unrun: list[Mapping[str, Any]] = []
            try:
                async for sc_frame in _settle_short_circuits(tail_entries, pending_msgs, non_sc_tail):  # type: ignore[arg-type]
                    yield sc_frame
                async for ef in commit_executed_siblings(
                    non_sc_tail,
                    pipeline=self._pipeline,
                    compaction=self._compaction,
                    finalize_after_outcome=self.finalize_after_outcome,
                    mode=mode,
                    ctx=ctx,
                    messages=messages,
                    pending_tool_msgs=pending_msgs,
                    observations_out=observations_out,
                    handled_call_ids=handled_call_ids,
                    unrun_out=unrun,
                    next_frame=next_frame,
                ):
                    yield ef
            finally:
                if pending_msgs:
                    to_flush = list(pending_msgs)
                    pending_msgs.clear()
                    await asyncio.shield(persist(to_flush, "tool_results"))
            for cf in await close_unrun_entries(
                entries=unrun, registry=self._registry, ctx=ctx,
                reject_reason=reject_reason, summary_text=summary_text, next_frame=next_frame,
            ):
                yield cf
            await _fill_unhandled(fill_reason, result_kind=fill_result_kind, hitl_request_id=hitl_request_id)

        for _is_concurrent, items in group_batches(norm_calls, self._registry):
            if await is_cancelled():
                outcome.cancelled = True
                await _fill_unhandled(cat.cancelled_tool_unrun_reason, result_kind="cancelled")
                outcome_box.append(outcome)
                return

            batch_entries: list[dict[str, Any]] = []
            try:
                for tc, norm_args, t_spec in items:
                    if await is_cancelled():
                        sc_pending: list[LlmMessage] = []
                        unrun_before_cancel: list[dict[str, Any]] = []
                        try:
                            async for sc_frame in _settle_short_circuits(
                                batch_entries, sc_pending, unrun_before_cancel
                            ):
                                yield sc_frame
                        finally:
                            if sc_pending:
                                to_flush_sc = list(sc_pending)
                                sc_pending.clear()
                                await asyncio.shield(persist(to_flush_sc, "tool_results"))
                        for cf in await close_unrun_entries(
                            entries=unrun_before_cancel, registry=self._registry, ctx=ctx,
                            reject_reason="TURN_CANCELLED",
                            summary_text=cat.cancelled_tool_unrun_reason, next_frame=next_frame,
                        ):
                            yield cf
                        outcome.cancelled = True
                        await _fill_unhandled(cat.cancelled_tool_unrun_reason, result_kind="cancelled")
                        outcome_box.append(outcome)
                        return

                    step_id = f"step_{step}_{tc.id or uuid.uuid4().hex[:6]}"
                    yield next_frame(
                        "step_start",
                        self.build_step_start_payload(
                            step_idx=step, step_id=step_id, tc_obj=tc, spec_obj=t_spec,
                            norm_args_obj=norm_args, mode=mode, ctx=ctx,
                        ),
                    )
                    t0 = time.monotonic()
                    eff_scope = t_spec.resolve_scope_key(norm_args, ctx) if t_spec is not None else "default"
                    call_req = ToolCallRequest(call_id=tc.id, name=tc.name, arguments=norm_args, scope_key=eff_scope)
                    before_tokens = dict(ctx._approved_tool_calls)
                    before_box: list[Any] = []
                    entry_tokens: dict[tuple[str, str], int] = {}
                    entry_rec: dict[str, Any] = {
                        "tc": tc, "norm_args": norm_args, "spec": t_spec, "step_id": step_id,
                        "t0": t0, "verdict": None, "dispatched": False, "scope_key": eff_scope,
                        "entry_tokens": entry_tokens,
                    }
                    scope_fn = (lambda a, _s=t_spec: _s.resolve_scope_key(a, ctx)) if t_spec is not None else None
                    try:
                        async for ev_frame in iter_coro_with_event_sink(
                            self._pipeline.run_before_tool(
                                call_req, t_spec, mode, ctx, scope_key_resolver=scope_fn,
                            ),
                            ctx, next_frame, before_box, step_id=step_id,
                        ):
                            yield ev_frame
                    finally:
                        # 物理转移：新增令牌移入条目私有 dict，绝不留在父 ctx 上供跨批/兄弟盗用
                        entry_tokens.update(drain_new_approvals(ctx, before_tokens))
                    if not before_box:
                        entry_tokens.clear()
                        continue
                    before_verdict = before_box[0]
                    entry_rec["verdict"] = before_verdict

                    if isinstance(before_verdict, (ToolShortCircuitOk, ToolShortCircuitErr)):
                        # 短路条目当场立即撤销获授令牌，绝不留存至后续批次
                        entry_tokens.clear()
                    elif isinstance(before_verdict, ToolPauseHitl):
                        entry_tokens.clear()
                        if not allow_hitl:
                            entry_rec["verdict"] = ToolShortCircuitErr(
                                "SUBAGENT_HITL_BLOCKED", cat.hitl_disabled_step_hint,
                            )
                        else:
                            sc_pending_hitl: list[LlmMessage] = []
                            unrun_before_hitl: list[dict[str, Any]] = []
                            try:
                                async for sc_frame in _settle_short_circuits(
                                    batch_entries, sc_pending_hitl, unrun_before_hitl
                                ):
                                    yield sc_frame
                            finally:
                                if sc_pending_hitl:
                                    to_flush_hitl = list(sc_pending_hitl)
                                    sc_pending_hitl.clear()
                                    await asyncio.shield(persist(to_flush_hitl, "tool_results"))
                            for cf in await close_unrun_entries(
                                entries=unrun_before_hitl, registry=self._registry, ctx=ctx,
                                reject_reason="CONCURRENT_BATCH_HITL_PAUSED",
                                summary_text=cat.hitl_paused_batch_summary, next_frame=next_frame,
                            ):
                                yield cf
                            await self._emit_short_circuit_audit(
                                tc=tc, norm_args=norm_args, spec=t_spec, step_id=step_id, t0=t0, ctx=ctx,
                                status="blocked", ok=False, reject_reason="HITL_APPROVAL_REQUIRED",
                            )
                            yield next_frame("step_end", {
                                "stepId": step_id, "status": "blocked", "ok": False, "toolCallId": tc.id,
                                "latencyMs": int((time.monotonic() - t0) * 1000),
                                "summary": cat.hitl_waiting_summary,
                            })
                            if self._emit_hitl_waiting_placeholder and tc.id and tc.id not in handled_call_ids:
                                waiting_msg = _make_tool_msg(
                                    tc,
                                    cat.hitl_waiting_summary,
                                    is_error=False,
                                    result_kind="hitl_waiting",
                                    hitl_request_id=before_verdict.request.request_id,
                                )
                                handled_call_ids.add(tc.id)
                                messages.append(waiting_msg)
                                await persist([waiting_msg], "tool_results")
                            await _fill_unhandled(
                                cat.hitl_paused_skip_reason,
                                exclude_call_ids={tc.id} if tc.id else (),
                                result_kind="hitl_sibling_skipped",
                                hitl_request_id=before_verdict.request.request_id,
                            )
                            yield next_frame(
                                "hitl_request",
                                before_verdict.request.model_dump(by_alias=True, exclude_none=True),
                            )
                            outcome.hitl_paused = True
                            outcome.hitl_request = before_verdict.request
                            outcome_box.append(outcome)
                            return
                    batch_entries.append(entry_rec)

                runnable_indices = [
                    idx for idx, ent in enumerate(batch_entries)
                    if not isinstance(ent["verdict"], (ToolShortCircuitOk, ToolShortCircuitErr))
                ]
                dispatched_results: dict[int, ToolResult] = {}
                if runnable_indices:
                    shared_q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
                    pending = len(runnable_indices)

                    async def _exec_one(
                        idx: int,
                        ent: dict[str, Any],
                        _q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = shared_q,
                        _out: dict[int, ToolResult] = dispatched_results,
                    ) -> None:
                        tc_obj, spec_obj, bv = ent["tc"], ent["spec"], ent["verdict"]
                        eff = bv.override_args if bv.override_args is not None else ent["norm_args"]
                        grp_name = spec_obj.concurrency_group if spec_obj else None
                        grp_sem = self._group_sems.get(grp_name) if grp_name else None
                        # 物理隔离：克隆可变容器并独立 _approved_tool_calls，杜绝并发工具相互踩踏与令牌共享
                        iso_ctx, meta_snap, extras_snap = build_iso_context(
                            ctx,
                            step_id=ent["step_id"],
                            event_sink=make_queue_sink(_q),
                            entry_tokens=ent["entry_tokens"],
                        )
                        ent["iso_ctx"] = iso_ctx
                        ent["iso_meta_snap"] = meta_snap
                        ent["iso_extras_snap"] = extras_snap
                        try:
                            grp_ctx = grp_sem if grp_sem is not None else contextlib.nullcontext()
                            async with self._parallel_sem, grp_ctx:
                                ent["dispatched"] = True
                                try:
                                    res = await self._registry.dispatch(
                                        tc_obj.name, eff, mode, iso_ctx,
                                        excluded_names=excluded_tool_names,
                                        timeout_sec=self._default_tool_timeout_sec,
                                    )
                                except ToolPolicyError as exc:
                                    res = ToolResult(ok=False, error_code=exc.error_code, error_message=str(exc))
                                ent["exec_res"] = res
                                _out[idx] = res
                        finally:
                            iso_ctx._approved_tool_calls.clear()
                            ent["entry_tokens"].clear()
                            await _q.put(None)

                    tasks = [asyncio.create_task(_exec_one(idx, batch_entries[idx])) for idx in runnable_indices]
                    batch_cancelled = False
                    try:
                        while pending > 0:
                            try:
                                item = await asyncio.wait_for(shared_q.get(), timeout=0.1)
                            except asyncio.TimeoutError:
                                if await is_cancelled():
                                    batch_cancelled = True
                                    break
                                continue
                            if item is None:
                                pending -= 1
                                continue
                            yield next_frame(item[0], item[1])
                        if not batch_cancelled and tasks:
                            await asyncio.gather(*tasks)
                    finally:
                        unfinished = [t for t in tasks if not t.done()]
                        for t in unfinished:
                            t.cancel()
                        if unfinished:
                            with contextlib.suppress(BaseException):
                                await asyncio.gather(*unfinished, return_exceptions=True)

                    if batch_cancelled:
                        # P1-2：复用统一 _early_exit_siblings 先结算已短路与已真实执行完成的兄弟，再关闭未执行兄弟
                        cancel_pending: list[LlmMessage] = []
                        async for ef in _early_exit_siblings(
                            batch_entries,
                            cancel_pending,
                            "TURN_CANCELLED",
                            cat.cancelled_tool_unrun_reason,
                            cat.cancelled_tool_unrun_reason,
                            fill_result_kind="cancelled",
                        ):
                            yield ef
                        outcome.cancelled = True
                        outcome_box.append(outcome)
                        return

                pending_msgs: list[LlmMessage] = []

                async def _flush(buf: list[LlmMessage] = pending_msgs) -> None:
                    if buf:
                        to_flush = list(buf)
                        buf.clear()
                        await persist(to_flush, "tool_results")

                try:
                    for idx, ent in enumerate(batch_entries):
                        if await is_cancelled():
                            async for ef in _early_exit_siblings(
                                batch_entries[idx:], pending_msgs, "TURN_CANCELLED",
                                cat.cancelled_tool_unrun_reason, cat.cancelled_tool_unrun_reason,
                                fill_result_kind="cancelled",
                            ):
                                yield ef
                            outcome.cancelled = True
                            outcome_box.append(outcome)
                            return

                        tc, norm_args, t_spec, step_id, t0, bv = (
                            ent["tc"], ent["norm_args"], ent["spec"], ent["step_id"], ent["t0"], ent["verdict"]
                        )
                        if isinstance(bv, (ToolShortCircuitOk, ToolShortCircuitErr)):
                            end_pl, tool_msg = await self._resolve_short_circuit_verdict(
                                verdict=bv, tc=tc, norm_args=norm_args, spec=t_spec,
                                step_id=step_id, t0=t0, ctx=ctx,
                            )
                            yield next_frame("step_end", end_pl)
                            messages.append(tool_msg)
                            pending_msgs.append(tool_msg)
                            if tc.id:
                                handled_call_ids.add(tc.id)
                            _record_obs(tc, tool_msg, observations_out)
                            continue

                        eff_args = bv.override_args if bv.override_args is not None else norm_args
                        _merge_iso_context(
                            ctx,
                            ent.get("iso_ctx"),
                            meta_snap=ent.get("iso_meta_snap"),
                            extras_snap=ent.get("iso_extras_snap"),
                        )
                        exec_res = dispatched_results[idx]
                        eff_scope = resolve_effective_scope(
                            t_spec, eff_args, exec_res, bv, ent["scope_key"], ctx,
                        )
                        call_req = ToolCallRequest(call_id=tc.id, name=tc.name, arguments=eff_args, scope_key=eff_scope)
                        after_box: list[Any] = []
                        async for ev_frame in iter_coro_with_event_sink(
                            self._pipeline.run_after_tool(call_req, exec_res, t_spec, mode, ctx),
                            ctx, next_frame, after_box, step_id=step_id,
                        ):
                            yield ev_frame
                        after_outcome = after_box[0]

                        hitl_denied = after_outcome.pause_hitl is not None and not allow_hitl
                        if hitl_denied:
                            exec_res = ToolResult(
                                ok=False, error_code="HITL_DISABLED",
                                error_message=cat.hitl_disabled_step_hint,
                            )
                            after_outcome = AfterToolOutcome(
                                observation_text=cat.hitl_disabled_tool_observation,
                                step_status_override="blocked", pause_hitl=None,
                            )
                        emitted, tool_msg, out_ref = self.finalize_after_outcome(
                            tc=tc, spec=t_spec, step_id=step_id, t0=t0,
                            exec_res=exec_res, after_outcome=after_outcome, ctx=ctx,
                        )
                        for ev_type, ev_payload in emitted:
                            yield next_frame(ev_type, ev_payload)
                        messages.append(tool_msg)
                        pending_msgs.append(tool_msg)
                        if tc.id:
                            handled_call_ids.add(tc.id)
                        _record_obs(tc, tool_msg, observations_out)

                        if hitl_denied:
                            async for ef in _early_exit_siblings(
                                batch_entries[idx + 1 :], pending_msgs, "HITL_DISABLED",
                                cat.hitl_disabled_skip_reason, cat.hitl_disabled_skip_reason,
                                fill_result_kind="hitl_sibling_skipped",
                            ):
                                yield ef
                            outcome_box.append(outcome)
                            return

                        if self.should_refresh_tools(ctx, out_ref, exec_res):
                            outcome.needs_refresh = True

                        if out_ref.pause_hitl is not None and allow_hitl:
                            async for ef in _early_exit_siblings(
                                batch_entries[idx + 1 :], pending_msgs, "CONCURRENT_BATCH_HITL_PAUSED",
                                cat.hitl_paused_skip_reason, cat.hitl_paused_skip_reason,
                                fill_result_kind="hitl_sibling_skipped",
                                hitl_request_id=out_ref.pause_hitl.request_id,
                            ):
                                yield ef
                            yield next_frame(
                                "hitl_request",
                                out_ref.pause_hitl.model_dump(by_alias=True, exclude_none=True),
                            )
                            outcome.hitl_paused = True
                            outcome.hitl_finish_reason = out_ref.pause_finish_reason
                            outcome.hitl_request = out_ref.pause_hitl
                            outcome_box.append(outcome)
                            return

                        if out_ref.abort_loop:
                            outcome.aborted = True
                            outcome.abort_reason = out_ref.abort_reason
                            async for ef in _early_exit_siblings(
                                batch_entries[idx + 1 :], pending_msgs, "BATCH_LOOP_ABORTED",
                                cat.batch_aborted_summary, cat.abort_tool_unrun_reason,
                                fill_result_kind="aborted",
                            ):
                                yield ef
                            outcome_box.append(outcome)
                            return

                    await _flush()
                except asyncio.CancelledError:
                    await asyncio.shield(_flush())
                    raise
                except Exception:
                    await _flush()
                    raise
            finally:
                # 批次级兜底清理：确保本批任何残留条目令牌立即清零，绝不泄漏至下一批
                for ent in batch_entries:
                    ent["entry_tokens"].clear()

        outcome_box.append(outcome)
