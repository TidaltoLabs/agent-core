"""统一工具批执行器（ToolBatchExecutor）：消除单工具与并发只读工具批控制流重复并封堵 HITL 孤儿步骤。"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from tidaltolabs.agent_llm import LlmContentBlock, LlmMessage, ToolCall
from tidaltolabs.agent_protocol import HitlRequestPayload, SseEventFrame

from tidaltolabs.agent_core.compaction import ContextGovernance
from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest, ToolResult
from tidaltolabs.agent_core.hooks import (
    AfterToolOutcome,
    DecisionPipeline,
    ToolPauseHitl,
    ToolShortCircuitErr,
    ToolShortCircuitOk,
)
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.tools import ToolAuditEvent, ToolPolicyError, ToolRegistry, ToolSpec


def make_queue_sink(
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None],
) -> Callable[[str, dict[str, Any]], Awaitable[None]]:
    """构造绑定独立异步队列的事件推送回调。"""

    async def _sink(ev_name: str, ev_payload: dict[str, Any]) -> None:
        await queue.put((ev_name, ev_payload))

    return _sink


def normalize_tool_args(raw_args: Any) -> dict[str, Any]:
    """将工具参数统一归一化为 dict；损坏或非对象 JSON 字符串保留 `_raw` 原文供校验钩子识别。"""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        if not raw_args.strip():
            return {}
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
            return {"_raw": raw_args}
        except Exception:
            return {"_raw": raw_args}
    return {}


def compose_tool_observation(observation_text: str, guidance_note: str | None) -> str:
    """将工具观测文本与后置引导备注去重拼接（供主循环与子代理共用）。"""
    if guidance_note and guidance_note not in observation_text:
        return f"{observation_text}\n\n{guidance_note}" if observation_text else guidance_note
    return observation_text


@dataclass(frozen=True)
class StepPresentation:
    """StepPresentationResolver 返回的动态步骤卡片展示信息。"""

    title: str
    stage: str = ""
    phase: str = ""
    category: str = ""
    args_summary: dict[str, Any] | None = None
    hidden: bool = False
    is_meta: bool = False


StepPresentationResolver = Callable[
    [ToolCallRequest, ToolSpec | None, ModeSpec, AgentContext],
    StepPresentation | None,
]


@dataclass
class ToolBatchOutcome:
    """单步工具调用列表执行完成后的收敛结果。"""

    hitl_paused: bool = False
    hitl_finish_reason: str = "hitl_paused"
    hitl_request: HitlRequestPayload | None = None
    cancelled: bool = False
    aborted: bool = False
    abort_reason: str | None = None
    needs_refresh: bool = False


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
    ) -> None:
        self._registry = registry
        self._pipeline = pipeline
        self._compaction = compaction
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
        flag = bool(outcome.refresh_tools)
        if outcome.result_summary and outcome.result_summary.get("refresh_tools"):
            flag = True
        if exec_res is not None and isinstance(exec_res.summary, Mapping) and exec_res.summary.get("refresh_tools"):
            flag = True
        return flag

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
        pres = (
            self._step_presentation_resolver(
                ToolCallRequest(call_id=tc_obj.id, name=tc_obj.name, arguments=norm_args_obj),
                spec_obj,
                mode,
                ctx,
            )
            if self._step_presentation_resolver is not None
            else None
        )
        if pres is not None:
            title = pres.title or (spec_obj.effective_display_title if spec_obj else tc_obj.name)
            stage = pres.stage or (spec_obj.stage if spec_obj else "")
            phase_lbl = pres.phase
            category = pres.category or (spec_obj.pack if spec_obj else "")
            hidden = bool(pres.hidden or (spec_obj.is_hidden_in_ui if spec_obj else False))
            is_meta = bool(pres.is_meta or (spec_obj.is_meta if spec_obj else False))
            args_summary = pres.args_summary
        else:
            title = spec_obj.effective_display_title if spec_obj else tc_obj.name
            stage = spec_obj.stage if spec_obj else ""
            phase_lbl = ""
            category = spec_obj.pack if spec_obj else ""
            hidden = bool(spec_obj.is_hidden_in_ui) if spec_obj else False
            is_meta = bool(spec_obj.is_meta) if spec_obj else False
            args_summary = None

        payload: dict[str, Any] = {
            "stepId": step_id,
            "toolName": tc_obj.name,
            "title": title,
            "stage": stage,
            "stepIndex": step_idx,
            "toolCallId": tc_obj.id,
        }
        if phase_lbl:
            payload["phase"] = phase_lbl
        if category:
            payload["category"] = category
        if args_summary is not None:
            payload["argsSummary"] = args_summary
        if hidden:
            payload["hidden"] = True
        if is_meta:
            payload["isMeta"] = True
        return payload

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
    ) -> None:
        audit_ctx = replace(ctx, current_step_id=step_id)
        clean_args = self._registry.sanitizer.sanitize_payload(
            norm_args or {}, max_depth=4, max_items=40, max_str_len=500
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
                "ok": True,
                "toolCallId": tc.id,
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
            "ok": False,
            "toolCallId": tc.id,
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
        emitted: list[tuple[str, dict[str, Any]]] = []
        for extra_ev in after_outcome.extra_events:
            ev_type = str(extra_ev.get("event") or "chart")
            ev_payload = dict(extra_ev.get("data") or extra_ev)
            emitted.append((ev_type, ev_payload))

        for retry_ev in after_outcome.step_retries:
            emitted.append(("step_retry", {"stepId": step_id, **dict(retry_ev)}))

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

        raw_obs = compose_tool_observation(after_outcome.observation_text, after_outcome.guidance_note)
        compact_obs = self._compaction.compact_tool_output(
            raw_obs,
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

    @staticmethod
    def _group_batches(
        norm_calls: Sequence[tuple[ToolCall, dict[str, Any]]],
        registry: ToolRegistry,
    ) -> list[tuple[bool, list[tuple[ToolCall, dict[str, Any], ToolSpec | None]]]]:
        """将连续且无重复签名的 `is_concurrency_safe` 工具聚合为并发批；写工具或重复签名串行。"""
        batches: list[tuple[bool, list[tuple[ToolCall, dict[str, Any], ToolSpec | None]]]] = []
        cur_sigs: set[tuple[str, str]] = set()
        for tc, norm_args in norm_calls:
            t_spec = registry.get(tc.name)
            safe = bool(t_spec is not None and t_spec.is_concurrency_safe)
            sig = (tc.name, json.dumps(norm_args, ensure_ascii=False, sort_keys=True, default=str))
            if safe and batches and batches[-1][0] and sig not in cur_sigs:
                batches[-1][1].append((tc, norm_args, t_spec))
                cur_sigs.add(sig)
            elif safe:
                batches.append((True, [(tc, norm_args, t_spec)]))
                cur_sigs = {sig}
            else:
                batches.append((False, [(tc, norm_args, t_spec)]))
                cur_sigs = set()
        return batches

    async def _close_unrun_entries(
        self,
        *,
        entries: Sequence[Mapping[str, Any]],
        ctx: AgentContext,
        reject_reason: str,
        summary_text: str,
        next_frame: Callable[[str, dict[str, Any]], SseEventFrame],
    ) -> list[SseEventFrame]:
        """为已发 `step_start` 但因早退未完成的条目补发审计与对应状态 `step_end` 帧（已实际执行则诚实反映执行结果）。"""
        closed_frames: list[SseEventFrame] = []
        for ent in entries:
            latency_ms = int((time.monotonic() - ent["t0"]) * 1000)
            tc: ToolCall = ent["tc"]
            exec_res: ToolResult | None = ent.get("exec_res")
            if ent.get("dispatched") and exec_res is not None:
                end_payload: dict[str, Any] = {
                    "stepId": ent["step_id"],
                    "status": "ok" if exec_res.ok else "error",
                    "latencyMs": latency_ms,
                    "ok": exec_res.ok,
                    "toolCallId": tc.id,
                    "errorCode": None if exec_res.ok else exec_res.error_code,
                    "summary": f"已执行完成，{summary_text}",
                }
                closed_frames.append(next_frame("step_end", end_payload))
                continue

            if not ent.get("dispatched"):
                await self._emit_short_circuit_audit(
                    tc=tc,
                    norm_args=ent["norm_args"],
                    spec=ent["spec"],
                    step_id=ent["step_id"],
                    t0=ent["t0"],
                    ctx=ctx,
                    status="blocked",
                    ok=False,
                    reject_reason=reject_reason,
                )
            closed_frames.append(
                next_frame(
                    "step_end",
                    {
                        "stepId": ent["step_id"],
                        "status": "blocked",
                        "ok": False,
                        "toolCallId": ent["tc"].id,
                        "latencyMs": latency_ms,
                        "summary": summary_text,
                    },
                )
            )
        return closed_frames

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
        """统一执行整步全部工具批次，实时产出 SSE 帧并将最终结论写入 `outcome_box`。"""
        outcome = ToolBatchOutcome()
        handled_call_ids: set[str] = set()
        batches = self._group_batches(norm_calls, self._registry)

        async def _fill_unhandled_tool_calls(reason_text: str) -> None:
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
                for tc_item, _na in norm_calls
                if tc_item.id and tc_item.id not in handled_call_ids
            ]
            if missing_msgs:
                for tc_item, _na in norm_calls:
                    if tc_item.id:
                        handled_call_ids.add(tc_item.id)
                messages.extend(missing_msgs)
                await persist(missing_msgs, "tool_results")

        for _is_concurrent_batch, items in batches:
            if await is_cancelled():
                outcome.cancelled = True
                await _fill_unhandled_tool_calls("（本轮对话已被用户取消，此工具调用未执行。）")
                outcome_box.append(outcome)
                return

            # 1. 串行执行前置 Hook（统一覆盖单工具与并发批，杜绝 HITL 暂停孤儿 step_start）
            batch_entries: list[dict[str, Any]] = []
            for tc, norm_args, t_spec in items:
                step_id = f"step_{step}_{tc.id or uuid.uuid4().hex[:6]}"
                yield next_frame(
                    "step_start",
                    self.build_step_start_payload(
                        step_idx=step,
                        step_id=step_id,
                        tc_obj=tc,
                        spec_obj=t_spec,
                        norm_args_obj=norm_args,
                        mode=mode,
                        ctx=ctx,
                    ),
                )
                t0 = time.monotonic()
                call_req = ToolCallRequest(call_id=tc.id, name=tc.name, arguments=norm_args)
                before_verdict = await self._pipeline.run_before_tool(call_req, t_spec, mode, ctx)
                if isinstance(before_verdict, ToolPauseHitl):
                    if not allow_hitl:
                        before_verdict = ToolShortCircuitErr(
                            "SUBAGENT_HITL_BLOCKED",
                            "子代理内部禁止触发交互阻断审批",
                        )
                    else:
                        # 先为同批已开启 step_start 的前序条目闭合步骤并补发审计，避免前端出现永久 running 孤儿卡
                        for closed_frame in await self._close_unrun_entries(
                            entries=batch_entries,
                            ctx=ctx,
                            reject_reason="CONCURRENT_BATCH_HITL_PAUSED",
                            summary_text="因同批后续工具触发人工确认已暂停",
                            next_frame=next_frame,
                        ):
                            yield closed_frame
                        await self._emit_short_circuit_audit(
                            tc=tc,
                            norm_args=norm_args,
                            spec=t_spec,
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
                                "ok": False,
                                "toolCallId": tc.id,
                                "latencyMs": int((time.monotonic() - t0) * 1000),
                                "summary": "等待用户交互确认",
                            },
                        )
                        await _fill_unhandled_tool_calls("（本轮因人工确认请求已暂停，此工具调用暂未执行。）")
                        yield next_frame(
                            "hitl_request",
                            before_verdict.request.model_dump(by_alias=True, exclude_none=True),
                        )
                        outcome.hitl_paused = True
                        outcome.hitl_finish_reason = "hitl_paused"
                        outcome.hitl_request = before_verdict.request
                        outcome_box.append(outcome)
                        return

                batch_entries.append(
                    {
                        "tc": tc,
                        "norm_args": norm_args,
                        "spec": t_spec,
                        "step_id": step_id,
                        "t0": t0,
                        "verdict": before_verdict,
                        "dispatched": False,
                    }
                )

            # 2. 统一并发/单工具调度执行与实时事件流式吐出
            runnable_indices = [
                idx
                for idx, ent in enumerate(batch_entries)
                if not isinstance(ent["verdict"], (ToolShortCircuitOk, ToolShortCircuitErr))
            ]
            dispatched_results: dict[int, ToolResult] = {}
            if runnable_indices:
                shared_queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
                pending_completions = len(runnable_indices)

                async def _exec_one(
                    idx: int,
                    ent: dict[str, Any],
                    _q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = shared_queue,
                    _out: dict[int, ToolResult] = dispatched_results,
                ) -> None:
                    tc_obj: ToolCall = ent["tc"]
                    spec_obj: ToolSpec | None = ent["spec"]
                    bv = ent["verdict"]
                    eff = bv.override_args if bv.override_args is not None else ent["norm_args"]
                    grp_sem = (
                        self._group_sems.get(spec_obj.concurrency_group)
                        if spec_obj and spec_obj.concurrency_group
                        else None
                    )
                    iso_ctx = replace(ctx, current_step_id=ent["step_id"], event_sink=make_queue_sink(_q))
                    ent["iso_ctx"] = iso_ctx
                    try:
                        async with self._parallel_sem:
                            async with (grp_sem if grp_sem is not None else contextlib.nullcontext()):
                                ent["dispatched"] = True
                                try:
                                    res = await self._registry.dispatch(
                                        tc_obj.name,
                                        eff,
                                        mode,
                                        iso_ctx,
                                        excluded_names=excluded_tool_names,
                                    )
                                except ToolPolicyError as exc:
                                    res = ToolResult(
                                        ok=False,
                                        error_code=exc.error_code,
                                        error_message=str(exc),
                                    )
                                ent["exec_res"] = res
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

            # 3. 按原序执行后置 Hook、记录观测并聚合批内 tool_results 单次落库
            pending_tool_msgs: list[LlmMessage] = []

            async def _flush_pending_tool_msgs(buf: list[LlmMessage] = pending_tool_msgs) -> None:
                if buf:
                    to_flush = list(buf)
                    buf.clear()
                    await persist(to_flush, "tool_results")

            try:
                for idx, ent in enumerate(batch_entries):
                    tc = ent["tc"]
                    norm_args = ent["norm_args"]
                    t_spec = ent["spec"]
                    step_id = ent["step_id"]
                    t0 = ent["t0"]
                    bv = ent["verdict"]

                    if isinstance(bv, (ToolShortCircuitOk, ToolShortCircuitErr)):
                        step_end_payload, tool_msg = await self._resolve_short_circuit_verdict(
                            verdict=bv,
                            tc=tc,
                            norm_args=norm_args,
                            spec=t_spec,
                            step_id=step_id,
                            t0=t0,
                            ctx=ctx,
                        )
                        yield next_frame("step_end", step_end_payload)
                        messages.append(tool_msg)
                        if tc.id:
                            handled_call_ids.add(tc.id)
                        pending_tool_msgs.append(tool_msg)
                        obs_txt = tool_msg.plain_text()
                        observations_out.append(f"- {tc.name}: {obs_txt.replace(chr(10), ' ')[:200]}")
                        continue

                    eff_args = bv.override_args if bv.override_args is not None else norm_args
                    iso_ctx = ent.get("iso_ctx")
                    if iso_ctx is not None:
                        if iso_ctx.active_packs is not ctx.active_packs and iso_ctx.active_packs is not None:
                            if ctx.active_packs is None:
                                ctx.active_packs = list(iso_ctx.active_packs)
                            else:
                                ctx.active_packs = list(dict.fromkeys([*ctx.active_packs, *iso_ctx.active_packs]))
                        if iso_ctx.extra_tool_names is not ctx.extra_tool_names and iso_ctx.extra_tool_names:
                            merged_names = [*ctx.extra_tool_names, *iso_ctx.extra_tool_names]
                            ctx.extra_tool_names = list(dict.fromkeys(merged_names))
                        if iso_ctx.hitl_approval_consumed:
                            ctx.hitl_approval_consumed = True
                    exec_res = dispatched_results[idx]
                    call_req = ToolCallRequest(
                        call_id=tc.id,
                        name=tc.name,
                        arguments=eff_args,
                        scope_key=exec_res.scope_key,
                    )
                    after_outcome = await self._pipeline.run_after_tool(
                        call_req,
                        exec_res,
                        t_spec,
                        mode,
                        ctx,
                    )
                    hitl_denied = after_outcome.pause_hitl is not None and not allow_hitl
                    if hitl_denied:
                        exec_res = ToolResult(
                            ok=False,
                            error_code="HITL_DISABLED",
                            error_message="当前上下文禁止人工交互确认",
                        )
                        after_outcome = AfterToolOutcome(
                            observation_text=(
                                "[HITL_DISABLED] 当前模式或子代理禁止触发人工交互确认，"
                                "请勿依赖人工确认并直接基于已有只读信息收口。"
                            ),
                            step_status_override="blocked",
                            pause_hitl=None,
                        )
                    emitted, tool_msg, out_ref = self.finalize_after_outcome(
                        tc=tc,
                        spec=t_spec,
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
                    pending_tool_msgs.append(tool_msg)
                    obs_txt = tool_msg.plain_text()
                    observations_out.append(f"- {tc.name}: {obs_txt.replace(chr(10), ' ')[:200]}")

                    if hitl_denied:
                        await _flush_pending_tool_msgs()
                        for closed_frame in await self._close_unrun_entries(
                            entries=batch_entries[idx + 1 :],
                            ctx=ctx,
                            reject_reason="HITL_DISABLED",
                            summary_text="当前上下文禁止人工交互确认，后续工具调用已跳过",
                            next_frame=next_frame,
                        ):
                            yield closed_frame
                        await _fill_unhandled_tool_calls("（当前模式或子代理禁止触发人工确认，后续工具调用已跳过。）")
                        outcome_box.append(outcome)
                        return

                    if self.should_refresh_tools(ctx, out_ref, exec_res):
                        outcome.needs_refresh = True

                    if out_ref.pause_hitl is not None and allow_hitl:
                        await _flush_pending_tool_msgs()
                        for closed_frame in await self._close_unrun_entries(
                            entries=batch_entries[idx + 1 :],
                            ctx=ctx,
                            reject_reason="CONCURRENT_BATCH_HITL_PAUSED",
                            summary_text="因同批前序工具触发人工确认已暂停",
                            next_frame=next_frame,
                        ):
                            yield closed_frame
                        await _fill_unhandled_tool_calls("（本轮因人工确认请求已暂停，后续工具调用暂未执行。）")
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
                        await _flush_pending_tool_msgs()
                        for closed_frame in await self._close_unrun_entries(
                            entries=batch_entries[idx + 1 :],
                            ctx=ctx,
                            reject_reason="BATCH_LOOP_ABORTED",
                            summary_text="因同批前序工具触发熔断或终止已跳过",
                            next_frame=next_frame,
                        ):
                            yield closed_frame
                        outcome.aborted = True
                        outcome.abort_reason = out_ref.abort_reason
                        await _fill_unhandled_tool_calls("（本轮达到执行上限或熔断，后续工具调用已中止。）")
                        outcome_box.append(outcome)
                        return

                await _flush_pending_tool_msgs()
            except asyncio.CancelledError:
                await asyncio.shield(_flush_pending_tool_msgs())
                raise
            except Exception:
                await _flush_pending_tool_msgs()
                raise

        outcome_box.append(outcome)
