"""ToolBatchExecutor 纯辅助函数：批次分组、物理隔离审批令牌转移、作用域重算与兄弟逐个收口。"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import Any

from tidaltolabs.agent_llm import LlmMessage, ToolCall
from tidaltolabs.agent_protocol import SseEventFrame

from tidaltolabs.agent_core.compaction import ContextGovernance
from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest, ToolResult
from tidaltolabs.agent_core.event_stream import iter_coro_with_event_sink
from tidaltolabs.agent_core.hooks import AfterToolOutcome, DecisionPipeline
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.tool_batch_types import (
    StepPresentationResolver,
    make_tool_msg,
    merge_iso_context,
    record_observation,
)
from tidaltolabs.agent_core.tools import ToolAuditEvent, ToolRegistry, ToolSpec

EmitAuditFn = Callable[..., Any]
FinalizeAfterFn = Callable[..., tuple[list[tuple[str, dict[str, Any]]], LlmMessage, AfterToolOutcome]]


def format_step_start_payload(
    *,
    resolver: StepPresentationResolver | None,
    step_idx: int,
    step_id: str,
    tc_obj: ToolCall,
    spec_obj: ToolSpec | None,
    norm_args_obj: dict[str, Any],
    mode: ModeSpec,
    ctx: AgentContext,
) -> dict[str, Any]:
    """生成标准化 `step_start` 事件负载。"""
    scope = spec_obj.resolve_scope_key(norm_args_obj, ctx) if spec_obj is not None else "default"
    pres = (
        resolver(
            ToolCallRequest(call_id=tc_obj.id, name=tc_obj.name, arguments=norm_args_obj, scope_key=scope),
            spec_obj,
            mode,
            ctx,
        )
        if resolver is not None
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


def group_batches(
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


def drain_new_approvals(
    ctx: AgentContext,
    before_tokens: Mapping[tuple[str, str], int],
) -> dict[tuple[str, str], int]:
    """将本轮 `run_before_tool` 新增获授的审批令牌从父 `ctx` 转移至条目专属字典，原预存令牌分毫不动。"""
    drained: dict[tuple[str, str], int] = {}
    for t_key, new_cnt in list(ctx._approved_tool_calls.items()):
        prev_cnt = before_tokens.get(t_key, 0)
        delta = new_cnt - prev_cnt
        if delta > 0:
            drained[t_key] = delta
            if prev_cnt <= 0:
                ctx._approved_tool_calls.pop(t_key, None)
            else:
                ctx._approved_tool_calls[t_key] = prev_cnt
    return drained


def resolve_effective_scope(
    t_spec: ToolSpec | None,
    eff_args: dict[str, Any],
    exec_res: ToolResult,
    verdict: Any,
    default_scope: str,
    ctx: AgentContext,
) -> str:
    """统一计算 `after_tool` 使用的 `scope_key`（返回值非默认优先，其次改参后重算）。"""
    res_scope = (exec_res.scope_key or "").strip()
    if res_scope and res_scope != "default":
        return res_scope
    if getattr(verdict, "override_args", None) is not None and t_spec is not None:
        return t_spec.resolve_scope_key(eff_args, ctx)
    return default_scope


async def close_unrun_entries(
    *,
    entries: Sequence[Mapping[str, Any]],
    registry: ToolRegistry,
    ctx: AgentContext,
    reject_reason: str,
    summary_text: str,
    next_frame: Callable[[str, dict[str, Any]], SseEventFrame],
) -> list[SseEventFrame]:
    """为已发 `step_start` 但因早退未完成的条目补发审计与对应状态 `step_end` 帧。"""
    closed_frames: list[SseEventFrame] = []
    for ent in entries:
        tc: ToolCall = ent["tc"]
        spec: ToolSpec | None = ent["spec"]
        latency_ms = int((time.monotonic() - ent["t0"]) * 1000)
        await registry.emit_audit_event(
            ToolAuditEvent(
                tool_name=tc.name,
                pack=spec.pack if spec is not None else "core",
                risk_level=spec.risk_level.value if spec is not None else "read",
                status="blocked",
                ok=False,
                latency_ms=latency_ms,
                error_code=reject_reason,
                reject_reason=reject_reason,
                step_id=ent["step_id"],
                parent_step_id=ctx.parent_step_id,
                subagent_id=ctx.subagent_id,
                phase=ctx.phase or (spec.stage if spec is not None else ""),
            ),
            ctx,
        )
        closed_frames.append(
            next_frame(
                "step_end",
                {
                    "stepId": ent["step_id"],
                    "status": "blocked",
                    "ok": False,
                    "toolCallId": tc.id,
                    "latencyMs": latency_ms,
                    "summary": summary_text,
                },
            )
        )
    return closed_frames


async def commit_executed_siblings(
    entries: Sequence[Mapping[str, Any]],
    *,
    pipeline: DecisionPipeline,
    compaction: ContextGovernance,
    finalize_after_outcome: FinalizeAfterFn,
    mode: ModeSpec,
    ctx: AgentContext,
    messages: list[LlmMessage],
    pending_tool_msgs: list[LlmMessage],
    observations_out: list[str],
    handled_call_ids: set[str],
    unrun_out: list[Mapping[str, Any]],
    next_frame: Callable[[str, dict[str, Any]], SseEventFrame],
) -> AsyncIterator[SseEventFrame]:
    """逐个收口已真实执行的兄弟结果并立即 yield 帧；中断时为当前兄弟补齐占位防消息与 step_end 撕裂。"""
    for ent in entries:
        exec_res: ToolResult | None = ent.get("exec_res")
        if not (ent.get("dispatched") and exec_res is not None):
            unrun_out.append(ent)
            continue

        tc: ToolCall = ent["tc"]
        t_spec: ToolSpec | None = ent["spec"]
        bv = ent["verdict"]
        step_id: str = ent["step_id"]
        t0: float = ent["t0"]
        eff_args = bv.override_args if getattr(bv, "override_args", None) is not None else ent["norm_args"]
        merge_iso_context(
            ctx,
            ent.get("iso_ctx"),
            meta_snap=ent.get("iso_meta_snap"),
            extras_snap=ent.get("iso_extras_snap"),
        )
        eff_scope = resolve_effective_scope(t_spec, eff_args, exec_res, bv, ent["scope_key"], ctx)
        call_req = ToolCallRequest(call_id=tc.id, name=tc.name, arguments=eff_args, scope_key=eff_scope)
        after_box: list[Any] = []
        committed = False
        try:
            async for ev_frame in iter_coro_with_event_sink(
                pipeline.run_after_tool(
                    call_req,
                    exec_res,
                    t_spec,
                    mode,
                    ctx,
                    allow_interrupts=False,
                ),
                ctx,
                next_frame,
                after_box,
                step_id=step_id,
            ):
                yield ev_frame
            after_outcome = after_box[0]
            emitted, tool_msg, _out_ref = finalize_after_outcome(
                tc=tc,
                spec=t_spec,
                step_id=step_id,
                t0=t0,
                exec_res=exec_res,
                after_outcome=after_outcome,
                ctx=ctx,
            )
            messages.append(tool_msg)
            pending_tool_msgs.append(tool_msg)
            if tc.id:
                handled_call_ids.add(tc.id)
            record_observation(tc, tool_msg, observations_out)
            committed = True
            for ev_type, ev_payload in emitted:
                yield next_frame(ev_type, ev_payload)
        except (asyncio.CancelledError, Exception) as exc:
            if not committed:
                raw_fallback = exec_res.text if exec_res.ok else (exec_res.error_message or exec_res.text or "")
                fallback_msg = make_tool_msg(
                    tc,
                    compaction.compact_tool_output(raw_fallback),
                    is_error=not exec_res.ok,
                    result_kind=exec_res.result_kind,
                )
                messages.append(fallback_msg)
                pending_tool_msgs.append(fallback_msg)
                if tc.id:
                    handled_call_ids.add(tc.id)
                record_observation(tc, fallback_msg, observations_out)
                err_code = "TURN_CANCELLED" if isinstance(exc, asyncio.CancelledError) else "AFTER_TOOL_ERROR"
                yield next_frame(
                    "step_end",
                    {
                        "stepId": step_id,
                        "status": "error",
                        "latencyMs": int((time.monotonic() - t0) * 1000),
                        "ok": False,
                        "toolCallId": tc.id,
                        "errorCode": err_code,
                    },
                )
            raise
