"""入站准入阶段（IngressPhaseHandler）与路由阶段（RoutePhaseHandler）。"""

from __future__ import annotations

import inspect
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from tidaltolabs.agent_protocol import SseEventFrame, TurnPhase

from tidaltolabs.agent_core.context import HitlResolution
from tidaltolabs.agent_core.hooks import (
    GuardAllow,
    GuardRefuse,
    GuardSuggestMode,
    RouteContinue,
    RouteDirectAnswer,
    RouteDispatchAsync,
    RouteHitlPause,
)
from tidaltolabs.agent_core.phases.runtime import TurnRunContext


class IngressPhaseHandler:
    """入站准入阶段（`ingress`）：模式权限检查、`run_started` 发射与 `PreTurnGuardHook` 评估。"""

    phase: TurnPhase = "ingress"

    async def handle(self, run: TurnRunContext) -> AsyncIterator[SseEventFrame]:
        state = run.state
        spec = state.spec
        profile = spec.profile
        mode = state.mode
        ctx = state.ctx
        turn = spec.turn_input

        if profile.enforce_mode_access:
            mode.access_policy.check_mode_access(mode.name, ctx.principal)

        if profile.emit_run_started:
            started_payload: dict[str, Any] = {
                "runId": ctx.run_id,
                "conversationUid": ctx.conversation_uid,
                "mode": mode.name,
            }
            if profile.include_run_started_extras and run.kernel._cfg.run_started_extra_builder is not None:
                extra_started = run.kernel._cfg.run_started_extra_builder(turn, mode, ctx)
                if inspect.isawaitable(extra_started):
                    extra_started = await extra_started
                if extra_started:
                    merged_started = dict(extra_started)
                    merged_started.update(started_payload)
                    started_payload = merged_started
            yield run.next_frame("run_started", started_payload)

        if profile.run_pre_turn_guards:
            # 跨轮复用同一 AgentContext 时先清理上一轮受信任守卫追加前缀，避免残留泄漏至子代理
            run.guard_system_prefix_append = None
            ctx.guard_system_prefix_append = None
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
                appended = guard_verdict.system_prefix_append.strip()
                run.guard_system_prefix_append = appended
                ctx.guard_system_prefix_append = appended

        f = await run.transition("route", reason="turn_routing")
        if f is not None:
            yield f


class RoutePhaseHandler:
    """路由阶段（`route`）：执行 `TurnRouterHook`（直答/HITL/异步派发/进主循环）并初始化前置不变序列。"""

    phase: TurnPhase = "route"

    async def handle(self, run: TurnRunContext) -> AsyncIterator[SseEventFrame]:
        state = run.state
        spec = state.spec
        profile = spec.profile
        mode = state.mode
        ctx = state.ctx
        turn = spec.turn_input
        cat = run.kernel._catalog

        if profile.run_turn_routers:
            route_box: list[Any] = []
            async for ev_frame in run.iter_with_sink(
                run.kernel._pipeline.run_turn_routers(turn, mode, ctx),
                route_box,
            ):
                yield ev_frame
            route_verdict = route_box[0]

            if isinstance(route_verdict, RouteDirectAnswer):
                for art in route_verdict.artifacts:
                    ev_name = str(art.get("event") or "custom_artifact")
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
                if not profile.allow_hitl:
                    refuse_msg = cat.hitl_disabled_refuse_message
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
                    if "initial_packs" in state.route_hints:
                        raw_init_packs = state.route_hints["initial_packs"]
                        ctx.route_initial_packs = (
                            list(raw_init_packs) if raw_init_packs is not None else None
                        )
                        if ctx.active_packs is None and raw_init_packs is not None:
                            ctx.active_packs = list(raw_init_packs)
                if route_verdict.user_directives:
                    run.user_directives = list(route_verdict.user_directives)

        # 仅信任显式 spec.system_prompt_override 或服务端受信任字段 ctx.system_prefix_override，严禁信任 metadata
        raw_trusted_prefix = ctx.system_prefix_override
        trusted_prefix_override = (
            raw_trusted_prefix if isinstance(raw_trusted_prefix, str) and raw_trusted_prefix.strip() else None
        )
        system_prefix = (
            spec.system_prompt_override
            if spec.system_prompt_override is not None
            else (trusted_prefix_override if trusted_prefix_override is not None else mode.resolve_system_prompt(ctx))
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
                f"{cat.hitl_receipt_header} request_id={h_res.request_id}",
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
                parts.append(cat.hitl_revise_directive)
            elif h_res.action == "cancel":
                parts.append(cat.hitl_cancel_directive)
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
