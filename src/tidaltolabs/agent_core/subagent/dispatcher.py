"""多态子任务调度器（含自定义 handler 隔离、超时、异常保护与用量合并）。"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from tidaltolabs.agent_core.context import RESERVED_METADATA_KEYS, AgentContext, ToolResult, TurnUsageState
from tidaltolabs.agent_core.memory import LoopWorkingMemory
from tidaltolabs.agent_core.policy import ModeSpec, ToolRiskLevel
from tidaltolabs.agent_core.prompts import PromptCatalog
from tidaltolabs.agent_core.subagent.projector import SubagentEventCallback
from tidaltolabs.agent_core.subagent.runner import (
    SubagentResult,
    SubagentRunner,
    SubagentSpec,
    clone_isolated_dict,
)
from tidaltolabs.agent_core.tools import ToolSpec, local_tool

logger = logging.getLogger(__name__)

SubtaskCustomHandler = Callable[[str, str, dict[str, Any], ModeSpec, AgentContext], Awaitable[SubagentResult]]


def _has_recorded_usage(usage: TurnUsageState) -> bool:
    return bool(
        usage.prompt_tokens
        or usage.completion_tokens
        or usage.cached_tokens
        or usage.reasoning_tokens
        or usage.llm_calls
    )


class PolymorphicSubtaskDispatcher:
    """多态子任务调度器：按 `subagent_type` 路由到专用 `SubagentSpec` 模板或隔离自定义异步 handler。"""

    def __init__(
        self,
        runner: SubagentRunner,
        *,
        default_handler_timeout_sec: float = 60.0,
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        self._runner = runner
        self._default_handler_timeout_sec = max(0.05, float(default_handler_timeout_sec))
        self._catalog: PromptCatalog = prompt_catalog or runner.prompt_catalog
        self._specs: dict[str, SubagentSpec] = {}
        self._handlers: dict[str, SubtaskCustomHandler] = {}
        self._delegate_tool_names: set[str] = {"delegate_subtask", "dispatch_subtask"}

    def register_spec(self, subagent_type: str, spec: SubagentSpec) -> None:
        """注册指定类型的预设子代理模板。"""
        self._specs[subagent_type] = spec

    def register_handler(self, subagent_type: str, handler: SubtaskCustomHandler) -> None:
        """注册指定类型的自定义子任务执行器（可绕开通用 ReAct 子代理循环）。"""
        self._handlers[subagent_type] = handler

    async def dispatch(
        self,
        *,
        subagent_type: str,
        title: str,
        goal: str,
        mode: ModeSpec,
        ctx: AgentContext,
        payload: dict[str, Any] | None = None,
        parent_step_id: str = "",
        event_callback: SubagentEventCallback | None = None,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
    ) -> SubagentResult:
        cat = self._catalog
        if not mode.allow_subagent:
            return SubagentResult(
                ok=False,
                summary=cat.subagent_forbidden_mode(mode.name),
                steps=0,
                error_code="SUBAGENT_DISABLED",
            )
        if ctx.depth >= self._runner.max_depth:
            return SubagentResult(
                ok=False,
                summary=cat.subagent_max_depth_reached(self._runner.max_depth),
                steps=0,
                error_code="SUBAGENT_MAX_DEPTH",
            )

        tpl = self._specs.get(subagent_type)
        if subagent_type in self._handlers:
            return await self._dispatch_custom_handler(
                handler=self._handlers[subagent_type],
                tpl=tpl,
                title=title,
                goal=goal,
                mode=mode,
                ctx=ctx,
                payload=clone_isolated_dict(payload or {}),
                parent_step_id=parent_step_id,
                event_callback=event_callback,
                is_cancelled=is_cancelled if is_cancelled is not None else ctx.is_cancelled_fn,
            )

        merged_delegates = frozenset(self._delegate_tool_names)
        spec = (
            SubagentSpec(
                title=title or tpl.title,
                goal=goal,
                system_prompt=tpl.system_prompt,
                max_steps=tpl.max_steps,
                pack_descriptions=tpl.pack_descriptions,
                core_packs=tpl.core_packs,
                delegate_tool_names=tpl.delegate_tool_names | merged_delegates,
                enable_thinking=tpl.enable_thinking,
                timeout_sec=tpl.timeout_sec,
                enable_decision_quality_guard=tpl.enable_decision_quality_guard,
                static_system_prefix=tpl.static_system_prefix,
                user_context_blocks=tpl.user_context_blocks,
                preserve_tool_prefix=tpl.preserve_tool_prefix,
                artifact_collectors=tpl.artifact_collectors,
            )
            if tpl is not None
            else SubagentSpec(
                title=title or subagent_type,
                goal=goal,
                delegate_tool_names=merged_delegates,
            )
        )
        return await self._runner.run(
            spec,
            mode,
            ctx,
            parent_step_id=parent_step_id,
            event_callback=event_callback,
            is_cancelled=is_cancelled if is_cancelled is not None else ctx.is_cancelled_fn,
        )

    async def _dispatch_custom_handler(
        self,
        *,
        handler: SubtaskCustomHandler,
        tpl: SubagentSpec | None,
        title: str,
        goal: str,
        mode: ModeSpec,
        ctx: AgentContext,
        payload: dict[str, Any],
        parent_step_id: str,
        event_callback: SubagentEventCallback | None = None,
        is_cancelled: Callable[[], Awaitable[bool]] | None,
    ) -> SubagentResult:
        cat = self._catalog
        started = time.monotonic()
        subagent_id = f"sub_{uuid.uuid4().hex[:8]}"
        child_ctx = AgentContext(
            user_id=ctx.user_id,
            username=ctx.username,
            mode=ctx.mode,
            principal=ctx.principal,
            conversation_uid=ctx.conversation_uid,
            run_id=ctx.run_id,
            llm=ctx.llm,
            working_memory=LoopWorkingMemory(prompt_catalog=self._catalog),
            depth=ctx.depth + 1,
            metadata=clone_isolated_dict(ctx.metadata, drop_keys=RESERVED_METADATA_KEYS),
            extras=clone_isolated_dict(ctx.extras),
            turn_id=f"{ctx.turn_id}:{subagent_id}" if ctx.turn_id else subagent_id,
            latest_user_text=ctx.latest_user_text,
            active_mode=mode,
            active_packs=list(ctx.active_packs) if ctx.active_packs is not None else None,
            extra_tool_names=list(ctx.extra_tool_names),
            usage=TurnUsageState(),
            dispatch_payload_store=ctx.dispatch_payload_store,
            is_cancelled_fn=is_cancelled,
            parent_step_id=parent_step_id or ctx.current_step_id or None,
            subagent_id=subagent_id,
            phase="subagent",
            event_sink=event_callback,
        )
        eff_timeout = max(0.05, float(tpl.timeout_sec if tpl is not None else self._default_handler_timeout_sec))
        handler_res: SubagentResult | None = None
        try:
            handler_res = await asyncio.wait_for(
                handler(title, goal, payload, mode, child_ctx),
                timeout=eff_timeout,
            )
            return handler_res
        except asyncio.TimeoutError:
            return SubagentResult(
                ok=False,
                summary=cat.subagent_timeout_summary,
                steps=0,
                latency_ms=int((time.monotonic() - started) * 1000),
                usage=child_ctx.usage.to_dict(),
                llm_calls=child_ctx.usage.llm_calls,
                error_code="SUBAGENT_TIMEOUT",
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "[agent-core] Custom subtask handler failed for title=%s: %s",
                title,
                exc,
                exc_info=True,
            )
            return SubagentResult(
                ok=False,
                summary=cat.subagent_failed_summary(title, str(exc)),
                steps=0,
                latency_ms=int((time.monotonic() - started) * 1000),
                usage=child_ctx.usage.to_dict(),
                llm_calls=child_ctx.usage.llm_calls,
                error_code="SUBAGENT_HANDLER_ERROR",
            )
        finally:
            if _has_recorded_usage(child_ctx.usage):
                ctx.usage.merge_child_usage(child_ctx.usage)
            elif handler_res is not None and (handler_res.usage or handler_res.llm_calls):
                # 仅在 handler 未经 child_ctx.usage 记账时补合并返回值用量，严防双算
                fallback_child = TurnUsageState(
                    prompt_tokens=int((handler_res.usage or {}).get("promptTokens") or 0),
                    completion_tokens=int((handler_res.usage or {}).get("completionTokens") or 0),
                    cached_tokens=int((handler_res.usage or {}).get("cachedTokens") or 0),
                    reasoning_tokens=int((handler_res.usage or {}).get("reasoningTokens") or 0),
                    llm_calls=int(handler_res.llm_calls or 0),
                )
                if _has_recorded_usage(fallback_child):
                    ctx.usage.merge_child_usage(fallback_child)

    def build_tool(
        self,
        modes: dict[str, ModeSpec],
        *,
        name: str = "dispatch_subtask",
        pack: str = "core",
    ) -> ToolSpec:
        """生成面向大模型暴露的多态子任务委派工具。"""
        cat = self._catalog
        dispatcher = self
        self._delegate_tool_names.add(name)

        @local_tool(
            name=name,
            description=cat.subagent_dispatch_description,
            parameters_schema={
                "type": "object",
                "properties": {
                    "subagent_type": {"type": "string", "description": cat.subagent_dispatch_type_desc},
                    "title": {"type": "string", "description": cat.subagent_dispatch_title_desc},
                    "goal": {"type": "string", "description": cat.subagent_dispatch_goal_desc},
                    "payload": {"type": "object", "description": cat.subagent_dispatch_payload_desc},
                },
                "required": ["subagent_type", "goal"],
            },
            risk_level=ToolRiskLevel.READ,
            pack=pack,
            stage=cat.subagent_dispatch_stage,
            title=cat.subagent_dispatch_title,
        )
        async def _dispatch_tool(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
            st = str(args.get("subagent_type") or "general")
            title = str(args.get("title") or st)
            goal = str(args.get("goal") or "")
            raw_pl = args.get("payload")
            pl = dict(raw_pl) if isinstance(raw_pl, dict) else {}
            mode_spec = modes.get(ctx.mode)
            if mode_spec is None:
                return ToolResult(
                    ok=False,
                    error_code="UNKNOWN_MODE",
                    error_message=cat.subagent_unknown_mode(ctx.mode),
                )
            res = await dispatcher.dispatch(
                subagent_type=st,
                title=title,
                goal=goal,
                mode=mode_spec,
                ctx=ctx,
                payload=pl,
                parent_step_id=ctx.current_step_id,
                event_callback=ctx.emit_event,
                is_cancelled=ctx.is_cancelled_fn,
            )
            return ToolResult(
                ok=res.ok,
                text=res.summary,
                error_code=None if res.ok else (res.error_code or "SUBAGENT_FAILED"),
                error_message=None if res.ok else (res.summary or cat.subagent_error_fallback),
                data={
                    "subagentType": st,
                    "steps": res.steps,
                    "routedPacks": list(res.routed_packs),
                    "routingMode": res.routing_mode,
                    "usage": dict(res.usage),
                    "llmCalls": res.llm_calls,
                    "artifacts": dict(res.artifacts),
                },
            )

        return _dispatch_tool
