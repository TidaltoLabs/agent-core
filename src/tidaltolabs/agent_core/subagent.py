"""深度=1 受控 Subagent 并行分治执行器（支持 System 1 工具包瘦身与实时事件透传）。"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from tidaltolabs.agent_llm import ChatOptions, DecisionQuestion, LlmContentBlock, LlmMessage

from tidaltolabs.agent_core.compaction import ContextGovernance
from tidaltolabs.agent_core.context import AgentContext
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.tools import ToolRegistry, ToolSpec

SubagentEventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]


@dataclass(frozen=True)
class SubagentSpec:
    """子代理任务定义。"""

    title: str
    goal: str
    system_prompt: str = (
        "你是受主助手委派执行单一明确子目标的专项子代理。请直接调用可用工具取证，"
        "完成后仅返回紧凑、精确、客观的中文结论。"
    )
    max_steps: int = 8
    pack_descriptions: Mapping[str, str] = field(default_factory=dict)
    core_packs: frozenset[str] = field(default_factory=lambda: frozenset({"core"}))
    delegate_tool_names: frozenset[str] = field(default_factory=lambda: frozenset({"delegate_subtask"}))
    enable_thinking: bool = False
    timeout_sec: float = 60.0
    enable_decision_quality_guard: bool = True


@dataclass(frozen=True)
class SubagentResult:
    """子代理执行收口结果。"""

    ok: bool
    summary: str
    steps: int
    routed_packs: tuple[str, ...] = ()
    routing_mode: str = "full_default"
    latency_ms: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    cancelled: bool = False


class SubagentRunner:
    """深度硬锁定为 1 的隔离 Subagent 执行引擎。"""

    max_depth: int = 1

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        compaction: ContextGovernance | None = None,
    ) -> None:
        self._registry = registry
        self._compaction = compaction or ContextGovernance()

    async def _select_tools(
        self,
        spec: SubagentSpec,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> tuple[list[ToolSpec], tuple[str, ...], str]:
        full_specs = self._registry.list_tools(
            mode,
            ctx,
            exclude_names=spec.delegate_tool_names,
        )
        if not spec.pack_descriptions:
            return full_specs, (), "full_default"

        slot = mode.model_slots.get("router_decision", "decision.router")
        dec = ctx.llm.decision(slot)
        if not dec.is_ready:
            return full_specs, (), "full_default"

        questions = {
            f"pack::{k}": DecisionQuestion(type="noul", instructions=f"完成以下子目标是否需要工具包 `{k}`（{desc}）？")
            for k, desc in spec.pack_descriptions.items()
        }
        res = await dec.decide({"title": spec.title, "goal": spec.goal}, questions)
        if not res.ok:
            return full_specs, (), "fallback_all"

        if spec.enable_decision_quality_guard and any(
            not ans.diagnostics.healthy for ans in res.answers.values()
        ):
            return full_specs, (), "fallback_all"

        picked = tuple(
            k.removeprefix("pack::")
            for k, ans in res.answers.items()
            if ans.diagnostics.healthy and (ans.noul or 0.0) >= 0.25
        )
        if not picked:
            return full_specs, (), "fallback_all"

        target_packs = set(spec.core_packs) | set(picked)
        routed = self._registry.list_tools(
            mode,
            ctx,
            packs=target_packs,
            exclude_names=spec.delegate_tool_names,
        )
        if not routed:
            return full_specs, (), "fallback_all"
        return routed, picked, "system1_packed"

    async def run(
        self,
        spec: SubagentSpec,
        mode: ModeSpec,
        parent_ctx: AgentContext,
        *,
        parent_step_id: str = "",
        event_callback: SubagentEventCallback | None = None,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
    ) -> SubagentResult:
        started = time.monotonic()
        if parent_ctx.depth >= self.max_depth:
            return SubagentResult(
                ok=False,
                summary="子代理嵌套深度已达上限（max_depth=1），禁止继续向下委派。",
                steps=0,
            )

        try:
            return await asyncio.wait_for(
                self._run_inner(
                    spec,
                    mode,
                    parent_ctx,
                    started=started,
                    parent_step_id=parent_step_id,
                    event_callback=event_callback,
                    is_cancelled=is_cancelled,
                ),
                timeout=max(1.0, float(spec.timeout_sec)),
            )
        except asyncio.TimeoutError:
            return SubagentResult(
                ok=False,
                summary="子任务执行超时，请缩小查询范围或拆分子问题后重试。",
                steps=0,
                latency_ms=int((time.monotonic() - started) * 1000),
            )

    async def _run_inner(
        self,
        spec: SubagentSpec,
        mode: ModeSpec,
        parent_ctx: AgentContext,
        *,
        started: float,
        parent_step_id: str,
        event_callback: SubagentEventCallback | None,
        is_cancelled: Callable[[], Awaitable[bool]] | None,
    ) -> SubagentResult:
        subagent_id = f"sub_{uuid.uuid4().hex[:8]}"
        child_ctx = AgentContext(
            user_id=parent_ctx.user_id,
            username=parent_ctx.username,
            mode=parent_ctx.mode,
            principal=parent_ctx.principal,
            conversation_uid=parent_ctx.conversation_uid,
            run_id=parent_ctx.run_id,
            llm=parent_ctx.llm,
            depth=parent_ctx.depth + 1,
            metadata=dict(parent_ctx.metadata),
        )

        visible_specs, picked_packs, routing_mode = await self._select_tools(spec, mode, child_ctx)
        tools_schema = self._registry.to_openai_tools(visible_specs)
        sub_slot = mode.model_slots.get("subagent", "chat.subagent")
        main_slot = mode.model_slots.get("main", "chat.main")
        if sub_slot not in child_ctx.llm.config.slots and main_slot in child_ctx.llm.config.slots:
            sub_slot = main_slot
        chat = child_ctx.llm.chat(sub_slot)

        messages: list[LlmMessage] = [
            LlmMessage.text("system", spec.system_prompt),
            LlmMessage.text("user", f"子任务标题：{spec.title}\n子任务目标：{spec.goal}"),
        ]

        usage_totals: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
        }

        def _acc_usage(resp_obj: Any) -> None:
            u = getattr(resp_obj, "usage", None)
            if u is None:
                return
            p = int(getattr(u, "prompt_tokens", 0) or 0)
            c = int(getattr(u, "completion_tokens", 0) or 0)
            ca = int(getattr(u, "cached_tokens", 0) or 0)
            usage_totals["prompt_tokens"] += p
            usage_totals["completion_tokens"] += c
            usage_totals["total_tokens"] += p + c
            usage_totals["cached_tokens"] += ca

        steps = 0
        final_text = ""
        for step_idx in range(1, max(1, spec.max_steps) + 1):
            if is_cancelled is not None and await is_cancelled():
                return SubagentResult(
                    ok=False,
                    summary="子任务已按用户请求中止。",
                    steps=steps,
                    routed_packs=picked_packs,
                    routing_mode=routing_mode,
                    latency_ms=int((time.monotonic() - started) * 1000),
                    usage=usage_totals,
                    cancelled=True,
                )

            steps = step_idx
            messages, _ = self._compaction.maybe_micro_compact(messages)
            messages, _ = self._compaction.enforce_overflow_guard(messages)

            resp = await chat.complete(
                messages,
                tools=tools_schema,
                options=ChatOptions(enable_thinking=spec.enable_thinking),
            )
            _acc_usage(resp)

            if not resp.tool_calls:
                final_text = resp.content.strip()
                break

            tc_blocks = tuple(
                LlmContentBlock(type="tool_call", call_id=tc.id, name=tc.name, arguments=tc.arguments)
                for tc in resp.tool_calls
            )
            messages.append(LlmMessage(role="assistant", blocks=tc_blocks))

            for tc in resp.tool_calls:
                if is_cancelled is not None and await is_cancelled():
                    return SubagentResult(
                        ok=False,
                        summary="子任务已按用户请求中止。",
                        steps=steps,
                        routed_packs=picked_packs,
                        routing_mode=routing_mode,
                        latency_ms=int((time.monotonic() - started) * 1000),
                        usage=usage_totals,
                        cancelled=True,
                    )

                step_id = f"{subagent_id}_s{step_idx}"
                if event_callback is not None:
                    await event_callback(
                        "subagent_step",
                        {
                            "parentStepId": parent_step_id or "subagent",
                            "subagentId": subagent_id,
                            "subagentTitle": spec.title,
                            "stepId": step_id,
                            "status": "running",
                            "title": f"执行 {tc.name}",
                        },
                    )
                res = await self._registry.dispatch(
                    tc.name,
                    tc.arguments,
                    mode,
                    child_ctx,
                    excluded_names=spec.delegate_tool_names,
                )
                obs = self._compaction.compact_tool_output(
                    res.text if res.ok else (res.error_message or f"error:{res.error_code}")
                )
                if event_callback is not None:
                    await event_callback(
                        "subagent_step",
                        {
                            "parentStepId": parent_step_id or "subagent",
                            "subagentId": subagent_id,
                            "subagentTitle": spec.title,
                            "stepId": step_id,
                            "status": "ok" if res.ok else "error",
                            "title": f"完成 {tc.name}",
                            "summary": obs[:120],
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
                                content=obs,
                                is_error=not res.ok,
                            ),
                        ),
                    )
                )
        else:
            fallback = await chat.complete(
                messages + [LlmMessage.text("user", "子任务步数已达上限，请直接总结已取得的结果。")],
                tools=(),
                options=ChatOptions(enable_thinking=False),
            )
            _acc_usage(fallback)
            final_text = fallback.content.strip()

        return SubagentResult(
            ok=True,
            summary=final_text or json.dumps({"note": "子任务未返回文本结论"}, ensure_ascii=False),
            steps=steps,
            routed_packs=picked_packs,
            routing_mode=routing_mode,
            latency_ms=int((time.monotonic() - started) * 1000),
            usage=usage_totals,
        )
