"""工具批处理辅助函数与步骤展示数据契约（供 tool_batch 与 kernel 共享）。"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from tidaltolabs.agent_llm import LlmContentBlock, LlmMessage, ToolCall
from tidaltolabs.agent_protocol import HitlRequestPayload

from tidaltolabs.agent_core.compaction import extract_message_text
from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.tools import ToolSpec


def normalize_tool_args(raw_args: Any) -> dict[str, Any]:
    """将工具参数统一归一化为 dict；损坏或非对象 JSON 字符串保留 `_raw` 原文供校验钩子识别。"""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        if not raw_args.strip():
            return {}
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {"_raw": raw_args}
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


def make_tool_msg(tc: ToolCall, content: str, *, is_error: bool = False) -> LlmMessage:
    """构造单条标准 tool_result 消息。"""
    return LlmMessage(
        role="tool",
        blocks=(
            LlmContentBlock(
                type="tool_result",
                call_id=tc.id,
                name=tc.name,
                content=content,
                is_error=is_error,
            ),
        ),
    )


def record_observation(tc: ToolCall, tool_msg: LlmMessage, observations_out: list[str]) -> None:
    """使用 extract_message_text 提取工具可读观测摘要并追加至列表。"""
    obs_txt = extract_message_text(tool_msg)
    observations_out.append(f"- {tc.name}: {obs_txt.replace(chr(10), ' ')[:200]}")


def merge_iso_context(ctx: AgentContext, iso_ctx: AgentContext | None) -> None:
    """将并发隔离子上下文中的渐进披露与审批消费状态合并回父上下文。"""
    if iso_ctx is None:
        return
    if iso_ctx.active_packs is not ctx.active_packs and iso_ctx.active_packs is not None:
        merged_packs = (
            list(iso_ctx.active_packs)
            if ctx.active_packs is None
            else list(dict.fromkeys([*ctx.active_packs, *iso_ctx.active_packs]))
        )
        ctx.active_packs = merged_packs
    if iso_ctx.extra_tool_names is not ctx.extra_tool_names and iso_ctx.extra_tool_names:
        ctx.extra_tool_names = list(dict.fromkeys([*ctx.extra_tool_names, *iso_ctx.extra_tool_names]))
    if iso_ctx.hitl_approval_consumed:
        ctx.hitl_approval_consumed = True
