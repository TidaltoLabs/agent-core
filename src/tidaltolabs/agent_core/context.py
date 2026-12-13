"""控制平面运行时上下文、输入契约与工具调用载体。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from tidaltolabs.agent_llm import LlmMessage, LlmRouter

from tidaltolabs.agent_core.memory import LoopWorkingMemory

EventSink = Callable[[str, dict[str, Any]], Awaitable[None]]


@dataclass(frozen=True)
class HitlResolution:
    """用户对 HITL 暂停卡做出的点选、动态表单、多轮修订、自定义输入或取消回执。"""

    request_id: str
    selected_option_id: str = ""
    approved: bool = True
    payload: dict[str, Any] = field(default_factory=dict)
    action: Literal["confirm", "revise", "cancel"] = "confirm"
    custom_input: str | None = None

    def __post_init__(self) -> None:
        # 显式取消操作与 approved=False 语义等价，避免下游 Hook 或提示词读到矛盾值
        if self.action == "cancel" and self.approved:
            object.__setattr__(self, "approved", False)


@dataclass(frozen=True)
class TurnInput:
    """单轮 Agent 执行入口参数。"""

    message: str
    mode: str = "default"
    history: Sequence[LlmMessage | dict[str, Any]] = ()
    context_summary: str | None = None
    hitl_resolution: HitlResolution | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCallRequest:
    """待执行的单次工具调用请求。"""

    call_id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    scope_key: str = "default"


@dataclass
class ToolResult:
    """工具执行统一结构化返回。"""

    ok: bool
    data: Any = None
    text: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    scope_key: str = "default"
    extra_events: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class AgentContext:
    """贯穿 System 0/1/2 全生命周期的运行时上下文。"""

    user_id: str | int
    username: str
    mode: str
    principal: Any
    conversation_uid: str
    run_id: str
    llm: LlmRouter
    working_memory: LoopWorkingMemory = field(default_factory=LoopWorkingMemory)
    depth: int = 0
    hitl_resolution: HitlResolution | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)
    current_step_id: str = ""
    parent_step_id: str | None = None
    subagent_id: str | None = None
    phase: str = ""
    event_sink: EventSink | None = None

    async def emit_event(self, event_name: str, payload: dict[str, Any]) -> None:
        """向当前活跃运行流推送实时嵌套事件（如 subagent_step / custom_artifact），未绑定流时安全静默返回。"""
        if self.event_sink is not None:
            await self.event_sink(event_name, payload)

    async def emit_custom_artifact(
        self,
        *,
        artifact_id: str,
        artifact_type: str,
        title: str = "",
        mode: Literal["replace", "merge", "append"] = "replace",
        data: dict[str, Any] | None = None,
        schema_version: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """便捷向当前运行流实时推送开放式自定义交付物事件（第 18 类事件 custom_artifact）。"""
        payload: dict[str, Any] = {
            "artifactId": artifact_id,
            "artifactType": artifact_type,
            "title": title,
            "mode": mode,
            "data": dict(data or {}),
        }
        if schema_version is not None:
            payload["schemaVersion"] = schema_version
        if metadata is not None:
            payload["metadata"] = dict(metadata)
        await self.emit_event("custom_artifact", payload)
