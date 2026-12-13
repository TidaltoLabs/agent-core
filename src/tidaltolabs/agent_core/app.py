"""Capability 插件装配接口、异步执行点契约与 AgentRuntimeApp 控制平面门面。"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from tidaltolabs.agent_llm import LlmRouter
from tidaltolabs.agent_protocol import SseEventFrame

from tidaltolabs.agent_core.compaction import CompactionConfig, ContextGovernance
from tidaltolabs.agent_core.context import AgentContext, ToolResult, TurnInput
from tidaltolabs.agent_core.engine import (
    AgentLoopEngine,
    BeforeStepCallback,
    LoopConfig,
    OnStepPersistedCallback,
)
from tidaltolabs.agent_core.errors import CoreError
from tidaltolabs.agent_core.hooks import DecisionPipeline
from tidaltolabs.agent_core.policy import ModeSpec, ToolRiskLevel
from tidaltolabs.agent_core.subagent import SubagentRunner, SubagentSpec
from tidaltolabs.agent_core.tools import ToolAdapter, ToolRegistry, ToolSpec, local_tool


@dataclass(frozen=True)
class ArtifactResult:
    """异步执行点生成的产出描述。"""

    filename: str
    mime_type: str
    content: bytes
    summary_payload: dict[str, Any] = field(default_factory=dict)


class AsyncExecutionHandler(Protocol):
    """异步后台任务执行点协议（Report / Export / Digest 等插件实现）。"""

    @property
    def task_kind(self) -> str: ...

    async def run(
        self,
        task_uid: str,
        payload: dict[str, Any],
        ctx: AgentContext,
        progress: Callable[[str, int, str], Awaitable[None]],
    ) -> ArtifactResult: ...


class Capability(Protocol):
    """标准能力积木协议：一次 install 向控制平面注入工具、Hook、模式及执行器。"""

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    def install(self, app: AgentRuntimeApp) -> None: ...


class AgentRuntimeApp:
    """控制平面统一装配入口，连接扩展点、决策点与执行引擎。"""

    def __init__(
        self,
        *,
        llm: LlmRouter,
        compaction_config: CompactionConfig | None = None,
        loop_config: LoopConfig | None = None,
    ) -> None:
        self.llm = llm
        self.registry = ToolRegistry()
        self.pipeline = DecisionPipeline()
        self.compaction = ContextGovernance(compaction_config)
        self.engine = AgentLoopEngine(
            registry=self.registry,
            pipeline=self.pipeline,
            compaction=self.compaction,
            config=loop_config,
        )
        self.subagent_runner = SubagentRunner(
            registry=self.registry,
            compaction=self.compaction,
            pipeline=self.pipeline,
            step_options_resolver=loop_config.step_options_resolver if loop_config else None,
            step_presentation_resolver=loop_config.step_presentation_resolver if loop_config else None,
        )
        self._modes: dict[str, ModeSpec] = {}
        self._adapters: list[ToolAdapter] = []
        self._executors: dict[str, AsyncExecutionHandler] = {}
        self._capabilities: dict[str, Capability] = {}

    def register_mode(self, mode: ModeSpec) -> None:
        """注册或更新模式规格。"""
        self._modes[mode.name] = mode

    def get_mode(self, name: str) -> ModeSpec:
        if name not in self._modes:
            raise CoreError("MODE_NOT_FOUND", f"未注册的模式: {name!r}", status_code=404)
        return self._modes[name]

    def register_tool(self, spec: ToolSpec) -> None:
        """注册单个工具并校验关联模式的风险策略。"""
        if spec.modes:
            for mname in spec.modes:
                if mname in self._modes:
                    self.registry.validate_against_mode(spec, self._modes[mname])
        else:
            for m in self._modes.values():
                self.registry.validate_against_mode(spec, m)
        self.registry.register(spec)

    def mount_adapter(self, adapter: ToolAdapter) -> None:
        """挂载外部/本地工具适配器（需调用 sync_adapters() 拉取工具清单）。"""
        self._adapters.append(adapter)

    async def sync_adapters(self, ctx: AgentContext | None = None) -> int:
        """从全部已挂载适配器发现工具并注册到 ToolRegistry，返回同步工具总数。"""
        count = 0
        for adapter in self._adapters:
            discovered = await adapter.discover_tools(ctx)
            for spec in discovered:
                self.register_tool(spec)
                count += 1
        return count

    def register_hook(self, hook: Any) -> None:
        """挂载 System 0 决策点 Hook。"""
        self.pipeline.register(hook)

    def register_executor(self, handler: AsyncExecutionHandler) -> None:
        """注册异步长任务执行点处理器。"""
        self._executors[handler.task_kind] = handler

    def get_executor(self, task_kind: str) -> AsyncExecutionHandler | None:
        return self._executors.get(task_kind)

    def register_capability(self, cap: Capability) -> None:
        """装配积木能力插件（幂等按 name 登记）。"""
        if cap.name in self._capabilities:
            return
        cap.install(self)
        self._capabilities[cap.name] = cap

    def register_subagent_tool(
        self,
        *,
        name: str = "delegate_subtask",
        pack_descriptions: Mapping[str, str] | None = None,
        core_packs: Iterable[str] = ("core",),
        max_steps: int = 8,
        modes: Iterable[str] = (),
    ) -> ToolSpec:
        """一行装配受控深度=1 Subagent 委派工具，自动接入当前流实时 subagent_step 透传。"""
        packs_map = dict(pack_descriptions or {})
        core_set = frozenset(core_packs)
        runner = self.subagent_runner
        app_ref = self

        @local_tool(
            name=name,
            description="将复杂独立子目标委派给隔离的子代理（depth=1，禁用递归委派）并实时返回进展与结论。",
            parameters_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "子任务简短标题"},
                    "goal": {"type": "string", "description": "需要子代理完成的明确子目标描述"},
                },
                "required": ["goal"],
            },
            modes=modes,
            risk_level=ToolRiskLevel.READ,
            pack="core",
            stage="子代理分析",
            title="委派子代理分析",
        )
        async def _subagent_tool(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
            title = str(args.get("title") or "专项子任务")
            goal = str(args.get("goal") or "")
            mode_spec = app_ref.get_mode(ctx.mode)
            spec = SubagentSpec(
                title=title,
                goal=goal,
                max_steps=max_steps,
                pack_descriptions=packs_map,
                core_packs=core_set,
                delegate_tool_names=frozenset({name}),
            )
            res = await runner.run(
                spec,
                mode_spec,
                ctx,
                parent_step_id=ctx.current_step_id,
                event_callback=ctx.emit_event,
            )
            return ToolResult(
                ok=res.ok,
                text=res.summary,
                data={
                    "steps": res.steps,
                    "routedPacks": list(res.routed_packs),
                    "routingMode": res.routing_mode,
                },
            )

        self.register_tool(_subagent_tool)
        return _subagent_tool

    def create_context(
        self,
        *,
        user_id: str | int,
        username: str,
        mode: str = "default",
        principal: Any = None,
        conversation_uid: str = "",
        run_id: str = "",
        turn: TurnInput | None = None,
    ) -> AgentContext:
        """构造单轮运行时 AgentContext。"""
        return AgentContext(
            user_id=user_id,
            username=username,
            mode=mode,
            principal=principal,
            conversation_uid=conversation_uid or f"conv_{uuid.uuid4().hex[:10]}",
            run_id=run_id or f"run_{uuid.uuid4().hex[:10]}",
            llm=self.llm,
            hitl_resolution=turn.hitl_resolution if turn else None,
            metadata=dict(turn.metadata) if turn else {},
        )

    async def run_turn(
        self,
        turn: TurnInput,
        *,
        user_id: str | int = "anonymous",
        username: str = "anonymous",
        principal: Any = None,
        conversation_uid: str = "",
        run_id: str = "",
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
        before_step: BeforeStepCallback | None = None,
        on_step_persisted: OnStepPersistedCallback | None = None,
    ) -> AsyncIterator[SseEventFrame]:
        """运行单轮对话并流式返回强类型 SSE v1 事件帧。"""
        mode = self.get_mode(turn.mode)
        ctx = self.create_context(
            user_id=user_id,
            username=username,
            mode=mode.name,
            principal=principal,
            conversation_uid=conversation_uid,
            run_id=run_id,
            turn=turn,
        )
        async for frame in self.engine.stream_turn(
            turn,
            mode,
            ctx,
            is_cancelled=is_cancelled,
            before_step=before_step,
            on_step_persisted=on_step_persisted,
        ):
            yield frame

    async def aclose(self) -> None:
        """释放全部工具适配器与模型路由连接池。"""
        for adapter in self._adapters:
            await adapter.aclose()
        await self.llm.aclose()
