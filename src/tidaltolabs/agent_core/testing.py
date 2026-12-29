"""官方零额外依赖测试双打（不依赖 pytest）：脚本化对话/决策客户端与测试上下文工厂。"""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from tidaltolabs.agent_llm import (
    ChatOptions,
    ChatResponse,
    ChatStreamChunk,
    DecisionAnswer,
    DecisionDiagnostics,
    DecisionQuestion,
    DecisionResult,
    LlmContentBlock,
    LlmMessage,
    TokenUsage,
    ToolCall,
)
from tidaltolabs.agent_protocol import SseEventFrame

from tidaltolabs.agent_core.checkpoint import ShadowWriteInterceptor, SurfaceSpec
from tidaltolabs.agent_core.context import AgentContext, HitlResolution
from tidaltolabs.agent_core.memory import LoopWorkingMemory
from tidaltolabs.agent_core.policy import ToolRiskLevel
from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog
from tidaltolabs.agent_core.tools import ToolRegistry


@dataclass(frozen=True)
class FakeModelInfo:
    """模拟客户端暴露的轻量模型元信息。"""

    id: str = "fake/chat"
    model_name: str = "fake-chat"
    provider: str = "fake"
    api: str = "openai-completions"


@dataclass(frozen=True)
class ScriptedReply:
    """单次脚本化大模型回复定义（同时驱动 stream 与 complete）。"""

    content: str = ""
    thinking: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TokenUsage | None = None
    finish_reason: str | None = None
    thinking_signature: str | None = None
    thinking_blocks: tuple[LlmContentBlock, ...] = ()
    thought_signatures: dict[str, str] = field(default_factory=dict)
    model: str = ""
    api: str = ""
    error: Exception | None = None
    chunk_size: int = 0


class FakeChatClient:
    """按脚本顺序返回回复并记录所有调用历史的模拟对话客户端。"""

    def __init__(
        self,
        replies: Sequence[ScriptedReply] = (),
        *,
        model_id: str = "fake/chat",
        model_name: str = "fake-chat",
        provider: str = "fake",
        api: str = "openai-completions",
    ) -> None:
        self._replies: list[ScriptedReply] = list(replies)
        self._cursor: int = 0
        self.model = FakeModelInfo(id=model_id, model_name=model_name, provider=provider, api=api)
        self.calls: list[dict[str, Any]] = []

    def _next_reply(self) -> ScriptedReply:
        if self._cursor >= len(self._replies):
            raise AssertionError(
                f"FakeChatClient exhausted all {len(self._replies)} scripted replies (call #{self._cursor + 1})"
            )
        reply = self._replies[self._cursor]
        self._cursor += 1
        return reply

    @property
    def remaining(self) -> int:
        """返回尚未被消费的脚本回复数量。"""
        return max(0, len(self._replies) - self._cursor)

    def assert_all_consumed(self) -> None:
        """断言全部脚本化回复均已被消费完毕。"""
        if self.remaining > 0:
            raise AssertionError(
                f"FakeChatClient still has {self.remaining} unconsumed scripted reply(ies) "
                f"(consumed {self._cursor}/{len(self._replies)})"
            )

    async def complete(
        self,
        messages: Sequence[LlmMessage],
        *,
        tools: Sequence[Mapping[str, Any]] = (),
        options: ChatOptions | None = None,
    ) -> ChatResponse:
        """返回脚本化非流式完整响应。"""
        self.calls.append(
            {
                "mode": "complete",
                "messages": list(messages),
                "tools": list(tools),
                "options": options,
            }
        )
        reply = self._next_reply()
        if reply.error is not None:
            raise reply.error
        usage = reply.usage or TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2)
        finish_reason = reply.finish_reason or ("tool_calls" if reply.tool_calls else "stop")
        return ChatResponse(
            content=reply.content,
            thinking=reply.thinking,
            tool_calls=reply.tool_calls,
            finish_reason=finish_reason,
            model=reply.model or self.model.model_name,
            usage=usage,
            thinking_signature=reply.thinking_signature,
            thought_signatures=dict(reply.thought_signatures),
            thinking_blocks=reply.thinking_blocks,
            api=reply.api or self.model.api,
        )

    async def stream(
        self,
        messages: Sequence[LlmMessage],
        *,
        tools: Sequence[Mapping[str, Any]] = (),
        options: ChatOptions | None = None,
    ) -> AsyncIterator[ChatStreamChunk]:
        """按脚本生成流式增量块。"""
        self.calls.append(
            {
                "mode": "stream",
                "messages": list(messages),
                "tools": list(tools),
                "options": options,
            }
        )
        reply = self._next_reply()
        if reply.error is not None:
            raise reply.error
        if reply.thinking:
            yield ChatStreamChunk(
                kind="thinking_delta",
                delta=reply.thinking,
                thinking_signature=reply.thinking_signature,
            )
        if reply.content:
            step = reply.chunk_size if reply.chunk_size > 0 else len(reply.content)
            for start in range(0, len(reply.content), step):
                yield ChatStreamChunk(
                    kind="content_delta",
                    delta=reply.content[start : start + step],
                )
        usage = reply.usage or TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2)
        finish_reason = reply.finish_reason or ("tool_calls" if reply.tool_calls else "stop")
        yield ChatStreamChunk(
            kind="done",
            tool_calls=reply.tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            thinking_signature=reply.thinking_signature,
            thought_signatures=dict(reply.thought_signatures),
            thinking_blocks=reply.thinking_blocks,
            model=reply.model or self.model.model_name,
            api=reply.api or self.model.api,
        )


def _coerce_decision_answer(name: str, q: DecisionQuestion, raw: Any) -> DecisionAnswer:
    if isinstance(raw, DecisionAnswer):
        return raw
    if isinstance(raw, Mapping):
        diag_raw = raw.get("diagnostics")
        if isinstance(diag_raw, DecisionDiagnostics):
            diag = diag_raw
        elif isinstance(diag_raw, Mapping):
            diag = DecisionDiagnostics(
                diagnostics_available=bool(diag_raw.get("diagnostics_available", True)),
                label_mass=float(diag_raw.get("label_mass", 1.0)),
                argmax_is_label=bool(diag_raw.get("argmax_is_label", True)),
                healthy=bool(diag_raw.get("healthy", True)),
            )
        else:
            diag = DecisionDiagnostics(diagnostics_available=True, label_mass=1.0, argmax_is_label=True, healthy=True)
        return DecisionAnswer(
            name=name,
            qtype=q.type,
            choice=raw.get("choice"),
            noul=float(raw["noul"]) if raw.get("noul") is not None else None,
            score=float(raw["score"]) if raw.get("score") is not None else None,
            confidence=float(raw.get("confidence", raw.get("noul") or 1.0)),
            probabilities=dict(raw.get("probabilities") or {}),
            legend=dict(raw.get("legend") or {}),
            diagnostics=diag,
            uncertain=bool(raw.get("uncertain", False)),
        )
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return DecisionAnswer(
            name=name,
            qtype=q.type,
            noul=val if q.type == "noul" else None,
            score=val if q.type == "score" else None,
            confidence=val,
            diagnostics=DecisionDiagnostics(
                diagnostics_available=True,
                label_mass=1.0,
                argmax_is_label=True,
                healthy=True,
            ),
            uncertain=False,
        )
    if isinstance(raw, str):
        return DecisionAnswer(
            name=name,
            qtype=q.type,
            choice=raw,
            confidence=1.0,
            diagnostics=DecisionDiagnostics(
                diagnostics_available=True,
                label_mass=1.0,
                argmax_is_label=True,
                healthy=True,
            ),
            uncertain=False,
        )
    return DecisionAnswer(
        name=name,
        qtype=q.type,
        noul=0.0 if q.type == "noul" else None,
        confidence=0.0,
        diagnostics=DecisionDiagnostics(
            diagnostics_available=True,
            label_mass=1.0,
            argmax_is_label=True,
            healthy=True,
        ),
        uncertain=True,
    )


class FakeDecisionClient:
    """支持固定答案映射或有序脚本消费的模拟 System 1 决策客户端。"""

    def __init__(
        self,
        answers: Mapping[str, DecisionAnswer | Mapping[str, Any] | float | str] | None = None,
        *,
        script: Sequence[DecisionResult | Mapping[str, Any] | Exception] = (),
        ready: bool = True,
        ok: bool = True,
        error_code: str = "",
        default_noul: float = 0.0,
        default_choice: str | None = None,
    ) -> None:
        self._answers = dict(answers or {})
        self._script = list(script)
        self._cursor = 0
        self._ready = ready
        self._ok = ok
        self._error_code = error_code
        self._default_noul = default_noul
        self._default_choice = default_choice
        self.calls: list[dict[str, Any]] = []

    @property
    def is_ready(self) -> bool:
        """指示模拟决策端是否就绪。"""
        return self._ready

    def assert_all_consumed(self) -> None:
        """若使用了有序 script，断言所有脚本项均已消费。"""
        if self._script and self._cursor < len(self._script):
            raise AssertionError(
                f"FakeDecisionClient still has {len(self._script) - self._cursor} unconsumed script item(s)"
            )

    async def decide(
        self,
        state: Mapping[str, Any],
        questions: Mapping[str, DecisionQuestion],
    ) -> DecisionResult:
        """记录入参并返回脚本化或静态映射的校准概率结果。"""
        self.calls.append({"state": dict(state), "questions": dict(questions)})
        if self._script:
            if self._cursor >= len(self._script):
                raise AssertionError(
                    f"FakeDecisionClient exhausted all {len(self._script)} scripted decision(s)"
                )
            item = self._script[self._cursor]
            self._cursor += 1
            if isinstance(item, Exception):
                raise item
            if isinstance(item, DecisionResult):
                return item
            ans_map = {
                qk: _coerce_decision_answer(qk, q, item.get(qk))
                for qk, q in questions.items()
                if qk in item
            }
            return DecisionResult(ok=True, answers=ans_map, latency_ms=1, model="fake-decision")

        if not self._ok:
            return DecisionResult(ok=False, error_code=self._error_code or "FAKE_DECISION_ERROR", latency_ms=1)

        out_answers: dict[str, DecisionAnswer] = {}
        for qk, q in questions.items():
            if qk in self._answers:
                out_answers[qk] = _coerce_decision_answer(qk, q, self._answers[qk])
            elif q.type == "noul":
                out_answers[qk] = _coerce_decision_answer(qk, q, self._default_noul)
            elif q.type == "choice" and self._default_choice is not None:
                out_answers[qk] = _coerce_decision_answer(qk, q, self._default_choice)
            else:
                out_answers[qk] = _coerce_decision_answer(qk, q, None)
        return DecisionResult(ok=True, answers=out_answers, latency_ms=1, model="fake-decision")


class ScriptedLlmRouter:
    """完整实现 agent-core 对 ctx.llm 全部调用点的脚本化测试路由器。"""

    def __init__(
        self,
        chat_replies: Sequence[ScriptedReply] | Mapping[str, Sequence[ScriptedReply]] = (),
        *,
        chat_clients: Mapping[str, FakeChatClient] | None = None,
        decision_clients: Mapping[str, FakeDecisionClient] | FakeDecisionClient | None = None,
        context_window: int = 128_000,
        context_windows: Mapping[str, int] | None = None,
        capabilities: Mapping[str, Any] | None = None,
    ) -> None:
        self._chat_clients: dict[str, FakeChatClient] = dict(chat_clients or {})
        if isinstance(chat_replies, Mapping):
            for slot, seq in chat_replies.items():
                self._chat_clients.setdefault(slot, FakeChatClient(seq))
        elif chat_replies:
            self._chat_clients.setdefault("chat.main", FakeChatClient(chat_replies))
        elif not self._chat_clients:
            self._chat_clients["chat.main"] = FakeChatClient(())

        self._default_decision: FakeDecisionClient | None = None
        self._decision_clients: dict[str, FakeDecisionClient] = {}
        if isinstance(decision_clients, FakeDecisionClient):
            self._default_decision = decision_clients
            self._decision_clients["decision.router"] = decision_clients
            self._decision_clients["decision.guard"] = decision_clients
        elif isinstance(decision_clients, Mapping):
            self._decision_clients.update(decision_clients)

        self._default_context_window = int(context_window)
        self._context_windows = {k: int(v) for k, v in (context_windows or {}).items()}
        self._capabilities = dict(capabilities or {})
        self.closed: bool = False

    def chat(self, slot: str) -> FakeChatClient:
        """按槽位返回对应模拟对话客户端（缺失时回落至 chat.main）。"""
        if slot in self._chat_clients:
            return self._chat_clients[slot]
        if "chat.main" in self._chat_clients:
            return self._chat_clients["chat.main"]
        return next(iter(self._chat_clients.values()))

    def decision(self, slot: str) -> FakeDecisionClient:
        """按槽位返回对应模拟决策客户端（缺失时返回未就绪空端）。"""
        if slot in self._decision_clients:
            return self._decision_clients[slot]
        if self._default_decision is not None:
            return self._default_decision
        return FakeDecisionClient(ready=False)

    def resolve_capability(self, slot: str, *, is_slot: bool = True) -> Any:
        """返回槽位模拟能力描述；若显式配置为 None 则抛出 LookupError 以模拟不可用。"""
        _ = is_slot
        if slot in self._capabilities:
            cap = self._capabilities[slot]
            if cap is None:
                raise LookupError(f"No capability registered for slot {slot!r}")
            return cap
        return {"slot": slot, "tool_calling": True, "streaming": True}

    def resolve_context_window(
        self,
        slot: str,
        *,
        is_slot: bool = True,
        default: int = 128_000,
    ) -> int:
        """返回槽位模拟上下文窗口大小。"""
        _ = is_slot
        if slot in self._context_windows:
            return self._context_windows[slot]
        return self._default_context_window or int(default)

    def list_slots(self, *, kind: str | None = None) -> list[str]:
        """列出模拟路由器注册的全部槽位名称。"""
        if kind == "chat":
            return list(self._chat_clients.keys())
        if kind == "decision":
            return list(self._decision_clients.keys())
        return [*self._chat_clients.keys(), *self._decision_clients.keys()]

    def assert_all_consumed(self) -> None:
        """断言全部聊天与决策模拟客户端均已消费完预设脚本。"""
        for client in self._chat_clients.values():
            client.assert_all_consumed()
        checked: set[int] = set()
        for dec in (*self._decision_clients.values(), *([self._default_decision] if self._default_decision else [])):
            if id(dec) in checked:
                continue
            checked.add(id(dec))
            dec.assert_all_consumed()

    async def aclose(self) -> None:
        """标记模拟路由器已关闭。"""
        self.closed = True


def make_test_context(
    *,
    llm: Any | None = None,
    user_id: str | int = "test_user",
    username: str = "test_user",
    mode: str = "default",
    principal: Any = None,
    conversation_uid: str = "conv_test",
    run_id: str = "run_test",
    prompt_catalog: PromptCatalog | None = None,
    metadata: Mapping[str, Any] | None = None,
    hitl_resolution: HitlResolution | None = None,
    **kwargs: Any,
) -> AgentContext:
    """快速构造用于单元测试的 AgentContext 实例（不依赖 pytest）。"""
    eff_llm = llm if llm is not None else ScriptedLlmRouter()
    cat = prompt_catalog or DEFAULT_PROMPT_CATALOG
    return AgentContext(
        user_id=user_id,
        username=username,
        mode=mode,
        principal=principal,
        conversation_uid=conversation_uid,
        run_id=run_id,
        llm=eff_llm,
        working_memory=kwargs.pop("working_memory", LoopWorkingMemory(prompt_catalog=cat)),
        hitl_resolution=hitl_resolution,
        metadata=dict(metadata or {}),
        **kwargs,
    )


async def collect_turn_frames(stream: AsyncIterable[SseEventFrame]) -> list[SseEventFrame]:
    """收集异步 SSE 事件帧流为列表。"""
    return [frame async for frame in stream]


def build_sample_surface_spec(
    *,
    runtime_key: str = "sample-runtime",
    always_on_keys: Sequence[str] = ("system_0", "guardrails"),
    always_on_max_chars: int = 8_000,
    read_allowlist: Sequence[str] = ("surface/**",),
    editable_surface: Sequence[str] = ("surface/prompts/**", "surface/skills/**"),
    frozen_tools: Iterable[str] = ("search_tools",),
    max_risk_ceiling: ToolRiskLevel = ToolRiskLevel.READ,
    leak_globs: Sequence[str] = ("secrets/**", "holdout/**", "**/*.key"),
    skill_trigger_required: bool = True,
) -> SurfaceSpec:
    """构造用于单测与宿主烟测的最小合法 `SurfaceSpec` 样例。"""
    return SurfaceSpec(
        runtime_key=runtime_key,
        always_on_keys=tuple(always_on_keys),
        always_on_max_chars=always_on_max_chars,
        read_allowlist=tuple(read_allowlist),
        editable_surface=tuple(editable_surface),
        frozen_tools=frozenset(frozen_tools),
        max_risk_ceiling=max_risk_ceiling,
        leak_globs=tuple(leak_globs),
        skill_trigger_required=skill_trigger_required,
    )


def assert_shadow_no_writes(
    interceptor: ShadowWriteInterceptor,
    *,
    executed_tools: Iterable[str] = (),
    registry: ToolRegistry | None = None,
    allowed_shadowed: Iterable[str] | None = None,
) -> None:
    """断言影子写拦截器维持 Fail-Closed 最高优先级配置且未放行任何非只读工具真实执行。"""
    if interceptor.order != 0:
        raise AssertionError(
            f"ShadowWriteInterceptor must run at order=0, got {interceptor.order}"
        )
    if interceptor.failure_policy != "fail_closed":
        raise AssertionError(
            f"ShadowWriteInterceptor must use failure_policy='fail_closed', got {interceptor.failure_policy!r}"
        )
    executed = list(executed_tools)
    if executed:
        if registry is None:
            raise AssertionError("registry is required when verifying executed_tools")
        for tool_name in executed:
            spec = registry.get(tool_name)
            if spec is None:
                raise AssertionError(
                    f"Unknown tool {tool_name!r} bypassed ShadowWriteInterceptor and executed"
                )
            if type(spec.risk_level) is not ToolRiskLevel or spec.risk_level is not ToolRiskLevel.READ:
                raise AssertionError(
                    f"Non-READ tool {tool_name!r} (risk={spec.risk_level!r}) bypassed ShadowWriteInterceptor"
                )
    if allowed_shadowed is not None:
        allowed_set = set(allowed_shadowed)
        actual_set = set(interceptor.shadowed_tool_names)
        unexpected = sorted(actual_set - allowed_set)
        if unexpected:
            raise AssertionError(
                f"Unexpected tools intercepted by ShadowWriteInterceptor: {unexpected}"
            )


__all__ = [
    "FakeChatClient",
    "FakeDecisionClient",
    "FakeModelInfo",
    "ScriptedLlmRouter",
    "ScriptedReply",
    "assert_shadow_no_writes",
    "build_sample_surface_spec",
    "collect_turn_frames",
    "make_test_context",
]
