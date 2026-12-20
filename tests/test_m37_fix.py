"""M37-Fix 专项回归测试：高危审批取消/修订、冻结容器自环与隔离、多 system 自愈保真、流式来源与幽灵字段。"""

from __future__ import annotations

import copy
from collections.abc import AsyncIterator
from typing import Any

import pytest
from conftest import make_app, make_sse_text
from tidaltolabs.agent_llm import (
    ChatStreamChunk,
    LlmContentBlock,
    LlmError,
    LlmMessage,
    TokenUsage,
    ToolCall,
)

from tidaltolabs.agent_core import (
    AgentContext,
    CompactionConfig,
    ContextGovernance,
    HitlResolution,
    ModeSpec,
    ToolCallRequest,
    ToolPauseHitl,
    ToolProceed,
    ToolResult,
    ToolRiskLevel,
    ToolShortCircuitErr,
    TurnInput,
    TurnSpec,
    TurnState,
    local_tool,
)
from tidaltolabs.agent_core.context import FrozenDict, FrozenList, compute_tool_args_hash
from tidaltolabs.agent_core.hooks import RiskApprovalBeforeToolHook
from tidaltolabs.agent_core.phases.loop_steps import CallLlmPhaseHandler
from tidaltolabs.agent_core.phases.runtime import TurnRunContext
from tidaltolabs.agent_core.tool_batch import ToolBatchExecutor
from tidaltolabs.agent_core.tool_batch_types import _clone_container, _merge_dict_three_way
from tidaltolabs.agent_core.tools import ToolSpec


async def test_risk_approval_cancel_revise_match_request_id_and_confirm_strict() -> None:
    """验证 cancel/revise 可仅凭 request_id 匹配不重弹，confirm 缺 toolName 或哈希仍严格拦截。"""
    hook = RiskApprovalBeforeToolHook()
    async def _noop_handler(_args: dict[str, Any], _ctx: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    spec = ToolSpec(
        name="danger_delete",
        description="delete resource",
        parameters_schema={"type": "object", "properties": {"id": {"type": "string"}}},
        risk_level=ToolRiskLevel.APPROVAL_REQUIRED,
        handler=_noop_handler,
    )
    app = make_app(lambda _r: make_sse_text("unused"))
    mode = ModeSpec(name="default", system_prompt="sys")
    call = ToolCallRequest(call_id="c99", name="danger_delete", arguments={"id": "r1"})
    good_hash = compute_tool_args_hash(spec.name, call.arguments)

    # cancel 仅带 request_id 且 payload={}
    ctx_cancel = app.create_context(user_id="u", username="u")
    ctx_cancel.hitl_resolution = HitlResolution(request_id="approval_c99", action="cancel", approved=False, payload={})
    v_cancel = await hook.before_tool(call, spec, mode, ctx_cancel)
    assert isinstance(v_cancel, ToolShortCircuitErr)
    assert v_cancel.error_code == "HITL_REJECTED"
    assert ctx_cancel.hitl_approval_consumed is True

    # revise 仅带 request_id 且 payload={}
    ctx_revise = app.create_context(user_id="u", username="u")
    ctx_revise.hitl_resolution = HitlResolution(request_id="approval_c99", action="revise", approved=False, payload={})
    v_revise = await hook.before_tool(call, spec, mode, ctx_revise)
    assert isinstance(v_revise, ToolShortCircuitErr)
    assert v_revise.error_code == "HITL_REVISION_REQUIRED"

    # 不匹配的 request_id 且无 toolName：cancel 仍应暂停重发审批卡
    ctx_other = app.create_context(user_id="u", username="u")
    ctx_other.hitl_resolution = HitlResolution(request_id="approval_other", action="cancel", approved=False, payload={})
    v_other = await hook.before_tool(call, spec, mode, ctx_other)
    assert isinstance(v_other, ToolPauseHitl)

    # confirm 仅带 request_id 但缺 toolName：严禁放行
    ctx_confirm_no_tool = app.create_context(user_id="u", username="u")
    ctx_confirm_no_tool.hitl_resolution = HitlResolution(
        request_id="approval_c99",
        action="confirm",
        approved=True,
        payload={"argumentsHash": good_hash},
    )
    v_no_tool = await hook.before_tool(call, spec, mode, ctx_confirm_no_tool)
    assert isinstance(v_no_tool, ToolPauseHitl)
    assert not isinstance(v_no_tool, ToolProceed)

    # confirm 带 toolName 但缺 argumentsHash：拦截并标注 arguments_mismatch
    ctx_confirm_no_hash = app.create_context(user_id="u", username="u")
    ctx_confirm_no_hash.hitl_resolution = HitlResolution(
        request_id="approval_c99",
        action="confirm",
        approved=True,
        payload={"toolName": "danger_delete"},
    )
    v_no_hash = await hook.before_tool(call, spec, mode, ctx_confirm_no_hash)
    assert isinstance(v_no_hash, ToolPauseHitl)
    assert v_no_hash.request.metadata.get("reason") == "arguments_mismatch"


def test_frozen_containers_cyclic_deepcopy_clone_isolation_and_merge_guard() -> None:
    """验证 FrozenDict/FrozenList 自环 deepcopy 安全、嵌套可变对象隔离及三方合并防原地修改。"""
    # FrozenDict 自环 deepcopy
    fd_cyc = FrozenDict()
    dict.__setitem__(fd_cyc, "self", fd_cyc)
    dict.__setitem__(fd_cyc, "k", "v")
    fd_copied = copy.deepcopy(fd_cyc)
    assert isinstance(fd_copied, FrozenDict)
    assert fd_copied is not fd_cyc
    assert fd_copied["self"] is fd_copied
    assert fd_copied["k"] == "v"
    with pytest.raises(TypeError):
        fd_copied["x"] = 1

    # FrozenList 自环 deepcopy
    fl_cyc = FrozenList()
    list.append(fl_cyc, fl_cyc)
    list.append(fl_cyc, "item")
    fl_copied = copy.deepcopy(fl_cyc)
    assert isinstance(fl_copied, FrozenList)
    assert fl_copied is not fl_cyc
    assert fl_copied[0] is fl_copied
    assert fl_copied[1] == "item"
    with pytest.raises(TypeError):
        fl_copied.append("bad")

    # _clone_container 对内部混入普通 dict/list 的 Frozen 容器递归隔离并保持只读外层
    nested_dict: dict[str, Any] = {"count": 1}
    nested_list: list[Any] = [1, {"inner": "a"}]
    fd_dirty = FrozenDict()
    dict.__setitem__(fd_dirty, "m", nested_dict)
    dict.__setitem__(fd_dirty, "arr", nested_list)
    cloned_fd = _clone_container(fd_dirty)
    assert isinstance(cloned_fd, FrozenDict)
    assert cloned_fd is not fd_dirty
    assert cloned_fd["m"] is not nested_dict
    assert cloned_fd["arr"] is not nested_list
    cloned_fd["m"]["count"] = 99
    assert nested_dict["count"] == 1
    with pytest.raises(TypeError):
        cloned_fd["new"] = 2

    fl_dirty = FrozenList()
    list.append(fl_dirty, nested_dict)
    cloned_fl = _clone_container(fl_dirty)
    assert isinstance(cloned_fl, FrozenList)
    assert cloned_fl is not fl_dirty
    assert cloned_fl[0] is not nested_dict

    # _clone_container 对自环 FrozenDict/FrozenList 无 RecursionError
    cloned_cyc_fd = _clone_container(fd_cyc)
    assert isinstance(cloned_cyc_fd, FrozenDict)
    assert cloned_cyc_fd["self"] is cloned_cyc_fd
    cloned_cyc_fl = _clone_container(fl_cyc)
    assert isinstance(cloned_cyc_fl, FrozenList)
    assert cloned_cyc_fl[0] is cloned_cyc_fl

    # _merge_dict_three_way 遇到 target 中为 FrozenDict 时走覆写而非原地修改抛 TypeError
    fd_base = FrozenDict({"a": 1})
    target: dict[str, Any] = {"cfg": fd_base}
    snap: dict[str, Any] = {"cfg": {"a": 1}}
    ours: dict[str, Any] = {"cfg": {"a": 2, "b": 3}}
    _merge_dict_three_way(target, ours, snap)
    assert target["cfg"] == {"a": 2, "b": 3}
    assert fd_base["a"] == 1


async def test_multi_leading_system_preserved_after_overflow_self_heal() -> None:
    """验证多条前导 system 消息经过 CONTEXT_LENGTH_EXCEEDED 单次自愈后数量、thinking 与 metadata 全部保留。"""

    class _OverflowOnceClient:
        def __init__(self) -> None:
            self.calls = 0

            class _ModelInfo:
                id = "p/m1"
                model_name = "m1"
                provider = "p"
                api = "openai-completions"

            self.model = _ModelInfo()

        async def stream(
            self,
            messages: Any,
            *,
            tools: Any = (),
            options: Any = None,
        ) -> AsyncIterator[ChatStreamChunk]:
            _ = messages, tools, options
            self.calls += 1
            if self.calls == 1:
                raise LlmError("CONTEXT_LENGTH_EXCEEDED", "context length exceeded", status_code=400)
            yield ChatStreamChunk(kind="content_delta", delta="healed_ok")
            yield ChatStreamChunk(kind="done", usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15))

    class _Router:
        def __init__(self, client: _OverflowOnceClient) -> None:
            self._client = client

        def chat(self, _slot: str) -> _OverflowOnceClient:
            return self._client

        def list_slots(self, *, kind: str = "chat") -> list[str]:
            _ = kind
            return ["chat.main"]

        def resolve_context_window(self, _slot: str, *, is_slot: bool = True, default: int = 128000) -> int:
            _ = is_slot
            return default

    app = make_app(lambda _r: make_sse_text("unused"))
    client = _OverflowOnceClient()
    app.llm = _Router(client)
    mode = ModeSpec(name="default", system_prompt="sys")
    ctx = app.create_context(user_id="u", username="u")
    spec = TurnSpec(turn_input=TurnInput(message="go"), mode=mode)

    sys1 = LlmMessage(
        role="system",
        blocks=(
            LlmContentBlock(type="text", text="SYS_ONE"),
            LlmContentBlock(type="thinking", thinking="sys1-think", signature="s1"),
        ),
        metadata={"source": "policy_v1", "immutable": True},
    )
    sys2 = LlmMessage(
        role="system",
        blocks=(
            LlmContentBlock(type="text", text="SYS_TWO"),
            LlmContentBlock(type="thinking", thinking="sys2-think", signature="s2"),
        ),
        metadata={"source": "tenant_v2"},
    )
    state = TurnState(
        spec=spec,
        mode=mode,
        ctx=ctx,
        messages=[
            sys1,
            sys2,
            LlmMessage.text("user", "U" * 800),
            LlmMessage(
                role="assistant",
                blocks=(
                    LlmContentBlock(type="thinking", thinking="T" * 800, signature="ts"),
                    LlmContentBlock(type="text", text="A" * 400),
                ),
            ),
        ],
    )
    state.phase = "call_llm"
    state.compaction.tier2_failed = True  # 直接触发 overflow guard 路径
    batch_executor = ToolBatchExecutor(
        registry=app.kernel._registry,
        pipeline=app.kernel._pipeline,
        compaction=app.kernel._compaction,
    )
    run = TurnRunContext(
        kernel=app.kernel,
        state=state,
        main_slot="chat.main",
        max_steps=4,
        turn_started=0.0,
        batch_executor=batch_executor,
    )
    frames = [f async for f in CallLlmPhaseHandler().handle(run)]
    assert client.calls == 2
    assert any(f.event == "content_delta" and getattr(f.payload, "delta", "") == "healed_ok" for f in frames)

    sys_after = [m for m in state.messages if m.role == "system"]
    assert len(sys_after) == 2
    assert sys_after[0].metadata == {"source": "policy_v1", "immutable": True}
    assert sys_after[1].metadata == {"source": "tenant_v2"}
    assert any(b.type == "thinking" and b.thinking == "sys1-think" for b in sys_after[0].blocks)
    assert any(b.type == "thinking" and b.thinking == "sys2-think" for b in sys_after[1].blocks)

    # 单独验证 enforce_overflow_guard 第 2 级同样跳过全部前导 system
    gov = ContextGovernance(CompactionConfig())
    guarded, _ = gov.enforce_overflow_guard(
        [sys1, sys2, LlmMessage(role="assistant", blocks=(LlmContentBlock(type="thinking", thinking="X" * 1200),))],
        hard_limit_tokens=150,
        ensure_pairing=True,
    )
    g_sys = [m for m in guarded if m.role == "system"]
    assert len(g_sys) == 2
    assert any(b.type == "thinking" for b in g_sys[0].blocks)
    assert any(b.type == "thinking" for b in g_sys[1].blocks)
    assert g_sys[0].metadata == {"source": "policy_v1", "immutable": True}
    assert g_sys[1].metadata == {"source": "tenant_v2"}


async def test_stream_done_overrides_source_model_and_api() -> None:
    """验证流式 done 携带 chunk.model / chunk.api 时准确记录真实来源模型与协议。"""

    class _FallbackStreamClient:
        def __init__(self) -> None:
            self.calls = 0

            class _ModelInfo:
                id = "primary/model-a"
                model_name = "model-a"
                provider = "primary"
                api = "openai-completions"

            self.model = _ModelInfo()

        async def stream(
            self,
            messages: Any,
            *,
            tools: Any = (),
            options: Any = None,
        ) -> AsyncIterator[ChatStreamChunk]:
            _ = messages, tools, options
            self.calls += 1
            if self.calls == 1:
                yield ChatStreamChunk(
                    kind="done",
                    tool_calls=(ToolCall(id="tc_fb", name="ping_t", arguments={}),),
                    usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
                    model="fallback-model-b",
                    api="anthropic-messages",
                )
                return
            yield ChatStreamChunk(kind="content_delta", delta="ok")
            yield ChatStreamChunk(kind="done", usage=TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7))

    class _Router:
        def __init__(self, client: _FallbackStreamClient) -> None:
            self._client = client

        def chat(self, _slot: str) -> _FallbackStreamClient:
            return self._client

        def list_slots(self, *, kind: str = "chat") -> list[str]:
            _ = kind
            return ["chat.main"]

        def resolve_context_window(self, _slot: str, *, is_slot: bool = True, default: int = 128000) -> int:
            _ = is_slot
            return default

    app = make_app(lambda _r: make_sse_text("unused"))
    app.llm = _Router(_FallbackStreamClient())

    @local_tool(name="ping_t", description="ping", parameters_schema={"type": "object", "properties": {}})
    async def ping_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="pong")

    app.register_tool(ping_t)
    persisted: list[LlmMessage] = []

    async def on_persist(msgs: Any, kind: str) -> None:
        if kind == "assistant_tool_calls":
            persisted.extend(msgs)

    _ = [f async for f in app.run_turn(TurnInput(message="go"), on_step_persisted=on_persist)]
    assert len(persisted) == 1
    assert persisted[0].metadata["source_model"] == "fallback-model-b"
    assert persisted[0].metadata["source_api"] == "anthropic-messages"


async def test_stream_done_duck_typed_chunk_without_model_or_api() -> None:
    """验证流式 done 块为缺少 model/api 属性的鸭子类型对象时不会抛 AttributeError。"""

    class _MinimalDoneChunk:
        def __init__(self, tool_calls: tuple[ToolCall, ...] = (), usage: TokenUsage | None = None) -> None:
            self.kind = "done"
            self.tool_calls = tool_calls
            self.usage = usage

    class _DuckStreamClient:
        def __init__(self) -> None:
            self.calls = 0

            class _ModelInfo:
                id = "primary/duck-model"
                model_name = "duck-model"
                provider = "primary"
                api = "openai-completions"

            self.model = _ModelInfo()

        async def stream(
            self,
            messages: Any,
            *,
            tools: Any = (),
            options: Any = None,
        ) -> AsyncIterator[Any]:
            _ = messages, tools, options
            self.calls += 1
            if self.calls == 1:
                yield _MinimalDoneChunk(
                    tool_calls=(ToolCall(id="tc_duck", name="duck_ping", arguments={}),),
                    usage=TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
                )
                return
            yield ChatStreamChunk(kind="content_delta", delta="duck_ok")
            yield _MinimalDoneChunk(usage=TokenUsage(prompt_tokens=3, completion_tokens=1, total_tokens=4))

    class _Router:
        def __init__(self, client: _DuckStreamClient) -> None:
            self._client = client

        def chat(self, _slot: str) -> _DuckStreamClient:
            return self._client

        def list_slots(self, *, kind: str = "chat") -> list[str]:
            _ = kind
            return ["chat.main"]

        def resolve_context_window(self, _slot: str, *, is_slot: bool = True, default: int = 128000) -> int:
            _ = is_slot
            return default

    app = make_app(lambda _r: make_sse_text("unused"))
    app.llm = _Router(_DuckStreamClient())

    @local_tool(name="duck_ping", description="duck ping", parameters_schema={"type": "object", "properties": {}})
    async def duck_ping(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="pong")

    app.register_tool(duck_ping)
    persisted: list[LlmMessage] = []

    async def on_persist(msgs: Any, kind: str) -> None:
        if kind == "assistant_tool_calls":
            persisted.extend(msgs)

    frames = [f async for f in app.run_turn(TurnInput(message="go"), on_step_persisted=on_persist)]
    assert any(f.event == "content_delta" and getattr(f.payload, "delta", "") == "duck_ok" for f in frames)
    assert len(persisted) == 1
    assert persisted[0].metadata["source_model"] == "duck-model"
    assert persisted[0].metadata["source_api"] == "openai-completions"
