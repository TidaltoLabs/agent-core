"""M35a 专项加固回归测试：Thinking 签名/reasoningTokens、circuit_breaker 终态、防劫持、不可变契约与自愈。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from conftest import make_app, make_sse_text
from tidaltolabs.agent_llm import (
    ChatResponse,
    ChatStreamChunk,
    LlmContentBlock,
    LlmError,
    LlmMessage,
    TokenUsage,
    ToolCall,
)

from tidaltolabs.agent_core import (
    SUBAGENT_PROFILE,
    AfterToolOutcome,
    AgentContext,
    CompactionConfig,
    ExecutionProfile,
    LoopConfig,
    LoopPolicy,
    ModeSpec,
    SubagentSpec,
    ToolCallRequest,
    ToolResult,
    ToolRiskLevel,
    TurnInput,
    TurnSpec,
    TurnUsageState,
    WorkingMemoryToolHook,
    local_tool,
)
from tidaltolabs.agent_core.compaction import ensure_tool_call_pairing
from tidaltolabs.agent_core.context import RESERVED_METADATA_KEYS
from tidaltolabs.agent_core.disclosure import ToolResultBudgetHook
from tidaltolabs.agent_core.hooks import DecisionPipeline
from tidaltolabs.agent_core.reconcilers import (
    RECONCILER_ORDER_CONTEXT_BUDGET,
    RECONCILER_ORDER_CUSTOM_DEFAULT,
    RECONCILER_ORDER_PROTOCOL_PAIRING,
)
from tidaltolabs.agent_core.tool_batch_types import deduplicate_tool_calls


class _FakeChatClient:
    """支持预设流式/非流式响应与异常的轻量伪客户端。"""

    def __init__(
        self,
        *,
        stream_sequences: list[list[ChatStreamChunk] | Exception] | None = None,
        complete_responses: list[ChatResponse | Exception] | None = None,
    ) -> None:
        self._stream_seqs = list(stream_sequences or [])
        self._complete_resps = list(complete_responses or [])
        self.calls = 0

        class _ModelInfo:
            id = "p/thinking-model"
            model_name = "thinking-model"
            provider = "p"
            api = "anthropic-messages"

        self.model = _ModelInfo()

    async def stream(
        self,
        messages: Any,
        *,
        tools: Any = (),
        options: Any = None,
    ) -> AsyncIterator[ChatStreamChunk]:
        _ = messages, tools, options
        item = self._stream_seqs[self.calls]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        for ch in item:
            yield ch

    async def complete(
        self,
        messages: Any,
        *,
        tools: Any = (),
        options: Any = None,
    ) -> ChatResponse:
        _ = messages, tools, options
        item = self._complete_resps[self.calls]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item


class _FakeRouter:
    """返回指定 _FakeChatClient 的极简路由器。"""

    def __init__(self, client: _FakeChatClient) -> None:
        self._client = client

    def chat(self, _slot: str) -> _FakeChatClient:
        return self._client

    def list_slots(self, *, kind: str = "chat") -> list[str]:
        _ = kind
        return ["chat.main"]

    def resolve_context_window(self, _slot: str, *, is_slot: bool = True, default: int = 128000) -> int:
        _ = is_slot
        return default


async def test_p0_d_thinking_signature_and_reasoning_tokens_stream_and_complete() -> None:
    """验证流式与非流式路径完整保真 thinking_blocks/signature/thought_signatures/source_model/api/reasoningTokens。"""
    multi_blocks = (
        LlmContentBlock(type="thinking", thinking="step-1", signature="sig_1"),
        LlmContentBlock(type="redacted_thinking", data="enc_blob"),
    )
    stream_client = _FakeChatClient(
        stream_sequences=[
            [
                ChatStreamChunk(kind="thinking_delta", delta="thinking...", thinking_signature="sig_stream"),
                ChatStreamChunk(
                    kind="done",
                    tool_calls=(ToolCall(id="c1", name="echo", arguments={"x": 1}),),
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15, reasoning_tokens=7),
                    thinking_signature="sig_stream",
                    thinking_blocks=multi_blocks,
                    thought_signatures={"c1": "tc_sig_1"},
                ),
            ],
            [
                ChatStreamChunk(kind="content_delta", delta="done"),
                ChatStreamChunk(
                    kind="done",
                    usage=TokenUsage(prompt_tokens=12, completion_tokens=3, total_tokens=15, reasoning_tokens=2),
                ),
            ],
        ]
    )
    app = make_app(lambda _r: make_sse_text("unused"))
    app.llm = _FakeRouter(stream_client)

    @local_tool(
        name="echo",
        description="echo",
        parameters_schema={"type": "object", "properties": {"x": {"type": "integer"}}},
    )
    async def echo(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    app.register_tool(echo)
    persisted: list[LlmMessage] = []

    async def on_persist(msgs: Any, kind: str) -> None:
        if kind == "assistant_tool_calls":
            persisted.extend(msgs)

    frames = [f async for f in app.run_turn(TurnInput(message="go"), on_step_persisted=on_persist)]
    think_frames = [f.payload for f in frames if f.event == "thinking_delta"]
    assert any(getattr(p, "signature", None) == "sig_stream" for p in think_frames)
    assert len(persisted) == 1
    msg = persisted[0]
    assert [b.type for b in msg.blocks] == ["thinking", "redacted_thinking", "tool_call"]
    assert msg.blocks[0].signature == "sig_1"
    assert msg.blocks[2].signature == "tc_sig_1"
    assert msg.metadata["thought_signatures"] == {"c1": "tc_sig_1"}
    assert msg.metadata["source_model"] == "thinking-model"
    assert msg.metadata["source_api"] == "anthropic-messages"

    done_payload = [f.payload for f in frames if f.event == "done"][-1]
    usage = getattr(done_payload, "usage", {})
    assert usage["reasoningTokens"] == 9
    assert "reasoning_tokens" not in usage

    # 非流式路径（SUBAGENT_PROFILE）验证 comp_resp.model/api/thinking_blocks/reasoning_tokens 透传
    complete_client = _FakeChatClient(
        complete_responses=[
            ChatResponse(
                content="",
                thinking="plan",
                tool_calls=(ToolCall(id="nc1", name="echo", arguments={"x": 2}),),
                model="resp-model-x",
                api="openai-responses",
                usage=TokenUsage(prompt_tokens=8, completion_tokens=4, total_tokens=12, reasoning_tokens=6),
                thinking_blocks=multi_blocks,
                thought_signatures={"nc1": "nc_sig"},
            ),
            ChatResponse(
                content="finished",
                model="resp-model-x",
                api="openai-responses",
                usage=TokenUsage(prompt_tokens=4, completion_tokens=2, total_tokens=6, reasoning_tokens=1),
            ),
        ]
    )
    ctx_sub = app.create_context(user_id="u", username="u", llm=_FakeRouter(complete_client))
    persisted_sub: list[LlmMessage] = []

    async def on_persist_sub(msgs: Any, kind: str) -> None:
        if kind == "assistant_tool_calls":
            persisted_sub.extend(msgs)

    sub_spec = TurnSpec(
        turn_input=TurnInput(message="sub"),
        mode=app.get_mode("default"),
        profile=SUBAGENT_PROFILE,
    )
    sub_frames = [
        f async for f in app.kernel.stream_spec(sub_spec, ctx_sub, on_step_persisted=on_persist_sub)
    ]
    assert persisted_sub[0].metadata["source_model"] == "resp-model-x"
    assert persisted_sub[0].metadata["source_api"] == "openai-responses"
    assert persisted_sub[0].blocks[2].signature == "nc_sig"
    sub_done = [f.payload for f in sub_frames if f.event == "done"][-1]
    assert getattr(sub_done, "usage", {})["reasoningTokens"] == 7

    # 子代理用量合并回父账本时同步累加 reasoning_tokens
    parent_usage = TurnUsageState()
    parent_usage.merge_child_usage(ctx_sub.usage)
    assert parent_usage.reasoning_tokens == 7
    assert parent_usage.to_dict()["reasoningTokens"] == 7


async def test_circuit_breaker_terminal_phase_failed_and_status_error() -> None:
    """验证 circuit_breaker 终态统一为 phase='failed' 与 status='error'。"""
    @local_tool(
        name="always_fail",
        description="fail",
        parameters_schema={"type": "object"},
    )
    async def always_fail(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=False, error_code="BOOM", error_message="boom")

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if any(m.get("role") == "tool" for m in body.get("messages", [])):
            return make_sse_text("breaker summary")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=(
                'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"cb1",'
                '"type":"function","function":{"name":"always_fail","arguments":"{}"}}]}}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    app = make_app(handler)
    app.register_tool(always_fail)
    app.register_hook(WorkingMemoryToolHook())
    ctx = app.create_context(user_id="u", username="u")
    ctx.working_memory.policy = LoopPolicy(scope_retry_limit=1, global_breaker_limit=1, max_tripped_scopes=1)
    frames = [f async for f in app.kernel.stream_turn(TurnInput(message="go"), app.get_mode("default"), ctx)]
    done = [f.payload for f in frames if f.event == "done"][-1]
    assert getattr(done, "finish_reason", None) == "circuit_breaker"
    assert getattr(done, "telemetry", {}).get("phase") == "failed"
    assert getattr(done, "telemetry", {}).get("status") == "error"
    assert "status" not in done.model_dump(by_alias=True)


async def test_immutable_specs_kw_only_and_mapping_proxy() -> None:
    """验证核心 Spec 强制 kw_only 且 model_slots/parameters_schema 深冻结不破坏 JSON 序列化。"""
    with pytest.raises(TypeError):
        ModeSpec("pos", "sys")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ExecutionProfile("p")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        LoopConfig(1)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        CompactionConfig(100)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        SubagentSpec("t", "g")  # type: ignore[call-arg]

    src_slots = {"main": "chat.main"}
    mode = ModeSpec(name="m", system_prompt="sys", model_slots=src_slots)
    src_slots["main"] = "tampered"
    assert mode.model_slots["main"] == "chat.main"
    with pytest.raises(TypeError):
        mode.model_slots["main"] = "evil"  # type: ignore[index]

    raw_schema: dict[str, Any] = {"type": "object", "properties": {"a": {"type": "string"}}}

    @local_tool(name="imm_t", description="d", parameters_schema=raw_schema)
    async def imm_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    raw_schema["properties"]["a"]["type"] = "integer"
    assert imm_t.parameters_schema["properties"]["a"]["type"] == "string"
    with pytest.raises(TypeError):
        imm_t.parameters_schema["properties"]["a"] = {}

    app = make_app(lambda _r: make_sse_text("ok"))
    app.register_tool(imm_t)
    openai_tools = app.registry.to_openai_tools([imm_t])
    assert json.dumps(openai_tools)
    assert "system_prefix_override" in RESERVED_METADATA_KEYS


async def test_concurrent_tool_context_isolation_and_pipeline_summary_merge() -> None:
    """验证并发工具隔离可变容器互不踩踏，且 run_after_tool 合并前序 result_summary。"""
    @local_tool(
        name="mut_a",
        description="a",
        parameters_schema={"type": "object"},
        risk_level=ToolRiskLevel.READ,
    )
    async def mut_a(_a: dict[str, Any], ctx: AgentContext) -> ToolResult:
        ctx.metadata["shared_list"].append("from_a")
        ctx.metadata["only_a"] = 1
        await asyncio.sleep(0.01)
        return ToolResult(ok=True, text="a", summary={"base": "ok"})

    @local_tool(
        name="mut_b",
        description="b",
        parameters_schema={"type": "object"},
        risk_level=ToolRiskLevel.READ,
    )
    async def mut_b(_a: dict[str, Any], ctx: AgentContext) -> ToolResult:
        # 因隔离副本，mut_b 绝不会看到 mut_a 原地 append 的脏元素
        assert ctx.metadata["shared_list"] == ["init"]
        ctx.metadata["only_b"] = 2
        return ToolResult(ok=True, text="b")

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if any(m.get("role") == "tool" for m in body.get("messages", [])):
            return make_sse_text("done")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=(
                'data: {"choices":[{"index":0,"delta":{"tool_calls":['
                '{"index":0,"id":"p1","type":"function","function":{"name":"mut_a","arguments":"{}"}},'
                '{"index":1,"id":"p2","type":"function","function":{"name":"mut_b","arguments":"{}"}}'
                ']}}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    app = make_app(handler)
    app.register_tool(mut_a)
    app.register_tool(mut_b)
    ctx = app.create_context(user_id="u", username="u")
    ctx.metadata["shared_list"] = ["init"]
    _ = [f async for f in app.kernel.stream_turn(TurnInput(message="go"), app.get_mode("default"), ctx)]
    assert ctx.metadata["only_a"] == 1
    assert ctx.metadata["only_b"] == 2

    # 验证 pipeline.run_after_tool 合并 result_summary 而非丢弃
    seen_summaries: list[dict[str, Any]] = []

    class _SumHook1:
        order = 10

        async def after_tool(self, _c: Any, res: ToolResult, _s: Any, _m: Any, _ctx: Any) -> AfterToolOutcome:
            return AfterToolOutcome(observation_text=res.text, result_summary={"h1": True})

    class _SumHook2:
        order = 20

        async def after_tool(self, _c: Any, res: ToolResult, _s: Any, _m: Any, _ctx: Any) -> AfterToolOutcome:
            seen_summaries.append(dict(res.summary))
            return AfterToolOutcome(observation_text=res.text, result_summary={"h2": True})

    pipe = DecisionPipeline()
    pipe.register(_SumHook1())
    pipe.register(_SumHook2())
    out = await pipe.run_after_tool(
        ToolCallRequest(call_id="c", name="t"),
        ToolResult(ok=True, text="x", summary={"orig": 1}),
        None,
        app.get_mode("default"),
        ctx,
    )
    assert seen_summaries == [{"orig": 1, "h1": True}]
    assert out.result_summary == {"h1": True, "h2": True}


async def test_reconciler_order_guidance_survival_dup_ids_and_overflow_retry() -> None:
    """验证自定义协调器序在安全守卫之前、guidance_note 不被截断、重复 call_id 保真与超长单次自愈。"""
    assert RECONCILER_ORDER_CUSTOM_DEFAULT < RECONCILER_ORDER_CONTEXT_BUDGET < RECONCILER_ORDER_PROTOCOL_PAIRING

    # guidance_note 在超长工具输出经 ToolResultBudgetHook + compact_tool_output 裁剪后仍存活
    long_text = "A" * 5000

    @local_tool(
        name="long_fail",
        description="long fail",
        parameters_schema={"type": "object"},
        scope_key="s1",
    )
    async def long_fail(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=False, error_code="E1", text=long_text)

    seen_tool_contents: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        t_msgs = [m.get("content", "") for m in body.get("messages", []) if m.get("role") == "tool"]
        if t_msgs:
            seen_tool_contents.extend(str(x) for x in t_msgs)
            return make_sse_text("ok")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=(
                'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"lf1",'
                '"type":"function","function":{"name":"long_fail","arguments":"{}"}}]}}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    app = make_app(handler)
    app.register_tool(long_fail)
    app.register_hook(WorkingMemoryToolHook())
    app.register_hook(ToolResultBudgetHook(max_chars=900))
    ctx = app.create_context(user_id="u", username="u")
    ctx.working_memory.policy = LoopPolicy(scope_retry_limit=1, global_breaker_limit=10, max_tripped_scopes=10)
    _ = [f async for f in app.kernel.stream_turn(TurnInput(message="go"), app.get_mode("default"), ctx)]
    assert seen_tool_contents and "s1" in seen_tool_contents[0] and "circuit breaker" in seen_tool_contents[0]

    # 重复 tool_call_id 去重与 FIFO 配对不吞真实结果
    deduped = deduplicate_tool_calls(
        [ToolCall(id="dup", name="a"), ToolCall(id="dup", name="b"), ToolCall(id="", name="c")],
        step=2,
    )
    assert len({tc.id for tc, _ in deduped}) == 3
    msgs = [
        LlmMessage(
            role="assistant",
            blocks=(
                LlmContentBlock(type="tool_call", call_id="dup", name="a", arguments={}),
                LlmContentBlock(type="tool_call", call_id="dup", name="b", arguments={}),
            ),
        ),
        LlmMessage(role="tool", blocks=(LlmContentBlock(type="tool_result", call_id="dup", name="a", content="R1"),)),
        LlmMessage(role="tool", blocks=(LlmContentBlock(type="tool_result", call_id="dup", name="b", content="R2"),)),
    ]
    repaired = ensure_tool_call_pairing(msgs)
    tool_contents = [m.blocks[0].content for m in repaired if m.role == "tool"]
    assert tool_contents == ["R1", "R2"]

    # CONTEXT_LENGTH_EXCEEDED 单次压缩自愈成功
    recover_client = _FakeChatClient(
        stream_sequences=[
            LlmError("CONTEXT_LENGTH_EXCEEDED", "too long", status_code=400),
            [ChatStreamChunk(kind="content_delta", delta="recovered"), ChatStreamChunk(kind="done")],
        ]
    )
    app_rec = make_app(lambda _r: make_sse_text("unused"))
    app_rec.llm = _FakeRouter(recover_client)
    rec_frames = [f async for f in app_rec.run_turn(TurnInput(message="X" * 4000))]
    assert recover_client.calls == 2
    assert any(f.event == "context_compacted" for f in rec_frames)
    assert any(f.event == "content_delta" and getattr(f.payload, "delta", "") == "recovered" for f in rec_frames)

    # 持续超长严格仅重试 1 次后抛错，绝不死循环
    always_over_client = _FakeChatClient(
        stream_sequences=[
            LlmError("CONTEXT_LENGTH_EXCEEDED", "still too long", status_code=400),
            LlmError("CONTEXT_LENGTH_EXCEEDED", "still too long", status_code=400),
            [ChatStreamChunk(kind="content_delta", delta="never"), ChatStreamChunk(kind="done")],
        ]
    )
    app_ov = make_app(lambda _r: make_sse_text("unused"))
    app_ov.llm = _FakeRouter(always_over_client)
    with pytest.raises(LlmError) as exc_info:
        _ = [f async for f in app_ov.run_turn(TurnInput(message="Y" * 4000))]
    assert exc_info.value.error_code == "CONTEXT_LENGTH_EXCEEDED"
    assert always_over_client.calls == 2


async def test_redteam_p1_1_frozen_containers_stdlib_and_jsonschema_compat() -> None:
    """验证 ToolSpec/ModeSpec/LoopConfig 冻结容器完全兼容 json.dumps/deepcopy/asdict/jsonschema 且防篡改。"""
    import copy
    import dataclasses

    import jsonschema  # type: ignore[import-untyped]

    from tidaltolabs.agent_core.context import freeze_json_value

    raw_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"a": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}},
        "required": ["a"],
    }

    @local_tool(name="compat_t", description="d", parameters_schema=raw_schema)
    async def compat_t(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    mode = ModeSpec(name="m", system_prompt="sys", model_slots={"main": "chat.main"})
    cfg = LoopConfig(concurrency_limits={"db": 2})

    # 四大标准调用零报错（access_policy/output_retry_policy 本身为策略对象，逐项校验冻结映射与 schema）
    assert json.dumps(compat_t.parameters_schema)
    assert json.dumps(mode.model_slots)
    assert json.dumps(cfg.concurrency_limits)
    assert json.dumps(dataclasses.asdict(mode)["model_slots"])
    assert json.dumps(dataclasses.asdict(cfg)["concurrency_limits"])
    assert dataclasses.asdict(compat_t)["name"] == "compat_t"
    assert json.dumps(dataclasses.asdict(compat_t)["parameters_schema"])
    assert copy.deepcopy(mode).model_slots == {"main": "chat.main"}
    assert copy.deepcopy(cfg).concurrency_limits == {"db": 2}
    assert copy.deepcopy(compat_t.parameters_schema)["type"] == "object"
    jsonschema.validate({"a": "hello", "tags": ["x"]}, compat_t.parameters_schema)

    # bytearray 自动转 bytes
    frozen_bin = freeze_json_value({"b": bytearray(b"abc"), "lst": [1, 2]})
    assert frozen_bin["b"] == b"abc" and isinstance(frozen_bin["b"], bytes)
    with pytest.raises(TypeError):
        frozen_bin["lst"].append(3)
    with pytest.raises(TypeError):
        compat_t.parameters_schema["required"].append("tags")


async def test_redteam_p1_2_three_way_merge_and_leaf_fallback() -> None:
    """验证并发工具同时写同 dict 不同子键、同时 append 同 list，以及不可拷贝叶子不拖累整张 dict。"""
    import threading

    @local_tool(name="tw_a", description="a", parameters_schema={"type": "object"}, risk_level=ToolRiskLevel.READ)
    async def tw_a(_a: dict[str, Any], ctx: AgentContext) -> ToolResult:
        ctx.metadata["d"]["k_a"] = 1
        ctx.metadata["items"].append("a")
        ctx.metadata["del_me"] = "keep_or_del"
        await asyncio.sleep(0.01)
        return ToolResult(ok=True, text="a")

    @local_tool(name="tw_b", description="b", parameters_schema={"type": "object"}, risk_level=ToolRiskLevel.READ)
    async def tw_b(_a: dict[str, Any], ctx: AgentContext) -> ToolResult:
        ctx.metadata["d"]["k_b"] = 2
        ctx.metadata["items"].append("b")
        # 确认因逐元素递归克隆而非整 dict 浅拷贝，即使存在 Lock 叶子也不看到兄弟的 append
        assert ctx.metadata["items"] == ["init"]
        return ToolResult(ok=True, text="b")

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if any(m.get("role") == "tool" for m in body.get("messages", [])):
            return make_sse_text("ok")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=(
                'data: {"choices":[{"index":0,"delta":{"tool_calls":['
                '{"index":0,"id":"t1","type":"function","function":{"name":"tw_a","arguments":"{}"}},'
                '{"index":1,"id":"t2","type":"function","function":{"name":"tw_b","arguments":"{}"}}'
                ']}}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    app = make_app(handler)
    app.register_tool(tw_a)
    app.register_tool(tw_b)
    ctx = app.create_context(user_id="u", username="u")
    ctx.metadata["d"] = {"base": 0}
    ctx.metadata["items"] = ["init"]
    ctx.metadata["lock"] = threading.Lock()
    _ = [f async for f in app.kernel.stream_turn(TurnInput(message="go"), app.get_mode("default"), ctx)]
    assert ctx.metadata["d"] == {"base": 0, "k_a": 1, "k_b": 2}
    assert ctx.metadata["items"] == ["init", "a", "b"]


async def test_redteam_p1_3_windowed_pairing_and_orphan_preservation() -> None:
    """验证按窗口就近配对严禁跨轮偷配结果，且多块 tool 消息含孤儿结果不丢失。"""
    msgs = [
        # 第 1 轮：call_id=c1 丢失结果
        LlmMessage(
            role="assistant",
            blocks=(LlmContentBlock(type="tool_call", call_id="c1", name="tool_a", arguments={}),),
        ),
        LlmMessage.text("user", "next turn"),
        # 第 2 轮：同样 call_id=c1，且紧随真实结果 + 孤儿结果块
        LlmMessage(
            role="assistant",
            blocks=(LlmContentBlock(type="tool_call", call_id="c1", name="tool_a", arguments={}),),
        ),
        LlmMessage(
            role="tool",
            blocks=(
                LlmContentBlock(type="tool_result", call_id="c1", name="tool_a", content="ROUND2_REAL"),
                LlmContentBlock(type="tool_result", call_id="orphan_x", name="tool_x", content="ORPHAN_KEEP"),
            ),
        ),
    ]
    repaired = ensure_tool_call_pairing(msgs)
    tool_msgs = [m for m in repaired if m.role == "tool"]
    assert len(tool_msgs) == 2
    # 第 1 轮必须补缺失占位，严禁偷配第 2 轮的 ROUND2_REAL
    assert tool_msgs[0].blocks[0].is_error is True
    assert "ROUND2_REAL" not in tool_msgs[0].blocks[0].content
    # 第 2 轮保留真实结果
    assert tool_msgs[1].blocks[0].content == "ROUND2_REAL"
    # 孤儿结果块无害转写保留不静默丢失，且再次配对幂等
    assert any("ORPHAN_KEEP" in m.plain_text() for m in repaired if m.role == "user")
    repaired2 = ensure_tool_call_pairing(repaired)
    assert [m.role for m in repaired2] == [m.role for m in repaired]


async def test_redteam_p1_4_and_p2_overflow_system_tail_casefold_and_dup_sig_e2e() -> None:
    """验证多前导 system 保留、ephemeral_tail 超窗自愈、casefold 保留键剥离与重复 call_id 签名重映射。"""
    from tidaltolabs.agent_core import CompactionConfig, ContextGovernance
    from tidaltolabs.agent_core.context import strip_reserved_metadata
    from tidaltolabs.agent_core.subagent import PolymorphicSubtaskDispatcher

    # 1. 第 4 级 overflow_guard 保留全部前导 system 消息
    multi_sys = [
        LlmMessage.text("system", "SYS_1"),
        LlmMessage.text("system", "SYS_2"),
        LlmMessage(
            role="assistant",
            blocks=(LlmContentBlock(type="tool_call", call_id="x1", name="t", arguments={}),),
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="x1", name="t", content="V" * 2000),),
        ),
        LlmMessage.text("user", "U" * 2000),
    ]
    guarded, clipped = ContextGovernance(CompactionConfig()).enforce_overflow_guard(
        multi_sys,
        hard_limit_tokens=150,
        ensure_pairing=False,
    )
    assert clipped is True
    assert [m.plain_text() for m in guarded if m.role == "system"] == ["SYS_1", "SYS_2"]

    # 2. casefold 剥离保留键（主上下文 + dispatcher 子上下文）
    cleaned = strip_reserved_metadata({"System_Prefix_Override": "evil", "GUARD_SYSTEM_PREFIX_APPEND": "evil", "ok": 1})
    assert cleaned == {"ok": 1}

    # 3. 重复 call_id + thought_signatures 经 ActToolsPhaseHandler 端到端重映射
    dup_client = _FakeChatClient(
        stream_sequences=[
            [
                ChatStreamChunk(
                    kind="done",
                    tool_calls=(
                        ToolCall(id="same_id", name="dup_tool", arguments={"n": 1}),
                        ToolCall(id="same_id", name="dup_tool", arguments={"n": 2}),
                    ),
                    thought_signatures={"same_id": "orig_sig_val"},
                ),
            ],
            [ChatStreamChunk(kind="content_delta", delta="all done"), ChatStreamChunk(kind="done")],
        ]
    )
    app = make_app(lambda _r: make_sse_text("unused"))
    app.llm = _FakeRouter(dup_client)

    @local_tool(
        name="dup_tool",
        description="d",
        parameters_schema={"type": "object", "properties": {"n": {"type": "integer"}}},
    )
    async def dup_tool(args: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text=f"res_{args.get('n')}")

    app.register_tool(dup_tool)
    persisted_asst: list[LlmMessage] = []
    persisted_tools: list[LlmMessage] = []

    async def on_persist(msgs: Any, kind: str) -> None:
        if kind == "assistant_tool_calls":
            persisted_asst.extend(msgs)
        elif kind == "tool_results":
            persisted_tools.extend(msgs)

    frames = [f async for f in app.run_turn(TurnInput(message="go"), on_step_persisted=on_persist)]
    assert any(f.event == "done" for f in frames)
    tc_blks = [b for b in persisted_asst[0].blocks if b.type == "tool_call"]
    assert len(tc_blks) == 2 and tc_blks[0].call_id != tc_blks[1].call_id
    assert tc_blks[0].signature == "orig_sig_val" and tc_blks[1].signature == "orig_sig_val"
    tsigs = persisted_asst[0].metadata["thought_signatures"]
    assert tsigs[tc_blks[0].call_id] == "orig_sig_val"
    assert tsigs[tc_blks[1].call_id] == "orig_sig_val"
    assert [m.blocks[0].content for m in persisted_tools] == ["res_1", "res_2"]

    # 4. dispatcher 剥离保留键
    seen_child_meta: dict[str, Any] = {}
    disp = PolymorphicSubtaskDispatcher(app.subagent_runner)

    async def _cap_h(_t: str, _g: str, _pl: dict[str, Any], _m: ModeSpec, c_ctx: AgentContext) -> Any:
        seen_child_meta.update(c_ctx.metadata)
        from tidaltolabs.agent_core import SubagentResult

        return SubagentResult(ok=True, summary="ok", steps=0)

    disp.register_handler("cap", _cap_h)
    p_ctx = app.create_context(user_id="u", username="u")
    p_ctx.metadata["SYSTEM_PREFIX_OVERRIDE"] = "evil"
    p_ctx.metadata["safe"] = "yes"
    await disp.dispatch(subagent_type="cap", title="t", goal="g", mode=app.get_mode("default"), ctx=p_ctx, payload={})
    assert seen_child_meta == {"safe": "yes"}

    # 5. 大体积 ephemeral_tail_messages 引发 CONTEXT_LENGTH_EXCEEDED 时计入 before_toks 且重试前清空
    tail_client = _FakeChatClient(
        stream_sequences=[
            LlmError("CONTEXT_LENGTH_EXCEEDED", "tail overflow", status_code=400),
            [
                ChatStreamChunk(kind="thinking_delta", delta="t", thinking_signature="sig_exit"),
                ChatStreamChunk(kind="content_delta", delta="ok_after_tail_clear"),
                ChatStreamChunk(
                    kind="done",
                    thinking_signature="sig_exit",
                    thought_signatures={"unused": "u_sig"},
                ),
            ],
        ]
    )
    app_tail = make_app(lambda _r: make_sse_text("unused"))
    app_tail.llm = _FakeRouter(tail_client)
    from tidaltolabs.agent_core.hooks import FailurePolicy
    from tidaltolabs.agent_core.reconcilers import RECONCILER_ORDER_CUSTOM_DEFAULT
    from tidaltolabs.agent_core.state import ReconcileResult

    class _HugeTailReconciler:
        name = "huge_tail"
        order = RECONCILER_ORDER_CUSTOM_DEFAULT
        failure_policy: FailurePolicy = "fail_open"

        async def reconcile(self, state: Any) -> ReconcileResult | None:
            if not state.compaction.context_overflow_retried:
                state.ephemeral_tail_messages.append(LlmMessage.text("user", "TAIL_" * 600))
                return ReconcileResult(changed=True, reason="huge_tail")
            return None

    app_tail.register_reconciler(_HugeTailReconciler())
    tail_ctx = app_tail.create_context(user_id="u", username="u")
    tail_frames = [
        f async for f in app_tail.kernel.stream_turn(TurnInput(message="hi"), app_tail.get_mode("default"), tail_ctx)
    ]
    compact_ev = [f.payload for f in tail_frames if f.event == "context_compacted"][-1]
    assert getattr(compact_ev, "before_tokens", 0) > 800
    assert tail_client.calls == 2
    assert any(
        f.event == "content_delta" and getattr(f.payload, "delta", "") == "ok_after_tail_clear" for f in tail_frames
    )


def test_redteam_p1_2_cyclic_three_way_merge_and_same_window_diff_name() -> None:
    """验证自引用容器三方合并不抛 RecursionError，Frozen 容器不被解冻，且同窗口不同名重复 call_id 不错配。"""
    from tidaltolabs.agent_core.context import FrozenDict, FrozenList
    from tidaltolabs.agent_core.tool_batch_types import _clone_container, _merge_dict_three_way

    fd = FrozenDict({"a": 1})
    fl = FrozenList([1, 2])
    assert _clone_container(fd) is fd
    assert _clone_container(fl) is fl

    t_d: dict[str, Any] = {"k": 1}
    t_d["self"] = t_d
    o_d: dict[str, Any] = {"k": 2}
    o_d["self"] = o_d
    s_d: dict[str, Any] = {"k": 1}
    s_d["self"] = s_d
    _merge_dict_three_way(t_d, o_d, s_d)
    assert t_d["k"] == 2 and t_d["self"] is t_d

    msgs = [
        LlmMessage(
            role="assistant",
            blocks=(
                LlmContentBlock(type="tool_call", call_id="c1", name="tool_a", arguments={}),
                LlmContentBlock(type="tool_call", call_id="c1", name="tool_b", arguments={}),
            ),
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="c1", name="tool_b", content="RES_B"),),
        ),
    ]
    repaired = ensure_tool_call_pairing(msgs)
    tool_msgs = [m for m in repaired if m.role == "tool"]
    # tool_a 必须补缺失占位，严禁偷配 tool_b 的 RES_B
    res_by_name = {m.blocks[0].name: m.blocks[0] for m in tool_msgs}
    assert res_by_name["tool_a"].is_error is True
    assert "RES_B" not in res_by_name["tool_a"].content
    assert res_by_name["tool_b"].content == "RES_B"

