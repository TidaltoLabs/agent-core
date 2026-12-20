"""agent-core 测试公共夹具与异步 mock 构建工厂。"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import Any

import httpx
import pytest
from tidaltolabs.agent_llm import (
    LlmKitConfig,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RouterOptions,
    SlotBinding,
)
from tidaltolabs.agent_llm.adapters.systemone import register_systemone_adapter

from tidaltolabs.agent_core import (
    AgentContext,
    AgentRuntimeApp,
    CompactionConfig,
    LoopConfig,
    ModeSpec,
    PromptCatalog,
)

_CREATED_ROUTERS: list[LlmRouter] = []


@pytest.fixture(autouse=True)
async def _cleanup_created_routers() -> AsyncIterator[None]:
    """自动释放每个测试通过 make_router 创建的 LlmRouter 连接池。"""
    yield
    while _CREATED_ROUTERS:
        router = _CREATED_ROUTERS.pop()
        await router.aclose()


def make_sse_response(
    chunks: Sequence[dict[str, Any]],
    *,
    status_code: int = 200,
) -> httpx.Response:
    """将一组 OpenAI 兼容流式分片封装为标准 text/event-stream HTTP 响应。"""
    lines = [f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n" for chunk in chunks]
    lines.append("data: [DONE]\n\n")
    return httpx.Response(
        status_code,
        headers={"content-type": "text/event-stream"},
        content="".join(lines).encode("utf-8"),
    )


def make_sse_text(
    text: str,
    *,
    thinking: str | None = None,
    usage: dict[str, int] | None = None,
    finish_reason: str = "stop",
) -> httpx.Response:
    """构建单段纯文本（可选 thinking 与 usage）的 SSE 响应。"""
    chunks: list[dict[str, Any]] = []
    if thinking:
        chunks.append({"choices": [{"delta": {"reasoning_content": thinking}, "finish_reason": None}]})
    if text:
        chunks.append({"choices": [{"delta": {"content": text}, "finish_reason": None}]})
    done_chunk: dict[str, Any] = {"choices": [{"delta": {}, "finish_reason": finish_reason}]}
    if usage is not None:
        done_chunk["usage"] = usage
    chunks.append(done_chunk)
    return make_sse_response(chunks)


def make_sse_tool_calls(
    calls: Sequence[tuple[str, str, dict[str, Any] | str]],
    *,
    text: str | None = None,
    thinking: str | None = None,
    usage: dict[str, int] | None = None,
) -> httpx.Response:
    """构建包含一次或多次工具调用的 SSE 响应。"""
    chunks: list[dict[str, Any]] = []
    if thinking:
        chunks.append({"choices": [{"delta": {"reasoning_content": thinking}, "finish_reason": None}]})
    if text:
        chunks.append({"choices": [{"delta": {"content": text}, "finish_reason": None}]})
    tc_deltas = []
    for idx, (call_id, name, args) in enumerate(calls):
        raw_args = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        tc_deltas.append(
            {
                "index": idx,
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": raw_args},
            }
        )
    chunks.append({"choices": [{"delta": {"tool_calls": tc_deltas}, "finish_reason": None}]})
    done_chunk: dict[str, Any] = {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}
    if usage is not None:
        done_chunk["usage"] = usage
    chunks.append(done_chunk)
    return make_sse_response(chunks)


def make_router(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    models: Mapping[str, ModelSpec] | None = None,
    slots: Mapping[str, SlotBinding] | None = None,
    providers: Mapping[str, ProviderConfig] | None = None,
    enable_systemone: bool = False,
) -> LlmRouter:
    """构造带 MockTransport 的隔离 LlmRouter，按需显式注册 SystemOneAdapter。"""
    eff_providers = dict(
        providers
        or {
            "mock": ProviderConfig(
                id="mock",
                base_url="http://mock.local/v1",
            )
        }
    )
    eff_models = dict(
        models
        or {
            "mock/chat": ModelSpec(
                id="mock/chat",
                provider="mock",
                model_name="mock-chat",
                kind="chat",
                api="openai-completions",
                context_window=128_000,
            )
        }
    )
    eff_slots = dict(
        slots
        or {
            "chat.main": SlotBinding(slot="chat.main", kind="chat", primary="mock/chat"),
            "chat.subagent": SlotBinding(slot="chat.subagent", kind="chat", primary="mock/chat"),
            "chat.compactor": SlotBinding(slot="chat.compactor", kind="chat", primary="mock/chat"),
        }
    )
    if enable_systemone:
        eff_providers.setdefault(
            "sys1",
            ProviderConfig(id="sys1", base_url="http://sys1.local/v1"),
        )
        eff_models.setdefault(
            "sys1/one",
            ModelSpec(
                id="sys1/one",
                provider="sys1",
                model_name="systemone",
                kind="decision",
                api="systemone",
            ),
        )
        eff_slots.setdefault("decision.guard", SlotBinding(slot="decision.guard", kind="decision", primary="sys1/one"))
        eff_slots.setdefault(
            "decision.router",
            SlotBinding(slot="decision.router", kind="decision", primary="sys1/one"),
        )

    cfg = LlmKitConfig(providers=eff_providers, models=eff_models, slots=eff_slots)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, options=RouterOptions(http_client=client))
    if enable_systemone:
        register_systemone_adapter(router)
    _CREATED_ROUTERS.append(router)
    return router


def make_app(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    mode_name: str = "default",
    system_prompt: str = "You are a helpful assistant.",
    compaction_config: CompactionConfig | None = None,
    loop_config: LoopConfig | None = None,
    prompt_catalog: PromptCatalog | None = None,
    enable_systemone: bool = False,
) -> AgentRuntimeApp:
    """构造预注册单一默认模式的 AgentRuntimeApp 测试实例。"""
    router = make_router(handler, enable_systemone=enable_systemone)
    app = AgentRuntimeApp(
        llm=router,
        compaction_config=compaction_config,
        loop_config=loop_config,
        prompt_catalog=prompt_catalog,
    )
    app.register_mode(ModeSpec(name=mode_name, system_prompt=system_prompt))
    return app


def make_context(
    router: LlmRouter,
    *,
    user_id: str | int = "u1",
    username: str = "tester",
    mode: str = "default",
    conversation_uid: str = "conv_test",
    run_id: str = "run_test",
    **overrides: Any,
) -> AgentContext:
    """构造最小可用的强类型 AgentContext 测试实例。"""
    return AgentContext(
        user_id=user_id,
        username=username,
        mode=mode,
        principal=overrides.pop("principal", None),
        conversation_uid=conversation_uid,
        run_id=run_id,
        llm=router,
        **overrides,
    )
