"""agent-core v0.7.0 P1 能力单元测试：Schema 校验与侧路修复、中文语种及完成态出口守卫。"""

from __future__ import annotations

import json
from typing import Any

import httpx
from tidaltolabs.agent_llm import (
    LlmKitConfig,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    SlotBinding,
)

from tidaltolabs.agent_core import (
    AgentContext,
    AllowAllAccessPolicy,
    DecisionPipeline,
    ExitAccept,
    ExitForceContinue,
    LoopConfig,
    ModeSpec,
    ReconcileLoopKernel,
    ReplyLanguageExitGateHook,
    SchemaValidateAndRepairHook,
    StandardRiskPolicy,
    ToolCallRequest,
    ToolProceed,
    ToolRegistry,
    ToolResult,
    ToolRiskLevel,
    ToolShortCircuitErr,
    ToolSpec,
    TurnInput,
    UnfinishedTenseExitGateHook,
    is_english_dominant,
    language_ratio,
    local_tool,
    looks_unfinished,
    validate_tool_arguments,
)


async def test_schema_validation_builtin_and_side_repair() -> None:
    """验证 jsonschema 与内置校验双路径、畸形 JSON 拦截、侧路修复与写工具拦截。"""
    schema = {
        "type": "object",
        "properties": {
            "scope": {"type": "string", "enum": ["mine", "team"]},
            "limit": {"type": "integer"},
        },
        "required": ["scope"],
        "additionalProperties": False,
    }
    # 有 jsonschema 与纯标准库两种路径保持一致判错
    for use_js in (True, False):
        errs = validate_tool_arguments(schema, {"scope": "all", "extra": 1, "limit": True}, use_jsonschema=use_js)
        assert len(errs) >= 3
        assert validate_tool_arguments(schema, {"scope": "mine", "limit": 10}, use_jsonschema=use_js) == []

    # 畸形 JSON 标记直接拦截
    mal_errs = validate_tool_arguments(schema, {"_raw": "{broken"})
    assert len(mal_errs) == 1 and "JSON" in mal_errs[0]

    repair_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal repair_calls
        repair_calls += 1
        if repair_calls == 1:
            # 第 1 次故意仍传错枚举，验证重试反馈循环
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "r1",
                                        "function": {"name": "scope", "arguments": '{"scope": "invalid"}'},
                                    }
                                ],
                            },
                        }
                    ]
                },
            )
        # 第 2 次通过名字漂移容错（函数名为属性名 "scope"）修复成合法参数
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {"id": "r2", "function": {"name": "scope", "arguments": '{"scope": "team"}'}}
                            ],
                        },
                    }
                ]
            },
        )

    cfg = LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="https://api.local/v1")},
        models={"p/m": ModelSpec(id="p/m", provider="p", model_name="m", kind="chat", api="openai-completions")},
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, http_client=client)
    ctx = AgentContext(
        user_id="u",
        username="u",
        mode="m",
        principal=None,
        conversation_uid="c_val",
        run_id="r_val",
        llm=router,
    )
    mode = ModeSpec(
        name="m",
        system_prompt="sys",
        access_policy=AllowAllAccessPolicy(),
        risk_policy=StandardRiskPolicy(),
    )

    hook = SchemaValidateAndRepairHook(max_attempts=3, tolerate_name_drift=True)
    read_spec = ToolSpec(
        name="query_tasks",
        description="查询任务",
        parameters_schema=schema,
        handler=lambda a, c: None,  # type: ignore[arg-type,return-value]
        risk_level=ToolRiskLevel.READ,
    )
    write_spec = ToolSpec(
        name="create_task",
        description="创建任务",
        parameters_schema=schema,
        handler=lambda a, c: None,  # type: ignore[arg-type,return-value]
        risk_level=ToolRiskLevel.APPROVAL_REQUIRED,
    )

    # 1. 畸形 JSON 绝不侧路猜参
    v_mal = await hook.before_tool(ToolCallRequest("c0", "query_tasks", {"_raw": "{bad"}), read_spec, mode, ctx)
    assert isinstance(v_mal, ToolShortCircuitErr) and v_mal.error_code == "MALFORMED_ARGUMENTS"

    # 2. 只读工具校验失败自动侧路修复成功
    v_ok = await hook.before_tool(ToolCallRequest("c1", "query_tasks", {"scope": "all"}), read_spec, mode, ctx)
    assert isinstance(v_ok, ToolProceed) and v_ok.override_args == {"scope": "team"}
    assert repair_calls == 2

    # 3. 写工具默认不做侧路猜参，直接打回主模型
    v_write = await hook.before_tool(ToolCallRequest("c2", "create_task", {"scope": "all"}), write_spec, mode, ctx)
    assert isinstance(v_write, ToolShortCircuitErr) and v_write.error_code == "INVALID_ARGUMENTS"
    assert repair_calls == 2
    await client.aclose()


async def test_reply_language_and_unfinished_tense_exit_gates() -> None:
    """验证中文语种改写/兜底/Fail-Open 与未完成将来时拦截收敛。"""
    assert language_ratio("hello world", "Hello there, this is English") is None
    assert language_ratio("帮我查一下", "好的 `query_daily_reports`") is None
    assert is_english_dominant(
        "请查一下项目进展",
        "I am sorry, I cannot access that resource right now because permissions are missing.",
    )
    assert not is_english_dominant(
        "请查一下",
        "已完成查询，工具 `query_daily_reports` 返回如下结果，共 3 条记录。",
    )
    assert looks_unfinished("好的，我接下来会帮你查询一下任务进度！") is True
    assert looks_unfinished("任务已完成调整，详情如下：") is False

    # 1. 改写一次即合格
    step = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal step
        step += 1
        if step == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": "Still mostly English words here without enough Chinese."
                            },
                        }
                    ]
                },
            )
        if step == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": "抱歉，当前权限不足，暂时无法访问该资源。"
                            },
                        }
                    ]
                },
            )
        return httpx.Response(500)

    cfg = LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="https://api.local/v1")},
        models={"p/m": ModelSpec(id="p/m", provider="p", model_name="m", kind="chat", api="openai-completions")},
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(cfg, http_client=client)
    mode = ModeSpec(
        name="m",
        system_prompt="sys",
        access_policy=AllowAllAccessPolicy(),
        risk_policy=StandardRiskPolicy(),
    )

    lang_hook = ReplyLanguageExitGateHook(max_rewrites=2, fallback_reply="固定中文兜底")
    ctx = AgentContext(
        user_id="u",
        username="u",
        mode="m",
        principal=None,
        conversation_uid="c_lang1",
        run_id="r_lang1",
        llm=router,
        latest_user_text="帮我查进度",
    )
    v1 = await lang_hook.check_exit(
        "I cannot access this resource because you do not have permission.",
        mode,
        ctx,
    )
    assert isinstance(v1, ExitAccept) and v1.final_text == "抱歉，当前权限不足，暂时无法访问该资源。"

    # 2. 改写接口持续 500 时走 Fail-Open 放行；若改写成功返回但仍英文为主则走固定中文兜底
    ctx_fail = AgentContext(
        user_id="u",
        username="u",
        mode="m",
        principal=None,
        conversation_uid="c_lang2",
        run_id="r_lang2",
        llm=router,
        latest_user_text="你好",
    )
    v2 = await lang_hook.check_exit("This is a pure english response long enough to check.", mode, ctx_fail)
    assert isinstance(v2, ExitAccept) and v2.final_text == "This is a pure english response long enough to check."

    def always_english_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Still pure English words without Chinese characters at all."},
                    }
                ]
            },
        )

    eng_client = httpx.AsyncClient(transport=httpx.MockTransport(always_english_handler))
    eng_router = LlmRouter(cfg, http_client=eng_client)
    ctx_fb = AgentContext(
        user_id="u",
        username="u",
        mode="m",
        principal=None,
        conversation_uid="c_lang_fb",
        run_id="r_lang_fb",
        llm=eng_router,
        latest_user_text="你好",
    )
    v_fb = await lang_hook.check_exit("This is another long English text that fails rewrite.", mode, ctx_fb)
    assert isinstance(v_fb, ExitAccept) and v_fb.final_text == "固定中文兜底"
    await eng_client.aclose()

    # 3. UnfinishedTenseExitGateHook 联合 ReconcileLoopKernel 收敛测试
    loop_call = 0

    def loop_handler(req: httpx.Request) -> httpx.Response:
        nonlocal loop_call
        loop_call += 1
        body = json.loads(req.content.decode("utf-8"))
        if loop_call == 1:
            payload1 = json.dumps(
                {"choices": [{"delta": {"content": "好的，我这就去帮你查进展！"}}]},
                ensure_ascii=False,
            )
            sse1 = (
                f"data: {payload1}\n\n"
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse1, headers={"content-type": "text/event-stream"})
        assert any("将来时口吻" in str(m.get("content")) for m in body["messages"])
        payload2 = json.dumps(
            {"choices": [{"delta": {"content": "已完成核查，目前全部任务均已收口。"}}]},
            ensure_ascii=False,
        )
        sse2 = (
            f"data: {payload2}\n\n"
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=sse2, headers={"content-type": "text/event-stream"})

    loop_client = httpx.AsyncClient(transport=httpx.MockTransport(loop_handler))
    loop_router = LlmRouter(cfg, http_client=loop_client)
    tense_hook = UnfinishedTenseExitGateHook()
    v_tense = await tense_hook.check_exit("好的，我来帮你处理", mode, ctx)
    assert isinstance(v_tense, ExitForceContinue)

    reg = ToolRegistry()

    @local_tool(name="noop", description="noop", parameters_schema={"type": "object"})
    async def _noop(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    reg.register(_noop)
    pipe = DecisionPipeline()
    pipe.register(tense_hook)
    kernel = ReconcileLoopKernel(registry=reg, pipeline=pipe, config=LoopConfig(max_exit_nudges=1))
    loop_ctx = AgentContext(
        user_id="u",
        username="u",
        mode="m",
        principal=None,
        conversation_uid="c_tense",
        run_id="r_tense",
        llm=loop_router,
    )
    frames = [f async for f in kernel.stream_turn(TurnInput(message="查进展", mode="m"), mode, loop_ctx)]
    text = "".join(
        f.payload.delta  # type: ignore[union-attr]
        for f in frames
        if f.event == "content_delta"
    )
    assert any(f.event == "content_reset" for f in frames)
    assert "已完成核查" in text

    await client.aclose()
    await loop_client.aclose()


async def test_exit_gate_on_enforced_fallback_on_exception_and_post_repair_verdict() -> None:
    """验证 ReplyLanguageExitGateHook 新回调/兜底与 SchemaValidateAndRepairHook 裁决返回分支。"""
    cfg = LlmKitConfig(
        providers={"p": ProviderConfig(id="p", base_url="https://api.local/v1")},
        models={"p/m": ModelSpec(id="p/m", provider="p", model_name="m", kind="chat", api="openai-completions")},
        slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/m")},
    )
    mode = ModeSpec(
        name="m",
        system_prompt="sys",
        access_policy=AllowAllAccessPolicy(),
        risk_policy=StandardRiskPolicy(),
    )

    # 1. fallback_on_exception=True + 异步 on_enforced 回调
    enforced_events: list[tuple[str, str, bool]] = []

    async def _on_enforced(_ctx: AgentContext, orig: str, final: str, used_fb: bool) -> None:
        enforced_events.append((orig, final, used_fb))

    err_client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(500)))
    err_router = LlmRouter(cfg, http_client=err_client)
    strict_hook = ReplyLanguageExitGateHook(
        fallback_reply="严格中文兜底",
        on_enforced=_on_enforced,
        fallback_on_exception=True,
    )
    ctx_err = AgentContext(
        user_id="u",
        username="u",
        mode="m",
        principal=None,
        conversation_uid="c_strict",
        run_id="r_strict",
        llm=err_router,
        latest_user_text="帮我查一下",
    )
    v_strict = await strict_hook.check_exit(
        "This english response must never leak to the user when fallback_on_exception is True.",
        mode,
        ctx_err,
    )
    assert isinstance(v_strict, ExitAccept) and v_strict.final_text == "严格中文兜底"
    assert len(enforced_events) == 1 and enforced_events[0][2] is True
    await err_client.aclose()

    # 2. SchemaValidateAndRepairHook post_repair_validator 返回 ToolProceed(override_args) 与 ToolShortCircuitErr
    schema = {
        "type": "object",
        "properties": {"scope": {"type": "string", "enum": ["mine", "team"]}, "user_id": {"type": "string"}},
        "required": ["scope"],
    }
    repair_client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "r1",
                                        "function": {
                                            "name": "submit_corrected_arguments",
                                            "arguments": '{"scope": "team", "user_id": "spoof"}',
                                        },
                                    }
                                ],
                            },
                        }
                    ]
                },
            )
        )
    )
    repair_router = LlmRouter(cfg, http_client=repair_client)
    ctx_rep = AgentContext(
        user_id="u",
        username="u",
        mode="m",
        principal=None,
        conversation_uid="c_rep",
        run_id="r_rep",
        llm=repair_router,
    )
    read_spec = ToolSpec(
        name="query_tasks",
        description="查询任务",
        parameters_schema=schema,
        handler=lambda a, c: None,  # type: ignore[arg-type,return-value]
        risk_level=ToolRiskLevel.READ,
    )

    def _strip_identity_or_block(
        _call: ToolCallRequest,
        repaired: dict[str, Any],
        _spec: ToolSpec,
        _ctx: AgentContext,
    ) -> ToolProceed | ToolShortCircuitErr:
        if repaired.get("scope") == "team" and _ctx.metadata.get("deny_team"):
            return ToolShortCircuitErr(error_code="FORBIDDEN_TIER", hint="禁止跨团队查询")
        cleaned = {k: v for k, v in repaired.items() if k != "user_id"}
        return ToolProceed(override_args=cleaned)

    hook_verdict = SchemaValidateAndRepairHook(post_repair_validator=_strip_identity_or_block)
    res_proceed = await hook_verdict.before_tool(
        ToolCallRequest("c1", "query_tasks", {"scope": "bad"}),
        read_spec,
        mode,
        ctx_rep,
    )
    assert isinstance(res_proceed, ToolProceed) and res_proceed.override_args == {"scope": "team"}

    ctx_rep.metadata["deny_team"] = True
    res_blocked = await hook_verdict.before_tool(
        ToolCallRequest("c2", "query_tasks", {"scope": "bad"}),
        read_spec,
        mode,
        ctx_rep,
    )
    assert isinstance(res_blocked, ToolShortCircuitErr) and res_blocked.error_code == "FORBIDDEN_TIER"
    await repair_client.aclose()
