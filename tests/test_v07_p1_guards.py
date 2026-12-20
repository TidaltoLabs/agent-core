"""agent-core Schema 校验与侧路修复单元测试（egress_guards 测试已移交 M32 agent-plugins.egress）。"""

from __future__ import annotations

from typing import Any

import httpx
from tidaltolabs.agent_llm import (
    LlmKitConfig,
    LlmRouter,
    ModelSpec,
    ProviderConfig,
    RouterOptions,
    SlotBinding,
)

from tidaltolabs.agent_core import (
    AgentContext,
    ModeSpec,
    ToolCallRequest,
    ToolProceed,
    ToolRiskLevel,
    ToolShortCircuitErr,
    ToolSpec,
)
from tidaltolabs.agent_core.policy import AllowAllAccessPolicy, StandardRiskPolicy
from tidaltolabs.agent_core.validation import SchemaRepairConfig, SchemaValidateAndRepairHook, validate_tool_arguments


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
    for use_js in (True, False):
        errs = validate_tool_arguments(schema, {"scope": "all", "extra": 1, "limit": True}, use_jsonschema=use_js)
        assert len(errs) >= 3
        assert validate_tool_arguments(schema, {"scope": "mine", "limit": 10}, use_jsonschema=use_js) == []

    mal_errs = validate_tool_arguments(schema, {"_raw": "{broken"})
    assert len(mal_errs) == 1 and "JSON" in mal_errs[0]

    repair_calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal repair_calls
        repair_calls += 1
        if repair_calls == 1:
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
    router = LlmRouter(cfg, options=RouterOptions(http_client=client))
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

    hook = SchemaValidateAndRepairHook(SchemaRepairConfig(max_attempts=3, tolerate_name_drift=True))
    read_spec = ToolSpec(
        name="query_tasks",
        description="query",
        parameters_schema=schema,
        handler=lambda a, c: None,  # type: ignore[arg-type,return-value]
        risk_level=ToolRiskLevel.READ,
    )
    write_spec = ToolSpec(
        name="create_task",
        description="create",
        parameters_schema=schema,
        handler=lambda a, c: None,  # type: ignore[arg-type,return-value]
        risk_level=ToolRiskLevel.APPROVAL_REQUIRED,
    )

    v_mal = await hook.before_tool(ToolCallRequest("c0", "query_tasks", {"_raw": "{bad"}), read_spec, mode, ctx)
    assert isinstance(v_mal, ToolShortCircuitErr) and v_mal.error_code == "MALFORMED_ARGUMENTS"

    v_ok = await hook.before_tool(ToolCallRequest("c1", "query_tasks", {"scope": "all"}), read_spec, mode, ctx)
    assert isinstance(v_ok, ToolProceed) and v_ok.override_args == {"scope": "team"}
    assert repair_calls == 2

    v_write = await hook.before_tool(ToolCallRequest("c2", "create_task", {"scope": "all"}), write_spec, mode, ctx)
    assert isinstance(v_write, ToolShortCircuitErr) and v_write.error_code == "INVALID_ARGUMENTS"
    assert repair_calls == 2
    await client.aclose()


async def test_schema_post_repair_validator_verdict() -> None:
    """验证 SchemaValidateAndRepairHook post_repair_validator 返回 ToolProceed / ToolShortCircuitErr。"""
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
    repair_router = LlmRouter(cfg, options=RouterOptions(http_client=repair_client))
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
        description="query",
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
            return ToolShortCircuitErr(error_code="FORBIDDEN_TIER", hint="cross-team denied")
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
