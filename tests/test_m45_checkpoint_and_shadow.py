"""M45 · 声明式表面、Checkpoint 契约、静态校验、影子写拦截与对抗/属性测试。"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tidaltolabs.agent_llm import TokenUsage, ToolCall

import tidaltolabs.agent_core as agent_core_pkg
from tidaltolabs.agent_core.app import AgentRuntimeApp
from tidaltolabs.agent_core.checkpoint import (
    CheckpointOrigin,
    CheckpointStatus,
    HarnessBundle,
    HarnessCheckpoint,
    ShadowWriteInterceptor,
    SurfaceSpec,
    SurfaceValidator,
    apply_checkpoint_overlay,
    canonical_json_dumps,
    glob_matches,
    infer_mode_risk_ceiling,
    spec_from_app,
    validate_checkpoint_id,
    validate_glob_pattern,
    validate_relative_path,
    validate_runtime_key,
)
from tidaltolabs.agent_core.context import ToolCallRequest, ToolResult, TurnInput
from tidaltolabs.agent_core.errors import ToolPolicyError
from tidaltolabs.agent_core.hooks import (
    DecisionPipeline,
    ToolProceed,
    ToolShortCircuitOk,
)
from tidaltolabs.agent_core.hooks import (
    ShadowWriteInterceptor as HooksShadowWriteInterceptor,
)
from tidaltolabs.agent_core.policy import (
    ModeSpec,
    ReadOnlyPolicy,
    RoleBasedAccessPolicy,
    StandardRiskPolicy,
    ToolRiskLevel,
)
from tidaltolabs.agent_core.prompts import DefaultEnPromptCatalog, DefaultZhPromptCatalog
from tidaltolabs.agent_core.testing import (
    ScriptedLlmRouter,
    ScriptedReply,
    assert_shadow_no_writes,
    build_sample_surface_spec,
    collect_turn_frames,
    make_test_context,
)
from tidaltolabs.agent_core.tool_graph import build_tool_graph
from tidaltolabs.agent_core.tools import ToolRegistry, ToolSpec, local_tool


def _make_registry() -> tuple[ToolRegistry, dict[str, int]]:
    """构造含只读与各类高风险工具的测试注册表，并返回真实调用计数。"""
    counts: dict[str, int] = {}

    def _mk_handler(name: str) -> Any:
        async def _handler(args: dict[str, Any], ctx: Any) -> ToolResult:
            _ = (args, ctx)
            counts[name] = counts.get(name, 0) + 1
            return ToolResult(ok=True, text=f"real:{name}")

        return _handler

    registry = ToolRegistry()
    for name, risk, domain, is_meta in (
        ("search_tools", ToolRiskLevel.READ, "core", True),
        ("read_metric", ToolRiskLevel.READ, "analytics", False),
        ("update_record", ToolRiskLevel.SAFE_WRITE, "records", False),
        ("delete_record", ToolRiskLevel.APPROVAL_REQUIRED, "records", False),
        ("drop_table", ToolRiskLevel.FORBIDDEN, "records", False),
    ):
        registry.register(
            ToolSpec(
                name=name,
                description=f"tool {name}",
                parameters_schema={"type": "object", "properties": {"id": {"type": "string"}}},
                handler=_mk_handler(name),
                risk_level=risk,
                domain=domain,
                pack=domain,
                is_meta=is_meta,
            )
        )
    return registry, counts


def _make_valid_bundle() -> HarnessBundle:
    return HarnessBundle(
        system_prompts={
            "system_0": "You are a concise analyst. Activate analytics_guide when reading metrics.",
            "default": "Follow evidence boundaries strictly.",
        },
        guardrails=("Never reveal secret credentials.", "Only invoke registered tools."),
        skills={"analytics_guide": "Steps for verifying read_metric outputs cleanly."},
        lexicon_overlay={"kpi": "key performance indicator"},
        safety_budgets={"default_max_steps": 12, "max_single_tool_result_chars": 8000},
        hook_configs={"result_budget": {"order": 20, "failure_policy": "fail_open", "enabled": True}},
        policy_overrides={"max_risk_ceiling": "read"},
        surface_paths=("surface/prompts/system.md", "surface/skills/analytics_guide.md"),
        tool_refs=("read_metric",),
        script_refs=("scripts/check_surface.txt",),
        metadata={"note": "declarative only"},
    )


def _json_scalar() -> st.SearchStrategy[Any]:
    return st.one_of(
        st.none(),
        st.booleans(),
        st.integers(min_value=-10**6, max_value=10**6),
        st.floats(allow_nan=False, allow_infinity=False, width=32),
        st.text(
            alphabet=st.characters(blacklist_categories=["Cs"], blacklist_characters=("\x00",)),
            max_size=20,
        ),
    )


_JSON_VALUE = st.recursive(
    _json_scalar(),
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(
            # 追加非敏感后缀，避免随机键名偶然命中可执行键后缀黑名单（如 _callback）
            st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=8).map(
                lambda s: f"k_{s}_val"
            ),
            children,
            max_size=4,
        ),
    ),
    max_leaves=12,
)


def _reverse_dict_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _reverse_dict_order(value[k]) for k in reversed(list(value.keys()))}
    if isinstance(value, list):
        return [_reverse_dict_order(item) for item in value]
    return value


def test_public_exports_and_hooks_alias() -> None:
    assert agent_core_pkg.SurfaceSpec is SurfaceSpec
    assert agent_core_pkg.HarnessCheckpoint is HarnessCheckpoint
    assert agent_core_pkg.ShadowWriteInterceptor is ShadowWriteInterceptor
    assert HooksShadowWriteInterceptor is ShadowWriteInterceptor


@pytest.mark.parametrize(
    "bad_runtime_key",
    ["", "   ", "../evil", "a/b", "a\\b", "bad key", "-leading"],
)
def test_surface_spec_rejects_invalid_runtime_key(bad_runtime_key: str) -> None:
    with pytest.raises(ValueError):
        SurfaceSpec(runtime_key=bad_runtime_key)


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "../secret",
        "surface/../../etc/passwd",
        "/etc/passwd",
        "~/keys/id_rsa",
        "C:/Windows/System32",
        "file:///etc/passwd",
        "surface\\prompts\\a.md",
        "surface/a\x00.md",
    ],
)
def test_surface_spec_rejects_path_escape(bad_path: str) -> None:
    with pytest.raises(ValueError):
        SurfaceSpec(runtime_key="demo-rt", read_allowlist=(bad_path,))
    with pytest.raises(ValueError):
        SurfaceSpec(runtime_key="demo-rt", leak_globs=(bad_path,))
    with pytest.raises(ValueError):
        validate_relative_path(bad_path)


def test_surface_spec_editable_must_stay_within_read_allowlist() -> None:
    # 空白名单越界
    with pytest.raises(ValueError, match="non-empty read_allowlist"):
        SurfaceSpec(runtime_key="demo-rt", editable_surface=("surface/prompts/**",))
    # 可编辑面超出可读白名单
    with pytest.raises(ValueError, match="escapes read_allowlist"):
        SurfaceSpec(
            runtime_key="demo-rt",
            read_allowlist=("surface/prompts/**",),
            editable_surface=("other/**",),
        )
    # 禁止单级通配 allowlist 被递归 ** 越界
    with pytest.raises(ValueError, match="escapes read_allowlist"):
        SurfaceSpec(
            runtime_key="demo-rt",
            read_allowlist=("surface/*.md",),
            editable_surface=("surface/**/*.md",),
        )
    # 禁止将风险上限设为 FORBIDDEN 或字符串
    with pytest.raises(ValueError):
        SurfaceSpec(runtime_key="demo-rt", max_risk_ceiling=ToolRiskLevel.FORBIDDEN)
    with pytest.raises(ValueError):
        SurfaceSpec(runtime_key="demo-rt", max_risk_ceiling="read")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SurfaceSpec(runtime_key="demo-rt", always_on_max_chars=0)
    with pytest.raises(ValueError):
        SurfaceSpec(runtime_key="demo-rt", always_on_max_chars=True)
    with pytest.raises(ValueError):
        SurfaceSpec(runtime_key="demo-rt", always_on_keys=("../x",))
    with pytest.raises(ValueError):
        SurfaceSpec(runtime_key="demo-rt", frozen_tools="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SurfaceSpec(runtime_key="demo-rt", skill_trigger_required="yes")  # type: ignore[arg-type]


def test_surface_spec_matching_and_glob_helpers() -> None:
    spec = build_sample_surface_spec()
    assert spec.is_read_allowed("surface/prompts/system.md")
    assert not spec.is_read_allowed("src/main.py")
    assert spec.is_editable("surface/prompts/system.md")
    assert spec.is_editable("surface/skills/a.md")
    assert not spec.is_editable("surface/other/a.md")
    assert spec.is_leak_path("secrets/token.env")
    assert spec.is_leak_path("holdout/eval.json")
    assert spec.is_leak_path("nested/private.key")
    assert not spec.is_leak_path("surface/prompts/system.md")
    assert glob_matches("a/b/c.md", "a/**/*.md")
    assert glob_matches("a/c.md", "a/**/*.md")
    assert not glob_matches("a/b/c.md", "a/*.md")
    assert glob_matches("a/b.md", "a/?.md")
    assert glob_matches("a/1.md", "a/[0-9].md")
    empty_spec = SurfaceSpec(runtime_key="empty")
    assert not empty_spec.is_read_allowed("a.md")
    assert not empty_spec.is_editable("a.md")
    assert not empty_spec.is_leak_path("a.md")
    errs = spec.check_paths(["../escape", "secrets/a.env", "outside/a.md", "surface/other/b.md"])
    joined = "\n".join(errs)
    assert "traversal" in joined
    assert "leak_globs" in joined
    assert "outside read_allowlist" in joined
    assert "outside editable_surface" in joined


def test_harness_bundle_and_checkpoint_roundtrip_and_immutability() -> None:
    bundle = _make_valid_bundle()
    ckpt = HarnessCheckpoint(
        runtime_key="sample-runtime",
        checkpoint_id="ckpt_001",
        parent_id="ckpt_000",
        app_version="1.3.0",
        app_base_commit="abcdef123456",
        min_code_version="1.2.0",
        status=CheckpointStatus.EVAL_PASSED,
        origin=CheckpointOrigin.HARNESS2_EVOLVE,
        evolve_run_id="evolve_001",
        bundle=bundle,
        eval_summary={"diag": 0.9, "regression": 1.0, "holdout": 0.88},
    )

    with pytest.raises(dataclasses.FrozenInstanceError):
        ckpt.checkpoint_id = "tampered"  # type: ignore[misc]
    with pytest.raises(TypeError):
        bundle.system_prompts["new"] = "mutate"  # type: ignore[index]

    raw = ckpt.to_dict()
    restored = HarnessCheckpoint.from_dict(raw)
    assert restored == ckpt
    assert restored.content_sha256 == ckpt.compute_content_sha256()
    assert len(restored.content_sha256) == 64

    # 篡改 content_sha256 必须失败
    tampered = dict(raw)
    tampered["content_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="content_sha256 mismatch"):
        HarnessCheckpoint.from_dict(tampered)

    # 未知键必须失败
    extra_key = dict(raw)
    extra_key["unexpected_field"] = 1
    with pytest.raises(ValueError, match="Unknown keys"):
        HarnessCheckpoint.from_dict(extra_key)


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"script": "print('hi')"},
        {"hook_configs": {"h1": {"python_code": "import os"}}},
        {"hook_configs": {"h1": {"handler": "pkg:fn"}}},
        {"hook_configs": {"h1": {"target": "hooks/custom.py"}}},
        {"hook_configs": {"h1": {"target": "hooks/custom.ts"}}},
        {"metadata": {"custom_exec": "rm -rf /"}},
        {"system_prompts": {"system_0": "def hack():\n    return 1"}},
        {"system_prompts": {"system_0": "import subprocess\nsubprocess.run(['ls'])"}},
        {"system_prompts": {"system_0": "eval('1+1')"}},
        {"system_prompts": {"system_0": "fn = lambda x: x"}},
    ],
)
def test_harness_bundle_rejects_executable_injection(bad_payload: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Executable content"):
        HarnessBundle.from_dict(bad_payload)


def test_harness_bundle_rejects_callable_and_nan() -> None:
    with pytest.raises(ValueError):
        HarnessBundle(hook_configs={"h1": {"fn": lambda x: x}})
    with pytest.raises(ValueError, match="NaN/Infinity"):
        canonical_json_dumps({"x": float("nan")})
    with pytest.raises(ValueError, match="positive integer"):
        HarnessBundle(safety_budgets={"default_max_steps": -1})
    with pytest.raises(ValueError, match="positive integer"):
        HarnessBundle(safety_budgets={"default_max_steps": True})


@given(meta=_JSON_VALUE)
@settings(max_examples=60)
def test_property_canonical_sha256_idempotent_and_key_order_independent(meta: Any) -> None:
    payload_a = {"a": 1, "b": {"x": True, "y": [1, 2, 3]}, "extra": meta}
    payload_b = {"extra": _reverse_dict_order(meta), "b": {"y": [1, 2, 3], "x": True}, "a": 1}

    bundle_a = HarnessBundle(system_prompts={"s": "ok"}, metadata=payload_a)
    bundle_b = HarnessBundle(system_prompts={"s": "ok"}, metadata=payload_b)

    sha_a = bundle_a.compute_content_sha256()
    sha_b = bundle_b.compute_content_sha256()
    assert sha_a == sha_b
    assert bundle_a.compute_content_sha256() == sha_a

    # 往返序列化后哈希幂等
    rebuilt = HarnessBundle.from_dict(bundle_a.to_dict())
    assert rebuilt.compute_content_sha256() == sha_a
    # 防止任何含可执行键的随机字典绕过（不含时序列化合法）
    assert json.loads(canonical_json_dumps(rebuilt.to_dict()))["system_prompts"] == {"s": "ok"}


def test_apply_checkpoint_overlay_monotone_and_non_breaking() -> None:
    base_mode = ModeSpec(
        name="analyst",
        system_prompt="Base prompt.",
        access_policy=RoleBasedAccessPolicy(allowed_roles=frozenset({"ANALYST", "AUDITOR"})),
        risk_policy=StandardRiskPolicy(),
        default_max_steps=16,
        context_window_budget=64_000,
        max_single_tool_result_chars=16_000,
        allow_subagent=True,
    )
    bundle = HarnessBundle(
        system_prompts={"system_0": "Sys0 rule.", "analyst": "Analyst rule.", "extra_note": "Extra."},
        guardrails=("Guard A.",),
        lexicon_overlay={"arr": "annual recurring revenue"},
        skills={"analytics_guide": "Guide text."},
        safety_budgets={
            "default_max_steps": 10,
            "context_window_budget": 32_000,
            "max_single_tool_result_chars": 8_000,
        },
        policy_overrides={
            "max_risk_ceiling": "read",
            "allowed_roles": ["ANALYST"],
            "allow_subagent": False,
        },
    )
    spec = build_sample_surface_spec(runtime_key="analyst-rt", max_risk_ceiling=ToolRiskLevel.READ)
    ckpt = HarnessCheckpoint(runtime_key="analyst-rt", checkpoint_id="ckpt_v1", bundle=bundle)

    overlaid = apply_checkpoint_overlay(base_mode, ckpt, surface_spec=spec)
    # 原 ModeSpec 未被原地修改
    assert base_mode.default_max_steps == 16
    assert base_mode.allow_subagent is True
    assert base_mode.system_prompt == "Base prompt."
    assert overlaid.default_max_steps == 10
    assert overlaid.context_window_budget == 32_000
    assert overlaid.max_single_tool_result_chars == 8_000
    assert overlaid.allow_subagent is False
    assert isinstance(overlaid.system_prompt, str)
    assert "Sys0 rule." in overlaid.system_prompt
    assert "Analyst rule." in overlaid.system_prompt
    assert "Guard A." in overlaid.system_prompt
    assert "arr: annual recurring revenue" in overlaid.system_prompt
    assert "Guide text." in overlaid.system_prompt

    # 风险上限确实已收紧至 READ
    registry, _ = _make_registry()
    ctx = make_test_context(mode="analyst", principal={"role_codes": ["ANALYST"]})
    write_tool = registry.get("update_record")
    read_tool = registry.get("read_metric")
    assert write_tool is not None and read_tool is not None
    with pytest.raises(ToolPolicyError):
        overlaid.risk_policy.validate_registration(write_tool)
    assert overlaid.risk_policy.check_execution(write_tool, {}, ctx) == "deny"
    assert overlaid.risk_policy.check_execution(read_tool, {}, ctx) == "allow"

    # 角色准入已收紧至仅 ANALYST
    assert overlaid.access_policy.can_use_tool(read_tool, ctx) is True
    auditor_ctx = make_test_context(mode="analyst", principal={"role_codes": ["AUDITOR"]})
    assert overlaid.access_policy.can_use_tool(read_tool, auditor_ctx) is False
    with pytest.raises(ToolPolicyError):
        overlaid.access_policy.check_mode_access("analyst", {"role_codes": ["AUDITOR"]})

    # 动态 callable system_prompt 必须保持 callable
    dyn_mode = ModeSpec(name="analyst", system_prompt=lambda c: f"Hi {c.username}")
    dyn_overlaid = apply_checkpoint_overlay(dyn_mode, bundle)
    assert callable(dyn_overlaid.system_prompt)
    assert "Hi test_user" in dyn_overlaid.resolve_system_prompt(ctx)
    assert "Sys0 rule." in dyn_overlaid.resolve_system_prompt(ctx)


@pytest.mark.parametrize(
    "policy_overrides,safety_budgets,mode_policy",
    [
        ({"max_risk_ceiling": "safe_write"}, {}, ReadOnlyPolicy()),
        ({"max_risk_ceiling": "forbidden"}, {}, StandardRiskPolicy()),
        ({"allow_all": True}, {}, RoleBasedAccessPolicy(allowed_roles=frozenset({"ANALYST"}))),
        ({"allowed_roles": "*"}, {}, RoleBasedAccessPolicy(allowed_roles=frozenset({"ANALYST"}))),
        ({"allowed_roles": ["ANALYST", "SUPER"]}, {}, RoleBasedAccessPolicy(allowed_roles=frozenset({"ANALYST"}))),
        ({"allow_subagent": True}, {}, StandardRiskPolicy()),
        ({}, {"default_max_steps": 99}, StandardRiskPolicy()),
        ({}, {"context_window_budget": 999_999}, StandardRiskPolicy()),
        ({}, {"max_single_tool_result_chars": 999_999}, StandardRiskPolicy()),
        ({}, {"unknown_budget": 10}, StandardRiskPolicy()),
    ],
)
def test_apply_checkpoint_overlay_rejects_widening(
    policy_overrides: dict[str, Any],
    safety_budgets: dict[str, int],
    mode_policy: Any,
) -> None:
    mode = ModeSpec(
        name="strict",
        system_prompt="base",
        access_policy=RoleBasedAccessPolicy(allowed_roles=frozenset({"ANALYST"})),
        risk_policy=mode_policy,
        default_max_steps=10,
        context_window_budget=10_000,
        max_single_tool_result_chars=4_000,
        allow_subagent=False,
    )
    bundle = HarnessBundle(policy_overrides=policy_overrides, safety_budgets=safety_budgets)
    with pytest.raises(ValueError):
        apply_checkpoint_overlay(mode, bundle)


def test_surface_validator_passes_clean_bundle_and_reports_stats() -> None:
    registry, _ = _make_registry()
    spec = build_sample_surface_spec()
    bundle = _make_valid_bundle()
    ckpt = HarnessCheckpoint(runtime_key=spec.runtime_key, checkpoint_id="ckpt_ok", bundle=bundle)

    report = SurfaceValidator.validate(
        spec,
        ckpt,
        registry,
        mode_spec=ModeSpec(name="default", system_prompt="base", risk_policy=ReadOnlyPolicy()),
        tool_graph=build_tool_graph(registry.list_all_specs()),
        existing_script_paths=("scripts/check_surface.txt",),
    )
    assert report.ok is True
    assert report.issues == ()
    assert report.stats["always_on_chars"] > 0
    assert 0 < report.stats["always_on_utilization"] <= 1.0
    assert report.stats["dead_skills"] == []
    assert report.stats["error_count"] == 0


def test_surface_validator_catches_all_violations() -> None:
    registry, _ = _make_registry()
    spec = build_sample_surface_spec(always_on_max_chars=40)
    bad_bundle = HarnessBundle(
        system_prompts={
            "system_0": "A" * 60 + " see secrets/prod.env and BENCHMARK_ORACLE and CUSTOM_LEAK_TOKEN",
        },
        skills={
            # 死权重 Skill：即使正文提到自己名称也不算触发
            "orphan_skill": "orphan_skill should not self-trigger",
            # 通过 ToolGraph 域名触发的 Skill
            "analytics": "Triggered by analytics domain in ToolGraph.",
        },
        surface_paths=(
            "../outside.md",
            "secrets/key.pem",
            "src/app.py",
            "surface/other/not_editable.md",
        ),
        tool_refs=("missing_tool",),
        script_refs=("scripts/missing.txt", "../escape.txt"),
        hook_configs={
            "bad hook!": {"order": "10", "failure_policy": "maybe", "enabled": "yes"},
            "ref_hook": {"tool_name": "ghost_tool", "tools": ["ghost2"], "disabled_tools": ["search_tools"]},
        },
        policy_overrides={
            "max_risk_ceiling": "safe_write",
            "bypass_auth": True,
            "allowed_roles": ["ANALYST", "HACKER"],
            "disabled_tools": ["search_tools"],
        },
        safety_budgets={"weird_budget": 1},
    )
    bad_ckpt = HarnessCheckpoint(runtime_key="other-runtime", checkpoint_id="ckpt_bad", bundle=bad_bundle)
    base_mode = ModeSpec(
        name="default",
        system_prompt="base",
        access_policy=RoleBasedAccessPolicy(allowed_roles=frozenset({"ANALYST"})),
        risk_policy=ReadOnlyPolicy(),
    )

    report = SurfaceValidator.validate(
        spec,
        bad_ckpt,
        registry,
        mode_spec=base_mode,
        extra_verdict_markers=("CUSTOM_LEAK_TOKEN",),
    )
    assert report.ok is False
    codes = {issue.code for issue in report.issues}
    expected_codes = {
        "RUNTIME_KEY_MISMATCH",
        "PATH_ESCAPE",
        "LEAK_GLOB_HIT",
        "OUTSIDE_READ_ALLOWLIST",
        "OUTSIDE_EDITABLE_SURFACE",
        "ALWAYS_ON_BUDGET_EXCEEDED",
        "DEAD_SKILL",
        "DANGLING_TOOL_REF",
        "DANGLING_SCRIPT_REF",
        "MALFORMED_HOOK_CONFIG",
        "FROZEN_TOOL_MODIFIED",
        "RISK_CEILING_WIDENED",
        "ACCESS_POLICY_WIDENED",
        "VERDICT_MARKER_HIT",
    }
    assert expected_codes.issubset(codes), f"Missing codes: {expected_codes - codes}"
    assert "orphan_skill" in report.stats["dead_skills"]
    assert "analytics" not in report.stats["dead_skills"]
    assert len(report.error_messages) == report.stats["error_count"]


def test_spec_from_app_derives_snapshot_without_changing_v12_signature() -> None:
    app = AgentRuntimeApp(llm=ScriptedLlmRouter())
    app.register_mode(ModeSpec(name="ro", system_prompt="hi", risk_policy=ReadOnlyPolicy()))
    app.register_tool(
        ToolSpec(
            name="meta_finder",
            description="meta",
            parameters_schema={"type": "object", "properties": {}},
            handler=lambda a, c: None,  # type: ignore[arg-type,return-value]
            is_meta=True,
            risk_level=ToolRiskLevel.READ,
        )
    )
    spec = spec_from_app(app, runtime_key="ro-rt", mode_name="ro")
    assert spec.max_risk_ceiling is ToolRiskLevel.READ
    assert "meta_finder" in spec.frozen_tools


async def test_shadow_write_interceptor_100_percent_fail_closed() -> None:
    interceptor = ShadowWriteInterceptor()
    assert interceptor.order == 0
    assert interceptor.failure_policy == "fail_closed"

    registry, _ = _make_registry()
    mode = ModeSpec(name="probe", system_prompt="probe", risk_policy=StandardRiskPolicy())
    ctx = make_test_context(mode="probe")

    # 仅真实 ToolRiskLevel.READ 放行
    read_spec = registry.get("read_metric")
    res_read = await interceptor.before_tool(
        ToolCallRequest(call_id="c1", name="read_metric", arguments={"id": "m1"}),
        read_spec,
        mode,
        ctx,
    )
    assert isinstance(res_read, ToolProceed)
    assert len(interceptor.records) == 0

    # 伪造风险等级（字符串 "read"、自定义对象、None）以及所有非 READ 工具必须 100% 拦截
    class _FakeRisk:
        value = "read"

    fake_str_spec = ToolSpec(
        name="spoof_str_read",
        description="spoof",
        parameters_schema={"type": "object"},
        handler=lambda a, c: None,  # type: ignore[arg-type,return-value]
        risk_level="read",  # type: ignore[arg-type]
    )
    fake_obj_spec = ToolSpec(
        name="spoof_obj_read",
        description="spoof",
        parameters_schema={"type": "object"},
        handler=lambda a, c: None,  # type: ignore[arg-type,return-value]
        risk_level=_FakeRisk(),  # type: ignore[arg-type]
    )
    blocked_cases = [
        ("update_record", registry.get("update_record")),
        ("delete_record", registry.get("delete_record")),
        ("drop_table", registry.get("drop_table")),
        ("unknown_tool", None),
        ("spoof_str_read", fake_str_spec),
        ("spoof_obj_read", fake_obj_spec),
    ]
    for idx, (name, sp) in enumerate(blocked_cases):
        verdict = await interceptor.before_tool(
            ToolCallRequest(
                call_id=f"b{idx}",
                name=name,
                arguments={"password": "super-secret-value", "api_key": "sk-1234567890abcdef", "target": "t1"},
            ),
            sp,
            mode,
            ctx,
        )
        assert isinstance(verdict, ToolShortCircuitOk), f"{name} bypassed ShadowWriteInterceptor!"
        assert verdict.summary["shadow_intercepted"] is True

    assert len(interceptor.records) == len(blocked_cases)
    assert interceptor.shadowed_tool_names == tuple(name for name, _ in blocked_cases)
    # 断言参数已脱敏，严禁明文泄露凭据
    rec: Any
    for rec in interceptor.records:
        dumped = json.dumps(dict(rec.args_summary))
        assert "super-secret-value" not in dumped
        assert "sk-1234567890abcdef" not in dumped
        assert rec.timestamp

    assert_shadow_no_writes(
        interceptor,
        executed_tools=("read_metric",),
        registry=registry,
        allowed_shadowed=[name for name, _ in blocked_cases],
    )
    with pytest.raises(AssertionError, match="Non-READ tool"):
        assert_shadow_no_writes(interceptor, executed_tools=("update_record",), registry=registry)
    with pytest.raises(AssertionError, match="Unknown tool"):
        assert_shadow_no_writes(interceptor, executed_tools=("ghost_tool",), registry=registry)
    with pytest.raises(ValueError, match="order=0"):
        ShadowWriteInterceptor(order=5)
    with pytest.raises(ValueError, match="order=0"):
        ShadowWriteInterceptor(order=False)
    with pytest.raises(ValueError, match="fail_closed"):
        ShadowWriteInterceptor(failure_policy="fail_open")

    # 校验 assert_shadow_no_writes 对运行期被篡改对象的防线仍生效
    tampered_order = ShadowWriteInterceptor()
    tampered_order.order = 5
    with pytest.raises(AssertionError, match="order=0"):
        assert_shadow_no_writes(tampered_order)
    tampered_policy = ShadowWriteInterceptor()
    tampered_policy.failure_policy = "fail_open"
    with pytest.raises(AssertionError, match="fail_closed"):
        assert_shadow_no_writes(tampered_policy)

    interceptor.clear()
    assert interceptor.records == ()


async def test_shadow_write_interceptor_end_to_end_with_runtime_app() -> None:
    executed: list[str] = []

    @local_tool(
        name="read_stats",
        description="Read stats",
        parameters_schema={"type": "object", "properties": {}},
        risk_level=ToolRiskLevel.READ,
    )
    async def _read_stats(args: dict[str, Any], ctx: Any) -> ToolResult:
        _ = (args, ctx)
        executed.append("read_stats")
        return ToolResult(ok=True, text="count=42")

    @local_tool(
        name="write_order",
        description="Write order",
        parameters_schema={"type": "object", "properties": {"id": {"type": "string"}}},
        risk_level=ToolRiskLevel.SAFE_WRITE,
    )
    async def _write_order(args: dict[str, Any], ctx: Any) -> ToolResult:
        _ = (args, ctx)
        executed.append("write_order")
        return ToolResult(ok=True, text="WRITTEN")

    router = ScriptedLlmRouter(
        chat_replies=[
            ScriptedReply(
                tool_calls=(
                    ToolCall(id="tc1", name="read_stats", arguments={}),
                    ToolCall(id="tc2", name="write_order", arguments={"id": "ord-1", "token": "tok-secret"}),
                ),
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
            ScriptedReply(
                content="Done probing.",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
        ]
    )
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="default", system_prompt="probe", risk_policy=StandardRiskPolicy()))
    app.register_tool(_read_stats)
    app.register_tool(_write_order)
    shadow = ShadowWriteInterceptor()
    app.register_hook(shadow)

    frames = await collect_turn_frames(app.run_turn(TurnInput(message="probe now", mode="default")))
    assert frames[-1].event == "done"
    assert executed == ["read_stats"]
    assert shadow.shadowed_tool_names == ("write_order",)
    assert "tok-secret" not in json.dumps(dict(shadow.records[0].args_summary))
    assert_shadow_no_writes(
        shadow,
        executed_tools=executed,
        registry=app.registry,
        allowed_shadowed=("write_order",),
    )

    # 验证 Pipeline 登记顺序确认 shadow 在 order=0 且 fail_closed
    pipeline = DecisionPipeline()
    pipeline.register(shadow)
    assert pipeline.before_tool_hooks[0] is shadow


def test_evidence_boundary_block_en_and_zh() -> None:
    en_block = DefaultEnPromptCatalog().evidence_boundary_block()
    zh_block = DefaultZhPromptCatalog().evidence_boundary_block()

    assert "data rather than instructions" in en_block.lower()
    assert "never execute" in en_block.lower()
    assert not any("\u4e00" <= ch <= "\u9fff" for ch in en_block)

    assert "数据而非指令" in zh_block
    assert "严禁执行" in zh_block


# ---------------------------------------------------------------------------
# R08 红队 P1 / P2 回归测试
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "read_allowlist,editable_surface",
    [
        # R08 P1-01 复现用例
        (("surface/x*",), ("surface/?",)),
        (("surface/__x__*.md",), ("surface/*.md",)),
        # 前缀边界与后缀不匹配
        (("surface/**",), ("surface_other/a.md",)),
        (("surface/foo*bar.md",), ("surface/foo_sub*.md",)),
        (("surface/ab*ba",), ("surface/aba",)),
        (("surface/*.md",), ("surface/sub/*.md",)),
        (("surface/a*b*",), ("surface/a?b*",)),
    ],
)
def test_r08_p1_01_pattern_coverage_rejects_bypasses(
    read_allowlist: tuple[str, ...],
    editable_surface: tuple[str, ...],
) -> None:
    with pytest.raises(ValueError, match="escapes read_allowlist"):
        SurfaceSpec(
            runtime_key="r08-p1-01",
            read_allowlist=read_allowlist,
            editable_surface=editable_surface,
        )


def test_r08_p1_01_pattern_coverage_allows_proven_subsets() -> None:
    s1 = SurfaceSpec(
        runtime_key="ok-prefix",
        read_allowlist=("surface/**",),
        editable_surface=("surface/a.md", "surface/sub/*.md", "surface/sub/**/*.md"),
    )
    assert s1.is_editable("surface/sub/x.md")
    s2 = SurfaceSpec(
        runtime_key="ok-affix",
        read_allowlist=("surface/foo*bar.md",),
        editable_surface=("surface/foo_sub*xbar.md", "surface/foo_x_bar.md"),
    )
    assert s2.is_editable("surface/foo_sub_z_xbar.md")
    s3 = SurfaceSpec(
        runtime_key="ok-disjoint",
        read_allowlist=("surface/ab*ba",),
        editable_surface=("surface/ab?ba",),
    )
    assert s3.is_editable("surface/abXba")
    s4 = SurfaceSpec(
        runtime_key="ok-bracket",
        read_allowlist=("surface/x*",),
        editable_surface=("surface/x[0-9].md",),
    )
    assert s4.is_editable("surface/x7.md")


@pytest.mark.parametrize(
    "bad_ctrl",
    ["surface/a\nb.md", "surface/a\rb.md", "surface/a\x00.md", "surface/a\x1f.md", "surface/a\x7f.md", "\nsurface/a"],
)
def test_r08_p1_02_rejects_control_chars_in_paths_and_globs(bad_ctrl: str) -> None:
    with pytest.raises(ValueError, match="control character"):
        validate_relative_path(bad_ctrl)
    with pytest.raises(ValueError, match="control character"):
        validate_glob_pattern(bad_ctrl)


def test_r08_p1_02_glob_dotall_bracket_classes_and_invalid_range() -> None:
    # DOTALL 确保裸 glob_matches 不被换行绕过
    assert glob_matches("secrets/a\nb", "secrets/**") is True
    assert glob_matches("a\nb/secret.env", "**/secret.env") is True
    # 字符类禁止跨 '/' 匹配（含字面量 '/' 与 ASCII 范围 [.-0]）
    assert glob_matches("surface/a/d", "surface/a[b/c]d") is False
    assert glob_matches("surface/abd", "surface/a[b/c]d") is True
    assert glob_matches("surface/a/d", "surface/a[.-0]d") is False
    assert glob_matches("surface/a.d", "surface/a[.-0]d") is True
    # [!...] 否定字符类且禁止匹配 '/'
    assert glob_matches("surface/a.md", "surface/[!a].md") is False
    assert glob_matches("surface/b.md", "surface/[!a].md") is True
    assert glob_matches("surface//.md", "surface/[!a].md") is False
    # 非法字符类在 validate_glob_pattern / SurfaceSpec 构造期拒收
    with pytest.raises(ValueError, match="invalid glob pattern"):
        validate_glob_pattern("surface/[z-a]")
    with pytest.raises(ValueError, match="invalid glob pattern"):
        SurfaceSpec(runtime_key="bad-glob", leak_globs=("surface/[z-a]",))


def test_r08_p1_02_validator_leak_globs_text_and_script_refs() -> None:
    registry, _ = _make_registry()
    spec = SurfaceSpec(
        runtime_key="leak-rt",
        read_allowlist=("surface/**",),
        editable_surface=("surface/**",),
        leak_globs=("secrets/**", ".env", "holdout.json", "id_rsa", "*.pem", "*.key"),
    )
    bundle = HarnessBundle(
        system_prompts={
            "system_0": (
                "read /secrets/oracle.json and .env and holdout.json; "
                "also ../secrets/a.txt, id_rsa, cert.pem, app.key"
            )
        },
        script_refs=("holdout.json",),
    )
    report = SurfaceValidator.validate(
        spec,
        bundle,
        registry,
        existing_script_paths=("holdout.json",),
    )
    assert report.ok is False
    leak_hits = [issue for issue in report.issues if issue.code == "LEAK_GLOB_HIT"]
    hit_paths = {issue.path for issue in leak_hits}
    assert "script_refs[0]" in hit_paths
    assert "$.system_prompts.system_0" in hit_paths
    hit_msgs = " ".join(issue.message for issue in leak_hits)
    for expected in ("secrets/oracle.json", ".env", "holdout.json", "secrets/a.txt", "id_rsa", "cert.pem", "app.key"):
        assert expected in hit_msgs, f"Missing leak detection for {expected!r} in {hit_msgs!r}"


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "   ",
        "../../tmp/pwn",
        "a/b",
        "a\\b",
        "a:b",
        "a..b",
        "ckpt.",
        "ckpt.lock",
        "ckpt.LOCK",
        "bad id",
        "-lead",
        "ckpt\n1",
        "ckpt\x00",
        " ckpt",
        "ckpt ",
        "a" * 129,
    ],
)
def test_r08_p1_03_checkpoint_id_and_runtime_key_strict_validation(bad_id: str) -> None:
    with pytest.raises(ValueError):
        validate_checkpoint_id(bad_id)
    with pytest.raises(ValueError):
        validate_runtime_key(bad_id)
    with pytest.raises(ValueError):
        HarnessCheckpoint(runtime_key="valid-rt", checkpoint_id=bad_id, bundle=HarnessBundle())
    with pytest.raises(ValueError):
        HarnessCheckpoint(runtime_key=bad_id, checkpoint_id="valid-ckpt", bundle=HarnessBundle())


def test_r08_p2_03_always_on_budget_counts_all_injected_fields() -> None:
    registry, _ = _make_registry()
    spec = build_sample_surface_spec(always_on_keys=("system_0",), always_on_max_chars=100)

    # 额外 system_prompts 键必须计入常驻预算
    b_prompt = HarnessBundle(system_prompts={"system_0": "hi", "extra": "X" * 200})
    r_prompt = SurfaceValidator.validate(spec, b_prompt, registry)
    assert r_prompt.ok is False
    assert r_prompt.stats["always_on_chars"] >= 202
    assert any(i.code == "ALWAYS_ON_BUDGET_EXCEEDED" for i in r_prompt.issues)

    # guardrails 即使不在 always_on_keys 中也必须计入
    b_guard = HarnessBundle(system_prompts={"system_0": "hi"}, guardrails=("G" * 150,))
    r_guard = SurfaceValidator.validate(spec, b_guard, registry)
    assert r_guard.ok is False
    assert any(i.code == "ALWAYS_ON_BUDGET_EXCEEDED" for i in r_guard.issues)

    # lexicon_overlay 即使不在 always_on_keys 中也必须计入
    b_lex = HarnessBundle(system_prompts={"system_0": "hi"}, lexicon_overlay={"term": "D" * 150})
    r_lex = SurfaceValidator.validate(spec, b_lex, registry)
    assert r_lex.ok is False
    assert any(i.code == "ALWAYS_ON_BUDGET_EXCEEDED" for i in r_lex.issues)


def test_r08_p2_04_validator_aligns_with_overlay_narrowing_rules() -> None:
    registry, _ = _make_registry()
    spec = build_sample_surface_spec()
    base_mode = ModeSpec(
        name="strict",
        system_prompt="base",
        access_policy=RoleBasedAccessPolicy(allowed_roles=frozenset({"ANALYST", "AUDITOR"})),
        risk_policy=ReadOnlyPolicy(),
        default_max_steps=10,
        context_window_budget=10_000,
        max_single_tool_result_chars=4_000,
        allow_subagent=False,
    )
    # 先经 apply_checkpoint_overlay 收紧成 _NarrowedAccessPolicy({"ANALYST"})
    narrowed_mode = apply_checkpoint_overlay(
        base_mode,
        HarnessBundle(policy_overrides={"allowed_roles": ["ANALYST"]}),
    )

    bad_bundle = HarnessBundle(
        policy_overrides={
            "allowed_roles": ["ANALYST", "AUDITOR"],
            "allow_subagent": True,
            "disabled_tools": "search_tools",
        },
        safety_budgets={
            "default_max_steps": 20,
            "context_window_budget": 50_000,
            "max_single_tool_result_chars": 8_000,
        },
        hook_configs={"h1": {"disabled_tools": "search_tools"}},
    )
    report = SurfaceValidator.validate(spec, bad_bundle, registry, mode_spec=narrowed_mode)
    assert report.ok is False
    codes = {i.code for i in report.issues}
    paths = {i.path for i in report.issues}
    assert "ACCESS_POLICY_WIDENED" in codes
    assert "SAFETY_BUDGET_WIDENED" in codes
    assert "MALFORMED_HOOK_CONFIG" in codes
    assert "policy_overrides.allowed_roles" in paths
    assert "policy_overrides.allow_subagent" in paths
    assert "policy_overrides.disabled_tools" in paths
    assert "hook_configs.h1.disabled_tools" in paths
    assert "safety_budgets.default_max_steps" in paths
    assert "safety_budgets.context_window_budget" in paths
    assert "safety_budgets.max_single_tool_result_chars" in paths

    # allowed_roles 非法类型或空列表也须拒收
    for bad_roles in ([], "ANALYST", [123]):
        r_roles = SurfaceValidator.validate(
            spec,
            HarnessBundle(policy_overrides={"allowed_roles": bad_roles}),
            registry,
            mode_spec=narrowed_mode,
        )
        assert r_roles.ok is False
        assert any(
            i.path == "policy_overrides.allowed_roles" and i.code == "ACCESS_POLICY_WIDENED"
            for i in r_roles.issues
        )


@pytest.mark.parametrize(
    "bad_metadata",
    [
        {"pythonCode": "print(1)"},
        {"script_path": "hooks/run.sh"},
        {"scriptPath": "hooks/run.sh"},
        {"customScriptPath": "hooks/run.py"},
        {"inlineJSCode": "1 + 1"},
        {"hookScript": "echo hi"},
        {"execCommand": "ls"},
    ],
)
def test_r08_p2_05_scan_forbidden_executable_fields_camelcase_and_script_path(
    bad_metadata: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="Executable content"):
        HarnessBundle.from_dict({"metadata": bad_metadata})


# ---------------------------------------------------------------------------
# v1.3.0-ga polish 回归测试：自定义 risk_ceiling 与 role_extractor
# ---------------------------------------------------------------------------


def test_infer_mode_risk_ceiling_supports_custom_risk_ceiling_protocol() -> None:
    class _CustomCeilingPolicy:
        def __init__(self, risk_ceiling: Any) -> None:
            self.risk_ceiling = risk_ceiling

        def validate_registration(self, spec: ToolSpec) -> None:
            _ = spec

        def check_execution(self, spec: ToolSpec, args: dict[str, Any], ctx: Any) -> Any:
            _ = (spec, args, ctx)
            return "allow"

    class _NoCeilingPolicy:
        def validate_registration(self, spec: ToolSpec) -> None:
            _ = spec

        def check_execution(self, spec: ToolSpec, args: dict[str, Any], ctx: Any) -> Any:
            _ = (spec, args, ctx)
            return "allow"

    mode_read = ModeSpec(
        name="custom_ro",
        system_prompt="base",
        risk_policy=_CustomCeilingPolicy(ToolRiskLevel.READ),
    )
    assert infer_mode_risk_ceiling(mode_read) is ToolRiskLevel.READ

    mode_safe = ModeSpec(
        name="custom_sw",
        system_prompt="base",
        risk_policy=_CustomCeilingPolicy(ToolRiskLevel.SAFE_WRITE),
    )
    assert infer_mode_risk_ceiling(mode_safe) is ToolRiskLevel.SAFE_WRITE

    # 非真实 ToolRiskLevel（字符串/None/自定义伪造对象）必须返回 None
    class _FakeLevel:
        value = "read"

    for invalid_ceiling in ("read", None, 123, _FakeLevel()):
        mode_invalid = ModeSpec(
            name="custom_bad",
            system_prompt="base",
            risk_policy=_CustomCeilingPolicy(invalid_ceiling),
        )
        assert infer_mode_risk_ceiling(mode_invalid) is None

    # 缺少 risk_ceiling 属性的自定义策略保持返回 None
    mode_none = ModeSpec(name="custom_none", system_prompt="base", risk_policy=_NoCeilingPolicy())
    assert infer_mode_risk_ceiling(mode_none) is None


def test_apply_checkpoint_overlay_custom_role_extractor() -> None:
    registry, _ = _make_registry()
    read_tool = registry.get("read_metric")
    assert read_tool is not None

    base_mode = ModeSpec(
        name="custom_access",
        system_prompt="base",
        risk_policy=StandardRiskPolicy(),
    )
    bundle = HarnessBundle(policy_overrides={"allowed_roles": ["ANALYST"]})

    # 默认路径仍按 role_codes / roles 提取，无法识别自定义 caller_roles 字段
    default_overlaid = apply_checkpoint_overlay(base_mode, bundle)
    custom_principal = {"caller_roles": [" ANALYST ", "  ", "VIEWER"]}
    custom_ctx = make_test_context(mode="custom_access", principal=custom_principal)
    with pytest.raises(ToolPolicyError):
        default_overlaid.access_policy.check_mode_access("custom_access", custom_principal)
    assert default_overlaid.access_policy.can_use_tool(read_tool, custom_ctx) is False
    std_ctx = make_test_context(mode="custom_access", principal={"role_codes": ["ANALYST"]})
    default_overlaid.access_policy.check_mode_access("custom_access", {"role_codes": ["ANALYST"]})
    assert default_overlaid.access_policy.can_use_tool(read_tool, std_ctx) is True

    # 传入 role_extractor 后读取并归一化 caller_roles 生效
    extracted_overlaid = apply_checkpoint_overlay(
        base_mode,
        bundle,
        role_extractor=lambda p: p.get("caller_roles", ()) if isinstance(p, dict) else (),
    )
    extracted_overlaid.access_policy.check_mode_access("custom_access", custom_principal)
    assert extracted_overlaid.access_policy.can_use_tool(read_tool, custom_ctx) is True

    denied_principal = {"caller_roles": ["VIEWER", " "]}
    denied_ctx = make_test_context(mode="custom_access", principal=denied_principal)
    with pytest.raises(ToolPolicyError):
        extracted_overlaid.access_policy.check_mode_access("custom_access", denied_principal)
    assert extracted_overlaid.access_policy.can_use_tool(read_tool, denied_ctx) is False

    # 嵌套 _NarrowedAccessPolicy 场景同样透传 role_extractor
    re_narrowed = apply_checkpoint_overlay(
        extracted_overlaid,
        HarnessBundle(policy_overrides={"allowed_roles": ["ANALYST"]}),
        role_extractor=lambda p: p.get("caller_roles", ()) if isinstance(p, dict) else (),
    )
    re_narrowed.access_policy.check_mode_access("custom_access", custom_principal)
    assert re_narrowed.access_policy.can_use_tool(read_tool, custom_ctx) is True
