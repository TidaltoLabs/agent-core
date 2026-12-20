"""v1.2.0-rc.3 专项回归测试（P1-3 / P1-9 / P2 全量覆盖）。"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

from tidaltolabs.agent_llm import ChatOptions, LlmContentBlock, LlmMessage, ToolCall

import tidaltolabs.agent_core as agent_core_pkg
from tidaltolabs.agent_core import (
    AgentContext,
    AgentKitProfile,
    AgentRuntimeApp,
    DefaultEnPromptCatalog,
    LocaleProfile,
    LoopConfig,
    ModeSpec,
    SubagentSpec,
    ToolCallRequest,
    ToolProceed,
    ToolResult,
    ToolSpec,
    TurnInput,
    TurnState,
    local_tool,
)
from tidaltolabs.agent_core.compat_check import scan_source
from tidaltolabs.agent_core.context import is_placeholder_tool_message
from tidaltolabs.agent_core.hooks import BeforeToolVerdict, DecisionPipeline, FailurePolicy
from tidaltolabs.agent_core.state import ReconcileResult, StepOptionsContext
from tidaltolabs.agent_core.testing import ScriptedLlmRouter, ScriptedReply, collect_turn_frames, make_test_context
from tidaltolabs.agent_core.tool_batch_types import get_tool_message_result_kind, make_tool_msg


def _tool_msg(metadata: dict[str, object]) -> LlmMessage:
    return LlmMessage(
        role="tool",
        blocks=(LlmContentBlock(type="tool_result", call_id="c1", name="t1", content="ok"),),
        metadata=dict(metadata),
    )


async def test_p1_3_disclosure_mode_synced_across_cfg_with_pipeline_and_subagent() -> None:
    """P1-3：register_progressive_disclosure 同步 kernel._cfg，with_pipeline 与子代理前缀保真。"""
    router = ScriptedLlmRouter([ScriptedReply(content="sub_done")])
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="default", system_prompt="sys"))

    @local_tool(
        name="tool_z",
        description="z tool",
        pack="extra",
        parameters_schema={"type": "object"},
    )
    async def tool_z(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="z")

    @local_tool(
        name="tool_a",
        description="a tool",
        pack="core",
        parameters_schema={"type": "object"},
    )
    async def tool_a(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="a")

    app.register_tool(tool_z)
    app.register_tool(tool_a)
    app.register_progressive_disclosure(
        pack_descriptions={"core": "core tools", "extra": "extra tools"},
        disclosure_mode="frozen_prefix_guard",
    )

    assert app.kernel._cfg.disclosure_mode == "frozen_prefix_guard"
    assert app.kernel._visibility_reconciler._disclosure_mode == "frozen_prefix_guard"

    # 直接调用 set_disclosure_mode 后，with_pipeline 仍保持当前生效模式
    cloned_default = app.kernel.with_pipeline(DecisionPipeline())
    assert cloned_default._cfg.disclosure_mode == "frozen_prefix_guard"
    assert cloned_default._visibility_reconciler._disclosure_mode == "frozen_prefix_guard"

    app.kernel._visibility_reconciler.set_disclosure_mode("append_only_schema")
    cloned_append = app.kernel.with_pipeline(DecisionPipeline())
    assert cloned_append._cfg.disclosure_mode == "append_only_schema"
    assert cloned_append._visibility_reconciler._disclosure_mode == "append_only_schema"

    # 恢复 frozen_prefix_guard，验证 preserve_tool_prefix=True 子代理完整冻结并排序工具前缀（不被 dynamic_schema 截断）
    app.kernel._visibility_reconciler.set_disclosure_mode("frozen_prefix_guard")
    parent_ctx = make_test_context(llm=router, mode="default")
    parent_ctx.active_packs = ["core"]

    res = await app.subagent_runner.run(
        SubagentSpec(
            title="sub",
            goal="check prefix",
            preserve_tool_prefix=True,
            max_steps=2,
        ),
        mode=app.get_mode("default"),
        parent_ctx=parent_ctx,
    )
    assert res.ok is True
    sent_tools = [t["function"]["name"] for t in router.chat("chat.main").calls[0]["tools"]]
    # frozen_prefix_guard 必须保留全部按名称排序的工具（含尚未解锁的 extra 包工具 tool_z）
    expected_tools = sorted(spec.name for spec in app.registry.list_all_specs())
    assert "tool_z" in sent_tools
    assert sent_tools == expected_tools


def test_p2_compat_check_four_fixes() -> None:
    """P2：验证 compat_check 四处误漏报修复。"""
    # 1. AgentKitProfile(locale_profile=...) 与 SubagentRunnerConfig(prompt_catalog=...) 免报 LoopConfig
    exempt_src = (
        'label = "中文宿主"\n'
        "def build_profile():\n"
        "    cfg = LoopConfig(max_steps=4)\n"
        "    return AgentKitProfile(locale_profile=LocaleProfile.zh(), loop_config=cfg)\n"
        "def build_profile_inline():\n"
        "    return AgentKitProfile(locale_profile=LocaleProfile.zh(), loop_config=LoopConfig(max_steps=5))\n"
        "def build_sub():\n"
        "    cfg = LoopConfig(max_steps=6)\n"
        "    return SubagentRunnerConfig(prompt_catalog=DefaultZhPromptCatalog(), loop_config=cfg)\n"
    )
    exempt_ac003 = [f for f in scan_source(exempt_src, file_path="exempt_rc3.py") if f.rule == "AC003"]
    assert exempt_ac003 == []

    # 传 None 时绝不豁免 LoopConfig
    none_container_src = (
        'label = "中文宿主"\n'
        "p = AgentKitProfile(locale_profile=None, loop_config=LoopConfig(max_steps=4))\n"
        "s = SubagentRunnerConfig(prompt_catalog=None, loop_config=LoopConfig(max_steps=5))\n"
    )
    none_container_msgs = [
        f.message for f in scan_source(none_container_src, file_path="none_container.py") if f.rule == "AC003"
    ]
    assert sum(m.startswith("LoopConfig(") for m in none_container_msgs) == 2

    # 2. _merge_loop_envs：if/else 双分支均重绑定时应清理旧 LoopConfig 绑定
    both_rebind_src = (
        'label = "中文宿主"\n'
        "def f(flag):\n"
        "    cfg = LoopConfig(max_steps=4)\n"
        "    if flag:\n"
        "        cfg = object()\n"
        "    else:\n"
        "        cfg = dict()\n"
        "    return AgentRuntimeApp(loop_config=cfg, prompt_catalog=DefaultZhPromptCatalog())\n"
    )
    both_msgs = [f.message for f in scan_source(both_rebind_src, file_path="both.py") if f.rule == "AC003"]
    assert len(both_msgs) == 1 and both_msgs[0].startswith("LoopConfig(")

    # 单分支重绑定时旧绑定仍可达，继续免报
    one_rebind_src = (
        'label = "中文宿主"\n'
        "def f(flag):\n"
        "    cfg = LoopConfig(max_steps=4)\n"
        "    if flag:\n"
        "        cfg = object()\n"
        "    return AgentRuntimeApp(loop_config=cfg, prompt_catalog=DefaultZhPromptCatalog())\n"
    )
    one_msgs = [f for f in scan_source(one_rebind_src, file_path="one.py") if f.rule == "AC003"]
    assert one_msgs == []

    # 3. AC003 拦截 profile=None / prompt_catalog=None
    null_kw_src = (
        'label = "中文宿主"\n'
        "a1 = AgentRuntimeApp(profile=None)\n"
        "a2 = AgentRuntimeApp(prompt_catalog=None)\n"
        "c1 = LoopConfig(prompt_catalog=None)\n"
    )
    null_msgs = [f.message for f in scan_source(null_kw_src, file_path="null_kw.py") if f.rule == "AC003"]
    assert len(null_msgs) == 3

    # 4. AC001 检出 from tidaltolabs.agent_core import egress_guards
    from_removed_src = "from tidaltolabs.agent_core import egress_guards\n"
    ac001 = [f for f in scan_source(from_removed_src, file_path="imp.py") if f.rule == "AC001"]
    assert len(ac001) == 1
    assert ac001[0].severity == "error"
    assert "tidaltolabs.agent_core.egress_guards" in ac001[0].message
    assert "tidaltolabs.agent_plugins.egress" in ac001[0].suggestion


def test_p2_fallback_builder_propagates_explicit_prompt_catalog() -> None:
    """P2：AgentKitProfile.fallback_builder 显式覆写 prompt_catalog 时内外语种一致。"""
    zh_profile = AgentKitProfile(locale_profile=LocaleProfile.zh())
    en_cat = DefaultEnPromptCatalog()

    fb_default = zh_profile.fallback_builder()
    assert fb_default._catalog.locale == "zh"
    assert fb_default._surface_guard._catalog.locale == "zh"

    fb_en = zh_profile.fallback_builder(prompt_catalog=en_cat)
    assert fb_en._catalog is en_cat
    assert fb_en._surface_guard._catalog is en_cat
    assert fb_en._catalog.locale == "en"
    assert fb_en._surface_guard._catalog.locale == "en"


async def test_p2_step1_resolver_single_call_and_step2_fp_change_invalidates() -> None:
    """P2：Step 1 仅调 1 次 step_options_resolver；Step 2 已有指纹变动时失效重解析。"""
    calls = 0

    def _resolver(_ctx: StepOptionsContext, _m: ModeSpec, _a: AgentContext) -> ChatOptions:
        nonlocal calls
        calls += 1
        return ChatOptions(enable_thinking=False)

    class _SwitchPackRec:
        name = "switch_pack"
        order = 15
        failure_policy: Literal["fail_open", "fail_closed"] = "fail_open"

        async def reconcile(self, state: TurnState) -> ReconcileResult | None:
            if state.step == 2 and state.ctx.active_packs != ["core", "extra"]:
                state.ctx.active_packs = ["core", "extra"]
                return ReconcileResult(changed=True, reason="unlock_extra")
            return None

    router = ScriptedLlmRouter(
        [
            ScriptedReply(tool_calls=(ToolCall(id="c1", name="ping", arguments={}),)),
            ScriptedReply(content="done"),
        ]
    )
    app = AgentRuntimeApp(llm=router, loop_config=LoopConfig(step_options_resolver=_resolver))
    app.register_mode(ModeSpec(name="default", system_prompt="sys"))
    app.register_reconciler(_SwitchPackRec())

    @local_tool(name="ping", description="p", pack="core", parameters_schema={"type": "object"})
    async def ping(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="pong")

    @local_tool(name="extra_op", description="e", pack="extra", parameters_schema={"type": "object"})
    async def extra_op(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    app.register_tool(ping)
    app.register_tool(extra_op)
    def _init_ctx(created_ctx: AgentContext) -> None:
        created_ctx.active_packs = ["core"]

    _ = await collect_turn_frames(app.run_turn(TurnInput(message="go"), on_context_created=_init_ctx))
    # Step 1：首次建指纹不触发双调（1 次）；Step 2：非空指纹变化（core -> core+extra）失效重解析（2 次）
    assert calls == 3


def test_p2_placeholder_reader_supports_camelcase_result_kind() -> None:
    """P2：读侧兼容 camelCase resultKind，写侧 make_tool_msg 保持不写入 placeholder 旧键。"""
    assert is_placeholder_tool_message(_tool_msg({"resultKind": "hitl_waiting"})) is True
    assert is_placeholder_tool_message(_tool_msg({"resultKind": "cancelled"})) is True
    assert is_placeholder_tool_message(_tool_msg({"resultKind": "executed"})) is False
    assert is_placeholder_tool_message(_tool_msg({"result_kind": "executed", "resultKind": "hitl_waiting"})) is False
    assert is_placeholder_tool_message(_tool_msg({"result_kind": "", "resultKind": "hitl_waiting"})) is True

    assert get_tool_message_result_kind(_tool_msg({"resultKind": "hitl_sibling_skipped"})) == "hitl_sibling_skipped"
    assert get_tool_message_result_kind(_tool_msg({"resultKind": "aborted"})) == "aborted"
    assert get_tool_message_result_kind(_tool_msg({"resultKind": "unknown_kind"})) == "executed"
    assert (
        get_tool_message_result_kind(_tool_msg({"result_kind": "cancelled", "resultKind": "aborted"})) == "cancelled"
    )

    msg = make_tool_msg(
        ToolCall(id="tc1", name="demo", arguments={}),
        "skipped",
        result_kind="hitl_sibling_skipped",
    )
    assert msg.metadata["result_kind"] == "hitl_sibling_skipped"
    assert msg.metadata["is_placeholder"] is True
    assert "placeholder" not in msg.metadata


def test_p1_9_and_p2_release_check_regex_and_version_sync(tmp_path: Path) -> None:
    """P1-9 + P2：release_check 严格匹配版本节边界并校验 __init__.py 与 migration_map.json 版本。"""
    assert agent_core_pkg.__version__ == "1.2.0rc3"
    repo_root = Path(__file__).resolve().parent.parent
    script_src = repo_root / ".github" / "scripts" / "release_check.py"

    def _run_case(
        case_dir: Path,
        *,
        tag: str,
        pyproject_ver: str,
        init_ver: str,
        map_ver: str,
        changelog: str,
    ) -> subprocess.CompletedProcess[str]:
        (case_dir / ".github" / "scripts").mkdir(parents=True, exist_ok=True)
        (case_dir / "src" / "tidaltolabs" / "agent_core").mkdir(parents=True, exist_ok=True)
        shutil.copy2(script_src, case_dir / ".github" / "scripts" / "release_check.py")
        (case_dir / "pyproject.toml").write_text(
            f'[project]\nname = "tidaltolabs-agent-core"\nversion = "{pyproject_ver}"\n',
            encoding="utf-8",
        )
        (case_dir / "src" / "tidaltolabs" / "agent_core" / "__init__.py").write_text(
            f'__version__ = "{init_ver}"\n',
            encoding="utf-8",
        )
        (case_dir / "src" / "tidaltolabs" / "agent_core" / "migration_map.json").write_text(
            json.dumps({"version": map_ver}),
            encoding="utf-8",
        )
        (case_dir / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
        return subprocess.run(
            [sys.executable, ".github/scripts/release_check.py", tag, str(case_dir / "notes.md")],
            cwd=case_dir,
            capture_output=True,
            text=True,
            check=False,
        )

    # 1.2.0 绝不能误匹配 ## [1.2.0-rc.2]
    r_prefix = _run_case(
        tmp_path / "prefix",
        tag="v1.2.0",
        pyproject_ver="1.2.0",
        init_ver="1.2.0",
        map_ver="1.2.0",
        changelog="# CHANGELOG\n\n## [1.2.0-rc.2] - 2026-12-20\n\n- rc2 note\n",
    )
    assert r_prefix.returncode != 0
    assert "does not contain a non-empty section for 1.2.0" in r_prefix.stderr

    # __init__.py __version__ 不一致必须失败
    r_init = _run_case(
        tmp_path / "init_mismatch",
        tag="v1.2.0-rc.3",
        pyproject_ver="1.2.0rc3",
        init_ver="1.2.0rc2",
        map_ver="1.2.0rc3",
        changelog="# CHANGELOG\n\n## [1.2.0-rc.3] - 2026-12-21\n\n- rc3 note\n",
    )
    assert r_init.returncode != 0
    assert "__version__" in r_init.stderr

    # migration_map.json version 不一致必须失败
    r_map = _run_case(
        tmp_path / "map_mismatch",
        tag="v1.2.0-rc.3",
        pyproject_ver="1.2.0rc3",
        init_ver="1.2.0rc3",
        map_ver="1.2.0rc2",
        changelog="# CHANGELOG\n\n## [1.2.0-rc.3] - 2026-12-21\n\n- rc3 note\n",
    )
    assert r_map.returncode != 0
    assert "migration_map.json" in r_map.stderr

    # 全部对齐时正常通过并提取对应节
    r_ok = _run_case(
        tmp_path / "ok",
        tag="v1.2.0-rc.3",
        pyproject_ver="1.2.0rc3",
        init_ver="1.2.0rc3",
        map_ver="1.2.0rc3",
        changelog="# CHANGELOG\n\n## [1.2.0-rc.3] - 2026-12-21\n\n- rc3 fix\n\n## [1.2.0-rc.2]\n\n- old\n",
    )
    assert r_ok.returncode == 0
    notes_txt = (tmp_path / "ok" / "notes.md").read_text(encoding="utf-8")
    assert "- rc3 fix" in notes_txt
    assert "- old" not in notes_txt


async def test_p1_12_agent_context_step_sync_and_cross_turn_reset() -> None:
    """P1-12：多步 ReAct 中 before_tool 读到的 ctx.step 依次为 1、2；复用同一 AgentContext 开启新轮时正确复位。"""
    observed_steps: list[tuple[str, int]] = []

    class _StepRecorderHook:
        order = 10
        failure_policy: FailurePolicy = "fail_closed"

        async def before_tool(
            self,
            call: ToolCallRequest,
            _spec: ToolSpec | None,
            _mode: ModeSpec,
            ctx: AgentContext,
        ) -> BeforeToolVerdict:
            observed_steps.append((call.call_id, ctx.step))
            return ToolProceed()

    router = ScriptedLlmRouter(
        [
            # 第 1 轮：Step 1 调工具 -> Step 2 再调工具 -> Step 3 收口
            ScriptedReply(tool_calls=(ToolCall(id="t1_s1", name="echo", arguments={}),)),
            ScriptedReply(tool_calls=(ToolCall(id="t1_s2", name="echo", arguments={}),)),
            ScriptedReply(content="turn1_done"),
            # 第 2 轮（复用同一 ctx）：Step 1 调工具 -> Step 2 收口
            ScriptedReply(tool_calls=(ToolCall(id="t2_s1", name="echo", arguments={}),)),
            ScriptedReply(content="turn2_done"),
        ]
    )
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="default", system_prompt="sys", default_max_steps=5))
    app.register_hook(_StepRecorderHook())

    @local_tool(name="echo", description="echo", parameters_schema={"type": "object"})
    async def echo(_a: dict[str, Any], _c: AgentContext) -> ToolResult:
        return ToolResult(ok=True, text="ok")

    app.register_tool(echo)
    shared_ctx = make_test_context(llm=router, mode="default")
    assert shared_ctx.step == 0

    _ = await collect_turn_frames(
        app.kernel.stream_turn(TurnInput(message="turn1"), app.get_mode("default"), shared_ctx)
    )
    assert shared_ctx.step == 3

    _ = await collect_turn_frames(
        app.kernel.stream_turn(TurnInput(message="turn2"), app.get_mode("default"), shared_ctx)
    )
    assert shared_ctx.step == 2
    assert observed_steps == [("t1_s1", 1), ("t1_s2", 2), ("t2_s1", 1)]

