"""v1.2.0-rc.2 专项回归测试（P1-1 / P2-1 / P2-2 / P2-3）。"""

from __future__ import annotations

from tidaltolabs.agent_llm import LlmContentBlock, LlmMessage

import tidaltolabs.agent_core as agent_core_pkg
from tidaltolabs.agent_core import (
    AgentKitProfile,
    AgentRuntimeApp,
    DefaultEnPromptCatalog,
    DefaultZhPromptCatalog,
    LocaleProfile,
    LoopWorkingMemory,
    SubagentRunnerConfig,
)
from tidaltolabs.agent_core.compat_check import scan_source
from tidaltolabs.agent_core.context import is_placeholder_tool_message
from tidaltolabs.agent_core.hooks import TimeContextSuffixHook
from tidaltolabs.agent_core.testing import ScriptedLlmRouter


def _tool_msg(metadata: dict[str, object]) -> LlmMessage:
    return LlmMessage(
        role="tool",
        blocks=(LlmContentBlock(type="tool_result", call_id="c1", name="t1", content="ok"),),
        metadata=dict(metadata),
    )


def test_p1_1_is_placeholder_tool_message_compat_keys() -> None:
    """P1-1：兼容识别 placeholder / is_placeholder / result_kind，假值与 executed 返回 False。"""
    assert is_placeholder_tool_message(_tool_msg({"placeholder": True})) is True
    assert is_placeholder_tool_message(_tool_msg({"is_placeholder": True})) is True
    assert is_placeholder_tool_message(_tool_msg({"result_kind": "hitl_sibling_skipped"})) is True
    assert is_placeholder_tool_message(_tool_msg({"placeholder": False})) is False
    assert is_placeholder_tool_message(_tool_msg({"is_placeholder": False, "result_kind": "executed"})) is False
    assert is_placeholder_tool_message(_tool_msg({"result_kind": "executed"})) is False
    assert is_placeholder_tool_message(_tool_msg({})) is False


def test_p2_1_compat_check_suggestions_exemptions_and_paused_prefixes() -> None:
    """P2-1：区分 profile= 建议文案、LoopConfig 同作用域免报及新增中文暂停前缀命中 AC004。"""
    # 非 AgentRuntimeApp 目标建议文案绝不包含 profile=
    non_app_src = (
        'label = "中文宿主"\n'
        "cfg = LoopConfig(max_steps=4)\n"
        "wm = LoopWorkingMemory()\n"
        "gov = ContextGovernance()\n"
        "sub = SubagentRunnerConfig()\n"
        "app = AgentRuntimeApp()\n"
    )
    findings = scan_source(non_app_src, file_path="host.py")
    ac003 = [f for f in findings if f.rule == "AC003"]
    assert len(ac003) == 5
    for item in ac003:
        if item.message.startswith("AgentRuntimeApp("):
            assert "profile=LocaleProfile.zh()" in item.suggestion
            assert "prompt_catalog=DefaultZhPromptCatalog()" in item.suggestion
        else:
            assert "profile=" not in item.suggestion
            assert "prompt_catalog=DefaultZhPromptCatalog()" in item.suggestion
            assert "AgentKitProfile" in item.suggestion

    # 同作用域：传入带 prompt_catalog= 或 profile= 的 AgentRuntimeApp 时免报 LoopConfig
    exempt_src = (
        'label = "中文宿主"\n'
        "def build_a():\n"
        "    cfg = LoopConfig(max_steps=4)\n"
        "    return AgentRuntimeApp(loop_config=cfg, prompt_catalog=DefaultZhPromptCatalog())\n"
        "def build_b():\n"
        "    return AgentRuntimeApp(loop_config=LoopConfig(max_steps=6), profile=LocaleProfile.zh())\n"
    )
    exempt_ac003 = [f for f in scan_source(exempt_src, file_path="exempt.py") if f.rule == "AC003"]
    assert exempt_ac003 == []

    # 显式传入 prompt_catalog=None 或未传时仍报 AC003；变量重赋值后未带 catalog 时仍报
    unexempt_src = (
        'label = "中文宿主"\n'
        "def build_missing():\n"
        "    cfg = LoopConfig(max_steps=4)\n"
        "    return AgentRuntimeApp(loop_config=cfg)\n"
        "def build_none():\n"
        "    return AgentRuntimeApp(loop_config=LoopConfig(max_steps=4), prompt_catalog=None)\n"
        "def build_reassigned():\n"
        "    cfg = LoopConfig(max_steps=4)\n"
        "    app1 = AgentRuntimeApp(loop_config=cfg, prompt_catalog=DefaultZhPromptCatalog())\n"
        "    cfg = LoopConfig(max_steps=8)\n"
        "    return app1, AgentRuntimeApp(loop_config=cfg)\n"
    )
    unexempt_msgs = [f.message for f in scan_source(unexempt_src, file_path="unexempt.py") if f.rule == "AC003"]
    assert sum(m.startswith("LoopConfig(") for m in unexempt_msgs) == 3

    # 跨函数隔离：外层/另一函数的 cfg 不被其他函数的 AgentRuntimeApp 免报
    cross_scope_src = (
        'label = "中文宿主"\n'
        "def f1():\n"
        "    cfg = LoopConfig(max_steps=4)\n"
        "    return cfg\n"
        "def f2():\n"
        "    return AgentRuntimeApp(loop_config=cfg, prompt_catalog=DefaultZhPromptCatalog())\n"
    )
    cross_ac003 = [f for f in scan_source(cross_scope_src, file_path="cross.py") if f.rule == "AC003"]
    assert len(cross_ac003) == 1 and cross_ac003[0].message.startswith("LoopConfig(")

    # 非 AgentRuntimeApp 错传 profile= 仍报 AC003 且建议改用 prompt_catalog=
    wrong_profile_src = 'label = "中文"\ncfg = LoopConfig(profile=LocaleProfile.zh())\n'
    wrong_ac003 = [f for f in scan_source(wrong_profile_src, file_path="wrong.py") if f.rule == "AC003"]
    assert len(wrong_ac003) == 1 and "profile=" not in wrong_ac003[0].suggestion

    # AC004 命中新增三个中文暂停前缀（含元组前缀常量与比较/startswith）
    paused_src = (
        '_PAUSED_TOOL_PLACEHOLDER_PREFIXES = ("（本轮因人工确认请求已暂停",)\n'
        'if text.startswith("因人工确认暂停暂未执行"):\n'
        "    pass\n"
        'if "因人工确认请求已暂停" in text:\n'
        "    pass\n"
    )
    ac004 = [f for f in scan_source(paused_src, file_path="paused.py") if f.rule == "AC004"]
    assert len(ac004) == 3


def test_p2_2_register_hook_returns_cloned_effective_hook() -> None:
    """P2-2：register_hook 返回浅拷贝绑定后的 eff_hook，原引用不被原地污染。"""
    zh_app = AgentRuntimeApp(llm=ScriptedLlmRouter(), profile=LocaleProfile.zh())
    raw_hook = TimeContextSuffixHook()
    assert raw_hook._catalog.locale == "en"
    assert raw_hook._timezone_name == "UTC"

    eff_hook = zh_app.register_hook(raw_hook)
    assert isinstance(eff_hook, TimeContextSuffixHook)
    assert eff_hook is not raw_hook
    assert eff_hook._catalog.locale == "zh"
    assert eff_hook._timezone_name == "Asia/Shanghai"
    # 原引用保持未污染
    assert raw_hook._catalog.locale == "en"
    assert raw_hook._timezone_name == "UTC"
    assert eff_hook in zh_app.pipeline.turn_routers


def test_p2_3_top_level_exports_and_agent_kit_profile_factories() -> None:
    """P2-3：顶层导出 LocaleProfile/AgentKitProfile，以及 3 个新工厂方法与显式覆写优先级。"""
    assert agent_core_pkg.__version__ == "1.2.0rc2"
    assert "LocaleProfile" in agent_core_pkg.__all__
    assert "AgentKitProfile" in agent_core_pkg.__all__
    assert agent_core_pkg.LocaleProfile is LocaleProfile
    assert agent_core_pkg.AgentKitProfile is AgentKitProfile

    zh_profile = AgentKitProfile(locale_profile=LocaleProfile.zh())
    en_cat = DefaultEnPromptCatalog()
    zh_cat = DefaultZhPromptCatalog()

    wm = zh_profile.working_memory()
    assert isinstance(wm, LoopWorkingMemory)
    assert isinstance(wm.prompt_catalog, DefaultZhPromptCatalog)
    wm_override = zh_profile.working_memory(prompt_catalog=en_cat)
    assert wm_override.prompt_catalog is en_cat

    sub_cfg = zh_profile.subagent_runner_config(emit_phase_changed=False)
    assert isinstance(sub_cfg, SubagentRunnerConfig)
    assert sub_cfg.emit_phase_changed is False
    assert isinstance(sub_cfg.prompt_catalog, DefaultZhPromptCatalog)
    sub_override = zh_profile.subagent_runner_config(prompt_catalog=en_cat)
    assert sub_override.prompt_catalog is en_cat

    big_text = "x" * 600
    msgs = [
        LlmMessage(
            role="assistant",
            blocks=(LlmContentBlock(type="tool_call", call_id="c1", name="search", arguments={}),),
        ),
        LlmMessage(
            role="tool",
            blocks=(LlmContentBlock(type="tool_result", call_id="c1", name="search", content=big_text),),
        ),
    ]
    compacted_zh, changed_zh = zh_profile.micro_compact_messages(
        msgs,
        keep_recent_tool_rounds=0,
        stub_threshold_chars=100,
    )
    assert changed_zh == 1
    assert compacted_zh[1].blocks[0].content.startswith(zh_cat.micro_compact_marker)

    compacted_en, changed_en = zh_profile.micro_compact_messages(
        msgs,
        keep_recent_tool_rounds=0,
        stub_threshold_chars=100,
        prompt_catalog=en_cat,
    )
    assert changed_en == 1
    assert compacted_en[1].blocks[0].content.startswith(en_cat.micro_compact_marker)
