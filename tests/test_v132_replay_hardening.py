"""v1.3.2 回归单测：录播回放统计导出与哨兵完整截断回退防护。"""

from __future__ import annotations

import json
from typing import Any

import pytest

import tidaltolabs.agent_core as agent_core
from tidaltolabs.agent_core.checkpoint import (
    ToolRecordReplayInterceptor,
    ToolReplayFixture,
    TraceToReplayFixtureBuilder,
)
from tidaltolabs.agent_core.checkpoint.replay_builder import (
    _CIRCULAR_MARKER,
    _DEPTH_LIMITED_MARKER,
    _TRUNCATED_SUFFIX,
    _rollback_cut_for_markers,
)
from tidaltolabs.agent_core.context import AgentContext, ToolCallRequest
from tidaltolabs.agent_core.policy import ModeSpec, StandardRiskPolicy


def _assert_no_partial_marker(body: str, marker: str) -> None:
    """断言正文末尾没有出现指定哨兵的半截前缀（完整哨兵保留属合法）。"""
    if body.endswith(marker):
        return
    for prefix_len in range(1, len(marker)):
        assert not body.endswith(marker[:prefix_len]), (
            f"检测到半截哨兵 {marker[:prefix_len]!r}，body={body!r}"
        )


async def test_replay_interceptor_stats_dict_lifecycle_and_isolation() -> None:
    fixture = ToolReplayFixture.from_trajectory(
        [
            {
                "tool_name": "read_doc",
                "args": {"id": "d1"},
                "observation": "secret-observation-payload",
            }
        ]
    )
    interceptor = ToolRecordReplayInterceptor(fixture, on_miss="fail_closed")
    mode = ModeSpec(name="default", system_prompt="replay", risk_policy=StandardRiskPolicy())
    ctx = AgentContext(
        user_id="u1",
        username="tester",
        mode="default",
        principal=None,
        conversation_uid="c1",
        run_id="r1",
        llm=None,
        turn_id="t1",
    )

    initial = interceptor.stats_dict()
    assert initial == {"hits": 0, "misses": 0, "missed_tools": []}

    await interceptor.before_tool(
        ToolCallRequest(call_id="c1", name="read_doc", arguments={"id": "d1"}),
        None,
        mode,
        ctx,
    )
    after_hit = interceptor.stats_dict()
    assert after_hit == {"hits": 1, "misses": 0, "missed_tools": []}

    await interceptor.before_tool(
        ToolCallRequest(call_id="c2", name="missing_alpha", arguments={"api_key": "sk-sensitive"}),
        None,
        mode,
        ctx,
    )
    await interceptor.before_tool(
        ToolCallRequest(call_id="c3", name="missing_beta", arguments={"query": "private"}),
        None,
        mode,
        ctx,
    )
    after_misses = interceptor.stats_dict()
    assert after_misses == {
        "hits": 1,
        "misses": 2,
        "missed_tools": ["missing_alpha", "missing_beta"],
    }

    # 统计字典不得携带参数或返回值原文
    dumped = json.dumps(after_misses)
    assert "secret-observation-payload" not in dumped
    assert "sk-sensitive" not in dumped
    assert "private" not in dumped

    # 外部篡改返回字典与 missed_tools 列表不得污染拦截器内部状态
    after_misses["hits"] = 999
    after_misses["misses"] = 999
    after_misses["missed_tools"].append("tampered_tool")
    fresh = interceptor.stats_dict()
    assert fresh == {
        "hits": 1,
        "misses": 2,
        "missed_tools": ["missing_alpha", "missing_beta"],
    }
    assert fresh["missed_tools"] is not after_misses["missed_tools"]
    assert interceptor.hits == 1
    assert interceptor.misses == 2
    assert interceptor.missed_tools == ("missing_alpha", "missing_beta")

    interceptor.reset_stats()
    assert interceptor.stats_dict() == {"hits": 0, "misses": 0, "missed_tools": []}
    assert fresh == {
        "hits": 1,
        "misses": 2,
        "missed_tools": ["missing_alpha", "missing_beta"],
    }


@pytest.mark.parametrize(
    ("prefix", "marker", "suffix"),
    [
        ("", "[REDACTED]", "0123456789abcdef"),
        ("ab", "[REDACTED]", "0123456789abcdef"),
        ("0123", "[REDACTED]", "5678901234567890"),
        ("ab", "***", "0123456789abcdef"),
        ("0123", "[MASKED]", "5678901234567890"),
        ("ab", _DEPTH_LIMITED_MARKER, "0123456789abcdef"),
        ("0123", _DEPTH_LIMITED_MARKER, "5678901234567890"),
        ("ab", _CIRCULAR_MARKER, "0123456789abcdef"),
        ("0123", _CIRCULAR_MARKER, "5678901234567890"),
    ],
)
def test_truncate_output_exhaustive_marker_offsets(
    prefix: str,
    marker: str,
    suffix: str,
) -> None:
    text = prefix + marker + suffix
    marker_start = len(prefix)
    marker_end = marker_start + len(marker)
    placeholder = marker if marker not in (_DEPTH_LIMITED_MARKER, _CIRCULAR_MARKER) else "[REDACTED]"
    suffix_len = len(_TRUNCATED_SUFFIX)

    # 覆盖 max_output_chars <= 14 与 > 14 两段，并穷举哨兵内部每一个字符偏移
    for limit in range(1, len(text) + suffix_len + 2):
        builder = TraceToReplayFixtureBuilder(
            max_output_chars=limit,
            redaction_placeholder=placeholder,
        )
        out = builder._truncate_output(text)
        assert len(out) <= limit

        if len(text) <= limit:
            assert out == text
            continue

        if limit > suffix_len:
            assert out.endswith(_TRUNCATED_SUFFIX)
            body = out[:-suffix_len]
            raw_cut = limit - suffix_len
        else:
            body = out
            raw_cut = limit

        _assert_no_partial_marker(body, marker)
        if marker_start < raw_cut < marker_end:
            assert body == text[:marker_start]
        elif raw_cut == marker_end:
            assert body == text[:marker_end]


def test_truncate_output_single_char_and_end_to_end_json_and_circular() -> None:
    # 单字符占位符无法被劈断，直接遵循硬上限
    single_char_builder = TraceToReplayFixtureBuilder(
        max_output_chars=5,
        redaction_placeholder="*",
    )
    assert single_char_builder._truncate_output("ab*cdefg") == "ab*cd"

    # 端到端 JSON 脱敏 + 截断：穷举落入 [REDACTED] 内部的全部上限
    payload = json.dumps({"apiKey": "TOP_SECRET_VALUE", "tail": "0123456789abcdef"})
    # canonical_json_dumps 后格式为 '{"apiKey":"[REDACTED]","tail":"0123456789abcdef"}'
    expected_full = '{"apiKey":"[REDACTED]","tail":"0123456789abcdef"}'
    marker_start = expected_full.index("[REDACTED]")
    marker_end = marker_start + len("[REDACTED]")
    suffix_len = len(_TRUNCATED_SUFFIX)

    limits = set(range(marker_start + 1, marker_end + 1)) | set(
        range(marker_start + 1 + suffix_len, marker_end + 1 + suffix_len)
    )
    for limit in sorted(limits):
        res = TraceToReplayFixtureBuilder(
            redact_output_keys=("api_key",),
            max_output_chars=limit,
        ).build_from_trajectories(
            [[{"tool_name": "fetch", "args": {}, "observation": payload}]]
        )
        out = res.fixture.entries[0].result_text
        assert len(out) <= limit
        assert "TOP_SECRET_VALUE" not in out
        body = out[:-suffix_len] if limit > suffix_len else out
        _assert_no_partial_marker(body, "[REDACTED]")
        if limit <= suffix_len and marker_start < limit < marker_end:
            assert body == expected_full[:marker_start]
        if limit > suffix_len and marker_start < limit - suffix_len < marker_end:
            assert body == expected_full[:marker_start]

    # 循环引用生成的 [CIRCULAR] 哨兵在截断时亦不得出现半截
    circular: dict[str, Any] = {}
    circular["self"] = circular
    circ_full = '{"self":"[CIRCULAR]"}'
    circ_start = circ_full.index(_CIRCULAR_MARKER)
    for limit in range(1, len(circ_full) + suffix_len):
        res = TraceToReplayFixtureBuilder(
            redact_output_keys=("api_key",),
            max_output_chars=limit,
        ).build_from_trajectories(
            [[{"tool_name": "circ", "args": {}, "observation": circular}]]
        )
        out = res.fixture.entries[0].result_text
        assert len(out) <= limit
        if len(circ_full) <= limit:
            assert out == circ_full
            continue
        body = out[:-suffix_len] if limit > suffix_len else out
        _assert_no_partial_marker(body, _CIRCULAR_MARKER)
        raw_cut = limit - suffix_len if limit > suffix_len else limit
        if circ_start < raw_cut < circ_start + len(_CIRCULAR_MARKER):
            assert body == circ_full[:circ_start]


def test_rollback_cut_for_markers_cascading_and_boundaries() -> None:
    # 重叠跨界哨兵触发多轮回退：回退到 "B][B_C]" 起点后仍落在 "[A_B" 内部，继续回退至 0
    assert _rollback_cut_for_markers("[A_B][B_C]tail", 6, ("[A_B", "B][B_C]")) == 0
    # 去重、空串与单字符哨兵安全忽略
    assert _rollback_cut_for_markers("ab[REDACTED]cd", 5, ("", "a", "[REDACTED]", "[REDACTED]")) == 2
    # 边界 cut <= 0 与 cut >= len(text)
    assert _rollback_cut_for_markers("abc", 0, ("[REDACTED]",)) == 0
    assert _rollback_cut_for_markers("abc", -3, ("[REDACTED]",)) == 0
    assert _rollback_cut_for_markers("abc", 10, ("[REDACTED]",)) == 3
    # 恰好落在哨兵边界上时不回退
    assert _rollback_cut_for_markers("ab[REDACTED]cd", 2, ("[REDACTED]",)) == 2
    assert _rollback_cut_for_markers("ab[REDACTED]cd", 12, ("[REDACTED]",)) == 12


def test_agent_core_public_all_count_stays_80() -> None:
    assert len(agent_core.__all__) == 80
