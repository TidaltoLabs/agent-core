"""v1.3.1 回归单测：生产脱敏轨迹 → `ToolReplayFixture` 构建器。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pytest
from tidaltolabs.agent_llm import TokenUsage, ToolCall

from tidaltolabs.agent_core.app import AgentRuntimeApp
from tidaltolabs.agent_core.checkpoint import (
    ReplayFixtureBuildResult,
    ToolRecordReplayInterceptor,
    TraceToReplayFixtureBuilder,
)
from tidaltolabs.agent_core.context import ToolResult, TurnInput
from tidaltolabs.agent_core.policy import ModeSpec, StandardRiskPolicy, ToolRiskLevel
from tidaltolabs.agent_core.testing import ScriptedLlmRouter, ScriptedReply, collect_turn_frames
from tidaltolabs.agent_core.tools import local_tool


@dataclass(frozen=True)
class _SampleCase:
    case_id: str
    trajectory: list[dict[str, Any]]


def test_builder_allowlist_missing_result_and_summary() -> None:
    trajectories: list[list[dict[str, Any]]] = [
        [
            {"tool_name": "read_doc", "args": {"id": "d1", "trace_id": "t1"}, "observation": "ok-1"},
            {"tool_name": "write_doc", "args": {"id": "d2"}, "observation": "mutated"},
            {"tool_name": "read_doc", "args": {"id": "d3"}},
            {"tool_name": "delete_doc", "args": {"id": "d4"}, "result": "deleted"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "pair_ok", "function": {"name": "query_db", "arguments": '{"sql":"SELECT 1"}'}},
                    {"id": "pair_miss", "function": {"name": "query_db", "arguments": '{"sql":"SELECT 2"}'}},
                    {"function": {"name": "query_db", "arguments": '{"sql":"SELECT 3"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "pair_ok", "content": "rows=1"},
        ]
    ]

    builder = TraceToReplayFixtureBuilder(
        allowed_tools=("read_doc", "query_db"),
        ignore_arg_keys=("trace_id",),
    )
    result = builder.build_from_trajectories(trajectories)

    assert isinstance(result, ReplayFixtureBuildResult)
    assert result.recorded_calls == 2
    assert result.skipped_calls == 5
    assert result.unique_tools == ("query_db", "read_doc")
    assert dict(result.skipped_reasons) == {"disallowed_tool": 2, "missing_result": 3}

    # skipped_reasons 必须是只读映射
    with pytest.raises(TypeError):
        result.skipped_reasons["other"] = 1  # type: ignore[index]

    # to_summary_dict 不含原始大输出，仅含可嵌入 eval_report.json 的统计摘要
    summary = result.to_summary_dict()
    assert summary == {
        "sha256": result.sha256,
        "recorded_calls": 2,
        "skipped_calls": 5,
        "unique_tools": ["query_db", "read_doc"],
        "skipped_reasons": {"disallowed_tool": 2, "missing_result": 3},
    }
    assert "ok-1" not in json.dumps(summary)
    assert "rows=1" not in json.dumps(summary)

    # raw_args 中已剔除 ignore_arg_keys，保证忽略键不影响确定性哈希
    serialized = result.fixture.to_dict()
    assert serialized["ignore_keys"] == ["trace_id"]
    assert "trace_id" not in serialized["entries"][0]["raw_args"]
    assert serialized["entries"][0]["raw_args"] == {"id": "d1"}

    # 空字符串结果属于有效结果，不计入 missing_result
    empty_res = builder.build_from_trajectories(
        [[{"tool_name": "read_doc", "args": {"id": "e1"}, "observation": ""}]]
    )
    assert empty_res.recorded_calls == 1
    assert empty_res.skipped_calls == 0

    # 空 allowed_tools 集合表示全部拦截（与 None 区分）
    deny_all = TraceToReplayFixtureBuilder(allowed_tools=()).build_from_trajectories(
        [[{"tool_name": "read_doc", "args": {}, "observation": "x"}]]
    )
    assert deny_all.recorded_calls == 0
    assert dict(deny_all.skipped_reasons) == {"disallowed_tool": 1}


def test_builder_recursive_redaction_and_nested_cases() -> None:
    payload = {
        "user": "alice",
        "apiKey": "secret-camel",
        "nested": {
            "AccessToken": "secret-pascal",
            "x-api-token": "secret-kebab",
            "refresh_token": "secret-snake",
            "items": [
                {"clientSecret": "secret-in-list", "ok": True},
                {"client-secret": "secret-kebab-list", "id": 7},
                "plain-value",
            ],
        },
        "credentials": {"deep": "must-redact-whole-subtree"},
    }
    builder = TraceToReplayFixtureBuilder(
        redact_output_keys=(
            "api_key",
            "access-token",
            "xApiToken",
            "refreshToken",
            "ClientSecret",
            "credentials",
        ),
    )
    res = builder.build_from_cases(
        [
            {"trajectory": [{"tool_name": "fetch_profile", "args": {"u": 1}, "observation": json.dumps(payload)}]},
            _SampleCase(
                case_id="c2",
                trajectory=[
                    {
                        "tool_name": "fetch_raw",
                        "args": {"u": 2},
                        "observation": {"api-key": "dict-secret", "visible": "hello"},
                    },
                    {
                        "tool_name": "fetch_array",
                        "args": {"u": 3},
                        "observation": json.dumps([{"API_KEY": "arr-secret"}, {"ok": 1}]),
                    },
                    {
                        "tool_name": "fetch_plain",
                        "args": {"u": 4},
                        "observation": "{not-valid-json",
                    },
                ],
            ),
        ]
    )

    e_profile = res.fixture.lookup("fetch_profile", {"u": 1})
    assert e_profile is not None
    parsed_profile = json.loads(e_profile.result_text)
    assert parsed_profile == {
        "user": "alice",
        "apiKey": "[REDACTED]",
        "nested": {
            "AccessToken": "[REDACTED]",
            "x-api-token": "[REDACTED]",
            "refresh_token": "[REDACTED]",
            "items": [
                {"clientSecret": "[REDACTED]", "ok": True},
                {"client-secret": "[REDACTED]", "id": 7},
                "plain-value",
            ],
        },
        "credentials": "[REDACTED]",
    }

    e_raw = res.fixture.lookup("fetch_raw", {"u": 2})
    assert e_raw is not None
    assert e_raw.result_text == '{"api-key":"[REDACTED]","visible":"hello"}'

    e_arr = res.fixture.lookup("fetch_array", {"u": 3})
    assert e_arr is not None
    assert e_arr.result_text == '[{"API_KEY":"[REDACTED]"},{"ok":1}]'

    e_plain = res.fixture.lookup("fetch_plain", {"u": 4})
    assert e_plain is not None
    assert e_plain.result_text == "{not-valid-json"

    # 自定义脱敏占位符
    custom = TraceToReplayFixtureBuilder(
        redact_output_keys=("api_key",),
        redaction_placeholder="***",
    ).build_from_trajectories(
        [[{"tool_name": "t", "args": {}, "observation": '{"apiKey":"k"}'}]]
    )
    assert custom.fixture.entries[0].result_text == '{"apiKey":"***"}'


def test_builder_truncation_and_determinism() -> None:
    builder = TraceToReplayFixtureBuilder(
        ignore_arg_keys=("request_id",),
        redact_output_keys=("secret",),
        max_output_chars=24,
    )
    long_text = "A" * 50
    long_json = json.dumps({"z": "value-" * 10, "a": 1, "secret": "hidden"})

    r1 = builder.build_from_trajectories(
        [
            [
                {
                    "tool_name": "read_text",
                    "args": {"b": 2, "a": 1, "request_id": "req-1"},
                    "observation": long_text,
                },
                {
                    "tool_name": "read_json",
                    "args": {"k": "v"},
                    "observation": long_json,
                },
            ]
        ]
    )
    # 调换字典键序和忽略动态键后，两次构建 sha256 必须严格一致
    r2 = builder.build_from_trajectories(
        [
            [
                {
                    "tool_name": "read_text",
                    "args": {"request_id": "req-2", "a": 1, "b": 2},
                    "observation": long_text,
                },
                {
                    "tool_name": "read_json",
                    "args": {"k": "v"},
                    "observation": json.dumps({"secret": "other", "a": 1, "z": "value-" * 10}),
                },
            ]
        ]
    )

    assert r1.sha256 == r2.sha256
    assert r1.fixture.entries[0].result_text == ("A" * 10) + "...[TRUNCATED]"
    assert len(r1.fixture.entries[0].result_text) == 24
    expected_canonical_json = '{"a":1,"secret":"[REDACTED]","z":"' + ("value-" * 10) + '"}'
    assert r1.fixture.entries[1].result_text == expected_canonical_json[:10] + "...[TRUNCATED]"
    assert len(r1.fixture.entries[1].result_text) == 24


def test_builder_truncation_hard_cap_boundaries() -> None:
    sample = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for limit in (1, 10, 14, 15, 20):
        res = TraceToReplayFixtureBuilder(max_output_chars=limit).build_from_trajectories(
            [[{"tool_name": "read_text", "args": {}, "observation": sample}]]
        )
        out = res.fixture.entries[0].result_text
        assert len(out) <= limit
        if limit == 15:
            assert out == "0...[TRUNCATED]"
        elif limit <= 14:
            assert out == sample[:limit]


def test_builder_nested_json_string_recursive_redaction() -> None:
    inner_obj = {"raw-token": "SECRET2", "PASS_WORD": "SECRET3", "ok": True}
    double_nested = json.dumps({"wrapper": json.dumps({"apiKey": "SECRET4", "keep": "v"})})
    payload = {
        "deep": [
            {
                "apiKey": "SECRET1",
                "nested_json": json.dumps(inner_obj),
                "nested_arr": json.dumps([{"raw-token": "SECRET5"}, {"safe": 1}]),
                "double_nested": double_nested,
                "safe_json_str": ' { "keep": 1 } ',
                "not_json": "{not-valid-json",
                "plain": "hello",
            }
        ]
    }
    res = TraceToReplayFixtureBuilder(
        redact_output_keys=("api_key", "raw_token", "pass_word"),
    ).build_from_trajectories(
        [[{"tool_name": "fetch", "args": {}, "observation": json.dumps(payload)}]]
    )
    out = res.fixture.entries[0].result_text
    for leaked in ("SECRET1", "SECRET2", "SECRET3", "SECRET4", "SECRET5"):
        assert leaked not in out

    parsed = json.loads(out)
    item = parsed["deep"][0]
    assert item["apiKey"] == "[REDACTED]"
    assert json.loads(item["nested_json"]) == {
        "raw-token": "[REDACTED]",
        "PASS_WORD": "[REDACTED]",
        "ok": True,
    }
    assert json.loads(item["nested_arr"]) == [{"raw-token": "[REDACTED]"}, {"safe": 1}]
    assert json.loads(json.loads(item["double_nested"])["wrapper"]) == {
        "apiKey": "[REDACTED]",
        "keep": "v",
    }
    assert item["safe_json_str"] == ' { "keep": 1 } '
    assert item["not_json"] == "{not-valid-json"
    assert item["plain"] == "hello"


def test_builder_depth_limit_and_circular_reference_safety() -> None:
    from tidaltolabs.agent_core.checkpoint.replay_builder import _redact_json_value

    # 1200 层嵌套 JSON 字符串（顶层与内嵌字符串均不得触发 RecursionError）
    deep_json_str = ('{"a":' * 1200) + "1" + ("}" * 1200)
    deep_dict: dict[str, Any] = {"apiKey": "TOP_SECRET"}
    cur = deep_dict
    for _ in range(1200):
        nxt: dict[str, Any] = {}
        cur["child"] = nxt
        cur = nxt

    # 循环引用字典与共享 DAG 字典
    circular: dict[str, Any] = {"apiKey": "CIRC_SECRET", "name": "root"}
    circular["self"] = circular
    shared_leaf = {"apiKey": "LEAF_SECRET", "ok": True}
    dag = {"left": shared_leaf, "right": shared_leaf}

    redacted_deep = _redact_json_value(deep_dict, frozenset({"api_key"}), "[REDACTED]")
    assert redacted_deep["apiKey"] == "[REDACTED]"
    assert "[DEPTH_LIMITED]" in json.dumps(redacted_deep)

    redacted_circ = _redact_json_value(circular, frozenset({"api_key"}), "[REDACTED]")
    assert redacted_circ == {"apiKey": "[REDACTED]", "name": "root", "self": "[CIRCULAR]"}

    redacted_dag = _redact_json_value(dag, frozenset({"api_key"}), "[REDACTED]")
    assert redacted_dag == {
        "left": {"apiKey": "[REDACTED]", "ok": True},
        "right": {"apiKey": "[REDACTED]", "ok": True},
    }

    # 通过 build_from_trajectories 端到端验证（含扁平、嵌套 tool_calls、tool_results 与 role=tool）
    circular_in_list: list[Any] = []
    circular_in_list.append(circular_in_list)
    res = TraceToReplayFixtureBuilder(
        redact_output_keys=("api_key",),
    ).build_from_trajectories(
        [
            [
                {"tool_name": "deep_str", "args": {"i": 1}, "observation": deep_json_str},
                {
                    "tool_name": "nested_deep_str",
                    "args": {"i": 2},
                    "observation": json.dumps({"payload": deep_json_str, "apiKey": "OUTER"}),
                },
                {"tool_name": "deep_obj", "args": {"i": 3}, "observation": deep_dict},
                {"tool_name": "circ_obj", "args": {"i": 4}, "observation": circular},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c_inline", "function": {"name": "inline_fn", "arguments": "{}"}},
                        {"id": "c_list", "function": {"name": "list_fn", "arguments": "{}"}},
                    ],
                    "tool_results": [
                        {"content": circular},
                        circular_in_list,
                    ],
                },
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c_pair", "function": {"name": "pair_fn", "arguments": "{}"}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c_pair", "content": circular},
            ]
        ]
    )
    assert res.recorded_calls == 7
    # Python 3.12 的 C json 解析器可能成功解析 1200 层，此时由 max_depth=32 截断为 [DEPTH_LIMITED]
    assert "[DEPTH_LIMITED]" in res.fixture.entries[0].result_text
    assert res.fixture.entries[0].result_text.count('{"a":') <= 32
    nested_deep_parsed = json.loads(res.fixture.entries[1].result_text)
    assert nested_deep_parsed["apiKey"] == "[REDACTED]"
    assert "[DEPTH_LIMITED]" in nested_deep_parsed["payload"]
    assert "[DEPTH_LIMITED]" in res.fixture.entries[2].result_text
    assert "TOP_SECRET" not in res.fixture.entries[2].result_text
    assert json.loads(res.fixture.entries[3].result_text) == {
        "apiKey": "[REDACTED]",
        "name": "root",
        "self": "[CIRCULAR]",
    }
    for idx in (4, 6):
        assert "CIRC_SECRET" not in res.fixture.entries[idx].result_text
        assert "[CIRCULAR]" in res.fixture.entries[idx].result_text
    assert res.fixture.entries[5].result_text == '["[CIRCULAR]"]'
    # 验证未修改调用方传入的原始循环字典
    assert circular["self"] is circular
    assert circular["apiKey"] == "CIRC_SECRET"

    # 验证 call_item 内联 result 为循环字典时的防护，以及深度预算边界上的内嵌 JSON 字符串
    inline_res = TraceToReplayFixtureBuilder(redact_output_keys=("api_key",)).build_from_trajectories(
        [[{"role": "assistant", "tool_calls": [{"name": "inline_call", "result": circular}]}]]
    )
    assert inline_res.recorded_calls == 1
    assert "CIRC_SECRET" not in inline_res.fixture.entries[0].result_text
    assert "[CIRCULAR]" in inline_res.fixture.entries[0].result_text

    assert (
        _redact_json_value(
            '{"apiKey": "DEEP_SECRET"}',
            frozenset({"api_key"}),
            "[REDACTED]",
            depth=32,
            max_depth=32,
        )
        == "[DEPTH_LIMITED]"
    )


def test_builder_json_loads_recursion_error_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from tidaltolabs.agent_core.checkpoint.replay_builder import _redact_json_value

    def _boom(_text: str) -> Any:
        raise RecursionError("max recursion depth exceeded")

    monkeypatch.setattr(json, "loads", _boom)

    assert (
        _redact_json_value('{"apiKey": "SECRET"}', frozenset({"api_key"}), "[REDACTED]")
        == "[DEPTH_LIMITED]"
    )
    res = TraceToReplayFixtureBuilder(redact_output_keys=("api_key",)).build_from_trajectories(
        [[{"tool_name": "deep", "args": {}, "observation": '{"apiKey": "SECRET"}'}]]
    )
    assert res.fixture.entries[0].result_text == "[DEPTH_LIMITED]"


def test_builder_no_redact_keys_preserves_valid_json_whitespace() -> None:
    raw = '{ "b": 2, "a": 1 }'
    res = TraceToReplayFixtureBuilder().build_from_trajectories(
        [[{"tool_name": "read_raw", "args": {}, "observation": raw}]]
    )
    assert res.fixture.entries[0].result_text == raw


def test_builder_handles_nested_results_and_explicit_digest() -> None:
    res = TraceToReplayFixtureBuilder(allowed_tools=("read_doc",)).build_from_trajectories(
        [
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "read_doc", "arguments": '{"id":"1"}'}},
                        {"id": "c2", "function": {"name": "read_doc", "arguments": '{"id":"2"}'}},
                        {"id": "c3", "function": {"name": "read_doc", "arguments": '{"id":"3"}'}},
                    ],
                    "tool_results": [
                        {"content": "inline-ok"},
                        {"content": None},
                        "plain-inline",
                    ],
                },
                {"role": "tool", "tool_call_id": "orphan", "name": "read_doc", "content": None},
                {"tool_name": "read_doc", "args_digest": "deadbeef" * 8, "observation": "by-digest"},
                {"role": "assistant", "tool_calls": [{"id": "c4", "function": {"name": "read_doc"}}]},
                {"role": "tool", "tool_call_id": "c4", "content": None},
                {"role": "user", "content": "ignored"},
            ]
        ]
    )
    assert res.recorded_calls == 3
    assert dict(res.skipped_reasons) == {"missing_result": 3}
    assert res.fixture.entries[0].result_text == "inline-ok"
    assert res.fixture.entries[1].result_text == "plain-inline"
    assert res.fixture.entries[2].args_digest == "deadbeef" * 8


def test_builder_validation_errors() -> None:
    with pytest.raises(ValueError, match="not a string"):
        TraceToReplayFixtureBuilder(allowed_tools="read_doc")
    with pytest.raises(ValueError, match="not a string"):
        TraceToReplayFixtureBuilder(allowed_tools=b"read_doc")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strings"):
        TraceToReplayFixtureBuilder(allowed_tools=[123])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="not a string"):
        TraceToReplayFixtureBuilder(redact_output_keys="apiKey")
    with pytest.raises(ValueError, match="max_output_chars"):
        TraceToReplayFixtureBuilder(max_output_chars=0)
    with pytest.raises(ValueError, match="max_output_chars"):
        TraceToReplayFixtureBuilder(max_output_chars=True)
    with pytest.raises(ValueError, match="redaction_placeholder"):
        TraceToReplayFixtureBuilder(redaction_placeholder="")

    builder = TraceToReplayFixtureBuilder()
    with pytest.raises(ValueError, match="trajectories must be a sequence"):
        builder.build_from_trajectories("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="trajectory must be a sequence"):
        builder.build_from_trajectories(["bad"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="must be mappings"):
        builder.build_from_trajectories([["bad"]])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="cases must be a sequence"):
        builder.build_from_cases("bad")
    with pytest.raises(ValueError, match="missing 'trajectory' key"):
        builder.build_from_cases([{"id": "c1"}])
    with pytest.raises(ValueError, match=r"\.trajectory attribute"):
        builder.build_from_cases([object()])
    with pytest.raises(ValueError, match="must be a sequence of mappings"):
        builder.build_from_cases([{"trajectory": "bad"}])


async def test_builder_integrates_with_replay_interceptor_fail_closed() -> None:
    real_calls: list[str] = []

    @local_tool(
        name="read_metric",
        description="read metric",
        parameters_schema={"type": "object", "properties": {"id": {"type": "string"}}},
        risk_level=ToolRiskLevel.READ,
    )
    async def _read_metric(args: dict[str, Any], ctx: Any) -> ToolResult:
        _ = ctx
        real_calls.append(str(args.get("id")))
        return ToolResult(ok=True, text=f"LIVE:{args.get('id')}")

    built = TraceToReplayFixtureBuilder(
        allowed_tools=("read_metric",),
        ignore_arg_keys=("trace_id",),
        redact_output_keys=("api_key", "raw_token"),
    ).build_from_trajectories(
        [
            [
                {
                    "tool_name": "read_metric",
                    "args": {"id": "m1", "trace_id": "prod-trace-1"},
                    "observation": json.dumps(
                        {
                            "value": 42,
                            "apiKey": "live-secret",
                            "nested_json": json.dumps({"raw-token": "live-nested-secret"}),
                        }
                    ),
                },
                {
                    "tool_name": "write_metric",
                    "args": {"id": "m2"},
                    "observation": "should-be-skipped",
                },
            ]
        ]
    )

    interceptor = ToolRecordReplayInterceptor(built.fixture, on_miss="fail_closed")
    router = ScriptedLlmRouter(
        chat_replies=[
            ScriptedReply(
                tool_calls=(
                    ToolCall(id="hit1", name="read_metric", arguments={"id": "m1", "trace_id": "eval-trace"}),
                    ToolCall(id="miss1", name="read_metric", arguments={"id": "unknown"}),
                ),
                usage=TokenUsage(prompt_tokens=8, completion_tokens=4, total_tokens=12),
            ),
            ScriptedReply(
                content="done",
                usage=TokenUsage(prompt_tokens=6, completion_tokens=3, total_tokens=9),
            ),
        ]
    )
    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="default", system_prompt="replay", risk_policy=StandardRiskPolicy()))
    app.register_tool(_read_metric)
    app.register_hook(interceptor)

    frames = await collect_turn_frames(app.run_turn(TurnInput(message="go", mode="default")))
    assert frames[-1].event == "done"
    assert real_calls == []
    assert interceptor.hits == 1
    assert interceptor.misses == 1
    assert built.recorded_calls == 1
    assert dict(built.skipped_reasons) == {"disallowed_tool": 1}

    step_ends = {
        f.payload.model_dump(by_alias=True)["toolCallId"]: f.payload.model_dump(by_alias=True)
        for f in frames
        if f.event == "step_end"
    }
    assert step_ends["hit1"]["status"] == "cached"
    assert step_ends["hit1"]["resultSummary"]["replayed"] is True
    assert step_ends["miss1"]["status"] == "blocked"
    assert step_ends["miss1"]["errorCode"] == "REPLAY_FIXTURE_MISS"
    assert "live-secret" not in json.dumps(built.fixture.to_dict())
    assert "live-nested-secret" not in json.dumps(built.fixture.to_dict())
    assert "[REDACTED]" in built.fixture.entries[0].result_text
