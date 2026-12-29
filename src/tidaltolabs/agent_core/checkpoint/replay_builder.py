"""生产脱敏轨迹到 `ToolReplayFixture` 的确定性录播夹具构建器。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from tidaltolabs.agent_core.checkpoint.bundle import (
    _normalize_key_name,
    canonical_json_dumps,
)
from tidaltolabs.agent_core.checkpoint.replay import (
    _RESULT_KEYS,
    _TOOL_NAME_KEYS,
    ToolReplayEntry,
    ToolReplayFixture,
    _extract_trajectory_items,
    _normalize_ignore_keys,
    _pick_first_present,
    _strip_ignored_keys,
)

_TRUNCATED_SUFFIX = "...[TRUNCATED]"
_DEPTH_LIMITED_MARKER = "[DEPTH_LIMITED]"
_CIRCULAR_MARKER = "[CIRCULAR]"
_MAX_REDACT_DEPTH = 32
_REASON_DISALLOWED_TOOL = "disallowed_tool"
_REASON_MISSING_RESULT = "missing_result"


def _rollback_cut_for_markers(text: str, cut: int, markers: tuple[str, ...]) -> int:
    """将截断位置向前迭代回退，避免把脱敏占位符或安全哨兵截断为半截。"""
    # 去重并忽略空串及单字符哨兵（单字符不存在跨界劈断）
    active_markers = tuple(dict.fromkeys(marker for marker in markers if len(marker) > 1))
    text_len = len(text)
    if not active_markers or cut <= 0 or cut >= text_len:
        return max(0, min(cut, text_len))

    current = cut
    while current > 0:
        min_pos: int | None = None
        for marker in active_markers:
            marker_len = len(marker)
            start = max(0, current - marker_len + 1)
            end = min(text_len, current + marker_len - 1)
            pos = text.find(marker, start, end)
            if pos != -1 and pos < current < pos + marker_len:
                if min_pos is None or pos < min_pos:
                    min_pos = pos
        if min_pos is None:
            break
        current = min_pos
    return current


def _normalize_string_set(values: Iterable[str], *, param_name: str) -> frozenset[str]:
    """规范化字符串集合，拒绝裸 `str`/`bytes` 与非字符串元素。"""
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{param_name} must be an iterable of strings, not a string")
    result: set[str] = set()
    for item in values:
        if not isinstance(item, str):
            raise ValueError(f"{param_name} entries must be strings, got {type(item).__name__}")
        cleaned = item.strip()
        if cleaned:
            result.add(cleaned)
    return frozenset(result)


def _normalize_redact_keys(redact_keys: Iterable[str]) -> frozenset[str]:
    """将脱敏键名按大小写不敏感 + camel/Pascal/kebab/snake 规则归一化。"""
    raw_set = _normalize_string_set(redact_keys, param_name="redact_output_keys")
    return frozenset(norm for key in raw_set if (norm := _normalize_key_name(key)))


def _dump_redacted_json(data: Any) -> str:
    """优先使用规范化 JSON 序列化，遇到 NaN/Inf 等非标准值时回退紧凑 JSON。"""
    try:
        return canonical_json_dumps(data)
    except ValueError:
        return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _redact_json_value_with_flag(
    value: Any,
    redact_keys: frozenset[str],
    placeholder: str,
    *,
    depth: int,
    max_depth: int,
    seen: set[int],
) -> tuple[Any, bool]:
    """递归遍历 JSON 对象/数组及嵌套 JSON 字符串，返回 `(脱敏结果, 是否发生重写)`。"""
    if isinstance(value, Mapping):
        if depth >= max_depth:
            return _DEPTH_LIMITED_MARKER, True
        obj_id = id(value)
        if obj_id in seen:
            return _CIRCULAR_MARKER, True
        seen.add(obj_id)
        try:
            sanitized: dict[str, Any] = {}
            changed = False
            for raw_key, child in value.items():
                key_str = str(raw_key)
                if redact_keys and _normalize_key_name(key_str) in redact_keys:
                    sanitized[key_str] = placeholder
                    changed = True
                else:
                    new_child, child_changed = _redact_json_value_with_flag(
                        child,
                        redact_keys,
                        placeholder,
                        depth=depth + 1,
                        max_depth=max_depth,
                        seen=seen,
                    )
                    sanitized[key_str] = new_child
                    if child_changed:
                        changed = True
            return sanitized, changed
        finally:
            seen.remove(obj_id)

    if isinstance(value, (list, tuple)):
        if depth >= max_depth:
            return _DEPTH_LIMITED_MARKER, True
        obj_id = id(value)
        if obj_id in seen:
            return _CIRCULAR_MARKER, True
        seen.add(obj_id)
        try:
            items: list[Any] = []
            # 序列中的 tuple 统一规整为 list，避免与 JSON 数组语义偏离
            changed = isinstance(value, tuple)
            for item in value:
                new_item, item_changed = _redact_json_value_with_flag(
                    item,
                    redact_keys,
                    placeholder,
                    depth=depth + 1,
                    max_depth=max_depth,
                    seen=seen,
                )
                items.append(new_item)
                if item_changed:
                    changed = True
            return items, changed
        finally:
            seen.remove(obj_id)

    if isinstance(value, str) and redact_keys:
        stripped = value.strip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
            except RecursionError:
                return _DEPTH_LIMITED_MARKER, True
            except json.JSONDecodeError:
                return value, False
            if isinstance(parsed, (dict, list)):
                if depth >= max_depth:
                    return _DEPTH_LIMITED_MARKER, True
                redacted, nested_changed = _redact_json_value_with_flag(
                    parsed,
                    redact_keys,
                    placeholder,
                    depth=depth + 1,
                    max_depth=max_depth,
                    seen=seen,
                )
                if not nested_changed:
                    return value, False
                return _dump_redacted_json(redacted), True

    return value, False


def _redact_json_value(
    value: Any,
    redact_keys: frozenset[str],
    placeholder: str,
    depth: int = 0,
    max_depth: int = _MAX_REDACT_DEPTH,
    seen: set[int] | None = None,
) -> Any:
    """递归遍历 JSON 对象/数组及嵌套 JSON 字符串，按归一化键名脱敏并防护深度与循环引用。"""
    active_seen = seen if seen is not None else set()
    redacted, _ = _redact_json_value_with_flag(
        value,
        redact_keys,
        placeholder,
        depth=depth,
        max_depth=max_depth,
        seen=active_seen,
    )
    return redacted


def _pick_first_present_key(
    mapping: Mapping[str, Any],
    keys: tuple[str, ...],
) -> tuple[str | None, Any]:
    for key in keys:
        if key in mapping:
            return key, mapping[key]
    return None, None


def _safe_coerce_container_result(raw_result: Any) -> str:
    """在交由 `_extract_trajectory_items` 序列化前防护深层嵌套与循环引用容器。"""
    safe_value = _redact_json_value(
        raw_result,
        frozenset(),
        "",
        depth=0,
        max_depth=_MAX_REDACT_DEPTH,
    )
    try:
        return canonical_json_dumps(safe_value)
    except ValueError:
        return json.dumps(safe_value, ensure_ascii=False, sort_keys=True, default=str)


def _copy_mapping_with_safe_result(
    mapping: Mapping[str, Any],
    result_key: str | None,
    raw_result: Any,
) -> Mapping[str, Any]:
    if result_key is None or not isinstance(raw_result, (Mapping, list, tuple)):
        return mapping
    rebuilt = dict(mapping)
    rebuilt[result_key] = _safe_coerce_container_result(raw_result)
    return rebuilt


def _filter_missing_results(
    trajectory: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], int]:
    """剔除缺少工具结果的步骤并统计 `missing_result` 数量，其余结构原样交由 `_extract_trajectory_items` 处理。"""
    if not isinstance(trajectory, Sequence) or isinstance(trajectory, (str, bytes)):
        raise ValueError("trajectory must be a sequence of mappings")

    clean_steps: list[Mapping[str, Any]] = []
    # 记录已声明但尚待 role=tool 响应配对的 call_id
    pending_call_ids: set[str] = set()
    missing_count = 0

    for step in trajectory:
        if not isinstance(step, Mapping):
            raise ValueError(f"Trajectory items must be mappings, got {type(step).__name__}")

        role = str(step.get("role", "")).strip().lower()
        nested_calls = step.get("tool_calls")
        if isinstance(nested_calls, (list, tuple)) and nested_calls:
            nested_results = step.get("tool_results")
            valid_calls: list[Any] = []
            valid_results: list[Any] | None = [] if isinstance(nested_results, (list, tuple)) else None
            for idx, call_item in enumerate(nested_calls):
                if not isinstance(call_item, Mapping):
                    continue
                fn_block = call_item.get("function") if isinstance(call_item.get("function"), Mapping) else None
                source = fn_block if fn_block is not None else call_item
                found_name, raw_name = _pick_first_present(source, _TOOL_NAME_KEYS)
                if not found_name or not str(raw_name).strip():
                    continue

                call_id = str(call_item.get("id") or call_item.get("call_id") or "").strip()
                res_key, raw_res = _pick_first_present_key(call_item, _RESULT_KEYS)
                found_res = res_key is not None
                res_item: Any = None
                has_paired_inline_res = False
                if (
                    not found_res
                    and isinstance(nested_results, (list, tuple))
                    and idx < len(nested_results)
                ):
                    res_item = nested_results[idx]
                    has_paired_inline_res = True
                    if isinstance(res_item, Mapping):
                        nested_res_key, raw_res = _pick_first_present_key(res_item, _RESULT_KEYS)
                        found_res = nested_res_key is not None
                        if found_res:
                            res_item = _copy_mapping_with_safe_result(res_item, nested_res_key, raw_res)
                    else:
                        found_res, raw_res = True, res_item
                        if isinstance(res_item, (list, tuple)):
                            res_item = _safe_coerce_container_result(res_item)

                if found_res:
                    if raw_res is None:
                        missing_count += 1
                        continue
                    valid_calls.append(
                        call_item
                        if has_paired_inline_res
                        else _copy_mapping_with_safe_result(call_item, res_key, raw_res)
                    )
                    if valid_results is not None and has_paired_inline_res:
                        valid_results.append(res_item)
                    elif valid_results is not None:
                        valid_results.append(None)
                elif call_id:
                    pending_call_ids.add(call_id)
                    valid_calls.append(call_item)
                    if valid_results is not None:
                        valid_results.append(None)
                else:
                    missing_count += 1

            if valid_calls:
                rebuilt = dict(step)
                rebuilt["tool_calls"] = valid_calls
                if valid_results is not None:
                    rebuilt["tool_results"] = valid_results
                clean_steps.append(rebuilt)
            continue

        if role == "tool":
            call_id = str(step.get("tool_call_id") or step.get("call_id") or "").strip()
            res_key, raw_res = _pick_first_present_key(step, _RESULT_KEYS)
            found_res = res_key is not None
            if call_id and call_id in pending_call_ids:
                pending_call_ids.remove(call_id)
                if not found_res or raw_res is None:
                    missing_count += 1
                    continue
                clean_steps.append(_copy_mapping_with_safe_result(step, res_key, raw_res))
                continue
            # 未配对的 role=tool 若带工具名则按扁平调用记录检查结果是否缺失
            found_name, raw_name = _pick_first_present(step, _TOOL_NAME_KEYS)
            if found_name and str(raw_name).strip():
                if not found_res or raw_res is None:
                    missing_count += 1
                    continue
                clean_steps.append(_copy_mapping_with_safe_result(step, res_key, raw_res))
            continue

        found_name, raw_name = _pick_first_present(step, _TOOL_NAME_KEYS)
        if not found_name or not str(raw_name).strip():
            continue
        res_key, raw_res = _pick_first_present_key(step, _RESULT_KEYS)
        if res_key is None or raw_res is None:
            missing_count += 1
            continue
        clean_steps.append(_copy_mapping_with_safe_result(step, res_key, raw_res))

    missing_count += len(pending_call_ids)
    return clean_steps, missing_count


@dataclass(frozen=True, kw_only=True)
class ReplayFixtureBuildResult:
    """不可变录播夹具构建结果及确定性统计摘要。"""

    fixture: ToolReplayFixture
    sha256: str
    recorded_calls: int
    skipped_calls: int
    unique_tools: tuple[str, ...]
    skipped_reasons: Mapping[str, int]

    def __post_init__(self) -> None:
        if not isinstance(self.fixture, ToolReplayFixture):
            raise ValueError("fixture must be a ToolReplayFixture instance")
        if not isinstance(self.sha256, str) or not self.sha256.strip():
            raise ValueError("sha256 must be a non-empty string")
        if isinstance(self.recorded_calls, bool) or self.recorded_calls < 0:
            raise ValueError("recorded_calls must be a non-negative integer")
        if isinstance(self.skipped_calls, bool) or self.skipped_calls < 0:
            raise ValueError("skipped_calls must be a non-negative integer")
        if not isinstance(self.skipped_reasons, Mapping):
            raise ValueError("skipped_reasons must be a mapping")
        sorted_tools = tuple(sorted({str(name).strip() for name in self.unique_tools if str(name).strip()}))
        frozen_reasons = MappingProxyType(
            {str(k): int(v) for k, v in sorted(self.skipped_reasons.items()) if int(v) > 0}
        )
        object.__setattr__(self, "unique_tools", sorted_tools)
        object.__setattr__(self, "skipped_reasons", frozen_reasons)

    def to_summary_dict(self) -> dict[str, Any]:
        """导出不含原始大输出、可直接嵌入 `eval_report.json` 的统计摘要。"""
        return {
            "sha256": self.sha256,
            "recorded_calls": self.recorded_calls,
            "skipped_calls": self.skipped_calls,
            "unique_tools": list(self.unique_tools),
            "skipped_reasons": dict(self.skipped_reasons),
        }


class TraceToReplayFixtureBuilder:
    """将生产脱敏轨迹转换为确定性、可离线回放的 `ToolReplayFixture`。"""

    def __init__(
        self,
        *,
        allowed_tools: Iterable[str] | None = None,
        ignore_arg_keys: Iterable[str] = (),
        redact_output_keys: Iterable[str] = (),
        max_output_chars: int = 8000,
        redaction_placeholder: str = "[REDACTED]",
    ) -> None:
        self._allowed_tools: frozenset[str] | None = (
            _normalize_string_set(allowed_tools, param_name="allowed_tools")
            if allowed_tools is not None
            else None
        )
        self._ignore_arg_keys: frozenset[str] = _normalize_ignore_keys(ignore_arg_keys)
        self._redact_output_keys: frozenset[str] = _normalize_redact_keys(redact_output_keys)
        if isinstance(max_output_chars, bool) or not isinstance(max_output_chars, int) or max_output_chars < 1:
            raise ValueError(f"max_output_chars must be an integer >= 1, got {max_output_chars!r}")
        if not isinstance(redaction_placeholder, str) or not redaction_placeholder:
            raise ValueError("redaction_placeholder must be a non-empty string")
        self._max_output_chars: int = max_output_chars
        self._redaction_placeholder: str = redaction_placeholder

    def _truncate_output(self, text: str) -> str:
        """按 `max_output_chars` 执行硬上限截断，并回退避开脱敏占位符与安全哨兵。"""
        if len(text) <= self._max_output_chars:
            return text
        markers = tuple(
            dict.fromkeys(
                m
                for m in (self._redaction_placeholder, _DEPTH_LIMITED_MARKER, _CIRCULAR_MARKER)
                if m
            )
        )
        if self._max_output_chars > len(_TRUNCATED_SUFFIX):
            cut = _rollback_cut_for_markers(
                text,
                self._max_output_chars - len(_TRUNCATED_SUFFIX),
                markers,
            )
            return text[:cut] + _TRUNCATED_SUFFIX
        cut = _rollback_cut_for_markers(text, self._max_output_chars, markers)
        return text[:cut]

    def _sanitize_output_text(self, text: str) -> str:
        """若为合法 JSON 对象/数组文本且配置了脱敏键，则递归脱敏并规范序列化后再执行长度截断。"""
        output = text
        if self._redact_output_keys:
            stripped = output.strip()
            if stripped.startswith(("{", "[")):
                parsed: Any = None
                try:
                    parsed = json.loads(stripped)
                except RecursionError:
                    return self._truncate_output(_DEPTH_LIMITED_MARKER)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, (dict, list)):
                    redacted = _redact_json_value(
                        parsed,
                        self._redact_output_keys,
                        self._redaction_placeholder,
                    )
                    output = _dump_redacted_json(redacted)
        return self._truncate_output(output)

    def build_from_trajectories(
        self,
        trajectories: Sequence[Sequence[Mapping[str, Any]]],
    ) -> ReplayFixtureBuildResult:
        """从多条脱敏轨迹构建确定性 `ToolReplayFixture` 及其 SHA-256 指纹与统计摘要。"""
        if not isinstance(trajectories, Sequence) or isinstance(trajectories, (str, bytes)):
            raise ValueError("trajectories must be a sequence of trajectories")

        entries: list[ToolReplayEntry] = []
        raw_args_list: list[Mapping[str, Any] | None] = []
        skipped_reasons: dict[str, int] = {}
        unique_tools: set[str] = set()

        for trajectory in trajectories:
            clean_steps, missing_count = _filter_missing_results(trajectory)
            if missing_count:
                skipped_reasons[_REASON_MISSING_RESULT] = (
                    skipped_reasons.get(_REASON_MISSING_RESULT, 0) + missing_count
                )

            for (
                tool_name,
                args_dict,
                explicit_digest,
                result_text,
                ok_val,
                meta,
            ) in _extract_trajectory_items(clean_steps):
                if self._allowed_tools is not None and tool_name not in self._allowed_tools:
                    skipped_reasons[_REASON_DISALLOWED_TOOL] = (
                        skipped_reasons.get(_REASON_DISALLOWED_TOOL, 0) + 1
                    )
                    continue

                cleaned_args: Mapping[str, Any] | None = None
                if explicit_digest is not None:
                    digest = explicit_digest
                else:
                    base_args = args_dict or {}
                    digest = ToolReplayFixture.canonical_args_digest(
                        tool_name,
                        base_args,
                        ignore_keys=self._ignore_arg_keys,
                    )
                    if args_dict is not None:
                        cleaned_args = (
                            _strip_ignored_keys(args_dict, self._ignore_arg_keys)
                            if self._ignore_arg_keys
                            else dict(args_dict)
                        )

                sanitized_text = self._sanitize_output_text(result_text)
                entries.append(
                    ToolReplayEntry(
                        tool_name=tool_name,
                        args_digest=digest,
                        result_text=sanitized_text,
                        ok=ok_val,
                        metadata=meta,
                    )
                )
                raw_args_list.append(cleaned_args)
                unique_tools.add(tool_name)

        fixture = ToolReplayFixture(
            entries,
            ignore_keys=self._ignore_arg_keys,
            raw_args=raw_args_list,
        )
        canonical_payload = canonical_json_dumps(fixture.to_dict())
        sha256 = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
        skipped_calls = sum(skipped_reasons.values())
        return ReplayFixtureBuildResult(
            fixture=fixture,
            sha256=sha256,
            recorded_calls=len(entries),
            skipped_calls=skipped_calls,
            unique_tools=tuple(sorted(unique_tools)),
            skipped_reasons=skipped_reasons,
        )

    def build_from_cases(self, cases: Sequence[Any]) -> ReplayFixtureBuildResult:
        """从评测用例序列提取轨迹并构建录播夹具（兼容字典 `"trajectory"` 键或 `.trajectory` 属性）。"""
        if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)):
            raise ValueError("cases must be a sequence of case mappings or objects")

        trajectories: list[Sequence[Mapping[str, Any]]] = []
        for idx, case in enumerate(cases):
            if isinstance(case, Mapping):
                if "trajectory" not in case:
                    raise ValueError(f"Case at index {idx} is missing 'trajectory' key")
                raw_traj = case["trajectory"]
            else:
                try:
                    raw_traj = case.trajectory
                except AttributeError as exc:
                    raise ValueError(
                        f"Case at index {idx} must be a mapping with 'trajectory' or expose a .trajectory attribute"
                    ) from exc
            if not isinstance(raw_traj, Sequence) or isinstance(raw_traj, (str, bytes)):
                raise ValueError(f"Case trajectory at index {idx} must be a sequence of mappings")
            trajectories.append(raw_traj)

        return self.build_from_trajectories(trajectories)


__all__ = [
    "ReplayFixtureBuildResult",
    "TraceToReplayFixtureBuilder",
]
