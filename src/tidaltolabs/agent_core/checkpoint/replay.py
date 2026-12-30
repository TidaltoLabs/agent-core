"""离线确定性工具录播回放模块（支持轨迹加载、同参 FIFO 与 Fail-Closed 未命中熔断）。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from tidaltolabs.agent_core.checkpoint.bundle import canonical_json_dumps
from tidaltolabs.agent_core.context import (
    AgentContext,
    ToolCallRequest,
    freeze_json_value,
    thaw_json_value,
)
from tidaltolabs.agent_core.hooks.contracts import (
    BeforeToolVerdict,
    FailurePolicy,
    ToolProceed,
    ToolShortCircuitErr,
    ToolShortCircuitOk,
)
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.tools import ToolSpec

ReplayMissPolicy = Literal["fail_closed", "shadow_stub", "passthrough"]
ReplayMatcher = Callable[["ToolReplayEntry", str, Mapping[str, Any]], bool]

_VALID_MISS_POLICIES: frozenset[str] = frozenset({"fail_closed", "shadow_stub", "passthrough"})
_TOOL_NAME_KEYS: tuple[str, ...] = ("tool_name", "name", "tool")
_ARGS_KEYS: tuple[str, ...] = ("arguments", "args", "input")
_RESULT_KEYS: tuple[str, ...] = ("result_text", "observation", "result", "output", "content")


def _normalize_ignore_keys(ignore_keys: Iterable[str]) -> frozenset[str]:
    """将忽略键集合规范化为不可变 `frozenset[str]`，拒绝裸字符串误拆分。"""
    if isinstance(ignore_keys, (str, bytes)):
        raise ValueError("ignore_keys must be an iterable of key names, not a string")
    result: set[str] = set()
    for key in ignore_keys:
        if not isinstance(key, str):
            raise ValueError(f"ignore_keys entries must be strings, got {type(key).__name__}")
        cleaned = key.strip()
        if cleaned:
            result.add(cleaned)
    return frozenset(result)


def _strip_ignored_keys(value: Any, ignore_keys: frozenset[str]) -> Any:
    """递归移除字典中的无害动态键（如 `request_id`/`timestamp`），保证摘要确定性。"""
    if isinstance(value, Mapping):
        return {
            str(k): _strip_ignored_keys(v, ignore_keys)
            for k, v in value.items()
            if str(k) not in ignore_keys
        }
    if isinstance(value, (list, tuple)):
        return [_strip_ignored_keys(item, ignore_keys) for item in value]
    return value


def _coerce_args_dict(raw_args: Any) -> dict[str, Any]:
    """将各种形态的工具参数统一归一为字典。"""
    if raw_args is None:
        return {}
    if isinstance(raw_args, Mapping):
        return {str(k): thaw_json_value(v) for k, v in raw_args.items()}
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {"_raw": raw_args}
        if isinstance(parsed, dict):
            return parsed
        return {"_value": parsed}
    return {"_raw": str(raw_args)}


def _coerce_result_text(raw_result: Any) -> str:
    """将轨迹中的观测输出统一转为确定性字符串。"""
    if raw_result is None:
        return ""
    if isinstance(raw_result, str):
        return raw_result
    try:
        return canonical_json_dumps(raw_result)
    except ValueError:
        return json.dumps(raw_result, ensure_ascii=False, sort_keys=True, default=str)


def _pick_first_present(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> tuple[bool, Any]:
    for key in keys:
        if key in mapping:
            return True, mapping[key]
    return False, None


@dataclass(frozen=True, kw_only=True)
class ToolReplayEntry:
    """单条不可变工具录播回放条目。"""

    tool_name: str
    args_digest: str
    result_text: str
    ok: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.tool_name, str) or not self.tool_name.strip():
            raise ValueError("ToolReplayEntry.tool_name must be a non-empty string")
        object.__setattr__(self, "tool_name", self.tool_name.strip())
        if not isinstance(self.args_digest, str) or not self.args_digest.strip():
            raise ValueError("ToolReplayEntry.args_digest must be a non-empty string")
        object.__setattr__(self, "args_digest", self.args_digest.strip())
        if not isinstance(self.result_text, str):
            raise ValueError("ToolReplayEntry.result_text must be a string")
        if not isinstance(self.ok, bool):
            raise ValueError("ToolReplayEntry.ok must be a boolean")
        if not isinstance(self.metadata, Mapping):
            raise ValueError("ToolReplayEntry.metadata must be a mapping")
        object.__setattr__(self, "metadata", freeze_json_value(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的条目字典。"""
        return {
            "tool_name": self.tool_name,
            "args_digest": self.args_digest,
            "result_text": self.result_text,
            "ok": self.ok,
            "metadata": thaw_json_value(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolReplayEntry:
        """从字典反序列化 `ToolReplayEntry`。"""
        if not isinstance(data, Mapping):
            raise ValueError("ToolReplayEntry data must be a mapping")
        metadata = data.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ValueError("ToolReplayEntry.metadata must be a mapping")
        return cls(
            tool_name=str(data.get("tool_name", "")),
            args_digest=str(data.get("args_digest", "")),
            result_text=str(data.get("result_text", "")),
            ok=data.get("ok", True),
            metadata=metadata,
        )


def _extract_trajectory_items(
    trajectory: Sequence[Mapping[str, Any]],
) -> list[tuple[str, dict[str, Any] | None, str | None, str, bool, dict[str, Any]]]:
    """兼容扁平调用记录、嵌套 `tool_calls` 与消息序列，提取标准回放元组。"""
    extracted: list[tuple[str, dict[str, Any] | None, str | None, str, bool, dict[str, Any]]] = []
    # 用于配对 OpenAI 风格的 assistant.tool_calls 与后续 role=tool 响应消息
    pending_by_call_id: dict[str, tuple[str, dict[str, Any], dict[str, Any]]] = {}

    for step in trajectory:
        if not isinstance(step, Mapping):
            raise ValueError(f"Trajectory items must be mappings, got {type(step).__name__}")

        role = str(step.get("role", "")).strip().lower()
        nested_calls = step.get("tool_calls")
        if isinstance(nested_calls, (list, tuple)) and nested_calls:
            nested_results = step.get("tool_results")
            for idx, call_item in enumerate(nested_calls):
                if not isinstance(call_item, Mapping):
                    continue
                fn_block = call_item.get("function") if isinstance(call_item.get("function"), Mapping) else None
                source = fn_block if fn_block is not None else call_item
                found_name, raw_name = _pick_first_present(source, _TOOL_NAME_KEYS)
                if not found_name or not str(raw_name).strip():
                    continue
                tool_name = str(raw_name).strip()
                _, raw_args = _pick_first_present(source, _ARGS_KEYS)
                args_dict = _coerce_args_dict(raw_args)
                call_id = str(call_item.get("id") or call_item.get("call_id") or "").strip()

                found_res, raw_res = _pick_first_present(call_item, _RESULT_KEYS)
                if not found_res and isinstance(nested_results, (list, tuple)) and idx < len(nested_results):
                    res_item = nested_results[idx]
                    if isinstance(res_item, Mapping):
                        found_res, raw_res = _pick_first_present(res_item, _RESULT_KEYS)
                        ok_val = res_item.get("ok")
                        is_err = res_item.get("is_error")
                    else:
                        found_res, raw_res = True, res_item
                        ok_val, is_err = None, None
                else:
                    ok_val = call_item.get("ok")
                    is_err = call_item.get("is_error")

                meta: dict[str, Any] = {}
                if call_id:
                    meta["call_id"] = call_id
                if isinstance(call_item.get("metadata"), Mapping):
                    meta.update(dict(call_item["metadata"]))

                if found_res:
                    eff_ok = bool(ok_val) if isinstance(ok_val, bool) else not bool(is_err)
                    extracted.append(
                        (tool_name, args_dict, None, _coerce_result_text(raw_res), eff_ok, meta)
                    )
                elif call_id:
                    pending_by_call_id[call_id] = (tool_name, args_dict, meta)
            continue

        # 处理 role=tool 的响应消息，与之前的 assistant.tool_calls 配对
        if role == "tool":
            call_id = str(step.get("tool_call_id") or step.get("call_id") or "").strip()
            paired = pending_by_call_id.pop(call_id, None) if call_id else None
            if paired is not None:
                tool_name, args_dict, base_meta = paired
                _, raw_res = _pick_first_present(step, _RESULT_KEYS)
                ok_val = step.get("ok")
                is_err = step.get("is_error")
                eff_ok = bool(ok_val) if isinstance(ok_val, bool) else not bool(is_err)
                meta = dict(base_meta)
                if isinstance(step.get("metadata"), Mapping):
                    meta.update(dict(step["metadata"]))
                extracted.append(
                    (tool_name, args_dict, None, _coerce_result_text(raw_res), eff_ok, meta)
                )
                continue

        # 标准扁平工具调用记录
        found_name, raw_name = _pick_first_present(step, _TOOL_NAME_KEYS)
        if not found_name or not str(raw_name).strip():
            continue
        tool_name = str(raw_name).strip()
        found_args, raw_args = _pick_first_present(step, _ARGS_KEYS)
        raw_digest = step.get("args_digest")
        if found_args:
            args_dict_opt: dict[str, Any] | None = _coerce_args_dict(raw_args)
            explicit_digest: str | None = None
        elif isinstance(raw_digest, str) and raw_digest.strip():
            args_dict_opt = None
            explicit_digest = raw_digest.strip()
        else:
            args_dict_opt = {}
            explicit_digest = None

        _, raw_res = _pick_first_present(step, _RESULT_KEYS)
        ok_val = step.get("ok")
        is_err = step.get("is_error")
        eff_ok = bool(ok_val) if isinstance(ok_val, bool) else not bool(is_err)
        meta = dict(step["metadata"]) if isinstance(step.get("metadata"), Mapping) else {}
        if "error_code" in step and "error_code" not in meta:
            meta["error_code"] = step["error_code"]
        extracted.append(
            (tool_name, args_dict_opt, explicit_digest, _coerce_result_text(raw_res), eff_ok, meta)
        )

    return extracted


class ToolReplayFixture:
    """确定性工具回放夹具：按 `(tool_name, args_digest)` 精确 FIFO 消费，并支持可选 matcher。"""

    def __init__(
        self,
        entries: Iterable[ToolReplayEntry],
        *,
        ignore_keys: Iterable[str] = (),
        raw_args: Sequence[Mapping[str, Any] | None] | None = None,
    ) -> None:
        self._ignore_keys: frozenset[str] = _normalize_ignore_keys(ignore_keys)
        self._entries: tuple[ToolReplayEntry, ...] = tuple(entries)
        if raw_args is not None and len(raw_args) != len(self._entries):
            raise ValueError("raw_args length must match entries length")
        # 递归冻结 raw_args，避免外部修改嵌套容器或 clone() 共享引用时污染回放匹配
        self._raw_args: tuple[Mapping[str, Any] | None, ...] = (
            tuple(freeze_json_value(a) if isinstance(a, Mapping) else None for a in raw_args)
            if raw_args is not None
            else (None,) * len(self._entries)
        )
        self._by_key: dict[tuple[str, str], list[int]] = {}
        for idx, entry in enumerate(self._entries):
            key = (entry.tool_name, entry.args_digest)
            self._by_key.setdefault(key, []).append(idx)
        self._consumed: set[int] = set()

    @property
    def entries(self) -> tuple[ToolReplayEntry, ...]:
        """只读返回全部回放条目。"""
        return self._entries

    @property
    def ignore_keys(self) -> frozenset[str]:
        """返回夹具默认忽略的动态参数键集合。"""
        return self._ignore_keys

    def reset(self) -> None:
        """重置消费游标，允许在隔离回归回合中重新按序回放。"""
        self._consumed.clear()

    def clone(self) -> ToolReplayFixture:
        """克隆独立消费游标的新夹具实例，共享不可变条目与索引以防止双维探针 FIFO 串扰。"""
        cloned: ToolReplayFixture = object.__new__(type(self))
        cloned._ignore_keys = self._ignore_keys
        cloned._entries = self._entries
        cloned._raw_args = self._raw_args
        cloned._by_key = self._by_key
        cloned._consumed = set()
        return cloned

    @staticmethod
    def canonical_args_digest(
        tool_name: str,
        args: Mapping[str, Any] | None,
        *,
        ignore_keys: Iterable[str] = (),
    ) -> str:
        """基于规范化 JSON（剔除 `ignore_keys` 后按键排序）计算 SHA-256 摘要。"""
        norm_ignore = _normalize_ignore_keys(ignore_keys)
        norm_args = _coerce_args_dict(args)
        filtered = _strip_ignored_keys(norm_args, norm_ignore) if norm_ignore else norm_args
        payload = {"tool": tool_name.strip(), "args": filtered}
        return hashlib.sha256(canonical_json_dumps(payload).encode("utf-8")).hexdigest()

    @classmethod
    def from_entries(
        cls,
        entries: Iterable[ToolReplayEntry],
        *,
        ignore_keys: Iterable[str] = (),
    ) -> ToolReplayFixture:
        """从不可变 `ToolReplayEntry` 序列构造回放夹具。"""
        return cls(entries, ignore_keys=ignore_keys)

    @classmethod
    def from_trajectory(
        cls,
        trajectory: Sequence[Mapping[str, Any]],
        *,
        ignore_keys: Iterable[str] = (),
    ) -> ToolReplayFixture:
        """从脱敏轨迹记录列表构造回放夹具，兼容常见扁平/嵌套 `tool_calls` 结构。"""
        if not isinstance(trajectory, Sequence) or isinstance(trajectory, (str, bytes)):
            raise ValueError("trajectory must be a sequence of mappings")
        norm_ignore = _normalize_ignore_keys(ignore_keys)
        entries: list[ToolReplayEntry] = []
        raw_args_list: list[Mapping[str, Any] | None] = []
        for tool_name, args_dict, explicit_digest, result_text, ok_val, meta in _extract_trajectory_items(
            trajectory
        ):
            if explicit_digest is not None:
                digest = explicit_digest
            else:
                digest = cls.canonical_args_digest(
                    tool_name, args_dict or {}, ignore_keys=norm_ignore
                )
            entries.append(
                ToolReplayEntry(
                    tool_name=tool_name,
                    args_digest=digest,
                    result_text=result_text,
                    ok=ok_val,
                    metadata=meta,
                )
            )
            raw_args_list.append(args_dict)
        return cls(entries, ignore_keys=norm_ignore, raw_args=raw_args_list)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        ignore_keys: Iterable[str] = (),
    ) -> ToolReplayFixture:
        """从字典反序列化回放夹具（同时合并文件内与调用方提供的 `ignore_keys`）。"""
        if not isinstance(data, Mapping):
            raise ValueError("ToolReplayFixture data must be a mapping")
        file_ignore = data.get("ignore_keys", ())
        merged_ignore = _normalize_ignore_keys(file_ignore) | _normalize_ignore_keys(ignore_keys)
        raw_entries = data.get("entries", ())
        if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, (str, bytes)):
            raise ValueError("ToolReplayFixture.entries must be a sequence")
        entries: list[ToolReplayEntry] = []
        raw_args_list: list[Mapping[str, Any] | None] = []
        for item in raw_entries:
            if not isinstance(item, Mapping):
                raise ValueError("Each fixture entry must be a mapping")
            entry = ToolReplayEntry.from_dict(item)
            raw_arg = item.get("raw_args")
            entries.append(entry)
            raw_args_list.append(raw_arg if isinstance(raw_arg, Mapping) else None)
        return cls(entries, ignore_keys=merged_ignore, raw_args=raw_args_list)

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的回放夹具字典。"""
        serialized: list[dict[str, Any]] = []
        for idx, entry in enumerate(self._entries):
            item = entry.to_dict()
            if self._raw_args[idx] is not None:
                item["raw_args"] = thaw_json_value(self._raw_args[idx])
            serialized.append(item)
        return {
            "ignore_keys": sorted(self._ignore_keys),
            "entries": serialized,
        }

    @classmethod
    def from_json_file(
        cls,
        path: str | Path,
        *,
        ignore_keys: Iterable[str] = (),
    ) -> ToolReplayFixture:
        """从 JSON 文件加载回放夹具；顶层为对象按 fixture 解析，为数组按轨迹解析。"""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, Mapping):
            if "entries" in raw:
                return cls.from_dict(raw, ignore_keys=ignore_keys)
            return cls.from_trajectory([raw], ignore_keys=ignore_keys)
        if isinstance(raw, list):
            return cls.from_trajectory(raw, ignore_keys=ignore_keys)
        raise ValueError(f"Unsupported replay fixture JSON root type: {type(raw).__name__}")

    def lookup(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None,
        *,
        ignore_keys: Iterable[str] = (),
        matcher: ReplayMatcher | None = None,
    ) -> ToolReplayEntry | None:
        """优先按 `(tool_name, args_digest)` FIFO 匹配未消费条目，未命中时回落可选 `matcher`。"""
        clean_name = tool_name.strip()
        norm_args = _coerce_args_dict(args)
        eff_ignore = self._ignore_keys | _normalize_ignore_keys(ignore_keys)
        digest = self.canonical_args_digest(clean_name, norm_args, ignore_keys=eff_ignore)

        # 1. 快速路径：按预计算摘要索引 FIFO 查找
        for idx in self._by_key.get((clean_name, digest), ()):
            if idx not in self._consumed:
                self._consumed.add(idx)
                return self._entries[idx]

        # 2. 若调用方追加了额外 ignore_keys 且条目保留了原始参数，按合并后忽略键重算匹配
        if eff_ignore != self._ignore_keys:
            for idx, entry in enumerate(self._entries):
                if idx in self._consumed or entry.tool_name != clean_name:
                    continue
                saved_args = self._raw_args[idx]
                if saved_args is None:
                    continue
                recomputed = self.canonical_args_digest(
                    clean_name, saved_args, ignore_keys=eff_ignore
                )
                if recomputed == digest:
                    self._consumed.add(idx)
                    return entry

        # 3. 可选自定义匹配函数兜底（按条目顺序 FIFO 消费）
        if matcher is not None:
            for idx, entry in enumerate(self._entries):
                if idx in self._consumed:
                    continue
                if matcher(entry, clean_name, norm_args):
                    self._consumed.add(idx)
                    return entry

        return None


class ToolRecordReplayInterceptor:
    """离线确定性工具录播回放拦截器（`order=1`, `failure_policy="fail_closed"`）。

    命中夹具时直接短路返回录制观测，绝不调用真实 `spec.handler`；
    未命中时按 `on_miss` 执行 Fail-Closed 错误阻断、确定性影子桩或显式受控透传。
    """

    def __init__(
        self,
        fixture: ToolReplayFixture,
        *,
        on_miss: ReplayMissPolicy = "fail_closed",
        ignore_keys: Iterable[str] = (),
        matcher: ReplayMatcher | None = None,
        mock_miss_prefix: str = "[REPLAY_FIXTURE_MISS]",
        order: int = 1,
        failure_policy: FailurePolicy = "fail_closed",
    ) -> None:
        if not isinstance(fixture, ToolReplayFixture):
            raise ValueError("fixture must be a ToolReplayFixture instance")
        if on_miss not in _VALID_MISS_POLICIES:
            raise ValueError(
                f"on_miss must be one of {sorted(_VALID_MISS_POLICIES)}, got {on_miss!r}"
            )
        if isinstance(order, bool) or order != 1:
            raise ValueError(f"ToolRecordReplayInterceptor requires order=1, got {order!r}")
        if failure_policy != "fail_closed":
            raise ValueError(
                "ToolRecordReplayInterceptor requires failure_policy='fail_closed', "
                f"got {failure_policy!r}"
            )
        self.order: int = 1
        self.failure_policy: FailurePolicy = "fail_closed"
        self._fixture: ToolReplayFixture = fixture
        self._on_miss: ReplayMissPolicy = on_miss
        self._ignore_keys: frozenset[str] = _normalize_ignore_keys(ignore_keys)
        self._matcher: ReplayMatcher | None = matcher
        self._mock_miss_prefix: str = mock_miss_prefix
        self._hits: int = 0
        self._misses: int = 0
        self._missed_tools: list[str] = []

    @property
    def hits(self) -> int:
        """已成功命中夹具并回放的调用次数。"""
        return self._hits

    @property
    def misses(self) -> int:
        """未命中夹具的调用次数。"""
        return self._misses

    @property
    def missed_tools(self) -> tuple[str, ...]:
        """按发生顺序返回未命中夹具的工具名。"""
        return tuple(self._missed_tools)

    def reset_stats(self) -> None:
        """清空命中/未命中统计（不改变夹具消费状态）。"""
        self._hits = 0
        self._misses = 0
        self._missed_tools.clear()

    def stats_dict(self) -> dict[str, Any]:
        """导出只读离线录播回放命中统计字典（不含参数或返回值原文）。"""
        return {
            "hits": self._hits,
            "misses": self._misses,
            "missed_tools": list(self._missed_tools),
        }

    async def before_tool(
        self,
        call: ToolCallRequest,
        spec: ToolSpec | None,
        mode: ModeSpec,
        ctx: AgentContext,
    ) -> BeforeToolVerdict:
        """查询录播夹具；命中则短路返回录制结果，未命中按 `on_miss` 确定性处置。"""
        _ = (spec, mode, ctx)
        eff_ignore = self._fixture.ignore_keys | self._ignore_keys
        digest = self._fixture.canonical_args_digest(
            call.name, call.arguments, ignore_keys=eff_ignore
        )
        entry = self._fixture.lookup(
            call.name,
            call.arguments,
            ignore_keys=self._ignore_keys,
            matcher=self._matcher,
        )
        if entry is not None:
            self._hits += 1
            if entry.ok:
                return ToolShortCircuitOk(
                    observation=entry.result_text,
                    summary={
                        "replayed": True,
                        "tool_name": call.name,
                        "args_digest": digest,
                    },
                )
            error_code = str(entry.metadata.get("error_code") or "REPLAYED_TOOL_ERROR")
            return ToolShortCircuitErr(
                error_code=error_code,
                hint=entry.result_text,
            )

        self._misses += 1
        self._missed_tools.append(call.name)

        if self._on_miss == "fail_closed":
            # 选用 ToolShortCircuitErr 对齐 tool_batch.py 的 ok=False / status="blocked" 契约
            return ToolShortCircuitErr(
                error_code="REPLAY_FIXTURE_MISS",
                hint=f"{self._mock_miss_prefix} tool={call.name} digest={digest}",
            )
        if self._on_miss == "shadow_stub":
            return ToolShortCircuitOk(
                observation=(
                    f"{self._mock_miss_prefix} tool={call.name} digest={digest} "
                    "(shadow stub; no real side effect executed)"
                ),
                summary={
                    "replayed": False,
                    "miss": True,
                    "shadow_stub": True,
                    "tool_name": call.name,
                    "args_digest": digest,
                },
            )
        return ToolProceed()


__all__ = [
    "ReplayMatcher",
    "ReplayMissPolicy",
    "ToolRecordReplayInterceptor",
    "ToolReplayEntry",
    "ToolReplayFixture",
]
