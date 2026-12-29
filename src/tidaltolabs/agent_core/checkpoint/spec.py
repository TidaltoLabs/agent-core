"""声明式 Harness 表面规格（SurfaceSpec）与路径白名单逃逸防护。"""

from __future__ import annotations

import math
import posixpath
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from tidaltolabs.agent_core.policy import ToolRiskLevel

#: 合法标识符字符约束（对齐 agent-runtime：禁止路径分隔符、冒号、空白及逃逸序列）
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
#: Windows 盘符前缀匹配（如 C: 或 D:/foo）
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
#: URI scheme 前缀匹配（如 file:// 或 http://）
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def _has_control_char(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def _validate_non_empty_str(value: str, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    if _has_control_char(value):
        raise ValueError(f"{field_name} contains control character: {value!r}")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    return cleaned


def _validate_safe_identifier(value: str, *, field_name: str) -> str:
    """严格校验安全标识符（对齐 `agent-runtime`，防路径穿越与特殊字符注入）。"""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    if _has_control_char(value):
        raise ValueError(f"{field_name} contains control character: {value!r}")
    if not value or value != value.strip():
        raise ValueError(f"{field_name} must not be empty or contain leading/trailing whitespace")
    if ".." in value or "/" in value or "\\" in value or ":" in value:
        raise ValueError(f"{field_name} contains forbidden path characters: {value!r}")
    if value.endswith(".") or value.lower().endswith(".lock"):
        raise ValueError(f"{field_name} must not end with '.' or '.lock': {value!r}")
    if not _SAFE_ID_RE.fullmatch(value):
        raise ValueError(f"Invalid {field_name}: {value!r}")
    return value


def validate_runtime_key(runtime_key: str) -> str:
    """校验 runtime_key 非空且不包含路径分隔符、冒号或逃逸段。"""
    return _validate_safe_identifier(runtime_key, field_name="runtime_key")


def validate_checkpoint_id(checkpoint_id: str) -> str:
    """校验 checkpoint_id 非空且严格符合安全标识符规范（防路径穿越）。"""
    return _validate_safe_identifier(checkpoint_id, field_name="checkpoint_id")


def _reject_unsafe_path_tokens(raw: str, *, field_name: str) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"{field_name} entries must be strings")
    if _has_control_char(raw):
        raise ValueError(f"{field_name} contains control character: {raw!r}")
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not contain empty paths")
    if "\\" in cleaned:
        raise ValueError(f"{field_name} must use POSIX '/' separators: {raw!r}")
    if _URI_SCHEME_RE.match(cleaned):
        raise ValueError(f"{field_name} must not use URI scheme: {raw!r}")
    if _WINDOWS_DRIVE_RE.match(cleaned):
        raise ValueError(f"{field_name} must not use absolute drive path: {raw!r}")
    if cleaned.startswith("/") or cleaned.startswith("~"):
        raise ValueError(f"{field_name} must be a relative path: {raw!r}")
    segments = cleaned.split("/")
    for seg in segments:
        if seg == "..":
            raise ValueError(f"{field_name} must not contain '..' traversal: {raw!r}")
    return cleaned


def validate_relative_path(path: str, *, field_name: str = "path") -> str:
    """校验并规范化受控相对 POSIX 路径，严格拒绝绝对路径与 `..` 逃逸。"""
    cleaned = _reject_unsafe_path_tokens(path, field_name=field_name)
    normalized = posixpath.normpath(cleaned)
    if normalized in ("", ".", "..") or normalized.startswith("/") or normalized.startswith("../"):
        raise ValueError(f"{field_name} escapes workspace boundary: {path!r}")
    if ".." in normalized.split("/"):
        raise ValueError(f"{field_name} contains '..' segment after normalization: {path!r}")
    return normalized


def validate_glob_pattern(pattern: str, *, field_name: str = "pattern") -> str:
    """校验并规范化相对 glob 模式，严格拒绝绝对路径、`~`、`..` 逃逸与非法字符类。"""
    cleaned = _reject_unsafe_path_tokens(pattern, field_name=field_name)
    # 逐段折叠 '.' 与空段，保留 '*' / '**' / '?' 通配语义
    parts = [seg for seg in cleaned.split("/") if seg not in ("", ".")]
    if not parts:
        raise ValueError(f"{field_name} must not resolve to empty pattern: {pattern!r}")
    normalized = "/".join(parts)
    if normalized.startswith("/") or ".." in parts:
        raise ValueError(f"{field_name} escapes workspace boundary: {pattern!r}")
    try:
        _glob_to_regex(normalized)
    except re.error as exc:
        raise ValueError(f"{field_name} contains invalid glob pattern: {pattern!r}: {exc}") from exc
    return normalized


def _find_bracket_end(pattern: str, start: int) -> int:
    """定位 `[...]` 字符类的闭合 `]` 下标；支持 `[!...]`/`[^...]` 及首字符 `]`。"""
    length = len(pattern)
    cursor = start + 1
    if cursor < length and pattern[cursor] in ("!", "^"):
        cursor += 1
    if cursor < length and pattern[cursor] == "]":
        cursor += 1
    return pattern.find("]", cursor)


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """精确转换相对 POSIX glob（支持 `**`、`*`、`?`、`[]`/`[!]`），杜绝跨段 `/` 逃逸。"""
    out: list[str] = ["^"]
    idx = 0
    length = len(pattern)
    while idx < length:
        if pattern.startswith("**/", idx):
            out.append("(?:.+/)?")
            idx += 3
        elif pattern.startswith("**", idx):
            out.append(".*")
            idx += 2
        elif pattern[idx] == "*":
            out.append("[^/]*")
            idx += 1
        elif pattern[idx] == "?":
            out.append("[^/]")
            idx += 1
        elif pattern[idx] == "[":
            end = _find_bracket_end(pattern, idx)
            if end == -1:
                out.append(re.escape("["))
                idx += 1
            else:
                inner_start = idx + 1
                negated = False
                if inner_start < end and pattern[inner_start] in ("!", "^"):
                    negated = True
                    inner_start += 1
                body = pattern[inner_start:end].replace("\\", "\\\\")
                if negated:
                    # 否定字符类显式排除 '/'，防止跨目录段匹配
                    out.append(f"(?!/)[^/{body}]" if body else "[^/]")
                else:
                    # 前置负向前瞻禁止任何字符类（含 [b/c] 或 [.-0] 范围）匹配 '/'
                    out.append(f"(?!/)[{body}]")
                idx = end + 1
        else:
            out.append(re.escape(pattern[idx]))
            idx += 1
    out.append("$")
    return re.compile("".join(out), re.DOTALL)


def glob_matches(path: str, pattern: str) -> bool:
    """判定已校验的相对路径是否命中相对 POSIX glob 模式。"""
    return _glob_to_regex(pattern).fullmatch(path) is not None


def matches_any_glob(path: str, patterns: Sequence[str]) -> bool:
    """判定相对路径是否命中任一 glob 模式。"""
    return any(glob_matches(path, pat) for pat in patterns)


def _has_wildcard(text: str) -> bool:
    return any(ch in text for ch in ("*", "?", "["))


def _extract_segment_literal_affixes(segment: str) -> tuple[str, str] | None:
    """提取单段 glob 模式的 disjoint（不重叠）字面量前缀与后缀；含未闭合 `[` 时返回 None。"""
    first_wc: int | None = None
    last_wc_end = 0
    idx = 0
    length = len(segment)
    while idx < length:
        ch = segment[idx]
        if ch in ("*", "?"):
            if first_wc is None:
                first_wc = idx
            idx += 1
            last_wc_end = idx
        elif ch == "[":
            end = _find_bracket_end(segment, idx)
            if end == -1:
                return None
            if first_wc is None:
                first_wc = idx
            idx = end + 1
            last_wc_end = idx
        else:
            idx += 1
    if first_wc is None:
        return None
    return segment[:first_wc], segment[last_wc_end:]


def _segment_covered_by(edit_seg: str, allow_seg: str) -> bool:
    """保守判定单段模式 `edit_seg` 是否严格被 `allow_seg` 覆盖（fail-closed）。"""
    if allow_seg == "*" or edit_seg == allow_seg:
        return True
    if not _has_wildcard(edit_seg):
        return glob_matches(edit_seg, allow_seg)
    # 仅支持 allow_seg 为单 '*' 且无 '?'/'[' 的严格前后缀子集证明
    if allow_seg.count("*") != 1 or "?" in allow_seg or "[" in allow_seg:
        return False
    a_prefix, a_suffix = allow_seg.split("*", 1)
    affixes = _extract_segment_literal_affixes(edit_seg)
    if affixes is None:
        return False
    e_prefix, e_suffix = affixes
    # e_prefix 与 e_suffix 位于首个通配符之前与末个通配符之后，天然不重叠
    return e_prefix.startswith(a_prefix) and e_suffix.endswith(a_suffix)


def _pattern_covered_by(candidate: str, allow_pattern: str) -> bool:
    """严格保守（fail-closed）判定可编辑 glob `candidate` 是否为 `allow_pattern` 的子集。"""
    if candidate == allow_pattern:
        return True
    if not _has_wildcard(candidate):
        return glob_matches(candidate, allow_pattern)
    if allow_pattern == "**":
        return True
    if allow_pattern.endswith("/**"):
        base = allow_pattern[:-3]
        if base and not _has_wildcard(base) and candidate.startswith(base + "/"):
            return True
    # 其余含 '**' 的模式一律保守拒收
    if "**" in candidate or "**" in allow_pattern:
        return False
    cand_segs = candidate.split("/")
    allow_segs = allow_pattern.split("/")
    if len(cand_segs) != len(allow_segs):
        return False
    return all(_segment_covered_by(e_seg, a_seg) for e_seg, a_seg in zip(cand_segs, allow_segs, strict=True))


def validate_risk_ceiling(value: ToolRiskLevel, *, field_name: str = "max_risk_ceiling") -> ToolRiskLevel:
    """校验风险上限必须为真实 `ToolRiskLevel` 且严禁设置为 `FORBIDDEN`。"""
    if type(value) is not ToolRiskLevel:
        raise ValueError(f"{field_name} must be a ToolRiskLevel enum member, got {value!r}")
    if value is ToolRiskLevel.FORBIDDEN:
        raise ValueError(f"{field_name} must not be ToolRiskLevel.FORBIDDEN")
    return value


def _validate_bound_number(value: Any, *, field_name: str) -> float | None:
    """校验参数上下界：允许 None 或有限 int/float（拒绝 bool/NaN/Inf）。"""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number or None, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite (no NaN/Infinity), got {value!r}")
    return num


def _validate_hook_param_bounds(
    raw: Any,
) -> Mapping[str, tuple[float | None, float | None]]:
    """校验并冻结 `hook_param_bounds` 点分路径上下界映射。"""
    if not isinstance(raw, Mapping):
        raise ValueError("hook_param_bounds must be a mapping of dotted path -> (min, max)")
    normalized: dict[str, tuple[float | None, float | None]] = {}
    for raw_key, raw_pair in raw.items():
        if not isinstance(raw_key, str) or not raw_key or raw_key != raw_key.strip():
            raise ValueError(f"hook_param_bounds key must be a non-empty trimmed string: {raw_key!r}")
        if _has_control_char(raw_key):
            raise ValueError(f"hook_param_bounds key contains control character: {raw_key!r}")
        segments = raw_key.split(".")
        if any(not seg or seg != seg.strip() or any(ch.isspace() for ch in seg) for seg in segments):
            raise ValueError(f"hook_param_bounds key is not a valid dotted path: {raw_key!r}")
        if not isinstance(raw_pair, (tuple, list)) or len(raw_pair) != 2:
            raise ValueError(
                f"hook_param_bounds[{raw_key!r}] must be a (min_val, max_val) pair, got {raw_pair!r}"
            )
        min_val = _validate_bound_number(raw_pair[0], field_name=f"hook_param_bounds[{raw_key!r}][0]")
        max_val = _validate_bound_number(raw_pair[1], field_name=f"hook_param_bounds[{raw_key!r}][1]")
        if min_val is not None and max_val is not None and min_val > max_val:
            raise ValueError(
                f"hook_param_bounds[{raw_key!r}] invalid range: min {min_val} > max {max_val}"
            )
        normalized[raw_key] = (min_val, max_val)
    return MappingProxyType(normalized)


@dataclass(frozen=True, kw_only=True)
class SurfaceSpec:
    """声明式 Harness 表面规格：定义有限可读代码面、可编辑资产面、冻结工具、参数边界与防泄密边界。"""

    runtime_key: str
    always_on_keys: tuple[str, ...] = ()
    always_on_max_chars: int = 16_000
    read_allowlist: tuple[str, ...] = ()
    editable_surface: tuple[str, ...] = ()
    frozen_tools: frozenset[str] = frozenset()
    max_risk_ceiling: ToolRiskLevel = ToolRiskLevel.READ
    leak_globs: tuple[str, ...] = ()
    skill_trigger_required: bool = True
    hook_param_bounds: Mapping[str, tuple[float | None, float | None]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        key = validate_runtime_key(self.runtime_key)
        object.__setattr__(self, "runtime_key", key)

        norm_always_on = tuple(
            _validate_non_empty_str(item, field_name="always_on_keys")
            for item in self.always_on_keys
        )
        for item in norm_always_on:
            if ".." in item or item.startswith("/") or "\x00" in item:
                raise ValueError(f"always_on_keys contains unsafe key: {item!r}")
        object.__setattr__(self, "always_on_keys", norm_always_on)

        if isinstance(self.always_on_max_chars, bool) or not isinstance(self.always_on_max_chars, int):
            raise ValueError("always_on_max_chars must be a positive integer")
        if self.always_on_max_chars <= 0:
            raise ValueError("always_on_max_chars must be > 0")

        norm_read = tuple(
            validate_glob_pattern(pat, field_name="read_allowlist")
            for pat in self.read_allowlist
        )
        norm_edit = tuple(
            validate_glob_pattern(pat, field_name="editable_surface")
            for pat in self.editable_surface
        )
        norm_leak = tuple(
            validate_glob_pattern(pat, field_name="leak_globs")
            for pat in self.leak_globs
        )
        object.__setattr__(self, "read_allowlist", norm_read)
        object.__setattr__(self, "editable_surface", norm_edit)
        object.__setattr__(self, "leak_globs", norm_leak)

        # 严守 C87：若声明了 editable_surface，必须落在非空 read_allowlist 边界之内
        if norm_edit and not norm_read:
            raise ValueError("editable_surface requires a non-empty read_allowlist")
        for edit_pat in norm_edit:
            if not any(_pattern_covered_by(edit_pat, allow_pat) for allow_pat in norm_read):
                raise ValueError(
                    f"editable_surface pattern {edit_pat!r} escapes read_allowlist {norm_read!r}"
                )

        if not isinstance(self.frozen_tools, (frozenset, set, list, tuple)):
            raise ValueError("frozen_tools must be a collection of tool names")
        norm_frozen = frozenset(
            _validate_non_empty_str(name, field_name="frozen_tools")
            for name in self.frozen_tools
        )
        object.__setattr__(self, "frozen_tools", norm_frozen)

        validate_risk_ceiling(self.max_risk_ceiling, field_name="max_risk_ceiling")

        if not isinstance(self.skill_trigger_required, bool):
            raise ValueError("skill_trigger_required must be a boolean")

        object.__setattr__(self, "hook_param_bounds", _validate_hook_param_bounds(self.hook_param_bounds))

    def is_read_allowed(self, path: str) -> bool:
        """判断指定相对路径是否处于 `read_allowlist` 允许读取范围内。"""
        norm = validate_relative_path(path, field_name="path")
        if not self.read_allowlist:
            return False
        return matches_any_glob(norm, self.read_allowlist)

    def is_editable(self, path: str) -> bool:
        """判断指定相对路径是否处于 `editable_surface` 允许编辑范围内。"""
        norm = validate_relative_path(path, field_name="path")
        if not self.editable_surface:
            return False
        return matches_any_glob(norm, self.editable_surface)

    def is_leak_path(self, path: str) -> bool:
        """判断指定相对路径是否命中 `leak_globs` 防泄密绊线。"""
        norm = validate_relative_path(path, field_name="path")
        if not self.leak_globs:
            return False
        return matches_any_glob(norm, self.leak_globs)

    def check_hook_param_bounds(self, hook_configs: Mapping[str, Any]) -> list[tuple[str, str, str]]:
        """校验 `hook_configs` 中已声明的数值参数是否落在 `hook_param_bounds` 内。

        返回 `(dotted_path, message, suggestion)` 问题三元组列表。
        """
        violations: list[tuple[str, str, str]] = []
        for dotted_path, (min_val, max_val) in sorted(self.hook_param_bounds.items()):
            current: Any = hook_configs
            found = True
            for seg in dotted_path.split("."):
                if not isinstance(current, Mapping) or seg not in current:
                    found = False
                    break
                current = current[seg]
            if not found:
                continue
            if (
                isinstance(current, bool)
                or not isinstance(current, (int, float))
                or not math.isfinite(float(current))
            ):
                violations.append((
                    dotted_path,
                    f"Hook parameter {dotted_path!r} must be a finite number, got {current!r}.",
                    "Provide a finite int or float value within configured bounds.",
                ))
                continue
            num = float(current)
            if (min_val is not None and num < min_val) or (max_val is not None and num > max_val):
                violations.append((
                    dotted_path,
                    (
                        f"Hook parameter {dotted_path!r}={current!r} is outside allowed bounds "
                        f"[{min_val}, {max_val}]."
                    ),
                    f"Adjust {dotted_path!r} to stay within [{min_val}, {max_val}].",
                ))
        return violations

    def check_paths(self, paths: Iterable[str]) -> list[str]:
        """批量校验路径合法性并收集越界或逃逸描述（供静态校验器复用）。"""
        errors: list[str] = []
        for raw in paths:
            try:
                norm = validate_relative_path(raw, field_name="surface_paths")
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if self.leak_globs and matches_any_glob(norm, self.leak_globs):
                errors.append(f"Path hits leak_globs: {norm!r}")
            if self.read_allowlist and not matches_any_glob(norm, self.read_allowlist):
                errors.append(f"Path outside read_allowlist: {norm!r}")
            if self.editable_surface and not matches_any_glob(norm, self.editable_surface):
                errors.append(f"Path outside editable_surface: {norm!r}")
        return errors


__all__ = [
    "SurfaceSpec",
    "glob_matches",
    "matches_any_glob",
    "validate_checkpoint_id",
    "validate_glob_pattern",
    "validate_relative_path",
    "validate_risk_ceiling",
    "validate_runtime_key",
]
