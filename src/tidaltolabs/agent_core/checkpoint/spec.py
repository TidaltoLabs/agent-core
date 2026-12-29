"""声明式 Harness 表面规格（SurfaceSpec）与路径白名单逃逸防护。"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from tidaltolabs.agent_core.policy import ToolRiskLevel

#: 合法 runtime_key 字符约束（禁止路径分隔符、空白及逃逸序列）
_RUNTIME_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
#: Windows 盘符前缀匹配（如 C: 或 D:/foo）
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
#: URI scheme 前缀匹配（如 file:// 或 http://）
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def _validate_non_empty_str(value: str, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    return cleaned


def validate_runtime_key(runtime_key: str) -> str:
    """校验 runtime_key 非空且不包含路径分隔符或逃逸段。"""
    cleaned = _validate_non_empty_str(runtime_key, field_name="runtime_key")
    if ".." in cleaned or not _RUNTIME_KEY_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid runtime_key: {runtime_key!r}")
    return cleaned


def _reject_unsafe_path_tokens(raw: str, *, field_name: str) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"{field_name} entries must be strings")
    if "\x00" in raw:
        raise ValueError(f"{field_name} contains NUL byte: {raw!r}")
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
    """校验并规范化相对 glob 模式，严格拒绝绝对路径、`~` 与 `..` 逃逸。"""
    cleaned = _reject_unsafe_path_tokens(pattern, field_name=field_name)
    # 逐段折叠 '.' 与空段，保留 '*' / '**' / '?' 通配语义
    parts = [seg for seg in cleaned.split("/") if seg not in ("", ".")]
    if not parts:
        raise ValueError(f"{field_name} must not resolve to empty pattern: {pattern!r}")
    normalized = "/".join(parts)
    if normalized.startswith("/") or ".." in parts:
        raise ValueError(f"{field_name} escapes workspace boundary: {pattern!r}")
    return normalized


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """精确转换相对 POSIX glob（支持 `**`、`*`、`?`、`[]`），杜绝跨段逃逸误配。"""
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
            end = pattern.find("]", idx + 1)
            if end == -1:
                out.append(re.escape("["))
                idx += 1
            else:
                out.append(pattern[idx : end + 1])
                idx = end + 1
        else:
            out.append(re.escape(pattern[idx]))
            idx += 1
    out.append("$")
    return re.compile("".join(out))


def glob_matches(path: str, pattern: str) -> bool:
    """判定已校验的相对路径是否命中相对 POSIX glob 模式。"""
    return _glob_to_regex(pattern).fullmatch(path) is not None


def matches_any_glob(path: str, patterns: Sequence[str]) -> bool:
    """判定相对路径是否命中任一 glob 模式。"""
    return any(glob_matches(path, pat) for pat in patterns)


def _literal_prefix(pattern: str) -> str:
    """提取 glob 模式首个通配符之前的目录/文件字面量前缀。"""
    wildcard_idx = len(pattern)
    for ch in ("*", "?", "["):
        pos = pattern.find(ch)
        if pos != -1 and pos < wildcard_idx:
            wildcard_idx = pos
    prefix = pattern[:wildcard_idx]
    if wildcard_idx == len(pattern):
        return prefix
    if "/" in prefix:
        return prefix.rsplit("/", 1)[0] + "/"
    return ""


def _pattern_covered_by(candidate: str, allow_pattern: str) -> bool:
    """保守判定可编辑 glob `candidate` 是否完全落在 `allow_pattern` 可读白名单范围内。"""
    if candidate == allow_pattern:
        return True
    has_wildcard = any(ch in candidate for ch in ("*", "?", "["))
    if not has_wildcard:
        return glob_matches(candidate, allow_pattern)
    if allow_pattern == "**":
        return True
    if allow_pattern.endswith("/**"):
        base = allow_pattern[:-3]
        if candidate == base or candidate.startswith(base + "/"):
            return True
    # 对于单级通配 allow_pattern，要求 candidate 的字面量前缀能覆盖在同一父目录下且不引入更宽跨目录通配
    if "**" not in allow_pattern and "**" in candidate:
        return False
    allow_prefix = _literal_prefix(allow_pattern)
    cand_prefix = _literal_prefix(candidate)
    if allow_prefix and not cand_prefix.startswith(allow_prefix):
        return False
    # 进一步用字面量代表样本验证 allow_pattern 能覆盖 candidate 所在层级
    sample = candidate.replace("**", "__any__/x").replace("*", "__x__").replace("?", "x")
    sample = posixpath.normpath(sample)
    return glob_matches(sample, allow_pattern)


def validate_risk_ceiling(value: ToolRiskLevel, *, field_name: str = "max_risk_ceiling") -> ToolRiskLevel:
    """校验风险上限必须为真实 `ToolRiskLevel` 且严禁设置为 `FORBIDDEN`。"""
    if type(value) is not ToolRiskLevel:
        raise ValueError(f"{field_name} must be a ToolRiskLevel enum member, got {value!r}")
    if value is ToolRiskLevel.FORBIDDEN:
        raise ValueError(f"{field_name} must not be ToolRiskLevel.FORBIDDEN")
    return value


@dataclass(frozen=True, kw_only=True)
class SurfaceSpec:
    """声明式 Harness 表面规格：定义有限可读代码面、可编辑资产面、冻结工具与防泄密边界。"""

    runtime_key: str
    always_on_keys: tuple[str, ...] = ()
    always_on_max_chars: int = 16_000
    read_allowlist: tuple[str, ...] = ()
    editable_surface: tuple[str, ...] = ()
    frozen_tools: frozenset[str] = frozenset()
    max_risk_ceiling: ToolRiskLevel = ToolRiskLevel.READ
    leak_globs: tuple[str, ...] = ()
    skill_trigger_required: bool = True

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
    "validate_glob_pattern",
    "validate_relative_path",
    "validate_risk_ceiling",
    "validate_runtime_key",
]
