"""纯声明式 HarnessBundle / HarnessCheckpoint 不可变契约与无破坏覆盖应用函数。"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from tidaltolabs.agent_core.checkpoint.spec import validate_checkpoint_id, validate_runtime_key
from tidaltolabs.agent_core.context import freeze_json_value, thaw_json_value


class CheckpointStatus(str, Enum):
    """Checkpoint 不可变生命周期状态（对齐 A12 DDL CHECK 约束）。"""

    DRAFT = "draft"
    EVAL_PASSED = "eval_passed"
    CANARY = "canary"
    ACTIVE = "active"
    REJECTED = "rejected"
    ARCHIVED = "archived"


class CheckpointOrigin(str, Enum):
    """Checkpoint 来源枚举（对齐 A12 DDL CHECK 约束）。"""

    MANUAL = "manual"
    HARNESS2_EVOLVE = "harness2_evolve"


#: C86 严禁出现在声明式 Checkpoint JSON 中的可执行字段键名（归一化为小写下划线）
FORBIDDEN_EXECUTABLE_KEYS: frozenset[str] = frozenset({
    "script",
    "scripts",
    "script_path",
    "scripts_path",
    "script_file",
    "script_uri",
    "script_url",
    "python",
    "python_code",
    "python_path",
    "py_code",
    "ts_code",
    "js_code",
    "hook_code",
    "plugin_code",
    "plugin_path",
    "source_code",
    "code",
    "code_path",
    "code_file",
    "code_uri",
    "exec",
    "exec_path",
    "eval",
    "eval_code",
    "compile",
    "command",
    "commands",
    "cmd",
    "shell",
    "shell_script",
    "shell_cmd",
    "shell_path",
    "bash",
    "subprocess",
    "popen",
    "handler",
    "handler_path",
    "callable",
    "callback",
    "module_path",
    "import_path",
    "entrypoint",
    "entry_point",
    "entrypoint_path",
    "wasm",
    "binary",
    "bytecode",
    "lambda",
    "inline_hook",
    "inline_script",
    "hook_script",
})

#: 禁止出现在字段名末尾的可执行特征后缀（camelCase 归一化为蛇形后判定）
_FORBIDDEN_KEY_SUFFIXES: tuple[str, ...] = (
    "_code",
    "_script",
    "_scripts",
    "_script_path",
    "_script_file",
    "_exec",
    "_eval",
    "_shell",
    "_command",
    "_cmd",
    "_handler",
    "_callable",
    "_callback",
    "_entrypoint",
    "_entry_point",
    "_module_path",
    "_import_path",
    "_wasm",
    "_bytecode",
)

#: 允许出现在声明式 Checkpoint 中的合法顶层字段集合
_BUNDLE_ALLOWED_KEYS: frozenset[str] = frozenset({
    "system_prompts",
    "guardrails",
    "skills",
    "lexicon_overlay",
    "safety_budgets",
    "hook_configs",
    "policy_overrides",
    "surface_paths",
    "tool_refs",
    "script_refs",
    "metadata",
})

_CHECKPOINT_ALLOWED_KEYS: frozenset[str] = frozenset({
    "runtime_key",
    "checkpoint_id",
    "parent_id",
    "app_version",
    "app_base_commit",
    "min_code_version",
    "content_sha256",
    "status",
    "origin",
    "evolve_run_id",
    "tenant_scope",
    "bundle",
    "eval_summary",
    "archive_uri",
    "review_note",
    "reviewed_by",
    "reviewed_at",
    "created_at",
})

#: 可执行文件扩展名集合（用于拦截 hook_configs 或 surface_paths 中的代码文件注入）
EXECUTABLE_EXTENSIONS: tuple[str, ...] = (
    ".py",
    ".pyc",
    ".pyo",
    ".pyd",
    ".so",
    ".dll",
    ".dylib",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".sh",
    ".bash",
    ".zsh",
    ".ps1",
    ".bat",
    ".cmd",
    ".exe",
    ".wasm",
)

#: 参数化 Hook 配置值中严禁出现的代码执行片段特征
_CODE_INJECTION_RE = re.compile(
    r"(?:"
    r"^\s*(?:async\s+)?def\s+\w+\s*\("
    r"|^\s*class\s+\w+\s*[\(:]"
    r"|^\s*import\s+\w+"
    r"|^\s*from\s+[A-Za-z0-9_.]+\s+import\s+"
    r"|^\s*#!/.*"
    r"|\bsubprocess\.(?:Popen|run|call|check_output)\s*\("
    r"|\bos\.system\s*\("
    r"|\b__import__\s*\("
    r"|\b(?:eval|exec)\s*\("
    r"|\blambda\s+[^:]*:"
    r")",
    re.MULTILINE,
)

#: 仅允许出现在 safety_budgets 中的预算键名
ALLOWED_SAFETY_BUDGET_KEYS: frozenset[str] = frozenset({
    "default_max_steps",
    "context_window_budget",
    "max_single_tool_result_chars",
})

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
#: camelCase / PascalCase 边界拆分正则（如 pythonCode -> python_code、inlineJSCode -> inline_js_code）
_CAMEL_BOUNDARY_1_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_2_RE = re.compile(r"([a-z0-9])([A-Z])")


def _normalize_key_name(key: str) -> str:
    text = key.strip().replace("-", "_")
    text = _CAMEL_BOUNDARY_1_RE.sub(r"\1_\2", text)
    text = _CAMEL_BOUNDARY_2_RE.sub(r"\1_\2", text)
    return re.sub(r"_+", "_", text).lower()


def _looks_like_executable_file(text: str) -> bool:
    low = text.strip().lower()
    if not low:
        return False
    return any(low.endswith(ext) for ext in EXECUTABLE_EXTENSIONS)


def scan_forbidden_executable_fields(
    payload: Any,
    *,
    path: str = "$",
    check_code_strings: bool = False,
) -> list[str]:
    """递归扫描任意数据结构中的可执行字段名、函数对象与代码注入特征。"""
    findings: list[str] = []
    if callable(payload):
        findings.append(f"{path}: callable objects are forbidden in declarative checkpoint")
        return findings
    if isinstance(payload, Mapping):
        for raw_key, value in payload.items():
            key_str = str(raw_key)
            norm_key = _normalize_key_name(key_str)
            child_path = f"{path}.{key_str}"
            if norm_key in FORBIDDEN_EXECUTABLE_KEYS:
                findings.append(f"{child_path}: forbidden executable key {key_str!r}")
                continue
            # 在 hook_configs 内部或任意键名带 _code/_script 后缀时从严检查字符串载荷
            strict_child = check_code_strings or norm_key in ("hook_configs", "policy_overrides")
            if norm_key.endswith(_FORBIDDEN_KEY_SUFFIXES):
                findings.append(f"{child_path}: forbidden executable key suffix in {key_str!r}")
                continue
            findings.extend(
                scan_forbidden_executable_fields(
                    value,
                    path=child_path,
                    check_code_strings=strict_child,
                )
            )
    elif isinstance(payload, (list, tuple, set, frozenset)):
        for idx, item in enumerate(payload):
            findings.extend(
                scan_forbidden_executable_fields(
                    item,
                    path=f"{path}[{idx}]",
                    check_code_strings=check_code_strings,
                )
            )
    elif isinstance(payload, str):
        if _CODE_INJECTION_RE.search(payload):
            findings.append(f"{path}: embedded executable code pattern is forbidden")
        elif check_code_strings and _looks_like_executable_file(payload):
            findings.append(f"{path}: executable file reference {payload!r} is forbidden")
    return findings


def _ensure_json_safe(value: Any, *, path: str = "$") -> Any:
    """递归解冻容器并校验全部值均为可规范化 JSON 的纯数据（拒绝 NaN/Inf 与函数对象）。"""
    thawed = thaw_json_value(value)
    if thawed is None or isinstance(thawed, (bool, int, str)):
        return thawed
    if isinstance(thawed, float):
        import math

        if math.isnan(thawed) or math.isinf(thawed):
            raise ValueError(f"{path}: NaN/Infinity values are not allowed in canonical JSON")
        return thawed
    if isinstance(thawed, Mapping):
        out: dict[str, Any] = {}
        for k, v in thawed.items():
            if not isinstance(k, str):
                raise ValueError(f"{path}: JSON object keys must be strings, got {type(k).__name__}")
            out[k] = _ensure_json_safe(v, path=f"{path}.{k}")
        return out
    if isinstance(thawed, list):
        return [_ensure_json_safe(item, path=f"{path}[{i}]") for i, item in enumerate(thawed)]
    raise ValueError(f"{path}: unsupported non-JSON type {type(thawed).__name__}")


def canonical_json_dumps(data: Any) -> str:
    """输出键序无关、无多余空白、拒绝 NaN/Inf 的规范化 JSON 字符串。"""
    safe = _ensure_json_safe(data)
    return json.dumps(
        safe,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _coerce_str_mapping(raw: Any, *, field_name: str) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{field_name} must be a mapping of str -> str")
    out: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"{field_name} must map str keys to str values")
        out[k] = v
    return out


def _coerce_str_tuple(raw: Any, *, field_name: str) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{field_name} must be a list or tuple of strings")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ValueError(f"{field_name} entries must be strings")
        out.append(item)
    return tuple(out)


@dataclass(frozen=True, kw_only=True)
class HarnessBundle:
    """纯声明式 Harness 资产包（严守 C86：禁止任何可执行脚本或 Hook 代码）。"""

    system_prompts: Mapping[str, str] = field(default_factory=dict)
    guardrails: tuple[str, ...] = ()
    skills: Mapping[str, str] = field(default_factory=dict)
    lexicon_overlay: Mapping[str, str] = field(default_factory=dict)
    safety_budgets: Mapping[str, int] = field(default_factory=dict)
    hook_configs: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    policy_overrides: Mapping[str, Any] = field(default_factory=dict)
    surface_paths: tuple[str, ...] = ()
    tool_refs: tuple[str, ...] = ()
    script_refs: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        prompts = _coerce_str_mapping(self.system_prompts, field_name="system_prompts")
        guardrails = _coerce_str_tuple(self.guardrails, field_name="guardrails")
        skills = _coerce_str_mapping(self.skills, field_name="skills")
        lexicon = _coerce_str_mapping(self.lexicon_overlay, field_name="lexicon_overlay")
        surface_paths = _coerce_str_tuple(self.surface_paths, field_name="surface_paths")
        tool_refs = _coerce_str_tuple(self.tool_refs, field_name="tool_refs")
        script_refs = _coerce_str_tuple(self.script_refs, field_name="script_refs")

        if not isinstance(self.safety_budgets, Mapping):
            raise ValueError("safety_budgets must be a mapping of str -> int")
        budgets: dict[str, int] = {}
        for k, v in self.safety_budgets.items():
            if not isinstance(k, str):
                raise ValueError("safety_budgets keys must be strings")
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"safety_budgets[{k!r}] must be a positive integer, got {v!r}")
            budgets[k] = v

        if not isinstance(self.hook_configs, Mapping):
            raise ValueError("hook_configs must be a mapping")
        hook_cfgs: dict[str, Any] = {}
        for hk, hv in self.hook_configs.items():
            if not isinstance(hk, str) or not hk.strip():
                raise ValueError("hook_configs keys must be non-empty strings")
            if not isinstance(hv, Mapping):
                raise ValueError(f"hook_configs[{hk!r}] must be a mapping of parameters")
            hook_cfgs[hk] = _ensure_json_safe(hv, path=f"hook_configs.{hk}")

        if not isinstance(self.policy_overrides, Mapping):
            raise ValueError("policy_overrides must be a mapping")
        policy_ov = _ensure_json_safe(self.policy_overrides, path="policy_overrides")

        if not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping")
        meta = _ensure_json_safe(self.metadata, path="metadata")

        raw_check = {
            "system_prompts": prompts,
            "guardrails": list(guardrails),
            "skills": skills,
            "lexicon_overlay": lexicon,
            "safety_budgets": budgets,
            "hook_configs": hook_cfgs,
            "policy_overrides": policy_ov,
            "surface_paths": list(surface_paths),
            "tool_refs": list(tool_refs),
            "script_refs": list(script_refs),
            "metadata": meta,
        }
        exec_hits = scan_forbidden_executable_fields(raw_check)
        if exec_hits:
            raise ValueError(f"Executable content forbidden in HarnessBundle: {'; '.join(exec_hits)}")

        # 递归冻结全部容器，确保不可变性与跨线程/跨租户安全
        object.__setattr__(self, "system_prompts", freeze_json_value(prompts))
        object.__setattr__(self, "guardrails", guardrails)
        object.__setattr__(self, "skills", freeze_json_value(skills))
        object.__setattr__(self, "lexicon_overlay", freeze_json_value(lexicon))
        object.__setattr__(self, "safety_budgets", freeze_json_value(budgets))
        object.__setattr__(self, "hook_configs", freeze_json_value(hook_cfgs))
        object.__setattr__(self, "policy_overrides", freeze_json_value(policy_ov))
        object.__setattr__(self, "surface_paths", surface_paths)
        object.__setattr__(self, "tool_refs", tool_refs)
        object.__setattr__(self, "script_refs", script_refs)
        object.__setattr__(self, "metadata", freeze_json_value(meta))

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的纯声明式字典副本（同时复核可执行字段禁令）。"""
        payload: dict[str, Any] = {
            "system_prompts": thaw_json_value(self.system_prompts),
            "guardrails": list(self.guardrails),
            "skills": thaw_json_value(self.skills),
            "lexicon_overlay": thaw_json_value(self.lexicon_overlay),
            "safety_budgets": thaw_json_value(self.safety_budgets),
            "hook_configs": thaw_json_value(self.hook_configs),
            "policy_overrides": thaw_json_value(self.policy_overrides),
            "surface_paths": list(self.surface_paths),
            "tool_refs": list(self.tool_refs),
            "script_refs": list(self.script_refs),
            "metadata": thaw_json_value(self.metadata),
        }
        exec_hits = scan_forbidden_executable_fields(payload)
        if exec_hits:
            raise ValueError(f"Executable content forbidden during serialization: {'; '.join(exec_hits)}")
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HarnessBundle:
        """从字典反序列化 `HarnessBundle`，严格拒收任何可执行字段与未知键。"""
        if not isinstance(data, Mapping):
            raise ValueError("HarnessBundle data must be a mapping")
        exec_hits = scan_forbidden_executable_fields(data)
        if exec_hits:
            raise ValueError(f"Executable content rejected in HarnessBundle.from_dict: {'; '.join(exec_hits)}")
        unknown_keys = sorted(str(k) for k in data.keys() if k not in _BUNDLE_ALLOWED_KEYS)
        if unknown_keys:
            raise ValueError(f"Unknown keys in HarnessBundle.from_dict: {unknown_keys}")
        return cls(
            system_prompts=data.get("system_prompts", {}),
            guardrails=data.get("guardrails", ()),
            skills=data.get("skills", {}),
            lexicon_overlay=data.get("lexicon_overlay", {}),
            safety_budgets=data.get("safety_budgets", {}),
            hook_configs=data.get("hook_configs", {}),
            policy_overrides=data.get("policy_overrides", {}),
            surface_paths=data.get("surface_paths", ()),
            tool_refs=data.get("tool_refs", ()),
            script_refs=data.get("script_refs", ()),
            metadata=data.get("metadata", {}),
        )

    def compute_content_sha256(self) -> str:
        """计算规范化 JSON（键序无关）的 64 位小写 SHA-256 摘要。"""
        canonical = canonical_json_dumps(self.to_dict())
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def trigger_corpus_text(self) -> str:
        """拼接用于 Skill 触发判定的常驻非 Skill 正文（排除 skills 自身避免自触发）。"""
        parts: list[str] = []
        for k in sorted(self.system_prompts.keys()):
            parts.append(self.system_prompts[k])
        parts.extend(self.guardrails)
        for k in sorted(self.lexicon_overlay.keys()):
            parts.append(f"{k}: {self.lexicon_overlay[k]}")
        return "\n".join(parts)

    def collect_always_on_text(self, keys: Sequence[str] = ()) -> str:
        """按指定常驻键提取待计量常驻文本；键列表为空时默认涵盖提示词、护栏与词表。"""
        if not keys:
            return self.trigger_corpus_text()
        chunks: list[str] = []
        for key in keys:
            if key in self.system_prompts:
                chunks.append(self.system_prompts[key])
            elif key == "guardrails":
                chunks.extend(self.guardrails)
            elif key == "lexicon_overlay":
                chunks.extend(f"{k}: {self.lexicon_overlay[k]}" for k in sorted(self.lexicon_overlay))
            elif key in self.lexicon_overlay:
                chunks.append(self.lexicon_overlay[key])
            elif key in self.skills:
                chunks.append(self.skills[key])
        return "\n".join(chunks)


@dataclass(frozen=True, kw_only=True)
class HarnessCheckpoint:
    """不可变 Harness Checkpoint 版本契约（锚定元数据、纯声明式资产包与完整性指纹）。"""

    runtime_key: str
    checkpoint_id: str
    bundle: HarnessBundle
    content_sha256: str = ""
    parent_id: str | None = None
    app_version: str = ""
    app_base_commit: str = ""
    min_code_version: str = ""
    status: CheckpointStatus = CheckpointStatus.DRAFT
    origin: CheckpointOrigin = CheckpointOrigin.MANUAL
    evolve_run_id: str | None = None
    tenant_scope: str = "global"
    eval_summary: Mapping[str, Any] = field(default_factory=dict)
    archive_uri: str | None = None
    review_note: str | None = None
    reviewed_by: str | None = None
    reviewed_at: str | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        key = validate_runtime_key(self.runtime_key)
        object.__setattr__(self, "runtime_key", key)

        cid = validate_checkpoint_id(self.checkpoint_id)
        object.__setattr__(self, "checkpoint_id", cid)

        if not isinstance(self.bundle, HarnessBundle):
            raise ValueError("bundle must be a HarnessBundle instance")

        status = (
            self.status
            if isinstance(self.status, CheckpointStatus)
            else CheckpointStatus(str(self.status).strip().lower())
        )
        origin = (
            self.origin
            if isinstance(self.origin, CheckpointOrigin)
            else CheckpointOrigin(str(self.origin).strip().lower())
        )
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "origin", origin)

        computed = self.bundle.compute_content_sha256()
        if not self.content_sha256:
            object.__setattr__(self, "content_sha256", computed)
        else:
            digest = self.content_sha256.strip().lower()
            if not _SHA256_RE.fullmatch(digest) or digest != computed:
                raise ValueError(
                    f"content_sha256 mismatch: expected {computed}, got {self.content_sha256!r}"
                )
            object.__setattr__(self, "content_sha256", digest)

        safe_summary = _ensure_json_safe(self.eval_summary, path="eval_summary")
        if not isinstance(safe_summary, Mapping):
            raise ValueError("eval_summary must be a mapping")
        exec_hits = scan_forbidden_executable_fields(safe_summary, path="eval_summary")
        if exec_hits:
            raise ValueError(f"Executable content forbidden in eval_summary: {'; '.join(exec_hits)}")
        object.__setattr__(self, "eval_summary", freeze_json_value(safe_summary))

    def compute_content_sha256(self) -> str:
        """返回资产包规范化 JSON（键序无关）的 SHA-256 指纹。"""
        return self.bundle.compute_content_sha256()

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的不可变 Checkpoint 字典表示。"""
        return {
            "runtime_key": self.runtime_key,
            "checkpoint_id": self.checkpoint_id,
            "parent_id": self.parent_id,
            "app_version": self.app_version,
            "app_base_commit": self.app_base_commit,
            "min_code_version": self.min_code_version,
            "content_sha256": self.content_sha256,
            "status": self.status.value,
            "origin": self.origin.value,
            "evolve_run_id": self.evolve_run_id,
            "tenant_scope": self.tenant_scope,
            "bundle": self.bundle.to_dict(),
            "eval_summary": thaw_json_value(self.eval_summary),
            "archive_uri": self.archive_uri,
            "review_note": self.review_note,
            "reviewed_by": self.reviewed_by,
            "reviewed_at": self.reviewed_at,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HarnessCheckpoint:
        """从字典反序列化 `HarnessCheckpoint`，严格拒收可执行字段并校验 SHA-256。"""
        if not isinstance(data, Mapping):
            raise ValueError("HarnessCheckpoint data must be a mapping")
        exec_hits = scan_forbidden_executable_fields(data)
        if exec_hits:
            raise ValueError(f"Executable content rejected in HarnessCheckpoint.from_dict: {'; '.join(exec_hits)}")
        unknown_keys = sorted(str(k) for k in data.keys() if k not in _CHECKPOINT_ALLOWED_KEYS)
        if unknown_keys:
            raise ValueError(f"Unknown keys in HarnessCheckpoint.from_dict: {unknown_keys}")
        raw_bundle = data.get("bundle")
        if not isinstance(raw_bundle, Mapping):
            raise ValueError("HarnessCheckpoint.bundle must be a mapping")
        bundle = HarnessBundle.from_dict(raw_bundle)
        return cls(
            runtime_key=str(data.get("runtime_key", "")),
            checkpoint_id=str(data.get("checkpoint_id", "")),
            bundle=bundle,
            content_sha256=str(data.get("content_sha256", "")),
            parent_id=data.get("parent_id"),
            app_version=str(data.get("app_version", "")),
            app_base_commit=str(data.get("app_base_commit", "")),
            min_code_version=str(data.get("min_code_version", "")),
            status=data.get("status", CheckpointStatus.DRAFT),
            origin=data.get("origin", CheckpointOrigin.MANUAL),
            evolve_run_id=data.get("evolve_run_id"),
            tenant_scope=str(data.get("tenant_scope", "global")),
            eval_summary=data.get("eval_summary", {}),
            archive_uri=data.get("archive_uri"),
            review_note=data.get("review_note"),
            reviewed_by=data.get("reviewed_by"),
            reviewed_at=data.get("reviewed_at"),
            created_at=data.get("created_at"),
        )


def resolve_prompt_slot(bundle: HarnessBundle, slot_key: str, default: str = "") -> str:
    """安全提取 `HarnessBundle.system_prompts` 中的命名提示词槽位；空或非字符串回落 `default`。"""
    if not isinstance(slot_key, str) or not slot_key.strip():
        return default
    raw = bundle.system_prompts.get(slot_key)
    if not isinstance(raw, str) or not raw.strip():
        return default
    return raw


__all__ = [
    "ALLOWED_SAFETY_BUDGET_KEYS",
    "EXECUTABLE_EXTENSIONS",
    "FORBIDDEN_EXECUTABLE_KEYS",
    "CheckpointOrigin",
    "CheckpointStatus",
    "HarnessBundle",
    "HarnessCheckpoint",
    "canonical_json_dumps",
    "resolve_prompt_slot",
    "scan_forbidden_executable_fields",
]
