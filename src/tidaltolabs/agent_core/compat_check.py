"""纯标准库 AST 兼容性与迁移扫描器（AC001~AC004）。"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_DEFAULT_MAP_PATH = Path(__file__).resolve().with_name("migration_map.json")
_SKIP_DIRS = frozenset({
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    "dist",
    "build",
})


@dataclass(frozen=True)
class Finding:
    """单条兼容性扫描发现项。"""

    rule: str
    severity: str
    path: str
    line: int
    message: str
    suggestion: str = ""


def load_migration_map(map_path: Path | None = None) -> dict[str, Any]:
    """加载迁移规则映射表 JSON。"""
    target = map_path or _DEFAULT_MAP_PATH
    data: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
    return data


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                doc_ids.add(id(first.value))
    return doc_ids


def _has_cjk_literal(tree: ast.AST) -> bool:
    doc_ids = _docstring_node_ids(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            if any("\u4e00" <= ch <= "\u9fff" for ch in node.value):
                return True
    return False


def _iter_literal_strings(node: ast.AST) -> Iterable[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        for elt in node.elts:
            yield from _iter_literal_strings(elt)
    elif isinstance(node, ast.Dict):
        for val in node.values:
            if val is not None:
                yield from _iter_literal_strings(val)


def _call_target_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _const_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _const_bool(node: ast.AST) -> bool | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    return None


_PROFILE_ENABLED_TARGETS = frozenset({"AgentRuntimeApp"})
_APP_AC003_SUGGESTION = (
    "Pass profile=LocaleProfile.zh() or prompt_catalog=DefaultZhPromptCatalog() "
    "(from tidaltolabs.agent_core)"
)
_CATALOG_ONLY_AC003_SUGGESTION = (
    "Pass prompt_catalog=DefaultZhPromptCatalog() or build via AgentKitProfile "
    "(from tidaltolabs.agent_core)"
)


def _is_non_none_expr(node: ast.AST) -> bool:
    return not (isinstance(node, ast.Constant) and node.value is None)


def _has_non_none_kw(call: ast.Call, names: tuple[str, ...]) -> bool:
    return any(kw.arg in names and _is_non_none_expr(kw.value) for kw in call.keywords)


def _is_exempt_loop_config_container(call: ast.Call) -> bool:
    """判断构造调用是否已携带有效语种参数并接管传入的 LoopConfig。"""
    target = _call_target_name(call)
    if target == "AgentRuntimeApp":
        return _has_non_none_kw(call, ("prompt_catalog", "profile"))
    if target == "AgentKitProfile":
        return _has_non_none_kw(call, ("locale_profile",))
    if target == "SubagentRunnerConfig":
        return _has_non_none_kw(call, ("prompt_catalog",))
    return False


def _is_loop_config_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _call_target_name(node) == "LoopConfig"


def _merge_loop_envs(target: dict[str, set[int]], branches: list[dict[str, set[int]]]) -> None:
    if not branches:
        return
    # 包含 target 原有键：若全部分支均重绑定并移除了某变量，须从 target 中同步清理避免死变量被误豁免
    keys = set(target.keys())
    for branch in branches:
        keys.update(branch.keys())
    for name in keys:
        merged: set[int] = set()
        for branch in branches:
            merged.update(branch.get(name, ()))
        if merged:
            target[name] = merged
        else:
            target.pop(name, None)


def _copy_loop_env(env: dict[str, set[int]]) -> dict[str, set[int]]:
    return {k: set(v) for k, v in env.items()}


def _collect_exempt_loop_config_ids(tree: ast.AST) -> set[int]:
    """收集同作用域内已传入带有效语种参数的 App / AgentKitProfile / SubagentRunnerConfig 的 LoopConfig 节点。"""
    exempt_ids: set[int] = set()

    def _scan_expr(node: ast.AST, env: dict[str, set[int]]) -> None:
        if isinstance(node, ast.Lambda):
            _scan_expr(node.body, {})
            return
        if isinstance(node, ast.Call):
            if _is_exempt_loop_config_container(node):
                for kw in node.keywords:
                    if kw.arg != "loop_config":
                        continue
                    val = kw.value
                    if _is_loop_config_call(val):
                        exempt_ids.add(id(val))
                    elif isinstance(val, ast.NamedExpr) and _is_loop_config_call(val.value):
                        exempt_ids.add(id(val.value))
                    elif isinstance(val, ast.Name) and val.id in env:
                        exempt_ids.update(env[val.id])
        for child in ast.iter_child_nodes(node):
            _scan_expr(child, env)

    def _scan_stmt_list(stmts: Sequence[ast.stmt], env: dict[str, set[int]]) -> None:
        for stmt in stmts:
            _scan_stmt(stmt, env)

    def _scan_stmt(stmt: ast.stmt, env: dict[str, set[int]]) -> None:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                _scan_expr(dec, env)
            for default in (*stmt.args.defaults, *stmt.args.kw_defaults):
                if default is not None:
                    _scan_expr(default, env)
            _scan_stmt_list(stmt.body, {})
            return
        if isinstance(stmt, ast.ClassDef):
            for dec in stmt.decorator_list:
                _scan_expr(dec, env)
            for base in stmt.bases:
                _scan_expr(base, env)
            for kw in stmt.keywords:
                _scan_expr(kw.value, env)
            _scan_stmt_list(stmt.body, {})
            return
        if isinstance(stmt, ast.Assign):
            _scan_expr(stmt.value, env)
            if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                if _is_loop_config_call(stmt.value):
                    env[name] = {id(stmt.value)}
                else:
                    env.pop(name, None)
            return
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                _scan_expr(stmt.value, env)
                if isinstance(stmt.target, ast.Name):
                    name = stmt.target.id
                    if _is_loop_config_call(stmt.value):
                        env[name] = {id(stmt.value)}
                    else:
                        env.pop(name, None)
            return
        if isinstance(stmt, ast.If):
            _scan_expr(stmt.test, env)
            body_env = _copy_loop_env(env)
            else_env = _copy_loop_env(env)
            _scan_stmt_list(stmt.body, body_env)
            _scan_stmt_list(stmt.orelse, else_env)
            _merge_loop_envs(env, [body_env, else_env])
            return
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            _scan_expr(stmt.iter, env)
            body_env = _copy_loop_env(env)
            else_env = _copy_loop_env(env)
            _scan_stmt_list(stmt.body, body_env)
            _scan_stmt_list(stmt.orelse, else_env)
            _merge_loop_envs(env, [body_env, else_env])
            return
        if isinstance(stmt, ast.While):
            _scan_expr(stmt.test, env)
            body_env = _copy_loop_env(env)
            else_env = _copy_loop_env(env)
            _scan_stmt_list(stmt.body, body_env)
            _scan_stmt_list(stmt.orelse, else_env)
            _merge_loop_envs(env, [body_env, else_env])
            return
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                _scan_expr(item.context_expr, env)
            _scan_stmt_list(stmt.body, env)
            return
        if isinstance(stmt, ast.Try) or type(stmt).__name__ == "TryStar":
            body: list[ast.stmt] = getattr(stmt, "body", [])
            handlers: list[ast.ExceptHandler] = getattr(stmt, "handlers", [])
            orelse: list[ast.stmt] = getattr(stmt, "orelse", [])
            finalbody: list[ast.stmt] = getattr(stmt, "finalbody", [])
            body_env = _copy_loop_env(env)
            _scan_stmt_list(body, body_env)
            branch_envs = [body_env]
            for handler in handlers:
                h_env = _copy_loop_env(env)
                _scan_stmt_list(handler.body, h_env)
                branch_envs.append(h_env)
            if orelse:
                else_env = _copy_loop_env(body_env)
                _scan_stmt_list(orelse, else_env)
                branch_envs.append(else_env)
            _merge_loop_envs(env, branch_envs)
            if finalbody:
                _scan_stmt_list(finalbody, env)
            return
        if isinstance(stmt, ast.Match):
            _scan_expr(stmt.subject, env)
            branch_envs = []
            for case in stmt.cases:
                c_env = _copy_loop_env(env)
                if case.guard is not None:
                    _scan_expr(case.guard, c_env)
                _scan_stmt_list(case.body, c_env)
                branch_envs.append(c_env)
            _merge_loop_envs(env, branch_envs)
            return
        for child in ast.iter_child_nodes(stmt):
            _scan_expr(child, env)

    if isinstance(tree, ast.Module):
        _scan_stmt_list(tree.body, {})
    return exempt_ids


def scan_source(
    source: str,
    *,
    file_path: str = "<string>",
    migration_map: dict[str, Any] | None = None,
    enabled_rules: set[str] | None = None,
) -> list[Finding]:
    """对单份 Python 源码执行 AC001~AC004 静态 AST 兼容性检查。"""
    rules_map = migration_map or load_migration_map()
    active = enabled_rules or {"AC001", "AC002", "AC003", "AC004"}
    findings: list[Finding] = []
    try:
        tree = ast.parse(source, filename=file_path)
    except SyntaxError as exc:
        return [
            Finding(
                rule="PARSE",
                severity="error",
                path=file_path,
                line=int(exc.lineno or 1),
                message=f"SyntaxError: {exc.msg}",
            )
        ]

    removed_modules: dict[str, str] = dict(rules_map.get("removed_modules") or {})
    removed_exports: dict[str, str] = dict(rules_map.get("removed_exports") or {})
    flat_ctors: dict[str, dict[str, Any]] = dict(rules_map.get("deprecated_flat_ctors") or {})
    cjk_targets: set[str] = set(rules_map.get("cjk_prompt_catalog_targets") or ())
    placeholder_patterns: tuple[str, ...] = tuple(rules_map.get("placeholder_string_patterns") or ())

    uses_zh_context = _has_cjk_literal(tree)
    exempt_loop_cfg_ids = _collect_exempt_loop_config_ids(tree) if "AC003" in active and uses_zh_context else set()

    for node in ast.walk(tree):
        # AC001: 已移除模块与旧顶层导出
        if "AC001" in active:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in removed_modules:
                        findings.append(
                            Finding(
                                rule="AC001",
                                severity="error",
                                path=file_path,
                                line=node.lineno,
                                message=f"Removed module imported: {alias.name}",
                                suggestion=removed_modules[alias.name],
                            )
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod in removed_modules:
                    findings.append(
                        Finding(
                            rule="AC001",
                            severity="error",
                            path=file_path,
                            line=node.lineno,
                            message=f"Removed module imported: {mod}",
                            suggestion=removed_modules[mod],
                        )
                    )
                if mod.startswith("tidaltolabs.agent_core"):
                    for alias in node.names:
                        full_mod = f"{mod}.{alias.name}" if mod else alias.name
                        if full_mod in removed_modules:
                            findings.append(
                                Finding(
                                    rule="AC001",
                                    severity="error",
                                    path=file_path,
                                    line=node.lineno,
                                    message=f"Removed module imported: {full_mod}",
                                    suggestion=removed_modules[full_mod],
                                )
                            )
                        elif alias.name in removed_exports:
                            findings.append(
                                Finding(
                                    rule="AC001",
                                    severity="error",
                                    path=file_path,
                                    line=node.lineno,
                                    message=f"Removed export imported from {mod}: {alias.name}",
                                    suggestion=removed_exports[alias.name],
                                )
                            )

        if isinstance(node, ast.Call):
            target = _call_target_name(node)
            kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}

            # AC002: 弃用扁平构造参数（已规整为 Config 对象）
            if "AC002" in active and target in flat_ctors:
                spec = flat_ctors[target]
                bad_params = sorted(kw_names & set(spec.get("params") or ()))
                if bad_params:
                    cfg_cls = str(spec.get("config_class") or "Config")
                    findings.append(
                        Finding(
                            rule="AC002",
                            severity="error",
                            path=file_path,
                            line=node.lineno,
                            message=f"{target} no longer accepts flat keyword arg(s): {', '.join(bad_params)}",
                            suggestion=f"Wrap options inside {cfg_cls}(...) and pass config=...",
                        )
                    )

            # AC003: 中文宿主漏传 prompt_catalog / profile（仅 AgentRuntimeApp 支持 profile=）
            if "AC003" in active and uses_zh_context and target in cjk_targets:
                if target == "LoopConfig" and id(node) in exempt_loop_cfg_ids:
                    pass
                elif target in _PROFILE_ENABLED_TARGETS:
                    if not _has_non_none_kw(node, ("prompt_catalog", "profile")):
                        findings.append(
                            Finding(
                                rule="AC003",
                                severity="warning",
                                path=file_path,
                                line=node.lineno,
                                message=f"{target}(...) in a CJK file omits prompt_catalog/profile",
                                suggestion=_APP_AC003_SUGGESTION,
                            )
                        )
                elif not _has_non_none_kw(node, ("prompt_catalog",)):
                    findings.append(
                        Finding(
                            rule="AC003",
                            severity="warning",
                            path=file_path,
                            line=node.lineno,
                            message=f"{target}(...) in a CJK file omits prompt_catalog",
                            suggestion=_CATALOG_ONLY_AC003_SUGGESTION,
                        )
                    )

            # AC004: 矛盾 HitlResolution 字面量
            if "AC004" in active and target == "HitlResolution":
                action_val: str | None = None
                approved_val: bool | None = None
                for kw in node.keywords:
                    if kw.arg == "action":
                        action_val = _const_str(kw.value)
                    elif kw.arg == "approved":
                        approved_val = _const_bool(kw.value)
                if (action_val in ("cancel", "revise") and approved_val is True) or (
                    action_val == "confirm" and approved_val is False
                ):
                    findings.append(
                        Finding(
                            rule="AC004",
                            severity="error",
                            path=file_path,
                            line=node.lineno,
                            message=f"Contradictory HitlResolution(action={action_val!r}, approved={approved_val!r})",
                            suggestion="Ensure cancel/revise use approved=False and confirm uses approved=True",
                        )
                    )

        # AC004: 脆弱占位字符串匹配（Compare、str.startswith/endswith/find/index 及常量赋值）
        if "AC004" in active:
            if isinstance(node, ast.Compare) and any(
                isinstance(op, (ast.In, ast.NotIn, ast.Eq, ast.NotEq)) for op in node.ops
            ):
                for expr in (node.left, *node.comparators):
                    text = _const_str(expr)
                    if text and any(pat in text for pat in placeholder_patterns):
                        findings.append(
                            Finding(
                                rule="AC004",
                                severity="warning",
                                path=file_path,
                                line=node.lineno,
                                message=f"Fragile placeholder string match detected: {text!r}",
                                suggestion="Use get_tool_message_result_kind(msg) or is_placeholder_tool_message(msg)",
                            )
                        )
                        break
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("startswith", "endswith", "find", "index")
                and node.args
            ):
                for text in _iter_literal_strings(node.args[0]):
                    if text and any(pat in text for pat in placeholder_patterns):
                        findings.append(
                            Finding(
                                rule="AC004",
                                severity="warning",
                                path=file_path,
                                line=node.lineno,
                                message=f"Fragile placeholder string match detected: {text!r}",
                                suggestion="Use get_tool_message_result_kind(msg) or is_placeholder_tool_message(msg)",
                            )
                        )
                        break
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                for text in _iter_literal_strings(node.value):
                    if text and any(pat in text for pat in placeholder_patterns):
                        findings.append(
                            Finding(
                                rule="AC004",
                                severity="warning",
                                path=file_path,
                                line=node.lineno,
                                message=f"Fragile placeholder string match detected: {text!r}",
                                suggestion="Use get_tool_message_result_kind(msg) or is_placeholder_tool_message(msg)",
                            )
                        )
                        break

    return findings


def _scan_file(
    py_file: Path,
    *,
    rules_map: dict[str, Any],
    enabled_rules: set[str] | None,
) -> list[Finding]:
    try:
        content = py_file.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        return [
            Finding(
                rule="READ_ERROR",
                severity="warning",
                path=str(py_file),
                line=1,
                message=f"Skipped unreadable file: {exc}",
            )
        ]
    return scan_source(
        content,
        file_path=str(py_file),
        migration_map=rules_map,
        enabled_rules=enabled_rules,
    )


def scan_path(
    target: Path,
    *,
    migration_map: dict[str, Any] | None = None,
    enabled_rules: set[str] | None = None,
) -> list[Finding]:
    """扫描单个 Python 文件或目录树（跳过构建/缓存目录，禁用符号链接跟随防环）。"""
    rules_map = migration_map or load_migration_map()
    results: list[Finding] = []
    if target.is_file():
        if target.suffix == ".py":
            results.extend(_scan_file(target, rules_map=rules_map, enabled_rules=enabled_rules))
        return results

    for root, dirs, files in os.walk(target, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        root_path = Path(root)
        for fname in sorted(files):
            if not fname.endswith(".py"):
                continue
            py_file = root_path / fname
            if py_file.is_symlink():
                continue
            results.extend(_scan_file(py_file, rules_map=rules_map, enabled_rules=enabled_rules))
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tidaltolabs.agent_core.compat_check",
        description="Static AST compatibility checker for tidaltolabs-agent-core hosts (AC001-AC004).",
    )
    parser.add_argument("target", help="Python file or directory path to scan")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output findings as JSON")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on any warning or error")
    parser.add_argument(
        "--rules",
        default="",
        help="Comma-separated rule IDs to enable (e.g. AC001,AC002)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主入口。"""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    target = Path(args.target)
    if not target.exists():
        print(f"Target path does not exist: {target}", file=sys.stderr)
        return 2
    enabled = {tok.strip().upper() for tok in args.rules.split(",") if tok.strip()} or None
    findings = scan_path(target, enabled_rules=enabled)
    if args.as_json:
        print(json.dumps([asdict(f) for f in findings], ensure_ascii=False, indent=2))
    else:
        for f in findings:
            suffix = f" ({f.suggestion})" if f.suggestion else ""
            print(f"{f.path}:{f.line}: [{f.rule}/{f.severity}] {f.message}{suffix}")
        if not findings:
            print("No compatibility issues found.")
    has_error = any(f.severity == "error" for f in findings)
    if args.strict and findings:
        return 1
    return 1 if has_error else 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "Finding",
    "load_migration_map",
    "main",
    "scan_path",
    "scan_source",
]
