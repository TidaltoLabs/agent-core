"""校验 Git 标签与 pyproject.toml 版本一致，并提取 CHANGELOG.md 对应版本说明（支持 SemVer 预发布映射 PEP 440）。"""

from __future__ import annotations

import ast
import json
import pathlib
import re
import sys

import tomllib

_TAG_RE = re.compile(r"^v(\d+\.\d+\.\d+)(?:-(alpha|beta|rc)\.(\d+))?$")
_PRE_MAP = {"alpha": "a", "beta": "b", "rc": "rc"}


def _semver_to_pep440(tag: str) -> str | None:
    match = _TAG_RE.fullmatch(tag)
    if not match:
        return None
    base, pre_kind, pre_num = match.groups()
    if pre_kind is None:
        return base
    return f"{base}{_PRE_MAP[pre_kind]}{pre_num}"


def _read_init_version(init_path: pathlib.Path) -> str | None:
    """从包入口 __init__.py 的 AST 中提取顶层字符串常量 __version__。"""
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == "__version__"
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            return stmt.value.value.strip()
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "__version__"
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            return stmt.value.value.strip()
    return None


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: python .github/scripts/release_check.py <tag> <output_notes_path>", file=sys.stderr)
        return 1

    tag = sys.argv[1].strip()
    output_path = pathlib.Path(sys.argv[2])
    expected_pep440 = _semver_to_pep440(tag)
    if expected_pep440 is None:
        print(
            f"Invalid release tag format (expected vX.Y.Z or vX.Y.Z-(alpha|beta|rc).N): {tag!r}",
            file=sys.stderr,
        )
        return 1
    expected_semver = tag[1:]

    pyproject_data = tomllib.loads(pathlib.Path("pyproject.toml").read_text(encoding="utf-8"))
    pkg_version = str(pyproject_data["project"]["version"]).strip()
    if pkg_version != expected_pep440:
        print(
            f"Version mismatch: tag={tag!r} expects {expected_pep440!r}, "
            f"but pyproject.toml has {pkg_version!r}",
            file=sys.stderr,
        )
        return 1

    init_path = pathlib.Path("src/tidaltolabs/agent_core/__init__.py")
    if not init_path.exists():
        print(f"Missing {init_path}", file=sys.stderr)
        return 1
    init_version = _read_init_version(init_path)
    if init_version != expected_pep440:
        print(
            f"Version mismatch: tag={tag!r} expects {expected_pep440!r}, "
            f"but {init_path} __version__ has {init_version!r}",
            file=sys.stderr,
        )
        return 1

    map_path = pathlib.Path("src/tidaltolabs/agent_core/migration_map.json")
    if not map_path.exists():
        print(f"Missing {map_path}", file=sys.stderr)
        return 1
    map_data = json.loads(map_path.read_text(encoding="utf-8"))
    map_version = str(map_data.get("version", "")).strip()
    if map_version != expected_pep440:
        print(
            f"Version mismatch: tag={tag!r} expects {expected_pep440!r}, "
            f"but {map_path} version has {map_version!r}",
            file=sys.stderr,
        )
        return 1

    changelog_path = pathlib.Path("CHANGELOG.md")
    if not changelog_path.exists():
        print("Missing CHANGELOG.md", file=sys.stderr)
        return 1

    changelog = changelog_path.read_text(encoding="utf-8")
    ver_alt = f"(?:{re.escape(expected_semver)}|{re.escape(expected_pep440)})"
    pattern = re.compile(
        rf"^##\s+(?:\[{ver_alt}\](?=\s|$|[(:])|{ver_alt}(?=\s|$))[^\n]*\n(.*?)(?=^##\s+|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(changelog)
    if not match or not match.group(1).strip():
        print(f"CHANGELOG.md does not contain a non-empty section for {expected_semver}", file=sys.stderr)
        return 1

    mirror_hint = (
        "\n<details>\n"
        "<summary>国内 PyPI 镜像同步滞后兜底命令</summary>\n\n"
        "发版后 5–30 分钟内若国内镜像（清华/阿里/腾讯源）尚未同步全部锁步包，可临时补充官方源：\n\n"
        "```bash\n"
        "# uv 项目\n"
        "uv lock --refresh --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match\n"
        "# pip 项目\n"
        f'pip install --upgrade --extra-index-url https://pypi.org/simple "tidaltolabs-agent-core=={expected_pep440}"\n'
        "```\n"
        "</details>\n"
    )
    notes = f"# Release v{expected_semver}\n\n{match.group(1).strip()}\n{mirror_hint}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(notes, encoding="utf-8")
    print(f"Verified release v{expected_semver} (pep440={expected_pep440}) and extracted notes to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
