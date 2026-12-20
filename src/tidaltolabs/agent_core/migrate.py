"""迁移检查 CLI 薄包装入口：`python -m tidaltolabs.agent_core.migrate check <dir>`。"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from tidaltolabs.agent_core.compat_check import main as compat_check_main


def main(argv: Sequence[str] | None = None) -> int:
    """执行迁移检查子命令。"""
    raw = list(argv) if argv is not None else sys.argv[1:]
    if not raw or raw[0] in ("-h", "--help"):
        print("Usage: python -m tidaltolabs.agent_core.migrate check <dir> [--json] [--strict] [--rules ...]")
        return 0 if raw else 2
    if raw[0] != "check":
        print(f"Unsupported migrate subcommand: {raw[0]!r} (expected 'check')", file=sys.stderr)
        return 2
    return compat_check_main(raw[1:])


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
