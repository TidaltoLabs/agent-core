# AGENTS.md

本文件规定 `TidaltoLabs/agent-core`（L1 三层控制平面骨架）的开发约定。

- 所有代码注释、文档与提交说明统一使用 **简体中文**。
- 采用 PEP 420 原生命名空间包（`src/tidaltolabs/` 下严禁放置 `__init__.py`）。
- 严禁耦合 Web 框架（如 FastAPI）、ORM 模型或具体业务领域词表/数据库方言。
- 严格守护 KV 前缀不变性（`messages[0]` 与静态 `tools` 在单轮内字节不变，易变控制信息仅走 `Append-Only` user 后缀）。
