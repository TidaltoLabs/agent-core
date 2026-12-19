# AGENTS.md

本文件规定 `TidaltoLabs/agent-core`（L1 水平触发控制平面与执行内核）的开发约定。

- 所有代码注释、文档与提交说明统一使用 **简体中文**。
- 采用 PEP 420 原生命名空间包（`src/tidaltolabs/` 下严禁放置 `__init__.py`）。
- 严禁耦合 Web 框架（如 FastAPI）、ORM 模型或具体业务领域词表/数据库方言。
- **同构内核不变量**：主代理（`ReconcileLoopKernel`）与子代理（`SubagentRunner`）必须共享同一 `ReconcileLoopKernel` + `TurnSpec` 驱动（子代理仅通过 `SubagentFrameProjector` 映射嵌套事件），严禁再维护平行循环。
- **水平触发与故障隔离约定**：每步模型调用前的状态收敛必须通过按 `order` 排序的 `StateReconciler` 实施；决策点 Hook 异常隔离必须严格遵循 `failure_policy`（默认 `fail_open`）。
- **KV 前缀与协议配对不变量**：`messages[0]` 与当前披露的静态 `tools` 在未触发 `refresh_tools` 时必须保持字节不变；`ProtocolPairingReconciler` 必须保证唯一头部 `system` 及 `tool_call ↔ tool_result` 严格配对；`done.telemetry` 必须稳定携带 `phase` 与 `transitions`。
- **版本号映射**：正式版 Git Tag `vX.Y.Z` 对应 `X.Y.Z`；预发布 Git Tag `vX.Y.Z-beta.N` / `vX.Y.Z-rc.N` 对应 PEP 440 `X.Y.ZbN` / `X.Y.ZrcN`。