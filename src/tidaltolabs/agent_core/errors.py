"""agent-core 领域异常定义模块。"""

from __future__ import annotations


class CoreError(RuntimeError):
    """控制平面通用异常，携带结构化 error_code。"""

    def __init__(self, error_code: str, message: str, *, status_code: int = 400) -> None:
        self.error_code = error_code
        self.status_code = status_code
        super().__init__(f"[{error_code}] {message}")


class ModeAccessError(CoreError):
    """模式准入或角色越权访问异常。"""

    def __init__(self, message: str, *, error_code: str = "MODE_ACCESS_DENIED") -> None:
        super().__init__(error_code, message, status_code=403)


class ToolPolicyError(CoreError):
    """工具注册或执行违反风险策略异常。"""

    def __init__(self, message: str, *, error_code: str = "TOOL_POLICY_VIOLATION") -> None:
        super().__init__(error_code, message, status_code=403)


class ToolExecutionError(CoreError):
    """工具适配器调用异常。"""

    def __init__(self, message: str, *, error_code: str = "TOOL_EXECUTION_ERROR") -> None:
        super().__init__(error_code, message, status_code=500)
