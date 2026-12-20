"""向后兼容薄垫片：统一从 `tidaltolabs.agent_core.prompts` 包导出中文目录与历史微压缩标记。"""

from tidaltolabs.agent_core.prompts._zh import LEGACY_MICRO_COMPACT_MARKERS, DefaultZhPromptCatalog

__all__ = [
    "LEGACY_MICRO_COMPACT_MARKERS",
    "DefaultZhPromptCatalog",
]
