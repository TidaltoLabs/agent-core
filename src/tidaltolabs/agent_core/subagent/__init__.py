"""深度=1 受控 Subagent 同构执行器与多态调度器聚合导出。"""

from tidaltolabs.agent_core.subagent.dispatcher import (
    PolymorphicSubtaskDispatcher,
    SubtaskCustomHandler,
)
from tidaltolabs.agent_core.subagent.projector import (
    SubagentEventCallback,
    SubagentFrameProjector,
)
from tidaltolabs.agent_core.subagent.runner import (
    SubagentArtifactCollector,
    SubagentResult,
    SubagentRunner,
    SubagentRunnerConfig,
    SubagentSpec,
)

__all__ = [
    "PolymorphicSubtaskDispatcher",
    "SubagentArtifactCollector",
    "SubagentEventCallback",
    "SubagentFrameProjector",
    "SubagentResult",
    "SubagentRunner",
    "SubagentRunnerConfig",
    "SubagentSpec",
    "SubtaskCustomHandler",
]
