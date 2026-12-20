"""控制平面运行时上下文、正交用量与产物追踪器及工具调用载体。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from tidaltolabs.agent_llm import LlmMessage, TokenUsage
from tidaltolabs.agent_protocol import SseEventFrame

from tidaltolabs.agent_core.memory import LoopWorkingMemory

if TYPE_CHECKING:
    from tidaltolabs.agent_core.app import DispatchPayloadStore
    from tidaltolabs.agent_core.policy import ModeSpec

#: 工具返回语义类别（与 `tidaltolabs-agent-protocol>=1.2.0rc1` 的 `ToolResultKind` 完全同构，兼容 `1.1.0`）
ToolResultKind = Literal[
    "executed",
    "hitl_waiting",
    "hitl_sibling_skipped",
    "cancelled",
    "aborted",
    "pairing_repaired",
]
TOOL_RESULT_KINDS: tuple[ToolResultKind, ...] = (
    "executed",
    "hitl_waiting",
    "hitl_sibling_skipped",
    "cancelled",
    "aborted",
    "pairing_repaired",
)
#: 内核生成的非真实执行占位结果类别集合
PLACEHOLDER_RESULT_KINDS: frozenset[str] = frozenset(k for k in TOOL_RESULT_KINDS if k != "executed")


def is_placeholder_tool_message(msg: LlmMessage) -> bool:
    """判断 tool 消息是否为内核生成的占位结果（兼容 is_placeholder、placeholder 与 result_kind/resultKind）。"""
    meta = msg.metadata
    if not isinstance(meta, Mapping):
        return False
    if meta.get("is_placeholder") is True or meta.get("placeholder") is True:
        return True
    raw_kind = meta.get("result_kind") or meta.get("resultKind")
    return isinstance(raw_kind, str) and raw_kind in PLACEHOLDER_RESULT_KINDS

EventSink = Callable[[str, dict[str, Any]], Awaitable[None]]
ResourceExtractor = Callable[[SseEventFrame], Iterable[tuple[str, str]]]

#: 严禁经外部 `metadata` 透传进系统提示词前缀的保留键集合（匹配时执行 casefold）
RESERVED_METADATA_KEYS: frozenset[str] = frozenset(
    {"system_prefix_override", "guard_system_prefix_append"}
)
_RESERVED_METADATA_KEYS_FOLDED: frozenset[str] = frozenset(k.casefold() for k in RESERVED_METADATA_KEYS)


def strip_reserved_metadata(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """复制外部 metadata 并按 casefold 剥离系统前缀保留键，防止非受信任入参劫持系统提示词。"""
    if not raw:
        return {}
    return {
        k: v
        for k, v in raw.items()
        if not (isinstance(k, str) and k.casefold() in _RESERVED_METADATA_KEYS_FOLDED)
    }


class FrozenDict(dict[Any, Any]):
    """不可变 dict 子类：兼容 json.dumps/jsonschema/asdict/deepcopy，原地写操作抛 TypeError。"""

    def _readonly(self, *_args: Any, **_kwargs: Any) -> Any:
        raise TypeError("FrozenDict does not support item assignment or mutation")

    __setitem__ = _readonly
    __delitem__ = _readonly
    clear = _readonly
    pop = _readonly
    popitem = _readonly
    setdefault = _readonly
    update = _readonly
    __ior__ = _readonly

    def __copy__(self) -> dict[Any, Any]:
        return dict(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> FrozenDict:
        import copy

        # 先创建空壳并登记 memo 防止自环 RecursionError，再用基类写入保留只读语义
        copied = FrozenDict()
        memo[id(self)] = copied
        for k, v in self.items():
            dict.__setitem__(copied, copy.deepcopy(k, memo), copy.deepcopy(v, memo))
        return copied


class FrozenList(list[Any]):
    """不可变 list 子类：兼容 json.dumps/jsonschema/asdict/deepcopy，原地写操作抛 TypeError。"""

    def _readonly(self, *_args: Any, **_kwargs: Any) -> Any:
        raise TypeError("FrozenList does not support item assignment or mutation")

    __setitem__ = _readonly
    __delitem__ = _readonly
    append = _readonly
    extend = _readonly
    insert = _readonly
    pop = _readonly
    remove = _readonly
    clear = _readonly
    sort = _readonly
    reverse = _readonly
    __iadd__ = _readonly
    __imul__ = _readonly

    def __copy__(self) -> list[Any]:
        return list(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> FrozenList:
        import copy

        # 先创建空壳并登记 memo 防止自环 RecursionError，再用基类写入保留只读语义
        copied = FrozenList()
        memo[id(self)] = copied
        for item in self:
            list.append(copied, copy.deepcopy(item, memo))
        return copied


def freeze_json_value(value: Any) -> Any:
    """递归冻结可变容器为兼容 stdlib/jsonschema 的只读子类，并将 bytearray 转为 bytes。"""
    if isinstance(value, (Mapping, MappingProxyType)):
        return FrozenDict({k: freeze_json_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return FrozenList(freeze_json_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(freeze_json_value(item) for item in value)
    if isinstance(value, set):
        return frozenset(freeze_json_value(item) for item in value)
    if isinstance(value, bytearray):
        return bytes(value)
    return value


def thaw_json_value(value: Any) -> Any:
    """将冻结容器还原为可 JSON 序列化的普通 dict/list 深拷贝（bytearray 转为 bytes）。"""
    if isinstance(value, (Mapping, MappingProxyType)):
        return {k: thaw_json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [thaw_json_value(item) for item in value]
    if isinstance(value, bytearray):
        return bytes(value)
    return value


def compute_tool_args_hash(tool_name: str, arguments: Mapping[str, Any] | None) -> str:
    """计算工具名与规范化参数的 64 位 SHA-256 十六进制哈希，用于 HITL 审批参数绑定。"""
    canonical = json.dumps(
        {"tool": tool_name, "arguments": dict(arguments or {})},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class TurnUsageState:
    """单轮模型 Token 用量与调用计数共享状态（由 AgentContext.usage 与 TurnState.usage 共享同一实例）。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    llm_calls: int = 0
    executed_tool_steps: int = 0
    subagent_llm_calls: int = 0

    def add_usage(self, usage: TokenUsage | None, *, increment_llm_calls: bool = False) -> None:
        """累加单次模型调用的 Token 消耗（含非负 reasoning_tokens），可选递增 llm_calls。"""
        if increment_llm_calls:
            self.llm_calls += 1
        if usage is None:
            return
        self.prompt_tokens += max(0, int(usage.prompt_tokens))
        self.completion_tokens += max(0, int(usage.completion_tokens))
        self.cached_tokens += max(0, int(usage.cached_tokens))
        self.reasoning_tokens += max(0, int(getattr(usage, "reasoning_tokens", 0) or 0))

    def merge_child_usage(self, child: TurnUsageState) -> None:
        """将子代理消耗合并回父账本（不污染父轮 executed_tool_steps）。"""
        self.prompt_tokens += max(0, int(child.prompt_tokens))
        self.completion_tokens += max(0, int(child.completion_tokens))
        self.cached_tokens += max(0, int(child.cached_tokens))
        self.reasoning_tokens += max(0, int(child.reasoning_tokens))
        self.llm_calls += int(child.llm_calls)
        self.subagent_llm_calls += int(child.llm_calls)

    def to_dict(self) -> dict[str, int]:
        """导出 SSE `done.usage` 契约格式字典（严格 camelCase，禁止 snake_case）。"""
        return {
            "promptTokens": self.prompt_tokens,
            "completionTokens": self.completion_tokens,
            "totalTokens": self.prompt_tokens + self.completion_tokens,
            "cachedTokens": self.cached_tokens,
            "reasoningTokens": self.reasoning_tokens,
        }


def _extract_chart_resources(frame: SseEventFrame) -> Iterable[tuple[str, str]]:
    data = frame.payload.model_dump(by_alias=True, exclude_none=True)
    chart_id = data.get("chartId")
    if isinstance(chart_id, str) and chart_id:
        yield ("chart", chart_id)


def _extract_artifact_resources(frame: SseEventFrame) -> Iterable[tuple[str, str]]:
    data = frame.payload.model_dump(by_alias=True, exclude_none=True)
    artifact_id = data.get("artifactId")
    if isinstance(artifact_id, str) and artifact_id:
        yield ("artifact", artifact_id)
        artifact_type = data.get("artifactType")
        if isinstance(artifact_type, str) and artifact_type:
            yield ("artifact", f"{artifact_type}:{artifact_id}")


def _extract_async_task_resources(frame: SseEventFrame) -> Iterable[tuple[str, str]]:
    data = frame.payload.model_dump(by_alias=True, exclude_none=True)
    task_uid = data.get("taskUid")
    if isinstance(task_uid, str) and task_uid:
        yield ("async_task", task_uid)


def _default_resource_extractors() -> dict[str, list[ResourceExtractor]]:
    return {
        "chart": [_extract_chart_resources],
        "custom_artifact": [_extract_artifact_resources],
        "async_task_created": [_extract_async_task_resources],
    }


@dataclass
class EmittedResourceTracker:
    """开放式已签发资源 ID 追踪器（消除对具体业务 Payload 类型的硬编码 isinstance 嗅探）。"""

    _records: dict[str, set[str]] = field(default_factory=dict)
    _extractors: dict[str, list[ResourceExtractor]] = field(default_factory=_default_resource_extractors)

    def record(self, kind: str, resource_id: str) -> None:
        """登记一条指定类别的已签发资源标识。"""
        if not kind or not resource_id:
            return
        self._records.setdefault(kind, set()).add(resource_id)

    def contains(self, kind: str, resource_id: str) -> bool:
        """判断指定类别下是否已登记该资源标识。"""
        return bool(resource_id and resource_id in self._records.get(kind, ()))

    def ids_for(self, kind: str) -> frozenset[str]:
        """返回指定类别已登记资源标识的不可变集合快照。"""
        return frozenset(self._records.get(kind, ()))

    def register_extractor(self, event_name: str, extractor: ResourceExtractor) -> None:
        """按 SSE 事件名注册自定义资源提取器。"""
        self._extractors.setdefault(event_name, []).append(extractor)

    def observe_frame(self, frame: SseEventFrame) -> None:
        """观测单帧 SSE 事件并按已注册提取器自动登记资源标识。"""
        extractors = self._extractors.get(frame.event)
        if not extractors:
            return
        for extractor in extractors:
            for kind, res_id in extractor(frame):
                self.record(kind, res_id)


@dataclass(frozen=True)
class HitlResolution:
    """用户对 HITL 暂停卡做出的点选、动态表单、多轮修订、自定义输入或取消回执。"""

    request_id: str
    selected_option_id: str = ""
    selected_option_ids: list[str] = field(default_factory=list)
    approved: bool = True
    payload: dict[str, Any] = field(default_factory=dict)
    action: Literal["confirm", "revise", "cancel"] = "confirm"
    custom_input: str | None = None

    def __post_init__(self) -> None:
        # 取消与修订操作均不得携带 approved=True，防止任何下游误判放行高风险工具
        if self.action in ("cancel", "revise") and self.approved:
            object.__setattr__(self, "approved", False)
        elif not self.approved and self.action == "confirm":
            object.__setattr__(self, "action", "cancel")


@dataclass(frozen=True)
class TurnInput:
    """单轮 Agent 执行入口参数。"""

    message: str
    mode: str = "default"
    history: Sequence[LlmMessage | dict[str, Any]] = ()
    context_summary: str | None = None
    hitl_resolution: HitlResolution | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCallRequest:
    """待执行的单次工具调用请求。"""

    call_id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    scope_key: str = "default"


@dataclass
class ToolResult:
    """工具执行统一结构化返回。"""

    ok: bool
    data: Any = None
    text: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    scope_key: str = "default"
    extra_events: list[dict[str, Any]] = field(default_factory=list)
    result_kind: ToolResultKind = "executed"

    @property
    def is_placeholder(self) -> bool:
        """标识当前结果是否为内核生成的占位结果（非真实执行结果）。"""
        return self.result_kind != "executed"


@dataclass
class AgentContext:
    """贯穿 System 0/1/2 全生命周期的运行时上下文。"""

    user_id: str | int
    username: str
    mode: str
    principal: Any
    conversation_uid: str
    run_id: str
    llm: Any
    working_memory: LoopWorkingMemory = field(default_factory=LoopWorkingMemory)
    depth: int = 0
    hitl_resolution: HitlResolution | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)
    turn_id: str = ""
    latest_user_text: str = ""
    active_mode: ModeSpec | None = None
    active_packs: list[str] | None = None
    route_initial_packs: list[str] | None = None
    extra_tool_names: list[str] = field(default_factory=list)
    usage: TurnUsageState = field(default_factory=TurnUsageState)
    emitted_resources: EmittedResourceTracker = field(default_factory=EmittedResourceTracker)
    seen_tool_result_hashes: set[str] = field(default_factory=set)
    hitl_approval_consumed: bool = False
    pack_router_scores: dict[str, float] = field(default_factory=dict)
    pack_router_fallback: bool = False
    dispatch_payload_store: DispatchPayloadStore | None = None
    is_cancelled_fn: Callable[[], Awaitable[bool]] | None = None
    current_step_id: str = ""
    parent_step_id: str | None = None
    subagent_id: str | None = None
    phase: str = ""
    event_sink: EventSink | None = None
    # 服务端受信任的系统前缀覆盖与守卫追加字段（与外部 metadata 物理隔离）
    system_prefix_override: str | None = None
    guard_system_prefix_append: str | None = None
    # 当前轮次 ReAct 步号（由内核每轮复位为 0，并在每步递增时与 TurnState.step 同步）
    step: int = 0
    _approved_tool_calls: dict[tuple[str, str], int] = field(default_factory=dict, repr=False)

    def grant_tool_approval(self, tool_name: str, args_hash: str) -> None:
        """授予一次受参数哈希绑定的高风险工具执行令牌。"""
        key = (tool_name, args_hash)
        self._approved_tool_calls[key] = self._approved_tool_calls.get(key, 0) + 1

    def consume_tool_approval(self, tool_name: str, args_hash: str) -> bool:
        """原子消费一次匹配工具名与参数哈希的执行令牌；不存在时返回 False。"""
        key = (tool_name, args_hash)
        remaining = self._approved_tool_calls.get(key, 0)
        if remaining <= 0:
            return False
        if remaining == 1:
            self._approved_tool_calls.pop(key, None)
        else:
            self._approved_tool_calls[key] = remaining - 1
        return True

    def revoke_tool_approval(self, tool_name: str, args_hash: str) -> None:
        """撤销一次未消费的高风险工具执行令牌（用于异常早退时防止跨调用残余放行）。"""
        key = (tool_name, args_hash)
        remaining = self._approved_tool_calls.get(key, 0)
        if remaining <= 1:
            self._approved_tool_calls.pop(key, None)
        else:
            self._approved_tool_calls[key] = remaining - 1

    async def is_cancelled(self) -> bool:
        """统一异步检查当前轮次是否已被外部取消（供插件及工具安全探测，无需读写私有回调）。"""
        return bool(self.is_cancelled_fn is not None and await self.is_cancelled_fn())

    async def emit_event(self, event_name: str, payload: dict[str, Any]) -> None:
        """向当前活跃运行流推送实时嵌套事件（如 subagent_step / custom_artifact），未绑定流时安全静默返回。"""
        if self.event_sink is not None:
            await self.event_sink(event_name, payload)

    async def emit_custom_artifact(
        self,
        *,
        artifact_id: str,
        artifact_type: str,
        title: str = "",
        mode: Literal["replace", "merge", "append"] = "replace",
        data: dict[str, Any] | None = None,
        schema_version: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """便捷向当前运行流实时推送开放式自定义交付物事件（第 18 类事件 custom_artifact）。"""
        payload: dict[str, Any] = {
            "artifactId": artifact_id,
            "artifactType": artifact_type,
            "title": title,
            "mode": mode,
            "data": dict(data or {}),
        }
        if schema_version is not None:
            payload["schemaVersion"] = schema_version
        if metadata is not None:
            payload["metadata"] = dict(metadata)
        await self.emit_event("custom_artifact", payload)


def resolve_effective_packs(
    ctx: AgentContext,
    route_hints: Mapping[str, Any] | None = None,
) -> tuple[list[str] | None, tuple[str, ...]]:
    """统一解析当前有效工具包与额外解锁工具名（对齐软引导与 frozen_prefix_guard 硬拦截口径）。"""
    packs = ctx.active_packs
    if packs is None:
        raw_packs = route_hints.get("initial_packs") if route_hints is not None else None
        if raw_packs is not None:
            packs = list(raw_packs)
        elif ctx.route_initial_packs is not None:
            packs = list(ctx.route_initial_packs)
    return packs, tuple(ctx.extra_tool_names)
