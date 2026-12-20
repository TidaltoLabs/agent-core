"""工具批处理辅助函数与步骤展示数据契约（供 tool_batch 与 kernel 共享）。"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

from tidaltolabs.agent_llm import LlmContentBlock, LlmMessage, ToolCall
from tidaltolabs.agent_protocol import HitlRequestPayload

from tidaltolabs.agent_core.compaction import extract_message_text
from tidaltolabs.agent_core.context import (
    PLACEHOLDER_RESULT_KINDS,
    TOOL_RESULT_KINDS,
    AgentContext,
    EventSink,
    FrozenDict,
    FrozenList,
    ToolCallRequest,
    ToolResultKind,
)
from tidaltolabs.agent_core.policy import ModeSpec
from tidaltolabs.agent_core.tools import ToolSpec


def _clone_container(val: Any, _seen: dict[int, Any] | None = None) -> Any:
    """逐元素递归深拷贝可变容器，仅对单个不可拷贝叶子节点回退原引用。"""
    if val is None or isinstance(val, (bool, int, float, str, bytes)):
        return val
    memo = _seen if _seen is not None else {}
    obj_id = id(val)
    if obj_id in memo:
        return memo[obj_id]
    if isinstance(val, FrozenDict):
        # 维持只读外层并登记 memo 防自环；仅当内部存在克隆变化（如混入普通 dict/list）时新建只读壳
        copied_fdict = FrozenDict()
        memo[obj_id] = copied_fdict
        changed = False
        for k, v in val.items():
            ck = _clone_container(k, memo)
            cv = _clone_container(v, memo)
            if ck is not k or cv is not v:
                changed = True
            dict.__setitem__(copied_fdict, ck, cv)
        if not changed:
            memo[obj_id] = val
            return val
        return copied_fdict
    if isinstance(val, FrozenList):
        copied_flist = FrozenList()
        memo[obj_id] = copied_flist
        changed = False
        for item in val:
            ci = _clone_container(item, memo)
            if ci is not item:
                changed = True
            list.append(copied_flist, ci)
        if not changed:
            memo[obj_id] = val
            return val
        return copied_flist
    if isinstance(val, dict):
        copied_dict: dict[Any, Any] = {}
        memo[obj_id] = copied_dict
        for k, v in val.items():
            copied_dict[_clone_container(k, memo)] = _clone_container(v, memo)
        return copied_dict
    if isinstance(val, list):
        copied_list: list[Any] = []
        memo[obj_id] = copied_list
        copied_list.extend(_clone_container(item, memo) for item in val)
        return copied_list
    if isinstance(val, set):
        copied_set: set[Any] = set()
        memo[obj_id] = copied_set
        copied_set.update(_clone_container(item, memo) for item in val)
        return copied_set
    if isinstance(val, tuple):
        return tuple(_clone_container(item, memo) for item in val)
    try:
        return copy.deepcopy(val, memo)
    except Exception:
        return val


def _safe_equal(lhs: Any, rhs: Any) -> bool:
    """带环引用 RecursionError 保护的安全相等比较。"""
    try:
        return bool(lhs == rhs)
    except RecursionError:
        return lhs is rhs


def _merge_dict_three_way(
    target: dict[Any, Any],
    ours: dict[Any, Any],
    snap: dict[Any, Any],
    _seen: set[tuple[int, int, int]] | None = None,
) -> None:
    """相对 snap 执行键级三方合并：保留并发双侧新增/修改子键、尾部 append 及显式删除。"""
    seen = _seen if _seen is not None else set()
    triple = (id(target), id(ours), id(snap))
    if triple in seen:
        return
    seen.add(triple)
    try:
        for k in list(snap.keys()):
            if k not in ours:
                target.pop(k, None)
        for k, o_val in ours.items():
            if k not in snap:
                target[k] = _clone_container(o_val)
                continue
            s_val = snap[k]
            if _safe_equal(o_val, s_val):
                continue
            t_val = target.get(k)
            if (
                isinstance(t_val, dict)
                and not isinstance(t_val, FrozenDict)
                and isinstance(o_val, dict)
                and isinstance(s_val, dict)
            ):
                _merge_dict_three_way(t_val, o_val, s_val, seen)
            elif (
                isinstance(t_val, list)
                and not isinstance(t_val, FrozenList)
                and isinstance(o_val, list)
                and isinstance(s_val, list)
                and len(o_val) >= len(s_val)
                and _safe_equal(o_val[: len(s_val)], s_val)
            ):
                tail = o_val[len(s_val) :]
                if tail:
                    t_val.extend(_clone_container(item) for item in tail)
            else:
                target[k] = _clone_container(o_val)
    finally:
        seen.discard(triple)


def deduplicate_tool_calls(
    tool_calls: Sequence[ToolCall],
    *,
    step: int,
) -> list[tuple[ToolCall, str]]:
    """对同一步空或重复 `tool_call_id` 做确定性重映射，返回 `(去重后 ToolCall, 原始 call_id)` 列表。"""
    used: set[str] = set()
    out: list[tuple[ToolCall, str]] = []
    for idx, tc in enumerate(tool_calls):
        orig_id = tc.id or ""
        base_id = orig_id or f"call_{step}_{idx}"
        eff_id = base_id
        if eff_id in used:
            seq = 2
            while f"{base_id}__dup{seq}" in used:
                seq += 1
            eff_id = f"{base_id}__dup{seq}"
        used.add(eff_id)
        if eff_id == tc.id:
            out.append((tc, orig_id))
        else:
            out.append((replace(tc, id=eff_id), orig_id))
    return out


def build_iso_context(
    ctx: AgentContext,
    *,
    step_id: str,
    event_sink: EventSink,
    entry_tokens: dict[tuple[str, str], int],
) -> tuple[AgentContext, dict[str, Any], dict[str, Any]]:
    """为并发工具构造隔离可变容器的 `AgentContext` 副本，返回 `(iso_ctx, meta_snap, extras_snap)`。"""
    iso_meta = {k: _clone_container(v) for k, v in ctx.metadata.items()}
    iso_extras = {k: _clone_container(v) for k, v in ctx.extras.items()}
    meta_snap = {k: _clone_container(v) for k, v in iso_meta.items()}
    extras_snap = {k: _clone_container(v) for k, v in iso_extras.items()}
    iso_ctx = replace(
        ctx,
        current_step_id=step_id,
        event_sink=event_sink,
        metadata=iso_meta,
        extras=iso_extras,
        active_packs=list(ctx.active_packs) if ctx.active_packs is not None else None,
        extra_tool_names=list(ctx.extra_tool_names),
        pack_router_scores=dict(ctx.pack_router_scores),
        seen_tool_result_hashes=set(ctx.seen_tool_result_hashes),
        _approved_tool_calls=dict(entry_tokens),
    )
    return iso_ctx, meta_snap, extras_snap


def normalize_tool_args(raw_args: Any) -> dict[str, Any]:
    """将工具参数统一归一化为 dict；损坏或非对象 JSON 字符串保留 `_raw` 原文供校验钩子识别。"""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        if not raw_args.strip():
            return {}
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {"_raw": raw_args}
        except Exception:
            return {"_raw": raw_args}
    return {}


def compose_tool_observation(observation_text: str, guidance_note: str | None) -> str:
    """将工具观测文本与后置引导备注去重拼接（供主循环与子代理共用）。"""
    if guidance_note and guidance_note not in observation_text:
        return f"{observation_text}\n\n{guidance_note}" if observation_text else guidance_note
    return observation_text


@dataclass(frozen=True)
class StepPresentation:
    """StepPresentationResolver 返回的动态步骤卡片展示信息。"""

    title: str
    stage: str = ""
    phase: str = ""
    category: str = ""
    args_summary: dict[str, Any] | None = None
    hidden: bool = False
    is_meta: bool = False


StepPresentationResolver = Callable[
    [ToolCallRequest, ToolSpec | None, ModeSpec, AgentContext],
    StepPresentation | None,
]


@dataclass
class ToolBatchOutcome:
    """单步工具调用列表执行完成后的收敛结果。"""

    hitl_paused: bool = False
    hitl_finish_reason: str = "hitl_paused"
    hitl_request: HitlRequestPayload | None = None
    cancelled: bool = False
    aborted: bool = False
    abort_reason: str | None = None
    needs_refresh: bool = False


def make_tool_msg(
    tc: ToolCall,
    content: str,
    *,
    is_error: bool = False,
    result_kind: ToolResultKind = "executed",
    hitl_request_id: str | None = None,
) -> LlmMessage:
    """构造单条标准 tool_result 消息；仅非 executed 占位或带 HITL 请求 ID 时写入 metadata。"""
    meta: dict[str, Any] = {}
    if result_kind != "executed":
        meta["result_kind"] = result_kind
        meta["is_placeholder"] = True
    if hitl_request_id:
        meta["hitl_request_id"] = hitl_request_id
    return LlmMessage(
        role="tool",
        blocks=(
            LlmContentBlock(
                type="tool_result",
                call_id=tc.id,
                name=tc.name,
                content=content,
                is_error=is_error,
            ),
        ),
        metadata=meta,
    )


def get_tool_message_result_kind(msg: LlmMessage) -> ToolResultKind:
    """读取 tool 消息的结构化 result_kind 标记；未标记的历史消息保守视为 executed。"""
    meta = msg.metadata
    raw = meta.get("result_kind") if isinstance(meta, Mapping) else None
    if isinstance(raw, str) and raw in TOOL_RESULT_KINDS:
        return cast(ToolResultKind, raw)
    return "executed"


def is_placeholder_tool_message(msg: LlmMessage) -> bool:
    """判断 tool 消息是否为内核生成的占位结果（兼容仅标记 is_placeholder 或仅标记 result_kind）。"""
    meta = msg.metadata
    if not isinstance(meta, Mapping):
        return False
    if meta.get("is_placeholder") is True:
        return True
    raw_kind = meta.get("result_kind")
    return isinstance(raw_kind, str) and raw_kind in PLACEHOLDER_RESULT_KINDS


def record_observation(tc: ToolCall, tool_msg: LlmMessage, observations_out: list[str]) -> None:
    """使用 extract_message_text 提取工具可读观测摘要并追加至列表。"""
    obs_txt = extract_message_text(tool_msg)
    observations_out.append(f"- {tc.name}: {obs_txt.replace(chr(10), ' ')[:200]}")


def merge_iso_context(
    ctx: AgentContext,
    iso_ctx: AgentContext | None,
    *,
    meta_snap: dict[str, Any] | None = None,
    extras_snap: dict[str, Any] | None = None,
) -> None:
    """将并发隔离子上下文中的渐进披露、审批消费与新增/变更的可变容器安全合并回父上下文。"""
    if iso_ctx is None:
        return
    if iso_ctx.active_packs is not ctx.active_packs and iso_ctx.active_packs is not None:
        merged_packs = (
            list(iso_ctx.active_packs)
            if ctx.active_packs is None
            else list(dict.fromkeys([*ctx.active_packs, *iso_ctx.active_packs]))
        )
        ctx.active_packs = merged_packs
    if iso_ctx.extra_tool_names is not ctx.extra_tool_names and iso_ctx.extra_tool_names:
        ctx.extra_tool_names = list(dict.fromkeys([*ctx.extra_tool_names, *iso_ctx.extra_tool_names]))
    if iso_ctx.seen_tool_result_hashes is not ctx.seen_tool_result_hashes and iso_ctx.seen_tool_result_hashes:
        ctx.seen_tool_result_hashes.update(iso_ctx.seen_tool_result_hashes)
    if iso_ctx.pack_router_scores is not ctx.pack_router_scores and iso_ctx.pack_router_scores:
        ctx.pack_router_scores.update(iso_ctx.pack_router_scores)
    if iso_ctx.hitl_approval_consumed:
        ctx.hitl_approval_consumed = True
    if iso_ctx.metadata is not ctx.metadata and meta_snap is not None:
        _merge_dict_three_way(ctx.metadata, iso_ctx.metadata, meta_snap)
    if iso_ctx.extras is not ctx.extras and extras_snap is not None:
        _merge_dict_three_way(ctx.extras, iso_ctx.extras, extras_snap)
