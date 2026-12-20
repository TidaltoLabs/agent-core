"""上下文压缩纯辅助函数：文本提取、Token 估算、微压缩、配对守卫（防重复 ID 丢结果）与裁剪。"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from tidaltolabs.agent_llm import LlmContentBlock, LlmMessage

from tidaltolabs.agent_core.context import PLACEHOLDER_RESULT_KINDS
from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, LEGACY_MICRO_COMPACT_MARKERS, PromptCatalog

#: 进入档位 1 时收紧保留的近期工具调用轮数
TIGHTENED_KEEP_TOOL_ROUNDS = 2


def _is_placeholder_msg(msg: LlmMessage) -> bool:
    """判定 tool 消息是否为内核生成的占位结果（非真实执行结果）。"""
    meta = msg.metadata
    if not isinstance(meta, Mapping):
        return False
    if meta.get("is_placeholder") is True:
        return True
    raw_kind = meta.get("result_kind")
    return isinstance(raw_kind, str) and raw_kind in PLACEHOLDER_RESULT_KINDS


def extract_message_text(msg: LlmMessage) -> str:
    """统一提取 LlmMessage 的可读内容（覆盖 text/tool_call/tool_result/artifact_ref，跳过 thinking）。"""
    parts: list[str] = []
    for blk in msg.blocks:
        if blk.type == "text" and blk.text:
            parts.append(blk.text)
        elif blk.type == "tool_call":
            args_str = json.dumps(blk.arguments, ensure_ascii=False, sort_keys=True, default=str)
            parts.append(f"[tool_call:{blk.name}({args_str})]")
        elif blk.type == "tool_result" and blk.content:
            parts.append(blk.content)
        elif blk.type == "artifact_ref":
            label = blk.title or blk.task_uid
            parts.append(f"[artifact:{blk.task_type}:{label}]")
    return "\n".join(p for p in parts if p)


def estimate_text_tokens(text: str | None) -> int:
    """保守估算文本 Token 数（中文约 1.5 tokens，其他字符约 0.35 tokens）。"""
    if not text:
        return 0
    zh_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_count = len(text) - zh_count
    return int(zh_count * 1.5 + other_count * 0.35) + 4


def _estimate_single_message_tokens(msg: LlmMessage) -> int:
    total = 12
    for b in msg.blocks:
        if b.type == "text":
            total += estimate_text_tokens(b.text)
        elif b.type == "thinking":
            total += estimate_text_tokens(b.thinking)
        elif b.type == "tool_call":
            total += estimate_text_tokens(f"{b.name}:{b.arguments}")
        elif b.type == "tool_result":
            total += estimate_text_tokens(b.content)
        elif b.type == "artifact_ref":
            total += estimate_text_tokens(f"{b.task_type}:{b.title or b.task_uid}")
    return total


def estimate_messages_tokens(messages: Sequence[LlmMessage]) -> int:
    """估算强类型 `LlmMessage` 消息序列的总 Token 占用。"""
    return sum(_estimate_single_message_tokens(msg) for msg in messages)


def _has_tool_calls(msg: LlmMessage) -> bool:
    return msg.role == "assistant" and any(b.type == "tool_call" for b in msg.blocks)


def _is_tool_role(msg: LlmMessage) -> bool:
    return msg.role == "tool"


def micro_compact_messages(
    messages: Sequence[LlmMessage],
    *,
    keep_recent_tool_rounds: int = 3,
    stub_threshold_chars: int = 400,
    prompt_catalog: PromptCatalog | None = None,
) -> tuple[list[LlmMessage], int]:
    """Layer 1b：将较早轮次的大体积 `tool` 输出折叠为结构化短存根（修复 keep=0 时 -0 切片失效）。"""
    cat = prompt_catalog or DEFAULT_PROMPT_CATALOG
    msg_list = list(messages)
    keep = max(0, int(keep_recent_tool_rounds))
    assistant_tool_indices = [idx for idx, m in enumerate(msg_list) if _has_tool_calls(m)]
    if not assistant_tool_indices:
        return msg_list, 0
    if keep == 0:
        cutoff = len(msg_list)
    elif len(assistant_tool_indices) <= keep:
        return msg_list, 0
    else:
        cutoff = assistant_tool_indices[-keep]

    dedup_markers = (cat.micro_compact_marker, *LEGACY_MICRO_COMPACT_MARKERS)
    compacted_cnt = 0
    out: list[LlmMessage] = []
    for idx, msg in enumerate(msg_list):
        if idx < cutoff and _is_tool_role(msg):
            new_blocks = []
            changed = False
            for b in msg.blocks:
                if (
                    b.type == "tool_result"
                    and len(b.content) > stub_threshold_chars
                    and not any(b.content.startswith(m) for m in dedup_markers)
                ):
                    first_line = next((ln.strip() for ln in b.content.splitlines() if ln.strip()), "")[:120]
                    stub = cat.micro_compact_stub(len(b.content), first_line)
                    new_blocks.append(
                        type(b)(
                            type="tool_result",
                            call_id=b.call_id,
                            name=b.name,
                            content=stub,
                            is_error=b.is_error,
                        )
                    )
                    changed = True
                    compacted_cnt += 1
                else:
                    new_blocks.append(b)
            if changed:
                out.append(LlmMessage(role=msg.role, blocks=tuple(new_blocks), metadata=msg.metadata))
            else:
                out.append(msg)
        else:
            out.append(msg)
    return out, compacted_cnt


def apply_active_window_pruning(
    messages: list[LlmMessage],
    *,
    keep_recent_tool_rounds: int = TIGHTENED_KEEP_TOOL_ROUNDS,
    stub_threshold_chars: int = 400,
    prompt_catalog: PromptCatalog | None = None,
) -> tuple[list[LlmMessage], int]:
    """按预算档位收紧活跃工具窗口，将超出最近保留轮次的较大工具结果替换为紧凑存根。"""
    return micro_compact_messages(
        messages,
        keep_recent_tool_rounds=max(0, int(keep_recent_tool_rounds)),
        stub_threshold_chars=stub_threshold_chars,
        prompt_catalog=prompt_catalog,
    )


def _emit_orphan_tool_result(
    src_msg: LlmMessage,
    blk: LlmContentBlock,
    repaired_body: list[LlmMessage],
) -> None:
    """将无匹配 tool_call 的孤儿 tool_result 块无害转写为 user 文本保留，防止静默吞掉真实结果且保幂等。"""
    label = blk.name or blk.call_id or "unknown"
    text = f"[Orphaned tool result: {label}]\n{blk.content}" if blk.content else f"[Orphaned tool result: {label}]"
    repaired_body.append(LlmMessage.text("user", text))
    if src_msg.metadata:
        repaired_body[-1] = LlmMessage(
            role="user",
            blocks=repaired_body[-1].blocks,
            metadata=dict(src_msg.metadata),
        )


def ensure_tool_call_pairing(
    messages: Sequence[LlmMessage],
    *,
    missing_placeholder: str | None = None,
    merge_system_messages: bool = True,
) -> list[LlmMessage]:
    """协议配对守卫：唯一头部 system、按紧邻窗口就近配对（防跨轮偷配与吞孤儿结果）且重映射重复 call_id。"""
    placeholder = (
        missing_placeholder
        if missing_placeholder is not None
        else DEFAULT_PROMPT_CATALOG.missing_tool_result_placeholder
    )
    system_msgs = [m for m in messages if m.role == "system"]
    body_msgs = [m for m in messages if m.role != "system"]

    used_call_ids: set[str] = set()
    repaired_body: list[LlmMessage] = []
    idx = 0
    n = len(body_msgs)

    while idx < n:
        msg = body_msgs[idx]
        if msg.role == "tool":
            # 位于任何 assistant(tool_call) 窗口之外的孤儿 tool 消息：保留真实结果块不丢弃
            for blk in msg.blocks:
                if blk.type == "tool_result":
                    _emit_orphan_tool_result(msg, blk, repaired_body)
            idx += 1
            continue
        if msg.role != "assistant":
            repaired_body.append(msg)
            idx += 1
            continue

        # 收集紧随当前 assistant 之后的连续 tool 消息窗口，严禁跨轮偷配结果
        win_end = idx + 1
        window_results: list[tuple[LlmMessage, LlmContentBlock]] = []
        while win_end < n and body_msgs[win_end].role == "tool":
            t_msg = body_msgs[win_end]
            for blk in t_msg.blocks:
                if blk.type == "tool_result":
                    window_results.append((t_msg, blk))
            win_end += 1

        call_mappings: list[tuple[str, str, str]] = []
        new_blocks: list[LlmContentBlock] = []
        changed_asst = False
        for blk_idx, b in enumerate(msg.blocks):
            if b.type != "tool_call":
                new_blocks.append(b)
                continue
            orig_id = b.call_id
            eff_id = orig_id if orig_id else f"synthetic_call_{idx}_{blk_idx}"
            if eff_id in used_call_ids:
                seq = 2
                while f"{eff_id}__dup{seq}" in used_call_ids:
                    seq += 1
                eff_id = f"{eff_id}__dup{seq}"
            used_call_ids.add(eff_id)
            if eff_id != orig_id:
                changed_asst = True
                new_blocks.append(
                    LlmContentBlock(
                        type="tool_call",
                        call_id=eff_id,
                        name=b.name,
                        arguments=b.arguments,
                        signature=b.signature,
                    )
                )
            else:
                new_blocks.append(b)
            call_mappings.append((orig_id, eff_id, b.name))

        eff_msg = (
            LlmMessage(role=msg.role, blocks=tuple(new_blocks), metadata=dict(msg.metadata))
            if changed_asst
            else msg
        )
        repaired_body.append(eff_msg)

        consumed = [False] * len(window_results)
        # P1-6：以 (orig_id, tool_name) 追踪真实匹配结果，防止同 call_id 异名工具误删孤儿占位
        matched_real_pairs: set[tuple[str, str]] = set()
        matched_real_ids: set[str] = set()
        for orig_id, eff_id, tc_name in call_mappings:
            match_i: int | None = None
            if orig_id:
                # 四级优先级：同名真实结果 > 无名真实结果 > 同名占位结果 > 无名占位结果
                for w_i, (sm, r_blk) in enumerate(window_results):
                    if (
                        not consumed[w_i]
                        and r_blk.call_id == orig_id
                        and r_blk.name == tc_name
                        and not _is_placeholder_msg(sm)
                    ):
                        match_i = w_i
                        break
                if match_i is None:
                    for w_i, (sm, r_blk) in enumerate(window_results):
                        if (
                            not consumed[w_i]
                            and r_blk.call_id == orig_id
                            and not r_blk.name
                            and not _is_placeholder_msg(sm)
                        ):
                            match_i = w_i
                            break
                if match_i is None:
                    for w_i, (_sm, r_blk) in enumerate(window_results):
                        if not consumed[w_i] and r_blk.call_id == orig_id and r_blk.name == tc_name:
                            match_i = w_i
                            break
                if match_i is None:
                    for w_i, (_sm, r_blk) in enumerate(window_results):
                        if not consumed[w_i] and r_blk.call_id == orig_id and not r_blk.name:
                            match_i = w_i
                            break
            if match_i is not None:
                consumed[match_i] = True
                src_msg, res_blk = window_results[match_i]
                if not _is_placeholder_msg(src_msg) and orig_id:
                    matched_real_pairs.add((orig_id, tc_name))
                    matched_real_ids.add(orig_id)
                if eff_id == orig_id and len(src_msg.blocks) == 1 and res_blk.call_id == eff_id:
                    repaired_body.append(src_msg)
                else:
                    remapped_blk = (
                        LlmContentBlock(
                            type="tool_result",
                            call_id=eff_id,
                            name=res_blk.name,
                            content=res_blk.content,
                            is_error=res_blk.is_error,
                        )
                        if res_blk.call_id != eff_id
                        else res_blk
                    )
                    repaired_body.append(
                        LlmMessage(role="tool", blocks=(remapped_blk,), metadata=dict(src_msg.metadata))
                    )
            else:
                repaired_body.append(
                    LlmMessage(
                        role="tool",
                        blocks=(
                            LlmContentBlock(
                                type="tool_result",
                                call_id=eff_id,
                                name=tc_name,
                                content=placeholder,
                                is_error=True,
                            ),
                        ),
                        metadata={"result_kind": "pairing_repaired", "is_placeholder": True},
                    )
                )

        # 保留当前窗口内未被消费的孤儿 tool_result 块；仅当同 (call_id, tool_name) 或无名占位命中真实结果时静默丢弃
        for w_i, (src_msg, res_blk) in enumerate(window_results):
            if not consumed[w_i]:
                if _is_placeholder_msg(src_msg) and (
                    (res_blk.call_id, res_blk.name) in matched_real_pairs
                    or (not res_blk.name and res_blk.call_id in matched_real_ids)
                ):
                    continue
                _emit_orphan_tool_result(src_msg, res_blk, repaired_body)

        idx = win_end

    if not system_msgs:
        return repaired_body
    if merge_system_messages and len(system_msgs) > 1:
        merged_sys_text = "\n\n".join(extract_message_text(m) for m in system_msgs if extract_message_text(m))
        return [LlmMessage.text("system", merged_sys_text), *repaired_body]
    return [*system_msgs, *repaired_body]


def find_safe_split_index(msgs: Sequence[LlmMessage], raw_split: int) -> int:
    """调整 Tier 2 摘要切片边界，避免劈开 assistant(tool_call) 与后续 tool(tool_result) 配对。"""
    n = len(msgs)
    idx = max(0, min(raw_split, n))
    if idx == 0 or idx >= n:
        return idx
    if msgs[idx].role != "tool":
        return idx
    back = idx
    while back > 0 and msgs[back].role == "tool":
        back -= 1
    if back > 0:
        return back
    fwd = idx
    while fwd < n and msgs[fwd].role == "tool":
        fwd += 1
    return fwd


def group_atomic_units(msgs: Sequence[LlmMessage]) -> list[list[LlmMessage]]:
    """将非系统消息划分为原子交互组（assistant(tool_call)+紧随 tool 归为同组，防止丢弃半对）。"""
    units: list[list[LlmMessage]] = []
    i = 0
    n = len(msgs)
    while i < n:
        m = msgs[i]
        if _has_tool_calls(m):
            group = [m]
            i += 1
            while i < n and msgs[i].role == "tool":
                group.append(msgs[i])
                i += 1
            units.append(group)
        else:
            units.append([m])
            i += 1
    return units


def truncate_message_to_budget(msg: LlmMessage, max_chars: int, suffix: str) -> LlmMessage:
    """按字符上限等比裁剪单条消息中的 text/tool_result 内容并剔除 thinking 块。"""
    per_block = max(16, max_chars)
    new_blocks: list[LlmContentBlock] = []
    for b in msg.blocks:
        if b.type in ("thinking", "redacted_thinking"):
            continue
        if b.type == "tool_result":
            keep_len = max(0, per_block - len(suffix))
            trimmed = b.content[:keep_len] + suffix if len(b.content) > per_block else b.content
            new_blocks.append(
                LlmContentBlock(
                    type="tool_result",
                    call_id=b.call_id,
                    name=b.name,
                    content=trimmed,
                    is_error=b.is_error,
                )
            )
        elif b.type == "text":
            keep_len = max(0, per_block - len(suffix))
            trimmed = b.text[:keep_len] + suffix if len(b.text) > per_block else b.text
            new_blocks.append(LlmContentBlock(type="text", text=trimmed))
        else:
            new_blocks.append(b)
    if not new_blocks:
        new_blocks.append(LlmContentBlock(type="text", text=suffix.strip()))
    return LlmMessage(role=msg.role, blocks=tuple(new_blocks), metadata=dict(msg.metadata))
