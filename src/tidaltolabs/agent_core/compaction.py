"""KV 前缀不变性守护与三层上下文压缩治理引擎。"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from tidaltolabs.agent_llm import (
    JudgmentInput,
    JudgmentSpec,
    LlmContentBlock,
    LlmMessage,
    LlmRouter,
    SupportsJudgmentRouter,
    coerce_llm_message,
    run_judgment,
)

from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog
from tidaltolabs.agent_core.prompts_zh import LEGACY_MICRO_COMPACT_MARKERS
from tidaltolabs.agent_core.sanitizer import TextSanitizer

#: 4 档位上下文预算策略（0=直通 / 1=收紧近期工具保留数 / 2=触发滚动摘要 / 3=诚实无工具降级）
BudgetTier = Literal[0, 1, 2, 3]
#: 压缩至少需省下 5% Token 才判定为有效收益，防止压不动的大消息引发每轮空转
MIN_COMPACT_GAIN_RATIO = 0.05
#: 进入档位 1 时收紧保留的近期工具调用轮数
TIGHTENED_KEEP_TOOL_ROUNDS = 2
DEFAULT_MISSING_TOOL_RESULT_PLACEHOLDER = DEFAULT_PROMPT_CATALOG.missing_tool_result_placeholder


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


@dataclass(frozen=True)
class CompactionConfig:
    """三层压缩阈值与四档位上下文预算比例配置。"""

    tool_output_max_chars: int = 16_000
    micro_compact_trigger_tokens: int = 80_000
    history_compact_trigger_tokens: int = 64_000
    overflow_hard_limit_tokens: int = 111_400
    keep_recent_tool_rounds: int = 3
    keep_recent_history_messages: int = 6
    summary_prompt: str | None = None
    soft_budget_ratio: float = 0.35
    mid_budget_ratio: float = 0.50
    hard_budget_ratio: float = 0.85
    min_compact_gain_ratio: float = MIN_COMPACT_GAIN_RATIO
    tightened_keep_tool_rounds: int = TIGHTENED_KEEP_TOOL_ROUNDS
    default_context_window: int = 128_000
    enable_tier1_pruning: bool = True
    enable_tier2_summary: bool = True


@dataclass(frozen=True)
class BudgetAccount:
    """单次模型调用前上下文预算核算结果（把有界的 tools schema 常量偏移纳入分母核查）。"""

    messages_tokens: int
    tools_tokens: int
    window: int

    @property
    def total(self) -> int:
        return self.messages_tokens + self.tools_tokens

    @property
    def ratio(self) -> float:
        """占窗口比例；窗口未知或 <= 0 时保守返回 1.0，宁可误触发压缩也不静默爆窗。"""
        return self.total / self.window if self.window > 0 else 1.0


def estimate_tools_tokens(tools_schema: Sequence[Mapping[str, Any]]) -> int:
    """估算当前可见 tools schema 序列化后的常量 Token 占用。"""
    if not tools_schema:
        return 0
    return estimate_text_tokens(json.dumps(list(tools_schema), ensure_ascii=False))


def decide_budget_tier(
    ratio: float,
    *,
    soft: float = 0.35,
    mid: float = 0.50,
    hard: float = 0.85,
) -> BudgetTier:
    """从高到低判定预算处置档位（0=直通 / 1=收紧工具窗 / 2=摘要压缩 / 3=无工具诚实降级）。"""
    if ratio >= hard:
        return 3
    if ratio >= mid:
        return 2
    if ratio >= soft:
        return 1
    return 0


def compaction_helped(
    before: int,
    after: int,
    *,
    min_gain_ratio: float = MIN_COMPACT_GAIN_RATIO,
) -> bool:
    """校验压缩是否产生足够的信息增益，防止压不动的窗口每轮空烧摘要 LLM。"""
    if before <= 0:
        return False
    return (before - after) / before >= min_gain_ratio


@dataclass(frozen=True)
class CompactionOutcome:
    """Layer 2 跨轮滚动压缩结果（llm_failed 标记真摘要模型故障以激活熔断锁）。"""

    compacted: bool
    summary: str | None
    kept_history: list[LlmMessage]
    before_tokens: int
    after_tokens: int
    llm_failed: bool = False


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


def ensure_tool_call_pairing(
    messages: Sequence[LlmMessage],
    *,
    missing_placeholder: str | None = None,
    merge_system_messages: bool = True,
) -> list[LlmMessage]:
    """协议配对守卫：保证唯一头部 system、tool_call ↔ tool 严格配对、原地复用保幂等与 metadata。"""
    placeholder = (
        missing_placeholder
        if missing_placeholder is not None
        else DEFAULT_PROMPT_CATALOG.missing_tool_result_placeholder
    )
    system_msgs = [m for m in messages if m.role == "system"]
    body_msgs = [m for m in messages if m.role != "system"]

    # 为每个 call_id 索引首次出现的 (源消息, tool_result block)，单块时直接复用原对象以维持对象幂等与 metadata
    indexed_results: dict[str, tuple[LlmMessage, LlmContentBlock]] = {}
    for msg in body_msgs:
        if msg.role != "tool":
            continue
        for blk in msg.blocks:
            if blk.type == "tool_result" and blk.call_id and blk.call_id not in indexed_results:
                indexed_results[blk.call_id] = (msg, blk)

    consumed_call_ids: set[str] = set()
    repaired_body: list[LlmMessage] = []

    for msg_idx, msg in enumerate(body_msgs):
        if msg.role == "tool":
            continue
        if msg.role != "assistant":
            repaired_body.append(msg)
            continue

        has_empty_call_id = any(b.type == "tool_call" and not b.call_id for b in msg.blocks)
        if has_empty_call_id:
            new_blocks: list[LlmContentBlock] = []
            for blk_idx, b in enumerate(msg.blocks):
                if b.type == "tool_call" and not b.call_id:
                    syn_id = f"synthetic_call_{msg_idx}_{blk_idx}"
                    new_blocks.append(
                        LlmContentBlock(
                            type="tool_call",
                            call_id=syn_id,
                            name=b.name,
                            arguments=b.arguments,
                        )
                    )
                else:
                    new_blocks.append(b)
            eff_msg = LlmMessage(role=msg.role, blocks=tuple(new_blocks), metadata=dict(msg.metadata))
        else:
            eff_msg = msg

        repaired_body.append(eff_msg)
        tc_blocks = [b for b in eff_msg.blocks if b.type == "tool_call" and b.call_id]
        if not tc_blocks:
            continue
        for tc in tc_blocks:
            hit = indexed_results.get(tc.call_id)
            if hit is not None and tc.call_id not in consumed_call_ids:
                consumed_call_ids.add(tc.call_id)
                src_msg, res_blk = hit
                if len(src_msg.blocks) == 1:
                    repaired_body.append(src_msg)
                else:
                    repaired_body.append(
                        LlmMessage(role="tool", blocks=(res_blk,), metadata=dict(src_msg.metadata))
                    )
            else:
                repaired_body.append(
                    LlmMessage(
                        role="tool",
                        blocks=(
                            LlmContentBlock(
                                type="tool_result",
                                call_id=tc.call_id,
                                name=tc.name,
                                content=placeholder,
                                is_error=True,
                            ),
                        ),
                    )
                )

    if not system_msgs:
        return repaired_body
    if merge_system_messages and len(system_msgs) > 1:
        merged_sys_text = "\n\n".join(extract_message_text(m) for m in system_msgs if extract_message_text(m))
        return [LlmMessage.text("system", merged_sys_text), *repaired_body]
    return [*system_msgs, *repaired_body]


def _find_safe_split_index(msgs: Sequence[LlmMessage], raw_split: int) -> int:
    """调整 Tier 2 摘要切片边界，避免劈开 assistant(tool_call) 与后续 tool(tool_result) 配对。"""
    n = len(msgs)
    idx = max(0, min(raw_split, n))
    if idx == 0 or idx >= n:
        return idx
    if msgs[idx].role != "tool":
        return idx
    # 优先向前退回至对应 assistant(tool_call) 之前
    back = idx
    while back > 0 and msgs[back].role == "tool":
        back -= 1
    if back > 0 and _has_tool_calls(msgs[back]):
        return back
    if back > 0:
        return back
    # 退至头部仍无合法切点时，向后跨过连续 tool 块
    fwd = idx
    while fwd < n and msgs[fwd].role == "tool":
        fwd += 1
    return fwd


def _group_atomic_units(msgs: Sequence[LlmMessage]) -> list[list[LlmMessage]]:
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


def _truncate_message_to_budget(msg: LlmMessage, max_chars: int, suffix: str) -> LlmMessage:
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


class ContextGovernance:
    """前缀保鲜上下文构造器与三层压缩引擎。"""

    def __init__(
        self,
        config: CompactionConfig | None = None,
        *,
        sanitizer: TextSanitizer | None = None,
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        self._cfg = config or CompactionConfig()
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG
        self._sanitizer = sanitizer or TextSanitizer(prompt_catalog=self._catalog)

    @property
    def config(self) -> CompactionConfig:
        """只读返回当前压缩治理配置。"""
        return self._cfg

    @property
    def prompt_catalog(self) -> PromptCatalog:
        """只读返回当前提示词目录。"""
        return self._catalog

    def compact_tool_output(self, text: str, *, max_chars: int | None = None) -> str:
        """Layer 1a：单次工具返回结构化字符截断。"""
        limit = max(800, int(max_chars or self._cfg.tool_output_max_chars))
        if len(text) <= limit:
            return text
        head_len = limit - 100
        omitted = len(text) - head_len
        return f"{text[:head_len]}{self._catalog.tool_output_truncated(omitted)}"

    def build_initial_messages(
        self,
        *,
        system_prefix: str,
        history: Sequence[LlmMessage | dict[str, Any]],
        user_message: str,
        context_summary: str | None = None,
        user_suffix_blocks: Sequence[str] = (),
    ) -> list[LlmMessage]:
        """构造严格保证前缀 KV 不变性的初始消息序列（易变指令仅写当轮 user 尾部）。"""
        msgs: list[LlmMessage] = [LlmMessage.text("system", system_prefix)]
        if context_summary:
            msgs.append(LlmMessage.text("user", f"{self._catalog.summary_section_header}\n{context_summary}"))
            msgs.append(LlmMessage.text("assistant", self._catalog.summary_ack_reply))

        for h in history:
            msgs.append(coerce_llm_message(h))

        suffix_parts = [p.strip() for p in user_suffix_blocks if p and p.strip()]
        full_user = user_message.strip()
        if suffix_parts:
            full_user = f"{full_user}\n\n" + "\n\n".join(suffix_parts)
        msgs.append(LlmMessage.text("user", full_user))
        return msgs

    def maybe_micro_compact(
        self,
        messages: Sequence[LlmMessage],
        *,
        trigger_tokens: int | None = None,
    ) -> tuple[list[LlmMessage], int]:
        """Layer 1b：高水位微压缩，未超阈值前严格保持 Append-Only 前缀不变。"""
        msg_list = list(messages)
        threshold = max(64, int(trigger_tokens or self._cfg.micro_compact_trigger_tokens))
        if estimate_messages_tokens(msg_list) < threshold:
            return msg_list, 0
        return micro_compact_messages(
            msg_list,
            keep_recent_tool_rounds=self._cfg.keep_recent_tool_rounds,
            prompt_catalog=self._catalog,
        )

    def _fallback_summary(self, existing_summary: str | None, delta_msgs: Sequence[LlmMessage]) -> str:
        cat = self._catalog
        lines: list[str] = []
        if existing_summary:
            lines.append(existing_summary[:2500])
        lines.append(cat.fallback_summary_header)
        role_map = {
            "user": cat.role_label_user,
            "assistant": cat.role_label_assistant,
            "tool": cat.role_label_tool,
        }
        for m in delta_msgs:
            role_lbl = role_map.get(m.role, m.role)
            snippet = " ".join(extract_message_text(m).split())[:220]
            if snippet:
                lines.append(f"- {role_lbl}: {snippet}")
        return self._sanitizer.sanitize_text("\n".join(lines), max_len=6000)

    async def maybe_compact_history(
        self,
        *,
        llm: SupportsJudgmentRouter | LlmRouter,
        compactor_slot: str,
        existing_summary: str | None,
        history: Sequence[LlmMessage | dict[str, Any]],
        force: bool = False,
    ) -> CompactionOutcome:
        """Layer 2：跨轮滚动摘要压缩（失败时置 llm_failed=True 并降级规则摘要）。"""
        msgs = [coerce_llm_message(m) for m in history]
        before_tokens = estimate_messages_tokens(msgs)
        keep_cnt = max(2, self._cfg.keep_recent_history_messages)

        if not force and before_tokens < self._cfg.history_compact_trigger_tokens:
            return CompactionOutcome(
                compacted=False,
                summary=existing_summary,
                kept_history=msgs,
                before_tokens=before_tokens,
                after_tokens=before_tokens,
            )
        if len(msgs) <= keep_cnt:
            return CompactionOutcome(
                compacted=False,
                summary=existing_summary,
                kept_history=msgs,
                before_tokens=before_tokens,
                after_tokens=before_tokens,
            )

        split_idx = _find_safe_split_index(msgs, len(msgs) - keep_cnt)
        if split_idx <= 0 or split_idx >= len(msgs):
            return CompactionOutcome(
                compacted=False,
                summary=existing_summary,
                kept_history=msgs,
                before_tokens=before_tokens,
                after_tokens=before_tokens,
            )

        delta = msgs[:split_idx]
        kept = msgs[split_idx:]
        delta_text = "\n".join(
            f"[{m.role}] {extract_message_text(m)[:800]}"
            for m in delta
            if extract_message_text(m).strip()
        )

        cat = self._catalog
        eff_prompt = self._cfg.summary_prompt or cat.rolling_summary_prompt
        summary_text: str | None = None
        llm_failed = False
        spec = JudgmentSpec(
            name="context_summary",
            output="text",
            max_attempts=1,
            failure_policy="fail_open",
            max_tokens=1500,
            enable_thinking=False,
            temperature=0.2,
        )
        try:
            j_res = await run_judgment(
                spec,
                lambda _att, _rej: JudgmentInput(
                    instruction=eff_prompt,
                    materials=[
                        (cat.summary_material_existing, existing_summary or cat.summary_empty_value),
                        (cat.summary_material_delta, delta_text),
                    ],
                    directive=cat.summary_directive,
                ),
                router=llm,
                slot=compactor_slot,
            )
            if j_res.outcome == "ok" and isinstance(j_res.value, str) and j_res.value.strip():
                summary_text = self._sanitizer.sanitize_text(j_res.value.strip(), max_len=6000)
            else:
                llm_failed = True
        except Exception:
            summary_text = None
            llm_failed = True

        if not summary_text:
            summary_text = self._fallback_summary(existing_summary, delta)

        after_tokens = estimate_text_tokens(summary_text) + estimate_messages_tokens(kept)
        return CompactionOutcome(
            compacted=True,
            summary=summary_text,
            kept_history=kept,
            before_tokens=before_tokens,
            after_tokens=after_tokens,
            llm_failed=llm_failed,
        )

    def enforce_overflow_guard(
        self,
        messages: Sequence[LlmMessage],
        *,
        hard_limit_tokens: int | None = None,
        ensure_pairing: bool = False,
    ) -> tuple[list[LlmMessage], bool]:
        """Layer 3：4 级防超窗硬保底（tool_result 压窄 -> 剥离 thinking -> 截断文本 -> 丢弃老组/压窄尾消息）。"""
        msg_list = list(messages)
        limit = int(hard_limit_tokens if hard_limit_tokens is not None else self._cfg.overflow_hard_limit_tokens)
        if estimate_messages_tokens(msg_list) <= limit:
            if ensure_pairing and msg_list:
                return (
                    ensure_tool_call_pairing(
                        msg_list,
                        missing_placeholder=self._catalog.missing_tool_result_placeholder,
                    ),
                    False,
                )
            return msg_list, False

        cat = self._catalog
        out: list[LlmMessage] = list(msg_list)
        trimmed = False
        keep_tail = min(2, max(0, len(out) - 1))
        end_idx = max(1, len(out) - keep_tail)

        # 第 1 级：压窄早期 tool_result
        for idx in range(1, end_idx):
            if estimate_messages_tokens(out) <= limit:
                break
            m = out[idx]
            if m.role == "tool":
                new_blocks = [
                    LlmContentBlock(
                        type="tool_result",
                        call_id=b.call_id,
                        name=b.name,
                        content=cat.overflow_tool_narrowed_placeholder,
                        is_error=b.is_error,
                    )
                    if b.type == "tool_result"
                    else b
                    for b in m.blocks
                ]
                out[idx] = (
                    LlmMessage(role="tool", blocks=tuple(new_blocks), metadata=m.metadata)
                    if new_blocks
                    else LlmMessage.text("tool", cat.overflow_tool_narrowed_placeholder)
                )
                trimmed = True

        # 第 2 级：剥离全部非系统消息中的 thinking / redacted_thinking 块
        if estimate_messages_tokens(out) > limit:
            for idx in range(1, len(out)):
                if estimate_messages_tokens(out) <= limit:
                    break
                m = out[idx]
                kept_blocks = tuple(b for b in m.blocks if b.type not in ("thinking", "redacted_thinking"))
                if len(kept_blocks) != len(m.blocks):
                    out[idx] = (
                        LlmMessage(role=m.role, blocks=kept_blocks, metadata=dict(m.metadata))
                        if kept_blocks
                        else LlmMessage.text(m.role, cat.overflow_text_truncated_suffix.strip())
                    )
                    trimmed = True

        # 第 3 级：仅截断早期超长 text 块，原样保留 tool_call/tool_result 等非文本块，禁止重复序列化
        if estimate_messages_tokens(out) > limit:
            keep_chars = max(24, min(480, limit // 4))
            for idx in range(1, end_idx):
                if estimate_messages_tokens(out) <= limit:
                    break
                m = out[idx]
                if m.role in ("user", "assistant"):
                    changed_msg = False
                    kept_text_blocks: list[LlmContentBlock] = []
                    for blk in m.blocks:
                        if blk.type == "text" and len(blk.text) > keep_chars + 40:
                            kept_text_blocks.append(
                                LlmContentBlock(
                                    type="text",
                                    text=f"{blk.text[:keep_chars]}{cat.overflow_text_truncated_suffix}",
                                )
                            )
                            changed_msg = True
                        else:
                            kept_text_blocks.append(blk)
                    if changed_msg:
                        out[idx] = LlmMessage(
                            role=m.role,
                            blocks=tuple(kept_text_blocks),
                            metadata=dict(m.metadata),
                        )
                        trimmed = True

        # 第 4 级：按原子交互组丢弃最老非系统历史，直至严格 <= limit（极端单尾消息仍超则按比例截断）
        if estimate_messages_tokens(out) > limit:
            sys_head = [m for m in out[:1] if m.role == "system"]
            body = out[len(sys_head) :]
            units = _group_atomic_units(body)
            while len(units) > 1 and estimate_messages_tokens([*sys_head, *(m for u in units for m in u)]) > limit:
                units.pop(0)
                trimmed = True
            out = [*sys_head, *(m for u in units for m in u)]

            # 极端单条尾消息仍超限时，按比例收缩 text/tool_result 直到满足 hard_limit_tokens；
            # 若仅剩超大单条 tool_call.arguments，为防破坏合法 JSON 参数结构此处保守保留不截断 arguments。
            if estimate_messages_tokens(out) > limit and len(out) > len(sys_head):
                cur_tokens = estimate_messages_tokens(out)
                sys_tokens = estimate_messages_tokens(sys_head)
                avail_tokens = max(16, limit - sys_tokens - 16 * (len(out) - len(sys_head)))
                ratio = max(0.05, min(0.9, avail_tokens / max(1, cur_tokens - sys_tokens)))
                for idx in range(len(sys_head), len(out)):
                    if estimate_messages_tokens(out) <= limit:
                        break
                    m = out[idx]
                    est_chars = max(32, int(len(extract_message_text(m)) * ratio * 0.8))
                    out[idx] = _truncate_message_to_budget(m, est_chars, cat.overflow_text_truncated_suffix)
                    trimmed = True
                # 若仍略超（例如中文 1.5 tokens/char），继续二分收缩
                shrink_cap = 200
                while estimate_messages_tokens(out) > limit and shrink_cap >= 16:
                    for idx in range(len(sys_head), len(out)):
                        if estimate_messages_tokens(out) <= limit:
                            break
                        out[idx] = _truncate_message_to_budget(
                            out[idx],
                            shrink_cap,
                            cat.overflow_text_truncated_suffix,
                        )
                    shrink_cap //= 2

        if ensure_pairing and out:
            out = ensure_tool_call_pairing(
                out,
                missing_placeholder=self._catalog.missing_tool_result_placeholder,
            )
        return out, trimmed
