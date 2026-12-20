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
    TokenUsage,
    coerce_llm_message,
    run_judgment,
)

from tidaltolabs.agent_core.compaction_helpers import (
    TIGHTENED_KEEP_TOOL_ROUNDS,
    apply_active_window_pruning,
    ensure_tool_call_pairing,
    estimate_messages_tokens,
    estimate_text_tokens,
    extract_message_text,
    find_safe_split_index,
    group_atomic_units,
    micro_compact_messages,
    truncate_message_to_budget,
)
from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog
from tidaltolabs.agent_core.sanitizer import TextSanitizer

#: 4 档位上下文预算策略（0=直通 / 1=收紧近期工具保留数 / 2=触发滚动摘要 / 3=诚实无工具降级）
BudgetTier = Literal[0, 1, 2, 3]
#: 压缩至少需省下 5% Token 才判定为有效收益，防止压不动的大消息引发每轮空转
MIN_COMPACT_GAIN_RATIO = 0.05


@dataclass(frozen=True, kw_only=True)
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
    usage: TokenUsage | None = None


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

        split_idx = find_safe_split_index(msgs, len(msgs) - keep_cnt)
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
        summary_usage: TokenUsage | None = None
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
            if j_res.raw is not None and j_res.raw.usage is not None:
                summary_usage = j_res.raw.usage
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
            usage=summary_usage,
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
                        merge_system_messages=False,
                    ),
                    False,
                )
            return msg_list, False

        cat = self._catalog
        out: list[LlmMessage] = list(msg_list)
        trimmed = False
        # 计算全部前导 system 消息数量，避免硬编码跳过 1 条导致多 system 消息被误改
        leading_sys = 0
        for m in out:
            if m.role == "system":
                leading_sys += 1
            else:
                break
        keep_tail = min(2, max(0, len(out) - leading_sys))
        end_idx = max(leading_sys, len(out) - keep_tail)

        # 第 1 级：压窄早期 tool_result
        for idx in range(leading_sys, end_idx):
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
            for idx in range(leading_sys, len(out)):
                if estimate_messages_tokens(out) <= limit:
                    break
                m = out[idx]
                if m.role == "system":
                    continue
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
            for idx in range(leading_sys, end_idx):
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

        # 第 4 级：按原子交互组丢弃最老非系统历史（保留全部前导 system 消息），直至严格 <= limit
        if estimate_messages_tokens(out) > limit:
            sys_head: list[LlmMessage] = []
            for m in out:
                if m.role == "system":
                    sys_head.append(m)
                else:
                    break
            body = out[len(sys_head) :]
            units = group_atomic_units(body)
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
                    out[idx] = truncate_message_to_budget(m, est_chars, cat.overflow_text_truncated_suffix)
                    trimmed = True
                # 若仍略超（例如中文 1.5 tokens/char），继续二分收缩
                shrink_cap = 200
                while estimate_messages_tokens(out) > limit and shrink_cap >= 16:
                    for idx in range(len(sys_head), len(out)):
                        if estimate_messages_tokens(out) <= limit:
                            break
                        out[idx] = truncate_message_to_budget(
                            out[idx],
                            shrink_cap,
                            cat.overflow_text_truncated_suffix,
                        )
                    shrink_cap //= 2

        if ensure_pairing and out:
            out = ensure_tool_call_pairing(
                out,
                missing_placeholder=self._catalog.missing_tool_result_placeholder,
                merge_system_messages=False,
            )
        return out, trimmed


__all__ = [
    "MIN_COMPACT_GAIN_RATIO",
    "TIGHTENED_KEEP_TOOL_ROUNDS",
    "BudgetAccount",
    "BudgetTier",
    "CompactionConfig",
    "CompactionOutcome",
    "ContextGovernance",
    "apply_active_window_pruning",
    "compaction_helped",
    "decide_budget_tier",
    "ensure_tool_call_pairing",
    "estimate_messages_tokens",
    "estimate_text_tokens",
    "estimate_tools_tokens",
    "extract_message_text",
    "micro_compact_messages",
]
