"""KV 前缀不变性守护与三层上下文压缩治理引擎。"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, overload

from tidaltolabs.agent_llm import (
    JudgmentInput,
    JudgmentSpec,
    LlmContentBlock,
    LlmMessage,
    LlmRouter,
    coerce_llm_message,
    run_judgment,
)

from tidaltolabs.agent_core.sanitizer import TextSanitizer

_DEFAULT_ROLLING_SUMMARY_PROMPT = (
    "你是智能助手的上下文记忆压缩器。请将「已有摘要」与「新增历史对话」合并蒸馏为高保真中文工作记忆，"
    "按以下分节紧凑输出（总长度不超过 1200 字）：\n\n"
    "1. 【已确认主体与标识】：保留所有关键实体、ID、句柄与已确认参数。\n"
    "2. 【已核实口径与规则】：记录关键约束、检索条件与口径说明。\n"
    "3. 【关键数值与阶段结论】：必须精确保留数字、时间范围与重要中间结论。\n"
    "4. 【用户偏好与待办】：记录展示偏好及尚未完成的分析任务。\n"
    "5. 【边界与异常记录】：记录无结果条件或权限受限信息。"
)


#: 4 档位上下文预算策略（0=直通 / 1=收紧近期工具保留数 / 2=触发滚动摘要 / 3=诚实无工具降级）
BudgetTier = Literal[0, 1, 2, 3]
#: 压缩至少需省下 5% Token 才判定为有效收益，防止压不动的大消息引发每轮空转
MIN_COMPACT_GAIN_RATIO = 0.05
#: 进入档位 1 时收紧保留的近期工具调用轮数
TIGHTENED_KEEP_TOOL_ROUNDS = 2


@dataclass(frozen=True)
class CompactionConfig:
    """三层压缩阈值与四档位上下文预算比例配置。"""

    tool_output_max_chars: int = 16_000
    micro_compact_trigger_tokens: int = 80_000
    history_compact_trigger_tokens: int = 64_000
    overflow_hard_limit_tokens: int = 111_400
    keep_recent_tool_rounds: int = 3
    keep_recent_history_messages: int = 6
    summary_prompt: str = _DEFAULT_ROLLING_SUMMARY_PROMPT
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
    """Layer 2 跨轮滚动压缩结果。"""

    compacted: bool
    summary: str | None
    kept_history: list[LlmMessage]
    before_tokens: int
    after_tokens: int


def estimate_text_tokens(text: str | None) -> int:
    """保守估算文本 Token 数（中文约 1.5 tokens，其他字符约 0.35 tokens）。"""
    if not text:
        return 0
    zh_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_count = len(text) - zh_count
    return int(zh_count * 1.5 + other_count * 0.35) + 4


def _estimate_single_message_tokens(msg: LlmMessage | Mapping[str, Any]) -> int:
    if isinstance(msg, LlmMessage):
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
        return total

    total = 12 + estimate_text_tokens(str(msg.get("content") or ""))
    if msg.get("tool_calls"):
        total += estimate_text_tokens(str(msg["tool_calls"]))
    return total


def estimate_messages_tokens(messages: Sequence[LlmMessage | Mapping[str, Any]]) -> int:
    """估算 LlmMessage 或 OpenAI dict 消息序列的总 Token 占用。"""
    return sum(_estimate_single_message_tokens(msg) for msg in messages)


def _has_tool_calls(msg: LlmMessage | Mapping[str, Any]) -> bool:
    if isinstance(msg, LlmMessage):
        return msg.role == "assistant" and any(b.type == "tool_call" for b in msg.blocks)
    return msg.get("role") == "assistant" and bool(msg.get("tool_calls"))


def _is_tool_role(msg: LlmMessage | Mapping[str, Any]) -> bool:
    return (msg.role == "tool") if isinstance(msg, LlmMessage) else (msg.get("role") == "tool")


@overload
def micro_compact_messages(
    messages: list[LlmMessage],
    *,
    keep_recent_tool_rounds: int = 3,
    stub_threshold_chars: int = 400,
) -> tuple[list[LlmMessage], int]: ...


@overload
def micro_compact_messages(
    messages: list[dict[str, Any]],
    *,
    keep_recent_tool_rounds: int = 3,
    stub_threshold_chars: int = 400,
) -> tuple[list[dict[str, Any]], int]: ...


def micro_compact_messages(
    messages: list[Any],
    *,
    keep_recent_tool_rounds: int = 3,
    stub_threshold_chars: int = 400,
) -> tuple[list[Any], int]:
    """Layer 1b：将较早轮次的大体积 tool 输出折叠为结构化短存根（兼容 LlmMessage 与 dict）。"""
    assistant_tool_indices = [idx for idx, m in enumerate(messages) if _has_tool_calls(m)]
    if len(assistant_tool_indices) <= keep_recent_tool_rounds:
        return messages, 0

    cutoff = assistant_tool_indices[-keep_recent_tool_rounds]
    compacted_cnt = 0
    out: list[Any] = []
    for idx, msg in enumerate(messages):
        if idx < cutoff and _is_tool_role(msg):
            if isinstance(msg, LlmMessage):
                new_blocks = []
                changed = False
                for b in msg.blocks:
                    if (
                        b.type == "tool_result"
                        and len(b.content) > stub_threshold_chars
                        and not b.content.startswith("[已微压缩")
                    ):
                        first_line = next((ln.strip() for ln in b.content.splitlines() if ln.strip()), "")[:120]
                        stub = f"[已微压缩早期结果 · 原长 {len(b.content)} 字符 · 摘要: {first_line}]"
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
            elif isinstance(msg, Mapping):
                content = str(msg.get("content") or "")
                if len(content) > stub_threshold_chars and not content.startswith("[已微压缩"):
                    first_line = next((ln.strip() for ln in content.splitlines() if ln.strip()), "")[:120]
                    stub = f"[已微压缩早期检索结果 · 原长 {len(content)} 字符 · 摘要: {first_line}]"
                    out.append({**msg, "content": stub})
                    compacted_cnt += 1
                    continue
                out.append(msg)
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
) -> tuple[list[LlmMessage], int]:
    """按预算档位收紧活跃工具窗口，将超出最近保留轮次的较大工具结果替换为紧凑存根。"""
    return micro_compact_messages(
        messages,
        keep_recent_tool_rounds=max(0, int(keep_recent_tool_rounds)),
        stub_threshold_chars=stub_threshold_chars,
    )


DEFAULT_MISSING_TOOL_RESULT_PLACEHOLDER = "[系统补充] 该工具调用未完成或已取消，请不要依赖它的返回值。"


def ensure_tool_call_pairing(
    messages: Sequence[LlmMessage],
    *,
    missing_placeholder: str = DEFAULT_MISSING_TOOL_RESULT_PLACEHOLDER,
    merge_system_messages: bool = True,
) -> list[LlmMessage]:
    """协议配对守卫：保证唯一的头部 system 消息，以及每条 `assistant(tool_calls)` 紧跟对应 `tool` 结果。

    直接操作强类型 `LlmMessage`（完整保留 thinking/image/metadata），解决超窗裁剪、HITL 暂停插话、
    重放重复或用户取消导致的 `tool_calls` ↔ `tool` 失配（避免 vLLM/Qwen 网关 400）。
    """
    system_msgs = [m for m in messages if m.role == "system"]
    body_msgs = [m for m in messages if m.role != "system"]

    # 为每个 call_id 索引首次出现的 tool_result block，收拢时直接就地配对
    indexed_results: dict[str, tuple[int, LlmContentBlock]] = {}
    for idx, msg in enumerate(body_msgs):
        if msg.role != "tool":
            continue
        for blk in msg.blocks:
            if blk.type == "tool_result" and blk.call_id and blk.call_id not in indexed_results:
                indexed_results[blk.call_id] = (idx, blk)

    consumed_call_ids: set[str] = set()
    repaired_body: list[LlmMessage] = []

    for msg in body_msgs:
        if msg.role == "tool":
            # 游离或孤儿 tool 消息不可悬空出现；所有有效结果会随所属 assistant 收拢
            continue
        repaired_body.append(msg)
        if msg.role != "assistant":
            continue
        tc_blocks = [b for b in msg.blocks if b.type == "tool_call" and b.call_id]
        if not tc_blocks:
            continue
        for tc in tc_blocks:
            hit = indexed_results.get(tc.call_id)
            if hit is not None and tc.call_id not in consumed_call_ids:
                consumed_call_ids.add(tc.call_id)
                _src_idx, res_blk = hit
                repaired_body.append(LlmMessage(role="tool", blocks=(res_blk,)))
            else:
                repaired_body.append(
                    LlmMessage(
                        role="tool",
                        blocks=(
                            LlmContentBlock(
                                type="tool_result",
                                call_id=tc.call_id,
                                name=tc.name,
                                content=missing_placeholder,
                                is_error=True,
                            ),
                        ),
                    )
                )

    if not system_msgs:
        return repaired_body
    if merge_system_messages and len(system_msgs) > 1:
        merged_sys_text = "\n\n".join(m.plain_text() for m in system_msgs if m.plain_text())
        return [LlmMessage.text("system", merged_sys_text), *repaired_body]
    return [*system_msgs, *repaired_body]


class ContextGovernance:
    """前缀保鲜上下文构造器与三层压缩引擎。"""

    def __init__(
        self,
        config: CompactionConfig | None = None,
        *,
        sanitizer: TextSanitizer | None = None,
    ) -> None:
        self._cfg = config or CompactionConfig()
        self._sanitizer = sanitizer or TextSanitizer()

    def compact_tool_output(self, text: str, *, max_chars: int | None = None) -> str:
        """Layer 1a：单次工具返回结构化字符截断。"""
        limit = max(800, int(max_chars or self._cfg.tool_output_max_chars))
        if len(text) <= limit:
            return text
        head_len = limit - 100
        omitted = len(text) - head_len
        return f"{text[:head_len]}\n\n... [已自动折叠超长内容，省略 {omitted} 字符，请缩小查询范围后重试]"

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
            msgs.append(LlmMessage.text("user", f"【历史对话工作记忆摘要】\n{context_summary}"))
            msgs.append(LlmMessage.text("assistant", "已了解历史对话核心上下文，请继续。"))

        for h in history:
            msgs.append(coerce_llm_message(h))

        suffix_parts = [p.strip() for p in user_suffix_blocks if p and p.strip()]
        full_user = user_message.strip()
        if suffix_parts:
            full_user = f"{full_user}\n\n" + "\n\n".join(suffix_parts)
        msgs.append(LlmMessage.text("user", full_user))
        return msgs

    @overload
    def maybe_micro_compact(
        self,
        messages: list[LlmMessage],
        *,
        trigger_tokens: int | None = None,
    ) -> tuple[list[LlmMessage], int]: ...

    @overload
    def maybe_micro_compact(
        self,
        messages: list[dict[str, Any]],
        *,
        trigger_tokens: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]: ...

    def maybe_micro_compact(
        self,
        messages: list[Any],
        *,
        trigger_tokens: int | None = None,
    ) -> tuple[list[Any], int]:
        """Layer 1b：高水位微压缩，未超阈值前严格保持 Append-Only 前缀不变。"""
        threshold = max(64, int(trigger_tokens or self._cfg.micro_compact_trigger_tokens))
        if estimate_messages_tokens(messages) < threshold:
            return messages, 0
        return micro_compact_messages(
            messages,
            keep_recent_tool_rounds=self._cfg.keep_recent_tool_rounds,
        )

    def _fallback_summary(self, existing_summary: str | None, delta_msgs: Sequence[LlmMessage]) -> str:
        lines: list[str] = []
        if existing_summary:
            lines.append(existing_summary[:2500])
        lines.append("【早期对话要点兜底归档】")
        for m in delta_msgs:
            role_lbl = "用户" if m.role == "user" else "助手"
            snippet = " ".join(m.plain_text().split())[:220]
            if snippet:
                lines.append(f"- {role_lbl}：{snippet}")
        return self._sanitizer.sanitize_text("\n".join(lines), max_len=6000)

    async def maybe_compact_history(
        self,
        *,
        llm: LlmRouter,
        compactor_slot: str,
        existing_summary: str | None,
        history: Sequence[LlmMessage | dict[str, Any]],
        force: bool = False,
    ) -> CompactionOutcome:
        """Layer 2：跨轮滚动摘要压缩（失败时自动降级确定性规则摘要）。"""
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

        delta = msgs[:-keep_cnt]
        kept = msgs[-keep_cnt:]
        delta_text = "\n".join(f"[{m.role}] {m.plain_text()[:800]}" for m in delta if m.plain_text().strip())

        summary_text: str | None = None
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
                    instruction=self._cfg.summary_prompt,
                    materials=[
                        ("已有摘要", existing_summary or "（无）"),
                        ("新增历史对话", delta_text),
                    ],
                    directive="请合并输出蒸馏后的工作记忆摘要。",
                ),
                router=llm,
                slot=compactor_slot,
            )
            if j_res.outcome == "ok" and isinstance(j_res.value, str) and j_res.value.strip():
                summary_text = self._sanitizer.sanitize_text(j_res.value.strip(), max_len=6000)
        except Exception:
            summary_text = None

        if not summary_text:
            summary_text = self._fallback_summary(existing_summary, delta)

        after_tokens = estimate_text_tokens(summary_text) + estimate_messages_tokens(kept)
        return CompactionOutcome(
            compacted=True,
            summary=summary_text,
            kept_history=kept,
            before_tokens=before_tokens,
            after_tokens=after_tokens,
        )

    @overload
    def enforce_overflow_guard(
        self,
        messages: list[LlmMessage],
        *,
        hard_limit_tokens: int | None = None,
        ensure_pairing: bool = False,
    ) -> tuple[list[LlmMessage], bool]: ...

    @overload
    def enforce_overflow_guard(
        self,
        messages: list[dict[str, Any]],
        *,
        hard_limit_tokens: int | None = None,
        ensure_pairing: bool = False,
    ) -> tuple[list[dict[str, Any]], bool]: ...

    def enforce_overflow_guard(
        self,
        messages: list[Any],
        *,
        hard_limit_tokens: int | None = None,
        ensure_pairing: bool = False,
    ) -> tuple[list[Any], bool]:
        """Layer 3：发送大模型前的防超窗硬熔断，压窄早期非系统消息防止请求报错（兼容 LlmMessage 与 dict）。"""
        limit = int(hard_limit_tokens if hard_limit_tokens is not None else self._cfg.overflow_hard_limit_tokens)
        if estimate_messages_tokens(messages) <= limit:
            if ensure_pairing and messages and all(isinstance(m, LlmMessage) for m in messages):
                return ensure_tool_call_pairing(messages), False
            return messages, False

        out: list[Any] = [dict(m) if isinstance(m, Mapping) else m for m in messages]
        trimmed = False
        keep_tail = min(2, max(0, len(out) - 1))
        end_idx = max(1, len(out) - keep_tail)

        # 第一步：优先压窄较早的 tool 返回值，保留 messages[0] 系统前缀与尾部最新交互
        for idx in range(1, end_idx):
            if estimate_messages_tokens(out) <= limit:
                break
            m = out[idx]
            if isinstance(m, LlmMessage) and m.role == "tool":
                new_blocks = []
                for b in m.blocks:
                    if b.type == "tool_result":
                        new_blocks.append(
                            LlmContentBlock(
                                type="tool_result",
                                call_id=b.call_id,
                                name=b.name,
                                content="[因上下文接近硬上限，早期工具详情已压窄]",
                                is_error=b.is_error,
                            )
                        )
                    else:
                        new_blocks.append(b)
                out[idx] = (
                    LlmMessage(role="tool", blocks=tuple(new_blocks), metadata=m.metadata)
                    if new_blocks
                    else LlmMessage.text("tool", "[因上下文接近硬上限，早期工具详情已压窄]")
                )
                trimmed = True
            elif isinstance(m, dict) and m.get("role") == "tool":
                content = str(m.get("content") or "")
                if len(content) > 220:
                    out[idx] = {**m, "content": "[因上下文接近硬上限，早期工具详情已压窄]"}
                    trimmed = True

        # 第二步：若仍超硬上限，按序裁短早期非系统 user/assistant 消息正文
        if estimate_messages_tokens(out) > limit:
            for idx in range(1, end_idx):
                if estimate_messages_tokens(out) <= limit:
                    break
                m = out[idx]
                if isinstance(m, LlmMessage) and m.role in ("user", "assistant"):
                    plain = m.plain_text()
                    if len(plain) > 600:
                        tc_blocks = tuple(b for b in m.blocks if b.type == "tool_call")
                        if tc_blocks:
                            # 保留全部 tool_call blocks，避免破坏协议配对
                            out[idx] = LlmMessage(
                                role=m.role,
                                blocks=(LlmContentBlock(type="text", text=f"{plain[:480]}...\n[已截断]"),)
                                + tc_blocks,
                                metadata=m.metadata,
                            )
                        else:
                            out[idx] = LlmMessage.text(m.role, f"{plain[:480]}...\n[已截断]")
                        trimmed = True
                elif isinstance(m, dict) and m.get("role") in ("user", "assistant"):
                    content = str(m.get("content") or "")
                    if len(content) > 600:
                        out[idx] = {**m, "content": f"{content[:480]}...\n[已截断]"}
                        trimmed = True

        if ensure_pairing and out and all(isinstance(m, LlmMessage) for m in out):
            out = ensure_tool_call_pairing(out)
        return out, trimmed
