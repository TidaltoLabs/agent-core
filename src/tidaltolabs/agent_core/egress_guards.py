"""中文语种强约束与未完成将来时出口守卫（PreExitGateHook）。"""

from __future__ import annotations

import inspect
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any

from tidaltolabs.agent_llm import JudgmentInput, JudgmentSpec, Verdict, run_judgment

from tidaltolabs.agent_core.context import AgentContext
from tidaltolabs.agent_core.hooks import ExitAccept, ExitForceContinue, ExitVerdict
from tidaltolabs.agent_core.policy import ModeSpec

logger = logging.getLogger(__name__)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_IDENTIFIER_RE = re.compile(
    r"```[\s\S]*?```"
    r"|`[^`]*`"
    r"|\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b"
    r"|\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)

DEFAULT_LANGUAGE_FALLBACK_REPLY = "抱歉，这条回复在生成时语言出了问题，没能给出中文版本。请把你的问题再发一次。"
_REWRITE_SYSTEM_PROMPT = (
    "你是一个翻译助手。把用户给出的文字改写成简体中文：保持原意与信息完整，保持 Markdown 结构"
    "（列表、加粗、表格、换行）不变；工具名、字段名、ID、代码、专有名词原样保留；"
    "只输出改写后的正文，不要加任何说明、前缀或引号。"
)
_REWRITE_STRICT_SUFFIX = "\n注意：上一次的输出仍然含有大量英文，这一次除必须原样保留的标识符外，必须全部使用简体中文。"

#: 识别回复开头像在承诺「接下来去做」而非基于已获取信息作答
UNFINISHED_OPENING = re.compile(
    r"^[\s>#*\-`]*(好的|好|明白|收到|没问题|行|嗯)?[，,。！!\s]*"
    r"(我来|我这就|我先|我将|我会|我需要|我马上|我去|让我|稍等|马上|这就|我接下来|接下来|下面我|现在(开始|就)|正在(为你|帮你|为您|帮您)|即将)"
)
_DEFAULT_OPENING_WINDOW = 80

UserTextResolverFn = Callable[[AgentContext], str | None]
LanguageEnforcedCallback = Callable[[AgentContext, str, str, bool], Awaitable[None] | None]


def language_ratio(
    user_text: str | None,
    reply: str | None,
    *,
    min_letters: int = 20,
) -> float | None:
    """计算中文回复占比；非中文提问或字母数不足 `min_letters` 时返回 `None`（不介入）。"""
    if not _CJK_RE.search(user_text or ""):
        return None
    prose = _IDENTIFIER_RE.sub(" ", reply or "")
    cjk = len(_CJK_RE.findall(prose))
    latin = len(_LATIN_RE.findall(prose))
    if cjk + latin < min_letters:
        return None
    return cjk / (cjk + latin)


def is_english_dominant(
    user_text: str | None,
    reply: str | None,
    *,
    min_letters: int = 20,
    min_cjk_ratio: float = 0.3,
) -> bool:
    """判断在用户使用中文提问时，回复正文是否以英文为主。"""
    ratio = language_ratio(user_text, reply, min_letters=min_letters)
    return ratio is not None and ratio < min_cjk_ratio


def looks_unfinished(
    text: str | None,
    *,
    opening_window: int = _DEFAULT_OPENING_WINDOW,
    pattern: re.Pattern[str] = UNFINISHED_OPENING,
) -> bool:
    """纯词法判断回复开头是否在输出将来/进行时空头支票（如「好的，我来帮你查…」）。"""
    if not text or not text.strip():
        return False
    return bool(pattern.search(text.strip()[: max(1, opening_window)]))


class ReplyLanguageExitGateHook:
    """出口语种强约束 Hook：中文提问却输出大段英文时，在落库发送前窄范围改写为简体中文。"""

    def __init__(
        self,
        *,
        order: int = 20,
        rewrite_slot: str = "chat.main",
        min_letters: int = 20,
        min_cjk_ratio: float = 0.3,
        max_rewrites: int = 2,
        max_tokens: int = 2048,
        fallback_reply: str = DEFAULT_LANGUAGE_FALLBACK_REPLY,
        user_text_resolver: UserTextResolverFn | None = None,
        on_enforced: LanguageEnforcedCallback | None = None,
        fallback_on_exception: bool = False,
    ) -> None:
        self.order = order
        self._rewrite_slot = rewrite_slot
        self._min_letters = max(1, int(min_letters))
        self._min_cjk_ratio = float(min_cjk_ratio)
        self._max_rewrites = max(1, int(max_rewrites))
        self._max_tokens = max(128, int(max_tokens))
        self._fallback_reply = fallback_reply
        self._user_text_resolver = user_text_resolver
        self._on_enforced = on_enforced
        self._fallback_on_exception = bool(fallback_on_exception)

    async def _notify_enforced(
        self,
        ctx: AgentContext,
        original_text: str,
        final_text: str,
        used_fallback: bool,
    ) -> None:
        """安全触发语言门禁生效回调（兼容同步/异步，回调异常不阻断回复）。"""
        if self._on_enforced is None:
            return
        try:
            res = self._on_enforced(ctx, original_text, final_text, used_fallback)
            if inspect.isawaitable(res):
                await res
        except Exception:
            logger.warning("[agent-core] 回复语言门禁 on_enforced 回调执行失败", exc_info=True)

    def _resolve_user_text(self, ctx: AgentContext) -> str:
        if self._user_text_resolver is not None:
            resolved = self._user_text_resolver(ctx)
            if resolved:
                return str(resolved)
        return str(ctx.latest_user_text or "")

    async def check_exit(self, draft_text: str, mode: ModeSpec, ctx: AgentContext) -> ExitVerdict:
        if not draft_text:
            return ExitAccept(final_text=draft_text)

        user_text = self._resolve_user_text(ctx)
        if not is_english_dominant(
            user_text,
            draft_text,
            min_letters=self._min_letters,
            min_cjk_ratio=self._min_cjk_ratio,
        ):
            return ExitAccept(final_text=draft_text)

        slot = mode.model_slots.get("language_rewrite", self._rewrite_slot)

        def _validate_zh(candidate: Any) -> Verdict:
            text = str(candidate or "").strip()
            if text and not is_english_dominant(
                user_text,
                text,
                min_letters=self._min_letters,
                min_cjk_ratio=self._min_cjk_ratio,
            ):
                return Verdict(ok=True)
            return Verdict(ok=False, feedback=_REWRITE_STRICT_SUFFIX.strip())

        spec = JudgmentSpec(
            name="reply_language_rewrite",
            output="text",
            max_attempts=self._max_rewrites,
            failure_policy="fail_open",
            fallback=lambda: self._fallback_reply,
            validate=_validate_zh,
            max_tokens=self._max_tokens,
            enable_thinking=False,
            temperature=0.0,
        )
        try:
            j_res = await run_judgment(
                spec,
                lambda att, rej: JudgmentInput(
                    instruction=_REWRITE_SYSTEM_PROMPT + (f"\n{rej}" if att > 1 and rej else ""),
                    materials=[("需要改写的原文", draft_text)],
                    directive="请改写为简体中文，只输出改写后的正文。",
                ),
                router=ctx.llm,
                slot=slot,
            )
        except Exception:
            if self._fallback_on_exception:
                logger.warning("[agent-core] 回复语言门禁改写异常（回落固定中文兜底）", exc_info=True)
                await self._notify_enforced(ctx, draft_text, self._fallback_reply, True)
                return ExitAccept(final_text=self._fallback_reply)
            logger.warning("[agent-core] 回复语言门禁改写异常（Fail-Open 放行原回复）", exc_info=True)
            return ExitAccept(final_text=draft_text)

        if j_res.outcome == "ok" and isinstance(j_res.value, str):
            rewritten = j_res.value.strip()
            await self._notify_enforced(ctx, draft_text, rewritten, False)
            return ExitAccept(final_text=rewritten)
        if j_res.error == "exception":
            if self._fallback_on_exception:
                logger.warning("[agent-core] 回复语言门禁改写调用失败（回落固定中文兜底）", exc_info=j_res.exception)
                await self._notify_enforced(ctx, draft_text, self._fallback_reply, True)
                return ExitAccept(final_text=self._fallback_reply)
            logger.warning("[agent-core] 回复语言门禁改写调用失败（Fail-Open 放行原回复）", exc_info=j_res.exception)
            return ExitAccept(final_text=draft_text)
        fallback_text = str(j_res.value or self._fallback_reply)
        await self._notify_enforced(ctx, draft_text, fallback_text, True)
        return ExitAccept(final_text=fallback_text)


class UnfinishedTenseExitGateHook:
    """出口完成态检查 Hook：拦截「我接下来会帮你查…」类未完成将来时草稿并催促收敛。"""

    def __init__(
        self,
        *,
        order: int = 15,
        opening_window: int = _DEFAULT_OPENING_WINDOW,
        pattern: re.Pattern[str] = UNFINISHED_OPENING,
        require_tool_activity: bool = False,
        nudge_message: str = (
            "[系统检查] 你刚才的草稿仍处于「即将/正在处理」的将来时口吻，像尚未执行完。"
            "请直接基于已经拿到的工具结果或确认事实，给出已完成态的明确答复；"
            "若确实还需要调用工具才能完成，请立即发起工具调用。"
        ),
    ) -> None:
        self.order = order
        self._opening_window = max(1, int(opening_window))
        self._pattern = pattern
        self._require_tool_activity = require_tool_activity
        self._nudge_message = nudge_message

    async def check_exit(self, draft_text: str, mode: ModeSpec, ctx: AgentContext) -> ExitVerdict:
        if self._require_tool_activity:
            wm = ctx.working_memory
            has_activity = bool(
                ctx.executed_tool_steps
                or wm.read_cache
                or wm.failed_signatures
                or wm.tripped_scopes
            )
            if not has_activity:
                return ExitAccept(final_text=draft_text)

        if looks_unfinished(draft_text, opening_window=self._opening_window, pattern=self._pattern):
            return ExitForceContinue(nudge_message=self._nudge_message)
        return ExitAccept(final_text=draft_text)
