"""输出重试策略、终态表面脱敏守卫与结构化防外溢兜底构建器。"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from tidaltolabs.agent_protocol import strip_dangling_chart_placeholders

from tidaltolabs.agent_core.sanitizer import TextSanitizer

# 默认内部推理草稿与未闭合工具协议标记
DEFAULT_INTERNAL_DRAFT_MARKERS: tuple[str, ...] = (
    "内部推理记录",
    "非最终输出",
    "[本轮执行摘要",
    "【本轮执行摘要",
    "[内部执行摘要",
    "[internal reasoning",
)
DEFAULT_UNCLOSED_TOOL_TAG_MARKERS: tuple[str, ...] = (
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "</function>",
)

_DEFAULT_DRAFT_HEADER_LINE_RE = re.compile(
    r"^\s*[\[【][^\n]*(?:本轮执行摘要|内部推理记录|非最终输出|内部执行摘要)[^\]】\n]*[\]】]\s*\n*"
)
_DEFAULT_PRELUDE_BOUNDARY_RE = re.compile(
    r"(?:好的[，,]?\s*(?:我)?)?(?:现在(?:我)?(?:可以|来)(?:给出|整理|输出)(?:完整|最终)?(?:的)?(?:回答|答案|结论)(?:了)?|下面(?:我)?(?:为您)?(?:给出|整理|输出)(?:完整|最终)(?:的)?(?:回答|答案|结论))[。：:]\s*\n+"
)
_DEFAULT_PRELUDE_TECH_SIGNAL_RE = re.compile(
    r"(?:\b(?:tool_call|tool_calls|json|sql|api|rpc)\b|让我结合之前|从结果中我可以确认|调用工具结果)"
)


@dataclass(frozen=True)
class DraftInspection:
    """单步无工具调用输出草稿的质检结果。"""

    is_empty: bool
    is_malformed_draft: bool
    reason: str = ""


@dataclass(frozen=True)
class OutputRetryPolicy:
    """可控的模型空输出 / 内部草稿重试策略（支持外部配置开关热控）。"""

    enabled: bool = True
    max_retries: int = 2
    draft_markers: tuple[str, ...] = DEFAULT_INTERNAL_DRAFT_MARKERS
    tool_tag_markers: tuple[str, ...] = DEFAULT_UNCLOSED_TOOL_TAG_MARKERS

    def inspect_draft(self, text: str | None) -> DraftInspection:
        """检查文本是否为空、包含未闭合工具协议标签或误输出内部执行摘要。"""
        stripped = (text or "").strip()
        if not stripped:
            return DraftInspection(is_empty=True, is_malformed_draft=False, reason="empty_output")
        low = stripped.lower()
        if any(tag in low for tag in self.tool_tag_markers):
            return DraftInspection(is_empty=False, is_malformed_draft=True, reason="unclosed_tool_tag")
        if any(marker in low for marker in self.draft_markers):
            return DraftInspection(is_empty=False, is_malformed_draft=True, reason="internal_draft_marker")
        return DraftInspection(is_empty=False, is_malformed_draft=False, reason="")

    def should_retry(
        self,
        inspection: DraftInspection,
        *,
        retry_count: int,
        has_remaining_step_budget: bool = True,
    ) -> bool:
        """结合开关状态、剩余步数与已重试次数判断是否应当触发模型重生成。"""
        if not self.enabled or not has_remaining_step_budget:
            return False
        if retry_count >= max(0, int(self.max_retries)):
            return False
        return inspection.is_empty or inspection.is_malformed_draft

    def build_retry_instruction(
        self,
        inspection: DraftInspection,
        *,
        executed_tool_steps: int,
    ) -> str:
        """根据异常草稿原因与是否已取证生成聚焦纠偏提示，严禁注入冗余上下文。"""
        if inspection.is_malformed_draft and executed_tool_steps <= 0:
            return (
                "[系统续行提示] 上一步仅输出了内部推理摘要或未闭合工具标签而未实际发起任何工具调用（tool_calls 为空）。"
                "严禁输出「[本轮执行摘要 / 内部推理记录 / 非最终输出]」或假装已调用工具；"
                "请立即真实发起所需的只读工具调用（tool_calls）完成取证后再作答。"
            )
        if inspection.is_malformed_draft:
            return (
                "[系统续行提示] 上一步输出了内部推理草稿而非正式用户回答。"
                "严禁输出「[本轮执行摘要 / 内部推理记录 / 非最终输出]」标记；"
                "请直接基于本轮已取得的真实工具数据，用完整简体中文向用户输出正式结论。"
            )
        return (
            "[系统续行提示] 上一步未输出任何工具调用或正文内容。请立即继续执行所需的业务查询/出图工具，"
            "或直接基于已获取的数据用完整简体中文向用户作答。"
        )


class OutputSurfaceGuard:
    """终态表面净化器：剥离含内部痕迹的 CoT 前言、草稿标签、悬空占位符与技术术语映射。"""

    def __init__(
        self,
        *,
        strip_cot_preamble: bool = True,
        draft_header_pattern: re.Pattern[str] | None = None,
        prelude_boundary_pattern: re.Pattern[str] | None = None,
        prelude_tech_signal_pattern: re.Pattern[str] | None = None,
        mode_term_replacements: Mapping[str, Mapping[str, str]] | None = None,
        mode_term_default_replacement: Mapping[str, str] | None = None,
        mode_term_patterns: Mapping[str, re.Pattern[str]] | None = None,
        sanitizer: TextSanitizer | None = None,
    ) -> None:
        self._strip_cot_preamble = strip_cot_preamble
        self._draft_header_re = draft_header_pattern or _DEFAULT_DRAFT_HEADER_LINE_RE
        self._prelude_boundary_re = prelude_boundary_pattern or _DEFAULT_PRELUDE_BOUNDARY_RE
        self._prelude_tech_signal_re = prelude_tech_signal_pattern or _DEFAULT_PRELUDE_TECH_SIGNAL_RE
        self._mode_term_replacements: dict[str, dict[str, str]] = {
            k: {tk.lower(): tv for tk, tv in v.items()}
            for k, v in (mode_term_replacements or {}).items()
        }
        self._mode_term_default_replacement: dict[str, str] = dict(mode_term_default_replacement or {})
        self._mode_term_patterns: dict[str, re.Pattern[str]] = dict(mode_term_patterns or {})
        self._sanitizer = sanitizer

    def clean(self, text: str | None, *, mode: str = "default") -> str:
        """执行终态正文清洗：剥离 CoT 过渡前言与草稿标头，按模式脱敏偶发技术标识符。"""
        cleaned = str(text or "")
        if not cleaned.strip():
            return cleaned

        if self._strip_cot_preamble:
            for match in self._prelude_boundary_re.finditer(cleaned):
                prefix = cleaned[: match.start()]
                suffix = cleaned[match.end() :].lstrip()
                if prefix.strip() and len(suffix) >= 40 and self._prelude_tech_signal_re.search(prefix):
                    cleaned = suffix
                    break

        cleaned = self._draft_header_re.sub("", cleaned).strip()

        term_map = self._mode_term_replacements.get(mode)
        term_re = self._mode_term_patterns.get(mode)
        if term_re is not None:
            default_term = self._mode_term_default_replacement.get(mode, "内置查询服务")
            mapping_ref = term_map or {}
            cleaned = term_re.sub(
                lambda m: mapping_ref.get(m.group(0).lower(), default_term),
                cleaned,
            )
        elif term_map:
            for raw_term, friendly_term in term_map.items():
                escaped = re.escape(raw_term)
                pat = rf"\b{escaped}\b" if (raw_term.isascii() and raw_term.replace("_", "").isalnum()) else escaped
                cleaned = re.sub(
                    pat,
                    friendly_term,
                    cleaned,
                    flags=re.IGNORECASE,
                )

        if self._sanitizer is not None:
            cleaned = self._sanitizer.sanitize_text(cleaned)
        return cleaned

    def strip_dangling_placeholders(
        self,
        text: str,
        valid_ids: Collection[str],
        *,
        placeholder_pattern: re.Pattern[str] | None = None,
    ) -> str:
        """清除未匹配到真实已签发 ID 的悬空占位符，保持段落整洁。"""
        if not text:
            return text
        if placeholder_pattern is None:
            return strip_dangling_chart_placeholders(text, valid_ids)
        valid_set = {str(cid) for cid in valid_ids if cid}

        def _replace(match: re.Match[str]) -> str:
            cid = match.group(1) if match.lastindex else ""
            return match.group(0) if cid in valid_set else ""

        cleaned = placeholder_pattern.sub(_replace, text)
        return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


@dataclass(frozen=True)
class ModeFallbackProfile:
    """按运行模式隔离的收口总结约束与兜底文案配置。"""

    mode: str
    completed_label: str = "取证查询"
    partial_data_template: str = (
        "针对「{question}」，已完成 **{done_desc}** 相关核查并整理已有视图，完整文字综合结论生成中途被中断。"
    )
    checked_scope_template: str = (
        "针对「{question}」，已核对 **{scope_desc}** 的口径与范围，当前条件下暂未取到匹配的完整明细。"
    )
    empty_abort_template: str = (
        "针对「{question}」，本轮查询在汇总输出前提前中断，暂未取得完整的结果。"
    )
    reason_section_title: str = "受阻与范围说明"
    next_step_suggestion: str = "您可以缩小检索范围或明确具体查询目标与时段后重试。"
    forbid_raw_identifiers: bool = False


DEFAULT_BUSINESS_FALLBACK_PROFILE = ModeFallbackProfile(
    mode="business",
    completed_label="数据核验",
    partial_data_template=(
        "针对「{question}」，已为您查得 **{done_desc}** 的真实统计数据并生成结果视图（部分延伸维度暂未继续展开）。"
    ),
    checked_scope_template=(
        "针对「{question}」，已核对 **{scope_desc}** 的统计口径与可用周期，当前筛选条件下暂未取到匹配的完整明细。"
    ),
    empty_abort_template="针对「{question}」，本轮查询在汇总输出前提前中断，暂未取得完整的统计结果。",
    reason_section_title="口径与范围说明",
    next_step_suggestion=(
        "您可以基于当前结果继续追问（如要求对比、补充图表或导出明细），"
        "或明确具体的统计时段（如最新完整月份、近 7 天 / 近 30 天）与筛选对象后重新查询。"
    ),
    forbid_raw_identifiers=True,
)

DEFAULT_TECHNICAL_FALLBACK_PROFILE = ModeFallbackProfile(
    mode="technical",
    completed_label="只读巡检",
    partial_data_template=(
        "针对「{question}」，本轮已完成 **{done_desc}** 等取证步骤并整理了当前已获取的监控/审计结果视图，"
        "完整文字综合结论生成中途被中断。"
    ),
    checked_scope_template="针对「{question}」，已核查 **{scope_desc}** 等诊断作用域，暂未拉取到完整异常明细。",
    empty_abort_template=(
        "针对「{question}」，本轮未获取到可用的只读诊断数据（取证步骤在调用工具前提前中断或上游数据源暂未返回结果）。"
    ),
    reason_section_title="受阻环节说明",
    next_step_suggestion=(
        "您可以尝试缩小检索时间范围（例如改为「近 24 小时」或「近 7 天」）、"
        "指定具体的组件 / 任务 / 接口路径，或点击重新生成再次发起取证。"
    ),
    forbid_raw_identifiers=False,
)


class StructuredFallbackBuilder:
    """模式隔离的收口总结指令与人性化防外溢兜底文本构建器。"""

    def __init__(
        self,
        *,
        profiles: Mapping[str, ModeFallbackProfile] | None = None,
        default_profile: ModeFallbackProfile = DEFAULT_BUSINESS_FALLBACK_PROFILE,
        surface_guard: OutputSurfaceGuard | None = None,
    ) -> None:
        self._profiles = dict(profiles or {})
        self._default_profile = default_profile
        self._surface_guard = surface_guard or OutputSurfaceGuard()

    def _resolve_profile(self, mode: str) -> ModeFallbackProfile:
        return self._profiles.get(mode, self._default_profile)

    def build_synthesis_prompt(
        self,
        *,
        user_message: str,
        mode: str,
        stop_reason: str,
        resolved_entities: Sequence[str] = (),
        outcome_summaries: Sequence[str] = (),
        checked_scopes: Sequence[str] = (),
        failure_reasons: Sequence[str] = (),
        has_table: bool = False,
        chart_ids: Sequence[str] = (),
        extra_hard_rules: Sequence[str] = (),
    ) -> str:
        """构建结合本轮真实进展与受阻原因的强制收口总结指令。"""
        profile = self._resolve_profile(mode)
        if stop_reason == "circuit_breaker":
            stop_desc = "多次查询/校验受阻触发安全或连续失败熔断，Loop 已主动中断并保留本轮作为最终回复"
        elif stop_reason == "empty_reply":
            stop_desc = "前一步未生成有效正文结论，请直接基于本轮已有工具结果输出完整中文回答"
        else:
            stop_desc = "已达到本轮最大分析步数预算上限，Loop 结束探测并保留本轮作为最终回复"

        lines: list[str] = [
            f"【Loop 中断收口总结指令｜终止原因：{stop_desc}】",
            f"- 用户原始诉求：「{user_message.strip()[:300]}」",
        ]
        if resolved_entities:
            lines.append("- 已确认主体对象：" + "；".join(e for e in resolved_entities if e))
        if outcome_summaries:
            lines.append("- 已取得的真实取证/查询结果：" + "；".join(outcome_summaries))
        elif checked_scopes:
            lines.append("- 已核查的业务主题/作用域：" + "、".join(dict.fromkeys(checked_scopes)))
        if has_table:
            lines.append("- 系统已保存本次最近一次成功查询的结构化明细表供前端展示。")
        if chart_ids:
            markers = "、".join(f"[[chart:{cid}]]" for cid in chart_ids)
            lines.append(f"- 系统已签发可用图表（请在正文中单独成行保留对应标识）：{markers}")

        if failure_reasons:
            dedup_reasons = list(dict.fromkeys(r for r in failure_reasons if r))
            if dedup_reasons:
                lines.append("- 本轮真实受阻原因记录：\n  * " + "\n  * ".join(dedup_reasons))

        hard_rules: list[str] = [
            "1. 请勿再调用或输出任何工具请求。",
            (
                "2. 严禁输出「[本轮执行摘要]」「内部推理记录」「非最终输出」等内部草稿标签，"
                "也严禁照搬笼统固定兜底套话；"
                "必须紧密结合上方用户问题、已查得的真实数据/取证结论与具体受阻原因作答。"
            ),
            (
                "3. 若已有部分主题或明细查出结果，先完整给出已查到的准确结论并单独成行保留 `[[chart:...]]`；"
                "再分条如实说明尚未完成的部分及其具体原因（如权限边界、缺少特定统计维度或口径限制），"
                "并给出 1～2 条贴合当前任务的后续可查建议。"
            ),
        ]
        next_idx = 4
        if profile.forbid_raw_identifiers:
            hard_rules.append(
                f"{next_idx}. 业务视角最高禁令：正文严禁出现任何内部空间编码、"
                "物理表名、英文列名、内部编码句柄或工具函数名。"
            )
            next_idx += 1
        for rule in extra_hard_rules:
            if rule and rule.strip():
                hard_rules.append(f"{next_idx}. {rule.strip()}")
                next_idx += 1
        lines.append("【输出硬性要求】\n" + "\n".join(hard_rules))
        return "\n".join(lines)

    def build_fallback_text(
        self,
        *,
        user_message: str,
        mode: str,
        outcome_summaries: Sequence[str] = (),
        checked_scopes: Sequence[str] = (),
        failure_reasons: Sequence[str] = (),
        has_table: bool = False,
        chart_ids: Sequence[str] = (),
    ) -> str:
        """在总结模型调用失败或仍产出内部草稿时，生成无技术黑话外溢的模式隔离兜底回复。"""
        profile = self._resolve_profile(mode)
        raw_q = user_message.strip()
        q_preview = raw_q[:60] + ("…" if len(raw_q) > 60 else "")

        parts: list[str] = []
        if has_table or chart_ids or outcome_summaries:
            done_items = list(dict.fromkeys(item for item in outcome_summaries if item))
            done_desc = "、".join(done_items) if done_items else profile.completed_label
            parts.append(profile.partial_data_template.format(question=q_preview, done_desc=done_desc))
            if chart_ids:
                parts.extend(f"[[chart:{cid}]]" for cid in chart_ids)
        elif checked_scopes:
            scope_items = list(dict.fromkeys(sc for sc in checked_scopes if sc))
            scope_desc = "、".join(scope_items) if scope_items else "相关业务主题"
            parts.append(profile.checked_scope_template.format(question=q_preview, scope_desc=scope_desc))
        else:
            parts.append(profile.empty_abort_template.format(question=q_preview))

        if failure_reasons:
            dedup_reasons = list(dict.fromkeys(r for r in failure_reasons if r))[:2]
            if dedup_reasons:
                parts.append(f"**{profile.reason_section_title}**：" + "；".join(dedup_reasons) + "。")

        if profile.next_step_suggestion:
            parts.append(f"**后续建议**：{profile.next_step_suggestion}")

        raw_text = "\n\n".join(parts)
        return self._surface_guard.clean(raw_text, mode=mode)
